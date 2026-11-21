"""Inference & explainability service loading real PyTorch checkpoints and ONNX Runtime sessions."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mm_deepfake.config import (
    CHECKPOINTS_DIR,
    DATASETS_DIR,
    EXPERIMENTS_DIR,
    AudioConfig,
    ModelConfig,
    VideoConfig,
)
from mm_deepfake.data.audio_preprocess import preprocess_audio_file
from mm_deepfake.data.video_preprocess import extract_video_frames
from mm_deepfake.models.calibration import calibrate_and_decide
from mm_deepfake.models.fusion_models import MultimodalCrossAttentionNet
from mm_deepfake.xai.multimodal_xai import explain_multimodal_prediction


class DeepfakeInferenceService:
    """Manages trained PyTorch & ONNX models for audio, video, and multimodal inference."""

    def __init__(self) -> None:
        self.audio_cfg = AudioConfig()
        self.video_cfg = VideoConfig()
        self.model_cfg = ModelConfig()
        self.temperature: float = 1.0
        self.abstention_threshold: float = 0.65
        self.trained_loaded: bool = False
        self.checkpoint_metadata: Dict[str, Any] = {}
        self.onnx_session: Optional[ort.InferenceSession] = None
        self.model: MultimodalCrossAttentionNet = self._load_models()

    def _load_models(self) -> MultimodalCrossAttentionNet:
        ckpt_path = CHECKPOINTS_DIR / "multimodal_cross_attention.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg_dict = ckpt.get("model_config", {})
            self.model_cfg = ModelConfig(**cfg_dict)
            self.model_cfg.use_pretrained = False
            model = MultimodalCrossAttentionNet(self.model_cfg)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.temperature = float(ckpt.get("temperature", 1.0))
            self.trained_loaded = True
            self.checkpoint_metadata = {
                "path": str(ckpt_path),
                "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
                "num_parameters": ckpt.get("num_parameters"),
                "training_time_sec": ckpt.get("training_time_sec"),
                "val_metrics": ckpt.get("val_metrics"),
                "test_metrics": ckpt.get("test_metrics"),
            }
        else:
            # Explicit untrained fallback (flagged clearly in API responses)
            self.model_cfg = ModelConfig(use_pretrained=False)
            model = MultimodalCrossAttentionNet(self.model_cfg)
            model.eval()
            self.trained_loaded = False

        # Load ONNX Runtime session if exported
        onnx_path = CHECKPOINTS_DIR / "multimodal_cross_attention.onnx"
        if onnx_path.exists():
            try:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.onnx_session = ort.InferenceSession(
                    str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            except Exception as exc:
                print(f"[backend] Could not initialize ONNX Runtime session: {exc}")
                self.onnx_session = None

        return model

    def reload_if_updated(self) -> None:
        """Allow hot-reloading after training scripts finish saving checkpoints."""
        ckpt_path = CHECKPOINTS_DIR / "multimodal_cross_attention.pt"
        if ckpt_path.exists() and not self.trained_loaded:
            self.model = self._load_models()

    def list_available_checkpoints(self) -> list[str]:
        if not CHECKPOINTS_DIR.exists():
            return []
        return sorted([p.name for p in CHECKPOINTS_DIR.iterdir() if p.suffix in {".pt", ".onnx"}])

    def _warning_message(self) -> Optional[str]:
        if not self.trained_loaded:
            return (
                "No trained multimodal checkpoint found in checkpoints/multimodal_cross_attention.pt yet. "
                "Outputs reflect untrained weights until training completes."
            )
        return None

    def get_model_info(self) -> Dict[str, Any]:
        self.reload_if_updated()
        return {
            "project_title": "Multi-Modal Deepfake Detection",
            "architecture": {
                "audio_branch": "Mel-Spectrogram (64 bins) + MFCC/Delta -> ResNet18 -> Temporal Sequence Tokens",
                "video_spatial_branch": f"OpenCV Haar Face Crop (160x160) -> {self.model_cfg.video_backbone}",
                "video_temporal_branch": f"{self.model_cfg.temporal_layers}-Layer Bidirectional GRU (hidden={self.model_cfg.temporal_hidden_dim})",
                "fusion_module": f"Bidirectional Audio<->Video Multi-Head Cross-Attention ({self.model_cfg.num_heads} heads, d={self.model_cfg.fusion_dim}) + Reliability Gate",
                "missing_modality_policy": "Explicit routing to available modality branch without synthetic substitution",
                "explainability": "Video Grad-CAM + Frame-wise Temporal Evidence + Audio Spectrogram/MFCC/Occlusion Attribution + Cross-Attention Maps",
            },
            "checkpoints": {
                "files": self.list_available_checkpoints(),
                "active_multimodal": self.checkpoint_metadata,
                "onnx_runtime_loaded": self.onnx_session is not None,
            },
            "calibration_temperature": round(self.temperature, 4),
            "abstention_threshold": self.abstention_threshold,
            "trained_checkpoint_loaded": self.trained_loaded,
            "warning": self._warning_message(),
        }

    def get_experiment_artifacts(self) -> Dict[str, Any]:
        """Load genuine experiment JSON files from experiments/ and datasets/manifests/."""
        def _read_json(path: Path) -> Optional[Any]:
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    return None
            return None

        return {
            "ablation": _read_json(EXPERIMENTS_DIR / "ablation_summary.json"),
            "robustness": _read_json(EXPERIMENTS_DIR / "robustness_results.json"),
            "optimization": _read_json(EXPERIMENTS_DIR / "optimization_benchmarks.json"),
            "dataset_report": _read_json(DATASETS_DIR / "manifests" / "dataset_report.json"),
        }

    def infer_audio(self, audio_path: Path, include_xai: bool = True) -> Dict[str, Any]:
        self.reload_if_updated()
        t0 = time.perf_counter()
        a_feats = preprocess_audio_file(audio_path, config=self.audio_cfg)
        a_tensor = torch.from_numpy(a_feats["combined"]).unsqueeze(0)  # [1, 2, 64, T]

        res = explain_multimodal_prediction(
            model=self.model,
            audio_tensor=a_tensor,
            video_tensor=None,
            mel_db=a_feats["mel_spec"] if include_xai else None,
            mfcc=a_feats["mfcc"] if include_xai else None,
            frames_rgb=None,
            temperature=self.temperature,
            abstention_threshold=self.abstention_threshold,
            run_mc_dropout=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "request_mode": "audio_only",
            "runtime_used": "pytorch_cpu",
            "trained_checkpoint_loaded": self.trained_loaded,
            "warning": self._warning_message(),
            "processing_time_ms": round(elapsed_ms, 2),
            "media_metadata": {
                "filename": audio_path.name,
                "sample_rate": int(a_feats["sample_rate"]),
                "valid_audio_ratio": round(float(a_feats["valid_ratio"]), 3),
                "audio_available": True,
                "video_available": False,
            },
            **res,
        }

    def infer_video(self, video_path: Path, include_xai: bool = True) -> Dict[str, Any]:
        self.reload_if_updated()
        t0 = time.perf_counter()
        v_feats = extract_video_frames(video_path, config=self.video_cfg, detect_faces=True)
        v_tensor = torch.from_numpy(v_feats["frames_tensor"]).unsqueeze(0)  # [1, T, 3, H, W]

        res = explain_multimodal_prediction(
            model=self.model,
            audio_tensor=None,
            video_tensor=v_tensor,
            mel_db=None,
            mfcc=None,
            frames_rgb=v_feats["frames_rgb"] if include_xai else None,
            temperature=self.temperature,
            abstention_threshold=self.abstention_threshold,
            run_mc_dropout=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "request_mode": "video_only",
            "runtime_used": "pytorch_cpu",
            "trained_checkpoint_loaded": self.trained_loaded,
            "warning": self._warning_message(),
            "processing_time_ms": round(elapsed_ms, 2),
            "media_metadata": {
                "filename": video_path.name,
                "fps": round(float(v_feats["fps"]), 2),
                "duration_sec": round(float(v_feats["duration_sec"]), 2),
                "sampled_frames": int(v_feats["frames_rgb"].shape[0]),
                "face_detection_rate": round(float(np.mean(v_feats["face_detected_mask"])), 3),
                "corrupted_frames": int(v_feats["corrupted_count"]),
                "audio_available": False,
                "video_available": True,
            },
            **res,
        }

    def infer_multimodal(
        self,
        video_path: Optional[Path] = None,
        audio_path: Optional[Path] = None,
        include_xai: bool = True,
        runtime: str = "pytorch",
    ) -> Dict[str, Any]:
        """Run multimodal inference on combined AV video or paired video + audio uploads.

        Explicitly handles missing audio track in silent videos without fabricating audio predictions.
        """
        self.reload_if_updated()
        t0 = time.perf_counter()

        if video_path is None and audio_path is None:
            raise ValueError("Provide at least a video file or an audio file.")

        v_feats = None
        v_tensor = None
        if video_path is not None:
            v_feats = extract_video_frames(video_path, config=self.video_cfg, detect_faces=True)
            v_tensor = torch.from_numpy(v_feats["frames_tensor"]).unsqueeze(0)

        a_feats = None
        a_tensor = None
        audio_extract_note = None
        audio_source = audio_path if audio_path is not None else video_path
        if audio_source is not None:
            try:
                a_feats = preprocess_audio_file(audio_source, config=self.audio_cfg)
                a_tensor = torch.from_numpy(a_feats["combined"]).unsqueeze(0)
            except Exception as exc:
                # Silent video or unreadable audio track -> explicit missing-modality fallback!
                if v_tensor is None:
                    raise ValueError(f"Failed to preprocess audio input: {exc}") from exc
                audio_extract_note = f"Audio modality unavailable ({exc}); routed explicitly to video-only branch."

        runtime_used = "pytorch_cpu"
        if runtime == "onnx" and self.onnx_session is not None and a_tensor is not None and v_tensor is not None and not include_xai:
            # Fast ONNX Runtime CPU path when XAI gradients are not requested
            ort_out = self.onnx_session.run(
                None,
                {"audio": a_tensor.numpy().astype(np.float32), "video": v_tensor.numpy().astype(np.float32)},
            )
            fused_d = calibrate_and_decide(float(ort_out[0][0]), self.temperature, self.abstention_threshold)
            audio_d = calibrate_and_decide(float(ort_out[1][0]), self.temperature, self.abstention_threshold)
            video_d = calibrate_and_decide(float(ort_out[2][0]), self.temperature, self.abstention_threshold)
            mw = ort_out[3][0].tolist()
            runtime_used = "onnxruntime_cpu_fp32"
            res = {
                "fused_prediction": fused_d,
                "audio_prediction": audio_d,
                "video_prediction": video_d,
                "modality_contribution": {
                    "audio_weight": round(float(mw[0]), 4),
                    "video_weight": round(float(mw[1]), 4),
                    "mode": "multimodal_cross_attention",
                },
                "reliability_summary": {
                    "agreement_note": "ONNX Runtime fast inference completed without XAI gradients.",
                    "calibrated_temperature": round(self.temperature, 4),
                    "epistemic_uncertainty_mc_std": 0.0,
                    "predictive_entropy_bits": round(float(fused_d["uncertainty_entropy"]), 4),
                    "abstained": bool(fused_d["abstained"]),
                },
                "audio_xai": None,
                "video_xai": None,
                "cross_attention_b64": None,
            }
        else:
            res = explain_multimodal_prediction(
                model=self.model,
                audio_tensor=a_tensor,
                video_tensor=v_tensor,
                mel_db=a_feats["mel_spec"] if (include_xai and a_feats is not None) else None,
                mfcc=a_feats["mfcc"] if (include_xai and a_feats is not None) else None,
                frames_rgb=v_feats["frames_rgb"] if (include_xai and v_feats is not None) else None,
                temperature=self.temperature,
                abstention_threshold=self.abstention_threshold,
                run_mc_dropout=True,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        warn = self._warning_message()
        if audio_extract_note:
            warn = f"{warn} | {audio_extract_note}" if warn else audio_extract_note

        media_meta: Dict[str, Any] = {
            "audio_available": a_tensor is not None,
            "video_available": v_tensor is not None,
        }
        if video_path is not None and v_feats is not None:
            media_meta.update(
                {
                    "video_filename": video_path.name,
                    "fps": round(float(v_feats["fps"]), 2),
                    "duration_sec": round(float(v_feats["duration_sec"]), 2),
                    "sampled_frames": int(v_feats["frames_rgb"].shape[0]),
                    "face_detection_rate": round(float(np.mean(v_feats["face_detected_mask"])), 3),
                    "corrupted_frames": int(v_feats["corrupted_count"]),
                }
            )
        if a_feats is not None:
            media_meta.update(
                {
                    "audio_filename": audio_path.name if audio_path else (video_path.name if video_path else None),
                    "sample_rate": int(a_feats["sample_rate"]),
                    "valid_audio_ratio": round(float(a_feats["valid_ratio"]), 3),
                }
            )

        return {
            "request_mode": "multimodal",
            "runtime_used": runtime_used,
            "trained_checkpoint_loaded": self.trained_loaded,
            "warning": warn,
            "processing_time_ms": round(elapsed_ms, 2),
            "media_metadata": media_meta,
            **res,
        }
