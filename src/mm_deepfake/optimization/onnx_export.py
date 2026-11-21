"""Phase 9: PyTorch FP32, ONNX FP32, ONNX Runtime CPU & INT8 Quantization Benchmarking."""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mm_deepfake.config import AudioConfig, VideoConfig
from mm_deepfake.models.calibration import sigmoid_np
from mm_deepfake.models.fusion_models import CrossAttentionONNXWrapper, MultimodalCrossAttentionNet
from mm_deepfake.training.metrics import compute_classification_metrics


@contextmanager
def _noop_onnxscript_if_onnx_unavailable() -> Iterator[None]:
    """Allow PyTorch's C++ ONNX serializer to complete when optional `onnx` python package is blocked."""
    onnx_ok = False
    try:
        import onnx  # noqa: F401
        onnx_ok = True
    except Exception:
        onnx_ok = False

    if onnx_ok:
        yield
        return

    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

    orig_fn = onnx_proto_utils._add_onnxscript_fn

    def _safe_add(model_bytes: bytes, custom_opsets: Any) -> bytes:
        if not custom_opsets:
            return model_bytes
        return orig_fn(model_bytes, custom_opsets)

    onnx_proto_utils._add_onnxscript_fn = _safe_add
    try:
        yield
    finally:
        onnx_proto_utils._add_onnxscript_fn = orig_fn


def export_multimodal_onnx(
    model: MultimodalCrossAttentionNet,
    onnx_path: Path,
    audio_cfg: AudioConfig = AudioConfig(),
    video_cfg: VideoConfig = VideoConfig(),
    opset_version: int = 17,
) -> Path:
    """Export MultimodalCrossAttentionNet to ONNX FP32 and verify with ONNX Runtime."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = CrossAttentionONNXWrapper(model).eval().cpu()

    dummy_audio = torch.randn(1, 2, audio_cfg.n_mels, audio_cfg.target_frames, dtype=torch.float32)
    dummy_video = torch.randn(
        1, video_cfg.num_frames, 3, video_cfg.image_size, video_cfg.image_size, dtype=torch.float32
    )

    export_kwargs = dict(
        f=str(onnx_path),
        input_names=["audio", "video"],
        output_names=["logit", "audio_logit", "video_logit", "modality_weights"],
        dynamic_axes={
            "audio": {0: "batch"},
            "video": {0: "batch"},
            "logit": {0: "batch"},
            "audio_logit": {0: "batch"},
            "video_logit": {0: "batch"},
            "modality_weights": {0: "batch"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )
    with _noop_onnxscript_if_onnx_unavailable():
        try:
            torch.onnx.export(wrapper, (dummy_audio, dummy_video), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_audio, dummy_video), **export_kwargs)

    # Verify exported ONNX graph loads cleanly and executes in ONNX Runtime CPU
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    _ = sess.run(None, {"audio": dummy_audio.numpy(), "video": dummy_video.numpy()})
    return onnx_path


def quantize_onnx_int8(onnx_fp32_path: Path, onnx_int8_path: Path) -> Optional[Path]:
    """Apply dynamic INT8 weight quantization via ONNX Runtime quantization API when available."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_int8_path.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QUInt8,
        )
        return onnx_int8_path
    except Exception as exc:
        print(f"[onnx] ONNX INT8 dynamic quantization unavailable ({exc}); will benchmark PyTorch INT8 dynamic quantization.")
        return None


def quantize_pytorch_int8(model: MultimodalCrossAttentionNet, save_path: Path) -> Optional[nn.Module]:
    """Apply genuine PyTorch CPU dynamic INT8 quantization to Linear and GRU modules."""
    try:
        q_model = copy.deepcopy(model).eval().cpu()
        quantized = torch.ao.quantization.quantize_dynamic(
            q_model,
            {nn.Linear, nn.GRU},
            dtype=torch.qint8,
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(quantized.state_dict(), save_path)
        return quantized
    except Exception as exc:
        print(f"[quant] PyTorch dynamic INT8 quantization failed: {exc}")
        return None


def _latency_stats(times_ms: list[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "throughput_clips_per_sec": round(float(1000.0 / max(np.mean(arr), 1e-3)), 2),
    }


def benchmark_all_runtimes(
    model: MultimodalCrossAttentionNet,
    pt_checkpoint_path: Path,
    onnx_fp32_path: Path,
    onnx_int8_path: Optional[Path],
    test_loader: Optional[DataLoader] = None,
    audio_cfg: AudioConfig = AudioConfig(),
    video_cfg: VideoConfig = VideoConfig(),
    temperature: float = 1.0,
    num_latency_runs: int = 12,
    warmup_runs: int = 3,
) -> Dict[str, Any]:
    """Benchmark PyTorch FP32, ONNX Runtime FP32, and INT8 Dynamic Quantization on CPU."""
    model = model.eval().cpu()

    sample_audio = torch.randn(1, 2, audio_cfg.n_mels, audio_cfg.target_frames, dtype=torch.float32)
    sample_video = torch.randn(
        1, video_cfg.num_frames, 3, video_cfg.image_size, video_cfg.image_size, dtype=torch.float32
    )
    a_np = sample_audio.numpy()
    v_np = sample_video.numpy()

    # 1. PyTorch FP32
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(audio=sample_audio, video=sample_video)
        pt_times = []
        pt_ref_logit = 0.0
        for _ in range(num_latency_runs):
            t0 = time.perf_counter()
            out = model(audio=sample_audio, video=sample_video)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
            pt_ref_logit = float(out["logit"].item())

    # 2. ONNX Runtime FP32
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(onnx_fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    for _ in range(warmup_runs):
        _ = sess_fp32.run(None, {"audio": a_np, "video": v_np})
    ort_fp32_times = []
    ort_fp32_ref = 0.0
    for _ in range(num_latency_runs):
        t0 = time.perf_counter()
        res = sess_fp32.run(None, {"audio": a_np, "video": v_np})
        ort_fp32_times.append((time.perf_counter() - t0) * 1000.0)
        ort_fp32_ref = float(res[0][0])

    # 3. INT8 Quantized (ONNX INT8 if available, else PyTorch CPU Dynamic INT8)
    int8_backend = None
    sess_int8 = None
    pt_int8_model = None
    int8_file_path: Optional[Path] = None
    int8_times = None
    int8_ref = None

    if onnx_int8_path is not None and onnx_int8_path.exists():
        try:
            sess_int8 = ort.InferenceSession(
                str(onnx_int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            for _ in range(warmup_runs):
                _ = sess_int8.run(None, {"audio": a_np, "video": v_np})
            int8_times = []
            for _ in range(num_latency_runs):
                t0 = time.perf_counter()
                res = sess_int8.run(None, {"audio": a_np, "video": v_np})
                int8_times.append((time.perf_counter() - t0) * 1000.0)
                int8_ref = float(res[0][0])
            int8_backend = "onnxruntime_int8"
            int8_file_path = onnx_int8_path
        except Exception:
            sess_int8 = None

    if sess_int8 is None:
        pt_int8_path = pt_checkpoint_path.with_name("multimodal_cross_attention_int8_pt.pt")
        pt_int8_model = quantize_pytorch_int8(model, pt_int8_path)
        if pt_int8_model is not None:
            with torch.no_grad():
                for _ in range(warmup_runs):
                    _ = pt_int8_model(audio=sample_audio, video=sample_video)
                int8_times = []
                for _ in range(num_latency_runs):
                    t0 = time.perf_counter()
                    out = pt_int8_model(audio=sample_audio, video=sample_video)
                    int8_times.append((time.perf_counter() - t0) * 1000.0)
                    int8_ref = float(out["logit"].item())
            int8_backend = "pytorch_dynamic_int8"
            int8_file_path = pt_int8_path

    # 4. Held-out test accuracy & prediction consistency
    acc_pt = acc_fp32 = acc_int8 = None
    fp32_consistency = {"single_sample_abs_logit_diff": round(abs(pt_ref_logit - ort_fp32_ref), 6)}
    int8_consistency = (
        {"single_sample_abs_logit_diff": round(abs(pt_ref_logit - int8_ref), 6)}
        if int8_ref is not None
        else None
    )

    if test_loader is not None and len(test_loader.dataset) > 0:
        y_true_l, pt_l, fp32_l, int8_l = [], [], [], []
        with torch.no_grad():
            for batch in test_loader:
                a_t, v_t = batch["audio"], batch["video"]
                y_true_l.append(batch["label"].numpy())
                pt_l.append(model(audio=a_t, video=v_t)["logit"].cpu().numpy())
                fp32_l.append(sess_fp32.run(None, {"audio": a_t.numpy(), "video": v_t.numpy()})[0])
                if sess_int8 is not None:
                    int8_l.append(sess_int8.run(None, {"audio": a_t.numpy(), "video": v_t.numpy()})[0])
                elif pt_int8_model is not None:
                    int8_l.append(pt_int8_model(audio=a_t, video=v_t)["logit"].cpu().numpy())

        y_true = np.concatenate(y_true_l)
        pt_logits = np.concatenate(pt_l)
        fp32_logits = np.concatenate(fp32_l)
        pt_probs = sigmoid_np(pt_logits / max(temperature, 1e-3))
        fp32_probs = sigmoid_np(fp32_logits / max(temperature, 1e-3))

        acc_pt = compute_classification_metrics(y_true, pt_probs)
        acc_fp32 = compute_classification_metrics(y_true, fp32_probs)
        fp32_consistency.update(
            {
                "max_abs_logit_diff": round(float(np.max(np.abs(pt_logits - fp32_logits))), 6),
                "mean_abs_prob_diff": round(float(np.mean(np.abs(pt_probs - fp32_probs))), 6),
                "prediction_agreement": round(float(np.mean((pt_probs >= 0.5) == (fp32_probs >= 0.5))), 4),
            }
        )
        if int8_l:
            int8_logits = np.concatenate(int8_l)
            int8_probs = sigmoid_np(int8_logits / max(temperature, 1e-3))
            acc_int8 = compute_classification_metrics(y_true, int8_probs)
            int8_consistency = {
                "max_abs_logit_diff": round(float(np.max(np.abs(pt_logits - int8_logits))), 6),
                "mean_abs_prob_diff": round(float(np.mean(np.abs(pt_probs - int8_probs))), 6),
                "prediction_agreement": round(float(np.mean((pt_probs >= 0.5) == (int8_probs >= 0.5))), 4),
            }

    pt_size = round(pt_checkpoint_path.stat().st_size / (1024 * 1024), 2) if pt_checkpoint_path.exists() else None
    fp32_size = round(onnx_fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_size = (
        round(int8_file_path.stat().st_size / (1024 * 1024), 2)
        if (int8_file_path is not None and int8_file_path.exists())
        else None
    )

    return {
        "device": "CPU (Intel Core Ultra)",
        "clip_duration_sec": audio_cfg.duration_sec,
        "video_frames_per_clip": video_cfg.num_frames,
        "pytorch_fp32": {
            "model_size_mb": pt_size,
            "latency": _latency_stats(pt_times),
            "test_metrics": acc_pt,
        },
        "onnx_fp32": {
            "model_size_mb": fp32_size,
            "latency": _latency_stats(ort_fp32_times),
            "consistency_vs_pytorch": fp32_consistency,
            "test_metrics": acc_fp32,
        },
        "onnx_int8": {
            "supported": int8_backend is not None,
            "backend": int8_backend,
            "model_size_mb": int8_size,
            "latency": _latency_stats(int8_times) if int8_times else None,
            "consistency_vs_pytorch": int8_consistency,
            "test_metrics": acc_int8,
        },
    }
