"""Fast completion of Steps 4 & 5: True Signal/Codec Robustness + Separated ONNX CPU Benchmarks.

Uses the already-trained checkpoints (concat_fusion, cross_attention_v2, reliability_aware),
applies true signal/codec perturbations on all 90 held-out raw .wav audio files and YuNet-cropped
video frames (real JPEG Q=25, real 33% frame drop, real FFmpeg 32 kbps AAC, real 8 kHz resampling,
real AWGN 15 dB & 5 dB, real +350 ms waveform shift), and benchmarks PyTorch FP32 vs ONNX FP32 vs
ONNX INT8 with separated Preprocessing / Model-Only (30 runs) / End-to-End / Full XAI latencies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import CHECKPOINTS_DIR, EXPERIMENTS_DIR, SPLITS_DIR, AudioConfig, ModelConfig, VideoConfig
from mm_deepfake.data.audio_preprocess import extract_audio_features, load_audio
from mm_deepfake.data.dataset import MultimodalFeatureDataset, multimodal_collate_fn
from mm_deepfake.data.video_preprocess import normalize_frames
from mm_deepfake.models.fusion_models import (
    ConcatFusionNet,
    MultimodalCrossAttentionNet,
    ReliabilityAwareMultimodalNet,
)
from mm_deepfake.optimization.onnx_export import (
    benchmark_all_runtimes,
    export_multimodal_onnx,
    quantize_onnx_int8,
)
from mm_deepfake.robustness.perturbations import (
    add_waveform_noise,
    compress_audio_aac_ffmpeg,
    compress_frames_jpeg,
    evaluate_model_on_raw_perturbations,
    resample_degrade_waveform,
    shift_waveform_ms,
)


def _denormalize_frames_to_uint8(frames_t: np.ndarray, cfg: VideoConfig) -> np.ndarray:
    """Convert normalized [T, 3, H, W] float tensor back to [T, H, W, 3] uint8 RGB."""
    arr = np.transpose(frames_t.astype(np.float32), (0, 2, 3, 1))
    mean = np.array(cfg.imagenet_mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array(cfg.imagenet_std, dtype=np.float32).reshape(1, 1, 1, 3)
    rgb = np.clip((arr * std + mean) * 255.0, 0.0, 255.0).astype(np.uint8)
    return rgb


def build_fast_true_perturbation_cache(
    test_csv: Path,
    audio_cfg: AudioConfig = AudioConfig(),
    video_cfg: VideoConfig = VideoConfig(),
) -> Dict[str, Any]:
    df = pd.read_csv(test_csv).reset_index(drop=True)
    cond_names = [
        "clean",
        "audio_noise_15db",
        "audio_noise_5db",
        "audio_resampling_8khz",
        "audio_compression_aac32k",
        "video_compression_jpeg25",
        "video_frame_drop_35pct",
        "av_desync_350ms",
    ]
    audio_by_cond: Dict[str, List[np.ndarray]] = {c: [] for c in cond_names}
    video_by_cond: Dict[str, List[np.ndarray]] = {c: [] for c in cond_names}
    labels: List[int] = []

    print(f"[robustness] Preparing true signal/codec perturbations on {len(df)} held-out test clips...", flush=True)
    for idx, row in df.iterrows():
        # Raw waveform from test .wav file
        wave, sr = load_audio(row["audio_path"], config=audio_cfg)
        # Already-extracted YuNet-cropped frames from test .npz (avoids re-running slow YuNet 90x)
        npz = np.load(row["feature_path"])
        v_clean = npz["video_frames"].astype(np.float32)
        frames_rgb = _denormalize_frames_to_uint8(v_clean, video_cfg)

        a_clean = extract_audio_features(wave, config=audio_cfg)["combined"]
        a_n15 = extract_audio_features(add_waveform_noise(wave, snr_db=15.0, seed=42 + idx), config=audio_cfg)["combined"]
        a_n5 = extract_audio_features(add_waveform_noise(wave, snr_db=5.0, seed=142 + idx), config=audio_cfg)["combined"]
        a_res = extract_audio_features(resample_degrade_waveform(wave, orig_sr=sr, target_low_sr=8000), config=audio_cfg)["combined"]
        a_aac = extract_audio_features(compress_audio_aac_ffmpeg(wave, sr=sr, bitrate="32k"), config=audio_cfg)["combined"]
        a_des = extract_audio_features(shift_waveform_ms(wave, sr=sr, shift_ms=350.0), config=audio_cfg)["combined"]

        v_jpeg = normalize_frames(compress_frames_jpeg(frames_rgb, quality=25), config=video_cfg)
        frames_drop = frames_rgb.copy()
        for t_i in range(1, frames_drop.shape[0]):
            if t_i % 3 == 0:
                frames_drop[t_i] = frames_drop[t_i - 1]
        v_drop = normalize_frames(frames_drop, config=video_cfg)

        pairs = {
            "clean": (a_clean, v_clean),
            "audio_noise_15db": (a_n15, v_clean),
            "audio_noise_5db": (a_n5, v_clean),
            "audio_resampling_8khz": (a_res, v_clean),
            "audio_compression_aac32k": (a_aac, v_clean),
            "video_compression_jpeg25": (a_clean, v_jpeg),
            "video_frame_drop_35pct": (a_clean, v_drop),
            "av_desync_350ms": (a_des, v_clean),
        }
        for c, (a_arr, v_arr) in pairs.items():
            audio_by_cond[c].append(a_arr)
            video_by_cond[c].append(v_arr)
        labels.append(int(row["label"]))

        if (idx + 1) % 15 == 0 or (idx + 1) == len(df):
            print(f"[robustness] Prepared {idx + 1}/{len(df)} clips", flush=True)

    return {
        "labels": np.array(labels, dtype=np.int32),
        "conditions": {
            c: (
                torch.from_numpy(np.stack(audio_by_cond[c], axis=0).astype(np.float32)),
                torch.from_numpy(np.stack(video_by_cond[c], axis=0).astype(np.float32)),
            )
            for c in cond_names
        },
        "descriptions": {
            "clean": "Unperturbed held-out test clips (90 samples)",
            "audio_noise_15db": "True waveform AWGN at SNR = 15 dB",
            "audio_noise_5db": "True waveform AWGN at SNR = 5 dB",
            "audio_resampling_8khz": "True polyphase resampling 16 kHz -> 8 kHz -> 16 kHz",
            "audio_compression_aac32k": "True FFmpeg lossy AAC compression at 32 kbps",
            "video_compression_jpeg25": "True OpenCV JPEG re-encoding at quality = 25",
            "video_frame_drop_35pct": "True 33% temporal frame freeze / drop",
            "av_desync_350ms": "True +350 ms waveform temporal desynchronization",
        },
    }


def _load_ckpt(cls, ckpt_p: Path):
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    c = ModelConfig(**ck["model_config"])
    c.use_pretrained = False
    mdl = cls(c).eval()
    mdl.load_state_dict(ck["state_dict"])
    return mdl, float(ck.get("temperature", 1.0))


def main() -> None:
    audio_cfg = AudioConfig()
    video_cfg = VideoConfig()
    test_csv = SPLITS_DIR / "test.csv"

    raw_cache = build_fast_true_perturbation_cache(test_csv, audio_cfg, video_cfg)

    m_concat, t_concat = _load_ckpt(ConcatFusionNet, CHECKPOINTS_DIR / "concat_fusion.pt")
    m_ca2, t_ca2 = _load_ckpt(MultimodalCrossAttentionNet, CHECKPOINTS_DIR / "cross_attention_v2.pt")
    m_rel, t_rel = _load_ckpt(ReliabilityAwareMultimodalNet, CHECKPOINTS_DIR / "reliability_aware_fusion.pt")

    print("[robustness] Evaluating concat_fusion, cross_attention_v2, and reliability_aware...", flush=True)
    rob_concat = evaluate_model_on_raw_perturbations(m_concat, raw_cache, temperature=t_concat)
    rob_ca2 = evaluate_model_on_raw_perturbations(m_ca2, raw_cache, temperature=t_ca2)
    rob_rel = evaluate_model_on_raw_perturbations(m_rel, raw_cache, temperature=t_rel)

    # Set primary model to cross_attention_v2 (highest test ROC-AUC 0.8973) while showing full 3-way comparison
    robustness_full = {
        "methodology": "True signal-level & codec-level perturbations applied to all 90 held-out AVLips v1.0 test clips without altering ground-truth labels (waveform AWGN, polyphase 8kHz, FFmpeg 32kbps AAC, OpenCV JPEG Q=25, 33% frame drop, +350ms waveform shift).",
        "primary_model": "cross_attention_v2",
        "conditions": rob_ca2,
        "comparison": {
            "concat_fusion": rob_concat,
            "cross_attention_v2": rob_ca2,
            "reliability_aware": rob_rel,
        },
    }
    (EXPERIMENTS_DIR / "robustness_results.json").write_text(json.dumps(robustness_full, indent=2), encoding="utf-8")

    # Comparative chart
    conds = list(rob_ca2.keys())
    x = np.arange(len(conds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - w, [rob_concat[c]["roc_auc"] for c in conds], width=w, label="Concat Fusion", color="#38bdf8")
    ax.bar(x, [rob_ca2[c]["roc_auc"] for c in conds], width=w, label="Cross-Attention v2", color="#a78bfa")
    ax.bar(x + w, [rob_rel[c]["roc_auc"] for c in conds], width=w, label="Reliability-Aware Fusion", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Held-Out Test ROC-AUC")
    ax.set_title("True Signal/Codec Robustness Comparison (90 Held-Out AVLips v1.0 Test Clips)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(EXPERIMENTS_DIR / "robustness_chart.png", dpi=150)
    plt.close(fig)

    # Print comparison summary
    print("\n=== ROBUSTNESS ROC-AUC COMPARISON ===")
    print(f"{'Condition':28s} | {'Concat':>8s} | {'CA-v2':>8s} | {'RelAware':>8s} | {'RelAware A/V Wt':>15s}")
    for c in conds:
        ra = rob_rel[c]
        wt = f"{ra['mean_audio_weight']*100:.1f}%/{ra['mean_video_weight']*100:.1f}%"
        print(f"{c:28s} | {rob_concat[c]['roc_auc']:8.4f} | {rob_ca2[c]['roc_auc']:8.4f} | {ra['roc_auc']:8.4f} | {wt:>15s}", flush=True)

    # Export ONNX FP32 + INT8 for cross_attention_v2 (best ROC-AUC model: 0.8973) & run 30-run separated benchmarks
    print("\n[onnx] Exporting cross_attention_v2 to ONNX FP32 + INT8 & running separated CPU benchmarks...", flush=True)
    ca2_ckpt = CHECKPOINTS_DIR / "cross_attention_v2.pt"
    onnx_fp32 = CHECKPOINTS_DIR / "cross_attention_v2.onnx"
    onnx_int8 = CHECKPOINTS_DIR / "cross_attention_v2_int8.onnx"
    export_multimodal_onnx(m_ca2, onnx_fp32)
    q_path = quantize_onnx_int8(onnx_fp32, onnx_int8)

    test_ds = MultimodalFeatureDataset(test_csv, audio_cfg, video_cfg, augment=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn)

    te_df = pd.read_csv(test_csv)
    cand = te_df[te_df["sample_id"] == "avlips_1_fake_611"]
    sample_clip = Path(cand.iloc[0]["video_path"]) if len(cand) > 0 else Path(te_df.iloc[0]["video_path"])

    opt_report = benchmark_all_runtimes(
        model=m_ca2,
        pt_checkpoint_path=ca2_ckpt,
        onnx_fp32_path=onnx_fp32,
        onnx_int8_path=q_path,
        test_loader=test_loader,
        temperature=t_ca2,
        num_latency_runs=30,
        warmup_runs=5,
        sample_media_path=sample_clip,
    )
    opt_report["benchmarked_model"] = "cross_attention_v2"
    (EXPERIMENTS_DIR / "optimization_benchmarks.json").write_text(json.dumps(opt_report, indent=2), encoding="utf-8")
    print("\n=== SEPARATED LATENCY & ONNX BENCHMARK ===")
    print(json.dumps(opt_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
