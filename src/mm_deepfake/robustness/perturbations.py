"""Phase 8: Audio/Video Perturbations, AV Desynchronization, Calibration & Abstention Evaluation."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import math
import cv2
import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader

from mm_deepfake.models.calibration import compute_ece, sigmoid_np
from mm_deepfake.models.fusion_models import MultimodalCrossAttentionNet
from mm_deepfake.training.metrics import compute_classification_metrics


def add_waveform_noise(waveform: np.ndarray, snr_db: float = 15.0, seed: int = 42) -> np.ndarray:
    """Add zero-mean Gaussian noise at a target Signal-to-Noise Ratio (dB)."""
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(waveform**2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=waveform.shape).astype(np.float32)
    return (waveform + noise).astype(np.float32)


def resample_degrade_waveform(waveform: np.ndarray, orig_sr: int = 16000, target_low_sr: int = 8000) -> np.ndarray:
    """Simulate narrowband telephony/compression via polyphase downsampling and upsampling."""
    g1 = math.gcd(orig_sr, target_low_sr)
    low = resample_poly(waveform, target_low_sr // g1, orig_sr // g1)
    restored = resample_poly(low, orig_sr // g1, target_low_sr // g1)
    if restored.shape[0] > waveform.shape[0]:
        restored = restored[: waveform.shape[0]]
    elif restored.shape[0] < waveform.shape[0]:
        restored = np.pad(restored, (0, waveform.shape[0] - restored.shape[0]))
    return restored.astype(np.float32)


def compress_frames_jpeg(frames_rgb: np.ndarray, quality: int = 35) -> np.ndarray:
    """Simulate heavy lossy video compression via JPEG encoding/decoding per frame."""
    out = []
    for frame in frames_rgb:
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out.append(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB))
        else:
            out.append(frame)
    return np.stack(out, axis=0).astype(np.uint8)


# ---- Tensor-level batch perturbations for fast reproducible test-set stress testing ----


def perturb_audio_noise_tensor(audio: torch.Tensor, noise_std: float = 0.25) -> torch.Tensor:
    gen = torch.Generator(device=audio.device).manual_seed(1234)
    return audio + noise_std * torch.randn(audio.shape, generator=gen, device=audio.device, dtype=audio.dtype)


def perturb_audio_bandlimit_tensor(audio: torch.Tensor, keep_ratio: float = 0.55) -> torch.Tensor:
    """Simulate low-bitrate / narrowband resampling by attenuating high-frequency bins."""
    out = audio.clone()
    cutoff = max(1, int(out.shape[2] * keep_ratio))
    out[:, :, cutoff:, :] *= 0.15
    return out


def perturb_video_compression_tensor(video: torch.Tensor, blur_strength: float = 0.35) -> torch.Tensor:
    """Simulate compression blockiness/blur via spatial downscale-upscale + quantization noise."""
    b, t, c, h, w = video.shape
    flat = video.reshape(b * t, c, h, w)
    small_h = max(16, int(h * (1.0 - blur_strength)))
    small_w = max(16, int(w * (1.0 - blur_strength)))
    down = torch.nn.functional.interpolate(flat, size=(small_h, small_w), mode="bilinear", align_corners=False)
    up = torch.nn.functional.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
    # Simulate quantization rounding artifacts
    quant = torch.round(up * 12.0) / 12.0
    return quant.reshape(b, t, c, h, w)


def perturb_video_frame_drop_tensor(video: torch.Tensor, drop_ratio: float = 0.35) -> torch.Tensor:
    """Simulate dropped frames by freezing/repeating preceding frames."""
    out = video.clone()
    t = out.shape[1]
    step = max(2, int(round(1.0 / max(drop_ratio, 0.05))))
    for idx in range(1, t):
        if idx % step == 0:
            out[:, idx] = out[:, idx - 1]
    return out


def perturb_av_desync_tensor(audio: torch.Tensor, shift_frames: int = 35) -> torch.Tensor:
    """Circularly shift audio spectrogram frames (~350ms at 10ms hop) to test AV desynchronization."""
    return torch.roll(audio, shifts=shift_frames, dims=-1)


@torch.no_grad()
def evaluate_robustness_suite(
    model: MultimodalCrossAttentionNet,
    test_loader: DataLoader,
    temperature: float = 1.0,
    abstention_threshold: float = 0.65,
    device_str: str = "cpu",
) -> Dict[str, Any]:
    """Run clean + 6 realistic perturbation stress tests and selective abstention analysis."""
    device = torch.device(device_str)
    model.eval().to(device)

    conditions: List[tuple[str, str, Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]] = [
        ("clean", "Unperturbed test inputs", lambda a, v: (a, v)),
        ("audio_noise_light", "Audio noise perturbation (sigma=0.20)", lambda a, v: (perturb_audio_noise_tensor(a, 0.20), v)),
        ("audio_noise_heavy", "Audio noise perturbation (sigma=0.45)", lambda a, v: (perturb_audio_noise_tensor(a, 0.45), v)),
        ("audio_resampling", "Audio narrowband resampling/compression", lambda a, v: (perturb_audio_bandlimit_tensor(a, 0.50), v)),
        ("video_compression", "Video spatial compression/blur degradation", lambda a, v: (a, perturb_video_compression_tensor(v, 0.40))),
        ("video_frame_drop", "Video 35% temporal frame drop / freeze", lambda a, v: (a, perturb_video_frame_drop_tensor(v, 0.35))),
        ("av_desync_350ms", "Audio-video desynchronization (+350ms shift)", lambda a, v: (perturb_av_desync_tensor(a, 35), v)),
    ]

    results: Dict[str, Any] = {}
    clean_auc = None

    for key, desc, fn in conditions:
        y_true_all, y_logits_all = [], []
        for batch in test_loader:
            audio = batch["audio"].to(device)
            video = batch["video"].to(device)
            audio_mask = batch["audio_mask"].to(device)
            video_mask = batch["video_mask"].to(device)
            a_p, v_p = fn(audio, video)
            out = model(audio=a_p, video=v_p, audio_mask=audio_mask, video_mask=video_mask)
            y_true_all.append(batch["label"].numpy())
            y_logits_all.append(out["logit"].cpu().numpy())

        y_true = np.concatenate(y_true_all)
        y_logits = np.concatenate(y_logits_all)
        y_prob = sigmoid_np(y_logits / max(temperature, 1e-3))
        metrics = compute_classification_metrics(y_true, y_prob)

        # Selective abstention metrics
        conf = np.maximum(y_prob, 1.0 - y_prob)
        kept = conf >= abstention_threshold
        coverage = float(np.mean(kept)) if y_true.size else 0.0
        if np.any(kept):
            kept_acc = float(np.mean(((y_prob[kept] >= 0.5).astype(int) == y_true[kept].astype(int))))
        else:
            kept_acc = None

        if key == "clean":
            clean_auc = metrics["roc_auc"]

        auc_drop = None
        if clean_auc is not None and metrics["roc_auc"] is not None:
            auc_drop = round(float(clean_auc - metrics["roc_auc"]), 4)

        results[key] = {
            "description": desc,
            "accuracy": round(metrics["accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
            "roc_auc": round(metrics["roc_auc"], 4) if metrics["roc_auc"] is not None else None,
            "ece": round(compute_ece(y_prob, y_true), 4),
            "auc_drop_vs_clean": auc_drop,
            "abstention_threshold": abstention_threshold,
            "selective_coverage": round(coverage, 4),
            "selective_accuracy": round(kept_acc, 4) if kept_acc is not None else None,
        }

    return results
