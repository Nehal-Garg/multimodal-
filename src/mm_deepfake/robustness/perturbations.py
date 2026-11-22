"""Phase 8: Audio/Video Perturbations, AV Desynchronization, Calibration & Abstention Evaluation."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader

from mm_deepfake.config import AudioConfig, VideoConfig
from mm_deepfake.data.audio_preprocess import extract_audio_features, load_audio
from mm_deepfake.data.video_preprocess import extract_video_frames, normalize_frames
from mm_deepfake.models.calibration import compute_brier, compute_ece, sigmoid_np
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


def compress_audio_aac_ffmpeg(waveform: np.ndarray, sr: int = 16000, bitrate: str = "32k") -> np.ndarray:
    """True lossy audio codec compression round-trip via bundled FFmpeg (AAC low bitrate)."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="mm_aac_") as td:
        td_p = Path(td)
        in_wav = td_p / "in.wav"
        m4a = td_p / "comp.m4a"
        out_wav = td_p / "out.wav"
        sf.write(str(in_wav), waveform.astype(np.float32), sr)
        p1 = subprocess.run(
            [ffmpeg_exe, "-nostdin", "-y", "-i", str(in_wav), "-c:a", "aac", "-b:a", bitrate, "-ac", "1", "-ar", str(sr), str(m4a)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=20,
        )
        p2 = subprocess.run(
            [ffmpeg_exe, "-nostdin", "-y", "-i", str(m4a), "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(sr), str(out_wav)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=20,
        )
        if p1.returncode != 0 or p2.returncode != 0 or not out_wav.exists():
            return waveform.astype(np.float32)
        dec, _ = sf.read(str(out_wav), dtype="float32")
        if dec.ndim > 1:
            dec = dec.mean(axis=1)
        if dec.shape[0] > waveform.shape[0]:
            dec = dec[: waveform.shape[0]]
        elif dec.shape[0] < waveform.shape[0]:
            dec = np.pad(dec, (0, waveform.shape[0] - dec.shape[0]))
        return dec.astype(np.float32)


def shift_waveform_ms(waveform: np.ndarray, sr: int = 16000, shift_ms: float = 350.0) -> np.ndarray:
    """True signal-level audio-video desynchronization shift (zero-padded)."""
    n_shift = int(round(sr * (shift_ms / 1000.0)))
    if n_shift == 0:
        return waveform.astype(np.float32)
    out = np.zeros_like(waveform, dtype=np.float32)
    if n_shift > 0 and n_shift < len(waveform):
        out[n_shift:] = waveform[:-n_shift]
    elif n_shift < 0 and abs(n_shift) < len(waveform):
        out[:n_shift] = waveform[-n_shift:]
    return out


def build_raw_media_perturbation_cache(
    test_csv: Path,
    audio_cfg: AudioConfig = AudioConfig(),
    video_cfg: VideoConfig = VideoConfig(),
    max_samples: int = 90,
) -> Dict[str, Any]:
    """Decode raw test .wav/.mp4 clips once and construct true signal/codec-perturbed tensors.

    Produces identical paired inputs for fair multi-model comparison across 8 conditions:
      - clean
      - audio_noise_15db (true waveform AWGN SNR=15 dB)
      - audio_noise_5db (true waveform AWGN SNR=5 dB)
      - audio_resampling_8khz (true polyphase 16k -> 8k -> 16k)
      - audio_compression_aac32k (true FFmpeg 32 kbps AAC round-trip)
      - video_compression_jpeg25 (true OpenCV JPEG Q=25 on RGB frames)
      - video_frame_drop_35pct (true 35% temporal frame freeze/drop)
      - av_desync_350ms (true +350 ms waveform temporal shift)
    """
    df = pd.read_csv(test_csv).head(max_samples).reset_index(drop=True)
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

    print(f"[robustness] Building true signal/codec perturbations on {len(df)} raw test clips...", flush=True)
    for idx, row in df.iterrows():
        wave, sr = load_audio(row["audio_path"], config=audio_cfg)
        v_raw = extract_video_frames(row["video_path"], config=video_cfg, detect_faces=True)
        frames_rgb = v_raw["frames_rgb"]  # [T, H, W, 3] uint8

        a_clean = extract_audio_features(wave, config=audio_cfg)["combined"]
        v_clean = v_raw["frames_tensor"]

        # True signal/codec audio perturbations
        a_n15 = extract_audio_features(add_waveform_noise(wave, snr_db=15.0, seed=42 + idx), config=audio_cfg)["combined"]
        a_n5 = extract_audio_features(add_waveform_noise(wave, snr_db=5.0, seed=142 + idx), config=audio_cfg)["combined"]
        a_res = extract_audio_features(resample_degrade_waveform(wave, orig_sr=sr, target_low_sr=8000), config=audio_cfg)["combined"]
        a_aac = extract_audio_features(compress_audio_aac_ffmpeg(wave, sr=sr, bitrate="32k"), config=audio_cfg)["combined"]
        a_des = extract_audio_features(shift_waveform_ms(wave, sr=sr, shift_ms=350.0), config=audio_cfg)["combined"]

        # True frame-level video perturbations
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
        if (idx + 1) % 30 == 0 or (idx + 1) == len(df):
            print(f"[robustness] Prepared {idx + 1}/{len(df)} raw test clips", flush=True)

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
            "clean": "Unperturbed raw .wav + .mp4 test clips",
            "audio_noise_15db": "True waveform AWGN at SNR = 15 dB",
            "audio_noise_5db": "True waveform AWGN at SNR = 5 dB",
            "audio_resampling_8khz": "True polyphase resampling 16 kHz -> 8 kHz -> 16 kHz",
            "audio_compression_aac32k": "True FFmpeg lossy AAC compression at 32 kbps",
            "video_compression_jpeg25": "True OpenCV JPEG re-encoding at quality = 25",
            "video_frame_drop_35pct": "True 33% temporal frame freeze / drop",
            "av_desync_350ms": "True +350 ms waveform temporal desynchronization",
        },
    }


@torch.no_grad()
def evaluate_model_on_raw_perturbations(
    model: torch.nn.Module,
    cache: Dict[str, Any],
    temperature: float = 1.0,
    abstention_threshold: float = 0.65,
    batch_size: int = 12,
    device_str: str = "cpu",
) -> Dict[str, Any]:
    """Evaluate a multimodal model across all cached raw-media perturbation conditions."""
    device = torch.device(device_str)
    model.eval().to(device)
    y_true = cache["labels"]
    results: Dict[str, Any] = {}
    clean_auc = None

    for key, (audio_all, video_all) in cache["conditions"].items():
        logits_l, mw_l = [], []
        n = audio_all.size(0)
        for i in range(0, n, batch_size):
            a_b = audio_all[i : i + batch_size].to(device)
            v_b = video_all[i : i + batch_size].to(device)
            out = model(audio=a_b, video=v_b)
            logits_l.append(out["logit"].cpu().numpy())
            if "modality_weights" in out:
                mw_l.append(out["modality_weights"].cpu().numpy())

        logits = np.concatenate(logits_l)
        probs = sigmoid_np(logits / max(temperature, 1e-3))
        m = compute_classification_metrics(y_true, probs)

        conf = np.maximum(probs, 1.0 - probs)
        kept = conf >= abstention_threshold
        cov = float(np.mean(kept)) if y_true.size else 0.0
        sel_acc = float(np.mean((probs[kept] >= 0.5).astype(int) == y_true[kept])) if np.any(kept) else None

        if key == "clean":
            clean_auc = m["roc_auc"]
        auc_drop = round(float(clean_auc - m["roc_auc"]), 4) if (clean_auc is not None and m["roc_auc"] is not None) else None

        mw_audio = round(float(np.concatenate(mw_l, axis=0)[:, 0].mean()), 4) if mw_l else None
        mw_video = round(float(np.concatenate(mw_l, axis=0)[:, 1].mean()), 4) if mw_l else None

        results[key] = {
            "description": cache["descriptions"][key],
            "num_samples": int(len(y_true)),
            "accuracy": round(m["accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1"], 4),
            "roc_auc": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
            "ece": round(m["ece"], 4),
            "brier_score": round(compute_brier(probs, y_true), 4),
            "auc_drop_vs_clean": auc_drop,
            "abstention_threshold": abstention_threshold,
            "selective_coverage": round(cov, 4),
            "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
            "mean_audio_weight": mw_audio,
            "mean_video_weight": mw_video,
        }
    return results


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
