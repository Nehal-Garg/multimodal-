"""Input-derived audio and video modality quality descriptors for reliability-aware fusion."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_audio_quality_tensor(audio: torch.Tensor) -> torch.Tensor:
    """Compute 4 real signal-quality proxies directly from audio spectrogram tensor [B, 2, F, T].

    Features (all bounded roughly in [0, 1] for stable neural conditioning):
      0. active_ratio: fraction of time bins with non-trivial spectral variance (detects silence/truncation)
      1. dynamic_range_proxy: normalized (p90 - p10) spectral spread (drops under heavy additive noise)
      2. hf_energy_ratio: upper-frequency energy ratio (drops under narrowband resampling / low-bitrate codecs)
      3. temporal_flux_proxy: normalized frame-to-frame spectral variation (drops on flat/static noise)
    """
    mel = audio[:, 0, :, :]  # [B, F, T] standardized log-mel
    b, f_bins, t_bins = mel.shape

    # 1. Active non-silent time frames
    frame_std = mel.std(dim=1)  # [B, T]
    active_ratio = (frame_std > 0.25).float().mean(dim=1)

    # 2. Dynamic range / SNR proxy
    flat = mel.reshape(b, -1)
    q90 = torch.quantile(flat, 0.90, dim=1)
    q10 = torch.quantile(flat, 0.10, dim=1)
    dyn_range = torch.clamp((q90 - q10) / 4.0, 0.0, 1.5)

    # 3. High-frequency energy ratio (top 40% of Mel bins vs all bins)
    hf_start = int(f_bins * 0.6)
    e_total = (mel ** 2).mean(dim=(1, 2)).clamp(min=1e-6)
    e_hf = (mel[:, hf_start:, :] ** 2).mean(dim=(1, 2))
    hf_ratio = torch.clamp(e_hf / e_total, 0.0, 2.0)

    # 4. Temporal spectral flux
    flux = (mel[:, :, 1:] - mel[:, :, :-1]).abs().mean(dim=(1, 2))
    flux_norm = torch.clamp(flux / 1.5, 0.0, 1.5)

    return torch.stack([active_ratio, dyn_range, hf_ratio, flux_norm], dim=-1)  # [B, 4]


def compute_video_quality_tensor(
    video: torch.Tensor,
    face_rate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 4 real visual-quality proxies directly from video frame tensor [B, T, 3, H, W].

    Features:
      0. face_rate: fraction of frames with detected face (defaults to 1.0 if not supplied)
      1. sharpness_proxy: spatial gradient / edge magnitude (drops under compression / blur)
      2. temporal_motion_proxy: frame-to-frame motion magnitude (drops under frame drop / freeze)
      3. contrast_proxy: spatial intensity std (drops on washed-out / dark / corrupted frames)
    """
    b, t, c, h, w = video.shape
    device = video.device

    if face_rate is None:
        fr = torch.ones(b, device=device, dtype=video.dtype)
    else:
        fr = face_rate.to(device=device, dtype=video.dtype).clamp(0.0, 1.0)

    gray = video.mean(dim=2)  # [B, T, H, W]

    # Spatial gradient sharpness proxy (finite differences)
    gx = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    gy = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    sharpness = torch.clamp((gx + gy) / 0.6, 0.0, 1.5)

    # Temporal motion proxy (detects frozen / dropped frames)
    if t > 1:
        diff_t = (gray[:, 1:] - gray[:, :-1]).abs().mean(dim=(1, 2, 3))
        motion = torch.clamp(diff_t / 0.4, 0.0, 1.5)
    else:
        motion = torch.zeros(b, device=device, dtype=video.dtype)

    # Contrast proxy
    contrast = torch.clamp(gray.std(dim=(2, 3)).mean(dim=1) / 1.2, 0.0, 1.5)

    return torch.stack([fr, sharpness, motion, contrast], dim=-1)  # [B, 4]
