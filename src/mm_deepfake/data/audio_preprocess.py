"""Audio loading, ffmpeg extraction from video, normalization, Mel-spectrogram and MFCC extraction.

Uses librosa when available and falls back seamlessly to exact SciPy/NumPy STFT + Mel filterbank
+ DCT-II MFCC computation if numba/llvmlite is restricted by OS policy.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import resample_poly, stft

from mm_deepfake.config import AudioConfig

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    """Slaney-normalized Mel filterbank matrix of shape [n_mels, n_fft // 2 + 1]."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_min = float(_hz_to_mel(np.array([fmin]))[0])
    mel_max = float(_hz_to_mel(np.array([min(fmax, sr / 2.0)]))[0])
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-8)
        right_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-8)
        tri = np.maximum(0.0, np.minimum(left_slope, right_slope))
        # Slaney area normalization
        enorm = 2.0 / max(f_right - f_left, 1e-8)
        fb[m] = (tri * enorm).astype(np.float32)
    return fb


def _compute_delta(feat: np.ndarray, width: int = 9) -> np.ndarray:
    """Standard linear regression delta along time axis (axis=1)."""
    half = max(1, width // 2)
    padded = np.pad(feat, ((0, 0), (half, half)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, half + 1))
    delta = np.zeros_like(feat, dtype=np.float32)
    t = feat.shape[1]
    for n in range(1, half + 1):
        delta += n * (padded[:, half + n : half + n + t] - padded[:, half - n : half - n + t])
    return (delta / denom).astype(np.float32)


def _scipy_mel_and_mfcc(
    waveform: np.ndarray,
    config: AudioConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-SciPy/NumPy log Mel-spectrogram, MFCC, and MFCC-delta extraction."""
    noverlap = config.win_length - config.hop_length
    _, _, zxx = stft(
        waveform,
        fs=config.sample_rate,
        window="hann",
        nperseg=config.win_length,
        noverlap=noverlap,
        nfft=config.n_fft,
        boundary="zeros",
        padded=True,
    )
    power_spec = (np.abs(zxx) ** 2).astype(np.float32)  # [n_fft//2+1, T]
    fb = _build_mel_filterbank(
        sr=config.sample_rate,
        n_fft=config.n_fft,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    mel_power = np.dot(fb, power_spec)
    ref = max(float(np.max(mel_power)), 1e-10)
    log_mel = (10.0 * np.log10(np.maximum(mel_power, 1e-10) / ref)).astype(np.float32)
    log_mel = np.maximum(log_mel, float(np.max(log_mel)) - 80.0)
    mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[: config.n_mfcc].astype(np.float32)
    mfcc_delta = _compute_delta(mfcc)
    return log_mel, mfcc, mfcc_delta


def _resample_waveform(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return data.astype(np.float32)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(data, up, down).astype(np.float32)


def extract_audio_from_video_ffmpeg(
    video_path: str | Path,
    sample_rate: int = 16000,
    out_wav_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, int]:
    """Extract mono PCM audio from a video file using bundled imageio-ffmpeg."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cleanup = False
    if out_wav_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        out_path = Path(tmp.name)
        cleanup = True
    else:
        out_path = Path(out_wav_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=60,
        )
        if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size < 44:
            stderr_msg = proc.stderr.decode("utf-8", errors="ignore")[-400:]
            raise RuntimeError(f"FFmpeg audio extraction failed for {video_path.name}: {stderr_msg}")
        waveform, sr = sf.read(str(out_path), dtype="float32")
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)
        return waveform.astype(np.float32), int(sr)
    finally:
        if cleanup and out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass


def load_audio(
    file_path: str | Path,
    config: AudioConfig = AudioConfig(),
) -> Tuple[np.ndarray, int]:
    """Load audio from an audio file or extract audio track from a video file.

    Returns mono float32 waveform resampled to config.sample_rate and normalized.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio/video source not found: {path}")

    ext = path.suffix.lower()
    waveform: Optional[np.ndarray] = None
    sr: int = config.sample_rate

    if ext in VIDEO_EXTENSIONS:
        waveform, sr = extract_audio_from_video_ffmpeg(path, sample_rate=config.sample_rate)
    else:
        try:
            data, orig_sr = sf.read(str(path), dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            waveform = _resample_waveform(data, int(orig_sr), config.sample_rate)
            sr = config.sample_rate
        except Exception:
            waveform, sr = extract_audio_from_video_ffmpeg(path, sample_rate=config.sample_rate)

    if waveform is None or waveform.size == 0:
        raise ValueError(f"Empty audio waveform extracted from {path}")

    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return normalize_waveform(waveform), sr


def normalize_waveform(waveform: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Zero-mean and peak-safe amplitude normalization."""
    waveform = waveform.astype(np.float32)
    waveform = waveform - float(np.mean(waveform))
    peak = float(np.max(np.abs(waveform)))
    if peak > eps:
        waveform = waveform / peak
    return waveform


def pad_or_truncate_waveform(
    waveform: np.ndarray,
    target_samples: int,
    center_crop: bool = True,
) -> Tuple[np.ndarray, float]:
    """Pad (zero-pad) or truncate waveform to fixed length. Returns (wave, valid_ratio)."""
    n = waveform.shape[0]
    if n == target_samples:
        return waveform, 1.0
    if n > target_samples:
        start = (n - target_samples) // 2 if center_crop else 0
        return waveform[start : start + target_samples].astype(np.float32), 1.0
    padded = np.zeros(target_samples, dtype=np.float32)
    padded[:n] = waveform
    return padded, float(n) / float(target_samples)


def pad_or_truncate_frames(feat: np.ndarray, target_frames: int) -> np.ndarray:
    """Ensure time axis (axis=1) of [F, T] feature matches target_frames."""
    t = feat.shape[1]
    if t == target_frames:
        return feat
    if t > target_frames:
        start = (t - target_frames) // 2
        return feat[:, start : start + target_frames]
    pad_width = target_frames - t
    return np.pad(feat, ((0, 0), (0, pad_width)), mode="constant", constant_values=0.0)


def extract_audio_features(
    waveform: np.ndarray,
    config: AudioConfig = AudioConfig(),
    center_crop: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract normalized log Mel-spectrogram and MFCC (+ delta) features."""
    fixed_wave, valid_ratio = pad_or_truncate_waveform(
        waveform, config.target_samples, center_crop=center_crop
    )

    try:
        import librosa

        mel = librosa.feature.melspectrogram(
            y=fixed_wave,
            sr=config.sample_rate,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=config.fmax,
            power=2.0,
        )
        log_mel = librosa.power_to_db(mel + 1e-10, ref=np.max).astype(np.float32)
        mfcc = librosa.feature.mfcc(
            S=log_mel,
            sr=config.sample_rate,
            n_mfcc=config.n_mfcc,
        ).astype(np.float32)
        mfcc_delta = librosa.feature.delta(mfcc).astype(np.float32)
    except Exception:
        log_mel, mfcc, mfcc_delta = _scipy_mel_and_mfcc(fixed_wave, config=config)

    log_mel = pad_or_truncate_frames(log_mel, config.target_frames)
    mfcc = pad_or_truncate_frames(mfcc, config.target_frames)
    mfcc_delta = pad_or_truncate_frames(mfcc_delta, config.target_frames)

    mel_norm = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    mfcc_norm = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
    delta_norm = (mfcc_delta - mfcc_delta.mean()) / (mfcc_delta.std() + 1e-6)

    mfcc_stack = np.concatenate(
        [mfcc_norm, delta_norm[: max(0, config.n_mels - config.n_mfcc)]], axis=0
    )
    if mfcc_stack.shape[0] < config.n_mels:
        pad_rows = config.n_mels - mfcc_stack.shape[0]
        mfcc_stack = np.pad(mfcc_stack, ((0, pad_rows), (0, 0)), mode="constant")
    else:
        mfcc_stack = mfcc_stack[: config.n_mels]

    combined = np.stack([mel_norm, mfcc_stack], axis=0).astype(np.float32)  # [2, 64, T]

    return {
        "mel_spec": log_mel,
        "mel_norm": mel_norm.astype(np.float32),
        "mfcc": mfcc,
        "mfcc_norm": mfcc_norm.astype(np.float32),
        "mfcc_delta": mfcc_delta,
        "combined": combined,
        "waveform": fixed_wave,
        "valid_ratio": np.float32(valid_ratio),
    }


def preprocess_audio_file(
    file_path: str | Path,
    config: AudioConfig = AudioConfig(),
    center_crop: bool = True,
) -> Dict[str, np.ndarray]:
    """End-to-end audio loading and feature extraction."""
    waveform, sr = load_audio(file_path, config=config)
    feats = extract_audio_features(waveform, config=config, center_crop=center_crop)
    feats["sample_rate"] = np.int32(sr)
    return feats
