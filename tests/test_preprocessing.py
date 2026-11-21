"""Automated tests for audio preprocessing, video preprocessing, face detection, and dataset pairing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import AudioConfig, VideoConfig
from mm_deepfake.data.audio_preprocess import extract_audio_features, load_audio, preprocess_audio_file
from mm_deepfake.data.pairing import (
    SampleRecord,
    assign_identity_disjoint_splits,
    generate_dataset_report,
    parse_avlips_directory,
    validate_no_leakage,
)
from mm_deepfake.data.video_preprocess import (
    crop_face_with_margin,
    detect_largest_face_bbox,
    extract_video_frames,
    is_corrupted_frame,
)


def _create_test_wav(path: Path, duration_sec: float = 2.0, sr: int = 22050, stereo: bool = True) -> Path:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = 0.5 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 880.0 * t)
    data = np.stack([sig, sig * 0.8], axis=1) if stereo else sig
    sf.write(str(path), data, sr)
    return path


def _create_test_mp4(path: Path, with_audio: bool = True, num_frames: int = 30) -> Path:
    raw_vid = path.with_name(path.stem + "_silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_vid), fourcc, 15.0, (240, 240))
    for i in range(num_frames):
        frame = np.full((240, 240, 3), 40, dtype=np.uint8)
        # Draw textured oval face-like pattern moving slightly across frames
        cx = 120 + (i % 6) - 3
        cv2.circle(frame, (cx, 115), 55, (190, 170, 155), -1)
        cv2.circle(frame, (cx - 18, 102), 7, (30, 30, 30), -1)
        cv2.circle(frame, (cx + 18, 102), 7, (30, 30, 30), -1)
        cv2.ellipse(frame, (cx, 138), (18, 8 + (i % 5)), 0, 0, 360, (90, 60, 60), -1)
        writer.write(frame)
    writer.release()

    if not with_audio:
        raw_vid.replace(path)
        return path

    wav_path = path.with_suffix(".wav")
    _create_test_wav(wav_path, duration_sec=2.0, sr=16000, stereo=False)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_vid),
        "-i",
        str(wav_path),
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    raw_vid.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    assert proc.returncode == 0 and path.exists(), proc.stderr.decode("utf-8", errors="ignore")
    return path


def test_audio_preprocessing_stereo_and_variable_length(tmp_path: Path) -> None:
    cfg = AudioConfig()
    short_wav = _create_test_wav(tmp_path / "short.wav", duration_sec=1.2, sr=22050, stereo=True)
    long_wav = _create_test_wav(tmp_path / "long.wav", duration_sec=6.5, sr=16000, stereo=False)

    f_short = preprocess_audio_file(short_wav, cfg)
    f_long = preprocess_audio_file(long_wav, cfg)

    assert f_short["combined"].shape == (2, cfg.n_mels, cfg.target_frames)
    assert f_short["mel_spec"].shape == (cfg.n_mels, cfg.target_frames)
    assert f_short["mfcc"].shape == (cfg.n_mfcc, cfg.target_frames)
    assert 0.2 < float(f_short["valid_ratio"]) < 0.4

    assert f_long["combined"].shape == (2, cfg.n_mels, cfg.target_frames)
    assert float(f_long["valid_ratio"]) == 1.0
    assert np.isfinite(f_short["combined"]).all()
    assert np.isfinite(f_long["combined"]).all()


def test_video_preprocessing_and_audio_extraction(tmp_path: Path) -> None:
    v_cfg = VideoConfig()
    a_cfg = AudioConfig()
    mp4 = _create_test_mp4(tmp_path / "sample.mp4", with_audio=True)

    v_out = extract_video_frames(mp4, config=v_cfg, detect_faces=True)
    assert v_out["frames_tensor"].shape == (v_cfg.num_frames, 3, v_cfg.image_size, v_cfg.image_size)
    assert v_out["frames_rgb"].shape == (v_cfg.num_frames, v_cfg.image_size, v_cfg.image_size, 3)
    assert np.isfinite(v_out["frames_tensor"]).all()
    assert int(v_out["corrupted_count"]) == 0

    # Audio extracted directly from MP4
    wave, sr = load_audio(mp4, config=a_cfg)
    assert sr == a_cfg.sample_rate
    assert wave.ndim == 1 and wave.size > 1000
    a_feats = extract_audio_features(wave, config=a_cfg)
    assert a_feats["combined"].shape == (2, a_cfg.n_mels, a_cfg.target_frames)


def test_face_detection_and_corruption_checks() -> None:
    black = np.zeros((160, 160, 3), dtype=np.uint8)
    assert is_corrupted_frame(black) is True
    assert is_corrupted_frame(None) is True

    textured = np.random.default_rng(0).integers(0, 255, size=(240, 240, 3), dtype=np.uint8)
    assert is_corrupted_frame(textured) is False
    bbox = detect_largest_face_bbox(textured)
    crop = crop_face_with_margin(textured, bbox=bbox, image_size=160)
    assert crop.shape == (160, 160, 3)


def test_dataset_pairing_and_leakage_free_splits(tmp_path: Path) -> None:
    # Build synthetic directory mimicking AVLips layout
    for cls in ("0_real", "1_fake"):
        (tmp_path / cls).mkdir(parents=True)
        (tmp_path / "wav" / cls).mkdir(parents=True)
        for i in range(10):
            (tmp_path / cls / f"id{i}_clip.mp4").write_bytes(b"00")
            (tmp_path / "wav" / cls / f"id{i}_clip.wav").write_bytes(b"00")

    recs = parse_avlips_directory(tmp_path)
    assert len(recs) == 20
    assert all(r.audio_path.endswith(".wav") for r in recs)

    recs = assign_identity_disjoint_splits(recs, seed=42)
    leak = validate_no_leakage(recs)
    assert leak["leakage_free"] is True
    assert leak["train_val_identity_overlap"] == 0
    assert leak["train_test_identity_overlap"] == 0

    rep = generate_dataset_report(recs)
    assert rep["total_samples"] == 20
    assert rep["class_distribution"] == {"real": 10, "fake": 10}
    assert rep["modality_availability"]["paired_audio_video"] == 20
