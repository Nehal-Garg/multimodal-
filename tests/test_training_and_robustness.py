"""Automated tests for dataset loader, training step, robustness perturbations, and INT8 quantization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import AudioConfig, ModelConfig, TrainingConfig, VideoConfig
from mm_deepfake.data.dataset import MultimodalFeatureDataset, multimodal_collate_fn
from mm_deepfake.models.fusion_models import MultimodalCrossAttentionNet
from mm_deepfake.optimization.onnx_export import quantize_pytorch_int8
from mm_deepfake.robustness.perturbations import (
    add_waveform_noise,
    compress_frames_jpeg,
    evaluate_robustness_suite,
    perturb_av_desync_tensor,
    perturb_video_frame_drop_tensor,
    resample_degrade_waveform,
)
from mm_deepfake.training.trainer import train_model


def _make_mini_feature_dataset(tmp_path: Path, n_samples: int = 4) -> Path:
    rows = []
    rng = np.random.default_rng(7)
    for i in range(n_samples):
        lbl = i % 2
        npz_p = tmp_path / f"s_{i}.npz"
        audio = rng.normal(loc=0.5 if lbl else -0.5, scale=0.4, size=(2, 64, 401)).astype(np.float32)
        video = rng.normal(loc=0.5 if lbl else -0.5, scale=0.4, size=(8, 3, 128, 128)).astype(np.float16)
        np.savez_compressed(npz_p, audio_combined=audio, video_frames=video)
        rows.append(
            {
                "sample_id": f"s_{i}",
                "label": lbl,
                "audio_label": lbl,
                "video_label": lbl,
                "has_audio": True,
                "has_video": True,
                "feature_path": str(npz_p),
            }
        )
    csv_p = tmp_path / "mini.csv"
    pd.DataFrame(rows).to_csv(csv_p, index=False)
    return csv_p


def test_waveform_and_frame_perturbations() -> None:
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    wave = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    noisy = add_waveform_noise(wave, snr_db=10.0)
    assert noisy.shape == wave.shape and not np.allclose(noisy, wave)

    resamp = resample_degrade_waveform(wave, orig_sr=16000, target_low_sr=8000)
    assert resamp.shape == wave.shape

    frames = np.random.default_rng(0).integers(0, 255, size=(4, 64, 64, 3), dtype=np.uint8)
    comp = compress_frames_jpeg(frames, quality=25)
    assert comp.shape == frames.shape and comp.dtype == np.uint8

    v_t = torch.randn(1, 8, 3, 64, 64)
    dropped = perturb_video_frame_drop_tensor(v_t, drop_ratio=0.5)
    assert torch.allclose(dropped[:, 2], dropped[:, 1])

    a_t = torch.randn(1, 2, 64, 100)
    desync = perturb_av_desync_tensor(a_t, shift_frames=20)
    assert torch.allclose(desync[:, :, :, 20:], a_t[:, :, :, :-20])


def test_trainer_robustness_and_int8_pipeline(tmp_path: Path) -> None:
    csv_p = _make_mini_feature_dataset(tmp_path, n_samples=4)
    a_cfg = AudioConfig()
    v_cfg = VideoConfig(num_frames=8, image_size=128)
    ds = MultimodalFeatureDataset(csv_p, a_cfg, v_cfg, augment=False)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=multimodal_collate_fn)

    m_cfg = ModelConfig(
        audio_embed_dim=64,
        video_embed_dim=64,
        fusion_dim=64,
        num_heads=2,
        video_backbone="mobilenet_v3_small",
        temporal_hidden_dim=32,
        temporal_layers=1,
        use_pretrained=False,
    )
    t_cfg = TrainingConfig(seed=42, batch_size=2, epochs=1, learning_rate=1e-3, patience=2)
    ckpt_p = tmp_path / "ckpt.pt"
    exp_dir = tmp_path / "exp"

    res = train_model(
        kind="cross_attention",
        train_loader=loader,
        val_loader=loader,
        test_loader=loader,
        model_cfg=m_cfg,
        train_cfg=t_cfg,
        checkpoint_path=ckpt_p,
        experiment_dir=exp_dir,
        class_counts=ds.get_class_counts(),
    )
    assert ckpt_p.exists()
    assert (exp_dir / "cross_attention_results.json").exists()
    assert (exp_dir / "cross_attention_training_curves.png").exists()
    assert res["epochs_completed"] == 1

    # Load trained checkpoint and run robustness suite + INT8 quantization
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model = MultimodalCrossAttentionNet(m_cfg).eval()
    model.load_state_dict(ckpt["state_dict"])

    rob = evaluate_robustness_suite(model, loader, temperature=ckpt["temperature"])
    assert "clean" in rob and "av_desync_350ms" in rob and "video_frame_drop" in rob

    q_model = quantize_pytorch_int8(model, tmp_path / "q_int8.pt")
    assert q_model is not None and (tmp_path / "q_int8.pt").exists()
