"""Automated tests for Audio, Video, Cross-Attention models, XAI, Calibration, and ONNX export."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import AudioConfig, ModelConfig, VideoConfig
from mm_deepfake.data.quality import compute_audio_quality_tensor, compute_video_quality_tensor
from mm_deepfake.models.audio_model import AudioDeepfakeNet
from mm_deepfake.models.calibration import (
    calibrate_and_decide,
    compute_brier,
    fit_temperature_scaling,
    fit_validation_threshold,
)
from mm_deepfake.models.cross_attention import BidirectionalCrossAttentionFusion
from mm_deepfake.models.fusion_models import (
    ConcatFusionNet,
    MultimodalCrossAttentionNet,
    ReliabilityAwareMultimodalNet,
)
from mm_deepfake.models.video_model import VideoDeepfakeNet
from mm_deepfake.optimization.onnx_export import export_multimodal_onnx
from mm_deepfake.xai.audio_xai import compute_audio_perturbation_xai
from mm_deepfake.xai.multimodal_xai import explain_multimodal_prediction
from mm_deepfake.xai.video_gradcam import compute_video_gradcam


def _small_cfg() -> ModelConfig:
    return ModelConfig(
        audio_embed_dim=128,
        video_embed_dim=128,
        fusion_dim=128,
        num_heads=4,
        video_backbone="mobilenet_v3_small",
        temporal_hidden_dim=64,
        temporal_layers=1,
        use_pretrained=False,
    )


def test_audio_video_and_cross_attention_shapes() -> None:
    a_cfg = AudioConfig()
    v_cfg = VideoConfig(num_frames=8, image_size=128)
    m_cfg = _small_cfg()

    audio = torch.randn(2, 2, a_cfg.n_mels, a_cfg.target_frames)
    video = torch.randn(2, v_cfg.num_frames, 3, v_cfg.image_size, v_cfg.image_size)

    a_net = AudioDeepfakeNet(embed_dim=m_cfg.audio_embed_dim, use_pretrained=False).eval()
    v_net = VideoDeepfakeNet(
        backbone_name=m_cfg.video_backbone,
        embed_dim=m_cfg.video_embed_dim,
        temporal_hidden_dim=m_cfg.temporal_hidden_dim,
        temporal_layers=m_cfg.temporal_layers,
        use_pretrained=False,
    ).eval()

    with torch.no_grad():
        a_out = a_net(audio)
        v_out = v_net(video)

    assert a_out["logit"].shape == (2,)
    assert a_out["embedding"].shape == (2, 128)
    assert a_out["seq_tokens"].ndim == 3 and a_out["seq_tokens"].shape[2] == 128

    assert v_out["logit"].shape == (2,)
    assert v_out["embedding"].shape == (2, 128)
    assert v_out["seq_tokens"].shape == (2, 8, 128)
    assert v_out["frame_logits"].shape == (2, 8)

    ca = BidirectionalCrossAttentionFusion(128, 128, 128, num_heads=4).eval()
    with torch.no_grad():
        ca_out = ca(a_out["seq_tokens"], v_out["seq_tokens"])
    assert ca_out["fused_embedding"].shape == (2, 128)
    assert ca_out["attn_a2v"].shape == (2, a_out["seq_tokens"].shape[1], 8)
    assert ca_out["attn_v2a"].shape == (2, 8, a_out["seq_tokens"].shape[1])
    assert torch.allclose(ca_out["modality_weights"].sum(dim=-1), torch.ones(2), atol=1e-4)


def test_missing_modality_explicit_handling_and_concat_baseline() -> None:
    m_cfg = _small_cfg()
    model = MultimodalCrossAttentionNet(m_cfg).eval()
    concat_model = ConcatFusionNet(m_cfg).eval()

    audio = torch.randn(2, 2, 64, 401)
    video = torch.randn(2, 8, 3, 128, 128)

    with torch.no_grad():
        both = model(audio=audio, video=video)
        assert torch.isfinite(both["logit"]).all()
        assert torch.isfinite(both["audio_logit"]).all()
        assert torch.isfinite(both["video_logit"]).all()

        # Audio-only: video_logit must be NaN (never fabricated), weights = [1, 0]
        a_only = model(audio=audio, video=None)
        assert torch.isfinite(a_only["logit"]).all()
        assert torch.isnan(a_only["video_logit"]).all()
        assert torch.allclose(a_only["modality_weights"], torch.tensor([[1.0, 0.0], [1.0, 0.0]]))

        # Video-only: audio_logit must be NaN (never fabricated), weights = [0, 1]
        v_only = model(audio=None, video=video)
        assert torch.isfinite(v_only["logit"]).all()
        assert torch.isnan(v_only["audio_logit"]).all()
        assert torch.allclose(v_only["modality_weights"], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))

        # Mixed batch masking (sample 0 audio-only, sample 1 video-only) -> no NaNs in logit
        mixed = model(
            audio=audio,
            video=video,
            audio_mask=torch.tensor([1.0, 0.0]),
            video_mask=torch.tensor([0.0, 1.0]),
        )
        assert torch.isfinite(mixed["logit"]).all()

        # Concat baseline forward
        c_out = concat_model(audio=audio, video=video)
        assert c_out["logit"].shape == (2,) and torch.isfinite(c_out["logit"]).all()

    with pytest.raises(ValueError):
        model(audio=None, video=None)


def test_checkpoint_save_reload_and_onnx_consistency(tmp_path: Path) -> None:
    m_cfg = _small_cfg()
    a_cfg = AudioConfig()
    v_cfg = VideoConfig(num_frames=8, image_size=128)
    model = MultimodalCrossAttentionNet(m_cfg).eval()

    audio = torch.randn(1, 2, a_cfg.n_mels, a_cfg.target_frames)
    video = torch.randn(1, v_cfg.num_frames, 3, v_cfg.image_size, v_cfg.image_size)

    with torch.no_grad():
        ref_out = model(audio=audio, video=video)["logit"].item()

    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save({"state_dict": model.state_dict(), "model_config": m_cfg.__dict__}, ckpt_path)

    loaded_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reloaded = MultimodalCrossAttentionNet(ModelConfig(**loaded_ckpt["model_config"])).eval()
    reloaded.load_state_dict(loaded_ckpt["state_dict"])
    with torch.no_grad():
        rel_out = reloaded(audio=audio, video=video)["logit"].item()
    assert abs(ref_out - rel_out) < 1e-6

    onnx_path = tmp_path / "test_model.onnx"
    export_multimodal_onnx(reloaded, onnx_path, audio_cfg=a_cfg, video_cfg=v_cfg)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"audio": audio.numpy(), "video": video.numpy()})
    assert abs(ref_out - float(ort_out[0][0])) < 1e-3


def test_xai_gradcam_audio_occlusion_and_multimodal() -> None:
    m_cfg = _small_cfg()
    model = MultimodalCrossAttentionNet(m_cfg).eval()

    audio = torch.randn(1, 2, 64, 401)
    video = torch.randn(1, 8, 3, 128, 128)
    mel_db = np.random.default_rng(1).normal(-30, 10, size=(64, 401)).astype(np.float32)
    mfcc = np.random.default_rng(2).normal(0, 5, size=(40, 401)).astype(np.float32)
    frames_rgb = np.random.default_rng(3).integers(0, 255, size=(8, 128, 128, 3), dtype=np.uint8)

    v_xai = compute_video_gradcam(model.video_net, video, frames_rgb, max_visual_frames=4)
    assert len(v_xai["gradcam_frames"]) == 4
    assert v_xai["gradcam_frames"][0]["overlay_b64"].startswith("data:image/png;base64,")

    a_xai = compute_audio_perturbation_xai(model.audio_net, audio, mel_db, mfcc, num_time_segments=6)
    assert len(a_xai["time_occlusion_deltas"]) == 6
    assert a_xai["spectrogram_b64"].startswith("data:image/png;base64,")
    assert a_xai["mfcc_b64"].startswith("data:image/png;base64,")

    mm_xai = explain_multimodal_prediction(
        model=model,
        audio_tensor=audio,
        video_tensor=video,
        mel_db=mel_db,
        mfcc=mfcc,
        frames_rgb=frames_rgb,
        run_mc_dropout=True,
    )
    assert mm_xai["cross_attention_b64"].startswith("data:image/png;base64,")
    assert mm_xai["audio_prediction"] is not None
    assert mm_xai["video_prediction"] is not None


def test_calibration_and_abstention() -> None:
    logits = np.array([-3.0, -2.0, -0.5, 0.2, 2.5, 3.5])
    labels = np.array([0, 0, 0, 1, 1, 1])
    cal = fit_temperature_scaling(logits, labels)
    assert 0.2 <= cal["temperature"] <= 6.0
    assert "brier_before" in cal and "brier_after" in cal
    th = fit_validation_threshold(np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9]), labels)
    assert 0.25 <= th <= 0.75
    assert 0.0 <= compute_brier(np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9]), labels) <= 1.0
    low_conf = calibrate_and_decide(0.05, temperature=1.0, abstention_threshold=0.65)
    assert low_conf["abstained"] is True and "ABSTAIN" in low_conf["verdict"]
    high_conf = calibrate_and_decide(3.0, temperature=1.0, abstention_threshold=0.65)
    assert high_conf["abstained"] is False and high_conf["verdict"] == "FAKE"


def test_reliability_aware_multimodal_fusion_and_quality_descriptors() -> None:
    m_cfg = _small_cfg()
    model = ReliabilityAwareMultimodalNet(m_cfg).eval()
    audio = torch.randn(2, 2, 64, 401)
    video = torch.randn(2, 8, 3, 128, 128)

    q_a = compute_audio_quality_tensor(audio)
    q_v = compute_video_quality_tensor(video)
    assert q_a.shape == (2, 4) and torch.isfinite(q_a).all()
    assert q_v.shape == (2, 4) and torch.isfinite(q_v).all()

    with torch.no_grad():
        out = model(audio=audio, video=video)
        assert out["logit"].shape == (2,) and torch.isfinite(out["logit"]).all()
        assert out["audio_reliability"].shape == (2,)
        assert out["video_reliability"].shape == (2,)
        assert torch.allclose(out["modality_weights"].sum(dim=-1), torch.ones(2), atol=1e-4)

        # Explicit missing modality routing
        a_only = model(audio=audio, video=None)
        assert torch.isnan(a_only["video_logit"]).all()
        assert torch.allclose(a_only["modality_weights"], torch.tensor([[1.0, 0.0], [1.0, 0.0]]))

        v_only = model(audio=None, video=video)
        assert torch.isnan(v_only["audio_logit"]).all()
        assert torch.allclose(v_only["modality_weights"], torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
