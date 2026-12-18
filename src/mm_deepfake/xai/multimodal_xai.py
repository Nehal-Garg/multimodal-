"""Phase 7 (Multimodal): Cross-Attention Alignment Heatmap & Modality Reliability Explanations."""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mm_deepfake.models.calibration import calibrate_and_decide, mc_dropout_predict
from mm_deepfake.models.fusion_models import MultimodalCrossAttentionNet
from mm_deepfake.xai.audio_xai import compute_audio_perturbation_xai
from mm_deepfake.xai.video_gradcam import compute_video_gradcam


def _render_cross_attention_b64(attn_a2v: np.ndarray, attn_v2a: np.ndarray) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2))
    im0 = axes[0].imshow(attn_a2v, aspect="auto", cmap="viridis")
    axes[0].set_title("Audio -> Video Cross-Attention", fontsize=10)
    axes[0].set_xlabel("Video Frame Tokens")
    axes[0].set_ylabel("Audio Time Tokens")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(attn_v2a, aspect="auto", cmap="plasma")
    axes[1].set_title("Video -> Audio Cross-Attention", fontsize=10)
    axes[1].set_xlabel("Audio Time Tokens")
    axes[1].set_ylabel("Video Frame Tokens")
    fig.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def explain_multimodal_prediction(
    model: torch.nn.Module,
    audio_tensor: Optional[torch.Tensor] = None,
    video_tensor: Optional[torch.Tensor] = None,
    mel_db: Optional[np.ndarray] = None,
    mfcc: Optional[np.ndarray] = None,
    frames_rgb: Optional[np.ndarray] = None,
    temperature: float = 1.0,
    temperature_audio: Optional[float] = None,
    temperature_video: Optional[float] = None,
    abstention_threshold: float = 0.65,
    run_mc_dropout: bool = True,
) -> Dict[str, Any]:
    """Produce complete multimodal prediction, modality-wise scores, reliability, and genuine XAI."""
    model.eval()
    has_audio = audio_tensor is not None
    has_video = video_tensor is not None
    if not has_audio and not has_video:
        raise ValueError("Cannot explain prediction when both audio and video are missing.")

    t_audio = float(temperature_audio) if temperature_audio is not None else float(temperature)
    t_video = float(temperature_video) if temperature_video is not None else float(temperature)

    with torch.no_grad():
        out = model(audio=audio_tensor, video=video_tensor)

    fused_logit = float(out["logit"].squeeze().item())
    # When single-modality fallback occurs, calibrate with that modality's own temperature
    active_temp = temperature if (has_audio and has_video) else (t_audio if has_audio else t_video)

    mc_std = 0.0
    if run_mc_dropout:
        _, mc_std = mc_dropout_predict(
            model,
            audio=audio_tensor,
            video=video_tensor,
            n_passes=5,
            temperature=active_temp,
        )

    fused_decision = calibrate_and_decide(
        logit=fused_logit,
        temperature=active_temp,
        abstention_threshold=abstention_threshold,
        mc_std=mc_std,
    )

    audio_decision = None
    if has_audio and "audio_logit" in out and not torch.isnan(out["audio_logit"]).any():
        audio_decision = calibrate_and_decide(
            logit=float(out["audio_logit"].squeeze().item()),
            temperature=t_audio,
            abstention_threshold=abstention_threshold,
        )

    video_decision = None
    if has_video and "video_logit" in out and not torch.isnan(out["video_logit"]).any():
        video_decision = calibrate_and_decide(
            logit=float(out["video_logit"].squeeze().item()),
            temperature=t_video,
            abstention_threshold=abstention_threshold,
        )

    mw = out["modality_weights"].squeeze(0).cpu().numpy().tolist()
    modality_contribution: Dict[str, Any] = {
        "audio_weight": round(float(mw[0]), 4),
        "video_weight": round(float(mw[1]), 4),
        "mode": (
            "multimodal_cross_attention"
            if (has_audio and has_video)
            else ("audio_only_fallback" if has_audio else "video_only_fallback")
        ),
    }
    if "audio_reliability" in out and "video_reliability" in out:
        modality_contribution["audio_reliability"] = round(float(out["audio_reliability"].squeeze().item()), 4)
        modality_contribution["video_reliability"] = round(float(out["video_reliability"].squeeze().item()), 4)

    # Check inter-modality agreement when both are present
    agreement_note = "Single-modality inference; cross-modal verification unavailable."
    if audio_decision is not None and video_decision is not None:
        a_fake = audio_decision["prob_fake"] >= 0.5
        v_fake = video_decision["prob_fake"] >= 0.5
        disagreement = abs(audio_decision["prob_fake"] - video_decision["prob_fake"])
        if a_fake == v_fake:
            agreement_note = (
                f"Audio and video branches agree ({'FAKE' if a_fake else 'REAL'}; "
                f"probability gap={disagreement:.2f})."
            )
        else:
            agreement_note = (
                f"Modality conflict detected (Audio P(fake)={audio_decision['prob_fake']:.2f}, "
                f"Video P(fake)={video_decision['prob_fake']:.2f}). Cross-attention fusion resolved "
                f"using learned reliability weights (audio={mw[0]:.2f}, video={mw[1]:.2f}); treat with caution."
            )

    audio_xai = None
    if has_audio and mel_db is not None and mfcc is not None:
        audio_xai = compute_audio_perturbation_xai(
            audio_net=model.audio_net,
            audio_tensor=audio_tensor,
            mel_db=mel_db,
            mfcc=mfcc,
        )

    video_xai = None
    if has_video and frames_rgb is not None:
        video_xai = compute_video_gradcam(
            video_net=model.video_net,
            frames_tensor=video_tensor,
            frames_rgb=frames_rgb,
            temperature=t_video,
        )

    cross_attn_b64 = None
    if has_audio and has_video and "attn_a2v" in out and "attn_v2a" in out:
        cross_attn_b64 = _render_cross_attention_b64(
            out["attn_a2v"].squeeze(0).cpu().numpy(),
            out["attn_v2a"].squeeze(0).cpu().numpy(),
        )

    return {
        "fused_prediction": fused_decision,
        "audio_prediction": audio_decision,
        "video_prediction": video_decision,
        "modality_contribution": modality_contribution,
        "reliability_summary": {
            "agreement_note": agreement_note,
            "calibrated_temperature": round(float(temperature), 4),
            "epistemic_uncertainty_mc_std": round(float(mc_std), 4),
            "predictive_entropy_bits": round(float(fused_decision["uncertainty_entropy"]), 4),
            "abstained": bool(fused_decision["abstained"]),
        },
        "audio_xai": audio_xai,
        "video_xai": video_xai,
        "cross_attention_b64": cross_attn_b64,
    }
