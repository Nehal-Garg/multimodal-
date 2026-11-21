"""Phase 7 (Audio): Spectrogram/MFCC Visualization + Occlusion Perturbation Attribution."""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mm_deepfake.models.audio_model import AudioDeepfakeNet


def _fig_to_base64_png(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_spectrogram_b64(mel_db: np.ndarray, title: str = "Log Mel-Spectrogram (dB)") -> str:
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    im = ax.imshow(mel_db, aspect="auto", origin="lower", cmap="magma")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time Frames (~10 ms/frame)")
    ax.set_ylabel("Mel Frequency Bins")
    fig.colorbar(im, ax=ax, format="%+2.0f dB")
    return _fig_to_base64_png(fig)


def render_mfcc_b64(mfcc: np.ndarray, title: str = "MFCC Features") -> str:
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    im = ax.imshow(mfcc, aspect="auto", origin="lower", cmap="coolwarm")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time Frames (~10 ms/frame)")
    ax.set_ylabel("MFCC Coefficients")
    fig.colorbar(im, ax=ax)
    return _fig_to_base64_png(fig)


@torch.no_grad()
def compute_audio_perturbation_xai(
    audio_net: AudioDeepfakeNet,
    audio_tensor: torch.Tensor,
    mel_db: np.ndarray,
    mfcc: np.ndarray,
    num_time_segments: int = 8,
    num_freq_bands: int = 4,
) -> Dict[str, Any]:
    """Compute genuine occlusion-based perturbation attribution for audio deepfake predictions.

    Masks contiguous time segments and frequency bands independently, measuring the exact
    change in the model's output logit (`delta_logit = base_logit - occluded_logit`).
    Positive `delta_logit` means that segment/band pushed the model toward FAKE.
    """
    was_training = audio_net.training
    audio_net.eval()

    try:
        base_out = audio_net(audio_tensor)
        base_logit = float(base_out["logit"].squeeze().item())
        base_prob = float(torch.sigmoid(base_out["logit"]).squeeze().item())
        time_attn = base_out["time_weights"].squeeze(0).cpu().numpy().tolist()

        _, _, f_bins, t_bins = audio_tensor.shape

        # 1. Temporal occlusion attribution
        seg_edges = np.linspace(0, t_bins, num_time_segments + 1, dtype=int)
        time_deltas: List[float] = []
        for i in range(num_time_segments):
            occluded = audio_tensor.clone()
            occluded[:, :, :, seg_edges[i] : seg_edges[i + 1]] = 0.0
            occ_logit = float(audio_net(occluded)["logit"].squeeze().item())
            time_deltas.append(round(base_logit - occ_logit, 4))

        # 2. Frequency-band occlusion attribution
        freq_edges = np.linspace(0, f_bins, num_freq_bands + 1, dtype=int)
        freq_labels = ["Low (20-500Hz)", "Low-Mid (0.5-1.8kHz)", "High-Mid (1.8-4.2kHz)", "High (4.2-8kHz)"]
        freq_deltas: List[Dict[str, Any]] = []
        for i in range(num_freq_bands):
            occluded = audio_tensor.clone()
            occluded[:, :, freq_edges[i] : freq_edges[i + 1], :] = 0.0
            occ_logit = float(audio_net(occluded)["logit"].squeeze().item())
            freq_deltas.append(
                {
                    "band": freq_labels[i] if i < len(freq_labels) else f"Band {i+1}",
                    "delta_logit": round(base_logit - occ_logit, 4),
                    "abs_importance": round(abs(base_logit - occ_logit), 4),
                }
            )

        # Render attribution plot
        fig, ax = plt.subplots(figsize=(7.0, 2.5))
        x_idx = np.arange(num_time_segments)
        colors = ["#dc2626" if d > 0 else "#2563eb" for d in time_deltas]
        ax.bar(x_idx, time_deltas, color=colors, alpha=0.85)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x_idx)
        ax.set_xticklabels([f"T{i+1}" for i in range(num_time_segments)])
        ax.set_ylabel("Δ Logit (Base - Occluded)")
        ax.set_title("Audio Temporal Occlusion Attribution (Red = Fake Evidence, Blue = Real Evidence)", fontsize=9.5)
        ax.grid(True, axis="y", alpha=0.3)
        attr_b64 = _fig_to_base64_png(fig)

        return {
            "audio_logit": round(base_logit, 4),
            "audio_prob_fake": round(base_prob, 4),
            "time_attention_weights": [round(float(w), 4) for w in time_attn],
            "time_occlusion_deltas": time_deltas,
            "freq_band_attribution": freq_deltas,
            "spectrogram_b64": render_spectrogram_b64(mel_db),
            "mfcc_b64": render_mfcc_b64(mfcc),
            "attribution_plot_b64": attr_b64,
            "explanation_note": (
                "Occlusion attribution measures the exact change in predicted fake logit when each "
                "time window or frequency band is zero-masked. Positive bars indicate regions contributing "
                "to a FAKE verdict; negative bars support a REAL verdict."
            ),
        }
    finally:
        audio_net.train(was_training)
