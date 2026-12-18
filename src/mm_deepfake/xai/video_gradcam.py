"""Phase 7 (Video): Genuine Grad-CAM on Spatial Backbone + Frame-wise Temporal Evidence."""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from mm_deepfake.models.video_model import VideoDeepfakeNet


def _rgb_to_base64_png(img_rgb: np.ndarray) -> str:
    pil = Image.fromarray(img_rgb.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_video_gradcam(
    video_net: VideoDeepfakeNet,
    frames_tensor: torch.Tensor,
    frames_rgb: np.ndarray,
    max_visual_frames: int = 8,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    """Compute real Grad-CAM heatmaps on the last spatial conv block of `VideoDeepfakeNet`.

    Args:
        video_net: VideoDeepfakeNet instance (eval mode).
        frames_tensor: [1, T, 3, H, W] float32 normalized tensor.
        frames_rgb: [T, H, W, 3] uint8 cropped face frames.
        max_visual_frames: Number of frames to encode as PNG overlays for UI/reporting.

    Returns:
        dict with:
          - `video_logit`: float
          - `frame_fake_probs`: list[float] length T (per-frame temporal evidence)
          - `frame_attention_weights`: list[float] length T (Bi-GRU temporal pooling weights)
          - `gradcam_frames`: list of dicts `{frame_index, fake_prob, attention_weight, overlay_b64, original_b64}`
          - `explanation_note`: honest description of what Grad-CAM measures and its limitations.
    """
    was_training = video_net.training
    video_net.eval()

    # Temporarily enable gradients on target layer parameters/activations without altering weights
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    target_layer = video_net.gradcam_target_layer

    def fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out)
        if out.requires_grad:
            out.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(fwd_hook)

    try:
        x = frames_tensor.detach().clone().requires_grad_(True)
        video_net.zero_grad(set_to_none=True)
        out = video_net(x)
        logit = out["logit"].squeeze()
        # Backpropagate the predicted fake logit (or real logit if negative) to visualize evidence
        score = logit if float(logit.item()) >= 0.0 else -logit
        score.backward()

        act = activations[0].detach()  # [T, C, h, w]
        grad = gradients[0].detach()  # [T, C, h, w]

        # Global-average pool gradients over spatial dims -> channel weights [T, C, 1, 1]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1))  # [T, h, w]

        t_len = cam.shape[0]
        h_img, w_img = frames_rgb.shape[1], frames_rgb.shape[2]
        # Score each Bi-GRU temporal frame token with the trained video classifier head
        # (frame_head is unsupervised in clip-level training, whereas classifier is trained on seq_tokens)
        with torch.no_grad():
            seq_tokens = out["seq_tokens"].detach()  # [1, T, D]
            trained_frame_logits = video_net.classifier(seq_tokens).squeeze(-1).squeeze(0)  # [T]
            temp = max(float(temperature), 1e-4)
            frame_probs = torch.sigmoid(trained_frame_logits / temp).cpu().numpy().tolist()
        frame_attn = out["frame_weights"].detach().squeeze(0).cpu().numpy().tolist()

        # Select representative frames (highest anomaly + evenly spaced)
        if t_len <= max_visual_frames:
            vis_indices = list(range(t_len))
        else:
            vis_indices = np.linspace(0, t_len - 1, max_visual_frames, dtype=int).tolist()

        gradcam_items = []
        for idx in vis_indices:
            c_map = cam[idx].cpu().numpy()
            c_max = float(c_map.max())
            c_min = float(c_map.min())
            if c_max - c_min > 1e-8:
                c_norm = (c_map - c_min) / (c_max - c_min)
            else:
                c_norm = np.zeros_like(c_map)

            heatmap = cv2.resize(c_norm, (w_img, h_img), interpolation=cv2.INTER_CUBIC)
            heatmap_u8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
            color_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

            orig_rgb = frames_rgb[idx]
            overlay = np.uint8(np.clip(0.58 * orig_rgb + 0.42 * color_rgb, 0, 255))

            gradcam_items.append(
                {
                    "frame_index": int(idx),
                    "fake_prob": round(float(frame_probs[idx]), 4),
                    "attention_weight": round(float(frame_attn[idx]), 4),
                    "cam_energy": round(float(c_norm.mean()), 4),
                    "overlay_b64": _rgb_to_base64_png(overlay),
                    "original_b64": _rgb_to_base64_png(orig_rgb),
                }
            )

        return {
            "video_logit": float(logit.detach().item()),
            "target_class_explained": "FAKE" if float(logit.detach().item()) >= 0.0 else "REAL",
            "frame_fake_probs": [round(float(p), 4) for p in frame_probs],
            "frame_attention_weights": [round(float(w), 4) for w in frame_attn],
            "gradcam_frames": gradcam_items,
            "explanation_note": (
                "Grad-CAM highlights spatial regions in the final convolutional block of the video "
                "backbone that positively influenced the predicted class score. Heatmaps show model "
                "sensitivity rather than guaranteed causal forgery masks and depend on face crop alignment."
            ),
        }
    finally:
        handle.remove()
        video_net.zero_grad(set_to_none=True)
        video_net.train(was_training)
