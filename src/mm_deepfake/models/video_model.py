"""Phase 5: Video Deepfake Detection Model (MobileNetV3/EfficientNet-B0 Spatial + Bi-GRU Temporal)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torchvision.models as tv_models


class VideoDeepfakeNet(nn.Module):
    """Spatial-temporal video deepfake detector.

    Pipeline:
      Video frames [B, T, 3, H, W]
        -> Spatial CNN (MobileNetV3-Small or EfficientNet-B0) -> per-frame embeddings [B, T, C_s]
        -> Linear projection [B, T, D]
        -> Bidirectional GRU -> temporal sequence representations [B, T, D]
        -> Frame-wise anomaly head [B, T] + Attentive temporal pooling [B, D]
        -> Video classification head -> logit [B]
    """

    def __init__(
        self,
        backbone_name: str = "mobilenet_v3_small",
        embed_dim: int = 256,
        temporal_hidden_dim: int = 128,
        temporal_layers: int = 2,
        dropout: float = 0.3,
        use_pretrained: bool = True,
        freeze_early: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.embed_dim = embed_dim

        if backbone_name == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if use_pretrained else None
            try:
                model = tv_models.efficientnet_b0(weights=weights)
            except Exception:
                model = tv_models.efficientnet_b0(weights=None)
            self.spatial_features = model.features
            spatial_dim = 1280
            freeze_until = 5
        elif backbone_name == "mobilenet_v3_small":
            weights = tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if use_pretrained else None
            try:
                model = tv_models.mobilenet_v3_small(weights=weights)
            except Exception:
                model = tv_models.mobilenet_v3_small(weights=None)
            self.spatial_features = model.features
            spatial_dim = 576
            freeze_until = 8
        else:
            raise ValueError(f"Unsupported video backbone: {backbone_name}")

        if freeze_early:
            for idx, layer in enumerate(self.spatial_features):
                if idx < freeze_until:
                    for p in layer.parameters():
                        p.requires_grad = False

        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.spatial_proj = nn.Sequential(
            nn.Linear(spatial_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Temporal modelling branch: Bi-GRU
        self.temporal_gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=temporal_hidden_dim,
            num_layers=temporal_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_hidden_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        # Frame-level evidence scorer & temporal attention pooling
        self.frame_head = nn.Linear(embed_dim, 1)
        self.pool_attn = nn.Linear(embed_dim, 1)

        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Last convolutional block for Grad-CAM visual explanations."""
        return self.spatial_features[-1]

    def encode(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode video frame sequence [B, T, 3, H, W].

        Returns:
            dict with:
              - `seq_tokens`: [B, T, embed_dim] temporal sequence embeddings
              - `embedding`: [B, embed_dim] pooled video representation
              - `frame_logits`: [B, T] per-frame manipulation logits (for temporal XAI)
              - `frame_weights`: [B, T] temporal pooling attention weights
              - `spatial_maps`: [B*T, C_s, h, w] final spatial conv maps
        """
        b, t, c, h, w = frames.shape
        flat = frames.reshape(b * t, c, h, w)
        spatial_maps = self.spatial_features(flat)  # [B*T, C_s, h', w']
        pooled = self.spatial_pool(spatial_maps).flatten(1)  # [B*T, C_s]
        spatial_emb = self.spatial_proj(pooled).reshape(b, t, self.embed_dim)  # [B, T, D]

        gru_out, _ = self.temporal_gru(spatial_emb)  # [B, T, 2*H]
        seq_tokens = self.temporal_proj(gru_out) + spatial_emb  # Residual temporal enhancement

        frame_logits = self.frame_head(seq_tokens).squeeze(-1)  # [B, T]
        frame_weights = torch.softmax(self.pool_attn(seq_tokens).squeeze(-1), dim=-1)  # [B, T]
        embedding = torch.bmm(frame_weights.unsqueeze(1), seq_tokens).squeeze(1)  # [B, D]

        return {
            "seq_tokens": seq_tokens,
            "embedding": embedding,
            "frame_logits": frame_logits,
            "frame_weights": frame_weights,
            "spatial_maps": spatial_maps,
        }

    def forward(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc = self.encode(frames)
        logit = self.classifier(enc["embedding"]).squeeze(-1)  # [B]
        enc["logit"] = logit
        return enc
