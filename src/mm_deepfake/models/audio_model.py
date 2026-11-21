"""Phase 4: Audio Deepfake Detection Model (Mel-Spectrogram + MFCC -> ResNet18 -> Temporal & Global Embeddings)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torchvision.models as tv_models


class AudioDeepfakeNet(nn.Module):
    """ResNet18-based audio deepfake detector ingesting 2-channel [Mel, MFCC+Delta] spectrograms.

    Produces:
      - `logit`: [B] binary classification logit (real=0, fake=1)
      - `embedding`: [B, embed_dim] pooled audio embedding
      - `seq_tokens`: [B, T_a, embed_dim] temporal sequence embeddings for cross-attention
    """

    def __init__(
        self,
        in_channels: int = 2,
        embed_dim: int = 256,
        dropout: float = 0.3,
        use_pretrained: bool = True,
        freeze_early: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if use_pretrained else None
        try:
            backbone = tv_models.resnet18(weights=weights)
        except Exception:
            # Offline fallback if pretrained weights are not cached yet
            backbone = tv_models.resnet18(weights=None)

        # Adapt conv1 from 3 channels to `in_channels` (preserving pretrained energy when available)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            if use_pretrained and old_conv.weight.shape[1] == 3:
                mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_w.repeat(1, in_channels, 1, 1) * (3.0 / float(in_channels)))
        backbone.conv1 = new_conv

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4  # output channels = 512

        if freeze_early:
            for m in (self.stem, self.layer1, self.layer2):
                for p in m.parameters():
                    p.requires_grad = False

        # Project 512-d temporal bins to embed_dim
        self.token_proj = nn.Sequential(
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # Attentive temporal pooling over audio time steps
        self.pool_attn = nn.Linear(embed_dim, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )

    def encode(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward through CNN feature extractor.

        Args:
            x: [B, 2, F, T] spectrogram tensor.
        Returns:
            dict with `feature_map` [B, 512, F', T'], `seq_tokens` [B, T', D],
            `embedding` [B, D], `time_weights` [B, T'].
        """
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        feat_map = self.layer4(h)  # [B, 512, F', T']

        # Pool across frequency axis only -> retain temporal resolution T' for cross-attention
        freq_pooled = feat_map.mean(dim=2).transpose(1, 2)  # [B, T', 512]
        seq_tokens = self.token_proj(freq_pooled)  # [B, T', embed_dim]

        attn_logits = self.pool_attn(seq_tokens).squeeze(-1)  # [B, T']
        time_weights = torch.softmax(attn_logits, dim=-1)
        embedding = torch.bmm(time_weights.unsqueeze(1), seq_tokens).squeeze(1)  # [B, embed_dim]

        return {
            "feature_map": feat_map,
            "seq_tokens": seq_tokens,
            "embedding": embedding,
            "time_weights": time_weights,
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc = self.encode(x)
        logit = self.classifier(enc["embedding"]).squeeze(-1)  # [B]
        enc["logit"] = logit
        return enc
