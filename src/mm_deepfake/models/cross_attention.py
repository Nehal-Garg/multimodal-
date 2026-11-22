"""Phase 6: Bidirectional Audio-Video Multi-Head Cross-Attention Module."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic temporal positional encoding supporting arbitrary sequence lengths."""

    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class CrossAttentionLayer(nn.Module):
    """Single directional Multi-Head Cross-Attention + Residual + LayerNorm + FFN."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [B, T_q, D]
            key_value: [B, T_kv, D]
            kv_padding_mask: Optional bool tensor [B, T_kv] where True means IGNORE token.
        Returns:
            out: [B, T_q, D]
            attn_weights: [B, T_q, T_kv] averaged across heads
        """
        q_norm = self.norm_q(query)
        kv_norm = self.norm_kv(key_value)

        # Guard against fully masked key_value rows (which produce NaN in softmax)
        safe_mask = kv_padding_mask
        fully_masked_rows: Optional[torch.Tensor] = None
        if kv_padding_mask is not None:
            fully_masked_rows = kv_padding_mask.all(dim=1)  # [B]
            if fully_masked_rows.any():
                safe_mask = kv_padding_mask.clone()
                safe_mask[fully_masked_rows, 0] = False

        attn_out, attn_weights = self.mha(
            query=q_norm,
            key=kv_norm,
            value=kv_norm,
            key_padding_mask=safe_mask,
            need_weights=True,
            average_attn_weights=True,
        )

        if fully_masked_rows is not None and fully_masked_rows.any():
            # Zero out cross-attention update for samples where the partner modality is missing
            keep = (~fully_masked_rows).to(attn_out.dtype).view(-1, 1, 1)
            attn_out = attn_out * keep
            attn_weights = attn_weights * keep

        x = query + self.dropout(attn_out)
        x = x + self.ffn(self.norm_ffn(x))
        return x, attn_weights


class BidirectionalCrossAttentionFusion(nn.Module):
    """Bidirectional Audio<->Video Cross-Attention module with dimensional alignment.

    1. Projects Audio [B, T_a, D_a] and Video [B, T_v, D_v] to shared `fusion_dim`.
    2. Adds temporal positional encodings.
    3. Computes Audio-to-Video (A->V) and Video-to-Audio (V->A) Multi-Head Cross-Attention.
    4. Pools attended sequences and computes reliability-gated multimodal fusion vector.
    """

    def __init__(
        self,
        audio_dim: int = 256,
        video_dim: int = 256,
        fusion_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim

        self.audio_align = nn.Sequential(
            nn.Linear(audio_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.video_align = nn.Sequential(
            nn.Linear(video_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.pos_enc = SinusoidalPositionalEncoding(fusion_dim)

        self.a2v_attn = CrossAttentionLayer(fusion_dim, num_heads=num_heads, dropout=dropout)
        self.v2a_attn = CrossAttentionLayer(fusion_dim, num_heads=num_heads, dropout=dropout)

        self.audio_pool = nn.Linear(fusion_dim, 1)
        self.video_pool = nn.Linear(fusion_dim, 1)

        # Modality contribution / reliability gate conditioned on attended representations
        self.gate_net = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim // 2),
            nn.GELU(),
            nn.Linear(fusion_dim // 2, 2),
        )

        self.fusion_proj = nn.Sequential(
            nn.Linear(fusion_dim * 3, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        audio_tokens: torch.Tensor,
        video_tokens: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            audio_tokens: [B, T_a, D_a]
            video_tokens: [B, T_v, D_v]
            audio_mask: [B] float (1.0 present, 0.0 missing)
            video_mask: [B] float (1.0 present, 0.0 missing)
        """
        b, t_a, _ = audio_tokens.shape
        t_v = video_tokens.shape[1]
        device = audio_tokens.device

        if audio_mask is None:
            audio_mask = torch.ones(b, device=device, dtype=torch.float32)
        if video_mask is None:
            video_mask = torch.ones(b, device=device, dtype=torch.float32)

        h_a = self.pos_enc(self.audio_align(audio_tokens))  # [B, T_a, D]
        h_v = self.pos_enc(self.video_align(video_tokens))  # [B, T_v, D]

        # Key padding masks: True = missing / ignore
        a_pad = (audio_mask < 0.5).unsqueeze(1).expand(b, t_a)  # [B, T_a]
        v_pad = (video_mask < 0.5).unsqueeze(1).expand(b, t_v)  # [B, T_v]

        # Bidirectional cross-attention
        h_a_cross, attn_a2v = self.a2v_attn(query=h_a, key_value=h_v, kv_padding_mask=v_pad)
        h_v_cross, attn_v2a = self.v2a_attn(query=h_v, key_value=h_a, kv_padding_mask=a_pad)

        # Attentive temporal pooling
        w_a_t = torch.softmax(self.audio_pool(h_a_cross).squeeze(-1), dim=-1)  # [B, T_a]
        w_v_t = torch.softmax(self.video_pool(h_v_cross).squeeze(-1), dim=-1)  # [B, T_v]
        pooled_a = torch.bmm(w_a_t.unsqueeze(1), h_a_cross).squeeze(1)  # [B, D]
        pooled_v = torch.bmm(w_v_t.unsqueeze(1), h_v_cross).squeeze(1)  # [B, D]

        # Mask absent modalities explicitly before gating
        a_present = (audio_mask >= 0.5).float().unsqueeze(-1)  # [B, 1]
        v_present = (video_mask >= 0.5).float().unsqueeze(-1)  # [B, 1]
        pooled_a = pooled_a * a_present
        pooled_v = pooled_v * v_present

        # Compute reliability gate weights (forcing 0 weight on absent modality)
        gate_logits = self.gate_net(torch.cat([pooled_a, pooled_v], dim=-1))  # [B, 2]
        avail = torch.cat([a_present, v_present], dim=-1)  # [B, 2]
        gate_logits = gate_logits.masked_fill(avail < 0.5, -1e9)
        modality_weights = torch.softmax(gate_logits, dim=-1) * avail  # [B, 2]
        # Re-normalize defensively
        denom = modality_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        modality_weights = modality_weights / denom

        weighted_sum = (
            modality_weights[:, 0:1] * pooled_a + modality_weights[:, 1:2] * pooled_v
        )
        # Discrepancy / interaction feature |a - v| when both modalities exist
        both_present = a_present * v_present
        interaction = torch.abs(pooled_a - pooled_v) * both_present

        fused_embedding = self.fusion_proj(
            torch.cat([weighted_sum, pooled_a * pooled_v * both_present, interaction], dim=-1)
        )

        return {
            "fused_embedding": fused_embedding,
            "pooled_audio": pooled_a,
            "pooled_video": pooled_v,
            "attn_a2v": attn_a2v,  # [B, T_a, T_v]
            "attn_v2a": attn_v2a,  # [B, T_v, T_a]
            "modality_weights": modality_weights,  # [B, 2] -> [w_audio, w_video]
        }


class ReliabilityAwareCrossAttentionFusion(nn.Module):
    """Research Extension: Reliability-Aware Adaptive Bidirectional Cross-Attention Fusion.

    Addresses v1 gate collapse by:
      1. LayerNorm-balancing audio and video pooled embeddings prior to gating & interaction.
      2. Conditioning per-modality reliability estimators on real input-derived signal quality
         descriptors (`audio_quality [B, 4]`, `video_quality [B, 4]`) + semantic representations.
      3. Computing adaptive reliability-weighted fusion with explicit missing-modality masking.
    """

    def __init__(
        self,
        audio_dim: int = 256,
        video_dim: int = 256,
        fusion_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.35,
        quality_dim: int = 4,
    ) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim
        self.quality_dim = quality_dim

        self.audio_align = nn.Sequential(
            nn.Linear(audio_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.video_align = nn.Sequential(
            nn.Linear(video_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.pos_enc = SinusoidalPositionalEncoding(fusion_dim)

        self.a2v_attn = CrossAttentionLayer(fusion_dim, num_heads=num_heads, dropout=dropout)
        self.v2a_attn = CrossAttentionLayer(fusion_dim, num_heads=num_heads, dropout=dropout)

        self.audio_pool = nn.Linear(fusion_dim, 1)
        self.video_pool = nn.Linear(fusion_dim, 1)

        # Balance modality magnitudes before gating & fusion
        self.norm_pooled_a = nn.LayerNorm(fusion_dim)
        self.norm_pooled_v = nn.LayerNorm(fusion_dim)

        # Per-modality reliability estimators conditioned on semantic embedding + signal quality
        self.audio_rel_net = nn.Sequential(
            nn.Linear(fusion_dim + quality_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        self.video_rel_net = nn.Sequential(
            nn.Linear(fusion_dim + quality_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )
        # Learnable gate temperature initialized > 1 to prevent early hard collapse
        self.gate_log_temp = nn.Parameter(torch.tensor(0.4))

        self.fusion_proj = nn.Sequential(
            nn.Linear(fusion_dim * 3 + 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        audio_tokens: torch.Tensor,
        video_tokens: torch.Tensor,
        audio_quality: Optional[torch.Tensor] = None,
        video_quality: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t_a, _ = audio_tokens.shape
        t_v = video_tokens.shape[1]
        device = audio_tokens.device

        if audio_mask is None:
            audio_mask = torch.ones(b, device=device, dtype=torch.float32)
        if video_mask is None:
            video_mask = torch.ones(b, device=device, dtype=torch.float32)
        if audio_quality is None:
            audio_quality = torch.ones((b, self.quality_dim), device=device, dtype=audio_tokens.dtype)
        if video_quality is None:
            video_quality = torch.ones((b, self.quality_dim), device=device, dtype=video_tokens.dtype)

        h_a = self.pos_enc(self.audio_align(audio_tokens))
        h_v = self.pos_enc(self.video_align(video_tokens))

        a_pad = (audio_mask < 0.5).unsqueeze(1).expand(b, t_a)
        v_pad = (video_mask < 0.5).unsqueeze(1).expand(b, t_v)

        h_a_cross, attn_a2v = self.a2v_attn(query=h_a, key_value=h_v, kv_padding_mask=v_pad)
        h_v_cross, attn_v2a = self.v2a_attn(query=h_v, key_value=h_a, kv_padding_mask=a_pad)

        w_a_t = torch.softmax(self.audio_pool(h_a_cross).squeeze(-1), dim=-1)
        w_v_t = torch.softmax(self.video_pool(h_v_cross).squeeze(-1), dim=-1)
        pooled_a = self.norm_pooled_a(torch.bmm(w_a_t.unsqueeze(1), h_a_cross).squeeze(1))
        pooled_v = self.norm_pooled_v(torch.bmm(w_v_t.unsqueeze(1), h_v_cross).squeeze(1))

        a_present = (audio_mask >= 0.5).float().unsqueeze(-1)
        v_present = (video_mask >= 0.5).float().unsqueeze(-1)
        pooled_a = pooled_a * a_present
        pooled_v = pooled_v * v_present

        # Reliability scores in (0, 1) masked to 0 when modality is missing
        rel_a_logit = self.audio_rel_net(torch.cat([pooled_a, audio_quality], dim=-1))  # [B, 1]
        rel_v_logit = self.video_rel_net(torch.cat([pooled_v, video_quality], dim=-1))  # [B, 1]
        rel_a = torch.sigmoid(rel_a_logit) * a_present
        rel_v = torch.sigmoid(rel_v_logit) * v_present

        gate_temp = torch.exp(self.gate_log_temp).clamp(0.5, 4.0)
        gate_logits = torch.cat([rel_a_logit, rel_v_logit], dim=-1) / gate_temp
        avail = torch.cat([a_present, v_present], dim=-1)
        gate_logits = gate_logits.masked_fill(avail < 0.5, -1e9)
        modality_weights = torch.softmax(gate_logits, dim=-1) * avail
        modality_weights = modality_weights / modality_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        weighted_sum = modality_weights[:, 0:1] * pooled_a + modality_weights[:, 1:2] * pooled_v
        both_present = a_present * v_present
        interaction_prod = pooled_a * pooled_v * both_present
        interaction_diff = torch.abs(pooled_a - pooled_v) * both_present

        fused_embedding = self.fusion_proj(
            torch.cat([weighted_sum, interaction_prod, interaction_diff, rel_a, rel_v], dim=-1)
        )

        return {
            "fused_embedding": fused_embedding,
            "pooled_audio": pooled_a,
            "pooled_video": pooled_v,
            "attn_a2v": attn_a2v,
            "attn_v2a": attn_v2a,
            "modality_weights": modality_weights,
            "audio_reliability": rel_a.squeeze(-1),
            "video_reliability": rel_v.squeeze(-1),
        }
