"""Phase 6: Complete Multimodal Fusion Architectures (Cross-Attention vs Concatenation Baseline)."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from mm_deepfake.config import ModelConfig
from mm_deepfake.data.quality import compute_audio_quality_tensor, compute_video_quality_tensor
from mm_deepfake.models.audio_model import AudioDeepfakeNet
from mm_deepfake.models.cross_attention import (
    BidirectionalCrossAttentionFusion,
    ReliabilityAwareCrossAttentionFusion,
)
from mm_deepfake.models.video_model import VideoDeepfakeNet


class MultimodalCrossAttentionNet(nn.Module):
    """End-to-end Audio + Video + Temporal + Bidirectional Cross-Attention Deepfake Detector.

    Explicitly handles missing modalities:
      - Both present: bidirectional cross-attention fused logit + individual modality logits
      - Audio-only (video_mask==0): routes final logit from audio branch (no fabricated video score)
      - Video-only (audio_mask==0): routes final logit from video branch (no fabricated audio score)
      - Both missing: raises ValueError
    """

    def __init__(self, cfg: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.audio_net = AudioDeepfakeNet(
            in_channels=2,
            embed_dim=cfg.audio_embed_dim,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
        self.video_net = VideoDeepfakeNet(
            backbone_name=cfg.video_backbone,
            embed_dim=cfg.video_embed_dim,
            temporal_hidden_dim=cfg.temporal_hidden_dim,
            temporal_layers=cfg.temporal_layers,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
        self.cross_attention = BidirectionalCrossAttentionFusion(
            audio_dim=cfg.audio_embed_dim,
            video_dim=cfg.video_embed_dim,
            fusion_dim=cfg.fusion_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )
        self.fusion_classifier = nn.Sequential(
            nn.LayerNorm(cfg.fusion_dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_dim, 1),
        )

    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if audio is None and video is None:
            raise ValueError("At least one modality (audio or video) must be provided.")

        # Determine batch size and device
        ref = audio if audio is not None else video
        assert ref is not None
        b = ref.size(0)
        device = ref.device

        if audio_mask is None:
            audio_mask = torch.ones(b, device=device) if audio is not None else torch.zeros(b, device=device)
        if video_mask is None:
            video_mask = torch.ones(b, device=device) if video is not None else torch.zeros(b, device=device)

        if ((audio_mask < 0.5) & (video_mask < 0.5)).any():
            raise ValueError("Sample has neither audio nor video modality available.")

        # Single-modality fast paths (explicit, zero silent substitution)
        if audio is not None and (video is None or (video_mask < 0.5).all()):
            a_out = self.audio_net(audio)
            return {
                "logit": a_out["logit"],
                "fused_logit": a_out["logit"],
                "audio_logit": a_out["logit"],
                "video_logit": torch.full((b,), float("nan"), device=device),
                "modality_weights": torch.stack([torch.ones(b, device=device), torch.zeros(b, device=device)], dim=-1),
                "audio_time_weights": a_out["time_weights"],
                "audio_mask": audio_mask,
                "video_mask": torch.zeros(b, device=device),
            }

        if video is not None and (audio is None or (audio_mask < 0.5).all()):
            v_out = self.video_net(video)
            return {
                "logit": v_out["logit"],
                "fused_logit": v_out["logit"],
                "audio_logit": torch.full((b,), float("nan"), device=device),
                "video_logit": v_out["logit"],
                "frame_logits": v_out["frame_logits"],
                "frame_weights": v_out["frame_weights"],
                "modality_weights": torch.stack([torch.zeros(b, device=device), torch.ones(b, device=device)], dim=-1),
                "audio_mask": torch.zeros(b, device=device),
                "video_mask": video_mask,
            }

        assert audio is not None and video is not None
        a_out = self.audio_net(audio)
        v_out = self.video_net(video)

        ca_out = self.cross_attention(
            audio_tokens=a_out["seq_tokens"],
            video_tokens=v_out["seq_tokens"],
            audio_mask=audio_mask,
            video_mask=video_mask,
        )
        raw_fused_logit = self.fusion_classifier(ca_out["fused_embedding"]).squeeze(-1)

        # Explicit per-sample routing when a mixed batch contains single-modality samples
        a_only = (audio_mask >= 0.5) & (video_mask < 0.5)
        v_only = (video_mask >= 0.5) & (audio_mask < 0.5)
        final_logit = torch.where(a_only, a_out["logit"], raw_fused_logit)
        final_logit = torch.where(v_only, v_out["logit"], final_logit)

        return {
            "logit": final_logit,
            "fused_logit": raw_fused_logit,
            "audio_logit": a_out["logit"],
            "video_logit": v_out["logit"],
            "frame_logits": v_out["frame_logits"],
            "frame_weights": v_out["frame_weights"],
            "audio_time_weights": a_out["time_weights"],
            "attn_a2v": ca_out["attn_a2v"],
            "attn_v2a": ca_out["attn_v2a"],
            "modality_weights": ca_out["modality_weights"],
            "fused_embedding": ca_out["fused_embedding"],
            "audio_mask": audio_mask,
            "video_mask": video_mask,
        }


class ConcatFusionNet(nn.Module):
    """Ablation baseline: simple feature concatenation fusion without cross-attention."""

    def __init__(self, cfg: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.audio_net = AudioDeepfakeNet(
            in_channels=2,
            embed_dim=cfg.audio_embed_dim,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
        self.video_net = VideoDeepfakeNet(
            backbone_name=cfg.video_backbone,
            embed_dim=cfg.video_embed_dim,
            temporal_hidden_dim=cfg.temporal_hidden_dim,
            temporal_layers=cfg.temporal_layers,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
        concat_dim = cfg.audio_embed_dim + cfg.video_embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, cfg.fusion_dim),
            nn.LayerNorm(cfg.fusion_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_dim, 1),
        )

    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if audio is None or video is None:
            raise ValueError("ConcatFusionNet requires both audio and video tensors.")
        b = audio.size(0)
        device = audio.device
        if audio_mask is None:
            audio_mask = torch.ones(b, device=device)
        if video_mask is None:
            video_mask = torch.ones(b, device=device)

        a_out = self.audio_net(audio)
        v_out = self.video_net(video)
        a_emb = a_out["embedding"] * (audio_mask >= 0.5).float().unsqueeze(-1)
        v_emb = v_out["embedding"] * (video_mask >= 0.5).float().unsqueeze(-1)
        fused_logit = self.mlp(torch.cat([a_emb, v_emb], dim=-1)).squeeze(-1)

        a_only = (audio_mask >= 0.5) & (video_mask < 0.5)
        v_only = (video_mask >= 0.5) & (audio_mask < 0.5)
        final_logit = torch.where(a_only, a_out["logit"], fused_logit)
        final_logit = torch.where(v_only, v_out["logit"], final_logit)

        return {
            "logit": final_logit,
            "fused_logit": fused_logit,
            "audio_logit": a_out["logit"],
            "video_logit": v_out["logit"],
            "frame_logits": v_out["frame_logits"],
            "modality_weights": torch.full((b, 2), 0.5, device=device),
        }


class CrossAttentionONNXWrapper(nn.Module):
    """Clean tensor-in / tensor-out wrapper for ONNX export and ONNX Runtime benchmarking."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, audio: torch.Tensor, video: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(audio=audio, video=video)
        return (
            out["logit"],
            out["audio_logit"],
            out["video_logit"],
            out["modality_weights"],
        )


class ReliabilityAwareMultimodalNet(nn.Module):
    """Reliability-Aware Adaptive Multimodal Deepfake Detector.

    Extends `MultimodalCrossAttentionNet` with input-derived audio/video quality descriptors
    and LayerNorm-balanced reliability gating, preserving explicit missing-modality routing.
    """

    def __init__(self, cfg: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.audio_net = AudioDeepfakeNet(
            in_channels=2,
            embed_dim=cfg.audio_embed_dim,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
        self.video_net = VideoDeepfakeNet(
            backbone_name=cfg.video_backbone,
            embed_dim=cfg.video_embed_dim,
            temporal_hidden_dim=cfg.temporal_hidden_dim,
            temporal_layers=cfg.temporal_layers,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
        self.cross_attention = ReliabilityAwareCrossAttentionFusion(
            audio_dim=cfg.audio_embed_dim,
            video_dim=cfg.video_embed_dim,
            fusion_dim=cfg.fusion_dim,
            num_heads=cfg.num_heads,
            dropout=max(cfg.dropout, 0.35),
        )
        self.fusion_classifier = nn.Sequential(
            nn.LayerNorm(cfg.fusion_dim),
            nn.Dropout(max(cfg.dropout, 0.35)),
            nn.Linear(cfg.fusion_dim, 1),
        )

    def forward(
        self,
        audio: Optional[torch.Tensor] = None,
        video: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        face_rate: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if audio is None and video is None:
            raise ValueError("At least one modality (audio or video) must be provided.")

        ref = audio if audio is not None else video
        assert ref is not None
        b = ref.size(0)
        device = ref.device

        if audio_mask is None:
            audio_mask = torch.ones(b, device=device) if audio is not None else torch.zeros(b, device=device)
        if video_mask is None:
            video_mask = torch.ones(b, device=device) if video is not None else torch.zeros(b, device=device)

        if ((audio_mask < 0.5) & (video_mask < 0.5)).any():
            raise ValueError("Sample has neither audio nor video modality available.")

        if audio is not None and (video is None or (video_mask < 0.5).all()):
            a_out = self.audio_net(audio)
            return {
                "logit": a_out["logit"],
                "fused_logit": a_out["logit"],
                "audio_logit": a_out["logit"],
                "video_logit": torch.full((b,), float("nan"), device=device),
                "modality_weights": torch.stack([torch.ones(b, device=device), torch.zeros(b, device=device)], dim=-1),
                "audio_reliability": torch.ones(b, device=device),
                "video_reliability": torch.zeros(b, device=device),
                "audio_time_weights": a_out["time_weights"],
                "audio_mask": audio_mask,
                "video_mask": torch.zeros(b, device=device),
            }

        if video is not None and (audio is None or (audio_mask < 0.5).all()):
            v_out = self.video_net(video)
            return {
                "logit": v_out["logit"],
                "fused_logit": v_out["logit"],
                "audio_logit": torch.full((b,), float("nan"), device=device),
                "video_logit": v_out["logit"],
                "frame_logits": v_out["frame_logits"],
                "frame_weights": v_out["frame_weights"],
                "modality_weights": torch.stack([torch.zeros(b, device=device), torch.ones(b, device=device)], dim=-1),
                "audio_reliability": torch.zeros(b, device=device),
                "video_reliability": torch.ones(b, device=device),
                "audio_mask": torch.zeros(b, device=device),
                "video_mask": video_mask,
            }

        assert audio is not None and video is not None
        a_out = self.audio_net(audio)
        v_out = self.video_net(video)
        q_a = compute_audio_quality_tensor(audio)
        q_v = compute_video_quality_tensor(video, face_rate=face_rate)

        ca_out = self.cross_attention(
            audio_tokens=a_out["seq_tokens"],
            video_tokens=v_out["seq_tokens"],
            audio_quality=q_a,
            video_quality=q_v,
            audio_mask=audio_mask,
            video_mask=video_mask,
        )
        raw_fused_logit = self.fusion_classifier(ca_out["fused_embedding"]).squeeze(-1)

        a_only = (audio_mask >= 0.5) & (video_mask < 0.5)
        v_only = (video_mask >= 0.5) & (audio_mask < 0.5)
        final_logit = torch.where(a_only, a_out["logit"], raw_fused_logit)
        final_logit = torch.where(v_only, v_out["logit"], final_logit)

        return {
            "logit": final_logit,
            "fused_logit": raw_fused_logit,
            "audio_logit": a_out["logit"],
            "video_logit": v_out["logit"],
            "frame_logits": v_out["frame_logits"],
            "frame_weights": v_out["frame_weights"],
            "audio_time_weights": a_out["time_weights"],
            "attn_a2v": ca_out["attn_a2v"],
            "attn_v2a": ca_out["attn_v2a"],
            "modality_weights": ca_out["modality_weights"],
            "audio_reliability": ca_out["audio_reliability"],
            "video_reliability": ca_out["video_reliability"],
            "audio_quality": q_a,
            "video_quality": q_v,
            "fused_embedding": ca_out["fused_embedding"],
            "audio_mask": audio_mask,
            "video_mask": video_mask,
        }
