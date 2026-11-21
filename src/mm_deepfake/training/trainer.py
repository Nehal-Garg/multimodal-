"""Unified training & evaluation engine for Audio, Video, Concat Fusion, and Cross-Attention models."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mm_deepfake.config import ModelConfig, TrainingConfig
from mm_deepfake.models.audio_model import AudioDeepfakeNet
from mm_deepfake.models.calibration import fit_temperature_scaling, sigmoid_np
from mm_deepfake.models.fusion_models import ConcatFusionNet, MultimodalCrossAttentionNet
from mm_deepfake.models.video_model import VideoDeepfakeNet
from mm_deepfake.training.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)

ModelKind = Literal["audio_only", "video_only", "concat_fusion", "cross_attention"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(kind: ModelKind, cfg: ModelConfig = ModelConfig()) -> nn.Module:
    if kind == "audio_only":
        return AudioDeepfakeNet(
            in_channels=2,
            embed_dim=cfg.audio_embed_dim,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
    if kind == "video_only":
        return VideoDeepfakeNet(
            backbone_name=cfg.video_backbone,
            embed_dim=cfg.video_embed_dim,
            temporal_hidden_dim=cfg.temporal_hidden_dim,
            temporal_layers=cfg.temporal_layers,
            dropout=cfg.dropout,
            use_pretrained=cfg.use_pretrained,
            freeze_early=cfg.freeze_backbone_layers,
        )
    if kind == "concat_fusion":
        return ConcatFusionNet(cfg)
    if kind == "cross_attention":
        return MultimodalCrossAttentionNet(cfg)
    raise ValueError(f"Unknown model kind: {kind}")


def _forward_batch(
    model: nn.Module,
    kind: ModelKind,
    batch: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    audio = batch["audio"].to(device)
    video = batch["video"].to(device)
    audio_mask = batch["audio_mask"].to(device)
    video_mask = batch["video_mask"].to(device)

    if kind == "audio_only":
        return model(audio)
    if kind == "video_only":
        return model(video)
    return model(audio=audio, video=video, audio_mask=audio_mask, video_mask=video_mask)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    kind: ModelKind,
    loader: DataLoader,
    device: torch.device,
    pos_weight: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model and return (avg_loss, metrics, y_true, y_logits, y_probs)."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total_loss = 0.0
    total_n = 0
    all_labels: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []

    for batch in loader:
        labels = batch["label"].to(device)
        out = _forward_batch(model, kind, batch, device)
        logits = out["logit"]
        loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_labels.append(labels.cpu().numpy())
        all_logits.append(logits.cpu().numpy())

    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.float32)
    y_logits = np.concatenate(all_logits) if all_logits else np.array([], dtype=np.float32)
    y_probs = sigmoid_np(y_logits / max(temperature, 1e-3))
    avg_loss = total_loss / max(1, total_n)
    metrics = compute_classification_metrics(y_true, y_probs)
    return avg_loss, metrics, y_true, y_logits, y_probs


def train_model(
    kind: ModelKind,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: Optional[DataLoader],
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    checkpoint_path: Path,
    experiment_dir: Path,
    class_counts: Optional[Dict[int, int]] = None,
    device_str: str = "cpu",
    unfreeze_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    """Train a model end-to-end with class weighting, auxiliary losses, calibration, and artifact saving."""
    seed_everything(train_cfg.seed)
    device = torch.device(device_str)
    model = build_model(kind, model_cfg).to(device)

    # Class imbalance weighting
    pos_weight: Optional[torch.Tensor] = None
    if class_counts and class_counts.get(1, 0) > 0 and class_counts.get(0, 0) > 0:
        ratio = float(class_counts[0]) / float(class_counts[1])
        ratio = float(np.clip(ratio, 0.25, 4.0))
        pos_weight = torch.tensor([ratio], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_cfg.epochs), eta_min=train_cfg.learning_rate * 0.05
    )

    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_state: Optional[Dict[str, Any]] = None
    no_improve = 0
    t_start = time.perf_counter()

    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, train_cfg.epochs + 1):
        # Optional progressive unfreezing of backbone layers
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=train_cfg.learning_rate * 0.3,
                weight_decay=train_cfg.weight_decay,
            )

        model.train()
        running_loss = 0.0
        n_seen = 0
        ep_start = time.perf_counter()

        for batch in train_loader:
            labels = batch["label"].to(device)
            audio_labels = batch["audio_label"].to(device)
            video_labels = batch["video_label"].to(device)
            audio_mask = batch["audio_mask"].to(device)
            video_mask = batch["video_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = _forward_batch(model, kind, batch, device)
            loss = criterion(out["logit"], labels)

            # Multi-task auxiliary supervision on unimodal heads for multimodal models
            if kind in ("cross_attention", "concat_fusion"):
                if "audio_logit" in out and (audio_mask >= 0.5).any():
                    m_a = audio_mask >= 0.5
                    loss = loss + 0.3 * criterion(out["audio_logit"][m_a], audio_labels[m_a])
                if "video_logit" in out and (video_mask >= 0.5).any():
                    m_v = video_mask >= 0.5
                    loss = loss + 0.3 * criterion(out["video_logit"][m_v], video_labels[m_v])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)
        val_loss, val_metrics, _, _, _ = evaluate_model(model, kind, val_loader, device, pos_weight=pos_weight)
        ep_time = time.perf_counter() - ep_start

        score = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else val_metrics["f1"]
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "val_precision": round(val_metrics["precision"], 5),
            "val_recall": round(val_metrics["recall"], 5),
            "val_f1": round(val_metrics["f1"], 5),
            "val_roc_auc": round(val_metrics["roc_auc"], 5) if val_metrics["roc_auc"] is not None else None,
            "epoch_sec": round(ep_time, 2),
        }
        history.append(record)
        print(
            f"[{kind}] Epoch {epoch:02d}/{train_cfg.epochs:02d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_auc={val_metrics['roc_auc']} ({ep_time:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= train_cfg.patience:
                print(f"[{kind}] Early stopping triggered at epoch {epoch}")
                break

    total_train_sec = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit temperature scaling on validation set
    _, val_raw_metrics, val_y, val_logits, _ = evaluate_model(model, kind, val_loader, device)
    calib = fit_temperature_scaling(val_logits, val_y)
    temperature = calib["temperature"]
    _, val_cal_metrics, _, _, _ = evaluate_model(model, kind, val_loader, device, temperature=temperature)

    # Evaluate on held-out test set if provided
    test_metrics: Optional[Dict[str, Any]] = None
    test_preds: Optional[Dict[str, Any]] = None
    if test_loader is not None and len(test_loader.dataset) > 0:
        _, test_metrics, test_y, test_logits, test_probs = evaluate_model(
            model, kind, test_loader, device, temperature=temperature
        )
        test_preds = {
            "y_true": test_y.tolist(),
            "y_logits": test_logits.tolist(),
            "y_probs": test_probs.tolist(),
        }
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            experiment_dir / f"{kind}_confusion_matrix.png",
            title=f"{kind} — Test Confusion Matrix",
        )

    # Save training curve plot
    plot_training_curves(
        history,
        experiment_dir / f"{kind}_training_curves.png",
        title=f"{kind}",
    )

    # Save checkpoint
    ckpt_payload = {
        "model_kind": kind,
        "state_dict": model.state_dict(),
        "model_config": model_cfg.__dict__,
        "training_config": train_cfg.__dict__,
        "temperature": temperature,
        "calibration": calib,
        "val_metrics": val_cal_metrics,
        "test_metrics": test_metrics,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "training_time_sec": round(total_train_sec, 2),
    }
    torch.save(ckpt_payload, checkpoint_path)

    result_summary = {
        "model_kind": kind,
        "checkpoint_path": str(checkpoint_path),
        "num_parameters": ckpt_payload["num_parameters"],
        "checkpoint_size_mb": round(checkpoint_path.stat().st_size / (1024 * 1024), 2),
        "training_time_sec": round(total_train_sec, 2),
        "epochs_completed": len(history),
        "seed": train_cfg.seed,
        "calibration": calib,
        "val_metrics_raw": val_raw_metrics,
        "val_metrics_calibrated": val_cal_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    (experiment_dir / f"{kind}_results.json").write_text(
        json.dumps(result_summary, indent=2), encoding="utf-8"
    )
    if test_preds is not None:
        (experiment_dir / f"{kind}_test_predictions.json").write_text(
            json.dumps(test_preds), encoding="utf-8"
        )
    return result_summary
