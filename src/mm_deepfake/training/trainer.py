"""Unified training & evaluation engine for Audio, Video, Concat, Cross-Attention & Reliability-Aware models."""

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
from mm_deepfake.models.calibration import (
    fit_temperature_scaling,
    fit_validation_threshold,
    plot_reliability_diagram,
    sigmoid_np,
)
from mm_deepfake.models.fusion_models import (
    ConcatFusionNet,
    MultimodalCrossAttentionNet,
    ReliabilityAwareMultimodalNet,
)
from mm_deepfake.models.video_model import VideoDeepfakeNet
from mm_deepfake.robustness.perturbations import (
    perturb_audio_noise_tensor,
    perturb_video_compression_tensor,
)
from mm_deepfake.training.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    plot_training_curves,
)

ModelKind = Literal[
    "audio_only",
    "video_only",
    "concat_fusion",
    "cross_attention",
    "cross_attention_v2",
    "reliability_aware",
]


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
    if kind in ("cross_attention", "cross_attention_v2"):
        return MultimodalCrossAttentionNet(cfg)
    if kind == "reliability_aware":
        return ReliabilityAwareMultimodalNet(cfg)
    raise ValueError(f"Unknown model kind: {kind}")


def _is_multimodal(kind: ModelKind) -> bool:
    return kind in ("concat_fusion", "cross_attention", "cross_attention_v2", "reliability_aware")


def _forward_batch(
    model: nn.Module,
    kind: ModelKind,
    batch: Dict[str, Any],
    device: torch.device,
    audio_override: Optional[torch.Tensor] = None,
    video_override: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    audio = audio_override if audio_override is not None else batch["audio"].to(device)
    video = video_override if video_override is not None else batch["video"].to(device)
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
    threshold: float = 0.5,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Evaluate model and return (avg_loss, metrics, y_true, y_logits, y_probs, extras)."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total_loss = 0.0
    total_n = 0
    all_labels: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []
    all_audio_logits: List[np.ndarray] = []
    all_video_logits: List[np.ndarray] = []
    all_mw: List[np.ndarray] = []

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
        if "audio_logit" in out and not torch.isnan(out["audio_logit"]).any():
            all_audio_logits.append(out["audio_logit"].cpu().numpy())
        if "video_logit" in out and not torch.isnan(out["video_logit"]).any():
            all_video_logits.append(out["video_logit"].cpu().numpy())
        if "modality_weights" in out:
            all_mw.append(out["modality_weights"].cpu().numpy())

    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.float32)
    y_logits = np.concatenate(all_logits) if all_logits else np.array([], dtype=np.float32)
    y_probs = sigmoid_np(y_logits / max(temperature, 1e-3))
    avg_loss = total_loss / max(1, total_n)
    metrics = compute_classification_metrics(y_true, y_probs, threshold=threshold)

    extras: Dict[str, Any] = {}
    if all_audio_logits:
        extras["audio_logits"] = np.concatenate(all_audio_logits)
    if all_video_logits:
        extras["video_logits"] = np.concatenate(all_video_logits)
    if all_mw:
        mw = np.concatenate(all_mw, axis=0)
        extras["modality_weight_stats"] = {
            "audio_mean": round(float(mw[:, 0].mean()), 4),
            "audio_std": round(float(mw[:, 0].std()), 4),
            "audio_min": round(float(mw[:, 0].min()), 4),
            "audio_max": round(float(mw[:, 0].max()), 4),
            "video_mean": round(float(mw[:, 1].mean()), 4),
            "video_std": round(float(mw[:, 1].std()), 4),
        }
    return avg_loss, metrics, y_true, y_logits, y_probs, extras


@torch.no_grad()
def evaluate_missing_modality(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    t_audio: float = 1.0,
    t_video: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate multimodal model when either video or audio is completely absent on the test set."""
    model.eval()
    y_all, a_logits, v_logits = [], [], []
    for batch in loader:
        y_all.append(batch["label"].numpy())
        a_out = model(audio=batch["audio"].to(device), video=None)
        v_out = model(audio=None, video=batch["video"].to(device))
        a_logits.append(a_out["logit"].cpu().numpy())
        v_logits.append(v_out["logit"].cpu().numpy())

    y_true = np.concatenate(y_all)
    p_a = sigmoid_np(np.concatenate(a_logits) / max(t_audio, 1e-3))
    p_v = sigmoid_np(np.concatenate(v_logits) / max(t_video, 1e-3))
    return {
        "audio_only_missing_video": compute_classification_metrics(y_true, p_a, threshold=0.5),
        "video_only_missing_audio": compute_classification_metrics(y_true, p_v, threshold=0.5),
    }


def _make_optimizer(model: nn.Module, kind: ModelKind, lr: float, weight_decay: float, unfrozen: bool) -> torch.optim.Optimizer:
    if not unfrozen or not _is_multimodal(kind):
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
    # Differential learning rate after unfreezing: keep pretrained backbones gentle, heads adaptable
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ("stem", "layer1", "layer2", "layer3", "layer4", "spatial_features")):
            backbone_params.append(p)
        else:
            head_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.15},
            {"params": head_params, "lr": lr * 0.50},
        ],
        weight_decay=weight_decay,
    )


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
    label_smoothing: float = 0.0,
    gate_entropy_weight: float = 0.0,
    reliability_aug_prob: float = 0.0,
) -> Dict[str, Any]:
    """Train a model end-to-end with class weighting, auxiliary losses, validation calibration, and plots."""
    seed_everything(train_cfg.seed)
    device = torch.device(device_str)
    model = build_model(kind, model_cfg).to(device)

    pos_weight: Optional[torch.Tensor] = None
    if class_counts and class_counts.get(1, 0) > 0 and class_counts.get(0, 0) > 0:
        ratio = float(np.clip(float(class_counts[0]) / float(class_counts[1]), 0.25, 4.0))
        pos_weight = torch.tensor([ratio], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = _make_optimizer(model, kind, train_cfg.learning_rate, train_cfg.weight_decay, unfrozen=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_cfg.epochs), eta_min=train_cfg.learning_rate * 0.05
    )

    history: List[Dict[str, Any]] = []
    best_score = -1e9
    best_state: Optional[Dict[str, Any]] = None
    best_epoch = 0
    no_improve = 0
    t_start = time.perf_counter()

    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, train_cfg.epochs + 1):
        if unfreeze_epoch is not None and epoch == unfreeze_epoch:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = _make_optimizer(model, kind, train_cfg.learning_rate, train_cfg.weight_decay, unfrozen=True)
            rem = max(1, train_cfg.epochs - epoch + 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=rem, eta_min=train_cfg.learning_rate * 0.02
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

            # Optional smooth target labels to curb logit overconfidence
            smooth_labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing

            audio_in = batch["audio"].to(device)
            video_in = batch["video"].to(device)

            # Training-only single-modality degradation augmentation for reliability-aware training
            if reliability_aug_prob > 0.0 and kind == "reliability_aware":
                r = random.random()
                if r < reliability_aug_prob * 0.5:
                    audio_in = perturb_audio_noise_tensor(audio_in, noise_std=0.35)
                elif r < reliability_aug_prob:
                    video_in = perturb_video_compression_tensor(video_in, blur_strength=0.45)

            optimizer.zero_grad(set_to_none=True)
            out = _forward_batch(model, kind, batch, device, audio_override=audio_in, video_override=video_in)
            loss = criterion(out["logit"], smooth_labels)

            if _is_multimodal(kind):
                if "audio_logit" in out and (audio_mask >= 0.5).any():
                    m_a = audio_mask >= 0.5
                    s_a = audio_labels[m_a] * (1.0 - label_smoothing) + 0.5 * label_smoothing
                    loss = loss + 0.35 * criterion(out["audio_logit"][m_a], s_a)
                if "video_logit" in out and (video_mask >= 0.5).any():
                    m_v = video_mask >= 0.5
                    s_v = video_labels[m_v] * (1.0 - label_smoothing) + 0.5 * label_smoothing
                    loss = loss + 0.35 * criterion(out["video_logit"][m_v], s_v)
                # Mild entropy regularization on modality gate to prevent dead-modality collapse
                if gate_entropy_weight > 0.0 and "modality_weights" in out:
                    both = (audio_mask >= 0.5) & (video_mask >= 0.5)
                    if both.any():
                        w = out["modality_weights"][both].clamp(1e-6, 1.0)
                        gate_ent = -(w * torch.log(w)).sum(dim=-1).mean()
                        loss = loss - gate_entropy_weight * gate_ent

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)
        val_loss, val_metrics, _, _, _, _ = evaluate_model(model, kind, val_loader, device, pos_weight=pos_weight)
        ep_time = time.perf_counter() - ep_start

        val_auc = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else val_metrics["f1"]
        # Regularized validation selection: reward high AUC while penalizing severe val_loss overfitting
        selection_score = float(val_auc) - 0.12 * max(0.0, float(val_loss) - 0.60)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "val_precision": round(val_metrics["precision"], 5),
            "val_recall": round(val_metrics["recall"], 5),
            "val_f1": round(val_metrics["f1"], 5),
            "val_roc_auc": round(val_metrics["roc_auc"], 5) if val_metrics["roc_auc"] is not None else None,
            "val_brier": round(val_metrics["brier_score"], 5),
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

        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= train_cfg.patience:
                print(f"[{kind}] Early stopping triggered at epoch {epoch}", flush=True)
                break

    total_train_sec = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit per-branch Temperature Scaling & optimal decision threshold on VALIDATION SET ONLY
    _, val_raw_metrics, val_y, val_logits, _, val_extras = evaluate_model(model, kind, val_loader, device)
    calib_fused = fit_temperature_scaling(val_logits, val_y)
    temperature = calib_fused["temperature"]

    calib_audio = (
        fit_temperature_scaling(val_extras["audio_logits"], val_y)
        if "audio_logits" in val_extras
        else None
    )
    calib_video = (
        fit_temperature_scaling(val_extras["video_logits"], val_y)
        if "video_logits" in val_extras
        else None
    )

    val_cal_probs = sigmoid_np(val_logits / max(temperature, 1e-3))
    val_threshold = fit_validation_threshold(val_cal_probs, val_y)
    _, val_cal_metrics, _, _, _, _ = evaluate_model(
        model, kind, val_loader, device, temperature=temperature, threshold=0.5
    )
    _, val_cal_opt_metrics, _, _, _, _ = evaluate_model(
        model, kind, val_loader, device, temperature=temperature, threshold=val_threshold
    )

    # Evaluate on held-out TEST SET (never used for training, early stopping, temperature, or threshold)
    test_metrics: Optional[Dict[str, Any]] = None
    test_metrics_val_thresh: Optional[Dict[str, Any]] = None
    test_calibration: Optional[Dict[str, Any]] = None
    test_preds: Optional[Dict[str, Any]] = None
    test_mw_stats: Optional[Dict[str, Any]] = None
    missing_mod_metrics: Optional[Dict[str, Any]] = None

    if test_loader is not None and len(test_loader.dataset) > 0:
        _, test_raw_metrics, test_y, test_logits, test_raw_probs, test_extras = evaluate_model(
            model, kind, test_loader, device, temperature=1.0, threshold=0.5
        )
        _, test_metrics, _, _, test_cal_probs, _ = evaluate_model(
            model, kind, test_loader, device, temperature=temperature, threshold=0.5
        )
        _, test_metrics_val_thresh, _, _, _, _ = evaluate_model(
            model, kind, test_loader, device, temperature=temperature, threshold=val_threshold
        )
        test_mw_stats = test_extras.get("modality_weight_stats")
        test_calibration = {
            "temperature_fitted_on_val": temperature,
            "test_ece_before": round(test_raw_metrics["ece"], 5),
            "test_ece_after": round(test_metrics["ece"], 5),
            "test_brier_before": round(test_raw_metrics["brier_score"], 5),
            "test_brier_after": round(test_metrics["brier_score"], 5),
        }
        test_preds = {
            "y_true": test_y.tolist(),
            "y_logits": test_logits.tolist(),
            "y_probs_raw": test_raw_probs.tolist(),
            "y_probs": test_cal_probs.tolist(),
        }
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            experiment_dir / f"{kind}_confusion_matrix.png",
            title=f"{kind} — Test Confusion Matrix (th=0.5)",
        )
        plot_reliability_diagram(
            test_raw_probs,
            test_cal_probs,
            test_y,
            experiment_dir / f"{kind}_reliability_diagram.png",
            title=f"{kind} — Calibration Reliability Diagram (Test Set)",
        )
        if kind in ("cross_attention", "cross_attention_v2", "reliability_aware"):
            missing_mod_metrics = evaluate_missing_modality(
                model,
                test_loader,
                device,
                t_audio=calib_audio["temperature"] if calib_audio else 1.0,
                t_video=calib_video["temperature"] if calib_video else 1.0,
            )

    plot_training_curves(
        history,
        experiment_dir / f"{kind}_training_curves.png",
        title=f"{kind}",
    )

    ckpt_payload = {
        "model_kind": kind,
        "state_dict": model.state_dict(),
        "model_config": model_cfg.__dict__,
        "training_config": train_cfg.__dict__,
        "best_epoch": best_epoch,
        "temperature": temperature,
        "temperature_audio": calib_audio["temperature"] if calib_audio else 1.0,
        "temperature_video": calib_video["temperature"] if calib_video else 1.0,
        "val_decision_threshold": val_threshold,
        "calibration": calib_fused,
        "calibration_audio": calib_audio,
        "calibration_video": calib_video,
        "test_calibration": test_calibration,
        "val_metrics": val_cal_metrics,
        "val_metrics_opt_threshold": val_cal_opt_metrics,
        "test_metrics": test_metrics,
        "test_metrics_val_threshold": test_metrics_val_thresh,
        "test_modality_weights": test_mw_stats,
        "missing_modality_test_metrics": missing_mod_metrics,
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
        "best_epoch": best_epoch,
        "seed": train_cfg.seed,
        "val_decision_threshold": val_threshold,
        "calibration_val": calib_fused,
        "calibration_audio_val": calib_audio,
        "calibration_video_val": calib_video,
        "calibration_test": test_calibration,
        "val_metrics_raw": val_raw_metrics,
        "val_metrics_calibrated": val_cal_metrics,
        "val_metrics_opt_threshold": val_cal_opt_metrics,
        "test_metrics": test_metrics,
        "test_metrics_val_threshold": test_metrics_val_thresh,
        "test_modality_weights": test_mw_stats,
        "missing_modality_test_metrics": missing_mod_metrics,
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
