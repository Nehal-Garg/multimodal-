"""Evaluation metrics and publication-quality plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from mm_deepfake.models.calibration import compute_brier, compute_ece


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float | list]:
    """Compute binary classification metrics cleanly handling edge cases."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred)) if y_true.size else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0)) if y_true.size else 0.0
    rec = float(recall_score(y_true, y_pred, zero_division=0)) if y_true.size else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0)) if y_true.size else 0.0

    if len(np.unique(y_true)) >= 2:
        auc = float(roc_auc_score(y_true, y_prob))
    else:
        auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ece = compute_ece(y_prob, y_true)
    brier = compute_brier(y_prob, y_true)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc if not np.isnan(auc) else None,
        "ece": ece,
        "brier_score": brier,
        "threshold": float(threshold),
        "confusion_matrix": cm.tolist(),
        "num_samples": int(y_true.size),
    }


def plot_training_curves(
    history: List[Dict[str, float]],
    out_path: Path,
    title: str = "Training & Validation Curves",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_f1"] for h in history]
    val_auc = [h["val_roc_auc"] if h["val_roc_auc"] is not None else 0.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss", color="#2563eb")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss", color="#dc2626")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_f1, marker="o", label="Val F1", color="#059669")
    axes[1].plot(epochs, val_auc, marker="^", label="Val ROC-AUC", color="#7c3aed")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title(f"{title} — Validation Metrics")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray | list,
    out_path: Path,
    title: str = "Confusion Matrix",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=np.int32)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Real (0)", "Fake (1)"],
        yticklabels=["Real (0)", "Fake (1)"],
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_comparison(
    curves: Dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "ROC Curve Comparison (Test Set)",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    colors = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed"]
    for idx, (label, (y_true, y_prob)) in enumerate(curves.items()):
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, color=colors[idx % len(colors)], label=f"{label} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
