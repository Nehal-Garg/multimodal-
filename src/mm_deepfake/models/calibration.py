"""Confidence calibration (Temperature Scaling), Brier Score, Reliability Diagrams, and Abstention."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, f1_score


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def binary_entropy(prob: float) -> float:
    """Normalized predictive Shannon entropy in [0, 1] (bits)."""
    p = float(np.clip(prob, 1e-7, 1.0 - 1e-7))
    return float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) for binary probabilities."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if probs.size == 0:
        return 0.0
    confidences = np.maximum(probs, 1.0 - probs)
    predictions = (probs >= 0.5).astype(np.float64)
    accuracies = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            acc_bin = float(np.mean(accuracies[mask]))
            conf_bin = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / float(probs.size)) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if probs.size == 0:
        return 0.0
    return float(brier_score_loss(labels, np.clip(probs, 0.0, 1.0)))


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> Dict[str, float]:
    """Fit optimal scalar temperature T > 0 minimizing validation negative log-likelihood."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.float64)

    def nll(temp: float) -> float:
        p = np.clip(sigmoid_np(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))

    p_before = sigmoid_np(logits)
    ece_before = compute_ece(p_before, labels)
    brier_before = compute_brier(p_before, labels)
    nll_before = nll(1.0)

    res = minimize_scalar(nll, bounds=(0.2, 6.0), method="bounded")
    best_t = float(res.x)
    p_after = sigmoid_np(logits / best_t)
    ece_after = compute_ece(p_after, labels)
    brier_after = compute_brier(p_after, labels)
    nll_after = nll(best_t)

    return {
        "temperature": round(best_t, 5),
        "nll_before": round(nll_before, 5),
        "nll_after": round(nll_after, 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "brier_before": round(brier_before, 5),
        "brier_after": round(brier_after, 5),
    }


def fit_validation_threshold(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
    """Select binary decision threshold on validation set ONLY maximizing F1 score."""
    probs = np.asarray(val_probs, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int32)
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.25, 0.75, 51):
        score = float(f1_score(labels, (probs >= th).astype(np.int32), zero_division=0))
        if score > best_f1 + 1e-6 or (abs(score - best_f1) <= 1e-6 and abs(th - 0.5) < abs(best_th - 0.5)):
            best_f1 = score
            best_th = float(th)
    return round(best_th, 3)


def plot_reliability_diagram(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    labels: np.ndarray,
    out_path: Path,
    title: str = "Calibration Reliability Diagram (Test Set)",
    n_bins: int = 8,
) -> Path:
    """Plot calibration reliability curve before vs after validation-fitted Temperature Scaling."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(labels, dtype=np.float64)
    p_raw = np.asarray(probs_raw, dtype=np.float64)
    p_cal = np.asarray(probs_cal, dtype=np.float64)

    def _bin_stats(p: np.ndarray) -> Tuple[list[float], list[float]]:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys = [], []
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (p > lo) & (p <= hi) if i > 0 else (p >= lo) & (p <= hi)
            if np.any(mask):
                xs.append(float(np.mean(p[mask])))
                ys.append(float(np.mean(y[mask])))
        return xs, ys

    rx, ry = _bin_stats(p_raw)
    cx, cy = _bin_stats(p_cal)

    ece_raw = compute_ece(p_raw, y)
    ece_cal = compute_ece(p_cal, y)
    br_raw = compute_brier(p_raw, y)
    br_cal = compute_brier(p_cal, y)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.2, label="Perfect Calibration")
    ax.plot(rx, ry, marker="s", lw=2, color="#dc2626", label=f"Uncalibrated (ECE={ece_raw:.4f}, Brier={br_raw:.4f})")
    ax.plot(cx, cy, marker="o", lw=2.2, color="#2563eb", label=f"Temp-Scaled (ECE={ece_cal:.4f}, Brier={br_cal:.4f})")
    ax.set_xlabel("Mean Predicted P(Fake)")
    ax.set_ylabel("Empirical Fraction of Fakes")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def calibrate_and_decide(
    logit: float,
    temperature: float = 1.0,
    abstention_threshold: float = 0.65,
    mc_std: float = 0.0,
    decision_threshold: float = 0.5,
) -> Dict[str, float | str | bool]:
    """Produce calibrated probability, confidence, entropy uncertainty, and verdict/abstention."""
    prob_fake = float(sigmoid_np(np.array([logit / max(temperature, 1e-3)]))[0])
    confidence = float(max(prob_fake, 1.0 - prob_fake))
    uncertainty_entropy = binary_entropy(prob_fake)
    abstain = confidence < abstention_threshold or mc_std > 0.18

    if abstain:
        verdict = "UNCERTAIN (ABSTAIN)"
    elif prob_fake >= decision_threshold:
        verdict = "FAKE"
    else:
        verdict = "REAL"

    return {
        "prob_fake": prob_fake,
        "prob_real": 1.0 - prob_fake,
        "confidence": confidence,
        "uncertainty_entropy": uncertainty_entropy,
        "mc_std": float(mc_std),
        "abstained": bool(abstain),
        "verdict": verdict,
        "temperature": float(temperature),
        "decision_threshold": float(decision_threshold),
        "abstention_threshold": float(abstention_threshold),
    }


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    audio: torch.Tensor | None,
    video: torch.Tensor | None,
    n_passes: int = 5,
    temperature: float = 1.0,
) -> Tuple[float, float]:
    """Estimate epistemic uncertainty via Monte Carlo Dropout forward passes."""
    was_training = model.training
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    probs = []
    logits = []
    for _ in range(n_passes):
        if audio is not None and video is not None:
            out = model(audio=audio, video=video)
        elif audio is not None:
            out = model(audio=audio, video=None)
        else:
            out = model(audio=None, video=video)
        lg = float(out["logit"].mean().item())
        logits.append(lg)
        probs.append(float(sigmoid_np(np.array([lg / max(temperature, 1e-3)]))[0]))

    model.train(was_training)
    return float(np.mean(logits)), float(np.std(probs))
