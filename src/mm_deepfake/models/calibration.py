"""Confidence calibration (Temperature Scaling), uncertainty estimation, and selective abstention."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar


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


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> Dict[str, float]:
    """Fit optimal scalar temperature T > 0 minimizing validation negative log-likelihood."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.float64)

    def nll(temp: float) -> float:
        p = np.clip(sigmoid_np(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))

    ece_before = compute_ece(sigmoid_np(logits), labels)
    nll_before = nll(1.0)
    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    best_t = float(res.x)
    ece_after = compute_ece(sigmoid_np(logits / best_t), labels)
    nll_after = nll(best_t)
    return {
        "temperature": best_t,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
    }


def calibrate_and_decide(
    logit: float,
    temperature: float = 1.0,
    abstention_threshold: float = 0.65,
    mc_std: float = 0.0,
) -> Dict[str, float | str | bool]:
    """Produce calibrated probability, confidence, entropy uncertainty, and verdict/abstention."""
    prob_fake = float(sigmoid_np(np.array([logit / max(temperature, 1e-3)]))[0])
    confidence = float(max(prob_fake, 1.0 - prob_fake))
    uncertainty_entropy = binary_entropy(prob_fake)
    abstain = confidence < abstention_threshold or mc_std > 0.18

    if abstain:
        verdict = "UNCERTAIN (ABSTAIN)"
    elif prob_fake >= 0.5:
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
    # Enable dropout layers only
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
