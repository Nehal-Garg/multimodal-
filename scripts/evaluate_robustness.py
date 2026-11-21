"""Phase 8: Run real robustness & reliability experiments on the trained multimodal model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import CHECKPOINTS_DIR, EXPERIMENTS_DIR, SPLITS_DIR, AudioConfig, ModelConfig, VideoConfig
from mm_deepfake.data.dataset import MultimodalFeatureDataset, multimodal_collate_fn
from mm_deepfake.models.fusion_models import MultimodalCrossAttentionNet
from mm_deepfake.robustness.perturbations import evaluate_robustness_suite


def main() -> None:
    ckpt_path = CHECKPOINTS_DIR / "multimodal_cross_attention.pt"
    test_csv = SPLITS_DIR / "test.csv"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")
    if not test_csv.exists():
        raise FileNotFoundError(f"Test split manifest not found: {test_csv}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    cfg.use_pretrained = False
    model = MultimodalCrossAttentionNet(cfg)
    model.load_state_dict(ckpt["state_dict"])
    temperature = float(ckpt.get("temperature", 1.0))

    test_ds = MultimodalFeatureDataset(test_csv, AudioConfig(), VideoConfig(), augment=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn)

    results = evaluate_robustness_suite(
        model=model,
        test_loader=test_loader,
        temperature=temperature,
        abstention_threshold=0.65,
        device_str="cpu",
    )

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS_DIR / "robustness_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Bar plot comparing Accuracy, F1, ROC-AUC across conditions
    labels = list(results.keys())
    accs = [results[k]["accuracy"] for k in labels]
    f1s = [results[k]["f1"] for k in labels]
    aucs = [results[k]["roc_auc"] or 0.0 for k in labels]

    x = range(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar([i - w for i in x], accs, width=w, label="Accuracy", color="#2563eb")
    ax.bar(x, f1s, width=w, label="F1-Score", color="#059669")
    ax.bar([i + w for i in x], aucs, width=w, label="ROC-AUC", color="#7c3aed")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Multimodal Cross-Attention Robustness Under Audio/Video Perturbations")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(EXPERIMENTS_DIR / "robustness_chart.png", dpi=150)
    plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
