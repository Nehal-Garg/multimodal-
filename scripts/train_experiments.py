"""Phases 4, 5, 6, 12: Train & compare Audio-only, Video-only, Concat Fusion, and Cross-Attention Fusion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import (
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    SPLITS_DIR,
    AudioConfig,
    ModelConfig,
    TrainingConfig,
    VideoConfig,
)
from mm_deepfake.data.dataset import MultimodalFeatureDataset, multimodal_collate_fn
from mm_deepfake.training.metrics import plot_roc_comparison
from mm_deepfake.training.trainer import ModelKind, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal deepfake detection training & ablation experiments.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-backbone", choices=["mobilenet_v3_small", "efficientnet_b0"], default="mobilenet_v3_small")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["audio_only", "video_only", "concat_fusion", "cross_attention"],
        choices=["audio_only", "video_only", "concat_fusion", "cross_attention"],
    )
    args = parser.parse_args()

    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "val.csv"
    test_csv = SPLITS_DIR / "test.csv"
    for p in (train_csv, val_csv, test_csv):
        if not p.exists():
            raise FileNotFoundError(f"Split manifest missing: {p}. Run scripts/prepare_dataset.py first.")

    audio_cfg = AudioConfig()
    video_cfg = VideoConfig()
    model_cfg = ModelConfig(video_backbone=args.video_backbone)
    train_cfg = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
    )

    train_ds = MultimodalFeatureDataset(train_csv, audio_cfg, video_cfg, augment=True, modality_dropout_prob=0.1)
    val_ds = MultimodalFeatureDataset(val_csv, audio_cfg, video_cfg, augment=False)
    test_ds = MultimodalFeatureDataset(test_csv, audio_cfg, video_cfg, augment=False)

    print(
        f"[experiment] Loaded splits | train={len(train_ds)} ({train_ds.get_class_counts()}) "
        f"val={len(val_ds)} test={len(test_ds)}"
    )

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True, num_workers=0, collate_fn=multimodal_collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn
    )

    ckpt_names = {
        "audio_only": "audio_only.pt",
        "video_only": "video_only.pt",
        "concat_fusion": "concat_fusion.pt",
        "cross_attention": "multimodal_cross_attention.pt",
    }

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "dataset_splits": {
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
            "train_class_counts": train_ds.get_class_counts(),
        },
        "model_config": model_cfg.__dict__,
        "training_config": train_cfg.__dict__,
        "models": {},
    }

    roc_curves = {}
    for kind in args.models:
        k: ModelKind = kind
        print(f"\n==================== TRAINING: {k} ====================")
        res = train_model(
            kind=k,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            checkpoint_path=CHECKPOINTS_DIR / ckpt_names[k],
            experiment_dir=EXPERIMENTS_DIR,
            class_counts=train_ds.get_class_counts(),
            device_str="cpu",
            unfreeze_epoch=max(3, args.epochs // 2),
        )
        summary["models"][k] = {
            "num_parameters": res["num_parameters"],
            "checkpoint_size_mb": res["checkpoint_size_mb"],
            "training_time_sec": res["training_time_sec"],
            "epochs_completed": res["epochs_completed"],
            "temperature": round(res["calibration"]["temperature"], 4),
            "val_metrics": res["val_metrics_calibrated"],
            "test_metrics": res["test_metrics"],
        }
        pred_file = EXPERIMENTS_DIR / f"{k}_test_predictions.json"
        if pred_file.exists():
            preds = json.loads(pred_file.read_text(encoding="utf-8"))
            roc_curves[k] = (np.array(preds["y_true"]), np.array(preds["y_probs"]))

    if roc_curves:
        plot_roc_comparison(roc_curves, EXPERIMENTS_DIR / "roc_comparison.png")

    (EXPERIMENTS_DIR / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Markdown comparison table
    lines = [
        "# Ablation & Model Comparison (Test Set)",
        "",
        "| Model | Params | Size (MB) | Train Time (s) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | ECE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, m in summary["models"].items():
        tm = m["test_metrics"] or {}
        auc_s = f"{tm['roc_auc']:.4f}" if tm.get("roc_auc") is not None else "N/A"
        lines.append(
            f"| `{k}` | {m['num_parameters']:,} | {m['checkpoint_size_mb']:.2f} | {m['training_time_sec']:.1f} | "
            f"{tm.get('accuracy', 0):.4f} | {tm.get('precision', 0):.4f} | {tm.get('recall', 0):.4f} | "
            f"{tm.get('f1', 0):.4f} | {auc_s} | {tm.get('ece', 0):.4f} |"
        )
    (EXPERIMENTS_DIR / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
