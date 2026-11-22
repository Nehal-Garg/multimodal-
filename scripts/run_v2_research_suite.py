"""Paper-Ready Validation & Research Extension Suite (v2).

Preserves v1 baselines (audio_only, video_only, concat_fusion, cross_attention_v1),
trains:
  1) cross_attention_v2 (controlled fix for v1 overfitting & gate collapse)
  2) reliability_aware (Section 11 research extension with real input quality descriptors)
and runs:
  - Validation + Held-Out Test ablation & calibration (ECE + Brier + Reliability Diagrams)
  - Missing-modality test-set evaluation
  - True raw-media signal/codec robustness comparison (concat vs cross_attention_v2 vs reliability_aware)
  - Separated Preprocessing / Model-Only (30 runs) / End-to-End / Full-XAI ONNX CPU benchmarks
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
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
from mm_deepfake.models.calibration import (
    compute_brier,
    compute_ece,
    fit_temperature_scaling,
    plot_reliability_diagram,
    sigmoid_np,
)
from mm_deepfake.models.fusion_models import (
    ConcatFusionNet,
    MultimodalCrossAttentionNet,
    ReliabilityAwareMultimodalNet,
)
from mm_deepfake.optimization.onnx_export import (
    benchmark_all_runtimes,
    export_multimodal_onnx,
    quantize_onnx_int8,
)
from mm_deepfake.robustness.perturbations import (
    build_raw_media_perturbation_cache,
    evaluate_model_on_raw_perturbations,
)
from mm_deepfake.training.metrics import compute_classification_metrics, plot_roc_comparison
from mm_deepfake.training.trainer import evaluate_missing_modality, evaluate_model, train_model


def _audit_existing_v1_checkpoint(
    name: str,
    kind: str,
    ckpt_path: Path,
    val_loader: DataLoader,
    test_loader: DataLoader,
) -> Dict[str, Any]:
    """Re-evaluate an existing v1 checkpoint cleanly on val & test to compute Brier, raw/cal ECE, and missing modality."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    cfg.use_pretrained = False

    from mm_deepfake.training.trainer import build_model

    model = build_model(kind, cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    device = torch.device("cpu")

    _, val_raw_m, val_y, val_logits, _, val_ex = evaluate_model(model, kind, val_loader, device)
    cal_val = fit_temperature_scaling(val_logits, val_y)
    t_val = cal_val["temperature"]
    _, val_cal_m, _, _, _, _ = evaluate_model(model, kind, val_loader, device, temperature=t_val)

    _, te_raw_m, te_y, te_logits, te_raw_p, te_ex = evaluate_model(model, kind, test_loader, device, temperature=1.0)
    _, te_cal_m, _, _, te_cal_p, _ = evaluate_model(model, kind, test_loader, device, temperature=t_val)

    missing_m = None
    if kind in ("cross_attention",):
        cal_a = fit_temperature_scaling(val_ex["audio_logits"], val_y) if "audio_logits" in val_ex else None
        cal_v = fit_temperature_scaling(val_ex["video_logits"], val_y) if "video_logits" in val_ex else None
        missing_m = evaluate_missing_modality(
            model, test_loader, device,
            t_audio=cal_a["temperature"] if cal_a else 1.0,
            t_video=cal_v["temperature"] if cal_v else 1.0,
        )

    return {
        "name": name,
        "checkpoint_path": str(ckpt_path),
        "num_parameters": int(ckpt.get("num_parameters", sum(p.numel() for p in model.parameters()))),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "training_time_sec": ckpt.get("training_time_sec"),
        "temperature": t_val,
        "calibration_val": cal_val,
        "calibration_test": {
            "test_ece_before": round(te_raw_m["ece"], 5),
            "test_ece_after": round(te_cal_m["ece"], 5),
            "test_brier_before": round(te_raw_m["brier_score"], 5),
            "test_brier_after": round(te_cal_m["brier_score"], 5),
        },
        "val_metrics": val_cal_m,
        "test_metrics": te_cal_m,
        "test_modality_weights": te_ex.get("modality_weight_stats"),
        "missing_modality_test_metrics": missing_m,
        "y_true": te_y,
        "y_probs": te_cal_p,
        "y_probs_raw": te_raw_p,
    }


def main() -> None:
    audio_cfg = AudioConfig()
    video_cfg = VideoConfig()
    model_cfg = ModelConfig(video_backbone="mobilenet_v3_small", dropout=0.35)
    train_cfg = TrainingConfig(seed=42, batch_size=12, epochs=8, learning_rate=3e-4, weight_decay=2e-4, patience=5)

    train_ds = MultimodalFeatureDataset(SPLITS_DIR / "train.csv", audio_cfg, video_cfg, augment=True, modality_dropout_prob=0.18)
    val_ds = MultimodalFeatureDataset(SPLITS_DIR / "val.csv", audio_cfg, video_cfg, augment=False)
    test_ds = MultimodalFeatureDataset(SPLITS_DIR / "test.csv", audio_cfg, video_cfg, augment=False)

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True, num_workers=0, collate_fn=multimodal_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn)

    print("==================== STEP 1: AUDIT PRESERVED V1 BASELINES ====================", flush=True)
    v1_specs = [
        ("audio_only", "audio_only", CHECKPOINTS_DIR / "audio_only.pt"),
        ("video_only", "video_only", CHECKPOINTS_DIR / "video_only.pt"),
        ("concat_fusion", "concat_fusion", CHECKPOINTS_DIR / "concat_fusion.pt"),
        ("cross_attention_v1", "cross_attention", CHECKPOINTS_DIR / "multimodal_cross_attention.pt"),
    ]
    all_models: Dict[str, Any] = {}
    roc_curves: Dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, kind, path in v1_specs:
        res = _audit_existing_v1_checkpoint(name, kind, path, val_loader, test_loader)
        roc_curves[name] = (res.pop("y_true"), res.pop("y_probs"))
        res.pop("y_probs_raw")
        all_models[name] = res
        tm = res["test_metrics"]
        print(
            f"[v1 audit] {name:20s} | val_auc={res['val_metrics']['roc_auc']:.4f} | "
            f"test_acc={tm['accuracy']:.4f} test_f1={tm['f1']:.4f} test_auc={tm['roc_auc']:.4f} "
            f"ece={tm['ece']:.4f} brier={tm['brier_score']:.4f}",
            flush=True,
        )

    print("\n==================== STEP 2: TRAIN cross_attention_v2 (REGULARIZED) ====================", flush=True)
    ca_v2_ckpt = CHECKPOINTS_DIR / "cross_attention_v2.pt"
    ca_v2_res = train_model(
        kind="cross_attention_v2",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        checkpoint_path=ca_v2_ckpt,
        experiment_dir=EXPERIMENTS_DIR,
        class_counts=train_ds.get_class_counts(),
        device_str="cpu",
        unfreeze_epoch=4,
        label_smoothing=0.05,
        gate_entropy_weight=0.03,
        reliability_aug_prob=0.0,
    )
    all_models["cross_attention_v2"] = {
        "name": "cross_attention_v2",
        "checkpoint_path": str(ca_v2_ckpt),
        "num_parameters": ca_v2_res["num_parameters"],
        "checkpoint_size_mb": ca_v2_res["checkpoint_size_mb"],
        "training_time_sec": ca_v2_res["training_time_sec"],
        "best_epoch": ca_v2_res["best_epoch"],
        "temperature": ca_v2_res["calibration_val"]["temperature"],
        "val_decision_threshold": ca_v2_res["val_decision_threshold"],
        "calibration_val": ca_v2_res["calibration_val"],
        "calibration_test": ca_v2_res["calibration_test"],
        "val_metrics": ca_v2_res["val_metrics_calibrated"],
        "test_metrics": ca_v2_res["test_metrics"],
        "test_metrics_val_threshold": ca_v2_res["test_metrics_val_threshold"],
        "test_modality_weights": ca_v2_res["test_modality_weights"],
        "missing_modality_test_metrics": ca_v2_res["missing_modality_test_metrics"],
    }
    p_ca2 = json.loads((EXPERIMENTS_DIR / "cross_attention_v2_test_predictions.json").read_text())
    roc_curves["cross_attention_v2"] = (np.array(p_ca2["y_true"]), np.array(p_ca2["y_probs"]))

    print("\n==================== STEP 3: TRAIN reliability_aware (RESEARCH EXTENSION) ====================", flush=True)
    rel_ckpt = CHECKPOINTS_DIR / "reliability_aware_fusion.pt"
    rel_res = train_model(
        kind="reliability_aware",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        checkpoint_path=rel_ckpt,
        experiment_dir=EXPERIMENTS_DIR,
        class_counts=train_ds.get_class_counts(),
        device_str="cpu",
        unfreeze_epoch=4,
        label_smoothing=0.05,
        gate_entropy_weight=0.03,
        reliability_aug_prob=0.28,
    )
    all_models["reliability_aware"] = {
        "name": "reliability_aware",
        "checkpoint_path": str(rel_ckpt),
        "num_parameters": rel_res["num_parameters"],
        "checkpoint_size_mb": rel_res["checkpoint_size_mb"],
        "training_time_sec": rel_res["training_time_sec"],
        "best_epoch": rel_res["best_epoch"],
        "temperature": rel_res["calibration_val"]["temperature"],
        "val_decision_threshold": rel_res["val_decision_threshold"],
        "calibration_val": rel_res["calibration_val"],
        "calibration_test": rel_res["calibration_test"],
        "val_metrics": rel_res["val_metrics_calibrated"],
        "test_metrics": rel_res["test_metrics"],
        "test_metrics_val_threshold": rel_res["test_metrics_val_threshold"],
        "test_modality_weights": rel_res["test_modality_weights"],
        "missing_modality_test_metrics": rel_res["missing_modality_test_metrics"],
    }
    p_rel = json.loads((EXPERIMENTS_DIR / "reliability_aware_test_predictions.json").read_text())
    roc_curves["reliability_aware"] = (np.array(p_rel["y_true"]), np.array(p_rel["y_probs"]))

    # Save updated ablation summary + ROC comparison + markdown table
    plot_roc_comparison(roc_curves, EXPERIMENTS_DIR / "roc_comparison.png", title="ROC Curve Comparison (AVLips v1.0 Held-Out Test Set)")

    ablation_summary = {
        "seed": train_cfg.seed,
        "dataset_splits": {
            "dataset": "AVLips v1.0 (600-clip balanced subset of 7,602 official paired clips)",
            "split_type": "clip-disjoint (speaker IDs unavailable in AVLips metadata; 0 test overlaps)",
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
            "train_class_counts": train_ds.get_class_counts(),
        },
        "model_config": model_cfg.__dict__,
        "training_config": train_cfg.__dict__,
        "models": all_models,
    }
    (EXPERIMENTS_DIR / "ablation_summary.json").write_text(json.dumps(ablation_summary, indent=2), encoding="utf-8")

    lines = [
        "# Complete Ablation & Model Comparison (Validation & Held-Out Test Set)",
        "",
        "| Model | Params | Val AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test ECE | Test Brier | Audio/Video Gate Mean |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for name, m in all_models.items():
        vm = m["val_metrics"]
        tm = m["test_metrics"]
        mw = m.get("test_modality_weights")
        mw_s = f"{mw['audio_mean']*100:.1f}% / {mw['video_mean']*100:.1f}%" if mw else "N/A"
        lines.append(
            f"| `{name}` | {m['num_parameters']:,} | {vm['roc_auc']:.4f} | {tm['accuracy']*100:.2f}% | "
            f"{tm['precision']*100:.2f}% | {tm['recall']*100:.2f}% | {tm['f1']:.4f} | {tm['roc_auc']:.4f} | "
            f"{tm['ece']:.4f} | {tm['brier_score']:.4f} | {mw_s} |"
        )
    (EXPERIMENTS_DIR / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)

    # ==================== STEP 4: TRUE SIGNAL/CODEC ROBUSTNESS COMPARISON ====================
    print("\n==================== STEP 4: TRUE RAW-MEDIA SIGNAL/CODEC ROBUSTNESS ====================", flush=True)
    raw_cache = build_raw_media_perturbation_cache(SPLITS_DIR / "test.csv", audio_cfg, video_cfg, max_samples=90)

    def _load_ckpt_model(kind_cls, ckpt_p: Path):
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        c = ModelConfig(**ck["model_config"]); c.use_pretrained = False
        mdl = kind_cls(c).eval()
        mdl.load_state_dict(ck["state_dict"])
        return mdl, float(ck.get("temperature", 1.0))

    m_concat, t_concat = _load_ckpt_model(ConcatFusionNet, CHECKPOINTS_DIR / "concat_fusion.pt")
    m_ca2, t_ca2 = _load_ckpt_model(MultimodalCrossAttentionNet, ca_v2_ckpt)
    m_rel, t_rel = _load_ckpt_model(ReliabilityAwareMultimodalNet, rel_ckpt)

    rob_concat = evaluate_model_on_raw_perturbations(m_concat, raw_cache, temperature=t_concat)
    rob_ca2 = evaluate_model_on_raw_perturbations(m_ca2, raw_cache, temperature=t_ca2)
    rob_rel = evaluate_model_on_raw_perturbations(m_rel, raw_cache, temperature=t_rel)

    robustness_full = {
        "methodology": "True signal-level & codec-level perturbations applied to all 90 raw AVLips v1.0 held-out test .wav/.mp4 files without altering ground-truth labels.",
        "primary_model": "reliability_aware",
        "conditions": rob_rel,
        "comparison": {
            "concat_fusion": rob_concat,
            "cross_attention_v2": rob_ca2,
            "reliability_aware": rob_rel,
        },
    }
    (EXPERIMENTS_DIR / "robustness_results.json").write_text(json.dumps(robustness_full, indent=2), encoding="utf-8")

    # Plot comparative robustness ROC-AUC chart (concat vs cross_attention_v2 vs reliability_aware)
    conds = list(rob_rel.keys())
    x = np.arange(len(conds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - w, [rob_concat[c]["roc_auc"] for c in conds], width=w, label="Concat Fusion", color="#38bdf8")
    ax.bar(x, [rob_ca2[c]["roc_auc"] for c in conds], width=w, label="Cross-Attention v2", color="#a78bfa")
    ax.bar(x + w, [rob_rel[c]["roc_auc"] for c in conds], width=w, label="Reliability-Aware Fusion", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Held-Out Test ROC-AUC")
    ax.set_title("True Signal/Codec Robustness Comparison (90 Raw AVLips Test Clips)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(EXPERIMENTS_DIR / "robustness_chart.png", dpi=150)
    plt.close(fig)

    # ==================== STEP 5: SEPARATED ONNX & END-TO-END LATENCY BENCHMARKS ====================
    print("\n==================== STEP 5: ONNX EXPORT & SEPARATED LATENCY BENCHMARKS ====================", flush=True)
    # Export primary reliability-aware model to ONNX FP32 + INT8
    onnx_fp32 = CHECKPOINTS_DIR / "reliability_aware_fusion.onnx"
    onnx_int8 = CHECKPOINTS_DIR / "reliability_aware_fusion_int8.onnx"
    export_multimodal_onnx(m_rel, onnx_fp32)
    q_path = quantize_onnx_int8(onnx_fp32, onnx_int8)

    import pandas as pd
    te_df = pd.read_csv(SPLITS_DIR / "test.csv")
    sample_clip = Path(te_df.iloc[0]["video_path"])
    # Prefer fake_611.mp4 if in test set for direct consistency with walkthrough
    cand = te_df[te_df["sample_id"] == "avlips_1_fake_611"]
    if len(cand) > 0:
        sample_clip = Path(cand.iloc[0]["video_path"])

    opt_report = benchmark_all_runtimes(
        model=m_rel,
        pt_checkpoint_path=rel_ckpt,
        onnx_fp32_path=onnx_fp32,
        onnx_int8_path=q_path,
        test_loader=test_loader,
        temperature=t_rel,
        num_latency_runs=30,
        warmup_runs=5,
        sample_media_path=sample_clip,
    )
    opt_report["benchmarked_model"] = "reliability_aware"
    (EXPERIMENTS_DIR / "optimization_benchmarks.json").write_text(json.dumps(opt_report, indent=2), encoding="utf-8")
    print("[v2 suite] ALL EXPERIMENTS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
