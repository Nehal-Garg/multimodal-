"""Inject verified experimental results from experiments/*.json into research/paper_draft.md."""

from __future__ import annotations

import json
from pathlib import Path


def fmt_pct(v) -> str:
    return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "N/A"


def fmt_f(v, d: int = 4) -> str:
    return f"{v:.{d}f}" if isinstance(v, (int, float)) else "N/A"


def main() -> None:
    exp_dir = Path("experiments")
    paper_path = Path("research/paper_draft.md")
    if not paper_path.exists():
        raise FileNotFoundError(paper_path)

    ablation_p = exp_dir / "ablation_summary.json"
    robust_p = exp_dir / "robustness_results.json"
    opt_p = exp_dir / "optimization_benchmarks.json"

    sections = ["## 6. Experimental Results & Ablation Study\n"]

    if ablation_p.exists():
        ab = json.loads(ablation_p.read_text(encoding="utf-8"))
        sp = ab.get("dataset_splits", {})
        sections.append("### 6.1 Model Comparison & Ablation (AVLips v1.0 Held-Out Test Set)\n")
        sections.append(
            f"All four models were trained with seed `{ab.get('seed')}` on identical identity-disjoint splits "
            f"(train={sp.get('train_samples')}, val={sp.get('val_samples')}, test={sp.get('test_samples')}).\n"
        )
        sections.append(
            "| Model | Parameters | Size (MB) | Train Time (s) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | ECE |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for name, m in ab.get("models", {}).items():
            tm = m.get("test_metrics") or {}
            sections.append(
                f"| `{name}` | {m['num_parameters']:,} | {m['checkpoint_size_mb']:.2f} | "
                f"{m['training_time_sec']:.1f} | {fmt_pct(tm.get('accuracy'))} | {fmt_pct(tm.get('precision'))} | "
                f"{fmt_pct(tm.get('recall'))} | {fmt_pct(tm.get('f1'))} | {fmt_f(tm.get('roc_auc'))} | "
                f"{fmt_f(tm.get('ece'))} |"
            )
        sections.append("")

    if robust_p.exists():
        rob = json.loads(robust_p.read_text(encoding="utf-8"))
        sections.append("### 6.2 Robustness & Selective Abstention Analysis\n")
        sections.append(
            "| Condition | Accuracy | F1-Score | ROC-AUC | Δ AUC vs Clean | ECE | Coverage (≥0.65) | Selective Acc |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for cond, r in rob.items():
            sections.append(
                f"| `{cond}` | {fmt_pct(r.get('accuracy'))} | {fmt_pct(r.get('f1'))} | "
                f"{fmt_f(r.get('roc_auc'))} | {fmt_f(r.get('auc_drop_vs_clean'))} | "
                f"{fmt_f(r.get('ece'))} | {fmt_pct(r.get('selective_coverage'))} | "
                f"{fmt_pct(r.get('selective_accuracy'))} |"
            )
        sections.append("")

    if opt_p.exists():
        opt = json.loads(opt_p.read_text(encoding="utf-8"))
        sections.append("### 6.3 CPU Inference Optimization (PyTorch FP32 vs ONNX FP32 vs ONNX INT8)\n")
        sections.append(
            f"Benchmarked on `{opt.get('device')}` for {opt.get('clip_duration_sec')}s audio + "
            f"{opt.get('video_frames_per_clip')} video frames per clip:\n"
        )
        sections.append(
            "| Runtime | Model Size (MB) | Mean Latency (ms) | P95 Latency (ms) | Throughput (clips/s) | Test Acc | Test ROC-AUC |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for label, key in [
            ("PyTorch FP32 (CPU)", "pytorch_fp32"),
            ("ONNX Runtime FP32 (CPU)", "onnx_fp32"),
            ("ONNX Runtime INT8 (CPU)", "onnx_int8"),
        ]:
            blk = opt.get(key) or {}
            lat = blk.get("latency") or {}
            tm = blk.get("test_metrics") or {}
            sections.append(
                f"| {label} | {blk.get('model_size_mb', 'N/A')} | {lat.get('mean_ms', 'N/A')} | "
                f"{lat.get('p95_ms', 'N/A')} | {lat.get('throughput_clips_per_sec', 'N/A')} | "
                f"{fmt_pct(tm.get('accuracy'))} | {fmt_f(tm.get('roc_auc'))} |"
            )
        sections.append("")

    new_sec = "\n".join(sections) + "\n"
    text = paper_path.read_text(encoding="utf-8")
    start_marker = "## 6. Experimental Results & Ablation Study"
    end_marker = "## 7. Limitations & Future Work"
    i0 = text.index(start_marker)
    i1 = text.index(end_marker)
    updated = text[:i0] + new_sec + "\n" + text[i1:]
    paper_path.write_text(updated, encoding="utf-8")
    print("[paper] Updated research/paper_draft.md with verified experimental tables.")


if __name__ == "__main__":
    main()
