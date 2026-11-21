"""Phase 9: Export trained multimodal model to ONNX FP32 & INT8 and benchmark CPU inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import CHECKPOINTS_DIR, EXPERIMENTS_DIR, SPLITS_DIR, AudioConfig, ModelConfig, VideoConfig
from mm_deepfake.data.dataset import MultimodalFeatureDataset, multimodal_collate_fn
from mm_deepfake.models.fusion_models import MultimodalCrossAttentionNet
from mm_deepfake.optimization.onnx_export import (
    benchmark_all_runtimes,
    export_multimodal_onnx,
    quantize_onnx_int8,
)


def main() -> None:
    ckpt_path = CHECKPOINTS_DIR / "multimodal_cross_attention.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    cfg.use_pretrained = False
    model = MultimodalCrossAttentionNet(cfg)
    model.load_state_dict(ckpt["state_dict"])
    temperature = float(ckpt.get("temperature", 1.0))

    onnx_fp32 = CHECKPOINTS_DIR / "multimodal_cross_attention.onnx"
    onnx_int8 = CHECKPOINTS_DIR / "multimodal_cross_attention_int8.onnx"

    print("[onnx] Exporting FP32 ONNX graph...")
    export_multimodal_onnx(model, onnx_fp32)
    print(f"[onnx] Exported FP32 ONNX: {onnx_fp32} ({onnx_fp32.stat().st_size / (1024**2):.2f} MB)")

    print("[onnx] Running INT8 dynamic quantization...")
    q_path = quantize_onnx_int8(onnx_fp32, onnx_int8)

    test_loader = None
    test_csv = SPLITS_DIR / "test.csv"
    if test_csv.exists():
        test_ds = MultimodalFeatureDataset(test_csv, AudioConfig(), VideoConfig(), augment=False)
        if len(test_ds) > 0:
            test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=multimodal_collate_fn)

    print("[onnx] Benchmarking PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8 on CPU...")
    report = benchmark_all_runtimes(
        model=model,
        pt_checkpoint_path=ckpt_path,
        onnx_fp32_path=onnx_fp32,
        onnx_int8_path=q_path,
        test_loader=test_loader,
        temperature=temperature,
    )
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENTS_DIR / "optimization_benchmarks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
