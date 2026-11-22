# Limitations & Threats to Validity (`LIMITATIONS.md`)

To maintain rigorous conference-paper transparency, all known dataset, modeling, experimental, and deployment limitations are documented below.

---

## 1. Dataset Scope & Split Hygiene Limitations

1. **Subset Scale (`600` of `7,602` Clips):** Active multi-model training and raw-media codec perturbation benchmarks were executed on a balanced 600-clip subset (`420` train / `90` val / `90` test) of official AVLips v1.0 for tractable 8-core CPU runtime. High-capacity attention models (14.5M+ parameters) remain data-hungry at 420 training samples; scaling to all 7,602 extracted clips is an important follow-up before camera-ready submission.
2. **Absent Speaker Identity Metadata:** Official AVLips v1.0 clips are numerically indexed (`0.mp4`, `1.mp4`, ...) without speaker IDs. While we verified `0` duplicate video hashes and `0` test audio overlaps (**clip-disjoint splits**), speaker-level disjointness cannot be formally guaranteed without external speaker-embedding clustering.
3. **Single-Corpus Training & Cross-Generator Generalization:** AVLips v1.0 focuses on lip-syncing audio-visual forgeries. Models trained solely on AVLips cannot be claimed to generalize zero-shot to unseen full-face swap, diffusion-avatar, or multilingual generators without cross-dataset evaluation on **FakeAVCeleb**, **LAV-DF**, **SWAN-DF**, and **PolyGlotFake** (pending manual gated access approvals documented in [datasets/ACCESS_REQUIRED.md](datasets/ACCESS_REQUIRED.md)).
4. **Clip-Level vs. Timestamp-Level Forgery Localization:** Although our parser (`parse_lavdf_directory`) preserves frame-level forgery intervals, active AVLips evaluation measures clip-level authenticity; segment-level Average Precision (AP@IoU) awaits gated LAV-DF access.

---

## 2. Modeling, Fusion & Explainability Limitations

1. **Fusion Capacity vs. Small-Data Regime:** As empirically observed in our v1 audit, higher-parameter cross-attention modules can overfit or collapse modality gates when trained on small datasets without careful regularization. Even with v2 regularization and reliability conditioning, simpler concatenation fusion remains a strong competitive baseline on clean small-scale data.
2. **Quality Descriptor Scope:** Input-derived audio/video quality descriptors (`src/mm_deepfake/data/quality.py`) capture signal-level degradations (noise, band-limiting, blur, frozen frames, missing faces) but cannot detect high-fidelity adversarial perturbations designed to preserve statistical sharpness/SNR.
3. **Grad-CAM & Occlusion Faithfulness:** Spatial Grad-CAM heatmaps visualize gradient sensitivity of the final convolutional block (`5×5` feature map upsampled to `160×160`), and audio occlusion zeroes time/frequency blocks out-of-distribution; both illustrate *model sensitivity* rather than guaranteed causal pixel/phoneme ground-truth forgery masks.
4. **Face Detection Edge Cases:** OpenCV Zoo YuNet CNN achieved `99.97%` face detection on AVLips v1.0 talking-head clips, but extreme side profiles, severe occlusion, or multi-speaker scenes may cause missed detections (falling back to upper-center crops).

---

## 3. Hardware, Optimization & Platform Constraints

1. **CPU-Only Execution:** Experiments ran on an Intel Core Ultra CPU (`PyTorch 2.15.0+cpu`, no NVIDIA CUDA or Intel XPU acceleration). While ONNX Runtime FP32 achieves fast model-only inference (`~29 ms`), complete interactive XAI (5× MC-Dropout + 12× audio occlusion + Grad-CAM + Matplotlib rendering) takes several seconds per clip on CPU.
2. **Dynamic INT8 Quantization Trade-Off:** Dynamic INT8 reduces model size by ~3.2× but introduces dequantization overhead on Conv/GRU layers on CPU and degrades ROC-AUC compared to ONNX FP32; static post-training quantization (QDQ) or quantization-aware training (QAT) was not yet explored.
3. **Windows 11 Smart App Control Policies:** Unsigned pip wrapper `.exe` shims (`uvicorn.exe`) and certain unsigned C-extension DLLs (`llvmlite.dll`, `ml_dtypes`) are blocked under strict Windows App Control policies; our codebase includes clean mitigations (`python -m uvicorn`, pure-SciPy STFT/Mel/MFCC fallback, and direct C++ ONNX serialization verified via ONNX Runtime).
