# Comprehensive ML & Research Audit (`RESEARCH_AUDIT.md`)

**Audit Date:** 2026-11-21  
**Project Directory:** `D:\MultiModal-Deepfake-Detection`  
**Auditor Role:** Senior Deep Learning Research Engineer, ML Auditor & Conference Reviewer

This document records a line-by-line, evidence-backed audit of every model, dataset claim, metric, explainability output, robustness test, ONNX benchmark, and dashboard panel in the repository **prior to v2 remediation**.

---

## 1. Feature-by-Feature Dashboard & Codebase Classification

| Dashboard Feature / Claim | Actual Source File(s) | Functional? | Automated Test? | Backed by Real Experiment? | Audit Classification | Key Finding / Required Fix |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| Top status badges (`API`, `Checkpoint`, `ONNX`) | `backend/main.py`, `backend/inference_service.py`, `frontend/src/App.tsx` | Yes | Yes (`test_api.py`) | Live runtime check | **Verified and working** | Accurately reflects live loaded `.pt` & `.onnx` state. |
| Audio / Video / Combined Upload + Preview | `frontend/src/App.tsx`, `backend/main.py` | Yes | Yes (`test_api.py`) | Live inference | **Verified and working** | 50 MB cap, extension validation, temp cleanup verified. |
| Audio Branch (`ResNet18`, Mel+MFCC) | `src/mm_deepfake/models/audio_model.py`, `audio_preprocess.py` | Yes | Yes (`test_models_and_xai.py`) | Yes (`audio_only.pt`) | **Verified and working** | Real 2-ch ResNet18 trained on AVLips; aux AUC `0.7837` inside multimodal net. |
| Video Branch (`MobileNetV3-Small` + `Bi-GRU` + `YuNet`) | `src/mm_deepfake/models/video_model.py`, `video_preprocess.py` | Yes | Yes (`test_preprocessing.py`) | Yes (`video_only.pt`) | **Verified and working** | Real YuNet CNN (`99.97%` detection) + MobileNetV3 + 2-layer Bi-GRU. |
| Bidirectional Cross-Attention Fusion (`v1`) | `src/mm_deepfake/models/cross_attention.py`, `fusion_models.py` | Yes | Yes | Yes (`multimodal_cross_attention.pt`) | **Partially implemented / Underperforming** | Gate collapsed (`audio mean=3.2%`, `video mean=96.8%`, `std=0.75%`); severe negative logit bias (`mean=-2.31`) caused `48.9%` recall despite `0.8523` ROC-AUC. |
| Missing-Modality Routing | `src/mm_deepfake/models/fusion_models.py`, `inference_service.py` | Yes | Yes (`test_api.py`, `test_models_and_xai.py`) | Code verified, **not benchmarked on full test set** | **Implemented but unverified** | Need formal missing-modality test-set evaluation table (Audio-only & Video-only fallback on all 90 test clips). |
| "Calibrated P(Fake)" (`79.8%` in demo) | `src/mm_deepfake/models/calibration.py`, `multimodal_xai.py` | Partially | Yes (`test_models_and_xai.py`) | Fused `T=4.1768` fitted on val; **applied to audio/video branches too** | **Incorrect or misleading** | (1) Fused temperature `T=4.1768` was improperly reused for `audio_logit` and `video_logit`; (2) Missing Brier score, ECE before/after table, and Reliability Diagram. |
| Explainability (Grad-CAM, Mel, MFCC, Occlusion, Cross-Attn) | `src/mm_deepfake/xai/video_gradcam.py`, `audio_xai.py`, `multimodal_xai.py` | Yes | Yes | Generated from live trained model | **Verified and working** | Confirmed genuine backward-hook Grad-CAM, real occlusion Δ-logit, real attention matrices. No decorative/random heatmaps found. |
| Dataset Manifest Claim ("identity-disjoint splits") | `src/mm_deepfake/data/pairing.py`, `scripts/prepare_dataset.py` | Partially | Yes | 600 real clips from AVLips v1.0 | **Incorrect or misleading** | AVLips filenames (`578.mp4`) carry **no speaker identity metadata**; `identity_id` was synthesized from clip stem (`avlips_0_real_578`). Splits are **clip-disjoint** (0 video overlaps), NOT proven speaker-disjoint; 1 audio header hash overlaps between `train` and `val` (`0` with `test`). |
| Ablation Table (`66.7% / 75.6% / 82.2% / 71.1%`) | `scripts/train_experiments.py`, `experiments/ablation_summary.json` | Yes | Yes | Backed by saved held-out test predictions (`90` clips) | **Verified and working** | Verified exact match between `*_test_predictions.json` and dashboard table. Dashboard should also display validation metrics alongside test metrics. |
| Robustness Suite (`clean` + 6 perturbations) | `src/mm_deepfake/robustness/perturbations.py`, `scripts/evaluate_robustness.py` | Partially | Yes | Backed by real test-set forward passes | **Partially implemented** | v1 applied **tensor-space approximations** on `.npz` features rather than true waveform/codec/JPEG perturbations on raw media, and omitted true audio codec compression (AAC/MP3). |
| ONNX CPU Benchmark (`194.18 ms` vs `28.85 ms` vs `6,214 ms`) | `src/mm_deepfake/optimization/onnx_export.py`, `scripts/optimize_onnx.py` | Partially | Yes | Real measurements, **methodology under-explained** | **Incorrect or misleading** | `194.18 ms` / `28.85 ms` measured **model-only forward pass** on random tensors (`n=12`), whereas `6,214 ms` measured **end-to-end preprocessing + 5× MC-Dropout + 12× occlusion XAI + Grad-CAM + Matplotlib rendering**. Dashboard must separate preprocessing, model-only (mean/median/std/p95 on real inputs), end-to-end, and full XAI latencies. |

---

## 2. Deep Audit of Dataset Provenance & Integrity (AVLips v1.0)

Verified programmatically against `datasets/extracted/AVLips/`, `datasets/manifests/master_manifest.csv`, and `datasets/splits/*.csv`:

1. **Official Origin & Licensing:**
   - **Source:** Official GitHub release of *LipFD* (Liu et al., NeurIPS 2024, `https://github.com/AaronComo/LipFD/releases`, tag `dataset`, `AVLips v1.0.tar.xz`, 8.62 GB).
   - **License:** Distributed by the authors for academic/research use (no explicit OSI/CC SPDX file inside the archive; users must cite Liu et al., NeurIPS 2024).
   - **Full Extracted Corpus:** `3,396` real `.mp4` + `3,396` `.wav` (`0_real/`), `4,206` fake `.mp4` + `4,206` `.wav` (`1_fake/`), total **`7,602` paired clips**.
2. **Active Experimental Subset (600 Clips):**
   - `master_manifest.csv`: `600` rows (`300` real, `300` fake), `600` unique `sample_id`, `600` unique `video_path`, `600` unique `audio_path`.
   - Split counts: `train = 420` (`210/210`), `val = 90` (`45/45`), `test = 90` (`45/45`).
   - **Genuine Audio-Video Pairing Verified:** `100%` stem match (`X.mp4` ↔ `wav/X.wav`); direct waveform cross-correlation between embedded `.mp4` audio and standalone `.wav` on 10 sampled test clips ranged from **`0.8570` to `1.0000`** (median **`0.9969`**).
   - **Test-Set Isolation Verified:** `0` video hash overlaps across `train`/`val`/`test`; `0` audio hash overlaps involving `test`; `test.csv` was never used in training, early stopping, or temperature fitting.
   - **Audit Finding (Must Fix in Docs & Dashboard):**
     - `1` identical 64 KB audio file hash overlapped between `train` and `val` (`unique audio hashes = 598/600`).
     - Because AVLips lacks speaker-ID metadata, splits must be described strictly as **clip-disjoint** (not speaker/identity-disjoint), and the 600-clip subset must be clearly labeled as a **balanced 600-clip subset of AVLips v1.0 (7,602 total)** for CPU-tractable benchmarking rather than the full corpus.

---

## 3. Root-Cause Diagnosis: Why v1 Cross-Attention Underperformed Concatenation & Collapsed Modality Weights

Programmatic inspection of `checkpoints/multimodal_cross_attention.pt` on `val.csv` and `test.csv` identified **four concrete root causes**:

1. **Modality Gate Collapse (`audio = 3.17% ± 0.75%`, `video = 96.83% ± 0.75%`):**
   - `BidirectionalCrossAttentionFusion.gate_net` ingested un-normalized `[pooled_a, pooled_v]` without entropy/balance regularization and without input-quality signals.
   - Because `video_net` (1.74M params) converged faster during early epochs than `audio_net` (11.31M params), `gate_net` collapsed to a near-constant `~3% / ~97%` bias on every sample—**even though `aux_audio` inside the exact same checkpoint achieved `0.7837` test ROC-AUC** (nearly matching `aux_video = 0.7951`!).
   - Notably, cross-attention *did* lift fused ROC-AUC (`0.8523`) by **+0.0572** over its own video branch (`0.7951`) and **+0.0686** over its own audio branch (`0.7837`) via the `pooled_a * pooled_v` and `|pooled_a - pooled_v|` interaction terms.
2. **Severe Overfitting & Negative Logit Bias After Unfreezing:**
   - At Epoch 4, unfreezing all 14.49M parameters at `lr = 9e-5` without label smoothing or differential backbone LR drove `val_loss` from `0.6558` (Epoch 3) up to `1.6273` (Epoch 8).
   - Best-AUC Epoch 6 checkpoint exhibited heavily shifted, overconfident logits (`test mean = -2.307`, `std = 4.259`, raw `ECE = 0.2518`, raw `Brier = 0.2496`).
   - Temperature scaling (`T = 4.1768`) dramatically improved calibration (`ECE: 0.2518 → 0.0754`, `Brier: 0.2496 → 0.1876`), but temperature division preserves the `logit = 0` boundary, leaving recall depressed at `48.89%` (`42/45` real correct vs `22/45` fake correct).
3. **Improper Shared Temperature Across Modalities:**
   - `multimodal_xai.py` reused fused `T = 4.1768` for `audio_logit` and `video_logit`, distorting displayed unimodal confidences.
4. **No Validation-Set Operating Threshold or Model-Selection Guard:**
   - Selecting solely on `val_auc` picked an overfit epoch (`val_loss = 1.065`) with a shifted logit center instead of combining well-calibrated validation loss/AUC and tuning the binary decision threshold on validation data only.

---

## 4. Concrete Remediation Plan (Executed Sequentially)

1. **Preserve all v1 baselines** in `experiments/v1_original/` for transparent before-vs-after reporting.
2. **Fix Cross-Attention (`cross_attention_v2`) & Add Reliability-Aware Adaptive Fusion (`reliability_aware_fusion`)**:
   - Normalize `pooled_a` and `pooled_v` via `LayerNorm` before gating/fusion.
   - Add genuine input-derived modality quality features (`audio_quality [4]` from waveform/spectrogram SNR, valid ratio, high-freq ratio, flatness; `video_quality [4]` from face detection rate, Laplacian sharpness, temporal variance, contrast) into `ReliabilityAwareCrossAttentionNet`.
   - Add mild gate entropy regularization (preventing dead-branch collapse without forcing 50/50 weights!), label smoothing (`0.05`), higher fusion dropout (`0.40`), differential backbone/head LR, and validation-set threshold + per-branch temperature calibration (`T_fused`, `T_audio`, `T_video`).
3. **Upgrade Robustness Suite to True Signal/Codec-Level Perturbations** on raw `.mp4`/`.wav` test clips (including true FFmpeg 32 kbps AAC audio compression, true AWGN SNR=15dB/5dB, true 8 kHz resampling, true JPEG Q=25 compression, true 35% frame drop, and true +350 ms AV desynchronization).
4. **Add Missing-Modality Test Evaluation & Calibration Diagnostics** (ECE + Brier Score before/after + `reliability_diagram.png`).
5. **Upgrade ONNX & Latency Benchmark** separating Preprocessing, Model-Only (PyTorch FP32 vs ONNX FP32 vs ONNX INT8, 30 runs + 5 warmups, mean/median/std/p95 on real test clip), End-to-End Inference, and Full XAI Latency.
6. **Update Backend, Dashboard & Publication Docs** (`EXPERIMENT_RESULTS.md`, `DATASET_DOCUMENTATION.md`, `METHODOLOGY.md`, `LIMITATIONS.md`, `FINAL_STATUS.md`, `README.md`, `research/paper_draft.md`) so every single displayed metric is verified, transparent, and reviewer-ready.
