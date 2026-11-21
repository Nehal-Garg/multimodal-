# Final Project Status — Multi-Modal Deepfake Detection

**Date:** 2026-11-21  
**Target Deadline:** Conference Presentation — 19 December 2026  
**Workspace:** `D:\MultiModal-Deepfake-Detection`  
**Hardware:** Windows 11, Intel Core Ultra CPU (8 logical cores), 33.8 GB RAM, 550 GB disk, Python 3.11.9, PyTorch 2.15.0+cpu, Node v24.16.0.

---

## 1. Implemented and Tested

Every module below is implemented in source code, executed end-to-end, and verified with automated tests (`14/14` passing in `pytest`) and real experimental outputs:

- **Dataset Acquisition & Verification (Phase 2)**
  - Programmatic API audit of 10 official multimodal deepfake datasets (`scripts/check_datasets.py`, `datasets/manifests/dataset_probe_report.json`, `datasets/ACCESS_REQUIRED.md`).
  - Official **AVLips v1.0** (`AaronComo/LipFD`, NeurIPS 2024) downloaded (`8.62 GB`) and extracted into `datasets/extracted/AVLips/` (**3,396 real + 4,206 fake = 7,602 paired `.mp4`/`.wav` clips**).
- **Audio & Video Preprocessing + Pairing Pipeline (Phase 3)**
  - Audio (`src/mm_deepfake/data/audio_preprocess.py`): 16 kHz mono loading, FFmpeg video-to-audio extraction, peak normalization, 64-bin Log Mel-Spectrogram + 40 MFCC + 24 Delta stack (`[2, 64, 401]`), padding/truncation, with pure-SciPy fallback resilient to OS DLL policies.
  - Video (`src/mm_deepfake/data/video_preprocess.py`): OpenCV uniform 16-frame sampling, OpenCV Zoo YuNet CNN face detector (`checkpoints/face_detection_yunet_2023mar.onnx`, **`99.97%` detection rate** on AVLips), 160×160 face cropping, corruption filtering, ImageNet normalization.
  - Pairing & split hygiene (`src/mm_deepfake/data/pairing.py`, `scripts/prepare_dataset.py`): 600 balanced paired clips preprocessed (`0` failures), identity-disjoint 70/15/15 splits (`420` train / `90` val / `90` test, `leakage_free: true`), `dataset_report.json`, `missing_data_report.json`, and `sample_visualizations.png`.
- **Audio Deepfake Detection Model (Phase 4)**
  - `AudioDeepfakeNet` (2-ch pretrained ResNet18 preserving temporal tokens) trained & evaluated (`checkpoints/audio_only.pt`): **66.67% Acc, 0.6512 F1, 0.7437 ROC-AUC, 0.0511 ECE**.
- **Video Spatial-Temporal Model (Phase 5)**
  - `VideoDeepfakeNet` (pretrained MobileNetV3-Small + 2-Layer Bi-GRU + frame anomaly head) trained & evaluated (`checkpoints/video_only.pt`): **75.56% Acc, 0.7500 F1, 0.8578 ROC-AUC, 0.1292 ECE**.
- **Multimodal Fusion, Cross-Attention & Ablation (Phase 6)**
  - `ConcatFusionNet` (`checkpoints/concat_fusion.pt`): **82.22% Acc, 89.19% Prec, 73.33% Rec, 0.8049 F1, 0.8963 ROC-AUC, 0.1076 ECE**.
  - `MultimodalCrossAttentionNet` (`checkpoints/multimodal_cross_attention.pt` — sequence-level bidirectional A↔V Multi-Head Cross-Attention + reliability gate + discrepancy interaction + explicit missing-modality routing): **71.11% Acc, 88.00% Prec, 48.89% Rec, 0.6286 F1, 0.8523 ROC-AUC, 0.0754 ECE**.
  - Explicit missing-modality behavior verified: silent videos route cleanly to video-only branch with `audio_prediction = null` (never fabricated).
- **Explainable AI (Phase 7)**
  - Video spatial Grad-CAM overlays (`video_gradcam.py`), Bi-GRU frame-wise manipulation probabilities, Audio Log Mel-Spectrogram + MFCC + time/frequency occlusion attribution (`audio_xai.py`), and Bidirectional Cross-Attention heatmaps & modality agreement diagnostics (`multimodal_xai.py`).
- **Robustness, Calibration & Selective Abstention (Phase 8)**
  - Temperature scaling + MC-Dropout epistemic uncertainty + 7-condition test stress suite (`experiments/robustness_results.json`, `experiments/robustness_chart.png`). Selective abstention (`confidence >= 0.65`) increased accuracy across every tested perturbation (e.g., `71.11% -> 76.32%` clean; `77.78% -> 84.48%` video compression; `72.22% -> 78.08%` 35% frame drop).
- **CPU Optimization & Benchmarking (Phase 9)**
  - Exported `checkpoints/multimodal_cross_attention.onnx` (FP32, `55.68 MB`) and `checkpoints/multimodal_cross_attention_int8.onnx` (INT8, `17.40 MB`).
  - Measured CPU latency (`experiments/optimization_benchmarks.json`): PyTorch FP32 `194.18 ms` (`5.15 clips/s`) vs **ONNX Runtime FP32 `28.85 ms` (`34.66 clips/s`, `6.73×` speedup, `100.0%` label agreement, identical `0.8523` ROC-AUC)** vs ONNX INT8 `134.93 ms` (`0.7916` ROC-AUC).
- **Full-Stack Web Application (Phase 10)**
  - FastAPI backend (`backend/main.py`, `inference_service.py`, `schemas.py`) serving live trained PyTorch & ONNX Runtime inference, XAI, model metadata, experiment tables, static plots, upload validation, and temp cleanup.
  - React + Vite + TypeScript research dashboard (`frontend/`) built cleanly (`tsc && vite build`, 0 errors) covering all 18 required features including downloadable `.md` and `.json` forensic reports.
- **Automated Testing & Research Documentation (Phases 11–14)**
  - `tests/` (4 test suites, 14 tests covering preprocessing, face detection, pairing, models, cross-attention, missing modalities, checkpoints, ONNX consistency, XAI, calibration, robustness, INT8, and FastAPI integration).
  - `research/paper_draft.md` (populated with verified experimental tables & citations), `research/architecture_diagram.md`, `research/conference_presentation.md`, `README.md`, `requirements.txt`.

---

## 2. Implemented but Not Fully Evaluated

- **Full 7,602-Clip AVLips v1.0 Scale-Up:** The full AVLips v1.0 dataset is already extracted on disk (`datasets/extracted/AVLips/`), and `scripts/prepare_dataset.py` supports `--max-per-class 0` for all 7,602 clips. To keep CPU preprocessing and 4-model training within a single interactive session, the completed experimental benchmark used a balanced 600-clip identity-disjoint subset (`420` train / `90` val / `90` test). Scaling training to 2,000–7,602 clips is expected to particularly benefit the higher-capacity `cross_attention` architecture (14.49M params) relative to `concat_fusion` (13.17M params).
- **EfficientNet-B0 Video Backbone Variant:** Implemented in `VideoDeepfakeNet(backbone_name="efficientnet_b0")` with pretrained ImageNet weights cached locally, ready via `--video-backbone efficientnet_b0`, while primary ablation runs used `mobilenet_v3_small` for CPU throughput.
- **LAV-DF / FakeAVCeleb / PolyGlotFake Parsers:** Fully implemented in `src/mm_deepfake/data/pairing.py` (including LAV-DF temporal forgery interval metadata and FakeAVCeleb 4-quadrant labels) and ready to run once those archives are downloaded.

---

## 3. Pending Due to Dataset Access or Hardware Limitations

- **Gated Multi-Corpus Benchmarks (Access Required):**
  - **LAV-DF** (`ControlNet/LAV-DF`, gated auto on Hugging Face — needed for timestamp-level temporal forgery localization).
  - **FakeAVCeleb** (`DASH-Lab/FakeAVCeleb`, manual Google Form approval — needed for 4-quadrant RVRA/FVRA/RVFA/FVFA evaluation).
  - **SWAN-DF** (`10.34777/k9rc-7k31`, Idiap Research EULA approval).
  - **AV-Deepfake1M / AV-Deepfake1M++** (`ControlNet/AV-Deepfake1M`, manual EULA registration & >500 GB storage).
  - **Mega-MMDF**, **MAVOS-DD**, and **DeepSpeak v2** (gated Hugging Face agreements).
  - Exact links and step-by-step approval instructions are documented in [datasets/ACCESS_REQUIRED.md](datasets/ACCESS_REQUIRED.md).
- **Intel Arc GPU Acceleration:** Installed PyTorch wheel is `torch 2.15.0+cpu` (`xpu: False`, `cuda: False`). All training, XAI, and ONNX inference were intentionally verified on CPU; Intel XPU (`torch-xpu` / OpenVINO EP) remains optional future acceleration.
- **Windows Smart App Control Restrictions:** Unsigned pip `.exe` shims (`uvicorn.exe`) and `ml_dtypes` / `llvmlite.dll` under restricted policies are mitigated cleanly in-code (`python -m uvicorn`, SciPy STFT/MFCC fallback, and direct C++ ONNX serialization verified via ONNX Runtime).
