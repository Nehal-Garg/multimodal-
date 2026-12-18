# Reliable and Explainable Multi-Modal Deepfake Detection

An end-to-end, CPU-deployable multimodal deepfake detection research system combining **Audio Feature Learning (Log-Mel Spectrogram + MFCC/Delta → 2-ch ResNet18)**, **Spatial-Temporal Video Modelling (YuNet Face Crop → MobileNetV3-Small / EfficientNet-B0 → 2-Layer Bi-GRU)**, **Sequence-Level Bidirectional Audio-Visual Cross-Attention with Reliability Gating & Explicit Missing-Modality Handling**, **Multimodal Explainable AI (Grad-CAM, Trained Per-Frame Bi-GRU Bars, Audio Occlusion, Cross-Attention Maps)**, **Per-Branch Calibration & Selective Abstention**, **Robustness Stress Testing**, **ONNX Runtime CPU Optimization (`6.73×` speedup)**, and a **FastAPI + React/Vite Research Dashboard**.

**Authors:** Nehal Garg · Semantika Sharma · Saniya Sawant

---

## System Architecture

![Overall System Architecture](report_assets/fig4_1_system_architecture.png)

---

## Live Multimodal Explainability Example

*Verified output from the trained `cross_attention_v2.pt` checkpoint on held-out AVLips v1.0 Fake Clip `#3586`:*

![Live Multimodal XAI Evidence](report_assets/fig7_2_live_xai_example.png)

---

## Key Verified Results (AVLips v1.0 — 600-Clip Balanced Clip-Disjoint Subset)

### 1. Six-Model Ablation Comparison (`90` Held-Out Test Clips)

| Model | Params | Val AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test ECE | Test Brier | A / V Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `audio_only` | 11.31M | 0.7368 | 66.67% | 68.29% | 62.22% | 0.6512 | 0.7437 | **0.0511** | 0.2104 | N/A |
| `video_only` | 1.74M | 0.8548 | 75.56% | 76.74% | 73.33% | 0.7500 | 0.8578 | 0.1292 | 0.1585 | N/A |
| `concat_fusion` | 13.17M | **0.9244** | **82.22%** | **89.19%** | 73.33% | **0.8049** | 0.8963 | 0.1076 | **0.1436** | 50% / 50% |
| `cross_attention_v1` | 14.49M | 0.8435 | 71.11% | 88.00% | 48.89% | 0.6286 | 0.8523 | 0.0754 | 0.1876 | 3% / 97% |
| `cross_attention_v2` *(Active)* | 14.49M | 0.8844 | 77.78% | 80.49% | **73.33%** | 0.7674 | **0.8973** | 0.1199 | 0.1475 | **51% / 49%** |
| `reliability_aware` | 14.46M | 0.8815 | 67.78% | 86.36% | 42.22% | 0.5672 | 0.8558 | 0.1229 | 0.2206 | 51% / 49% |

- **Missing-Modality Explicit Routing (`cross_attention_v2`):** `75.56%` Acc / `0.8020` AUC (Video-Only when audio is absent) and `72.22%` Acc / `0.8227` AUC (Audio-Only when video is absent), with `null` returned for unavailable streams.
- **Selective Abstention (`confidence >= 0.65`):** Improved accuracy across all 7 tested perturbations (`+2.2%` to `+6.7%` gain).

### 2. CPU Inference Optimization Benchmark (Intel Core Ultra CPU)

| Runtime | Model Size | Mean Latency | P95 Latency | Throughput | Agreement vs. PyTorch | Test ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| PyTorch FP32 | 55.54 MB | 194.18 ms | 273.52 ms | 5.15 clips/s | Reference | 0.8523 |
| **ONNX Runtime FP32** | 55.68 MB | **28.85 ms** | **34.73 ms** | **34.66 clips/s (`6.73×`)** | **100.0%** | **0.8523** |
| ONNX Runtime INT8 | 17.40 MB | 134.93 ms | 157.25 ms | 7.41 clips/s | 64.4% | 0.7916 |

---

## Project Structure

```text
multimodal-/
├── src/mm_deepfake/
│   ├── config.py                     # Central audio, video, model & training configs
│   ├── data/                         # 16kHz audio Mel+MFCC, YuNet face crop, pairing & Dataset
│   ├── models/                       # ResNet18 audio, MobileNetV3+Bi-GRU video, Cross-Attention, calibration
│   ├── training/                     # Unified trainer, class weighting, metrics & plots
│   ├── xai/                          # Grad-CAM, trained per-frame Bi-GRU bars, audio occlusion, cross-attention
│   ├── robustness/                   # Noise, resampling, compression, frame-drop, AV desync
│   └── optimization/                 # ONNX FP32 export, INT8 quantization & CPU benchmarks
├── backend/                          # FastAPI REST API (PyTorch CPU Full XAI + ONNX Runtime)
├── frontend/                         # React 18 + Vite + TypeScript 4-tab research dashboard
├── checkpoints/                      # Pre-trained .pt & ONNX FP32 models + YuNet face detector
├── test_samples/                     # 8 held-out AVLips v1.0 paired test clips (4 real, 4 fake) + ZIP
├── experiments/                      # Verified ablation JSONs, robustness metrics & plots
├── scripts/                          # Dataset download, preprocessing, training, eval & ONNX scripts
├── tests/                            # Automated pytest suite (14/14 passing)
├── report_assets/                    # High-res 300-DPI architecture, pipeline & live XAI diagrams
├── research/                         # Paper draft, architecture diagram & presentation deck
└── Major_Project_Report_Multimodal_Deepfake_Detection.docx
```

---

## Quick Start (Plug-and-Play on Windows 11 / Python 3.11 / CPU)

Trained checkpoints (`checkpoints/cross_attention_v2.pt` & `multimodal_cross_attention.onnx`) and held-out test clips (`test_samples/`) are already included — **no retraining required to run the full web app**.

### 1. Install Dependencies
```powershell
# Python dependencies (CPU PyTorch + torchvision)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Frontend dependencies
npm --prefix frontend install
```

### 2. Launch Full-Stack Web Application (2 Terminals)
```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
# Note: Use `python -m uvicorn` (not bare `uvicorn.exe`) on Windows 11 with Smart App Control.
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite Dashboard (http://127.0.0.1:5173)
npm --prefix frontend run dev
```

Open **http://127.0.0.1:5173** and upload any paired clip from `test_samples/` (e.g. `real_video_1.mp4` + `real_audio_1.wav` or `fake_video_1.mp4` + `fake_audio_1.wav`).
- **Full XAI Mode:** Keep **Generate Explainable AI** checked and use **PyTorch CPU (Full XAI)** to view Grad-CAM face overlays, Bi-GRU frame bars, Cross-Attention heatmaps, and Audio Spectrogram/Occlusion plots.
- **Fast ONNX Mode:** Uncheck **Generate Explainable AI** to unlock **ONNX Runtime CPU** (`~29 ms` model inference).

---

## Full Reproducibility Pipeline (Optional Retraining)

```powershell
# 1. Acquire & preprocess official AVLips v1.0 dataset (see datasets/ACCESS_REQUIRED.md)
python scripts/download_dataset.py --dataset avlips --skip-extract
python scripts/prepare_dataset.py --dataset avlips --max-per-class 200

# 2. Train & compare all models (ablation study)
python scripts/train_experiments.py --epochs 10 --batch-size 8 --seed 42
python scripts/run_v2_research_suite.py

# 3. Evaluate robustness & export ONNX benchmarks
python scripts/evaluate_robustness.py
python scripts/optimize_onnx.py

# 4. Run automated test suite (14/14 tests)
python -m pytest -v tests/
```

---

## Reports & Documentation

- **Major Project Report (Word `.docx`):** [Major_Project_Report_Multimodal_Deepfake_Detection.docx](Major_Project_Report_Multimodal_Deepfake_Detection.docx)
- **Research Paper Draft:** [research/paper_draft.md](research/paper_draft.md)
- **Presentation Deck:** [research/MultiModal_Deepfake_Detection_Presentation.pptx](research/MultiModal_Deepfake_Detection_Presentation.pptx)
- **Methodology & Self-Audit:** [METHODOLOGY.md](METHODOLOGY.md) · [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) · [LIMITATIONS.md](LIMITATIONS.md) · [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md)

---

## Team Contributions

The following is the team's agreed division of presentation responsibilities and module ownership for the project. It describes the areas each member is responsible for explaining and coordinating; it should not be interpreted as a claim about individual Git commit authorship.

| Team Member | Assigned Area | Responsibilities |
|---|---|---|
| **Semantika Sharma** | System Architecture, Backend & Integration | Explain the end-to-end architecture, FastAPI backend, React/Vite dashboard integration, model/API integration, and overall system workflow. |
| **Saniya Sawant** | Audio Deepfake Detection | Explain audio preprocessing, 16 kHz mono handling, Log-Mel/MFCC feature extraction, the ResNet18 audio encoder, and audio-branch evaluation. |
| **Nehal Garg** | Video Deepfake Detection & Explainability | Explain video frame sampling, YuNet face detection and cropping, the MobileNetV3-Small + Bi-GRU video encoder, Grad-CAM/frame-level explanations, and video-branch evaluation. |

**Shared project work:** Dataset preparation and verification, multimodal fusion experiments, robustness and calibration evaluation, testing, documentation, and final demonstration are collaborative project activities.
