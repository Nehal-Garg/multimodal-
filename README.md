# Multi-Modal Deepfake Detection

An end-to-end, CPU-compatible multimodal deepfake detection research system combining **Audio Feature Learning (Mel-Spectrogram + MFCC -> ResNet18)**, **Spatial-Temporal Video Modelling (Face Crop -> MobileNetV3-Small / EfficientNet-B0 -> Bi-GRU)**, **Sequence-Level Bidirectional Cross-Attention Fusion with Explicit Missing-Modality Handling**, **Explainable AI (Grad-CAM, Spectrogram/MFCC, Occlusion Attribution, Cross-Attention Maps)**, **Calibration & Selective Abstention**, **Robustness Stress Testing**, **ONNX Runtime CPU Optimization**, and a **FastAPI + React/Vite Research Dashboard**.

---

## Project Structure

```text
MultiModal-Deepfake-Detection/
├── src/mm_deepfake/
│   ├── config.py                     # Central audio, video, model & training configs
│   ├── data/
│   │   ├── audio_preprocess.py       # 16kHz mono loading, FFmpeg extraction, Mel-spec & MFCC
│   │   ├── video_preprocess.py       # OpenCV frame sampling, Haar face crop, corruption checks
│   │   ├── pairing.py                # Verified AV pairing, identity-disjoint splits, leakage checks
│   │   └── dataset.py                # PyTorch MultimodalFeatureDataset & collate_fn
│   ├── models/
│   │   ├── audio_model.py            # 2-ch ResNet18 -> temporal tokens & audio head
│   │   ├── video_model.py            # MobileNetV3/EfficientNet-B0 + Bi-GRU -> video head
│   │   ├── cross_attention.py        # Bidirectional A<->V Multi-Head Cross-Attention + gate
│   │   ├── fusion_models.py          # MultimodalCrossAttentionNet & ConcatFusionNet
│   │   └── calibration.py            # Temperature scaling, ECE, MC-dropout, abstention
│   ├── training/                     # Unified trainer, class weighting, metrics & plots
│   ├── xai/                          # Grad-CAM, Audio occlusion XAI, Cross-Attention XAI
│   ├── robustness/                   # Noise, resampling, compression, frame-drop, AV desync
│   └── optimization/                 # ONNX FP32 export, INT8 quantization & CPU benchmarks
├── scripts/                          # Dataset probing, download, preprocessing, training, eval
├── backend/                          # FastAPI REST API (PyTorch CPU + ONNX Runtime)
├── frontend/                         # React + Vite + TypeScript research dashboard
├── tests/                            # Automated pytest suite
├── datasets/                         # Raw, extracted, processed features, manifests, splits
├── checkpoints/                      # Saved .pt and .onnx artifacts
├── experiments/                      # Real experimental metrics, tables & plots
└── research/                         # Paper draft, references, architecture diagram & slides
```

---

## Installation (Windows 11 / Python 3.11 / CPU)

```powershell
# 1. Install Python dependencies (CPU PyTorch + torchvision)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Install Frontend dependencies
npm --prefix frontend install
```

---

## End-to-End Execution Commands

### 1. Acquire & Preprocess Official Dataset (AVLips v1.0)
See [datasets/ACCESS_REQUIRED.md](datasets/ACCESS_REQUIRED.md) for all evaluated official datasets (AVLips, PolyGlotFake, LAV-DF, SWAN-DF, FakeAVCeleb, AV-Deepfake1M/++, Mega-MMDF).

```powershell
python scripts/download_dataset.py --dataset avlips --skip-extract
python scripts/prepare_dataset.py --dataset avlips --max-per-class 200
```

### 2. Train & Compare All Models (Ablation Study)
```powershell
python scripts/train_experiments.py --epochs 10 --batch-size 8 --seed 42
```

### 3. Evaluate Robustness & Selective Abstention
```powershell
python scripts/evaluate_robustness.py
```

### 4. Export ONNX FP32 / INT8 & Benchmark CPU Latency
```powershell
python scripts/optimize_onnx.py
```

### 5. Run Automated Tests
```powershell
python -m pytest -v tests/
```

### 6. Launch Full-Stack Web Application
```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
# Note: Use `python -m uvicorn` (not bare `uvicorn.exe`) on Windows 11 with Smart App Control.
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite Dashboard (http://127.0.0.1:5173)
npm --prefix frontend run dev
```

---

## Team Contributions

The following is the team's agreed division of presentation responsibilities and module ownership for the project. It describes the areas each member is responsible for explaining and coordinating; it should not be interpreted as a claim about individual Git commit authorship.

| Team Member | Assigned Area | Responsibilities |
|---|---|---|
| **Semantika Sharma** | System Architecture, Backend & Integration | Explain the end-to-end architecture, FastAPI backend, React/Vite dashboard integration, model/API integration, and overall system workflow. |
| **Saniya Sawant** | Audio Deepfake Detection | Explain audio preprocessing, 16 kHz mono handling, Log-Mel/MFCC feature extraction, the ResNet18 audio encoder, and audio-branch evaluation. |
| **Nehal Garg** | Video Deepfake Detection & Explainability | Explain video frame sampling, YuNet face detection and cropping, the MobileNetV3-Small + Bi-GRU video encoder, Grad-CAM/frame-level explanations, and video-branch evaluation. |

**Shared project work:** Dataset preparation and verification, multimodal fusion experiments, robustness and calibration evaluation, testing, documentation, and final demonstration are collaborative project activities.

