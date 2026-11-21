# Conference Presentation Outline — Multi-Modal Deepfake Detection

**Event Date:** 19 December 2026  
**Format:** 12-Minute Technical Presentation + 3-Minute Live System Demo & Q&A

---

## Slide-by-Slide Deck Plan

### Slide 1 — Title & Motivation
- **Title:** Reliable & Explainable Multi-Modal Deepfake Detection via Sequence-Level Bidirectional Cross-Attention
- **Key Message:** Modern deepfakes forge both voice and facial articulation; detection must jointly model temporal audio-visual alignment, abstain when uncertain, and run transparently on standard CPU hardware.

### Slide 2 — Problem & Research Gaps
- Unimodal blind spots (audio-only misses silent lip-sync swaps; video-only misses voice cloning).
- Pooled vector fusion loses fine-grained phoneme-to-lip temporal correspondence.
- Missing modalities and degraded real-world media break uncalibrated black-box detectors.

### Slide 3 — Datasets Audited & Active Benchmark
- Programmatic audit of 10 official paired audio-visual datasets (AVLips v1.0, PolyGlotFake, LAV-DF, FakeAVCeleb, SWAN-DF, AV-Deepfake1M/++, Mega-MMDF, MAVOS-DD, DeepSpeak v2).
- Identity-disjoint 70/15/15 split verification (zero speaker/clip leakage).

### Slide 4 — End-to-End Multimodal Architecture
- Visual diagram (`research/architecture_diagram.md`).
- **Audio Branch:** 16 kHz Mono -> Log Mel (64×401) + MFCC/Delta -> 2-ch ResNet18 -> Temporal Audio Tokens.
- **Video Branch:** OpenCV Uniform Sampling (16 frames) -> Haar Face Crop (160×160) -> MobileNetV3-Small -> 2-Layer Bi-GRU -> Temporal Video Tokens + Frame-Wise Anomaly Scores.

### Slide 5 — Sequence-Level Bidirectional Cross-Attention & Missing-Modality Safety
- Audio-to-Video & Video-to-Audio Multi-Head Attention (4 heads, sinusoidal temporal encoding).
- Learned reliability gate `(w_audio, w_video)` + discrepancy vector `|a - v|`.
- Explicit missing-modality routing (silent video -> video-only head; zero fabricated modality predictions).

### Slide 6 — Ablation Study & Quantitative Results
- Side-by-side comparison table & ROC curves (`experiments/roc_comparison.png`):
  - Audio-Only Baseline
  - Video-Only Baseline
  - Concatenation Fusion Baseline
  - Bidirectional Cross-Attention Fusion

### Slide 7 — Explainable AI (Forensic Interpretability)
- Video spatial Grad-CAM overlays on facial regions + Bi-GRU temporal frame anomaly bar chart.
- Audio Log Mel-Spectrogram, MFCC, and time-frequency occlusion attribution (Δ Logit).
- Bidirectional Cross-Attention alignment heatmaps + modality conflict warnings.

### Slide 8 — Calibration, Robustness & Selective Abstention
- Temperature scaling ECE reduction + MC-Dropout epistemic uncertainty.
- Stress testing under audio noise, narrowband resampling, video compression, 35% frame drop, and +350 ms AV desynchronization (`experiments/robustness_chart.png`).

### Slide 9 — CPU Optimization & Deployment Benchmarks
- PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8 size, latency (ms), throughput, and accuracy preservation on Intel Core Ultra CPU.

### Slide 10 — Live Demonstration (FastAPI + React Dashboard)
- Live upload of real & deepfake clips showing real-time multimodal verdict, confidence calibration, Grad-CAM frames, Mel-spectrogram/MFCC occlusion, cross-attention alignment, and downloadable forensic report.

### Slide 11 — Limitations, Ethical Considerations & Future Work
- Pending gated benchmark expansion (LAV-DF temporal localization, FakeAVCeleb 4-quadrant evaluation, SWAN-DF).
- Responsible forensic use: human-in-the-loop verification + selective abstention.
