# System Architecture Diagram — Multi-Modal Deepfake Detection

```mermaid
flowchart TD
    IN["Input Media (Combined MP4 / Paired Audio+Video / Unimodal)"]

    subgraph AudioBranch["Audio Modality Branch"]
        A1["Audio Loader & FFmpeg Extractor (16 kHz Mono, Peak Norm)"]
        A2["Dual Time-Frequency Features: Log Mel-Spec (64x401) + MFCC/Delta (64x401)"]
        A3["ResNet18 CNN Feature Extractor (2-ch Adapted Conv1)"]
        A4["Frequency Pooling -> Temporal Audio Tokens [B, T_a, 256]"]
        A5["Attentive Pooling -> Audio Classification Head"]
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph VideoBranch["Video Spatial-Temporal Branch"]
        V1["OpenCV Uniform Frame Sampler (T=16 frames)"]
        V2["Haar Cascade Face Detector & Margin Crop (160x160 RGB)"]
        V3["Spatial Backbone (MobileNetV3-Small / EfficientNet-B0)"]
        V4["2-Layer Bidirectional GRU -> Temporal Video Tokens [B, T_v=16, 256]"]
        V5["Frame-Wise Anomaly Head + Attentive Pooling -> Video Head"]
        V1 --> V2 --> V3 --> V4 --> V5
    end

    subgraph CrossAttention["Bidirectional Cross-Attention & Reliability Gate"]
        CA1["Linear Alignment + LayerNorm + Sinusoidal Positional Encoding"]
        CA2["Audio-to-Video Multi-Head Cross-Attention (4 Heads, Masked)"]
        CA3["Video-to-Audio Multi-Head Cross-Attention (4 Heads, Masked)"]
        CA4["Modality Reliability Gate (w_audio, w_video) + Discrepancy |a - v|"]
        CA5["Explicit Missing-Modality Router (No Fabricated Fallback)"]
        CA1 --> CA2
        CA1 --> CA3
        CA2 --> CA4
        CA3 --> CA4
        CA4 --> CA5
    end

    subgraph CalibrationXAI["Calibration, Uncertainty, XAI & Deployment"]
        OUT1["Temperature Scaling + MC-Dropout Std + Selective Abstention"]
        OUT2["Video Grad-CAM + Frame Evidence + Audio Occlusion + Cross-Attn Map"]
        OUT3["FastAPI Backend (PyTorch CPU / ONNX Runtime FP32 & INT8)"]
        OUT4["React + Vite Research Dashboard & Downloadable Forensic Report"]
        OUT1 --> OUT3 --> OUT4
        OUT2 --> OUT3
    end

    IN --> A1
    IN --> V1
    A4 --> CA1
    V4 --> CA1
    A5 --> CA5
    V5 --> CA5
    CA5 --> OUT1
    A3 --> OUT2
    V3 --> OUT2
    CA2 --> OUT2
```
