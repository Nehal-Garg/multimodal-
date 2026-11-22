# Methodology (`METHODOLOGY.md`)

This document specifies the exact preprocessing pipelines, neural network architectures, training objectives, calibration procedures, explainability methods, perturbation suites, and latency benchmarking protocols implemented in `src/mm_deepfake/`.

---

## 1. Modality Preprocessing Pipelines

### 1.1 Audio Preprocessing (`src/mm_deepfake/data/audio_preprocess.py`)
1. Audio is loaded via `soundfile` (for `.wav`/`.flac`) or extracted from `.mp4` containers via bundled `imageio-ffmpeg` (`pcm_s16le`, mono, `16,000 Hz`).
2. Waveforms undergo zero-mean peak normalization and fixed-length framing to `4.0 s` (`64,000` samples) using centered truncation or zero-padding (recording `valid_ratio`).
3. Two aligned time-frequency representations (`n_fft=512`, `win_length=400`, `hop_length=160` -> `T=401` frames) are computed using `librosa` (with an exact pure-SciPy STFT + Slaney Mel filterbank + DCT-II fallback resilient to OS DLL policies):
   - Channel 0: Instance-standardized 64-bin Log Mel-Spectrogram (`[64, 401]`).
   - Channel 1: Instance-standardized 40 MFCCs concatenated with 24 low-order MFCC deltas (`[64, 401]`).
4. Combined input tensor: $X_a \in \mathbb{R}^{2 \times 64 \times 401}$.

### 1.2 Video Preprocessing (`src/mm_deepfake/data/video_preprocess.py`)
1. `T = 16` frames are uniformly sampled across clip duration via direct OpenCV frame seeking (with bounded sequential fallback for non-seekable streams).
2. Degenerate or corrupted frames (`std < 1.0`, empty, wrong shape) are filtered and counted.
3. Frontal/near-frontal faces are localized using **OpenCV 5.0 `FaceDetectorYN` (YuNet CNN**, `checkpoints/face_detection_yunet_2023mar.onnx`) on every 2nd frame with temporal bounding-box smoothing (`25%` margin crop, upper-center fallback if undetected).
4. Cropped faces are resized to `160 × 160` RGB and ImageNet-normalized -> $X_v \in \mathbb{R}^{16 \times 3 \times 160 \times 160}$.

---

## 2. Unimodal & Multimodal Architectures

### 2.1 Audio Encoder (`AudioDeepfakeNet`, 11.31M params)
- Pretrained ImageNet **ResNet18** with `conv1` adapted from 3 channels to 2 channels by averaging RGB filter weights.
- `layer4` produces `[B, 512, F', T_a]`. Pooling strictly over the frequency axis preserves $T_a$ temporal audio tokens projected to $H_a \in \mathbb{R}^{B \times T_a \times 256}$.
- Attentive temporal pooling produces global embedding $e_a \in \mathbb{R}^{B \times 256}$ and unimodal logit $z_a$.

### 2.2 Video Spatial-Temporal Encoder (`VideoDeepfakeNet`, 1.74M params)
- Spatial branch: Pretrained ImageNet **MobileNetV3-Small** (or optional **EfficientNet-B0**) extracts per-frame spatial descriptors projected to `[B, 16, 256]`.
- Temporal branch: 2-layer **Bidirectional GRU** (`hidden=128` per direction -> `256`) with residual connection produces temporal frame tokens $H_v \in \mathbb{R}^{B \times 16 \times 256}$.
- Per-frame manipulation head outputs $z_{\text{frame}} \in \mathbb{R}^{B \times 16}$ (for temporal evidence), while attentive pooling yields $e_v \in \mathbb{R}^{B \times 256}$ and video logit $z_v$.

### 2.3 Fusion Variants (Ablation Progression)
1. **Concatenation Fusion (`ConcatFusionNet`, 13.17M params):** Concatenates $[e_a \parallel e_v] \in \mathbb{R}^{512} \rightarrow \text{MLP} \rightarrow z_{\text{fused}}$.
2. **Bidirectional Cross-Attention (`MultimodalCrossAttentionNet`, 14.49M params):**
   - Aligns $H_a, H_v$ to $d=256$, adds sinusoidal positional encodings, and computes Audio→Video and Video→Audio 4-head cross-attention with key-padding masks, residual connections, LayerNorm, and FFNs.
   - Attentive pooling produces $p_a, p_v$, fused via learned gate weights $(w_a, w_v)$, element-wise product $p_a \odot p_v$, and cross-modal discrepancy $|p_a - p_v|$.
   - **v2 Regularized Protocol (`cross_attention_v2`):** Fixes v1 overfitting & gate collapse via label smoothing (`0.05`), mild gate-entropy regularization (`0.03`), differential backbone/head learning rates (`0.15×` vs `0.50×`), and validation-loss-penalized checkpoint selection.
3. **Reliability-Aware Adaptive Cross-Attention (`ReliabilityAwareMultimodalNet` — Research Extension):**
   - Computes 4 deterministic signal-quality proxies directly from audio (`active_ratio`, `dynamic_range_proxy`, `hf_energy_ratio`, `temporal_flux_proxy`) and 4 from video (`face_rate`, `sharpness_proxy`, `temporal_motion_proxy`, `contrast_proxy`) in `src/mm_deepfake/data/quality.py`.
   - Applies `LayerNorm` to both pooled cross-attended embeddings before reliability estimation to eliminate ResNet18 vs MobileNetV3 magnitude imbalance.
   - Dedicated reliability sub-networks estimate $r_a, r_v \in (0, 1)$ conditioned on `[LayerNorm(pooled), quality]` and compute temperature-stabilized adaptive weights $(w_a, w_v)$ trained with single-modality degradation augmentation (`p=0.28`).
4. **Explicit Missing-Modality Routing:** Across all multimodal models, if either stream is missing (`audio_mask == 0` or `video_mask == 0`), the forward pass routes explicitly to the active unimodal head and returns `NaN`/`null` for the absent modality rather than fabricating a prediction.

---

## 3. Training, Calibration & Selective Abstention

- **Multi-Task Objective:** $\mathcal{L} = \mathcal{L}_{\text{BCE}}(z_{\text{fused}}, \tilde{y}) + 0.35\,\mathcal{L}_{\text{BCE}}(z_a, \tilde{y}_a) + 0.35\,\mathcal{L}_{\text{BCE}}(z_v, \tilde{y}_v) - \lambda_H H(w_a, w_v)$.
- **Validation-Only Per-Branch Calibration:** Scalar temperatures $(T_{\text{fused}}, T_{\text{audio}}, T_{\text{video}})$ are fitted independently on `val.csv` minimizing validation NLL (`src/mm_deepfake/models/calibration.py`). Calibration quality is evaluated on held-out `test.csv` via **ECE**, **Brier Score**, and **Reliability Diagrams** (before vs. after scaling).
- **Uncertainty & Abstention:** 5-pass MC-Dropout estimates epistemic standard deviation $\sigma_{\text{MC}}$ alongside predictive Shannon entropy. Samples with calibrated confidence $< 0.65$ or $\sigma_{\text{MC}} > 0.18$ abstain (`UNCERTAIN (ABSTAIN)`).

---

## 4. Explainability, Raw-Media Robustness & Latency Methodology

- **Explainability:** Real backward-hook **Grad-CAM** on `MobileNetV3.features[-1]`, Bi-GRU frame anomaly scores, audio Log Mel-Spectrogram / MFCC, time-segment & frequency-band occlusion (`Δ Logit`), and `A↔V` cross-attention maps.
- **True Signal/Codec Robustness:** Applied directly to all 90 raw `.wav`/`.mp4` held-out test clips without altering ground-truth labels: waveform AWGN (`15 dB`, `5 dB`), polyphase `8 kHz` resampling, FFmpeg `32 kbps` AAC compression, OpenCV `JPEG Q=25`, `33%` temporal frame drop, and `+350 ms` waveform desynchronization.
- **Separated Latency Benchmarking:** Evaluated on an identical real test clip (`611.mp4`, `batch_size=1`, 5 warmups, 30 timed runs on Intel Core Ultra CPU) explicitly separating: (i) Audio/Video Preprocessing, (ii) Model-Only Forward Pass (PyTorch FP32 vs ONNX FP32 vs ONNX INT8), (iii) End-to-End Inference (no XAI), and (iv) Full Interactive XAI Pipeline.
