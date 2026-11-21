# Dataset Access & Evaluation Report

This document summarizes official, legally accessible paired audio-visual deepfake datasets evaluated for the **Multi-Modal Deepfake Detection** project (verified programmatically via official Hugging Face, GitHub, and Zenodo APIs on 2026-11-21).

> Policy: Only official author-maintained sources are used. No unauthorized mirrors or synthetic cross-dataset audio/video stitching are permitted.

---

## 1. Summary Comparison of Evaluated Datasets

| Dataset | Official Source | License / Terms | Access Status | Paired AV | Temporal Annotations | Est. Storage | Status in Project |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **AVLips v1.0** (LipFD, NeurIPS 2024) | [github.com/AaronComo/LipFD/releases](https://github.com/AaronComo/LipFD/releases) | Research / Academic (Author GitHub release) | **Public Direct Download** (Google Drive linked in official release) | Yes (`.mp4` + `.wav` per clip) | Clip-level audio-visual lip-sync forgery | ~9 GB archive / ~16 GB extracted | **Primary downloadable benchmark** |
| **PolyGlotFake** (Kyushu Univ., 2024) | [github.com/tobuta/PolyGlotFake](https://github.com/tobuta/PolyGlotFake) | Research / Academic (Author GitHub README) | **Public Direct Download** (Google Drive linked in official README) | Yes (`.mp4` with paired real/cloned audio & lip-sync) | Clip-level multimodal forgery across 7 languages | Moderate (HD `.mp4` clips) | **Secondary downloadable benchmark** |
| **LAV-DF** (Cai et al., DICTA 2022 / CVIU 2023) | [huggingface.co/datasets/ControlNet/LAV-DF](https://huggingface.co/datasets/ControlNet/LAV-DF) | CC BY-NC 4.0 | **Gated (`auto`)** — requires HF login + clicking Terms agreement | Yes (same original clip, content-driven AV edits) | **Yes** (frame/timestamp forgery intervals) | ~24.4 GB (`LAV-DF.tar`) | **Manual HF acceptance required** |
| **SWAN-DF** (Idiap, IJCB 2023) | [doi.org/10.34777/k9rc-7k31](https://doi.org/10.34777/k9rc-7k31) / [idiap.ch/en/scientific-research/data/swan-df](https://www.idiap.ch/en/scientific-research/data/swan-df) | Idiap Research EULA | **Restricted** — requires Idiap EULA approval | Yes (DeepFaceLab + YourTTS/DiffVC/HiFiVC/FreeVC) | Clip-level (24,000 fake videos + SWAN real) | ~50+ GB | **Manual Idiap EULA required** |
| **AV-Deepfake1M** (Cai et al., ACM MM 2024) | [huggingface.co/datasets/ControlNet/AV-Deepfake1M](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M) | CC / Research EULA | **Gated (`manual`)** — manual approval via HF & registration | Yes (LLM-driven AV edits) | **Yes** (exact modified segments) | >500 GB | **Manual approval required** |
| **AV-Deepfake1M++** (2025 Challenge) | [huggingface.co/datasets/ControlNet/AV-Deepfake1M-PlusPlus](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M-PlusPlus) | Custom EULA ([deepfakes1m.github.io](https://deepfakes1m.github.io/)) | **Gated (`manual`)** — EULA registration required | Yes | **Yes** | >1 TB | **Manual approval required** |
| **Mega-MMDF** (DeepfakeBench-MM) | [huggingface.co/datasets/zaqxsw0526/MMDF](https://huggingface.co/datasets/zaqxsw0526/MMDF) | CC BY-NC 4.0 | **Gated (`auto`)** — requires HF login + Terms agreement | Yes (21 generation pipelines) | Clip-level | >300 GB | **Manual HF acceptance required** |
| **FakeAVCeleb** (Khalid et al., NeurIPS 2021) | [github.com/DASH-Lab/FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) | Academic Data Use Agreement | **Manual Approval** — Google Form ([bit.ly/38prlVO](https://bit.ly/38prlVO)) | Yes (4 categories: RVRA, FVRA, RVFA, FVFA) | Clip-level | ~35 GB | **Manual form submission required** |
| **MAVOS-DD** (Univ. Bucharest, 2025) | [huggingface.co/datasets/unibuc-cs/MAVOS-DD](https://huggingface.co/datasets/unibuc-cs/MAVOS-DD) | Research | **Gated (`auto`)** — requires HF login + Terms | Yes (multilingual open-set) | Clip-level | ~308 GB | **Manual HF acceptance required** |
| **DeepSpeak v2** (Farid Lab, UC Berkeley) | [huggingface.co/datasets/faridlab/deepspeak_v2](https://huggingface.co/datasets/faridlab/deepspeak_v2) | Academic / Research | **Gated** — requires HF login + institutional verification | Yes (webcam talking/gesturing) | Clip-level | ~100+ GB | **Manual HF acceptance required** |

---

## 2. Step-by-Step Instructions to Unlock Gated Datasets

### A. LAV-DF (Strongly Recommended for Temporal Forgery Localization)
1. Visit [https://huggingface.co/datasets/ControlNet/LAV-DF](https://huggingface.co/datasets/ControlNet/LAV-DF).
2. Sign in to Hugging Face and click **"Agree and access repository"** after reviewing `TERMS_AND_CONDITIONS.md` (auto-approved).
3. Authenticate locally via `huggingface-cli login` (or set `HF_TOKEN`).
4. Run our ingestion script:
   ```powershell
   python scripts/download_dataset.py --dataset lavdf --hf-token $env:HF_TOKEN
   ```
5. Extract `LAV-DF.tar` (24.4 GB) into `datasets/extracted/LAV-DF/` and run `python scripts/prepare_dataset.py --dataset lavdf`.

### B. FakeAVCeleb (4-Quadrant Audio/Video Modality Labels: RVRA, FVRA, RVFA, FVFA)
1. Open the official repository: [https://github.com/DASH-Lab/FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb).
2. Submit the official request form linked there ([https://bit.ly/38prlVO](https://bit.ly/38prlVO)) with your institutional email.
3. Once DASH-Lab emails the authorized download script, place extracted clips into `datasets/extracted/FakeAVCeleb/` and run `python scripts/prepare_dataset.py --dataset fakeavceleb`.

### C. SWAN-DF (Idiap Research Institute)
1. Visit [https://www.idiap.ch/en/scientific-research/data/swan-df](https://www.idiap.ch/en/scientific-research/data/swan-df) (DOI: `10.34777/k9rc-7k31`).
2. Complete the Idiap End User License Agreement (EULA) for both the SWAN real database and SWAN-DF deepfake database.
3. Download approved archives into `datasets/raw/swan-df/`.

### D. AV-Deepfake1M / AV-Deepfake1M++ & Mega-MMDF
1. **AV-Deepfake1M / ++**: Register via [https://deepfakes1m.github.io/](https://deepfakes1m.github.io/) and request access on [ControlNet/AV-Deepfake1M](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M).
2. **Mega-MMDF**: Accept CC BY-NC 4.0 terms on [https://huggingface.co/datasets/zaqxsw0526/MMDF](https://huggingface.co/datasets/zaqxsw0526/MMDF) (auto-approved with HF account).

---

## 3. Active Automated Acquisition (No Manual Gate)

To avoid blocking end-to-end training and experimental evaluation while gated approvals are pending, this project executes automated download and preprocessing on officially open-distributed paired audio-visual deepfake datasets (**AVLips v1.0** / **PolyGlotFake**), maintaining full support in `scripts/prepare_dataset.py` for **LAV-DF** and **FakeAVCeleb** as soon as those archives are placed in `datasets/extracted/`.
