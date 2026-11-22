# Dataset Documentation & Provenance Audit (`DATASET_DOCUMENTATION.md`)

**Active Benchmark Dataset:** **AVLips v1.0** (Official LipFD NeurIPS 2024 Release)  
**Audit Date:** 2026-11-21

---

## 1. Official Origin, Citation & Licensing

- **Dataset Name:** AVLips v1.0
- **Official Repository & Release:** [https://github.com/AaronComo/LipFD/releases](https://github.com/AaronComo/LipFD/releases) (tag `dataset`, archive `AVLips v1.0.tar.xz`, 8.62 GB compressed / ~16 GB uncompressed)
- **Primary Paper:** Liu, W., She, T., Liu, J., Li, B., Yao, D., Liang, Z., & Wang, R. (2024). *Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing DeepFakes*. Advances in Neural Information Processing Systems (NeurIPS 2024), Vol. 37.
- **License / Usage Terms:** Distributed directly by the original authors via their official GitHub release for academic and non-commercial research. No separate SPDX license file is embedded inside the `.tar.xz` archive; proper academic attribution to Liu et al. (2024) is mandatory.

---

## 2. Full Extracted Corpus vs. Active Experimental Subset

| Property | Full Extracted Archive (`datasets/extracted/AVLips/`) | Active CPU Experimental Subset (`datasets/manifests/master_manifest.csv`) |
| :--- | ---: | ---: |
| Real clips (`0_real/*.mp4` + `wav/0_real/*.wav`) | 3,396 paired clips | 300 paired clips |
| Fake clips (`1_fake/*.mp4` + `wav/1_fake/*.wav`) | 4,206 paired clips | 300 paired clips |
| **Total paired clips** | **7,602** | **600** (balanced 50/50 subset) |
| Corrupted / unreadable clips | N/A (not all preprocessed) | **0 / 600** |
| Mean YuNet CNN face detection rate | — | **99.97%** (`0.9997`) |
| Random sampling seed | — | `42` |

> **Transparency Statement:** All reported experiments in this repository were conducted on the balanced **600-clip subset** (`420` train / `90` val / `90` test) drawn deterministically (`seed=42`) from the 7,602 extracted official AVLips v1.0 clips to permit reproducible multi-model training and raw-media perturbation benchmarking on an 8-core Intel Core Ultra CPU. Results must be interpreted at this 600-clip scale rather than as full-corpus benchmarks.

---

## 3. Verified Audio-Video Pairing Audit

- **Filename & Path Pairing:** `100.0%` (`600/600`) exact stem correspondence between `0_real/<id>.mp4` ↔ `wav/0_real/<id>.wav` and `1_fake/<id>.mp4` ↔ `wav/1_fake/<id>.wav`.
- **Empirical Waveform Cross-Correlation:** On 10 sampled held-out test clips comparing the audio track extracted directly from the `.mp4` container via FFmpeg against the paired standalone `.wav` file:
  - Sample rates matched (`44,100 Hz` original -> resampled to `16,000 Hz` mono).
  - Duration alignment delta: `0.06 s` (AAC container framing padding).
  - Pearson waveform correlation: **`0.8570` to `1.0000`** (median **`0.9969`**), confirming genuine audio-visual pairing rather than mismatched cross-dataset stitching.

---

## 4. Split Structure, Uniqueness & Leakage Audit

| Split | Total Clips | Real (`0`) | Fake (`1`) | Unique Video Paths | Unique Video 64KB Hashes |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train.csv` | 420 | 210 | 210 | 420 | 420 |
| `val.csv` | 90 | 45 | 45 | 90 | 90 |
| `test.csv` | 90 | 45 | 45 | 90 | 90 |
| **Total** | **600** | **300** | **300** | **600** | **600** |

### Cross-Split Integrity Checks
- **Video file header hash overlaps:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- **Audio file header hash overlaps:** `train ∩ val = 1` (`598/600` unique audio headers — likely a lip-sync forgery reusing a source clip's audio track), **`train ∩ test = 0`**, **`val ∩ test = 0`**.
- **Test Set Isolation:** `test.csv` was **strictly excluded** from training, early stopping, hyperparameter selection, Temperature Scaling calibration, and validation threshold selection.
- **Important Terminology Correction (Speaker Identity):** Because AVLips v1.0 numbers clips sequentially (`0.mp4`, `1.mp4`, ...) without speaker-ID metadata, our splits are accurately classified as **clip-disjoint** (zero duplicate clips or test-set hash overlaps), **NOT verified speaker/identity-disjoint**.

---

## 5. Additional Evaluated Official Datasets (Pending Manual Access)

Full programmatically verified access status for 9 additional paired audio-visual datasets (**LAV-DF**, **FakeAVCeleb**, **SWAN-DF**, **AV-Deepfake1M**, **AV-Deepfake1M++**, **Mega-MMDF**, **PolyGlotFake**, **MAVOS-DD**, **DeepSpeak v2**) is documented in [datasets/ACCESS_REQUIRED.md](datasets/ACCESS_REQUIRED.md) and [datasets/manifests/dataset_probe_report.json](datasets/manifests/dataset_probe_report.json). Parsers for **LAV-DF** (including frame-level temporal forgery intervals), **FakeAVCeleb** (4-quadrant labels), and **PolyGlotFake** are implemented in [src/mm_deepfake/data/pairing.py](src/mm_deepfake/data/pairing.py).
