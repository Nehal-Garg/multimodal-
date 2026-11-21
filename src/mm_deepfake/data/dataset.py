"""PyTorch Dataset and DataLoader utilities for cached multimodal deepfake features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from mm_deepfake.config import AudioConfig, VideoConfig


class MultimodalFeatureDataset(Dataset):
    """Loads preprocessed `.npz` multimodal samples with explicit modality availability flags.

    Supports:
    - Cached `.npz` files created by `scripts/prepare_dataset.py`
    - Optional training-time lightweight augmentation (SpecAugment masking + random horizontal flip)
    - Explicit missing-modality simulation or handling (`audio_mask`, `video_mask`)
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        audio_cfg: AudioConfig = AudioConfig(),
        video_cfg: VideoConfig = VideoConfig(),
        augment: bool = False,
        modality_dropout_prob: float = 0.0,
    ) -> None:
        self.df = pd.read_csv(manifest_csv)
        if "feature_path" not in self.df.columns:
            raise ValueError(f"Manifest {manifest_csv} must contain 'feature_path' column.")
        # Keep only rows whose processed feature file exists
        self.df = self.df[self.df["feature_path"].apply(lambda p: isinstance(p, str) and Path(p).exists())].reset_index(drop=True)
        self.audio_cfg = audio_cfg
        self.video_cfg = video_cfg
        self.augment = augment
        self.modality_dropout_prob = modality_dropout_prob

    def __len__(self) -> int:
        return len(self.df)

    def _augment_audio(self, x: torch.Tensor) -> torch.Tensor:
        """Lightweight SpecAugment (frequency and time masking) + small Gaussian noise."""
        x = x.clone()
        _, f_bins, t_bins = x.shape
        if torch.rand(1).item() < 0.5:
            f_w = int(torch.randint(2, max(3, f_bins // 8), (1,)).item())
            f_0 = int(torch.randint(0, max(1, f_bins - f_w), (1,)).item())
            x[:, f_0 : f_0 + f_w, :] = 0.0
        if torch.rand(1).item() < 0.5:
            t_w = int(torch.randint(4, max(5, t_bins // 10), (1,)).item())
            t_0 = int(torch.randint(0, max(1, t_bins - t_w), (1,)).item())
            x[:, :, t_0 : t_0 + t_w] = 0.0
        if torch.rand(1).item() < 0.3:
            x = x + 0.02 * torch.randn_like(x)
        return x

    def _augment_video(self, x: torch.Tensor) -> torch.Tensor:
        """Consistent temporal horizontal flip and mild brightness jitter across all frames."""
        x = x.clone()
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[-1])
        if torch.rand(1).item() < 0.3:
            scale = float(0.9 + 0.2 * torch.rand(1).item())
            x = x * scale
        return x

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        npz_path = Path(row["feature_path"])
        data = np.load(npz_path)

        has_audio = bool(row.get("has_audio", True)) and "audio_combined" in data
        has_video = bool(row.get("has_video", True)) and "video_frames" in data

        if has_audio:
            audio = torch.from_numpy(data["audio_combined"].astype(np.float32))
        else:
            audio = torch.zeros((2, self.audio_cfg.n_mels, self.audio_cfg.target_frames), dtype=torch.float32)

        if has_video:
            # Stored as float16 or float32 [T, 3, H, W]
            video = torch.from_numpy(data["video_frames"].astype(np.float32))
        else:
            video = torch.zeros(
                (self.video_cfg.num_frames, 3, self.video_cfg.image_size, self.video_cfg.image_size),
                dtype=torch.float32,
            )

        if self.augment:
            if has_audio:
                audio = self._augment_audio(audio)
            if has_video:
                video = self._augment_video(video)
            # Optional modality dropout during multimodal training so fusion learns graceful degradation
            if self.modality_dropout_prob > 0.0 and has_audio and has_video:
                r = torch.rand(1).item()
                if r < self.modality_dropout_prob / 2.0:
                    has_audio = False
                    audio = torch.zeros_like(audio)
                elif r < self.modality_dropout_prob:
                    has_video = False
                    video = torch.zeros_like(video)

        return {
            "sample_id": str(row["sample_id"]),
            "audio": audio,
            "video": video,
            "audio_mask": torch.tensor(1.0 if has_audio else 0.0, dtype=torch.float32),
            "video_mask": torch.tensor(1.0 if has_video else 0.0, dtype=torch.float32),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "audio_label": torch.tensor(float(row.get("audio_label", row["label"])), dtype=torch.float32),
            "video_label": torch.tensor(float(row.get("video_label", row["label"])), dtype=torch.float32),
        }

    def get_class_counts(self) -> Dict[int, int]:
        counts = self.df["label"].value_counts().to_dict()
        return {0: int(counts.get(0, 0)), 1: int(counts.get(1, 0))}


def multimodal_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "sample_id": [b["sample_id"] for b in batch],
        "audio": torch.stack([b["audio"] for b in batch], dim=0),
        "video": torch.stack([b["video"] for b in batch], dim=0),
        "audio_mask": torch.stack([b["audio_mask"] for b in batch], dim=0),
        "video_mask": torch.stack([b["video_mask"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "audio_label": torch.stack([b["audio_label"] for b in batch], dim=0),
        "video_label": torch.stack([b["video_label"] for b in batch], dim=0),
    }
