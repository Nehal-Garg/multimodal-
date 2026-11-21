"""Central configuration for preprocessing, models, training, and inference."""

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
EXTRACTED_DIR = DATASETS_DIR / "extracted"
PROCESSED_DIR = DATASETS_DIR / "processed"
MANIFESTS_DIR = DATASETS_DIR / "manifests"
SPLITS_DIR = DATASETS_DIR / "splits"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    duration_sec: float = 4.0
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 64
    n_mfcc: int = 40
    fmin: float = 20.0
    fmax: float = 8000.0
    target_frames: int = 401  # ~4.0 sec at 10ms hop

    @property
    def target_samples(self) -> int:
        return int(self.sample_rate * self.duration_sec)


@dataclass
class VideoConfig:
    num_frames: int = 16
    image_size: int = 160
    face_margin: float = 0.25
    min_face_size: int = 32
    imagenet_mean: tuple = (0.485, 0.456, 0.406)
    imagenet_std: tuple = (0.229, 0.224, 0.225)


@dataclass
class ModelConfig:
    audio_embed_dim: int = 256
    video_embed_dim: int = 256
    fusion_dim: int = 256
    num_heads: int = 4
    dropout: float = 0.3
    video_backbone: str = "mobilenet_v3_small"  # CPU-friendly pretrained backbone; supports efficientnet_b0 too
    temporal_hidden_dim: int = 128
    temporal_layers: int = 2
    freeze_backbone_layers: bool = True
    use_pretrained: bool = True


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 8
    epochs: int = 12
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 5
    num_workers: int = 0  # Safe on Windows CPU
    abstention_threshold: float = 0.65


@dataclass
class ProjectConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = ProjectConfig()
