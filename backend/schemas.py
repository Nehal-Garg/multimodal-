"""Pydantic schemas and validation constants for the FastAPI inference server."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB upload cap
ALLOWED_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class HealthResponse(BaseModel):
    status: str
    device: str
    trained_checkpoint_loaded: bool
    onnx_runtime_available: bool
    available_checkpoints: List[str]


class ModelInfoResponse(BaseModel):
    project_title: str
    architecture: Dict[str, Any]
    checkpoints: Dict[str, Any]
    calibration_temperature: float
    abstention_threshold: float
    trained_checkpoint_loaded: bool
    warning: Optional[str] = None


class PredictionResponse(BaseModel):
    request_mode: str
    runtime_used: str
    trained_checkpoint_loaded: bool
    warning: Optional[str] = None
    processing_time_ms: float
    media_metadata: Dict[str, Any]
    fused_prediction: Dict[str, Any]
    audio_prediction: Optional[Dict[str, Any]] = None
    video_prediction: Optional[Dict[str, Any]] = None
    modality_contribution: Dict[str, Any]
    reliability_summary: Dict[str, Any]
    audio_xai: Optional[Dict[str, Any]] = None
    video_xai: Optional[Dict[str, Any]] = None
    cross_attention_b64: Optional[str] = None
