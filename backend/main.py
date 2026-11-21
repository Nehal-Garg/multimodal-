"""Phase 10: FastAPI Backend for Multi-Modal Deepfake Detection."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.inference_service import DeepfakeInferenceService, PROJECT_ROOT
from backend.schemas import (
    ALLOWED_AUDIO_EXTS,
    ALLOWED_VIDEO_EXTS,
    MAX_UPLOAD_BYTES,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

app = FastAPI(
    title="Multi-Modal Deepfake Detection API",
    version="1.0.0",
    description="Audio + Video + Temporal Modelling + Bidirectional Cross-Attention Deepfake Detection API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = DeepfakeInferenceService()

# Serve generated experiment plots and dataset sample visualizations if present
exp_dir = PROJECT_ROOT / "experiments"
exp_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/static/experiments", StaticFiles(directory=str(exp_dir)), name="experiments_static")

manifests_dir = PROJECT_ROOT / "datasets" / "manifests"
manifests_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/static/manifests", StaticFiles(directory=str(manifests_dir)), name="manifests_static")


async def _save_validated_upload(upload: UploadFile, allowed_exts: set[str], tmp_dir: Path) -> Path:
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Uploaded file has no filename.")
    ext = Path(upload.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_exts)}",
        )
    dest = tmp_dir / f"upload{ext}"
    size = 0
    with open(dest, "wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                )
            f.write(chunk)
    if size == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return dest


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    service.reload_if_updated()
    return HealthResponse(
        status="ok",
        device="cpu",
        trained_checkpoint_loaded=service.trained_loaded,
        onnx_runtime_available=service.onnx_session is not None,
        available_checkpoints=service.list_available_checkpoints(),
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**service.get_model_info())


@app.get("/api/experiments")
async def get_experiments() -> dict:
    return service.get_experiment_artifacts()


@app.post("/api/predict/audio", response_model=PredictionResponse)
async def predict_audio(
    file: UploadFile = File(...),
    include_xai: bool = Form(True),
) -> PredictionResponse:
    tmp_dir = Path(tempfile.mkdtemp(prefix="mm_df_audio_"))
    try:
        saved = await _save_validated_upload(file, ALLOWED_AUDIO_EXTS | ALLOWED_VIDEO_EXTS, tmp_dir)
        result = service.infer_audio(saved, include_xai=include_xai)
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Audio inference failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/predict/video", response_model=PredictionResponse)
async def predict_video(
    file: UploadFile = File(...),
    include_xai: bool = Form(True),
) -> PredictionResponse:
    tmp_dir = Path(tempfile.mkdtemp(prefix="mm_df_video_"))
    try:
        saved = await _save_validated_upload(file, ALLOWED_VIDEO_EXTS, tmp_dir)
        result = service.infer_video(saved, include_xai=include_xai)
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Video inference failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/predict/multimodal", response_model=PredictionResponse)
async def predict_multimodal(
    video_file: Optional[UploadFile] = File(None),
    audio_file: Optional[UploadFile] = File(None),
    include_xai: bool = Form(True),
    runtime: str = Form("pytorch"),
) -> PredictionResponse:
    if video_file is None and audio_file is None:
        raise HTTPException(status_code=400, detail="Provide at least a video_file or an audio_file.")
    if runtime not in {"pytorch", "onnx"}:
        raise HTTPException(status_code=400, detail="runtime must be 'pytorch' or 'onnx'.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="mm_df_multi_"))
    try:
        v_path = await _save_validated_upload(video_file, ALLOWED_VIDEO_EXTS, tmp_dir) if video_file else None
        a_path = await _save_validated_upload(audio_file, ALLOWED_AUDIO_EXTS, tmp_dir) if audio_file else None
        result = service.infer_multimodal(
            video_path=v_path,
            audio_path=a_path,
            include_xai=include_xai,
            runtime=runtime,
        )
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Multimodal inference failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/explain", response_model=PredictionResponse)
async def explain_media(
    video_file: Optional[UploadFile] = File(None),
    audio_file: Optional[UploadFile] = File(None),
) -> PredictionResponse:
    """Dedicated explainability endpoint always returning Grad-CAM, Spectrogram/MFCC, Occlusion & Cross-Attention."""
    if video_file is None and audio_file is None:
        raise HTTPException(status_code=400, detail="Provide video_file and/or audio_file for explainability.")
    tmp_dir = Path(tempfile.mkdtemp(prefix="mm_df_xai_"))
    try:
        v_path = await _save_validated_upload(video_file, ALLOWED_VIDEO_EXTS, tmp_dir) if video_file else None
        a_path = await _save_validated_upload(audio_file, ALLOWED_AUDIO_EXTS, tmp_dir) if audio_file else None
        result = service.infer_multimodal(
            video_path=v_path,
            audio_path=a_path,
            include_xai=True,
            runtime="pytorch",
        )
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Explainability computation failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
