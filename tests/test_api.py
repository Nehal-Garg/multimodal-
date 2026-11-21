"""Automated integration tests for FastAPI inference, XAI, missing-modality, and error handling."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backend.main import app
from tests.test_preprocessing import _create_test_mp4, _create_test_wav


async def _req(method: str, url: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        return await ac.request(method, url, **kwargs)


def test_health_model_info_and_experiments_endpoints() -> None:
    r = asyncio.run(_req("GET", "/api/health"))
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r2 = asyncio.run(_req("GET", "/api/model-info"))
    assert r2.status_code == 200
    info = r2.json()
    assert "architecture" in info
    assert "cross-attention" in info["architecture"]["fusion_module"].lower()

    r3 = asyncio.run(_req("GET", "/api/experiments"))
    assert r3.status_code == 200


def test_audio_video_and_multimodal_api_endpoints(tmp_path: Path) -> None:
    wav = _create_test_wav(tmp_path / "voice.wav", duration_sec=1.5, sr=16000, stereo=False)
    mp4_av = _create_test_mp4(tmp_path / "clip_av.mp4", with_audio=True, num_frames=20)
    mp4_silent = _create_test_mp4(tmp_path / "clip_silent.mp4", with_audio=False, num_frames=20)

    # 1. Audio-only endpoint
    with open(wav, "rb") as f:
        r_a = asyncio.run(_req("POST", "/api/predict/audio", files={"file": ("voice.wav", f, "audio/wav")}))
    assert r_a.status_code == 200, r_a.text
    ja = r_a.json()
    assert ja["request_mode"] == "audio_only"
    assert ja["video_prediction"] is None
    assert ja["audio_xai"]["spectrogram_b64"].startswith("data:image/png;base64,")

    # 2. Video-only endpoint
    with open(mp4_silent, "rb") as f:
        r_v = asyncio.run(_req("POST", "/api/predict/video", files={"file": ("clip_silent.mp4", f, "video/mp4")}))
    assert r_v.status_code == 200, r_v.text
    jv = r_v.json()
    assert jv["request_mode"] == "video_only"
    assert jv["audio_prediction"] is None
    assert len(jv["video_xai"]["gradcam_frames"]) > 0

    # 3. Multimodal combined AV video endpoint
    with open(mp4_av, "rb") as f:
        r_m = asyncio.run(_req("POST", "/api/predict/multimodal", files={"video_file": ("clip_av.mp4", f, "video/mp4")}))
    assert r_m.status_code == 200, r_m.text
    jm = r_m.json()
    assert jm["media_metadata"]["audio_available"] is True
    assert jm["media_metadata"]["video_available"] is True
    assert jm["audio_prediction"] is not None
    assert jm["video_prediction"] is not None
    assert jm["cross_attention_b64"].startswith("data:image/png;base64,")

    # 4. Multimodal endpoint with silent MP4 -> explicit video-only fallback (no fake audio score!)
    with open(mp4_silent, "rb") as f:
        r_s = asyncio.run(_req("POST", "/api/predict/multimodal", files={"video_file": ("clip_silent.mp4", f, "video/mp4")}))
    assert r_s.status_code == 200, r_s.text
    js = r_s.json()
    assert js["media_metadata"]["audio_available"] is False
    assert js["audio_prediction"] is None
    assert js["modality_contribution"]["mode"] == "video_only_fallback"


def test_api_input_validation_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.txt"
    bad.write_text("not media")
    with open(bad, "rb") as f:
        r = asyncio.run(_req("POST", "/api/predict/audio", files={"file": ("bad.txt", f, "text/plain")}))
    assert r.status_code == 400

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with open(empty, "rb") as f:
        r2 = asyncio.run(_req("POST", "/api/predict/audio", files={"file": ("empty.wav", f, "audio/wav")}))
    assert r2.status_code == 400
