"""Compile real browser walkthrough screenshots into a smooth H.264 MP4 demo video."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SHOT_DIR = Path(
    r"C:\Users\LENOVO\.gemini\antigravity\brain\89e90d76-0706-4751-8c83-4bee510eaef5\browser_sandbox\screenshots"
)
OUT_MP4 = Path(r"D:\MultiModal-Deepfake-Detection\demo_walkthrough.mp4")

SLIDES: List[Tuple[str, str, str, float]] = [
    (
        "step_2_shot_1.png",
        "Step 1 — Dashboard Overview & Live System Status",
        "FastAPI Online | Trained Multimodal Checkpoint Loaded | ONNX Runtime Ready",
        3.5,
    ),
    (
        "step_6_shot_1.png",
        "Step 2 — Upload Paired Audio-Video Clip (AVLips v1.0 Held-Out Test Sample)",
        "Live HTML5 video preview for fake_611.mp4 before running multimodal detection + XAI",
        3.5,
    ),
    (
        "step_8_shot_1.png",
        "Step 3 — Live Multimodal Verdict & Calibrated Confidence",
        "Final Verdict: FAKE (79.8% Calibrated P(Fake)) with downloadable Markdown & JSON reports",
        4.5,
    ),
    (
        "step_10_shot_1.png",
        "Step 4 — Modality-Wise Breakdown, Agreement & Uncertainty Calibration",
        "Audio Branch: FAKE (65.6%) | Video Branch: FAKE (65.2%) | Entropy: 0.726 bits | MC-Std: 0.0146",
        4.0,
    ),
    (
        "step_12_shot_1.png",
        "Step 5 — Bidirectional Audio <-> Video Cross-Attention Alignment",
        "Learned Multi-Head Cross-Attention heatmaps between temporal audio tokens and Bi-GRU video tokens",
        4.0,
    ),
    (
        "step_14_shot_1.png",
        "Step 6 — Video Explainability: Bi-GRU Temporal Evidence & Spatial Grad-CAM",
        "Per-frame manipulation probabilities (F0-F15) and Grad-CAM facial attention heatmaps",
        4.5,
    ),
    (
        "step_16_shot_1.png",
        "Step 7 — Audio Explainability: Log Mel-Spectrogram, MFCC & Occlusion Attribution",
        "Time-segment occlusion delta-logit plot and frequency-band sensitivity table",
        4.5,
    ),
    (
        "step_18_shot_1.png",
        "Step 8 — Model Comparison & Ablation Study (Held-Out Test Set)",
        "Audio-Only (0.7437 AUC) vs Video-Only (0.8578) vs Concat (0.8963) vs Cross-Attention (0.8523)",
        4.5,
    ),
    (
        "step_20_shot_1.png",
        "Step 9 — ROC Curves, Confusion Matrix, Training Curves & Dataset Visualizations",
        "Publication-ready diagnostic figures served directly from real experiment runs",
        4.5,
    ),
    (
        "step_22_shot_1.png",
        "Step 10 — Robustness Stress Tests & Selective Abstention",
        "Clean vs Noise, Band-Limiting, Compression, 35% Frame Drop & +350ms AV Desynchronization",
        4.0,
    ),
    (
        "step_24_shot_1.png",
        "Step 11 — Robustness Chart & CPU Optimization Benchmarks",
        "ONNX Runtime FP32 achieves 28.85 ms latency (6.73x speedup vs PyTorch FP32) with 100% agreement",
        4.5,
    ),
    (
        "step_26_shot_1.png",
        "Step 12 — Architecture Specification, Checkpoints & Leakage-Free Dataset Manifest",
        "Complete end-to-end transparency: 600 AVLips clips, 99.97% YuNet face rate, zero split leakage",
        4.0,
    ),
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_title_frame(width: int, height: int) -> np.ndarray:
    img = Image.new("RGB", (width, height), (11, 17, 32))
    draw = ImageDraw.Draw(img)
    f_title = load_font(44, bold=True)
    f_sub = load_font(24, bold=False)
    f_meta = load_font(20, bold=False)

    draw.rectangle([0, 0, width, 10], fill=(56, 189, 248))
    draw.rectangle([0, height - 10, width, height], fill=(37, 99, 235))

    lines = [
        ("Multi-Modal Deepfake Detection", f_title, (241, 245, 249), height // 2 - 95),
        (
            "Audio (ResNet18) + Video (MobileNetV3 + Bi-GRU) + Bidirectional Cross-Attention",
            f_sub,
            (56, 189, 248),
            height // 2 - 20,
        ),
        (
            "Live System Walkthrough: Inference, Explainable AI, Ablations, Robustness & ONNX CPU",
            f_meta,
            (148, 163, 184),
            height // 2 + 35,
        ),
        (
            "Evaluated on Official AVLips v1.0 Paired Audio-Visual Dataset",
            f_meta,
            (110, 231, 183),
            height // 2 + 80,
        ),
    ]
    for text, font, color, y in lines:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) // 2, y), text, font=font, fill=color)
    return np.asarray(img, dtype=np.uint8)


def render_slide_frame(img_path: Path, title: str, subtitle: str, width: int, height: int) -> np.ndarray:
    banner_h = 96
    content_h = height - banner_h
    canvas = Image.new("RGB", (width, height), (11, 17, 32))

    shot = Image.open(img_path).convert("RGB")
    scale = min(width / shot.width, content_h / shot.height)
    new_w, new_h = int(shot.width * scale), int(shot.height * scale)
    shot_resized = shot.resize((new_w, new_h), Image.Resampling.LANCZOS)
    ox = (width - new_w) // 2
    oy = (content_h - new_h) // 2
    canvas.paste(shot_resized, (ox, oy))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, content_h, width, height], fill=(15, 23, 42))
    draw.line([(0, content_h), (width, content_h)], fill=(56, 189, 248), width=3)

    f_t = load_font(26, bold=True)
    f_s = load_font(19, bold=False)
    draw.text((28, content_h + 14), title, font=f_t, fill=(248, 250, 252))
    draw.text((28, content_h + 52), subtitle, font=f_s, fill=(148, 163, 184))
    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    width, height, fps = 1280, 720, 24
    fade_frames = 10  # ~0.4s crossfade

    frames_seq: List[Tuple[np.ndarray, float]] = [(render_title_frame(width, height), 3.0)]
    for fname, title, sub, dur in SLIDES:
        p = SHOT_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing screenshot: {p}")
        frames_seq.append((render_slide_frame(p, title, sub, width, height), dur))

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "fast",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_written = 0
    for idx, (frame, dur) in enumerate(frames_seq):
        n_hold = int(round(dur * fps))
        raw = frame.tobytes()
        for _ in range(n_hold):
            proc.stdin.write(raw)
            total_written += 1

        if idx + 1 < len(frames_seq):
            nxt = frames_seq[idx + 1][0]
            f0 = frame.astype(np.float32)
            f1 = nxt.astype(np.float32)
            for k in range(1, fade_frames + 1):
                alpha = k / float(fade_frames + 1)
                blended = np.clip((1.0 - alpha) * f0 + alpha * f1, 0, 255).astype(np.uint8)
                proc.stdin.write(blended.tobytes())
                total_written += 1

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-500:]}")

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"[video] Created {OUT_MP4} ({size_mb:.2f} MB, {total_written / fps:.1f}s @ {fps}fps, {width}x{height})")


if __name__ == "__main__":
    main()
