"""Video frame extraction, OpenCV YuNet/Haar face detection & cropping, temporal sampling, and normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from mm_deepfake.config import CHECKPOINTS_DIR, VideoConfig

_YUNET_DETECTOR: Optional[object] = None
_HAAR_CASCADE: Optional[object] = None
_YUNET_PATH = CHECKPOINTS_DIR / "face_detection_yunet_2023mar.onnx"


def _get_yunet_detector(width: int, height: int) -> Optional[object]:
    """Load OpenCV 5.0+ FaceDetectorYN (YuNet CNN face detector) when weights are present."""
    global _YUNET_DETECTOR
    if not hasattr(cv2, "FaceDetectorYN") or not _YUNET_PATH.exists():
        return None
    if _YUNET_DETECTOR is None:
        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
            model=str(_YUNET_PATH),
            config="",
            input_size=(width, height),
            score_threshold=0.55,
            nms_threshold=0.3,
            top_k=50,
        )
    else:
        _YUNET_DETECTOR.setInputSize((width, height))
    return _YUNET_DETECTOR


def _get_haar_cascade() -> Optional[object]:
    """Fallback OpenCV 4.x Haar frontal face cascade."""
    global _HAAR_CASCADE
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    if _HAAR_CASCADE is None:
        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        clf = cv2.CascadeClassifier(cascade_path)
        if not clf.empty():
            _HAAR_CASCADE = clf
    return _HAAR_CASCADE


def detect_largest_face_bbox(
    frame_bgr: np.ndarray,
    min_face_size: int = 32,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect the largest face bounding box (x, y, w, h) in a BGR frame.

    Uses OpenCV YuNet CNN face detector (`cv2.FaceDetectorYN`) as primary detector on OpenCV 5.x,
    falling back to Haar cascade on OpenCV 4.x.
    """
    h, w = frame_bgr.shape[:2]
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 480:
        scale = 480.0 / float(max_dim)
        small_w, small_h = max(32, int(w * scale)), max(32, int(h * scale))
        work_bgr = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        small_w, small_h = w, h
        work_bgr = frame_bgr

    # Tier 1: OpenCV YuNet CNN Face Detector (fast, accurate on CPU)
    yunet = _get_yunet_detector(small_w, small_h)
    if yunet is not None:
        _, faces = yunet.detect(work_bgr)
        if faces is not None and len(faces) > 0:
            # Columns 0..3 are x, y, w, h; column 14 is confidence score
            best = max(faces, key=lambda row: float(row[2]) * float(row[3]))
            fx, fy, fw, fh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
            if fw >= min_face_size * scale * 0.6 and fh >= min_face_size * scale * 0.6:
                inv = 1.0 / scale
                return (
                    max(0, int(round(fx * inv))),
                    max(0, int(round(fy * inv))),
                    max(1, int(round(fw * inv))),
                    max(1, int(round(fh * inv))),
                )
        return None

    # Tier 2: Legacy OpenCV 4.x Haar Cascade
    cascade = _get_haar_cascade()
    if cascade is not None:
        gray = cv2.equalizeHist(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY))
        min_sz = max(20, int(min_face_size * scale))
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_sz, min_sz))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            inv = 1.0 / scale
            return (int(fx * inv), int(fy * inv), int(fw * inv), int(fh * inv))

    return None


def crop_face_with_margin(
    frame_rgb: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
    margin: float = 0.25,
    image_size: int = 160,
) -> np.ndarray:
    """Crop square face region with margin (or centered upper-frame crop if no face detected)."""
    h, w = frame_rgb.shape[:2]
    if bbox is not None:
        x, y, bw, bh = bbox
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        side = max(bw, bh) * (1.0 + 2.0 * margin)
        x1 = int(max(0, round(cx - side / 2.0)))
        y1 = int(max(0, round(cy - side / 2.0)))
        x2 = int(min(w, round(cx + side / 2.0)))
        y2 = int(min(h, round(cy + side / 2.0)))
        crop = frame_rgb[y1:y2, x1:x2]
    else:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = max(0, int((h - side) * 0.25))
        crop = frame_rgb[y1 : y1 + side, x1 : x1 + side]

    if crop.size == 0:
        crop = frame_rgb

    return cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)


def is_corrupted_frame(frame_bgr: Optional[np.ndarray]) -> bool:
    """Detect empty, NaN, or degenerate constant-color frames."""
    if frame_bgr is None or frame_bgr.size == 0:
        return True
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return True
    if float(np.std(frame_bgr)) < 1.0:
        return True
    return False


def normalize_frames(
    frames_uint8: np.ndarray,
    config: VideoConfig = VideoConfig(),
) -> np.ndarray:
    """Convert uint8 RGB frames [T, H, W, 3] to ImageNet-normalized float32 [T, 3, H, W]."""
    arr = frames_uint8.astype(np.float32) / 255.0
    mean = np.array(config.imagenet_mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array(config.imagenet_std, dtype=np.float32).reshape(1, 1, 1, 3)
    arr = (arr - mean) / std
    return np.transpose(arr, (0, 3, 1, 2)).astype(np.float32)


def extract_video_frames(
    video_path: str | Path,
    config: VideoConfig = VideoConfig(),
    detect_faces: bool = True,
) -> Dict[str, np.ndarray]:
    """Uniformly sample `config.num_frames` frames from a video, detect/crop faces, and normalize."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0 or fps > 240:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        sampled_bgr: List[np.ndarray] = []
        sampled_indices: List[int] = []
        corrupted = 0

        if total_frames >= config.num_frames:
            target_indices = np.linspace(0, total_frames - 1, config.num_frames, dtype=int).tolist()
            for idx in target_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or is_corrupted_frame(frame):
                    corrupted += 1
                    continue
                sampled_bgr.append(frame)
                sampled_indices.append(int(idx))

        if len(sampled_bgr) < max(2, config.num_frames // 2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_valid: List[Tuple[int, np.ndarray]] = []
            idx = 0
            max_decode = 600
            while idx < max_decode:
                ok, frame = cap.read()
                if not ok:
                    break
                if not is_corrupted_frame(frame):
                    all_valid.append((idx, frame))
                else:
                    corrupted += 1
                idx += 1
            if not all_valid:
                raise ValueError(f"No valid frames could be decoded from video: {path}")
            total_frames = max(total_frames, idx)
            pick = np.linspace(0, len(all_valid) - 1, config.num_frames, dtype=int)
            sampled_bgr = [all_valid[i][1] for i in pick]
            sampled_indices = [all_valid[i][0] for i in pick]

        while len(sampled_bgr) < config.num_frames:
            sampled_bgr.append(sampled_bgr[-1])
            sampled_indices.append(sampled_indices[-1])

        sampled_bgr = sampled_bgr[: config.num_frames]
        sampled_indices = sampled_indices[: config.num_frames]

        crops_rgb: List[np.ndarray] = []
        face_flags: List[bool] = []
        last_bbox: Optional[Tuple[int, int, int, int]] = None

        for i, frame_bgr in enumerate(sampled_bgr):
            bbox: Optional[Tuple[int, int, int, int]] = None
            if detect_faces:
                if i % 2 == 0 or last_bbox is None:
                    bbox = detect_largest_face_bbox(frame_bgr, min_face_size=config.min_face_size)
                    if bbox is not None:
                        last_bbox = bbox
                else:
                    bbox = last_bbox
            face_flags.append(bbox is not None)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            crop = crop_face_with_margin(
                frame_rgb,
                bbox=bbox if bbox is not None else last_bbox,
                margin=config.face_margin,
                image_size=config.image_size,
            )
            crops_rgb.append(crop)

        frames_rgb = np.stack(crops_rgb, axis=0).astype(np.uint8)
        frames_tensor = normalize_frames(frames_rgb, config=config)
        duration_sec = float(total_frames) / float(fps) if total_frames > 0 else 0.0

        return {
            "frames_tensor": frames_tensor,
            "frames_rgb": frames_rgb,
            "face_detected_mask": np.array(face_flags, dtype=bool),
            "frame_indices": np.array(sampled_indices, dtype=np.int32),
            "fps": np.float32(fps),
            "duration_sec": np.float32(duration_sec),
            "total_frames": np.int32(total_frames),
            "corrupted_count": np.int32(corrupted),
        }
    finally:
        cap.release()
