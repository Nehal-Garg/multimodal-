"""Phase 3: Extract, pair, validate, preprocess, and split official multimodal deepfake datasets."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_deepfake.config import AudioConfig, VideoConfig, DATASETS_DIR
from mm_deepfake.data.audio_preprocess import preprocess_audio_file
from mm_deepfake.data.pairing import (
    SampleRecord,
    assign_identity_disjoint_splits,
    generate_dataset_report,
    parse_avlips_directory,
    parse_fakeavceleb_directory,
    parse_lavdf_directory,
    parse_polyglotfake_directory,
    save_manifests,
)
from mm_deepfake.data.video_preprocess import extract_video_frames


def extract_avlips_tar_balanced(
    archive_path: Path,
    dest_dir: Path,
    max_per_class: int = 250,
    seed: int = 42,
) -> Path:
    """Stream-extract a balanced set of paired (mp4 + matching wav) clips from AVLips_v1.0.tar.xz.

    If `max_per_class <= 0`, extracts the entire archive.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] Scanning archive members in {archive_path} (this may take a moment for .tar.xz)...")

    real_videos: List[tarfile.TarInfo] = []
    fake_videos: List[tarfile.TarInfo] = []
    wav_map: Dict[str, tarfile.TarInfo] = {}

    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            norm = member.name.replace("\\", "/")
            low = norm.lower()
            if low.endswith(".wav"):
                # Key by (class_dir, stem)
                p = Path(norm)
                cls_key = "0_real" if "0_real" in low else ("1_fake" if "1_fake" in low else "other")
                wav_map[f"{cls_key}/{p.stem}"] = member
            elif low.endswith((".mp4", ".avi", ".mov", ".mkv")):
                if "0_real" in low:
                    real_videos.append(member)
                elif "1_fake" in low:
                    fake_videos.append(member)

        print(
            f"[extract] Found {len(real_videos)} real videos, {len(fake_videos)} fake videos, "
            f"{len(wav_map)} wav tracks in archive."
        )
        rng = np.random.default_rng(seed)
        if max_per_class > 0:
            if len(real_videos) > max_per_class:
                idx = sorted(rng.choice(len(real_videos), size=max_per_class, replace=False).tolist())
                real_videos = [real_videos[i] for i in idx]
            if len(fake_videos) > max_per_class:
                idx = sorted(rng.choice(len(fake_videos), size=max_per_class, replace=False).tolist())
                fake_videos = [fake_videos[i] for i in idx]

        selected_members: List[tarfile.TarInfo] = []
        for cls_key, vids in [("0_real", real_videos), ("1_fake", fake_videos)]:
            for m in vids:
                selected_members.append(m)
                stem = Path(m.name).stem
                w = wav_map.get(f"{cls_key}/{stem}")
                if w is not None:
                    selected_members.append(w)

        print(f"[extract] Extracting {len(selected_members)} selected paired files into {dest_dir}...")
        for m in selected_members:
            # Safe path extraction
            target = (dest_dir / m.name).resolve()
            if not str(target).startswith(str(dest_dir.resolve())):
                continue
            if not target.exists():
                tf.extract(m, dest_dir)

    return dest_dir


def render_sample_visualizations(
    processed_rows: List[dict],
    out_path: Path,
) -> Optional[Path]:
    """Generate a summary visualization of real vs fake preprocessed face frames, Mel-specs, and MFCCs."""
    reals = [r for r in processed_rows if r["label"] == 0]
    fakes = [r for r in processed_rows if r["label"] == 1]
    if not reals or not fakes:
        return None

    samples = [("REAL Sample", reals[0]), ("FAKE Sample", fakes[0])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    for row_i, (title_prefix, rec) in enumerate(samples):
        npz = np.load(rec["feature_path"])
        frames_rgb = npz["frames_rgb_preview"]  # [4, H, W, 3]
        mel_db = npz["mel_spec"]
        mfcc = npz["mfcc"]

        # Stitch 4 temporal face frames side-by-side
        strip = np.concatenate([frames_rgb[k] for k in range(frames_rgb.shape[0])], axis=1)
        axes[row_i, 0].imshow(strip)
        axes[row_i, 0].set_title(f"{title_prefix}: Cropped Face Frames ({rec['sample_id']})", fontsize=9)
        axes[row_i, 0].axis("off")

        im1 = axes[row_i, 1].imshow(mel_db, aspect="auto", origin="lower", cmap="magma")
        axes[row_i, 1].set_title(f"{title_prefix}: Log Mel-Spectrogram", fontsize=9)
        axes[row_i, 1].set_xlabel("Frames")
        axes[row_i, 1].set_ylabel("Mel Bins")
        fig.colorbar(im1, ax=axes[row_i, 1], fraction=0.046)

        im2 = axes[row_i, 2].imshow(mfcc, aspect="auto", origin="lower", cmap="coolwarm")
        axes[row_i, 2].set_title(f"{title_prefix}: MFCC", fontsize=9)
        axes[row_i, 2].set_xlabel("Frames")
        axes[row_i, 2].set_ylabel("Coeff")
        fig.colorbar(im2, ax=axes[row_i, 2], fraction=0.046)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and preprocess paired audio-visual deepfake dataset.")
    parser.add_argument("--dataset", choices=["avlips", "lavdf", "fakeavceleb", "polyglotfake"], default="avlips")
    parser.add_argument("--max-per-class", type=int, default=200, help="Max samples per class (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = DATASETS_DIR / "raw"
    extracted_dir = DATASETS_DIR / "extracted"
    processed_dir = DATASETS_DIR / "processed" / args.dataset
    manifests_dir = DATASETS_DIR / "manifests"
    splits_dir = DATASETS_DIR / "splits"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract if raw archive exists and extracted dir is empty
    if args.dataset == "avlips":
        avlips_dir = extracted_dir / "AVLips"
        archive = raw_dir / "AVLips_v1.0.tar.xz"
        existing_mp4s = list(avlips_dir.rglob("*.mp4")) if avlips_dir.exists() else []
        if len(existing_mp4s) < 20 and archive.exists():
            extract_avlips_tar_balanced(archive, avlips_dir, max_per_class=args.max_per_class, seed=args.seed)
        records = parse_avlips_directory(avlips_dir)
    elif args.dataset == "lavdf":
        records = parse_lavdf_directory(extracted_dir / "LAV-DF")
    elif args.dataset == "fakeavceleb":
        records = parse_fakeavceleb_directory(extracted_dir / "FakeAVCeleb")
    else:
        records = parse_polyglotfake_directory(extracted_dir / "PolyGlotFake")

    if not records:
        raise RuntimeError(
            f"No samples found for dataset='{args.dataset}'. "
            f"Download/extract the official dataset into {extracted_dir} first."
        )

    # Balanced cap if extracted folder had more than requested
    if args.max_per_class > 0:
        rng = np.random.default_rng(args.seed)
        reals = [r for r in records if r.label == 0]
        fakes = [r for r in records if r.label == 1]
        if len(reals) > args.max_per_class:
            idx = sorted(rng.choice(len(reals), size=args.max_per_class, replace=False).tolist())
            reals = [reals[i] for i in idx]
        if len(fakes) > args.max_per_class:
            idx = sorted(rng.choice(len(fakes), size=args.max_per_class, replace=False).tolist())
            fakes = [fakes[i] for i in idx]
        records = reals + fakes

    records = assign_identity_disjoint_splits(records, train_ratio=0.70, val_ratio=0.15, seed=args.seed)

    audio_cfg = AudioConfig()
    video_cfg = VideoConfig()

    valid_records: List[SampleRecord] = []
    missing_issues: List[dict] = []
    processed_rows: List[dict] = []

    print(f"[preprocess] Processing {len(records)} paired samples from {args.dataset}...")
    for i, rec in enumerate(records, start=1):
        out_npz = processed_dir / f"{rec.sample_id}.npz"
        audio_ok = False
        video_ok = False
        err_msgs = []

        if out_npz.exists():
            audio_ok = True
            video_ok = True
            face_rate = 1.0
            corrupted_frames = 0
        else:
            a_feats = None
            v_feats = None
            if rec.audio_path:
                try:
                    a_feats = preprocess_audio_file(rec.audio_path, config=audio_cfg)
                    audio_ok = True
                except Exception as exc:
                    err_msgs.append(f"audio_error: {exc}")
            if rec.video_path:
                try:
                    v_feats = extract_video_frames(rec.video_path, config=video_cfg, detect_faces=True)
                    video_ok = True
                except Exception as exc:
                    err_msgs.append(f"video_error: {exc}")

            if not (audio_ok and video_ok):
                missing_issues.append(
                    {
                        "sample_id": rec.sample_id,
                        "video_path": rec.video_path,
                        "audio_path": rec.audio_path,
                        "audio_ok": audio_ok,
                        "video_ok": video_ok,
                        "errors": err_msgs,
                    }
                )
                continue

            assert a_feats is not None and v_feats is not None
            preview_idx = np.linspace(0, v_feats["frames_rgb"].shape[0] - 1, 4, dtype=int)
            np.savez_compressed(
                out_npz,
                audio_combined=a_feats["combined"].astype(np.float32),
                mel_spec=a_feats["mel_spec"].astype(np.float16),
                mfcc=a_feats["mfcc"].astype(np.float16),
                video_frames=v_feats["frames_tensor"].astype(np.float16),
                frames_rgb_preview=v_feats["frames_rgb"][preview_idx],
                face_detected_mask=v_feats["face_detected_mask"],
                fps=v_feats["fps"],
                duration_sec=v_feats["duration_sec"],
            )
            face_rate = float(np.mean(v_feats["face_detected_mask"]))
            corrupted_frames = int(v_feats["corrupted_count"])

        rec.has_audio = audio_ok
        rec.has_video = video_ok
        valid_records.append(rec)
        row = rec.__dict__.copy()
        row["feature_path"] = str(out_npz.resolve())
        row["face_detection_rate"] = round(face_rate, 3)
        row["corrupted_frames"] = corrupted_frames
        processed_rows.append(row)

        if i % 25 == 0 or i == len(records):
            print(f"[preprocess] {i}/{len(records)} processed | valid={len(valid_records)} failed={len(missing_issues)}", flush=True)

    # Save manifests & splits including `feature_path`
    manifests_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(processed_rows)
    df.to_csv(manifests_dir / "master_manifest.csv", index=False)
    for sp in ("train", "val", "test"):
        df[df["split"] == sp].reset_index(drop=True).to_csv(splits_dir / f"{sp}.csv", index=False)

    report = generate_dataset_report(valid_records)
    report["failed_or_corrupted_samples"] = len(missing_issues)
    if processed_rows:
        report["mean_face_detection_rate"] = round(
            float(np.mean([r["face_detection_rate"] for r in processed_rows])), 4
        )
    (manifests_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (manifests_dir / "missing_data_report.json").write_text(
        json.dumps({"total_issues": len(missing_issues), "issues": missing_issues}, indent=2),
        encoding="utf-8",
    )
    render_sample_visualizations(processed_rows, manifests_dir / "sample_visualizations.png")
    print("[preprocess] Done! Dataset report:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
