"""Verified audio-video metadata pairing, identity-disjoint splitting, and dataset QA reporting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


@dataclass
class SampleRecord:
    sample_id: str
    dataset: str
    identity_id: str
    video_path: Optional[str]
    audio_path: Optional[str]
    label: int  # 0 = real, 1 = fake
    audio_label: int  # 0 = real, 1 = fake
    video_label: int  # 0 = real, 1 = fake
    manipulation_type: str
    split: str = "unassigned"
    has_video: bool = True
    has_audio: bool = True
    fake_segments: Optional[List[List[float]]] = None  # Temporal annotations if available (e.g. LAV-DF)
    language: str = "en"


def parse_avlips_directory(root_dir: Path) -> List[SampleRecord]:
    """Parse official AVLips v1.0 directory layout (`0_real/`, `1_fake/`, `wav/0_real/`, `wav/1_fake/`)."""
    records: List[SampleRecord] = []
    # Support nested AVLips/AVLips
    if (root_dir / "AVLips").is_dir():
        root_dir = root_dir / "AVLips"

    wav_root = root_dir / "wav"
    for folder_name, label, manip in [
        ("0_real", 0, "real"),
        ("1_fake", 1, "lip_sync_fake"),
    ]:
        vid_dir = root_dir / folder_name
        if not vid_dir.is_dir():
            continue
        for vid_path in sorted(vid_dir.rglob("*")):
            if vid_path.suffix.lower() not in VIDEO_EXTS:
                continue
            stem = vid_path.stem
            # Pair with matching wav file if present; otherwise audio is embedded in the mp4
            candidate_wav = wav_root / folder_name / f"{stem}.wav"
            audio_path = str(candidate_wav.resolve()) if candidate_wav.exists() else str(vid_path.resolve())
            # Derive identity group from filename prefix if structured, else unique stem
            identity_id = stem.split("_")[0] if "_" in stem else f"avlips_{folder_name}_{stem}"
            records.append(
                SampleRecord(
                    sample_id=f"avlips_{folder_name}_{stem}",
                    dataset="AVLips-v1.0",
                    identity_id=identity_id,
                    video_path=str(vid_path.resolve()),
                    audio_path=audio_path,
                    label=label,
                    audio_label=label,
                    video_label=label,
                    manipulation_type=manip,
                    has_video=True,
                    has_audio=True,
                )
            )
    return records


def parse_polyglotfake_directory(root_dir: Path) -> List[SampleRecord]:
    """Parse official PolyGlotFake directory layout."""
    records: List[SampleRecord] = []
    for vid_path in sorted(root_dir.rglob("*")):
        if vid_path.suffix.lower() not in VIDEO_EXTS:
            continue
        parts_lower = [p.lower() for p in vid_path.parts]
        is_real = any(tok in parts_lower for tok in ("real", "0_real", "original", "authentic"))
        is_fake = any(tok in parts_lower for tok in ("fake", "1_fake", "synthetic", "manipulated", "deepfake"))
        if not is_real and not is_fake:
            # Fallback to filename indicator
            name_low = vid_path.stem.lower()
            is_real = "real" in name_low and "fake" not in name_low
            is_fake = not is_real

        label = 0 if is_real else 1
        stem = vid_path.stem
        # Group by source speaker/clip id to prevent leakage
        identity_id = stem.split("_")[0] if "_" in stem else stem
        lang = "unknown"
        for cand in ("en", "fr", "es", "ru", "zh", "ar", "ja", "english", "french", "spanish", "russian", "chinese", "arabic", "japanese"):
            if cand in parts_lower:
                lang = cand[:2]
                break

        records.append(
            SampleRecord(
                sample_id=f"polyglot_{hashlib.md5(str(vid_path).encode()).hexdigest()[:10]}",
                dataset="PolyGlotFake",
                identity_id=identity_id,
                video_path=str(vid_path.resolve()),
                audio_path=str(vid_path.resolve()),
                label=label,
                audio_label=label,
                video_label=label,
                manipulation_type="real" if label == 0 else "multilingual_tts_lipsync",
                has_video=True,
                has_audio=True,
                language=lang,
            )
        )
    return records


def parse_lavdf_directory(root_dir: Path) -> List[SampleRecord]:
    """Parse official ControlNet/LAV-DF metadata.min.json (preserving official splits & timestamps)."""
    meta_candidates = [
        root_dir / "metadata.min.json",
        root_dir / "LAV-DF" / "metadata.min.json",
    ]
    meta_path = next((p for p in meta_candidates if p.exists()), None)
    if meta_path is None:
        return []

    base_dir = meta_path.parent
    raw_items = json.loads(meta_path.read_text(encoding="utf-8"))
    records: List[SampleRecord] = []
    for item in raw_items:
        rel_file = item["file"]
        full_path = base_dir / rel_file
        if not full_path.exists():
            continue
        modify_video = bool(item.get("modify_video", False))
        modify_audio = bool(item.get("modify_audio", False))
        label = 1 if (modify_video or modify_audio) else 0
        if modify_video and modify_audio:
            mtype = "both_av_modified"
        elif modify_video:
            mtype = "video_modified"
        elif modify_audio:
            mtype = "audio_modified"
        else:
            mtype = "real"

        split_map = {"train": "train", "dev": "val", "val": "val", "test": "test"}
        split = split_map.get(str(item.get("split", "unassigned")).lower(), "unassigned")
        orig = item.get("original") or Path(rel_file).stem
        identity_id = str(Path(orig).stem)
        records.append(
            SampleRecord(
                sample_id=f"lavdf_{Path(rel_file).stem}",
                dataset="LAV-DF",
                identity_id=identity_id,
                video_path=str(full_path.resolve()),
                audio_path=str(full_path.resolve()),
                label=label,
                audio_label=1 if modify_audio else 0,
                video_label=1 if modify_video else 0,
                manipulation_type=mtype,
                split=split,
                has_video=True,
                has_audio=True,
                fake_segments=item.get("fake_periods"),
            )
        )
    return records


def parse_fakeavceleb_directory(root_dir: Path) -> List[SampleRecord]:
    """Parse official FakeAVCeleb meta_data.csv (preserving 4 quadrants: RVRA, FVRA, RVFA, FVFA)."""
    csv_candidates = list(root_dir.rglob("meta_data.csv"))
    if not csv_candidates:
        return []
    meta_csv = csv_candidates[0]
    base_dir = meta_csv.parent
    df = pd.read_csv(meta_csv)
    records: List[SampleRecord] = []
    for idx, row in df.iterrows():
        rel_dir = str(row.get("path", "")).replace("FakeAVCeleb/", "")
        fname = str(row.get("filename", ""))
        full_path = base_dir / rel_dir / fname
        if not full_path.exists():
            continue
        cat = str(row.get("type", "RealVideo-RealAudio"))
        video_fake = 1 if "FakeVideo" in cat else 0
        audio_fake = 1 if "FakeAudio" in cat else 0
        label = 1 if (video_fake or audio_fake) else 0
        records.append(
            SampleRecord(
                sample_id=f"fakeavceleb_{idx}_{Path(fname).stem}",
                dataset="FakeAVCeleb",
                identity_id=str(row.get("source", f"subj_{idx}")),
                video_path=str(full_path.resolve()),
                audio_path=str(full_path.resolve()),
                label=label,
                audio_label=audio_fake,
                video_label=video_fake,
                manipulation_type=cat,
                has_video=True,
                has_audio=True,
            )
        )
    return records


def assign_identity_disjoint_splits(
    records: List[SampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> List[SampleRecord]:
    """Assign deterministic identity-disjoint train/val/test splits preserving class balance.

    Any record that already carries an official split (`train`/`val`/`test`) keeps it.
    """
    rng = np.random.default_rng(seed)
    unassigned = [r for r in records if r.split not in {"train", "val", "test"}]
    if not unassigned:
        return records

    # Group by (label, identity_id) so identities never leak across splits
    groups_by_label: Dict[int, Dict[str, List[SampleRecord]]] = {0: {}, 1: {}}
    for rec in unassigned:
        groups_by_label.setdefault(rec.label, {}).setdefault(rec.identity_id, []).append(rec)

    # Check if an identity appears in both real and fake — if so, assign by identity globally
    identity_to_recs: Dict[str, List[SampleRecord]] = {}
    for rec in unassigned:
        identity_to_recs.setdefault(rec.identity_id, []).append(rec)

    # Stratify identities by their majority label
    identities_by_major_label: Dict[int, List[str]] = {0: [], 1: []}
    for ident, recs in identity_to_recs.items():
        avg_label = float(np.mean([r.label for r in recs]))
        major = 1 if avg_label >= 0.5 else 0
        identities_by_major_label[major].append(ident)

    for major_label, idents in identities_by_major_label.items():
        idents_sorted = sorted(idents)
        rng.shuffle(idents_sorted)
        n = len(idents_sorted)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1

        train_ids = set(idents_sorted[:n_train])
        val_ids = set(idents_sorted[n_train : n_train + n_val])

        for ident in idents_sorted:
            if ident in train_ids:
                sp = "train"
            elif ident in val_ids:
                sp = "val"
            else:
                sp = "test"
            for r in identity_to_recs[ident]:
                r.split = sp

    return records


def validate_no_leakage(records: List[SampleRecord]) -> Dict[str, Any]:
    """Verify zero duplicate sample_ids and zero overlapping identities across splits."""
    by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    sample_ids = [r.sample_id for r in records]
    dup_samples = len(sample_ids) - len(set(sample_ids))

    for r in records:
        if r.split in by_split:
            by_split[r.split].add(r.identity_id)

    overlap_tv = by_split["train"] & by_split["val"]
    overlap_tt = by_split["train"] & by_split["test"]
    overlap_vt = by_split["val"] & by_split["test"]

    return {
        "duplicate_sample_ids": dup_samples,
        "train_val_identity_overlap": len(overlap_tv),
        "train_test_identity_overlap": len(overlap_tt),
        "val_test_identity_overlap": len(overlap_vt),
        "leakage_free": (
            dup_samples == 0
            and len(overlap_tv) == 0
            and len(overlap_tt) == 0
            and len(overlap_vt) == 0
        ),
    }


def generate_dataset_report(records: List[SampleRecord]) -> Dict[str, Any]:
    """Compute comprehensive dataset statistics, class balance, and modality availability."""
    total = len(records)
    by_split = Counter(r.split for r in records)
    by_label = Counter(r.label for r in records)
    by_manip = Counter(r.manipulation_type for r in records)
    both_modalities = sum(1 for r in records if r.has_audio and r.has_video)
    audio_only = sum(1 for r in records if r.has_audio and not r.has_video)
    video_only = sum(1 for r in records if r.has_video and not r.has_audio)
    missing_both = sum(1 for r in records if not r.has_audio and not r.has_video)

    split_class = {}
    for sp in ("train", "val", "test"):
        sp_recs = [r for r in records if r.split == sp]
        split_class[sp] = {
            "total": len(sp_recs),
            "real": sum(1 for r in sp_recs if r.label == 0),
            "fake": sum(1 for r in sp_recs if r.label == 1),
            "unique_identities": len({r.identity_id for r in sp_recs}),
        }

    return {
        "total_samples": total,
        "datasets": sorted({r.dataset for r in records}),
        "class_distribution": {"real": by_label[0], "fake": by_label[1]},
        "manipulation_types": dict(by_manip),
        "split_counts": dict(by_split),
        "split_class_breakdown": split_class,
        "modality_availability": {
            "paired_audio_video": both_modalities,
            "audio_only": audio_only,
            "video_only": video_only,
            "missing_both": missing_both,
        },
        "leakage_check": validate_no_leakage(records),
    }


def save_manifests(
    records: List[SampleRecord],
    manifests_dir: Path,
    splits_dir: Path,
) -> Tuple[Path, Dict[str, Path]]:
    """Persist full manifest JSON/CSV and per-split CSVs."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    rows = [asdict(r) for r in records]
    df = pd.DataFrame(rows)
    full_csv = manifests_dir / "master_manifest.csv"
    df.to_csv(full_csv, index=False)

    report = generate_dataset_report(records)
    (manifests_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    split_paths: Dict[str, Path] = {}
    for sp in ("train", "val", "test"):
        sp_df = df[df["split"] == sp].reset_index(drop=True)
        out = splits_dir / f"{sp}.csv"
        sp_df.to_csv(out, index=False)
        split_paths[sp] = out

    return full_csv, split_paths
