"""Download and extract officially released open paired audio-visual deepfake datasets.

Supported official sources:
- avlips: AVLips v1.0 (NeurIPS 2024 LipFD official GitHub release)
- polyglotfake: PolyGlotFake (arXiv:2405.08838 official GitHub README)
- lavdf: ControlNet/LAV-DF on Hugging Face (requires HF_TOKEN after accepting terms)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Optional

import requests

RAW_DIR = Path("datasets/raw")
EXTRACTED_DIR = Path("datasets/extracted")

OFFICIAL_SOURCES = {
    "avlips": {
        "name": "AVLips v1.0 (NeurIPS 2024, AaronComo/LipFD)",
        "gdrive_id": "1fEiUo22GBSnWD7nfEwDW86Eiza-pOEJm",
        "filename": "AVLips_v1.0.tar.xz",
        "extract_subdir": "AVLips",
    },
    "polyglotfake": {
        "name": "PolyGlotFake (arXiv:2405.08838, tobuta/PolyGlotFake)",
        "gdrive_id": "1aBWLii-TbrpKNLSTwpmjqu98eKovWLxF",
        "filename": "PolyGlotFake.rar",
        "extract_subdir": "PolyGlotFake",
    },
}


def download_gdrive(file_id: str, output_path: Path) -> Path:
    """Download an official public Google Drive file using gdown."""
    import gdown

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching Google Drive id={file_id} -> {output_path}")
    result = gdown.download(id=file_id, output=str(output_path), quiet=False, resume=True)
    if not result or not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to download Google Drive file id={file_id}")
    print(f"[download] Completed: {output_path} ({output_path.stat().st_size / (1024**3):.2f} GB)")
    return output_path


def download_lavdf_hf(hf_token: Optional[str]) -> Path:
    """Download LAV-DF.tar from official Hugging Face repository (requires accepted terms + token)."""
    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "LAV-DF is gated on Hugging Face. Accept terms at "
            "https://huggingface.co/datasets/ControlNet/LAV-DF and pass --hf-token or set HF_TOKEN."
        )
    url = "https://huggingface.co/datasets/ControlNet/LAV-DF/resolve/main/LAV-DF.tar"
    out_path = RAW_DIR / "LAV-DF.tar"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {token}"}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    return out_path


def extract_archive(archive_path: Path, dest_dir: Path, max_files: Optional[int] = None) -> Path:
    """Safely extract zip or tar archive (optionally a balanced subset if archive is huge)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()

    if zipfile.is_zipfile(archive_path):
        print(f"[extract] Extracting ZIP {archive_path} -> {dest_dir}")
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = zf.infolist()
            print(f"[extract] Archive contains {len(members)} entries")
            if max_files is None:
                zf.extractall(dest_dir)
            else:
                for m in members[:max_files]:
                    zf.extract(m, dest_dir)
        return dest_dir

    if tarfile.is_tarfile(archive_path):
        print(f"[extract] Extracting TAR {archive_path} -> {dest_dir}")
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest_dir)
        return dest_dir

    raise RuntimeError(
        f"Unsupported or corrupted archive format: {archive_path} "
        f"(size={archive_path.stat().st_size} bytes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official multimodal deepfake datasets.")
    parser.add_argument(
        "--dataset",
        choices=["avlips", "polyglotfake", "lavdf"],
        default="avlips",
        help="Official dataset to download",
    )
    parser.add_argument("--hf-token", default=None, help="Hugging Face token for gated LAV-DF")
    parser.add_argument("--skip-extract", action="store_true", help="Only download raw archive")
    args = parser.parse_args()

    if args.dataset == "lavdf":
        archive = download_lavdf_hf(args.hf_token)
        if not args.skip_extract:
            extract_archive(archive, EXTRACTED_DIR / "LAV-DF")
        return

    meta = OFFICIAL_SOURCES[args.dataset]
    archive_path = RAW_DIR / meta["filename"]
    print(f"=== Official Source: {meta['name']} ===")
    download_gdrive(meta["gdrive_id"], archive_path)
    if not args.skip_extract:
        extract_archive(archive_path, EXTRACTED_DIR / meta["extract_subdir"])


if __name__ == "__main__":
    main()
