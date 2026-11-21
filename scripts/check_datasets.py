"""Probe official dataset APIs to verify public vs gated access and exact file listings."""

import json
import sys
from pathlib import Path
import requests

TIMEOUT = 15

HF_DATASETS = [
    ("LAV-DF", "ControlNet/LAV-DF"),
    ("AV-Deepfake1M", "ControlNet/AV-Deepfake1M"),
    ("AV-Deepfake1M++", "ControlNet/AV-Deepfake1M-PlusPlus"),
    ("Mega-MMDF", "zaqxsw0526/MMDF"),
    ("MAVOS-DD", "unibuc-cs/MAVOS-DD"),
    ("DeepSpeak-v2", "faridlab/deepspeak_v2"),
    ("ArEnAV-Full", "kartik060702/ArEnAV-Full"),
]


def probe_hf(name: str, repo_id: str) -> dict:
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    try:
        r = requests.get(url, timeout=TIMEOUT)
        if r.status_code != 200:
            return {"name": name, "repo_id": repo_id, "status": r.status_code, "error": r.text[:200]}
        data = r.json()
        siblings = data.get("siblings", [])
        # Also query tree for sizes
        tree_r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main", timeout=TIMEOUT)
        files = []
        if tree_r.status_code == 200:
            for item in tree_r.json():
                files.append({
                    "path": item.get("path"),
                    "type": item.get("type"),
                    "size_mb": round(item.get("size", 0) / (1024 * 1024), 2),
                })
        return {
            "name": name,
            "repo_id": repo_id,
            "status": 200,
            "gated": data.get("gated", False),
            "private": data.get("private", False),
            "license": data.get("cardData", {}).get("license") if isinstance(data.get("cardData"), dict) else None,
            "num_siblings": len(siblings),
            "top_files": files[:20],
        }
    except Exception as exc:
        return {"name": name, "repo_id": repo_id, "error": str(exc)}


def probe_github_release(name: str, repo: str) -> dict:
    url = f"https://api.github.com/repos/{repo}/releases"
    try:
        r = requests.get(url, timeout=TIMEOUT, headers={"Accept": "application/vnd.github+json"})
        if r.status_code != 200:
            return {"name": name, "repo": repo, "status": r.status_code, "error": r.text[:200]}
        releases = r.json()
        out = []
        for rel in releases[:5]:
            assets = [
                {
                    "name": a.get("name"),
                    "size_mb": round(a.get("size", 0) / (1024 * 1024), 2),
                    "download_url": a.get("browser_download_url"),
                }
                for a in rel.get("assets", [])
            ]
            out.append({
                "tag": rel.get("tag_name"),
                "title": rel.get("name"),
                "body_excerpt": (rel.get("body") or "")[:400],
                "assets": assets,
            })
        return {"name": name, "repo": repo, "status": 200, "releases": out}
    except Exception as exc:
        return {"name": name, "repo": repo, "error": str(exc)}


def probe_zenodo(name: str, record_id: str) -> dict:
    url = f"https://zenodo.org/api/records/{record_id}"
    try:
        r = requests.get(url, timeout=TIMEOUT)
        if r.status_code != 200:
            return {"name": name, "record_id": record_id, "status": r.status_code, "error": r.text[:200]}
        data = r.json()
        meta = data.get("metadata", {})
        files = [
            {
                "key": f.get("key"),
                "size_mb": round(f.get("size", 0) / (1024 * 1024), 2),
                "link": f.get("links", {}).get("self"),
            }
            for f in data.get("files", [])
        ]
        return {
            "name": name,
            "record_id": record_id,
            "status": 200,
            "access_right": meta.get("access_right"),
            "license": meta.get("license"),
            "title": meta.get("title"),
            "files": files[:15],
        }
    except Exception as exc:
        return {"name": name, "record_id": record_id, "error": str(exc)}


def main() -> None:
    report = {
        "huggingface": [probe_hf(n, r) for n, r in HF_DATASETS],
        "github_releases": [
            probe_github_release("AVLips (LipFD)", "AaronComo/LipFD"),
            probe_github_release("PolyGlotFake", "tobuta/PolyGlotFake"),
            probe_github_release("LAV-DF GitHub", "ControlNet/LAV-DF"),
        ],
        "zenodo": [
            probe_zenodo("SWAN-DF", "8367980"),
        ],
    }
    out_path = Path("datasets/manifests/dataset_probe_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
