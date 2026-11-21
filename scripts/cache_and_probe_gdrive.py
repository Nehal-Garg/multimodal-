"""Pre-cache official torchvision ImageNet weights and probe Google Drive official dataset sizes."""

import re
import requests
import torchvision.models as tv_models


def cache_pretrained() -> None:
    print("[cache] Downloading official ImageNet weights for ResNet18...")
    tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
    print("[cache] Downloading official ImageNet weights for MobileNetV3-Small...")
    tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    print("[cache] Downloading official ImageNet weights for EfficientNet-B0...")
    tv_models.efficientnet_b0(weights=tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    print("[cache] Pretrained weights cached successfully.")


def probe_gdrive(name: str, file_id: str) -> None:
    url = f"https://drive.google.com/uc?id={file_id}&export=download"
    try:
        r = requests.get(url, timeout=15, stream=True)
        ct = r.headers.get("Content-Type", "")
        cl = r.headers.get("Content-Length", "unknown")
        if "text/html" in ct:
            txt = r.text[:4000]
            m_name = re.search(r'class="uc-name-size"><a[^>]*>([^<]+)</a>\s*\(([^)]+)\)', txt)
            if m_name:
                print(f"[gdrive] {name}: file={m_name.group(1)} size={m_name.group(2)}")
            else:
                m_title = re.search(r"<title>([^<]+)</title>", txt)
                print(f"[gdrive] {name}: html status={r.status_code} title={m_title.group(1) if m_title else 'n/a'}")
                if "quota" in txt.lower() or "too many users" in txt.lower():
                    print(f"[gdrive] {name}: WARNING quota/rate-limit notice detected")
        else:
            print(f"[gdrive] {name}: direct content_type={ct} content_length={cl}")
        r.close()
    except Exception as exc:
        print(f"[gdrive] {name}: error={exc}")


if __name__ == "__main__":
    cache_pretrained()
    probe_gdrive("AVLips v1.0", "1fEiUo22GBSnWD7nfEwDW86Eiza-pOEJm")
    probe_gdrive("PolyGlotFake", "1aBWLii-TbrpKNLSTwpmjqu98eKovWLxF")
