#!/usr/bin/env python3
"""
Data and checkpoint setup script.
Usage:
    python scripts/setup_data.py
"""
import sys
import socket
import zipfile
import subprocess
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PRETRAINED_DIR = DATA_DIR / "pretrained"
CELEBAHQ_DIR = DATA_DIR / "datasets" / "celebahq"
EXTERNAL_DIR = ROOT_DIR / "external"
REPAINT_DIR = EXTERNAL_DIR / "RePaint"

# just the google drive file ids from RePaint download.sh
CELEBA_CKPT_ID = "1norNWWGYP3EZ_o05DmoW1ryKuKMmhlCX"
DATA_ZIP_ID = "1Q_dxuyI41AAmSv9ti3780BwaJQqwvwMv"

CELEBA_CKPT_PATH = PRETRAINED_DIR / "celeba256_250000.pt"
DATA_ZIP_PATH = ROOT_DIR / "data.zip"
TARGET_FACE_COUNT = 150  # 000000..000099 for test (100), 000100..000149 for val (50)


def check_dns():
    """Verify internet and DNS resolution before attempting downloads."""
    try:
        socket.gethostbyname("drive.google.com")
    except socket.gaierror:
        print("[ERROR] DNS resolution failed (cannot resolve drive.google.com).")
        print("If you are in WSL2, run this in your terminal and try again:")
        print('  echo "nameserver 8.8.8.8" | sudo tee /etc/resolv.conf > /dev/null')
        sys.exit(1)


def ensure_package(import_name: str, pip_name: str = None):
    """Import a package, installing it via pip if missing."""
    pip_pkg = pip_name or import_name
    try:
        return __import__(import_name)
    except ImportError:
        print(f"[INFO] Installing {pip_pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_pkg])
        return __import__(import_name)


def setup_repaint_repo():
    """[1/4] Clone official RePaint repo into external/RePaint if not present."""
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    if not (REPAINT_DIR / "guided_diffusion").exists():
        print("[1/4] Cloning official RePaint repository into external/RePaint...")
        subprocess.check_call([
            "git", "clone", "https://github.com/andreas128/RePaint.git", str(REPAINT_DIR)
        ])
    else:
        print("[1/4] external/RePaint already exists. Skipping clone.")


def download_checkpoint(gdown):
    """[2/4] Download CelebA-HQ 256x256 pretrained DDPM weights (~2.1 GB)."""
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    if CELEBA_CKPT_PATH.exists() and CELEBA_CKPT_PATH.stat().st_size > 1_000_000_000:
        size_gb = CELEBA_CKPT_PATH.stat().st_size / (1024 ** 3)
        print(f"[2/4] Checkpoint already exists ({size_gb:.2f} GB): {CELEBA_CKPT_PATH.relative_to(ROOT_DIR)}")
        return

    print("[2/4] Downloading CelebA-HQ 256x256 checkpoint (celeba256_250000.pt)...")
    url = f"https://drive.google.com/uc?id={CELEBA_CKPT_ID}"
    gdown.download(url, str(CELEBA_CKPT_PATH), quiet=False)


import shutil  # <-- add at top of scripts/setup_data.py

def download_and_extract_data(gdown):
    """[3/4] Download and unzip RePaint's data.zip (masks) and prune unused demo folders."""
    masks_dir = DATA_DIR / "datasets" / "gt_keep_masks"
    if not masks_dir.exists():
        print("[3/4] Downloading RePaint evaluation masks (data.zip)...")
        url = f"https://drive.google.com/uc?id={DATA_ZIP_ID}"
        gdown.download(url, str(DATA_ZIP_PATH), quiet=False, fuzzy=True)

        print("[INFO] Extracting data.zip into project root...")
        with zipfile.ZipFile(DATA_ZIP_PATH, "r") as zf:
            zf.extractall(ROOT_DIR)
        DATA_ZIP_PATH.unlink(missing_ok=True)
    else:
        print("[3/4] RePaint evaluation masks already exist. Skipping data.zip.")

    # clean up the 8 image demo folders from data.zip (only relevant split remain)
    shutil.rmtree(DATA_DIR / "datasets" / "gts", ignore_errors=True)
    shutil.rmtree(masks_dir / "face", ignore_errors=True)


def fetch_celebahq_subset():
    """[4/4] Stream 150 CelebA-HQ 256x256 images for disjoint val (50) and test (100) splits."""
    CELEBAHQ_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(CELEBAHQ_DIR.glob("*.png"))
    if len(existing) >= TARGET_FACE_COUNT:
        print(f"[4/4] CelebA-HQ subset already has {len(existing)} images in {CELEBAHQ_DIR.relative_to(ROOT_DIR)}.")
        return

    ensure_package("datasets")
    from datasets import load_dataset
    from PIL import Image
    from tqdm import tqdm

    print(f"[4/4] Streaming {TARGET_FACE_COUNT} CelebA-HQ 256x256 faces into {CELEBAHQ_DIR.relative_to(ROOT_DIR)}...")
    ds = load_dataset("mattymchen/celeba-hq", split="validation", streaming=True)
    for idx, item in enumerate(tqdm(ds, total=TARGET_FACE_COUNT, desc="CelebA-HQ")):
        if idx >= TARGET_FACE_COUNT:
            break
        img = item["image"].convert("RGB").resize((256, 256), Image.BICUBIC)
        img.save(CELEBAHQ_DIR / f"{idx:06d}.png")


def verify_layout():
    """Print summary of verified paths."""
    print("\n=== Setup Verification ===")
    checks = [
        ("guided_diffusion module", REPAINT_DIR / "guided_diffusion"),
        ("CelebA-HQ checkpoint", CELEBA_CKPT_PATH),
        ("RePaint masks (100/type)", DATA_DIR / "datasets" / "gt_keep_masks" / "thick"),
        (f"CelebA-HQ faces ({TARGET_FACE_COUNT})", CELEBAHQ_DIR / f"{TARGET_FACE_COUNT - 1:06d}.png"),
    ]
    all_ok = True
    for label, path in checks:
        exists = path.exists()
        status = "OK" if exists else "MISSING"
        if not exists:
            all_ok = False
        print(f"  [{status:7s}] {label:26s} -> {path.relative_to(ROOT_DIR)}")

    if not all_ok:
        sys.exit(1)
    print("\n[SUCCESS] All checkpoints, masks, and CelebA-HQ splits are ready!")


def main():
    check_dns()
    gdown = ensure_package("gdown")
    setup_repaint_repo()
    download_checkpoint(gdown)
    download_and_extract_data(gdown)
    fetch_celebahq_subset()
    verify_layout()


if __name__ == "__main__":
    main()