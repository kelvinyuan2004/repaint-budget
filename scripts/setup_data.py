#!/usr/bin/env python3
"""
Reproducible data and checkpoint setup script for ECE 285 RePaint project.
Usage:
    python scripts/setup_data.py
"""
import os
import sys
import socket
import shutil
import zipfile
import subprocess
from pathlib import Path

# Project root is one level up from scripts/
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PRETRAINED_DIR = DATA_DIR / "pretrained"
EXTERNAL_DIR = ROOT_DIR / "external"
REPAINT_DIR = EXTERNAL_DIR / "RePaint"

# Google Drive IDs from official RePaint download.sh
CELEBA_CKPT_ID = "1norNWWGYP3EZ_o05DmoW1ryKuKMmhlCX"
DATA_ZIP_ID = "1Q_dxuyI41AAmSv9ti3780BwaJQqwvwMv"

CELEBA_CKPT_PATH = PRETRAINED_DIR / "celeba256_250000.pt"
DATA_ZIP_PATH = ROOT_DIR / "data.zip"


def check_dns():
    """Verify internet and DNS resolution before attempting downloads."""
    try:
        socket.gethostbyname("drive.google.com")
    except socket.gaierror:
        print("[ERROR] DNS resolution failed (cannot resolve drive.google.com).")
        print("If you are in WSL2, run this in your terminal and try again:")
        print('  echo "nameserver 8.8.8.8" | sudo tee /etc/resolv.conf > /dev/null')
        sys.exit(1)


def ensure_gdown():
    """Import gdown, installing it via pip if missing."""
    try:
        import gdown
        return gdown
    except ImportError:
        print("[INFO] Installing gdown...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown
        return gdown


def setup_repaint_repo():
    """Clone official RePaint repo into external/RePaint if not present."""
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    if not (REPAINT_DIR / "guided_diffusion").exists():
        print("[1/3] Cloning official RePaint repository into external/RePaint...")
        subprocess.check_call([
            "git", "clone", "https://github.com/andreas128/RePaint.git", str(REPAINT_DIR)
        ])
    else:
        print("[1/3] external/RePaint already exists. Skipping clone.")


def download_checkpoint(gdown):
    """Download CelebA-HQ 256x256 pretrained DDPM weights (~2.1 GB)."""
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    # Check if file exists and is > 1 GB (guards against partial/failed downloads)
    if CELEBA_CKPT_PATH.exists() and CELEBA_CKPT_PATH.stat().st_size > 1_000_000_000:
        size_gb = CELEBA_CKPT_PATH.stat().st_size / (1024 ** 3)
        print(f"[2/3] Checkpoint already exists ({size_gb:.2f} GB): {CELEBA_CKPT_PATH.relative_to(ROOT_DIR)}")
        return

    print("[2/3] Downloading CelebA-HQ 256x256 checkpoint (celeba256_250000.pt)...")
    url = f"https://drive.google.com/uc?id={CELEBA_CKPT_ID}"
    gdown.download(url, str(CELEBA_CKPT_PATH), quiet=False)

    if not CELEBA_CKPT_PATH.exists() or CELEBA_CKPT_PATH.stat().st_size < 1_000_000_000:
        print("[ERROR] Checkpoint download failed or is incomplete.")
        sys.exit(1)


def download_and_extract_data(gdown):
    """Download and unzip RePaint's data.zip (datasets + masks)."""
    datasets_dir = DATA_DIR / "datasets"
    masks_dir = DATA_DIR / "masks"

    if datasets_dir.exists() and masks_dir.exists():
        print("[3/3] Dataset and mask folders already exist in data/. Skipping data.zip.")
        return

    print("[3/3] Downloading RePaint evaluation images and masks (data.zip)...")
    url = f"https://drive.google.com/uc?id={DATA_ZIP_ID}"
    gdown.download(url, str(DATA_ZIP_PATH), quiet=False)

    print("[INFO] Extracting data.zip into project root...")
    with zipfile.ZipFile(DATA_ZIP_PATH, "r") as zf:
        zf.extractall(ROOT_DIR)

    DATA_ZIP_PATH.unlink(missing_ok=True)
    print("[INFO] Removed temporary data.zip.")


def verify_layout():
    """Print summary of verified paths."""
    print("\n=== Setup Verification ===")
    checks = [
        ("guided_diffusion module", REPAINT_DIR / "guided_diffusion"),
        ("CelebA-HQ checkpoint", CELEBA_CKPT_PATH),
        ("Datasets directory", DATA_DIR / "datasets"),
        ("Masks directory", DATA_DIR / "masks"),
    ]
    all_ok = True
    for label, path in checks:
        exists = path.exists()
        status = "OK" if exists else "MISSING"
        if not exists:
            all_ok = False
        print(f"  [{status:7s}] {label:25s} -> {path.relative_to(ROOT_DIR)}")

    if all_ok:
        print("\n[SUCCESS] All required assets are ready!")
    else:
        print("\n[WARNING] Some assets are missing. Check messages above.")
        sys.exit(1)


def main():
    check_dns()
    gdown = ensure_gdown()
    setup_repaint_repo()
    download_checkpoint(gdown)
    download_and_extract_data(gdown)
    verify_layout()


if __name__ == "__main__":
    main()