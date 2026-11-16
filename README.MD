# ECE 285: Budget-Aware Resampling (RePaint)

Working repo for our ECE 285 project on budget-aware resampling allocation in RePaint (CelebA-HQ 256x256, $N=50$ steps, $R \in \{9, 36\}$ extra rounds).

## Quick Setup

**1. Clone the repo**
```
git clone https://github.com/kelvinyuan2004/repaint-budget.git
cd repaint-budget
```

**2. Create the Conda environment**
```
conda create -n repaint python=3.10 -y
conda activate repaint
pip install -r requirements.txt
```
*(Make sure your PyTorch install has CUDA enabled.)*

**3. Download the weights and datasets**
This script automatically clones the official RePaint repo into `external/RePaint`, grabs the CelebA-HQ checkpoint (`celeba256_250000.pt`), and unzips the test images and masks into `data/`:
```
python scripts/setup_data.py
```

*WSL2 note: If `gdown` fails with a DNS error, run `echo "nameserver 8.8.8.8" | sudo tee /etc/resolv.conf > /dev/null` and re-run.*

**4. Verify your setup**
Checks that the checkpoint loads cleanly, prints the 50-step $\sigma_s$ schedule, and runs a 1-NFE test pass on your GPU:
```
python scripts/verify_setup.py
```

## Folder Overview
* `src/` — Our core implementation (`sampler.py`, `allocators.py`, `metrics.py`)
* `scripts/` — Setup, verification, and batch experiment runners
* `notebooks/` — Plots and analysis
* `data/` & `external/` — Pretrained weights, masks, and official RePaint code (ignored by Git, created by `setup_data.py`)
