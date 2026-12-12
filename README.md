# Budget-Aware Resampling for Training-Free Diffusion Inpainting

ECE 285 final project, UC San Diego, Fall 2026. Yunhui Hu and Kelvin Yuan.

RePaint fills in missing pixels with a pretrained diffusion model. To make the new content match the known pixels, it *resamples*: it goes back a few steps and denoises again. Every round costs extra network evaluations (NFE), and RePaint gives every stage of sampling the same number of rounds.

We ask: **with a fixed number of extra NFE, at which stages should we resample?**

## Overview

We run RePaint with 50 steps. Resampling is allowed at 9 jump points `s = 0, 5, ..., 40`. One round at `s` jumps back 5 steps and denoises them again (5 NFE). An allocation is a 9-tuple of rounds, written from `s = 0` to `s = 40`. With `R` rounds in total, the cost is `50 + 5R` NFE. We use `R = 9` (95 NFE) and `R = 36` (230 NFE).

- **Phase 1** (validation set): measure the gain of `n = 1, 2, 4, 8` rounds at each jump point alone, and check that gains from different points roughly add up.
- **Phase 2** (test set): compare allocation rules at the same NFE.
  - (a) uniform RePaint
  - (b) late-start RePaint, with the start point tuned on validation data
  - (c) **proportional** (ours, main rule): rounds in proportion to the measured gains
  - (d) exact DP (ours): best allocation for the measured gain table
  - (e) **predictor** (ours): same DP, but on gains predicted by a Gaussian/DCT model with mask-aware weights, so it needs no Phase 1 measurements
- **RQ2**: is resampling better than spending the same NFE on finer steps ("densify")?
- **RQ3**: does the predictor rank the jump points like the measurements?
- **RQ4**: is low precision (FP16/BF16) safe, and how much faster is it?

## Main results

Test LPIPS (×1e-3, lower is better), 100 CelebA-HQ faces × 3 seeds. "=a" means the tuned late-start is the same as uniform.

| NFE | Method | thick (25%) | thin (30%) | half (50%) | expand (94%) |
|---|---|---|---|---|---|
| 50 | No resampling | 91.26 | 65.63 | 216.03 | 542.95 |
| 50 | DDNM | 96.94 | 73.34 | 228.64 | 553.96 |
| 95 | (a) Uniform RePaint | 78.70 | 48.08 | 204.64 | 502.54 |
| 95 | (b) Late-start (tuned) | =a | 46.63 | =a | 509.07 |
| 95 | (c) Proportional (ours) | **76.74** | 46.00 | **198.18** | 491.59 |
| 95 | (d) Exact DP (ours) | 77.29 | 48.32 | 199.94 | 489.60 |
| 95 | (e) Predictor (ours) | 78.71 | **45.51** | **198.18** | **488.62** |
| 230 | (a) Uniform RePaint | 69.98 | 39.01 | 193.25 | 484.96 |
| 230 | (b) Late-start (tuned) | 71.07 | **37.76** | =a | =a |
| 230 | (c) Proportional (ours) | **69.22** | 38.20 | **187.30** | 469.15 |
| 230 | (d) Exact DP (ours) | 69.96 | 37.82 | **187.30** | **468.69** |
| 230 | (e) Predictor (ours) | 69.48 | 38.23 | 188.97 | 472.92 |

![Gain over uniform RePaint](figs/phase2_bars.png)

- The proportional rule is never worse than uniform RePaint at the same NFE.
- The gain grows with the hole size: up to +16.3e-3 LPIPS (5.9 SE) on expand, +6.5e-3 on half.
- On expand, the predictor at 95 NFE gets 79% of the improvement that uniform RePaint gets from 230 NFE.
- Spending the same NFE on finer steps gives almost no gain (RQ2).
- FP16 weights make sampling 1.47× faster with no measurable LPIPS change (RQ4).

See the report for all metrics, FID, and the limitations.

## Setup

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
Make sure your PyTorch install has CUDA enabled.

**3. Download the weights and data**

This clones the official RePaint repo into `external/RePaint`, downloads the CelebA-HQ checkpoint (`celeba256_250000.pt`), and puts the test images and masks into `data/`:
```
python scripts/setup_data.py
```
WSL2 note: if `gdown` fails with a DNS error, run `echo "nameserver 8.8.8.8" | sudo tee /etc/resolv.conf > /dev/null` and try again.

**4. Check the setup**

This loads the checkpoint, prints the 50-step noise schedule at the 9 jump points, and times one NFE on your GPU:
```
python scripts/verify_setup.py
```

## Reproducing the experiments

Mask names in the code: `thick`, `thin`, `genhalf` (= half in the report), `ex64` (= expand in the report).

Most runners support `--dry-run` (print the plan and the estimated time) and `--max-hours` (stop cleanly). If a run stops, run the same command again; finished rows are skipped. GPU hours are rough numbers for one RTX 4070 / 3070 Ti at batch size 4.

| Experiment | Command | Output | GPU hours |
|---|---|---|---|
| Phase 1: single-point gains + additivity | `python scripts/profile_jump_points.py` | `results/jump_profile/` | ~40 |
| Phase 1 summary | `python scripts/summarize_jump_profile.py` | printed, see `summary.txt` | – |
| Late-start tuning (val) | `python scripts/profile_jump_points.py --include latestart --out results/late_start` | `results/late_start/` | ~25 |
| RQ3: predictor weights + comparison | `python scripts/theory_weights.py` | `results/theory/` | <1 |
| Phase 2 (thick, thin, half) | `python scripts/compare_allocations.py --masks thick thin genhalf --late-start thick@36=35 thin@9=35 thin@36=25` | `results/phase2/` | ~20 per mask |
| Phase 2 (expand) | `python scripts/compare_allocations.py --masks ex64 --late-start ex64@9=35 --out results/phase2_ex64` | `results/phase2_ex64/` | ~20 |
| Phase 2 summary (+ FID) | `python scripts/summarize_phase2.py --csv results/phase2/phase2_all.csv [--fid]` | printed, see `summary_all.txt` | – |
| RQ2 A: densify, whole run | `python scripts/compare_allocations.py --masks thin genhalf thick --rules none uniform densify --seeds 0 --out results/rq2_other` and `python scripts/compare_allocations.py --masks ex64 --rules densify --seeds 0 1 2 --out results/phase2_ex64` | `results/rq2_other/`, `results/phase2_ex64/` | ~17 |
| RQ2 B: densify per interval | `python scripts/rq2_per_interval.py` | `results/rq2_per_interval/` | ~8 |
| RQ4: precision per interval | `python scripts/precision_tolerance.py --masks thick genhalf --dtypes fp16 bf16` | `results/rq4/` | a few |
| RQ4: FP16/BF16 weights, speed and memory | `python scripts/half_precision.py` | `results/rq4_half/` | a few |
| Report figures | `python scripts/make_figs.py` | `figs/` | – |

Notes:
- Phase 2 needs the Phase 1 results (rules c, d) and `results/theory/` (rule e). The late-start start points come from the late-start tuning.
- `results/phase2/phase2_all.csv` is `results/phase2/phase2.csv` plus the ex64 rows from `results/phase2_ex64/phase2.csv`, merged into one file.
- `results/jump_profile_yunhui/` repeats the additivity runs for genhalf and ex64 on a second GPU. We used it to check how much results move between machines.
- FID needs the saved images, which are not in the repo (they are too large).

## Repo structure

```
src/
  sampler.py        RePaint sampler with per-jump-point allocations, densify, FP16/BF16
  allocators.py     allocation rules: uniform, late-start, proportional, DP, greedy
  theory.py         Gaussian/DCT predictor (rule e)
  metrics.py        LPIPS, masked LPIPS/MSE, edge-band MSE, PSNR, SSIM, FID/KID
  dataset.py        CelebA-HQ val/test splits and masks
  constants.py      schedule constants (50 steps, jump points)
scripts/            setup, experiment runners, summaries, figures (see table above)
results/            per-image CSVs, configs, logs and summaries for every experiment
figs/               report figures; figs/qual/ holds the example images for Fig. 5
data/, external/    checkpoint, images, masks and official RePaint code (not in Git, made by setup_data.py)
```

## Things to know

- **Same machine for one mask.** The same seed gives slightly different images on different GPUs (means move by up to 3e-3 LPIPS). We compare methods image by image, so all configurations of one mask should run on the same machine.
- **Data.** We use the first 150 images of the validation split of the Hugging Face dataset `mattymchen/celeba-hq`: images 0–99 for test and 100–149 for validation. We did not check whether they overlap with the model's training set.
- **Statistics.** For each image we average over seeds, then report the mean ± standard error over images.

## Acknowledgements

We use the pretrained CelebA-HQ model and code from [RePaint](https://github.com/andreas128/RePaint) (Lugmayr et al., CVPR 2022).
