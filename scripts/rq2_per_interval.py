#!/usr/bin/env python3
"""
RQ2 per-interval comparison (part B): at which stage is resampling worth more than densifying?

At one jump point s, spend 5n extra NFE in one of two ways (both cost 50 + 5n NFE):
  resample   n resampling rounds at s (allocation n at s, 0 elsewhere)
  densify    no resampling; the interval between states s+5 and s split into 5(n+1)
             smaller steps (src.sampler.local_densify_timesteps)
plus the R=0 reference ('none', 50 NFE). Every config of a mask runs on the same images
with the same per-image seeds, so all comparisons are paired. Run all configs of a mask
on one machine.

Default: val split, seed 0, masks thin + ex64, s in {0, 10, 20, 30, 40}, n in {1, 2, 4}
= 31 configs per mask. Resumable: rerun the same command to continue.

Usage:
  python scripts/rq2_per_interval.py --dry-run
  python scripts/rq2_per_interval.py                          # thin + ex64, ~8 h on an RTX 3070 Ti
  python scripts/rq2_per_interval.py --summary-only           # paired table from the CSV so far
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from src.constants import BASE_STEPS, JUMP_LEN, JUMP_POINTS
from src.dataset import RePaintInpaintingDataset
from compare_allocations import METRIC_KEYS, Logger, fmt_hours, git_commit, image_seed, rel

FIELDS = ["mask_type", "seed", "config", "method", "s", "n", "nfe", "name", "mask_name",
          "missing_ratio", "image_seed", *METRIC_KEYS, "sec_per_image", "batch_size",
          "peak_vram_gb", "timestamp"]


def build_configs(points, ns):
    """Ordered so that each resample/densify pair finishes together (a partial run is usable)."""
    cfgs = {"none": {"method": "none", "s": "", "n": 0, "nfe": BASE_STEPS}}
    for s in points:
        for n in ns:
            for method in ("resample", "densify"):
                cfgs[f"{method}_s{s:02d}_n{n}"] = {"method": method, "s": s, "n": n,
                                                   "nfe": BASE_STEPS + JUMP_LEN * n}
    return cfgs


def load_rows(csv_path: Path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(csv_path: Path, log, metrics=("lpips", "masked_mse", "edge_band_mse")):
    """Paired gains over 'none' (positive = better) and resample - densify, mean +- SEM over images."""
    rows = load_rows(csv_path)
    if not rows:
        log("No rows yet.")
        return
    by = defaultdict(dict)  # (mask, config) -> {(seed, name): row}
    for r in rows:
        by[(r["mask_type"], r["config"])][(r["seed"], r["name"])] = r

    def paired(mask, a, b, metric):
        ra, rb = by.get((mask, a), {}), by.get((mask, b), {})
        per = defaultdict(list)
        for k in set(ra) & set(rb):
            per[k[1]].append(float(rb[k][metric]) - float(ra[k][metric]))  # b - a: positive = a better
        v = [float(np.mean(x)) for x in per.values()]
        if len(v) < 2:
            return None
        return float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))), len(v)

    masks = sorted({m for m, _ in by})
    for metric in metrics:
        scale = 1e3
        log(f"== {metric} x1e3: gain over none (positive = better), and resample minus densify gain")
        for mask in masks:
            log(f"  {mask}")
            cfgs = sorted({c for m, c in by if m == mask and c != "none"},
                          key=lambda c: (int(c.split("_s")[1][:2]), int(c.split("_n")[1]), c))
            seen = set()
            for c in cfgs:
                s, n = int(c.split("_s")[1][:2]), int(c.split("_n")[1])
                if (s, n) in seen:
                    continue
                seen.add((s, n))
                res, den = f"resample_s{s:02d}_n{n}", f"densify_s{s:02d}_n{n}"
                g_r, g_d, diff = (paired(mask, res, "none", metric), paired(mask, den, "none", metric),
                                  paired(mask, res, den, metric))
                fmt = lambda x: "      --       " if x is None else f"{x[0] * scale:+7.2f}+-{x[1] * scale:5.2f}"
                se = "" if diff is None or diff[1] == 0 else f" ({diff[0] / diff[1]:+.1f} SE)"
                log(f"    s={s:2d} n={n}  resample {fmt(g_r)} | densify {fmt(g_d)} | "
                    f"resample - densify {fmt(diff)}{se}  n_img={diff[2] if diff else 0}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", nargs="+", default=["thin", "ex64"])
    p.add_argument("--points", nargs="+", type=int, default=[0, 10, 20, 30, 40])
    p.add_argument("--ns", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--save-images", type=int, default=4, help="save the first N images per config")
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--ms-per-nfe", type=float, default=155.0)
    p.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "rq2_per_interval")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args(argv)
    bad = [s for s in args.points if s not in JUMP_POINTS]
    if bad:
        p.error(f"--points must be jump points {JUMP_POINTS}, got {bad}")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "rq2_per_interval.csv"
    log = Logger(args.out / "log.txt")
    if args.summary_only:
        summarize(csv_path, log)
        return

    from src.sampler import base_timesteps, local_densify_timesteps
    configs = build_configs(args.points, args.ns)
    for cid, c in configs.items():  # check every schedule before using the GPU
        if c["method"] == "densify":
            assert len(local_densify_timesteps(c["s"], c["n"])) == c["nfe"]
    assert len(base_timesteps()) == BASE_STEPS

    datasets = {m: RePaintInpaintingDataset(mask_type=m, split=args.split, max_samples=args.max_samples)
                for m in args.masks}
    names = {m: [ds.pairs[i][0].stem for i in range(len(ds))] for m, ds in datasets.items()}
    done = {(r["mask_type"], int(r["seed"]), r["config"], r["name"]) for r in load_rows(csv_path)}

    plan = []
    for seed in args.seeds:
        for mask in args.masks:
            for cid, c in configs.items():
                todo = [i for i, n in enumerate(names[mask]) if (mask, seed, cid, n) not in done]
                if todo:
                    plan.append((seed, mask, cid, c, todo))
    total_nfe = sum(c["nfe"] * len(t) for *_, c, t in plan)
    total_imgs = sum(len(t) for *_, t in plan)
    log(f"RQ2 per-interval on {args.split}: masks {args.masks}, seeds {args.seeds}, points {args.points}, "
        f"n {args.ns}: {len(configs)} configs/mask, {len(datasets[args.masks[0]])} images; pending "
        f"{total_imgs} image-runs, {total_nfe:,} NFE ~ {fmt_hours(total_nfe * args.ms_per_nfe / 1000)} "
        f"at {args.ms_per_nfe:.0f} ms/NFE")
    for mask in args.masks:
        nf = sum(c["nfe"] * len(t) for _, m, _, c, t in plan if m == mask)
        log(f"  {mask}: {nf:,} NFE ~ {fmt_hours(nf * args.ms_per_nfe / 1000)}")
    if args.dry_run:
        s0, n0 = args.points[-1], args.ns[0]
        log(f"  e.g. densify s={s0} n={n0}: interval timesteps "
            f"{[t for t in local_densify_timesteps(s0, n0) if base_timesteps()[s0] <= t <= base_timesteps()[s0 + JUMP_LEN]]}")
        return
    if not plan:
        log("Nothing to do.")
        summarize(csv_path, log)
        return

    from PIL import Image
    from src.metrics import InpaintingMetrics
    from src.sampler import RePaintSampler, load_model_and_diffusion, to_uint8_image

    assert torch.cuda.is_available(), "CUDA is not available"
    (args.out / f"config_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps({
        "started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "git_commit": git_commit(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "configs": configs}, indent=2))

    model, diffusion = load_model_and_diffusion(device="cuda")
    sampler = RePaintSampler(model, diffusion, device="cuda")
    evaluator = InpaintingMetrics(device="cuda", seam_width=8)
    log(f"Model loaded. Writing to {rel(csv_path)}")

    new_file = not csv_path.exists()
    f_csv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    def run_batch(ds, idxs, c, seed):
        items = [ds[i] for i in idxs]
        gt = torch.stack([it["gt"] for it in items])
        mask = torch.stack([it["mask"] for it in items])
        seeds = [image_seed(seed, it["name"]) for it in items]
        if c["method"] == "densify":
            res = sampler.sample_schedule(gt, mask, local_densify_timesteps(c["s"], c["n"]), seed=seeds)
        else:
            alloc = {s: (c["n"] if c["method"] == "resample" and s == c["s"] else 0) for s in JUMP_POINTS}
            res = sampler.sample(gt, mask, allocation=alloc, seed=seeds)
        assert res["nfe"] == c["nfe"], (res["nfe"], c["nfe"])
        return items, seeds, res, evaluator.evaluate_batch(res["sample"], gt, mask)

    t0 = time.perf_counter()
    done_nfe = done_imgs = n_errors = 0
    batch_size, stop = args.batch_size, False
    try:
        for seed, mask, cid, c, todo in plan:
            if stop:
                break
            ds = datasets[mask]
            log(f"seed {seed} | {mask} | {cid} | NFE {c['nfe']} | {len(todo)} images")
            queue = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
            while queue and not stop:
                idxs = queue.pop(0)
                try:
                    items, seeds, res, metrics = run_batch(ds, idxs, c, seed)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(idxs) == 1:
                        n_errors += 1
                        log(f"[ERROR] OOM at batch size 1 on {names[mask][idxs[0]]}; skipping")
                        continue
                    batch_size = max(1, len(idxs) // 2)
                    log(f"[WARN] Out of memory; batch size -> {batch_size}")
                    queue = [idxs[:batch_size], idxs[batch_size:]] + queue
                    continue
                except Exception:
                    n_errors += 1
                    log(f"[ERROR] {cid} / {mask} / seed {seed} / images {idxs} failed; skipping:\n"
                        + traceback.format_exc())
                    continue

                per_img = res["wall_time_sec"] / len(items)
                stamp = datetime.now().isoformat(timespec="seconds")
                for b, it in enumerate(items):
                    row = {"mask_type": mask, "seed": seed, "config": cid, "method": c["method"],
                           "s": c["s"], "n": c["n"], "nfe": res["nfe"], "name": it["name"],
                           "mask_name": it["mask_name"], "missing_ratio": f"{it['missing_ratio']:.5f}",
                           "image_seed": seeds[b], "sec_per_image": f"{per_img:.3f}",
                           "batch_size": len(items), "peak_vram_gb": f"{res['peak_vram_gb']:.2f}",
                           "timestamp": stamp}
                    row.update({k: f"{float(metrics[k][b]):.6f}" for k in METRIC_KEYS})
                    writer.writerow(row)
                    if idxs[b] < args.save_images:
                        img_dir = args.out / "images" / mask / f"seed{seed}" / cid
                        img_dir.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(to_uint8_image(res["sample"][b])).save(img_dir / f"{it['name']}.png")
                f_csv.flush()
                os.fsync(f_csv.fileno())

                done_imgs += len(items)
                done_nfe += res["nfe"] * len(items)
                elapsed = time.perf_counter() - t0
                rate = elapsed / done_nfe
                log(f"    {done_imgs}/{total_imgs} | batch LPIPS {float(np.mean(metrics['lpips'])):.4f} | "
                    f"{rate * 1000:.0f} ms/NFE/img | elapsed {fmt_hours(elapsed)} | "
                    f"ETA {fmt_hours((total_nfe - done_nfe) * rate)}")
                if args.max_hours is not None and elapsed > args.max_hours * 3600:
                    log(f"Time limit of {args.max_hours} h reached; stopping cleanly. Rerun to resume.")
                    stop = True
    except KeyboardInterrupt:
        log("Interrupted; everything up to the last finished batch is saved. Rerun to resume.")
    finally:
        f_csv.close()
    log(f"Session done: {done_imgs} image-runs in {fmt_hours(time.perf_counter() - t0)}, {n_errors} errors.")
    summarize(csv_path, log)


if __name__ == "__main__":
    main()
