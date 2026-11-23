#!/usr/bin/env python3
"""
Jump-point profile (report Section 4, Phase 1): measure what each jump point is worth
on its own, plus the additivity check.

Runs, for every (seed, mask type):
  grid        R=0 reference + n in {1, 2, 4, 8} rounds at a single jump point  (37 allocations)
  additivity  20 random multi-point allocations with n_i in {0, 1, 2, 4}        (20 allocations)
  latestart   late-start baseline tuning: for each R in --Rs and start_s in --starts, R rounds
              spread evenly over jump points s <= start_s (18 allocations by default).
              Opt-in only (--include latestart); use its own --out, e.g. results/late_start.
on the validation split, and appends one CSV row per image after every batch.

Built to run unattended:
  - Resumable: rerun the same command and finished (mask, seed, allocation, image) rows are skipped.
  - Priority order: all grid runs (every mask) before any additivity run, so a cut-short night
    still leaves complete single-point curves. Mask types run in the order given.
  - Out-of-memory: the batch is split in half and retried, down to batch size 1.
  - Other errors: logged with traceback, that run is skipped, the sweep continues
    (rerun later to fill the gaps).
  - --max-hours: stops cleanly after the current batch once the time is up.
Per-image seeds (run_seed * 100000 + face index) make results independent of batch size and
give paired noise across allocations (see src/sampler.py).

Examples
  python scripts/profile_jump_points.py --dry-run                      # plan + cost, no GPU work
  python scripts/profile_jump_points.py --masks thick thin --batch-size 4 --max-hours 9
  nohup python scripts/profile_jump_points.py --batch-size 4 > results/jump_profile/stdout.log 2>&1 &
Then: python scripts/summarize_jump_profile.py
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import allocators as A
from src.dataset import RePaintInpaintingDataset

METRIC_KEYS = ["lpips", "lpips_masked", "psnr_masked", "psnr_full", "ssim", "masked_mse", "edge_band_mse"]
FIELDS = ["phase", "mask_type", "seed", "alloc", "label", "R", "nfe", "name", "mask_name",
          "missing_ratio", "image_seed", *METRIC_KEYS, "sec_per_image", "batch_size",
          "peak_vram_gb", "timestamp"]
PHASE_ORDER = ("grid", "additivity", "latestart")
DEFAULT_PHASES = ["grid", "additivity"]  # latestart is opt-in


def image_seed(run_seed: int, name: str) -> int:
    """Per-image seed: same image + run seed -> same noise, whatever the batch or allocation."""
    return int(run_seed) * 100_000 + int(name)


def build_runs(args) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """[(phase, label, allocation)] in priority order."""
    runs = []
    if "grid" in args.include:
        runs += [("grid", label, alloc) for label, alloc in A.single_point_grid(args.ns)]
    if "additivity" in args.include:
        rand = A.random_allocations(k=args.n_random, seed=args.random_seed)
        runs += [("additivity", f"rand{i:02d}", alloc) for i, alloc in enumerate(rand)]
    if "latestart" in args.include:
        runs += [("latestart", f"ls_R{R}_s{s:02d}", A.late_start(R, s))
                 for R in args.Rs for s in args.starts]
    return runs


def build_plan(args, runs) -> List[Tuple[str, int, str, str, Tuple[int, ...]]]:
    """[(phase, seed, mask, label, allocation)]: phase-major, then seed, then mask, then run."""
    plan = []
    for phase in PHASE_ORDER:
        for seed in args.seeds:
            for mask in args.masks:
                plan += [(phase, seed, mask, label, alloc) for p, label, alloc in runs if p == phase]
    return plan


def load_done(csv_path: Path) -> Set[Tuple[str, int, str, str]]:
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["mask_type"], int(row["seed"]), row["alloc"], row["name"]))
    return done


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg: str):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def git_state() -> Dict[str, str]:
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "unknown"
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": "yes" if run("git", "status", "--porcelain") not in ("", "unknown") else "no"}


def rel(path: Path) -> str:
    """Path relative to the repo if inside it, else absolute (for log messages)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def fmt_hours(sec: float) -> str:
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", nargs="+", default=["thick", "thin", "genhalf", "ex64"],
                   help="mask types, in priority order")
    p.add_argument("--seeds", nargs="+", type=int, default=[0], help="run seeds")
    p.add_argument("--include", nargs="+", default=DEFAULT_PHASES, choices=PHASE_ORDER)
    p.add_argument("--ns", nargs="+", type=int, default=[1, 2, 4, 8], help="rounds per jump point")
    p.add_argument("--n-random", type=int, default=20, help="random allocations for additivity")
    p.add_argument("--random-seed", type=int, default=0, help="seed for drawing those allocations")
    p.add_argument("--Rs", nargs="+", type=int, default=[9, 36], help="latestart: total rounds R")
    p.add_argument("--starts", nargs="+", type=int, default=list(A.JUMP_POINTS),
                   help="latestart: start_s values (jump points; 40 = uniform)")
    p.add_argument("--max-samples", type=int, default=None, help="limit val images (default: all 50)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--save-images", type=int, default=4,
                   help="save PNGs for the first N val images of every run (0 = none)")
    p.add_argument("--max-hours", type=float, default=None, help="stop cleanly after this long")
    p.add_argument("--cudnn-benchmark", action="store_true",
                   help="faster, but reruns are not bit-identical")
    p.add_argument("--ms-per-nfe", type=float, default=157.0,
                   help="per-image cost used for the --dry-run estimate")
    p.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "jump_profile")
    p.add_argument("--dry-run", action="store_true", help="print the plan and cost, then exit")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "jump_profile.csv"
    log = Logger(args.out / "log.txt")

    runs = build_runs(args)
    plan = build_plan(args, runs)
    datasets = {m: RePaintInpaintingDataset(mask_type=m, split="val", max_samples=args.max_samples)
                for m in args.masks}
    names = {m: [ds.pairs[i][0].stem for i in range(len(ds))] for m, ds in datasets.items()}

    done = load_done(csv_path)
    pending_items = []  # (plan item, [dataset indices still to run])
    for item in plan:
        phase, seed, mask, label, alloc = item
        key = A.to_str(alloc)
        todo = [i for i, n in enumerate(names[mask]) if (mask, seed, key, n) not in done]
        if todo:
            pending_items.append((item, todo))
    total_img_nfe = sum(A.nfe(item[4]) * len(todo) for item, todo in pending_items)
    total_imgs = sum(len(todo) for _, todo in pending_items)

    log(f"Jump-point profile plan: {len(runs)} allocations x {len(args.masks)} masks x {len(args.seeds)} seeds, "
        f"{len(datasets[args.masks[0]])} val images each")
    log(f"Already done: {len(done)} rows in {rel(csv_path)}; "
        f"pending: {total_imgs} image-runs, {total_img_nfe:,} NFE")
    est = total_img_nfe * args.ms_per_nfe / 1000
    log(f"Estimate at {args.ms_per_nfe:.0f} ms/NFE per image: {fmt_hours(est)} "
        f"(batching usually lowers this; the live ETA below uses measured speed)")
    if args.dry_run:
        for phase in PHASE_ORDER:
            for mask in args.masks:
                for seed in args.seeds:
                    nf = sum(A.nfe(it[4]) * len(td) for it, td in pending_items
                             if it[0] == phase and it[2] == mask and it[1] == seed)
                    if nf:
                        log(f"  {phase:10s} {mask:8s} seed {seed}: {nf:,} NFE "
                            f"~ {fmt_hours(nf * args.ms_per_nfe / 1000)}")
        return
    if not pending_items:
        log("Nothing to do. Run scripts/summarize_jump_profile.py.")
        return

    # Heavy imports only when actually running
    from src.metrics import InpaintingMetrics
    from src.sampler import RePaintSampler, load_model_and_diffusion, to_uint8_image
    from PIL import Image

    assert torch.cuda.is_available(), "CUDA is not available"
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    config = {"started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
              "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "git": git_state(), "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0),
              "allocations": {label: A.to_str(alloc) for _, label, alloc in runs}}
    cfg_path = args.out / f"config_{datetime.now():%Y%m%d_%H%M%S}.json"
    cfg_path.write_text(json.dumps(config, indent=2))

    model, diffusion = load_model_and_diffusion(device="cuda")
    sampler = RePaintSampler(model, diffusion, device="cuda")
    evaluator = InpaintingMetrics(device="cuda", seam_width=8)
    log(f"Model loaded on {config['gpu']}. Writing to {rel(csv_path)}")

    new_file = not csv_path.exists()
    f_csv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    t0 = time.perf_counter()
    done_img_nfe, done_imgs, n_errors = 0, 0, 0
    batch_size = args.batch_size
    stop = False

    def run_batch(ds, idxs, alloc, seed):
        items = [ds[i] for i in idxs]
        gt = torch.stack([it["gt"] for it in items])
        mask = torch.stack([it["mask"] for it in items])
        seeds = [image_seed(seed, it["name"]) for it in items]
        res = sampler.sample(gt, mask, allocation=alloc, seed=seeds)
        metrics = evaluator.evaluate_batch(res["sample"], gt, mask)
        return items, seeds, res, metrics

    try:
        for (phase, seed, mask, label, alloc), todo in pending_items:
            if stop:
                break
            ds, key = datasets[mask], A.to_str(alloc)
            log(f"{phase} | {mask} | seed {seed} | {label} [{key}] | NFE {A.nfe(alloc)} | {len(todo)} images")
            queue = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
            while queue and not stop:
                idxs = queue.pop(0)
                try:
                    items, seeds, res, metrics = run_batch(ds, idxs, alloc, seed)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(idxs) == 1:
                        n_errors += 1
                        log(f"[ERROR] OOM at batch size 1 on {names[mask][idxs[0]]}; skipping")
                        continue
                    batch_size = max(1, len(idxs) // 2)
                    log(f"[WARN] Out of memory; batch size -> {batch_size} for the rest of the sweep")
                    queue = [idxs[:batch_size], idxs[batch_size:]] + queue
                    continue
                except Exception:
                    n_errors += 1
                    log(f"[ERROR] {label} / {mask} / seed {seed} / images {idxs} failed; skipping:\n"
                        + traceback.format_exc())
                    continue

                per_img = res["wall_time_sec"] / len(items)
                stamp = datetime.now().isoformat(timespec="seconds")
                for b, it in enumerate(items):
                    row = {"phase": phase, "mask_type": mask, "seed": seed, "alloc": key, "label": label,
                           "R": A.total_rounds(alloc), "nfe": res["nfe"], "name": it["name"],
                           "mask_name": it["mask_name"], "missing_ratio": f"{it['missing_ratio']:.5f}",
                           "image_seed": seeds[b], "sec_per_image": f"{per_img:.3f}",
                           "batch_size": len(items), "peak_vram_gb": f"{res['peak_vram_gb']:.2f}",
                           "timestamp": stamp}
                    row.update({k: f"{float(metrics[k][b]):.6f}" for k in METRIC_KEYS})
                    writer.writerow(row)
                    if idxs[b] < args.save_images:
                        img_dir = args.out / "images" / mask / f"seed{seed}" / key
                        img_dir.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(to_uint8_image(res["sample"][b])).save(img_dir / f"{it['name']}.png")
                f_csv.flush()
                os.fsync(f_csv.fileno())

                done_imgs += len(items)
                done_img_nfe += res["nfe"] * len(items)
                elapsed = time.perf_counter() - t0
                rate = elapsed / done_img_nfe  # sec per (image * NFE), measured
                eta = (total_img_nfe - done_img_nfe) * rate
                lp = float(np.mean(metrics["lpips"]))
                log(f"    {done_imgs}/{total_imgs} image-runs | batch LPIPS {lp:.4f} | "
                    f"{rate * 1000:.0f} ms/NFE/img | elapsed {fmt_hours(elapsed)} | ETA {fmt_hours(eta)}")
                if args.max_hours is not None and elapsed > args.max_hours * 3600:
                    log(f"Time limit of {args.max_hours} h reached; stopping cleanly. Rerun to resume.")
                    stop = True
    except KeyboardInterrupt:
        log("Interrupted; everything up to the last finished batch is saved. Rerun to resume.")
    finally:
        f_csv.close()

    elapsed = time.perf_counter() - t0
    log(f"Session done: {done_imgs} image-runs in {fmt_hours(elapsed)}, {n_errors} errors. "
        f"{'Rerun the same command to resume/fill gaps. ' if (stop or n_errors) else ''}"
        f"Summarize with: python scripts/summarize_jump_profile.py")


if __name__ == "__main__":
    main()