#!/usr/bin/env python3
"""
Phase 2 (report Section 4): compare allocation rules at equal cost on the held-out test split.

Configurations per mask type and budget R (default R in {9, 36}):
  uniform      (a) R/9 rounds at every jump point
  late_start   (b) R spread over jump points s <= start_s (start_s tuned on val; --late-start)
  proportional (c) rounds proportional to each jump point's measured val gain
  exact        (d) best allocation for the measured val gain curves (exact solver; greedy is
                   not reliable because diminishing returns fails at some points)
plus two references that do not depend on R:
  none         plain stitching, no resampling (50 NFE)
  ddnm         DDNM baseline (50 NFE)
  theory       (e) best allocation for the Section 5 model with mask-aware weights
                   (R=0 error spectrum on val; run scripts/theory_weights.py first; masks
                   without weights are skipped)
and one opt-in rule for RQ2 (not run unless named in --rules):
  densify      no resampling; the same NFE (50 + 5R) spent on 50 + 5R evenly spaced steps

Allocations for (c)/(d) come from the Phase 1 profile CSV (val only, never test) and are frozen
in <out>/allocations.json on the first run, so a resumed or extended run keeps using exactly
the same allocations even if the profile CSV changes later. Delete that file to recompute.

Unattended-run features (same as profile_jump_points.py): resumable per (mask, seed, config,
image) row; seed-major order (seed 0 for every mask and rule first, so a cut-short run still
gives a complete comparison); OOM -> halve the batch; other errors logged and skipped;
--max-hours stops cleanly. Every output image is saved (needed for FID/KID).

Examples
  python scripts/compare_allocations.py --dry-run
  nohup python scripts/compare_allocations.py --masks thick thin > results/phase2/stdout.log 2>&1 &
  python scripts/compare_allocations.py --masks thick thin --late-start thick=20 thin=10   # adds rule (b)
  python scripts/compare_allocations.py --masks ex64 --rules densify --out results/phase2_ex64   # RQ2
R = 36 lies beyond the additivity check's range (R = 6..24); note this in the limitations.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
import zlib
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import allocators as A
from src.constants import BASE_STEPS, JUMP_LEN, JUMP_POINTS
from src.dataset import RePaintInpaintingDataset

METRIC_KEYS = ["lpips", "lpips_masked", "psnr_masked", "psnr_full", "ssim", "masked_mse", "edge_band_mse"]
FIELDS = ["mask_type", "seed", "config", "rule", "R", "alloc", "nfe", "name", "mask_name",
          "missing_ratio", "image_seed", *METRIC_KEYS, "sec_per_image", "batch_size",
          "peak_vram_gb", "timestamp"]
RULES = ("uniform", "late_start", "proportional", "exact", "theory")
REFERENCES = ("none", "ddnm")
OPTIONAL = ("densify",)  # RQ2; only when named in --rules


def image_seed(run_seed: int, name: str) -> int:
    """Same convention as profile_jump_points.py (run_seed * 100000 + face index)."""
    idx = int(name) if name.isdigit() else zlib.crc32(name.encode()) % 100_000
    return int(run_seed) * 100_000 + idx


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def fmt_hours(sec: float) -> str:
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min"


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg: str):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------- allocations from val
def measured_val_gains(profile_csv: Path, mask: str, metric: str) -> Dict[int, Dict[int, float]]:
    """{s: {n: mean paired gain}} from the Phase 1 grid rows of one mask (val split)."""
    ref_key = A.to_str(A.no_resample())
    runs = defaultdict(dict)  # alloc -> {(seed, name): value}
    with open(profile_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row["mask_type"] == mask and row.get("phase", "grid") == "grid":
                runs[row["alloc"]][(row["seed"], row["name"])] = float(row[metric])
    if ref_key not in runs:
        raise RuntimeError(f"No R=0 reference for mask '{mask}' in {profile_csv}")
    ref = runs[ref_key]
    out: Dict[int, Dict[int, float]] = {s: {} for s in JUMP_POINTS}
    for key, vals in runs.items():
        alloc = A.from_str(key)
        nz = [(s, n) for s, n in zip(JUMP_POINTS, alloc) if n]
        if len(nz) != 1:
            continue
        pairs = sorted(set(ref) & set(vals))
        if pairs:
            s, n = nz[0]
            out[s][n] = float(np.mean([ref[p] - vals[p] for p in pairs]))  # positive = better
    missing = [s for s in JUMP_POINTS if not out[s]]
    if missing:
        raise RuntimeError(f"Mask '{mask}': no single-point gains at s={missing} in {profile_csv}")
    return out


def build_allocations(args, log) -> Dict[str, Dict[str, Dict]]:
    """{mask: {config_id: {'rule', 'R', 'alloc'}}}, frozen in allocations.json."""
    frozen_path = args.out / "allocations.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {}
    late = {}  # (mask, R or None) -> start_s
    for item in args.late_start:
        key, val = item.split("=")
        m, _, r = key.partition("@")
        late[(m, int(r) if r else None)] = int(val)
    changed = False
    for mask in args.masks:
        cfgs = frozen.setdefault(mask, {})
        need_gains = any(f"{r}_R{R}" not in cfgs for r in ("proportional", "exact") if r in args.rules
                         for R in args.budgets)
        gains = measured_val_gains(args.profile_csv, mask, args.metric) if need_gains else None
        for R in args.budgets:
            new = {}
            if "uniform" in args.rules:
                new[f"uniform_R{R}"] = A.uniform(R)
            start = late.get((mask, R), late.get((mask, None)))
            if "late_start" in args.rules and start is not None:
                new[f"late_start_R{R}_s{start}"] = A.late_start(R, start)
            if gains is not None:
                if "proportional" in args.rules:
                    # each point's worth = its gain at the largest measured n
                    scores = {s: gains[s][max(gains[s])] for s in JUMP_POINTS}
                    new[f"proportional_R{R}"] = A.proportional(scores, R)
                if "exact" in args.rules:
                    ex = A.optimal_dp(A.gain_table_from_measured(gains, R), R)
                    beyond = [f"s={s}: {n} > {max(gains[s])}" for s, n in zip(JUMP_POINTS, ex)
                              if n > max(gains[s])]
                    if beyond:
                        log(f"[WARN] {mask} exact_R{R} uses more rounds than Phase 1 measured "
                            f"({', '.join(beyond)}); those extra rounds were assumed to add nothing.")
                    new[f"exact_R{R}"] = ex
            if "densify" in args.rules:
                new[f"densify_R{R}"] = A.no_resample()
            if "theory" in args.rules:
                w_path = args.theory_dir / f"weights_{mask}.npy"
                v_path = args.theory_dir / "variances.npy"
                if w_path.exists() and v_path.exists() and f"theory_R{R}" not in cfgs:
                    from src.theory import predicted_gain_table
                    table = predicted_gain_table(np.load(v_path), R, weights=np.load(w_path))
                    new[f"theory_R{R}"] = A.optimal_dp(table, R)
                elif not w_path.exists() and f"theory_R{R}" not in cfgs:
                    log(f"  (theory rule skipped for {mask}: no {rel(w_path)}; run scripts/theory_weights.py)")
            for cid, alloc in new.items():
                if cid not in cfgs:
                    cfgs[cid] = {"rule": cid.split("_R")[0], "R": R, "alloc": A.to_str(alloc)}
                    if cfgs[cid]["rule"] == "densify":
                        cfgs[cid]["steps"] = BASE_STEPS + JUMP_LEN * R  # same NFE as R rounds
                    changed = True
        for ref in REFERENCES:
            if ref in args.rules and ref not in cfgs:
                cfgs[ref] = {"rule": ref, "R": 0, "alloc": A.to_str(A.no_resample())}
                changed = True
    if changed:
        frozen_path.write_text(json.dumps(frozen, indent=2))
        log(f"Allocations frozen in {rel(frozen_path)} (delete it to recompute)")
    # only the configs requested this session
    wanted = {}
    for mask in args.masks:
        wanted[mask] = {cid: c for cid, c in frozen[mask].items()
                        if c["rule"] in args.rules and (c["R"] in args.budgets or c["R"] == 0)}
    return wanted


def load_done(csv_path: Path):
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["mask_type"], int(row["seed"]), row["config"], row["name"]))
    return done


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", nargs="+", default=["thick", "thin"], help="mask types, in priority order")
    p.add_argument("--budgets", nargs="+", type=int, default=[9, 36], help="resampling budgets R")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rules", nargs="+", default=[*RULES, *REFERENCES],
                   choices=[*RULES, *REFERENCES, *OPTIONAL])
    p.add_argument("--late-start", nargs="*", default=[], metavar="MASK=S",
                   help="tuned start_s for rule (b): per mask (thick=20) or per mask and budget "
                        "(thick@9=20 thick@36=15)")
    p.add_argument("--profile-csv", type=Path,
                   default=ROOT_DIR / "results" / "jump_profile" / "jump_profile.csv",
                   help="Phase 1 val results used to build rules (c)/(d)")
    p.add_argument("--metric", default="lpips", help="metric the rules optimize (val gains)")
    p.add_argument("--theory-dir", type=Path, default=ROOT_DIR / "results" / "theory",
                   help="weights_<mask>.npy + variances.npy from scripts/theory_weights.py")
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--save-images", type=int, default=100000, help="save the first N images per config")
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--ms-per-nfe", type=float, default=128.0)
    p.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "phase2")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "phase2.csv"
    log = Logger(args.out / "log.txt")

    def cost(c):
        if c["rule"] == "densify":
            return int(c["steps"])
        return 50 if c["rule"] == "ddnm" else A.nfe(A.from_str(c["alloc"]))

    configs = build_allocations(args, log)
    for mask in args.masks:
        for cid, c in configs[mask].items():
            log(f"  {mask:8s} {cid:22s} {c['alloc']}  NFE {cost(c)}")

    datasets = {m: RePaintInpaintingDataset(mask_type=m, split=args.split, max_samples=args.max_samples)
                for m in args.masks}
    names = {m: [ds.pairs[i][0].stem for i in range(len(ds))] for m, ds in datasets.items()}
    done = load_done(csv_path)

    plan = []  # seed-major
    for seed in args.seeds:
        for mask in args.masks:
            for cid, c in configs[mask].items():
                todo = [i for i, n in enumerate(names[mask]) if (mask, seed, cid, n) not in done]
                if todo:
                    plan.append((seed, mask, cid, c, todo))
    total_img_nfe = sum(cost(c) * len(todo) for *_, c, todo in plan)
    total_imgs = sum(len(todo) for *_, todo in plan)
    log(f"Phase 2 on {args.split}: {len(args.masks)} masks x {len(args.seeds)} seeds, "
        f"{len(datasets[args.masks[0]])} images; pending {total_imgs} image-runs, {total_img_nfe:,} NFE "
        f"~ {fmt_hours(total_img_nfe * args.ms_per_nfe / 1000)} at {args.ms_per_nfe:.0f} ms/NFE")
    if args.dry_run:
        for seed in args.seeds:
            nf = sum(cost(c) * len(t) for sd, _, _, c, t in plan if sd == seed)
            log(f"  seed {seed}: {nf:,} NFE ~ {fmt_hours(nf * args.ms_per_nfe / 1000)}")
        return
    if not plan:
        log("Nothing to do.")
        return

    from PIL import Image
    from src.metrics import InpaintingMetrics
    from src.sampler import RePaintSampler, densify_timesteps, load_model_and_diffusion, to_uint8_image

    assert torch.cuda.is_available(), "CUDA is not available"
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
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

    t0 = time.perf_counter()
    done_img_nfe = done_imgs = n_errors = 0
    batch_size, stop = args.batch_size, False

    def run_batch(ds, idxs, c, seed):
        items = [ds[i] for i in idxs]
        gt = torch.stack([it["gt"] for it in items])
        mask = torch.stack([it["mask"] for it in items])
        seeds = [image_seed(seed, it["name"]) for it in items]
        if c["rule"] == "ddnm":
            res = sampler.sample_ddnm(gt, mask, seed=seeds)
        elif c["rule"] == "densify":
            res = sampler.sample_schedule(gt, mask, densify_timesteps(c["steps"]), seed=seeds)
            assert res["nfe"] == cost(c), (res["nfe"], cost(c))
        else:
            res = sampler.sample(gt, mask, allocation=A.from_str(c["alloc"]), seed=seeds)
        return items, seeds, res, evaluator.evaluate_batch(res["sample"], gt, mask)

    try:
        for seed, mask, cid, c, todo in plan:
            if stop:
                break
            ds = datasets[mask]
            log(f"seed {seed} | {mask} | {cid} [{c['alloc']}] | NFE {cost(c)} | {len(todo)} images")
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
                    row = {"mask_type": mask, "seed": seed, "config": cid, "rule": c["rule"], "R": c["R"],
                           "alloc": c["alloc"], "nfe": res["nfe"], "name": it["name"],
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
                done_img_nfe += res["nfe"] * len(items)
                elapsed = time.perf_counter() - t0
                rate = elapsed / done_img_nfe
                eta = (total_img_nfe - done_img_nfe) * rate
                log(f"    {done_imgs}/{total_imgs} | batch LPIPS {float(np.mean(metrics['lpips'])):.4f} | "
                    f"{rate * 1000:.0f} ms/NFE/img | elapsed {fmt_hours(elapsed)} | ETA {fmt_hours(eta)}")
                if args.max_hours is not None and elapsed > args.max_hours * 3600:
                    log(f"Time limit of {args.max_hours} h reached; stopping cleanly. Rerun to resume.")
                    stop = True
    except KeyboardInterrupt:
        log("Interrupted; everything up to the last finished batch is saved. Rerun to resume.")
    finally:
        f_csv.close()
    log(f"Session done: {done_imgs} image-runs in {fmt_hours(time.perf_counter() - t0)}, {n_errors} errors.")


if __name__ == "__main__":
    main()