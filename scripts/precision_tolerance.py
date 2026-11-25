#!/usr/bin/env python3
"""
RQ4: do resampled intervals tolerate lower precision better?

For every jump point s (interval: all steps landing in [s, s+4], plus the rounds at s), run the
U-Net in FP16 (or BF16) in that interval only, under two conditions:
  R0   no resampling anywhere                       (alloc 0-...-0)
  nK   K rounds at s only (default K = 4)            (alloc single_point(s, K))
and compare each with the same allocation in FP32 (paired per image, same seeds).
  drop = quality(low precision) - quality(FP32)      (positive = precision hurt)
  RQ4 answer per s: drop(R0) - drop(nK)              (positive = resampling made the interval
                                                      more tolerant of low precision)
Also runs a global check (every interval in low precision; states 45..48 stay FP32) for R=0 and
uniform R=9, which gives the end-to-end latency / VRAM saving.

Runs on the val split (50 images) by default. Resumable per (mask, seed, config, image), like the
other scripts. Then summarize with --summarize.

Examples
  python scripts/precision_tolerance.py --dry-run
  nohup python scripts/precision_tolerance.py --masks thick > results/rq4/stdout.log 2>&1 &
  python scripts/precision_tolerance.py --summarize
"""
import argparse
import csv
import json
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

from src import allocators as A
from src.constants import JUMP_POINTS
from src.dataset import RePaintInpaintingDataset

METRIC_KEYS = ["lpips", "lpips_masked", "psnr_masked", "ssim", "masked_mse", "edge_band_mse"]
FIELDS = ["mask_type", "seed", "config", "cond", "scope", "dtype", "alloc", "nfe", "name",
          *METRIC_KEYS, "sec_per_image", "batch_size", "peak_vram_gb", "timestamp"]
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def image_seed(run_seed: int, name: str) -> int:
    return int(run_seed) * 100_000 + int(name)


def fmt_hours(sec: float) -> str:
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min"


def build_configs(rounds: int, dtypes, include_global: bool):
    """List of dicts: id, cond, scope, dtype, alloc (tuple), prec ({s: dtype name})."""
    cfgs = [{"id": "R0_ref_fp32", "cond": "R0", "scope": "ref", "dtype": "fp32",
             "alloc": A.no_resample(), "prec": {}}]
    for s in JUMP_POINTS:
        cfgs.append({"id": f"n{rounds}_s{s:02d}_ref_fp32", "cond": f"n{rounds}", "scope": f"s{s:02d}",
                     "dtype": "fp32", "alloc": A.single_point(s, rounds), "prec": {}})
    if include_global:
        cfgs.append({"id": "uniform9_ref_fp32", "cond": "uniform9", "scope": "ref", "dtype": "fp32",
                     "alloc": A.uniform(9), "prec": {}})
    for dt in dtypes:
        for s in JUMP_POINTS:
            cfgs.append({"id": f"R0_s{s:02d}_{dt}", "cond": "R0", "scope": f"s{s:02d}", "dtype": dt,
                         "alloc": A.no_resample(), "prec": {s: dt}})
            cfgs.append({"id": f"n{rounds}_s{s:02d}_{dt}", "cond": f"n{rounds}", "scope": f"s{s:02d}",
                         "dtype": dt, "alloc": A.single_point(s, rounds), "prec": {s: dt}})
        if include_global:
            every = {s: dt for s in JUMP_POINTS}
            cfgs.append({"id": f"R0_all_{dt}", "cond": "R0", "scope": "all", "dtype": dt,
                         "alloc": A.no_resample(), "prec": every})
            cfgs.append({"id": f"uniform9_all_{dt}", "cond": "uniform9", "scope": "all", "dtype": dt,
                         "alloc": A.uniform(9), "prec": every})
    return cfgs


def load_done(csv_path: Path):
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["mask_type"], int(r["seed"]), r["config"], r["name"]))
    return done


# ----------------------------------------------------------------------------- summary
def summarize(csv_path: Path, rounds: int):
    data = defaultdict(lambda: defaultdict(dict))  # mask -> config -> (seed, name) -> row
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            data[r["mask_type"]][r["config"]][(r["seed"], r["name"])] = r

    def drop(lo, ref, metric):
        """Per-image (low - FP32) for metrics where lower is better; returns {image: value}."""
        keys = set(lo) & set(ref)
        per = defaultdict(list)
        for k in keys:
            per[k[1]].append(float(lo[k][metric]) - float(ref[k][metric]))
        return {n: float(np.mean(v)) for n, v in per.items()}

    def ms(vals):
        v = np.asarray(list(vals), float)
        return (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 1 else (float("nan"),) * 2

    for mask, cfgs in data.items():
        dts = sorted({c.rsplit("_", 1)[1] for c in cfgs if not c.endswith("fp32")})
        print(f"\n{'=' * 96}\nMask: {mask}")
        for dt in dts:
            for metric, scale in (("lpips", 1000), ("masked_mse", 1000)):
                print(f"\n  {dt}: quality drop in {metric} x1e3 when interval s runs in {dt} "
                      f"(positive = worse); RQ4 = drop(R0) - drop(n{rounds})")
                print(f"     s | {'drop R0':>15s} | {'drop n' + str(rounds):>15s} | {'RQ4 (R0 - n)':>18s}")
                for s in reversed(JUMP_POINTS):
                    r0 = drop(cfgs.get(f"R0_s{s:02d}_{dt}", {}), cfgs.get("R0_ref_fp32", {}), metric)
                    rn = drop(cfgs.get(f"n{rounds}_s{s:02d}_{dt}", {}),
                              cfgs.get(f"n{rounds}_s{s:02d}_ref_fp32", {}), metric)
                    if not r0 or not rn:
                        print(f"    {s:2d} | {'-':>15s} | {'-':>15s} | {'-':>18s}")
                        continue
                    common = set(r0) & set(rn)
                    a, b, d = ms(r0.values()), ms(rn.values()), ms(r0[n] - rn[n] for n in common)
                    z = abs(d[0] / d[1]) if d[1] else 0
                    print(f"    {s:2d} | {a[0] * scale:+7.3f}+-{a[1] * scale:5.3f} | "
                          f"{b[0] * scale:+7.3f}+-{b[1] * scale:5.3f} | {d[0] * scale:+7.3f}+-{d[1] * scale:5.3f} ({z:.1f} SE)")
            print(f"\n  {dt}: every interval in {dt} (end to end)")
            for cond, ref in (("R0", "R0_ref_fp32"), ("uniform9", "uniform9_ref_fp32")):
                lo_id = f"{cond}_all_{dt}"
                if lo_id in cfgs and ref in cfgs:
                    dl = ms(drop(cfgs[lo_id], cfgs[ref], "lpips").values())
                    t_lo = np.mean([float(r["sec_per_image"]) for r in cfgs[lo_id].values()])
                    t_ref = np.mean([float(r["sec_per_image"]) for r in cfgs[ref].values()])
                    v_lo = max(float(r["peak_vram_gb"]) for r in cfgs[lo_id].values())
                    v_ref = max(float(r["peak_vram_gb"]) for r in cfgs[ref].values())
                    print(f"    {cond:9s}: LPIPS drop {dl[0] * 1000:+.3f}+-{dl[1] * 1000:.3f} e-3 | "
                          f"time/image {t_ref:.2f}s -> {t_lo:.2f}s ({t_ref / t_lo:.2f}x) | "
                          f"peak VRAM {v_ref:.2f} -> {v_lo:.2f} GB (batch)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", nargs="+", default=["thick"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--dtypes", nargs="+", default=["fp16"], choices=list(DTYPES))
    p.add_argument("--rounds", type=int, default=4, help="rounds at s in the resampled condition")
    p.add_argument("--no-global", action="store_true", help="skip the every-interval runs")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--ms-per-nfe", type=float, default=128.0)
    p.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "rq4")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", action="store_true", help="print the RQ4 tables and exit")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "rq4.csv"
    if args.summarize:
        summarize(csv_path, args.rounds)
        return
    log_f = open(args.out / "log.txt", "a", buffering=1)

    def log(msg):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")

    cfgs = build_configs(args.rounds, args.dtypes, not args.no_global)
    datasets = {m: RePaintInpaintingDataset(mask_type=m, split=args.split, max_samples=args.max_samples)
                for m in args.masks}
    names = {m: [ds.pairs[i][0].stem for i in range(len(ds))] for m, ds in datasets.items()}
    done = load_done(csv_path)
    plan = []
    for seed in args.seeds:
        for mask in args.masks:
            for c in cfgs:
                todo = [i for i, n in enumerate(names[mask]) if (mask, seed, c["id"], n) not in done]
                if todo:
                    plan.append((seed, mask, c, todo))
    total_nfe = sum(A.nfe(c["alloc"]) * len(t) for *_, c, t in plan)
    total_imgs = sum(len(t) for *_, t in plan)
    log(f"RQ4 on {args.split}: {len(cfgs)} configs x {len(args.masks)} masks x {len(args.seeds)} seeds; "
        f"pending {total_imgs} image-runs, {total_nfe:,} NFE ~ {fmt_hours(total_nfe * args.ms_per_nfe / 1000)} "
        f"at {args.ms_per_nfe:.0f} ms/NFE (low-precision steps run faster)")
    if args.dry_run or not plan:
        if not plan:
            log("Nothing to do. Summarize with --summarize.")
        return

    from src.metrics import InpaintingMetrics
    from src.sampler import RePaintSampler, load_model_and_diffusion

    assert torch.cuda.is_available(), "CUDA is not available"
    (args.out / f"config_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps({
        "argv": sys.argv, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "configs": [{**c, "alloc": A.to_str(c["alloc"])} for c in cfgs]}, indent=2, default=str))
    model, diffusion = load_model_and_diffusion(device="cuda")
    sampler = RePaintSampler(model, diffusion, device="cuda")
    evaluator = InpaintingMetrics(device="cuda", seam_width=8)
    log("Model loaded.")

    new_file = not csv_path.exists()
    f_csv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    t0 = time.perf_counter()
    done_nfe = done_imgs = n_errors = 0
    batch_size, stop = args.batch_size, False
    try:
        for seed, mask, c, todo in plan:
            if stop:
                break
            ds = datasets[mask]
            prec = {s: DTYPES[d] for s, d in c["prec"].items()}
            log(f"seed {seed} | {mask} | {c['id']} [{A.to_str(c['alloc'])}] | {len(todo)} images")
            queue = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
            while queue and not stop:
                idxs = queue.pop(0)
                try:
                    items = [ds[i] for i in idxs]
                    gt = torch.stack([it["gt"] for it in items])
                    mk = torch.stack([it["mask"] for it in items])
                    seeds = [image_seed(seed, it["name"]) for it in items]
                    res = sampler.sample(gt, mk, allocation=c["alloc"], seed=seeds,
                                         interval_precision_map=prec or None)
                    metrics = evaluator.evaluate_batch(res["sample"], gt, mk)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if len(idxs) == 1:
                        n_errors += 1
                        log(f"[ERROR] OOM at batch size 1; skipping {idxs}")
                        continue
                    batch_size = max(1, len(idxs) // 2)
                    log(f"[WARN] Out of memory; batch size -> {batch_size}")
                    queue = [idxs[:batch_size], idxs[batch_size:]] + queue
                    continue
                except Exception:
                    n_errors += 1
                    log(f"[ERROR] {c['id']} / {mask} / seed {seed} / {idxs} failed; skipping:\n" + traceback.format_exc())
                    continue
                stamp = datetime.now().isoformat(timespec="seconds")
                for b, it in enumerate(items):
                    row = {"mask_type": mask, "seed": seed, "config": c["id"], "cond": c["cond"],
                           "scope": c["scope"], "dtype": c["dtype"], "alloc": A.to_str(c["alloc"]),
                           "nfe": res["nfe"], "name": it["name"],
                           "sec_per_image": f"{res['wall_time_sec'] / len(items):.3f}",
                           "batch_size": len(items), "peak_vram_gb": f"{res['peak_vram_gb']:.2f}",
                           "timestamp": stamp}
                    row.update({k: f"{float(metrics[k][b]):.6f}" for k in METRIC_KEYS})
                    writer.writerow(row)
                f_csv.flush()
                os.fsync(f_csv.fileno())
                done_imgs += len(items)
                done_nfe += res["nfe"] * len(items)
                elapsed = time.perf_counter() - t0
                eta = (total_nfe - done_nfe) * elapsed / done_nfe
                log(f"    {done_imgs}/{total_imgs} | batch LPIPS {float(np.mean(metrics['lpips'])):.4f} | "
                    f"elapsed {fmt_hours(elapsed)} | ETA {fmt_hours(eta)}")
                if args.max_hours is not None and elapsed > args.max_hours * 3600:
                    log(f"Time limit of {args.max_hours} h reached; stopping cleanly. Rerun to resume.")
                    stop = True
    except KeyboardInterrupt:
        log("Interrupted; everything up to the last finished batch is saved. Rerun to resume.")
    finally:
        f_csv.close()
    log(f"Session done: {done_imgs} image-runs in {fmt_hours(time.perf_counter() - t0)}, {n_errors} errors. "
        f"Summarize with: python scripts/precision_tolerance.py --summarize")


if __name__ == "__main__":
    main()