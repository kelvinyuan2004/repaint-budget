#!/usr/bin/env python3
"""
RQ4b: true low-precision weights vs FP32: FP16 (guided-diffusion's convert_to_fp16 path) and
BF16 (the same conversion with bfloat16).

The autocast run (precision_tolerance.py) showed FP16 costs no quality and gives ~1.37x speed,
but peak VRAM went UP, because autocast keeps FP32 weights and adds FP16 copies. Here the model
itself is converted, which is what actually saves memory.

Two parts:
  quality  end to end, FP32 weights vs FP16 weights, for R=0 / uniform R=9 / uniform R=36 on the
           val split; paired per image (same seeds). Resumable CSV.
  bench    U-Net throughput and peak VRAM at several batch sizes (random inputs, fixed number of
           calls), plus the largest batch that fits. Quick; rerun freely.
Each precision loads its own model, one at a time, so memory numbers are not mixed.

Examples
  nohup python scripts/half_precision.py > results/rq4_half/stdout.log 2>&1 &
  python scripts/half_precision.py --summarize
"""
import argparse
import csv
import gc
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
from src.dataset import RePaintInpaintingDataset

METRIC_KEYS = ["lpips", "lpips_masked", "psnr_masked", "ssim", "masked_mse", "edge_band_mse"]
QFIELDS = ["mask_type", "seed", "precision", "alloc_name", "alloc", "nfe", "name", *METRIC_KEYS,
           "sec_per_image", "batch_size", "peak_vram_gb", "timestamp"]
BFIELDS = ["precision", "batch_size", "status", "ms_per_call", "ms_per_image", "peak_vram_gb",
           "weights_vram_gb", "timestamp"]
ALLOCS = {"R0": A.no_resample(), "uniform9": A.uniform(9), "uniform36": A.uniform(36)}
PRECISIONS = ("fp32", "fp16w", "bf16w")


def image_seed(run_seed: int, name: str) -> int:
    return int(run_seed) * 100_000 + int(name)


def fmt_hours(sec: float) -> str:
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min"


def free_model():
    """Release cached GPU memory after the caller has dropped its references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- summary
def summarize(out: Path):
    q_path, b_path = out / "quality.csv", out / "bench.csv"
    if q_path.exists():
        data = defaultdict(lambda: defaultdict(dict))  # (mask, alloc) -> precision -> (seed, name) -> row
        with open(q_path, newline="") as f:
            for r in csv.DictReader(f):
                data[(r["mask_type"], r["alloc_name"])][r["precision"]][(r["seed"], r["name"])] = r
        print("=== Quality: low-precision weights vs FP32 (paired per image; drop > 0 = worse) ===")
        print(f"  {'mask':8s} {'alloc':10s} {'low':6s} {'imgs':>4s} | {'LPIPS fp32 x1e3':>15s} | {'LPIPS drop x1e3':>17s} | "
              f"{'mMSE drop x1e3':>16s} | {'s/img fp32 -> low':>19s} | {'peak VRAM (batch)':>17s}")
        for (mask, alloc), by_p in sorted(data.items()):
            a = by_p.get("fp32", {})
            for low in PRECISIONS[1:]:
                b = by_p.get(low, {})
                keys = sorted(set(a) & set(b))
                if not keys:
                    continue
                def drop(metric):
                    d = np.array([float(b[k][metric]) - float(a[k][metric]) for k in keys])
                    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                lp, lse = drop("lpips")
                mm, mse = drop("masked_mse")
                base = np.mean([float(a[k]["lpips"]) for k in keys])
                ta = np.mean([float(a[k]["sec_per_image"]) for k in keys])
                tb = np.mean([float(b[k]["sec_per_image"]) for k in keys])
                va = max(float(a[k]["peak_vram_gb"]) for k in keys)
                vb = max(float(b[k]["peak_vram_gb"]) for k in keys)
                print(f"  {mask:8s} {alloc:10s} {low:6s} {len(keys):4d} | {base * 1000:15.2f} | "
                      f"{lp * 1000:+8.3f}+-{lse * 1000:6.3f} | {mm * 1000:+8.3f}+-{mse * 1000:5.3f} | "
                      f"{ta:6.2f} -> {tb:5.2f} ({ta / tb if tb else float('nan'):.2f}x) | {va:5.2f} -> {vb:5.2f} GB")
    if b_path.exists():
        rows = list(csv.DictReader(open(b_path, newline="")))
        by = {(r["precision"], int(r["batch_size"])): r for r in rows}
        print("\n=== U-Net benchmark (random inputs; per call = one NFE for the whole batch) ===")
        precs = [p for p in PRECISIONS if any(r["precision"] == p for r in rows)]
        w = {p: next((r["weights_vram_gb"] for r in rows if r["precision"] == p), "?") for p in precs}
        print("  weights in VRAM: " + " | ".join(f"{p} {w[p]} GB" for p in precs))
        print(f"  {'batch':>5s} | " + " | ".join(f"{p + ' ms/img':>13s} {'peak GB':>8s}" for p in precs)
              + " | " + " ".join(f"{'speedup ' + p:>14s}" for p in precs[1:]))
        for bs in sorted({int(r["batch_size"]) for r in rows}):
            def cell(r):
                if r is None:
                    return f"{'-':>13s} {'-':>8s}"
                if r["status"] == "spill":
                    return f"{'spill':>13s} {float(r['peak_vram_gb']):8.2f}"
                if r["status"] != "ok":
                    return f"{r['status']:>13s} {'':>8s}"
                return f"{float(r['ms_per_image']):13.1f} {float(r['peak_vram_gb']):8.2f}"
            ref = by.get(("fp32", bs))
            sps = []
            for p in precs[1:]:
                r = by.get((p, bs))
                ok = ref and r and ref["status"] == r["status"] == "ok" and float(r["ms_per_image"]) > 0
                sps.append(f"{float(ref['ms_per_image']) / float(r['ms_per_image']):.2f}x" if ok else "-")
            print(f"  {bs:5d} | " + " | ".join(cell(by.get((p, bs))) for p in precs) + " | "
                  + " ".join(f"{x:>14s}" for x in sps))


# ----------------------------------------------------------------------------- benchmark
def _is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


def run_bench(precision, model, diffusion, batches, calls, log):
    """Time `calls` U-Net calls per batch size. On Windows the NVIDIA driver may spill into system
    RAM instead of failing when VRAM is nearly full ("sysmem fallback"); such runs are ~10x slower
    and are marked 'spill' (peak above 90% of VRAM), not reported as a speed."""
    rows = []
    wrapped = diffusion._wrap_model(model)
    weights_gb = torch.cuda.memory_allocated() / 1024 ** 3
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    for bs in batches:
        stamp = datetime.now().isoformat(timespec="seconds")
        try:
            x = torch.randn(bs, 3, 256, 256, device="cuda")
            t = torch.full((bs,), 20, device="cuda", dtype=torch.long)
            with torch.no_grad():
                for _ in range(3):
                    wrapped(x, t)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(calls):
                    wrapped(x, t)
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / calls * 1000
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            status = "spill" if peak > 0.9 * total_gb else "ok"
            rows.append({"precision": precision, "batch_size": bs, "status": status, "ms_per_call": f"{ms:.2f}",
                         "ms_per_image": f"{ms / bs:.2f}", "peak_vram_gb": f"{peak:.2f}",
                         "weights_vram_gb": f"{weights_gb:.2f}", "timestamp": stamp})
            log(f"  bench {precision:5s} batch {bs:3d}: {ms / bs:7.1f} ms/img, peak {peak:.2f} GB"
                + ("  [SPILL: VRAM full, driver used system RAM; not a valid speed]" if status == "spill" else ""))
            del x, t
            if status == "spill":
                free_model()
                break
        except Exception as err:
            if not _is_oom(err):
                log(f"  bench {precision:5s} batch {bs:3d}: failed ({type(err).__name__}: {err}); skipping rest of bench")
                free_model()
                break
            rows.append({"precision": precision, "batch_size": bs, "status": "OOM", "ms_per_call": "",
                         "ms_per_image": "", "peak_vram_gb": "", "weights_vram_gb": f"{weights_gb:.2f}",
                         "timestamp": stamp})
            log(f"  bench {precision:5s} batch {bs:3d}: out of memory (largest batch that fits is below this)")
            free_model()
            break
        free_model()
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", nargs="+", default=["thick", "genhalf"])
    p.add_argument("--allocs", nargs="+", default=list(ALLOCS), choices=list(ALLOCS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--bench-batches", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--bench-calls", type=int, default=10)
    p.add_argument("--precisions", nargs="+", default=list(PRECISIONS), choices=list(PRECISIONS),
                   help="fp32 is the reference and always needed for the quality comparison")
    p.add_argument("--skip-quality", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "rq4_half")
    p.add_argument("--summarize", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
        return
    log_f = open(args.out / "log.txt", "a", buffering=1)

    def log(msg):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")

    from src.metrics import InpaintingMetrics
    from src.sampler import RePaintSampler, load_model_and_diffusion
    assert torch.cuda.is_available(), "CUDA is not available"

    q_path = args.out / "quality.csv"
    done = set()
    if q_path.exists():
        with open(q_path, newline="") as f:
            done = {(r["mask_type"], int(r["seed"]), r["precision"], r["alloc_name"], r["name"])
                    for r in csv.DictReader(f)}
    datasets = {m: RePaintInpaintingDataset(mask_type=m, split=args.split, max_samples=args.max_samples)
                for m in args.masks}
    evaluator = None if args.skip_quality else InpaintingMetrics(device="cuda", seam_width=8)
    bench_rows, t0, stop = [], time.perf_counter(), False

    for precision in args.precisions:
        if stop:
            break
        model, diffusion = load_model_and_diffusion(device="cuda", use_fp16=(precision == "fp16w"),
                                                    use_bf16=(precision == "bf16w"))
        log(f"Loaded model with {precision} weights; {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB allocated")
        if not args.skip_bench:
            bench_rows += run_bench(precision, model, diffusion, args.bench_batches, args.bench_calls, log)
        if not args.skip_quality:
            sampler = RePaintSampler(model, diffusion, device="cuda")
            new_file = not q_path.exists()
            f_csv = open(q_path, "a", newline="")
            writer = csv.DictWriter(f_csv, fieldnames=QFIELDS)
            if new_file:
                writer.writeheader()
            try:
                for seed in args.seeds:
                    for mask, ds in datasets.items():
                        for alloc_name in args.allocs:
                            alloc = ALLOCS[alloc_name]
                            todo = [i for i in range(len(ds))
                                    if (mask, seed, precision, alloc_name, ds.pairs[i][0].stem) not in done]
                            if not todo or stop:
                                continue
                            log(f"quality | {precision} | {mask} | {alloc_name} | {len(todo)} images")
                            for j in range(0, len(todo), args.batch_size):
                                idxs = todo[j:j + args.batch_size]
                                try:
                                    items = [ds[i] for i in idxs]
                                    gt = torch.stack([it["gt"] for it in items])
                                    mk = torch.stack([it["mask"] for it in items])
                                    seeds = [image_seed(seed, it["name"]) for it in items]
                                    res = sampler.sample(gt, mk, allocation=alloc, seed=seeds)
                                    metrics = evaluator.evaluate_batch(res["sample"], gt, mk)
                                except Exception:
                                    log(f"[ERROR] {precision}/{mask}/{alloc_name}/{idxs}:\n" + traceback.format_exc())
                                    continue
                                stamp = datetime.now().isoformat(timespec="seconds")
                                for b, it in enumerate(items):
                                    row = {"mask_type": mask, "seed": seed, "precision": precision,
                                           "alloc_name": alloc_name, "alloc": A.to_str(alloc), "nfe": res["nfe"],
                                           "name": it["name"], "sec_per_image": f"{res['wall_time_sec'] / len(items):.3f}",
                                           "batch_size": len(items), "peak_vram_gb": f"{res['peak_vram_gb']:.2f}",
                                           "timestamp": stamp}
                                    row.update({k: f"{float(metrics[k][b]):.6f}" for k in METRIC_KEYS})
                                    writer.writerow(row)
                                f_csv.flush()
                                os.fsync(f_csv.fileno())
                                if args.max_hours is not None and time.perf_counter() - t0 > args.max_hours * 3600:
                                    log("Time limit reached; stopping cleanly. Rerun to resume.")
                                    stop = True
                                    break
            except KeyboardInterrupt:
                log("Interrupted; finished batches are saved. Rerun to resume.")
                stop = True
            finally:
                f_csv.close()
            del sampler
        del model, diffusion
        free_model()

    if bench_rows:
        with open(args.out / "bench.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BFIELDS)
            w.writeheader()
            w.writerows(bench_rows)
    log(f"Session done in {fmt_hours(time.perf_counter() - t0)}. Summarize with: python scripts/half_precision.py --summarize")


if __name__ == "__main__":
    main()