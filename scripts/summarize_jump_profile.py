#!/usr/bin/env python3
"""
Summarize the jump-point profile (results/jump_profile/jump_profile.csv) (works on partial results too).

For every mask type:
  1. Single-point gains G_s(n) = Q(0) - Q(n at s only), paired per (seed, image),
     with standard errors, for LPIPS, masked LPIPS and seam (edge-band) MSE. Positive = better.
  2. Fit G_s(n) = a_s (1 - rho_s^n) to the LPIPS gains.
  3. Greedy vs exact allocation on the fitted curves (R = 9, 18, 36): if they differ, the
     diminishing-returns assumption fails somewhere.
  4. Additivity check: measured gain of each random allocation vs sum_s G_s(n_s).
Also writes results/jump_profile/jump_gains.csv (for plotting) and additivity.csv.

Usage: python scripts/summarize_jump_profile.py [--csv results/jump_profile/jump_profile.csv] [--metric lpips]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import allocators as A
from src.constants import JUMP_POINTS

GAIN_METRICS = ["lpips", "lpips_masked", "edge_band_mse"]  # lower is better for all three
REF = A.to_str(A.no_resample())


def load(csv_path: Path):
    """data[mask][alloc][(seed, name)] = row; phases[mask][alloc] = phase."""
    data = defaultdict(lambda: defaultdict(dict))
    phases = defaultdict(dict)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            data[row["mask_type"]][row["alloc"]][(int(row["seed"]), row["name"])] = row
            phases[row["mask_type"]][row["alloc"]] = row["phase"]
    return data, phases


def paired_gain(ref: Dict, runs: Dict, metric: str) -> Tuple[float, float, int]:
    """Mean and SEM of ref - run over the (seed, image) pairs present in both."""
    keys = sorted(set(ref) & set(runs))
    if not keys:
        return float("nan"), float("nan"), 0
    d = np.array([float(ref[k][metric]) - float(runs[k][metric]) for k in keys])
    sem = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return float(d.mean()), float(sem), len(d)


def single_point_of(alloc_key: str):
    a = A.from_str(alloc_key)
    nz = [(s, n) for s, n in zip(JUMP_POINTS, a) if n]
    return nz[0] if len(nz) == 1 else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=ROOT_DIR / "results" / "jump_profile" / "jump_profile.csv")
    p.add_argument("--metric", default="lpips", choices=GAIN_METRICS,
                   help="metric used for curve fits, allocation and additivity")
    args = p.parse_args(argv)
    if not args.csv.exists():
        sys.exit(f"No results at {args.csv}")

    data, phases = load(args.csv)
    out_dir = args.csv.parent
    gain_rows, add_rows = [], []

    for mask in data:
        runs = data[mask]
        print(f"\n{'=' * 78}\nMask: {mask}")
        if REF not in runs:
            print("  No R=0 reference yet; skipping.")
            continue
        ref = runs[REF]
        print(f"  R=0 reference: {len(ref)} (seed, image) pairs, mean {args.metric} "
              f"{np.mean([float(r[args.metric]) for r in ref.values()]):.4f}")

        # 1. single-point gain tables
        singles = {k: sp for k in runs if (sp := single_point_of(k)) is not None}
        ns = sorted({n for _, n in singles.values()})
        gains: Dict[str, Dict[Tuple[int, int], Tuple[float, float, int]]] = {m: {} for m in GAIN_METRICS}
        for key, (s, n) in singles.items():
            for m in GAIN_METRICS:
                g = paired_gain(ref, runs[key], m)
                gains[m][(s, n)] = g
                gain_rows.append({"mask_type": mask, "metric": m, "s": s, "n": n,
                                  "gain_mean": g[0], "gain_sem": g[1], "pairs": g[2]})

        for m in GAIN_METRICS:
            scale = 1000 if m != "edge_band_mse" else 100
            print(f"\n  Gain in {m} x{scale} (mean +- SEM; positive = better than R=0)")
            print("     s | " + " | ".join(f"n={n:<11d}" for n in ns))
            for s in reversed(JUMP_POINTS):
                cells = []
                for n in ns:
                    mu, se, cnt = gains[m].get((s, n), (np.nan, np.nan, 0))
                    cells.append(f"{mu * scale:+6.2f}+-{se * scale:4.2f}" if cnt else f"{'-':>13s}")
                print(f"    {s:2d} | " + " | ".join(cells))

        # 2. curve fits on the chosen metric
        g = gains[args.metric]
        fits = {}
        for s in JUMP_POINTS:
            pts = [(n, g[(s, n)][0]) for n in ns if (s, n) in g and g[(s, n)][2] > 0]
            if len(pts) >= 2:
                fits[s] = A.fit_gain_curve([q[0] for q in pts], [q[1] for q in pts])
        if fits:
            print(f"\n  Fit G_s(n) = a (1 - rho^n) on {args.metric}:")
            for s in reversed(JUMP_POINTS):
                if s in fits:
                    f = fits[s]
                    print(f"    s={s:2d}: a = {f['a'] * 1000:+7.3f}e-3, rho = {f['rho']:.3f}, "
                          f"rmse = {f['rmse'] * 1000:.3f}e-3")

        # 3. greedy vs exact on fitted curves
        if len(fits) == len(JUMP_POINTS):
            print("\n  Allocations from fitted curves (order s = 0, 5, ..., 40):")
            for R in (9, 18, 36):
                table = A.gain_table_from_fits(fits, R)
                gr, dp = A.greedy(table, R), A.optimal_dp(table, R)
                total = lambda a: sum(table[s][n] for s, n in zip(JUMP_POINTS, a))
                gap = total(dp) - total(gr)  # >= 0; ties between equal-value allocations are fine
                flag = "" if gap <= 1e-9 * max(abs(total(dp)), 1e-12) else \
                    f"   <-- greedy loses {gap * 1000:.3f}e-3 vs exact: curves not concave"
                print(f"    R={R:2d}: greedy {A.to_str(gr)} | exact {A.to_str(dp)} | "
                      f"uniform-equivalent {A.to_str(A.uniform(R)) if R % 9 == 0 else '-'}{flag}")
        else:
            print(f"\n  Curve fits available for {len(fits)}/9 jump points; allocation needs all 9.")

        # 4. additivity check
        add_keys = [k for k in runs if phases[mask].get(k) == "additivity"]
        measured, predicted = [], []
        for key in sorted(add_keys):
            alloc = A.from_str(key)
            parts = [(s, n) for s, n in zip(JUMP_POINTS, alloc) if n]
            if not all((s, n) in g and g[(s, n)][2] > 0 for s, n in parts):
                continue
            mu, se, cnt = paired_gain(ref, runs[key], args.metric)
            pred = sum(g[(s, n)][0] for s, n in parts)
            measured.append(mu)
            predicted.append(pred)
            add_rows.append({"mask_type": mask, "alloc": key, "R": sum(alloc), "metric": args.metric,
                             "measured": mu, "measured_sem": se, "predicted_sum": pred, "pairs": cnt})
        if len(measured) >= 3:
            mm, pp = np.array(measured), np.array(predicted)
            r = np.corrcoef(mm, pp)[0, 1]
            slope = float(mm @ pp / (pp @ pp)) if pp @ pp > 0 else float("nan")
            print(f"\n  Additivity ({len(mm)} allocations, {args.metric}): Pearson r = {r:.3f}, "
                  f"measured ~ {slope:.2f} x predicted (1.00 = perfectly additive; "
                  f"< 1 = overlapping gains)")
        else:
            print(f"\n  Additivity: {len(measured)} complete allocations so far (need >= 3).")

    for name, rows in (("jump_gains.csv", gain_rows), ("additivity.csv", add_rows)):
        if rows:
            with open(out_dir / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"\nWrote {out_dir / name}")


if __name__ == "__main__":
    main()