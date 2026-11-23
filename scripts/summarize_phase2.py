#!/usr/bin/env python3
"""
Summarize results/phase2/phase2.csv (works on partial results).

Per mask type:
  1. Every config: mean +- SEM of the main metrics. Each image is first averaged over the seeds
     it has, then SEM is taken over images (images are the independent units).
     'seed sd' = spread of the per-seed means (sampling noise between seeds).
  2. Paired comparison at each budget R: every rule vs uniform at the same R
     (positive = rule better), plus every config vs plain R=0.
  3. Optional --fid: FID and KID of each config vs the test ground truth, per seed
     (mean +- sd over seeds). Needs `pip install torch-fidelity` and the saved images.
Writes results/phase2/phase2_summary.csv.

Usage: python scripts/summarize_phase2.py [--csv results/phase2/phase2.csv] [--fid]
"""
import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# (metric, scale for display, higher_is_better)
METRICS = [("lpips", 1000, False), ("lpips_masked", 1000, False), ("edge_band_mse", 100, False),
           ("psnr_masked", 1, True), ("ssim", 1, True)]
RULE_ORDER = ["none", "ddnm", "uniform", "late_start", "proportional", "exact", "theory"]


def config_sort_key(cid: str, cfg: dict):
    rule = cfg["rule"]
    return (int(cfg["R"]), RULE_ORDER.index(rule) if rule in RULE_ORDER else 99, cid)


def per_image_means(rows_by_key, metric):
    """{name: mean over seeds}, {seed: mean over images}."""
    by_img, by_seed = defaultdict(list), defaultdict(list)
    for (seed, name), r in rows_by_key.items():
        v = float(r[metric])
        by_img[name].append(v)
        by_seed[seed].append(v)
    return ({n: float(np.mean(v)) for n, v in by_img.items()},
            {s: float(np.mean(v)) for s, v in by_seed.items()})


def mean_sem(values):
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")


def paired(a_rows, b_rows, metric, higher_better):
    """Gain of b over a, paired per (seed, image), averaged per image over seeds; SEM over images."""
    keys = set(a_rows) & set(b_rows)
    per_img = defaultdict(list)
    for k in keys:
        d = float(b_rows[k][metric]) - float(a_rows[k][metric])
        per_img[k[1]].append(d if higher_better else -d)
    m, se = mean_sem(np.mean(v) for v in per_img.values())
    return m, se, len(per_img)


def compute_fid(out_dir: Path, mask: str, cid: str, seeds, gt_dir: Path):
    from src.metrics import compute_fid_kid
    vals = []
    for seed in seeds:
        pred = out_dir / "images" / mask / f"seed{seed}" / cid
        if pred.exists() and len(list(pred.glob("*.png"))) >= 2:
            vals.append(compute_fid_kid(pred, gt_dir))
    if not vals:
        return None
    return {k: (float(np.mean([v[k] for v in vals])), float(np.std([v[k] for v in vals]))) for k in vals[0]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=ROOT_DIR / "results" / "phase2" / "phase2.csv")
    p.add_argument("--fid", action="store_true", help="also compute FID/KID per config (slower)")
    args = p.parse_args(argv)
    if not args.csv.exists():
        sys.exit(f"No results at {args.csv}")
    out_dir = args.csv.parent

    data = defaultdict(lambda: defaultdict(dict))   # mask -> config -> (seed, name) -> row
    cfg_info = defaultdict(dict)
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            data[r["mask_type"]][r["config"]][(r["seed"], r["name"])] = r
            cfg_info[r["mask_type"]][r["config"]] = {"rule": r["rule"], "R": int(r["R"]),
                                                      "alloc": r["alloc"], "nfe": int(r["nfe"])}

    gt_dir = None
    if args.fid:
        gt_dir = out_dir / "gt_test"
        if not gt_dir.exists():   # the 100 test faces, as the FID reference set
            from src.dataset import RePaintInpaintingDataset
            ds = RePaintInpaintingDataset(mask_type=next(iter(data)), split="test")
            gt_dir.mkdir(parents=True)
            for face, _ in ds.pairs:
                shutil.copy(face, gt_dir / face.name)

    summary_rows = []
    for mask in data:
        cfgs = sorted(cfg_info[mask], key=lambda c: config_sort_key(c, cfg_info[mask][c]))
        print(f"\n{'=' * 100}\nMask: {mask}")
        print(f"  {'config':22s} {'alloc':20s} {'NFE':>4s} {'seeds':>5s} {'imgs':>4s} | "
              f"{'LPIPS x1e3':>15s} {'seed sd':>7s} | {'mLPIPS x1e3':>15s} | {'seam x1e2':>13s} | "
              f"{'mPSNR':>12s} | {'SSIM':>13s}")
        for cid in cfgs:
            rows = data[mask][cid]
            info = cfg_info[mask][cid]
            seeds = sorted({k[0] for k in rows})
            cells, rec = [], {"mask_type": mask, "config": cid, **info, "seeds": len(seeds)}
            for metric, scale, _ in METRICS:
                img_means, seed_means = per_image_means(rows, metric)
                m, se = mean_sem(img_means.values())
                sd = float(np.std(list(seed_means.values()), ddof=1)) if len(seed_means) > 1 else float("nan")
                rec.update({f"{metric}_mean": m, f"{metric}_sem": se, f"{metric}_seed_sd": sd})
                if metric == "lpips":
                    cells.append(f"{m * scale:7.2f}+-{se * scale:5.2f} {sd * scale:7.2f}")
                elif metric in ("psnr_masked",):
                    cells.append(f"{m:6.2f}+-{se:4.2f}")
                elif metric == "ssim":
                    cells.append(f"{m:.4f}+-{se:.4f}")
                else:
                    cells.append(f"{m * scale:7.2f}+-{se * scale:5.2f}" if metric == "lpips_masked"
                                 else f"{m * scale:6.2f}+-{se * scale:4.2f}")
            n_imgs = len({k[1] for k in rows})
            print(f"  {cid:22s} {info['alloc']:20s} {info['nfe']:4d} {len(seeds):5d} {n_imgs:4d} | " + " | ".join(cells))
            summary_rows.append(rec)

        # paired comparisons
        print("\n  Paired LPIPS gain x1e3 (mean +- SEM over images; positive = better):")
        none = data[mask].get("none")
        for R in sorted({cfg_info[mask][c]["R"] for c in cfgs if cfg_info[mask][c]["R"] > 0}):
            uni = next((c for c in cfgs if cfg_info[mask][c]["rule"] == "uniform" and cfg_info[mask][c]["R"] == R), None)
            for cid in [c for c in cfgs if cfg_info[mask][c]["R"] == R]:
                parts = []
                if uni and cid != uni:
                    m, se, n = paired(data[mask][uni], data[mask][cid], "lpips", False)
                    parts.append(f"vs uniform {m * 1000:+6.2f}+-{se * 1000:4.2f} ({abs(m / se) if se else 0:.1f} SE)")
                    ms, ses, _ = paired(data[mask][uni], data[mask][cid], "lpips_masked", False)
                    parts.append(f"masked {ms * 1000:+6.2f}+-{ses * 1000:4.2f}")
                if none:
                    m, se, n = paired(none, data[mask][cid], "lpips", False)
                    parts.append(f"vs R=0 {m * 1000:+6.2f}+-{se * 1000:4.2f}")
                print(f"    R={R:2d} {cid:22s} " + " | ".join(parts))
        if none and "ddnm" in data[mask]:
            m, se, n = paired(none, data[mask]["ddnm"], "lpips", False)
            print(f"    DDNM vs R=0 (both 50 NFE): {m * 1000:+6.2f}+-{se * 1000:4.2f}")

        if args.fid:
            print("\n  FID / KID x1e3 vs test ground truth (mean +- sd over seeds; 100 images each, so "
                  "FID is biased upward: compare configs, not absolute values):")
            for cid in cfgs:
                seeds = sorted({k[0] for k in data[mask][cid]})
                res = compute_fid(out_dir, mask, cid, seeds, gt_dir)
                if res:
                    print(f"    {cid:22s} FID {res['fid'][0]:7.2f} +- {res['fid'][1]:5.2f} | "
                          f"KID {res['kid_mean'][0] * 1000:6.2f} +- {res['kid_mean'][1] * 1000:5.2f}")
                    rec = next(r for r in summary_rows if r["mask_type"] == mask and r["config"] == cid)
                    rec.update({"fid_mean": res["fid"][0], "fid_seed_sd": res["fid"][1],
                                "kid_mean": res["kid_mean"][0], "kid_seed_sd": res["kid_mean"][1]})

    if summary_rows:
        fields = sorted({k for r in summary_rows for k in r},
                        key=lambda k: (k not in ("mask_type", "config", "rule", "R", "alloc", "nfe", "seeds"), k))
        with open(out_dir / "phase2_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nWrote {out_dir / 'phase2_summary.csv'}")


if __name__ == "__main__":
    main()