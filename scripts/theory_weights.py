#!/usr/bin/env python3
"""
Mask-aware weights for the Section 5 model (rule e), plus the RQ3 comparison.

For every mask type:
  1. Run plain R=0 RePaint on the 50 val images (same per-image seeds as the profile, so these are
     the same fills as the profile's R=0 runs) and take the fill error x_hat - x0.
  2. Weights w_k = mean |DCT(error)_k|^2: how much each component is wrong in the R=0 fill.
  3. Predicted gain G_s(n) = sum_k w_k kappa_s(v_k) (1 - rho_s(v_k)^n) / sum_k w_k, with v_k the
     val-face DCT variance spectrum. Saved for compare_allocations.py's 'theory' rule.
  4. RQ3: compare predicted with measured profile gains (val). Units differ, so we report
     (a) Spearman rank order of the jump points at a fixed n and (b) curve shape after fitting
     one scale factor (R^2 of measured ~ c * predicted over all (s, n) cells). Primary target:
     masked-MSE gains; LPIPS secondary. Equal weighting is kept as a sensitivity result.
     The model cannot predict negative gains; cells where rounds hurt are counted as a limitation.
  5. Sanity check: the R=0 fills must reproduce the profile's 'none' rows (same per-image seeds),
     compared on per-image masked MSE. Bit-exact needs the same batch size as the profile (4).
Weights come from R=0 fills and images only, never from measured gains, so rule (e) stays a
prediction. ~50 NFE x 50 images per mask (~5 min per mask on an RTX 4070).

Usage: python scripts/theory_weights.py [--masks thick thin genhalf ex64]
Outputs: results/theory/{variances.npy, weights_<mask>.npy, predicted_<mask>.csv, rq3.txt}
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from src import allocators as A
from src import theory as T
from src.constants import JUMP_POINTS

NS_SHOWN = (1, 2, 4, 8)


def rank(x):
    """Ranks for Spearman correlation (average ranks for ties)."""
    x = np.asarray(x, dtype=np.float64)
    order = x.argsort()
    r = np.empty_like(x)
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        idx = x == v
        r[idx] = r[idx].mean()
    return r


def profile_none_masked_mse(csv_path: Path, mask: str):
    """{name: masked_mse} of the profile's seed-0 R=0 rows for one mask."""
    import csv
    ref_key = A.to_str(A.no_resample())
    out = {}
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                if r["mask_type"] == mask and r["alloc"] == ref_key and r["seed"] == "0":
                    out[r["name"]] = float(r["masked_mse"])
    return out


def scale_fit(pred, meas):
    """Best single scale c for meas ~ c * pred; returns (c, R^2)."""
    pred, meas = np.asarray(pred, float), np.asarray(meas, float)
    if pred @ pred == 0:
        return float("nan"), float("nan")
    c = float(pred @ meas / (pred @ pred))
    ss_res = float(((meas - c * pred) ** 2).sum())
    ss_tot = float(((meas - meas.mean()) ** 2).sum())
    return c, (1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(rank(a), rank(b))[0, 1])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--masks", nargs="+", default=["thick", "thin", "genhalf", "ex64"])
    p.add_argument("--profile-csv", type=Path, default=ROOT_DIR / "results" / "jump_profile" / "jump_profile.csv")
    p.add_argument("--out", type=Path, default=ROOT_DIR / "results" / "theory")
    p.add_argument("--batch-size", type=int, default=4,
                   help="use the profile's batch size (4) for a bit-exact reproduction check")
    p.add_argument("--max-rounds", type=int, default=36)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = []

    def say(msg=""):
        print(msg, flush=True)
        report.append(msg)

    var_path = args.out / "variances.npy"
    if var_path.exists():
        variances = np.load(var_path)
    else:
        variances = T.dct_variance_spectrum(T.load_val_faces())
        np.save(var_path, variances)
    say(f"Val-face spectrum: {variances.size} components, variance {variances.min():.2e} .. {variances.max():.2e}")

    sampler = None
    for mask in args.masks:
        w_path = args.out / f"weights_{mask}.npy"
        if w_path.exists():
            weights = np.load(w_path)
            say(f"\n{'=' * 80}\nMask: {mask} (weights loaded from {w_path.name})")
        else:
            import torch
            from src.dataset import RePaintInpaintingDataset
            from src.sampler import RePaintSampler, load_model_and_diffusion
            if sampler is None:
                model, diffusion = load_model_and_diffusion(device="cuda")
                sampler = RePaintSampler(model, diffusion, device="cuda")
            ds = RePaintInpaintingDataset(mask_type=mask, split="val")
            errs, missing, names = [], [], []
            for i in range(0, len(ds), args.batch_size):
                items = [ds[j] for j in range(i, min(i + args.batch_size, len(ds)))]
                gt = torch.stack([it["gt"] for it in items])
                mk = torch.stack([it["mask"] for it in items])
                seeds = [int(it["name"]) for it in items]           # = profile's seed-0 image seeds
                res = sampler.sample(gt, mk, allocation=A.no_resample(), seed=seeds)
                errs.append((res["sample"].cpu() - gt).numpy())
                missing.append((1.0 - mk).numpy())
                names += [it["name"] for it in items]
                print(f"  {mask}: {i + len(items)}/{len(ds)} R=0 fills", flush=True)
            err, miss = np.concatenate(errs), np.concatenate(missing)
            weights = T.error_weights(err)
            np.save(w_path, weights)
            say(f"\n{'=' * 80}\nMask: {mask} (weights computed from {len(ds)} R=0 val fills)")
            # sanity check vs the profile's R=0 ('none') rows, on per-image masked MSE ([-1, 1] scale)
            mine = (err ** 2 * miss).sum(axis=(1, 2, 3)) / np.maximum(miss.sum(axis=(1, 2, 3)) * 3, 1)
            ref = profile_none_masked_mse(args.profile_csv, mask)
            common = [i for i, n in enumerate(names) if n in ref]
            if common:
                d = np.array([abs(mine[i] - ref[names[i]]) for i in common])
                say(f"  Sanity: R=0 rerun vs profile 'none' rows ({len(common)} images): max |diff| in masked MSE "
                    f"{d.max():.2e}, {int((d < 1e-6).sum())}/{len(common)} match to 1e-6 "
                    f"({'reproduced' if d.max() < 1e-3 else 'MISMATCH: check seeds/code version'})")

        # where the error sits: share of error energy by component variance
        bins = [0, 1e-3, 1e-2, 1e-1, 1, 10, 100, np.inf]
        shares = [weights[(variances >= lo) & (variances < hi)].sum() / weights.sum()
                  for lo, hi in zip(bins[:-1], bins[1:])]
        say("  R=0 error energy by component variance v (fine -> coarse): " +
            ", ".join(f"[{lo:g},{hi:g}): {sh * 100:.0f}%" for lo, hi, sh in zip(bins[:-1], bins[1:], shares)))

        tables = {"mask-aware": T.predicted_gain_table(variances, args.max_rounds, weights=weights),
                  "equal": T.predicted_gain_table(variances, args.max_rounds)}
        aware = tables["mask-aware"]
        with open(args.out / f"predicted_{mask}.csv", "w") as f:
            f.write("s," + ",".join(f"n{n}" for n in range(args.max_rounds + 1)) + "\n")
            for s in JUMP_POINTS:
                f.write(f"{s}," + ",".join(f"{g:.6g}" for g in aware[s]) + "\n")
        say("  Predicted G_s(n), mask-aware (fraction of R=0 error energy repaired):")
        say("     s | " + " | ".join(f"n={n:<6d}" for n in NS_SHOWN))
        for s in reversed(JUMP_POINTS):
            say(f"    {s:2d} | " + " | ".join(f"{aware[s][n]:.5f}" for n in NS_SHOWN))
        for R in (9, 36):
            say(f"  Rule (e) R={R:2d}: {A.to_str(A.optimal_dp(aware, R))}  "
                f"(equal weights would give {A.to_str(A.optimal_dp(tables['equal'], R))})")

        # RQ3: predicted vs measured (masked MSE primary, LPIPS secondary)
        from compare_allocations import measured_val_gains
        for metric, label in (("masked_mse", "masked-MSE gains (primary)"), ("lpips", "LPIPS gains (secondary)")):
            try:
                measured = measured_val_gains(args.profile_csv, mask, metric)
            except Exception as e:
                say(f"  RQ3 skipped for {metric} ({e})")
                continue
            cells = [(s, n) for s in JUMP_POINTS for n in sorted(measured[s])]
            meas = [measured[s][n] for s, n in cells]
            n_ref = 4 if all(4 in measured[s] for s in JUMP_POINTS) else max(min(measured[s]) for s in JUMP_POINTS)
            say(f"  RQ3 vs measured {label}:")
            for name, tab in tables.items():
                _, ps = corr([tab[s][n_ref] for s in JUMP_POINTS], [measured[s][n_ref] for s in JUMP_POINTS])
                c, r2 = scale_fit([tab[s][n] for s, n in cells], meas)
                peak_pred = max(JUMP_POINTS, key=lambda s: tab[s][n_ref])
                peak_meas = max(JUMP_POINTS, key=lambda s: measured[s][n_ref])
                say(f"    {name:10s}: jump-point rank order at n={n_ref} Spearman {ps:+.2f} | "
                    f"shape after one scale factor R^2 {r2:+.2f} (over {len(cells)} cells) | "
                    f"best s predicted {peak_pred}, measured {peak_meas}")
            neg = [(s, n) for s, n in cells if measured[s][n] < 0]
            say(f"    Limitation: {len(neg)}/{len(cells)} measured cells are negative (rounds hurt); "
                f"the model only predicts gains >= 0." + (f" e.g. {neg[:4]}" if neg else ""))

    (args.out / "rq3.txt").write_text("\n".join(report) + "\n")
    print(f"\nWrote weights and predictions to {args.out}; summary in {args.out / 'rq3.txt'}")


if __name__ == "__main__":
    main()