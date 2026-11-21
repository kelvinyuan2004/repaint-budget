# src/allocators.py
"""
Allocation rules for the resampling budget (report Sections 3-4).

An allocation is a tuple of 9 non-negative ints n = (n_0, n_5, ..., n_40), in JUMP_POINTS
order, exactly what RePaintSampler.sample(allocation=...) accepts. Cost: NFE = 50 + 5 * sum(n).

Rules
  Baselines      no_resample(), uniform(R), late_start(R, start_s)
  Profiling      single_point(s, n), single_point_grid(), random_allocations(...)  (additivity check)
  Phase 2        proportional(scores, R)             rule (c)
                 greedy(gain_table, R)               rule (d) with measured/fitted curves
                 theory_greedy(variances, R)         rule (e) with Section 5 curves
                 optimal_dp(gain_table, R)           exact optimum under additivity (checks greedy)
  Curve fitting  fit_gain_curve(ns, gains) -> G(n) = a * (1 - rho^n)

A gain table maps each jump point s to an array G_s(0..R) with G_s(0) = 0 (higher = better,
e.g. the LPIPS drop vs. no resampling).
"""
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.constants import BASE_STEPS, JUMP_LEN, JUMP_POINTS

Allocation = Tuple[int, ...]
GainTable = Dict[int, np.ndarray]
NUM_POINTS = len(JUMP_POINTS)


# ----------------------------------------------------------------------------- helpers
def validate(alloc: Sequence[int]) -> Allocation:
    alloc = tuple(int(n) for n in alloc)
    if len(alloc) != NUM_POINTS or any(n < 0 for n in alloc):
        raise ValueError(f"Allocation must be {NUM_POINTS} non-negative ints, got {alloc}")
    return alloc


def total_rounds(alloc: Sequence[int]) -> int:
    return int(sum(validate(alloc)))


def nfe(alloc: Sequence[int], j: int = JUMP_LEN) -> int:
    """NFE(n) = 50 + 5R, Eq. (3)."""
    return BASE_STEPS + j * total_rounds(alloc)


def to_str(alloc: Sequence[int]) -> str:
    """Compact, CSV/filename-safe key, e.g. '0-0-0-3-3-3-0-0-0' (order s = 0, 5, ..., 40)."""
    return "-".join(str(n) for n in validate(alloc))


def from_str(key: str) -> Allocation:
    return validate(int(x) for x in key.split("-"))


def as_dict(alloc: Sequence[int]) -> Dict[int, int]:
    return dict(zip(JUMP_POINTS, validate(alloc)))


def _index(s: int) -> int:
    if s not in JUMP_POINTS:
        raise ValueError(f"{s} is not a jump point {JUMP_POINTS}")
    return JUMP_POINTS.index(s)


def _spread(R: int, points: Sequence[int], extra_order: Sequence[int]) -> Allocation:
    """R rounds spread evenly over `points`; the R % len(points) leftovers go to
    points in `extra_order`, one each."""
    alloc = [0] * NUM_POINTS
    base, extra = divmod(R, len(points))
    for s in points:
        alloc[_index(s)] = base
    for s in list(extra_order)[:extra]:
        alloc[_index(s)] += 1
    return tuple(alloc)


# ----------------------------------------------------------------------------- baselines
def no_resample() -> Allocation:
    return (0,) * NUM_POINTS


def uniform(R: int) -> Allocation:
    """Uniform RePaint: R / 9 rounds at every jump point (R must be a multiple of 9)."""
    if R % NUM_POINTS:
        raise ValueError(f"Uniform needs R divisible by {NUM_POINTS}, got R={R}")
    return (R // NUM_POINTS,) * NUM_POINTS


def late_start(R: int, start_s: int) -> Allocation:
    """Late-start RePaint: no rounds above start_s; R spread evenly over jump points s <= start_s.
    Leftover rounds go to the latest (lowest-noise) points first. Tune start_s on val."""
    points = [s for s in JUMP_POINTS if s <= start_s]
    if not points or start_s not in JUMP_POINTS:
        raise ValueError(f"start_s must be a jump point, got {start_s}")
    return _spread(R, points, extra_order=sorted(points))


# ----------------------------------------------------------------------------- jump-point profile (Phase 1)
def single_point(s: int, n: int) -> Allocation:
    alloc = [0] * NUM_POINTS
    alloc[_index(s)] = int(n)
    return validate(alloc)


def single_point_grid(ns: Sequence[int] = (1, 2, 4, 8)) -> List[Tuple[str, Allocation]]:
    """No-resample reference + n rounds at a single jump point, for every point and n.
    Returns [(label, allocation)]: 1 + 9 * len(ns) runs (37 for the default)."""
    runs = [("none", no_resample())]
    for s in JUMP_POINTS:
        for n in ns:
            runs.append((f"s{s:02d}_n{n}", single_point(s, n)))
    return runs


def random_allocations(
    k: int = 20,
    values: Sequence[int] = (0, 1, 2, 4),
    probs: Optional[Sequence[float]] = (0.4, 0.3, 0.2, 0.1),
    total_range: Tuple[int, int] = (6, 24),
    min_nonzero: int = 2,
    seed: int = 0,
) -> List[Allocation]:
    """
    k distinct random allocations for the additivity check. Each point draws n from `values`
    (the n's measured in Phase 1, so sum_i G_i(n_i) needs no curve fitting). Draws with
    fewer than `min_nonzero` active points (nothing to interact) or a total outside
    `total_range` are rejected. Deterministic given `seed`.
    """
    rng = np.random.default_rng(seed)
    out: List[Allocation] = []
    seen = set()
    for _ in range(100_000):
        alloc = tuple(int(x) for x in rng.choice(values, size=NUM_POINTS, p=probs))
        if (sum(1 for n in alloc if n) >= min_nonzero
                and total_range[0] <= sum(alloc) <= total_range[1]
                and alloc not in seen):
            seen.add(alloc)
            out.append(alloc)
            if len(out) == k:
                return out
    raise RuntimeError("Could not draw enough distinct allocations; loosen the constraints.")


# ----------------------------------------------------------------------------- curve fitting
def fit_gain_curve(
    ns: Sequence[float], gains: Sequence[float], rho_grid: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Least-squares fit of G(n) = a * (1 - rho^n) (G(0) = 0 by construction).
    For each rho on a grid the best a is closed-form, so no optimizer is needed and the fit
    is deterministic. Returns {'a', 'rho', 'rmse'}. a may be negative if rounds hurt.
    """
    ns = np.asarray(ns, dtype=np.float64)
    g = np.asarray(gains, dtype=np.float64)
    if ns.shape != g.shape or ns.size < 2:
        raise ValueError("Need matching ns/gains with at least 2 points")
    rho_grid = np.linspace(0.001, 0.999, 999) if rho_grid is None else rho_grid
    basis = 1.0 - rho_grid[:, None] ** ns[None, :]               # (R, K)
    a = (basis @ g) / np.maximum((basis ** 2).sum(axis=1), 1e-12)  # (R,)
    sse = ((a[:, None] * basis - g[None, :]) ** 2).sum(axis=1)
    i = int(np.argmin(sse))
    return {"a": float(a[i]), "rho": float(rho_grid[i]), "rmse": float(np.sqrt(sse[i] / ns.size))}


def gain_table_from_fits(fits: Dict[int, Dict[str, float]], max_rounds: int) -> GainTable:
    """Turn {s: fit_gain_curve(...)} into a gain table G_s(0..max_rounds)."""
    ns = np.arange(max_rounds + 1)
    return {s: fits[s]["a"] * (1.0 - fits[s]["rho"] ** ns) for s in JUMP_POINTS}


def gain_table_from_measured(
    measured: Dict[int, Dict[int, float]], max_rounds: int
) -> GainTable:
    """
    Gain table straight from measured single-point gains {s: {n: G_s(n)}}, no curve model.
    G_s(0) = 0; between measured n the curve is linearly interpolated; beyond the largest
    measured n it stays flat (no extrapolated gains). Jump points with no measurements get 0.
    Use with optimal_dp(): measured curves need not have diminishing returns.
    """
    table = {}
    for s in JUMP_POINTS:
        pts = {0: 0.0, **{int(n): float(g) for n, g in measured.get(s, {}).items()}}
        ns = np.array(sorted(pts), dtype=np.float64)
        gs = np.array([pts[int(n)] for n in ns])
        table[s] = np.interp(np.arange(max_rounds + 1), ns, gs)  # flat beyond ns[-1]
    return table


def concavity_violations(ns: Sequence[int], gains: Sequence[float]) -> List[Tuple[int, int, float, float]]:
    """
    Check diminishing returns on measured points (G(0) = 0 added). Returns the places where
    the per-round gain goes up: [(n_from, n_to, slope_before, slope_after)], empty if concave.
    """
    pts = sorted({0: 0.0, **{int(n): float(g) for n, g in zip(ns, gains)}}.items())
    slopes = [((pts[i][0], pts[i + 1][0]), (pts[i + 1][1] - pts[i][1]) / (pts[i + 1][0] - pts[i][0]))
              for i in range(len(pts) - 1)]
    return [(slopes[i + 1][0][0], slopes[i + 1][0][1], slopes[i][1], slopes[i + 1][1])
            for i in range(len(slopes) - 1) if slopes[i + 1][1] > slopes[i][1]]


def table_value(table: GainTable, alloc: Sequence[int]) -> float:
    """Predicted total gain sum_s G_s(n_s) of an allocation under additivity."""
    return float(sum(table[s][n] for s, n in zip(JUMP_POINTS, validate(alloc))))


def _check_table(table: GainTable, R: int) -> None:
    for s in JUMP_POINTS:
        if s not in table or len(table[s]) < R + 1:
            raise ValueError(f"Gain table needs G_s(0..{R}) for every jump point; check s={s}")


# ----------------------------------------------------------------------------- Phase 2 rules
def greedy(table: GainTable, R: int) -> Allocation:
    """
    Rule (d)/(e): hand out rounds one at a time, each to the jump point whose next round
    has the largest marginal gain G_s(n+1) - G_s(n). Optimal when gains add up and have
    diminishing returns. Ties go to the earlier entry in JUMP_POINTS order (lower s).
    """
    _check_table(table, R)
    alloc = [0] * NUM_POINTS
    for _ in range(R):
        marginal = [table[s][alloc[i] + 1] - table[s][alloc[i]] for i, s in enumerate(JUMP_POINTS)]
        alloc[int(np.argmax(marginal))] += 1
    return tuple(alloc)


def optimal_dp(table: GainTable, R: int) -> Allocation:
    """Exact maximizer of sum_s G_s(n_s) subject to sum n_s = R (assumes additivity only,
    not diminishing returns). O(9 R^2). If greedy() disagrees, the curves are not concave."""
    _check_table(table, R)
    best = np.full(R + 1, -np.inf)
    best[0] = 0.0
    choice = []
    for s in JUMP_POINTS:
        g = np.asarray(table[s][: R + 1], dtype=np.float64)
        new = np.full(R + 1, -np.inf)
        arg = np.zeros(R + 1, dtype=int)
        for r in range(R + 1):
            cand = best[r - np.arange(r + 1)] + g[: r + 1]   # n_s = 0..r
            arg[r] = int(np.argmax(cand))
            new[r] = cand[arg[r]]
        best = new
        choice.append(arg)
    alloc, r = [0] * NUM_POINTS, R
    for i in reversed(range(NUM_POINTS)):
        alloc[i] = int(choice[i][r])
        r -= alloc[i]
    return tuple(alloc)


def proportional(scores: Dict[int, float], R: int) -> Allocation:
    """
    Rule (c): rounds proportional to a per-point score (e.g. the measured G_s(1)), negative
    scores treated as 0, rounded with the largest-remainder method (ties -> lower s).
    """
    w = np.array([max(float(scores[s]), 0.0) for s in JUMP_POINTS])
    if w.sum() <= 0:
        raise ValueError("All scores are <= 0; no point gains from resampling.")
    exact = R * w / w.sum()
    alloc = np.floor(exact).astype(int)
    order = sorted(range(NUM_POINTS), key=lambda i: (-(exact[i] - alloc[i]), i))
    for i in order[: R - int(alloc.sum())]:
        alloc[i] += 1
    return tuple(int(n) for n in alloc)


def theory_greedy(variances: Sequence[float], R: int) -> Allocation:
    """Rule (e): greedy with the Section 5 predicted curves for a given component spectrum
    (e.g. theory.dct_variance_spectrum(theory.load_val_faces()))."""
    from src.theory import predicted_gain_table
    return greedy(predicted_gain_table(variances, R), R)


if __name__ == "__main__":
    print("Uniform R=9 :", to_str(uniform(9)), "| NFE", nfe(uniform(9)))
    print("Uniform R=36:", to_str(uniform(36)), "| NFE", nfe(uniform(36)))
    print("Late-start R=9, start 20:", to_str(late_start(9, 20)))
    grid = single_point_grid()
    print(f"Single-point grid: {len(grid)} runs, {sum(nfe(a) for _, a in grid)} NFE per image")
    rand = random_allocations()
    print(f"Additivity set: {len(rand)} allocations, {sum(nfe(a) for a in rand)} NFE per image")

    # Report Section 4 worked example: A gains 0.010, 0.004, 0.001; B gains 0.006, 0.005, 0.004.
    ex = {s: np.zeros(4) for s in JUMP_POINTS}
    ex[20] = np.cumsum([0, 0.010, 0.004, 0.001])
    ex[30] = np.cumsum([0, 0.006, 0.005, 0.004])
    g = greedy(ex, 3)
    assert as_dict(g)[20] == 1 and as_dict(g)[30] == 2 and g == optimal_dp(ex, 3)
    print("Report example (R=3): greedy gives A:1, B:2, total gain",
          round(ex[20][1] + ex[30][2], 3))

    fit = fit_gain_curve([1, 2, 4, 8], [0.02 * (1 - 0.6 ** n) for n in (1, 2, 4, 8)])
    print(f"Curve fit recovers a=0.02, rho=0.6: a={fit['a']:.4f}, rho={fit['rho']:.3f}")