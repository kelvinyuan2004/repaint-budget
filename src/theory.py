# src/theory.py
"""
Gaussian model of one resampling round (report Section 5), used for RQ3 predictions
and for allocation rule (e).

For an image component with variance v (e.g. one DCT coefficient), at jump point s:
    rho_s(v)   = (v + sigma_s^2) / (v + sigma_{s+5}^2)        Eq. (5): correlation before/after a round
    kappa_s(v) = v / (v + sigma_s^2)                          share of the component the noisy known pixels carry
    phi_s(v)   = kappa_s(v) * (1 - rho_s(v))                  Eq. (6): repair score of one round
               = (sigma_{s+5}^2 - sigma_s^2) v / ((v + sigma_{s+5}^2)(v + sigma_s^2))
After n rounds the correlation is rho^n, so the predicted n-round gain is kappa * (1 - rho^n).

Everything here is NumPy only (no torch), and the schedule is recomputed exactly as
guided_diffusion does it (linear betas, space_timesteps(1000, "50")).
"""
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.constants import BASE_STEPS, DIFFUSION_STEPS, JUMP_LEN, JUMP_POINTS


# ----------------------------------------------------------------------------- schedule
def respaced_timesteps(num_timesteps: int = DIFFUSION_STEPS, count: int = BASE_STEPS) -> np.ndarray:
    """Original timesteps kept by guided_diffusion.respace.space_timesteps(num_timesteps, str(count))."""
    frac_stride = (num_timesteps - 1) / (count - 1)
    cur, taken = 0.0, []
    for _ in range(count):
        taken.append(round(cur))  # Python round, as in guided_diffusion
        cur += frac_stride
    return np.array(sorted(set(taken)), dtype=np.int64)


def respaced_alphas_cumprod(num_timesteps: int = DIFFUSION_STEPS, count: int = BASE_STEPS) -> np.ndarray:
    """alpha_bar_s for respaced states s = 0 .. count-1 (linear beta schedule)."""
    scale = 1000 / num_timesteps
    betas = np.linspace(scale * 0.0001, scale * 0.02, num_timesteps, dtype=np.float64)
    alphas_cumprod = np.cumprod(1.0 - betas)
    return alphas_cumprod[respaced_timesteps(num_timesteps, count)]


ALPHAS_CUMPROD: np.ndarray = respaced_alphas_cumprod()
SIGMAS: np.ndarray = np.sqrt((1.0 - ALPHAS_CUMPROD) / ALPHAS_CUMPROD)  # sigma_s, s = 0..49


# ----------------------------------------------------------------------------- Eq. (5), (6)
def rho(v, s: int, j: int = JUMP_LEN) -> np.ndarray:
    """Eq. (5): correlation of a component with variance v before vs after one round at s."""
    v = np.asarray(v, dtype=np.float64)
    return (v + SIGMAS[s] ** 2) / (v + SIGMAS[s + j] ** 2)


def kappa(v, s: int) -> np.ndarray:
    """Share of a component the noisy known pixels still carry at noise level sigma_s."""
    v = np.asarray(v, dtype=np.float64)
    return v / (v + SIGMAS[s] ** 2)


def phi(v, s: int, n: int = 1, j: int = JUMP_LEN) -> np.ndarray:
    """Repair score of n rounds at s: kappa * (1 - rho^n). n = 1 gives Eq. (6)."""
    return kappa(v, s) * (1.0 - rho(v, s, j) ** n)


def phi_peak_variance(s: int, j: int = JUMP_LEN) -> float:
    """Component variance where one round at s helps most: v* = sigma_s * sigma_{s+j}."""
    return float(SIGMAS[s] * SIGMAS[s + j])


# ----------------------------------------------------------------------------- image spectrum
def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix D (n x n); coefficients of a 2D image X are D @ X @ D.T."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    d = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    d[0] /= np.sqrt(2.0)
    return d


def dct_variance_spectrum(images: np.ndarray) -> np.ndarray:
    """
    Per-coefficient variance of the 2D DCT across images.
    images: (N, C, H, W) in [-1, 1] (same scale as x0 in the sampler).
    Returns a flat array of H*W variances, averaged over channels.
    White noise keeps variance sigma^2 under an orthonormal DCT, so these variances are
    directly comparable with sigma_s^2.
    """
    images = np.asarray(images, dtype=np.float64)
    if images.ndim != 4 or images.shape[0] < 2:
        raise ValueError(f"Expected (N>=2, C, H, W) images, got shape {images.shape}")
    _, _, h, w = images.shape
    dh, dw = dct_matrix(h), dct_matrix(w)
    coeffs = np.einsum("ah,nchw,bw->ncab", dh, images, dw, optimize=True)
    return coeffs.var(axis=0, ddof=1).mean(axis=0).ravel()


def load_val_faces(face_dir: Optional[Path] = None) -> np.ndarray:
    """Load the 50 validation faces (000100..000149) as (50, 3, 256, 256) in [-1, 1].
    Uses val only, so rule (e) never sees the test faces."""
    from PIL import Image

    face_dir = Path(face_dir) if face_dir else ROOT_DIR / "data" / "datasets" / "celebahq"
    paths = sorted(face_dir.glob("*.png"))[100:150]
    if len(paths) != 50:
        raise RuntimeError(f"Expected 50 val faces in {face_dir}, found {len(paths)}")
    imgs = [np.asarray(Image.open(p).convert("RGB").resize((256, 256)), dtype=np.float32) / 127.5 - 1.0
            for p in paths]
    return np.stack(imgs).transpose(0, 3, 1, 2)


# ----------------------------------------------------------------------------- predicted gains
def predicted_gain_table(
    variances: Sequence[float], max_rounds: int, jump_points: Iterable[int] = JUMP_POINTS
) -> Dict[int, np.ndarray]:
    """
    Predicted gain curves G_s(n), n = 0..max_rounds, for every jump point:
        G_s(n) = mean_k kappa_s(v_k) * (1 - rho_s(v_k)^n)
    Units are 'average fraction of a component repaired', not LPIPS, but greedy allocation
    only compares marginal gains across jump points, so a common scale is all it needs.
    """
    v = np.asarray(variances, dtype=np.float64)
    ns = np.arange(max_rounds + 1)
    table = {}
    for s in jump_points:
        k = kappa(v, s)[None, :]
        r = rho(v, s)[None, :]
        table[s] = (k * (1.0 - r ** ns[:, None])).mean(axis=1)
    return table


if __name__ == "__main__":
    print("=== Respaced schedule (compare with scripts/verify_setup.py) ===")
    print(f"{'s':>4s} | {'alpha_bar_s':>12s} | {'sigma_s':>8s} | {'v* = s_s*s_s+5':>14s} | {'max phi_s':>9s}")
    grid = np.logspace(-5, 5, 4001)
    for s in reversed(JUMP_POINTS):
        print(f"{s:4d} | {ALPHAS_CUMPROD[s]:12.6f} | {SIGMAS[s]:8.2f} | "
              f"{phi_peak_variance(s):14.4g} | {phi(grid, s).max():9.3f}")

    try:
        spec = dct_variance_spectrum(load_val_faces())
    except Exception as e:  # data not present
        print(f"\n[skip] Val-face spectrum not computed: {e}")
    else:
        print(f"\nVal-face DCT spectrum: {spec.size} coefficients, "
              f"variance range [{spec.min():.2e}, {spec.max():.2e}]")
        table = predicted_gain_table(spec, max_rounds=8)
        print("Predicted gain G_s(n) (model units):")
        print(f"{'s':>4s} | " + " | ".join(f"n={n:<5d}" for n in (1, 2, 4, 8)))
        for s in reversed(JUMP_POINTS):
            print(f"{s:4d} | " + " | ".join(f"{table[s][n]:.5f}" for n in (1, 2, 4, 8)))
