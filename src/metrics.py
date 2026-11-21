# src/metrics.py
"""
Quantitative evaluation metrics for conditional diffusion inpainting.

Per image (batched, on GPU):
  - lpips          full-image LPIPS (AlexNet), the main metric
  - lpips_masked   LPIPS spatial map averaged over the missing pixels only
  - psnr_masked    PSNR over missing pixels, [0, 1] range
  - psnr_full      full-image PSNR, [0, 1] range
  - ssim           Gaussian-window SSIM (11x11, sigma 1.5), valid positions only
                   (matches skimage / torchmetrics conventions)
  - masked_mse     MSE over missing pixels, [-1, 1] range  (= 4x the [0, 1] MSE)
  - edge_band_mse  MSE over the 8-px band inside the hole next to known pixels, [-1, 1] range

Per set (from image folders): FID and KID via torch-fidelity, see `compute_fid_kid`.
With only 100 test images FID is strongly biased upward and noisy; report KID alongside it.
"""
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import lpips


def _build_gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    """Create a normalized 2D Gaussian kernel for GPU SSIM computation."""
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size // 2)
    g_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g_1d = g_1d / g_1d.sum()
    g_2d = torch.outer(g_1d, g_1d)
    return g_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size).contiguous()


class InpaintingMetrics:
    """
    Stateful GPU metric evaluator (loads AlexNet LPIPS weights once).
    All inputs `pred` and `gt` must be in [-1.0, 1.0] of shape (B, 3, H, W),
    and `mask` in {0.0, 1.0} of shape (B, 1, H, W) where 1.0 = known, 0.0 = missing.
    """

    def __init__(self, device: str = "cuda", seam_width: int = 8):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seam_width = int(seam_width)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
            # Same network, but returns the per-pixel distance map (B, 1, H, W)
            self.lpips_spatial_fn = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(self.device).eval()

        self.ssim_window = _build_gaussian_window(11, 1.5, 3).to(self.device)

    def extract_edge_band(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Extract the `seam_width`-pixel interior boundary band inside the missing region (M == 0)
        immediately adjacent to known context pixels (M == 1).
        """
        w = self.seam_width
        near_known = F.max_pool2d(mask, kernel_size=2 * w + 1, stride=1, padding=w)
        return (1.0 - mask) * near_known

    def _compute_ssim_01(self, x_01: torch.Tensor, y_01: torch.Tensor) -> torch.Tensor:
        """Per-image SSIM on [0, 1] tensors of shape (B, 3, H, W), over valid window positions."""
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        win = self.ssim_window

        mu_x = F.conv2d(x_01, win, groups=3)
        mu_y = F.conv2d(y_01, win, groups=3)
        mu_x_sq, mu_y_sq, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y

        # No clamping: clamping the variances but not the covariance breaks the
        # x == y symmetry (SSIM(x, x) < 1 whenever float error makes a variance
        # slightly negative). Unclamped, num == den exactly for identical inputs,
        # and den stays positive since c2 >> float error.
        sigma_x_sq = F.conv2d(x_01 * x_01, win, groups=3) - mu_x_sq
        sigma_y_sq = F.conv2d(y_01 * y_01, win, groups=3) - mu_y_sq
        sigma_xy = F.conv2d(x_01 * y_01, win, groups=3) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        return (num / den).mean(dim=(1, 2, 3))

    @torch.no_grad()
    def evaluate_batch(
        self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Compute per-sample metrics for a batch.
        Returns a dict mapping metric names to 1D numpy arrays of length B.
        TF32 is disabled for the duration of the call so metric convolutions
        (SSIM windows, LPIPS AlexNet) run in true FP32 and are reproducible.
        """
        prev_cudnn = torch.backends.cudnn.allow_tf32
        prev_matmul = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return self._evaluate_batch_fp32(pred, gt, mask)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul

    def _evaluate_batch_fp32(
        self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        if pred.ndim == 3:
            pred = pred.unsqueeze(0)
        if gt.ndim == 3:
            gt = gt.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)

        p = pred.to(self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        g = gt.to(self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        m = mask.to(self.device, dtype=torch.float32)

        missing = 1.0 - m  # (B, 1, H, W)
        edge_band = self.extract_edge_band(m)  # (B, 1, H, W)
        n_missing = missing.sum(dim=(1, 2, 3)).clamp(min=1.0)

        # 1. LPIPS on [-1, 1]: full image, and spatial map averaged over the hole
        lpips_vals = self.lpips_fn(p, g).view(-1)
        lpips_map = self.lpips_spatial_fn(p, g)  # (B, 1, H, W)
        lpips_masked = (lpips_map * missing).sum(dim=(1, 2, 3)) / n_missing

        # 2. Masked MSE & 8-px Edge-Band MSE on [-1, 1] (matches sampler smoke test scale)
        sq_err = (p - g) ** 2
        missing_denom = n_missing * 3.0
        masked_mse = (sq_err * missing).sum(dim=(1, 2, 3)) / missing_denom

        edge_denom = (edge_band.sum(dim=(1, 2, 3)) * 3.0).clamp(min=1.0)
        edge_band_mse = (sq_err * edge_band).sum(dim=(1, 2, 3)) / edge_denom

        # 3. PSNR (Masked & Full) and SSIM on standard [0, 1] dynamic range
        p_01 = (p + 1.0) * 0.5
        g_01 = (g + 1.0) * 0.5
        sq_err_01 = (p_01 - g_01) ** 2

        mse_01_full = sq_err_01.mean(dim=(1, 2, 3))
        mse_01_masked = (sq_err_01 * missing).sum(dim=(1, 2, 3)) / missing_denom

        psnr_full = -10.0 * torch.log10(mse_01_full.clamp(min=1e-10))
        psnr_masked = -10.0 * torch.log10(mse_01_masked.clamp(min=1e-10))
        ssim_vals = self._compute_ssim_01(p_01, g_01)

        return {
            "lpips": lpips_vals.cpu().numpy(),
            "lpips_masked": lpips_masked.cpu().numpy(),
            "psnr_masked": psnr_masked.cpu().numpy(),
            "psnr_full": psnr_full.cpu().numpy(),
            "ssim": ssim_vals.cpu().numpy(),
            "masked_mse": masked_mse.cpu().numpy(),
            "edge_band_mse": edge_band_mse.cpu().numpy(),
        }

    def evaluate_mean(
        self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor
    ) -> Dict[str, float]:
        """Convenience wrapper returning batch-averaged scalar floats."""
        batch_res = self.evaluate_batch(pred, gt, mask)
        return {k: float(np.mean(v)) for k, v in batch_res.items()}


def aggregate_over_seeds(per_seed: Sequence[Dict[str, Sequence[float]]]) -> Dict[str, Dict[str, float]]:
    """
    Combine per-image metric arrays from several seeds (same images in each).
    Returns {metric: {"mean": ..., "seed_std": ...}} where mean is over all images and seeds,
    and seed_std is the std of the per-seed dataset means (spread due to sampling noise).
    """
    if not per_seed:
        raise ValueError("per_seed is empty")
    out = {}
    for key in per_seed[0]:
        seed_means = np.array([np.mean(np.asarray(run[key], dtype=np.float64)) for run in per_seed])
        out[key] = {
            "mean": float(seed_means.mean()),
            "seed_std": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0,
        }
    return out


def compute_fid_kid(
    pred_dir: Union[str, Path], gt_dir: Union[str, Path], device: str = "cuda"
) -> Dict[str, float]:
    """
    FID and KID between two folders of PNGs (e.g. results/<run>/ and data/datasets/celebahq test faces).
    Requires `pip install torch-fidelity`. KID subset size is capped at the folder size,
    since the torch-fidelity default (1000) exceeds our 100-image test set.
    """
    try:
        import torch_fidelity
    except ImportError as e:
        raise ImportError("compute_fid_kid needs torch-fidelity: pip install torch-fidelity") from e

    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    n = min(len(list(pred_dir.glob("*.png"))), len(list(gt_dir.glob("*.png"))))
    if n < 2:
        raise ValueError(f"Need at least 2 images per folder, got {n}")
    res = torch_fidelity.calculate_metrics(
        input1=str(pred_dir),
        input2=str(gt_dir),
        cuda=torch.cuda.is_available() and device.startswith("cuda"),
        fid=True,
        kid=True,
        kid_subset_size=n,
        verbose=False,
    )
    return {
        "fid": float(res["frechet_inception_distance"]),
        "kid_mean": float(res["kernel_inception_distance_mean"]),
        "kid_std": float(res["kernel_inception_distance_std"]),
    }


if __name__ == "__main__":
    from PIL import Image
    from src.dataset import RePaintInpaintingDataset

    evaluator = InpaintingMetrics(device="cuda", seam_width=8)
    ds = RePaintInpaintingDataset(mask_type="thick", split="val", max_samples=1)
    sample = ds[0]
    gt = sample["gt"].unsqueeze(0)
    mask = sample["mask"].unsqueeze(0)

    # 1. Unit Check: Identical ground-truth reconstruction
    ident = evaluator.evaluate_mean(gt, gt, mask)
    assert ident["lpips"] < 1e-4, f"LPIPS(gt, gt) = {ident['lpips']:.3e}, expected ~0"
    assert ident["lpips_masked"] < 1e-4, f"Masked LPIPS(gt, gt) = {ident['lpips_masked']:.3e}, expected ~0"
    assert abs(ident["ssim"] - 1.0) < 1e-4, f"SSIM(gt, gt) = {ident['ssim']:.8f}, expected 1"
    assert ident["edge_band_mse"] < 1e-7, f"Seam MSE(gt, gt) = {ident['edge_band_mse']:.3e}, expected 0"
    assert ident["masked_mse"] < 1e-7, f"Masked MSE(gt, gt) = {ident['masked_mse']:.3e}, expected 0"
    print(
        f"[Unit Check 1: Exact GT] LPIPS: {ident['lpips']:.4f} | Masked LPIPS: {ident['lpips_masked']:.4f} | "
        f"SSIM: {ident['ssim']:.4f} | Seam MSE: {ident['edge_band_mse']:.6f}"
    )

    # 2. Unit Check: Seam-only corruption spikes edge_band_mse higher than masked_mse
    band = evaluator.extract_edge_band(mask.to(evaluator.device)).cpu()
    seam_corrupted = gt * (1.0 - band) + (-gt) * band
    seam_check = evaluator.evaluate_mean(seam_corrupted, gt, mask)
    assert seam_check["edge_band_mse"] > seam_check["masked_mse"]
    print(
        f"[Unit Check 2: Seam Artifact] Masked MSE: {seam_check['masked_mse']:.4f} | "
        f"8-px Seam MSE: {seam_check['edge_band_mse']:.4f} (Seam isolated!)"
    )

    # 3. Unit Check: corrupting only known pixels must not change hole-only metrics
    known_corrupted = gt * (1.0 - mask) + (-gt) * mask
    kc = evaluator.evaluate_mean(known_corrupted, gt, mask)
    assert kc["masked_mse"] < 1e-7 and kc["edge_band_mse"] < 1e-7
    print(
        f"[Unit Check 3: Known-only corruption] Masked MSE: {kc['masked_mse']:.6f} | "
        f"Full LPIPS: {kc['lpips']:.4f} | Masked LPIPS: {kc['lpips_masked']:.4f} "
        f"(masked LPIPS still sees nearby context through the receptive field)"
    )

    # 4. Evaluate saved smoke_test_sampler.png panels if present on disk
    smoke_png = ROOT_DIR / "results" / "smoke_test_sampler.png"
    if smoke_png.exists():
        print("\n=== Scoring Saved Smoke-Test Panels (results/smoke_test_sampler.png) ===")
        strip_np = np.array(Image.open(smoke_png).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        strip_t = torch.from_numpy(strip_np).permute(2, 0, 1)  # (3, 256, 1280)

        # Sanity check: the strip's GT and masked-input panels must match the current dataset item.
        # Allow 1 quantization level (older strips were saved with truncation instead of rounding).
        tol = 1.5 / 127.5
        gt_err = (strip_t[:, :, 0:256] - gt[0]).abs().max().item()
        masked_err = (strip_t[:, :, 256:512] - gt[0] * mask[0]).abs().max().item()
        if gt_err > tol or masked_err > tol:
            print(
                f"[WARNING] smoke_test_sampler.png does not match the current dataset item "
                f"(GT panel err {gt_err:.3f}, masked-input panel err {masked_err:.3f}). "
                f"The PNG is stale -- rerun src/sampler.py. Scores below are not meaningful."
            )
        else:
            print(f"[OK] GT and mask panels match the dataset item (max err {max(gt_err, masked_err):.4f})")

        panels = [
            ("No-Resample (R=0, 50 NFE)", strip_t[:, :, 512:768].unsqueeze(0)),
            ("Uniform (R=9, 95 NFE)", strip_t[:, :, 768:1024].unsqueeze(0)),
            ("Middle-Only (R=9, 95 NFE)", strip_t[:, :, 1024:1280].unsqueeze(0)),
        ]
        for name, pred_panel in panels:
            m_res = evaluator.evaluate_mean(pred_panel, gt, mask)
            print(
                f"{name:27s} | LPIPS: {m_res['lpips']:.4f} | "
                f"Masked LPIPS: {m_res['lpips_masked']:.4f} | "
                f"Masked PSNR: {m_res['psnr_masked']:5.2f} dB | "
                f"SSIM: {m_res['ssim']:.4f} | "
                f"Seam MSE: {m_res['edge_band_mse']:.4f}"
            )