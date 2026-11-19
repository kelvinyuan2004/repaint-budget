# src/metrics.py
"""
Quantitative evaluation metrics for conditional diffusion inpainting.
Computes per-image LPIPS (AlexNet), Masked/Full PSNR, SSIM, Masked MSE,
and 8-pixel interior boundary seam MSE on batched GPU tensors.
"""
import sys
import warnings
from pathlib import Path
from typing import Dict, List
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
    window = g_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size).contiguous()
    return window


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
            self.lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(self.device)
            self.lpips_fn.eval()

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
        """Compute per-image SSIM on [0, 1] tensors of shape (B, 3, H, W)."""
        pad = 5
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        mu_x = F.conv2d(x_01, self.ssim_window, padding=pad, groups=3)
        mu_y = F.conv2d(y_01, self.ssim_window, padding=pad, groups=3)

        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y

        # No clamping: clamping the variances but not the covariance breaks the
        # x == y symmetry (SSIM(x, x) < 1 whenever float error makes a variance
        # slightly negative). Unclamped, num == den exactly for identical inputs,
        # and den stays positive since c2 >> float error.
        sigma_x_sq = F.conv2d(x_01 * x_01, self.ssim_window, padding=pad, groups=3) - mu_x_sq
        sigma_y_sq = F.conv2d(y_01 * y_01, self.ssim_window, padding=pad, groups=3) - mu_y_sq
        sigma_xy = F.conv2d(x_01 * y_01, self.ssim_window, padding=pad, groups=3) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = num / den
        return ssim_map.mean(dim=(1, 2, 3))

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

        # 1. LPIPS on [-1, 1]
        lpips_vals = self.lpips_fn(p, g).view(-1)

        # 2. Masked MSE & 8-px Edge-Band MSE on [-1, 1] (matches sampler smoke test scale)
        sq_err = (p - g) ** 2
        missing_denom = (missing.sum(dim=(1, 2, 3)) * 3.0).clamp(min=1.0)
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
    assert abs(ident["ssim"] - 1.0) < 1e-4, f"SSIM(gt, gt) = {ident['ssim']:.8f}, expected 1"
    assert ident["edge_band_mse"] < 1e-7, f"Seam MSE(gt, gt) = {ident['edge_band_mse']:.3e}, expected 0"
    assert ident["masked_mse"] < 1e-7, f"Masked MSE(gt, gt) = {ident['masked_mse']:.3e}, expected 0"
    print(
        f"[Unit Check 1: Exact GT] LPIPS: {ident['lpips']:.4f} | "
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

    # 3. Evaluate saved smoke_test_sampler.png panels if present on disk
    smoke_png = ROOT_DIR / "results" / "smoke_test_sampler.png"
    if smoke_png.exists():
        print("\n=== Scoring Saved Smoke-Test Panels (results/smoke_test_sampler.png) ===")
        strip_np = np.array(Image.open(smoke_png).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        strip_t = torch.from_numpy(strip_np).permute(2, 0, 1)  # (3, 256, 1280)

        # Sanity check: the strip's GT panel must be the same image the dataset returns now.
        # The sampler saves with .astype(uint8) (truncation), so allow 1 quantization level.
        gt_panel_err = (strip_t[:, :, 0:256] - gt[0]).abs().max().item()
        if gt_panel_err > 1.5 / 127.5:
            print(
                f"[WARNING] GT panel in smoke_test_sampler.png differs from the current dataset "
                f"image (max abs err {gt_panel_err:.3f}). The PNG is stale -- rerun src/sampler.py. "
                f"Scores below are not meaningful."
            )
        else:
            print(f"[OK] GT panel matches dataset image (max abs err {gt_panel_err:.4f}, quantization only)")

        panels = [
            ("No-Resample (R=0, 50 NFE)", strip_t[:, :, 512:768].unsqueeze(0)),
            ("Uniform (R=9, 95 NFE)", strip_t[:, :, 768:1024].unsqueeze(0)),
            ("Middle-Only (R=9, 95 NFE)", strip_t[:, :, 1024:1280].unsqueeze(0)),
        ]
        for name, pred_panel in panels:
            m_res = evaluator.evaluate_mean(pred_panel, gt, mask)
            print(
                f"{name:27s} | LPIPS: {m_res['lpips']:.4f} | "
                f"Masked PSNR: {m_res['psnr_masked']:5.2f} dB | "
                f"SSIM: {m_res['ssim']:.4f} | "
                f"Seam MSE: {m_res['edge_band_mse']:.4f}"
            )