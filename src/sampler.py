# src/sampler.py
"""
Budget-Aware RePaint Sampler (Algorithm 1).
Supports arbitrary resampling allocation vectors n = (n_0, n_5, ..., n_40)
over the 9 jump points s in {0, 5, 10, 15, 20, 25, 30, 35, 40} on an N=50 schedule.
"""
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
REPAINT_DIR = ROOT_DIR / "external" / "RePaint"
if str(REPAINT_DIR) not in sys.path:
    sys.path.insert(0, str(REPAINT_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from guided_diffusion.script_util import create_model_and_diffusion

# The 9 allowed jump origins on the N=50 schedule (ordered s=0, 5, ..., 40)
JUMP_POINTS: Tuple[int, ...] = (0, 5, 10, 15, 20, 25, 30, 35, 40)
JUMP_LEN: int = 5
BASE_STEPS: int = 50


class DummyConf:
    """Minimal config stub for RePaint's internal UNet attribute checks."""
    diffusion_steps = 1000
    use_value_logger = False
    respace_interpolate = False

    def __getattr__(self, name):
        return False


def load_model_and_diffusion(
    ckpt_path: Optional[Path] = None,
    device: str = "cuda",
    timestep_respacing: str = "50",
):
    """Load the pretrained CelebA-HQ 256x256 U-Net and 50-step SpacedDiffusion."""
    if ckpt_path is None:
        ckpt_path = ROOT_DIR / "data" / "pretrained" / "celeba256_250000.pt"

    model_cfg = dict(
        image_size=256,
        num_channels=256,
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        num_head_channels=64,
        attention_resolutions="32,16,8",
        channel_mult="",
        dropout=0.0,
        class_cond=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=True,
        use_fp16=False,
        use_new_attention_order=False,
        learn_sigma=True,
        diffusion_steps=1000,
        noise_schedule="linear",
        timestep_respacing=timestep_respacing,
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
         conf=DummyConf(),
    )

    model, diffusion = create_model_and_diffusion(**model_cfg)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, diffusion


def parse_allocation(
    allocation: Optional[Union[Sequence[int], Dict[int, int], int]] = None
) -> Dict[int, int]:
    """
    Convert an allocation specification into a dict {s: n_s} for s in JUMP_POINTS.
    Accepts:
      - None or 0: no resampling (all 0s)
      - Sequence of length 9: (n_0, n_5, n_10, ..., n_40)
      - Dict[int, int]: e.g. {20: 2, 30: 1}
    """
    if allocation is None or allocation == 0:
        return {s: 0 for s in JUMP_POINTS}
    if isinstance(allocation, dict):
        return {s: int(allocation.get(s, 0)) for s in JUMP_POINTS}
    if len(allocation) != len(JUMP_POINTS):
        raise ValueError(
            f"Allocation sequence must have length {len(JUMP_POINTS)} "
            f"for jump points {JUMP_POINTS}, got length {len(allocation)}."
        )
    return {s: int(n_s) for s, n_s in zip(JUMP_POINTS, allocation)}


class RePaintSampler:
    """
    Executes Algorithm 1 (RePaint with custom allocation vector n) on batched tensors.
    """

    def __init__(self, model, diffusion, device: str = "cuda"):
        self.model = model
        self.diffusion = diffusion
        self.wrapped_model = diffusion._wrap_model(model)
        self.device = torch.device(device)

        # Precompute schedule constants on GPU: alpha_bar_s for s = 0..49
        self.alphas_cumprod = torch.tensor(
            diffusion.alphas_cumprod, dtype=torch.float32, device=self.device
        )
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def _sample_known_at_step(
        self, x0: torch.Tensor, s: int, generator: torch.Generator
    ) -> torch.Tensor:
        """
        Sample noisy known pixels at step s:
            x_s^{known} = sqrt(alpha_bar_s) * x0 + sqrt(1 - alpha_bar_s) * eps
        """
        noise = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=generator)
        return (
            self.sqrt_alphas_cumprod[s] * x0
            + self.sqrt_one_minus_alphas_cumprod[s] * noise
        )

    def _denoise_one_step_stitched(
        self,
        x_in: torch.Tensor,
        t_idx: int,
        x0: torch.Tensor,
        mask: torch.Tensor,
        generator: torch.Generator,
        precision_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Perform 1 NFE reverse step from noise index t_idx -> t_idx - 1 (or clean x0 if t_idx == 0),
        and stitch with the known pixels using Eq. (1).
        """
        bsz = x_in.shape[0]
        t_batch = torch.full((bsz,), t_idx, device=self.device, dtype=torch.long)

        # Optional low-precision execution for RQ4
        if precision_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type="cuda", dtype=precision_dtype):
                out = self.diffusion.p_mean_variance(
                    self.wrapped_model, x_in, t_batch, clip_denoised=True
                )
        else:
            out = self.diffusion.p_mean_variance(
                self.wrapped_model, x_in, t_batch, clip_denoised=True
            )

        mean = out["mean"].float()
        log_variance = out["log_variance"].float()

        if t_idx > 0:
            eps = torch.randn(x_in.shape, dtype=x_in.dtype, device=self.device, generator=generator)
            x_unknown = mean + torch.exp(0.5 * log_variance) * eps
            # Output is at step s = t_idx - 1; stitch with x_{t_idx - 1}^{known}
            x_known = self._sample_known_at_step(x0, t_idx - 1, generator)
            return mask * x_known + (1.0 - mask) * x_unknown
        else:
            # Final step t_idx == 0 produces clean output; stitch directly with clean x0
            x_unknown = mean
            return mask * x0 + (1.0 - mask) * x_unknown

    def _jump_forward(
        self, x_s: torch.Tensor, s: int, j: int, generator: torch.Generator
    ) -> torch.Tensor:
        """
        Jump back j steps from s to s + j by adding noise (Eq. 2, costs 0 NFE):
            x_{s+j} = sqrt(r_s) * x_s + sqrt(1 - r_s) * eps',   r_s = alpha_bar_{s+j} / alpha_bar_s
        """
        r_s = self.alphas_cumprod[s + j] / self.alphas_cumprod[s]
        eps = torch.randn(x_s.shape, dtype=x_s.dtype, device=self.device, generator=generator)
        return torch.sqrt(r_s) * x_s + torch.sqrt(1.0 - r_s) * eps

    @torch.no_grad()
    def sample(
        self,
        gt: torch.Tensor,
        mask: torch.Tensor,
        allocation: Optional[Union[Sequence[int], Dict[int, int], int]] = None,
        seed: int = 42,
        j: int = JUMP_LEN,
        interval_precision_map: Optional[Dict[int, torch.dtype]] = None,
        return_trajectory: bool = False,
    ) -> Dict[str, Union[torch.Tensor, int, float, Dict]]:
        """
        Run Algorithm 1 on a batch of images `gt` (B, 3, 256, 256) and `mask` (B, 1, 256, 256).
        Returns dict with 'sample', 'nfe', 'wall_time_sec', 'peak_vram_gb', and optional 'trajectory'.
        """
        x0 = gt.to(self.device, dtype=torch.float32)
        m = mask.to(self.device, dtype=torch.float32)
        alloc_map = parse_allocation(allocation)
        prec_map = interval_precision_map or {}

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        # Line 1 of Algorithm 1: start from pure Gaussian noise at top of schedule (s = 49)
        x = torch.randn(x0.shape, dtype=torch.float32, device=self.device, generator=gen)
        x = m * self._sample_known_at_step(x0, BASE_STEPS - 1, gen) + (1.0 - m) * x

        nfe_count = 0
        trajectory = {}

        # Base schedule transitions: t_idx goes from 49 down to 1 (producing states s = 48 down to 0),
        # followed by final step t_idx = 0 after any resampling at s = 0.
        for t_idx in range(BASE_STEPS - 1, 0, -1):
            s = t_idx - 1  # State index reached after this denoising step (s in 48..0)
            p_dtype = prec_map.get(s, None)

            # One stitched denoising step from s+1 -> s (1 NFE)
            x = self._denoise_one_step_stitched(x, t_idx, x0, m, gen, precision_dtype=p_dtype)
            nfe_count += 1

            # Check if s is one of the 9 jump points and has allocated rounds n_s > 0
            n_rounds = alloc_map.get(s, 0)
            if n_rounds > 0:
                resamp_dtype = prec_map.get(s, None)
                for _ in range(n_rounds):
                    # Line 5: Jump back s -> s + j (0 NFE, Eq. 2)
                    x = self._jump_forward(x, s, j, gen)
                    # Line 6: Denoise j steps back from s + j -> s with stitching (j NFE)
                    for u in range(s + j, s, -1):
                        x = self._denoise_one_step_stitched(
                            x, u, x0, m, gen, precision_dtype=resamp_dtype
                        )
                        nfe_count += 1

            if return_trajectory and s in JUMP_POINTS:
                trajectory[s] = x.detach().cpu()

        # Final denoising step at t_idx = 0 to map state s = 0 (sigma_0 = 0.01) to clean x_0 (1 NFE)
        x_final = self._denoise_one_step_stitched(
            x, 0, x0, m, gen, precision_dtype=prec_map.get(0, None)
        )
        nfe_count += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        else:
            peak_vram_gb = 0.0
        wall_time = time.perf_counter() - t_start

        expected_nfe = BASE_STEPS + j * sum(alloc_map.values())
        assert nfe_count == expected_nfe, f"NFE mismatch: got {nfe_count}, expected {expected_nfe}"

        return {
            "sample": x_final.clamp(-1.0, 1.0),
            "nfe": nfe_count,
            "wall_time_sec": wall_time,
            "peak_vram_gb": peak_vram_gb,
            "allocation": alloc_map,
            "trajectory": trajectory,
        }

    @torch.no_grad()
    def sample_ddnm(
        self, gt: torch.Tensor, mask: torch.Tensor, seed: int = 42
    ) -> Dict[str, Union[torch.Tensor, int, float]]:
        """
        Zero-shot DDNM baseline (50 NFE): replaces noisy forward stitching with
        null-space projection on the clean Tweedie estimate x_0|t at every step.
        """
        x0 = gt.to(self.device, dtype=torch.float32)
        m = mask.to(self.device, dtype=torch.float32)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        x = torch.randn(x0.shape, dtype=torch.float32, device=self.device, generator=gen)
        nfe_count = 0

        for t_idx in range(BASE_STEPS - 1, -1, -1):
            bsz = x.shape[0]
            t_batch = torch.full((bsz,), t_idx, device=self.device, dtype=torch.long)
            out = self.diffusion.p_mean_variance(
                self.wrapped_model, x, t_batch, clip_denoised=True
            )
            nfe_count += 1

            # Project predicted clean image x_0|t onto known pixels M * x0
            pred_xstart = m * x0 + (1.0 - m) * out["pred_xstart"].float()
            post_mean, _, post_log_var = self.diffusion.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t_batch
            )
            if t_idx > 0:
                eps = torch.randn(x.shape, dtype=x.dtype, device=self.device, generator=gen)
                x = post_mean.float() + torch.exp(0.5 * post_log_var.float()) * eps
            else:
                x = pred_xstart

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        else:
            peak_vram_gb = 0.0
        wall_time = time.perf_counter() - t_start

        return {
            "sample": x.clamp(-1.0, 1.0),
            "nfe": nfe_count,
            "wall_time_sec": wall_time,
            "peak_vram_gb": peak_vram_gb,
        }


if __name__ == "__main__":
    # Quick overnight/bedtime smoke test on 1 validation image across 3 schedules
    from PIL import Image
    from src.dataset import RePaintInpaintingDataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device}...")
    model, diffusion = load_model_and_diffusion(device=device)
    sampler = RePaintSampler(model, diffusion, device=device)

    ds = RePaintInpaintingDataset(mask_type="thick", split="val", max_samples=1)
    item = ds[0]
    gt = item["gt"].unsqueeze(0)
    mask = item["mask"].unsqueeze(0)

    configs = [
        ("No-Resample (R=0, 50 NFE)", [0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("Uniform (R=9, 95 NFE)", [1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("Middle-Only (R=9, 95 NFE)", [0, 0, 0, 3, 3, 3, 0, 0, 0]),
    ]

    panels = [
        gt[0].cpu(),
        (gt[0] * mask[0]).cpu(),
    ]

    print("\n=== Running Algorithm 1 Smoke Test ===")
    for label, alloc in configs:
        res = sampler.sample(gt, mask, allocation=alloc, seed=42)
        pred = res["sample"].cpu()[0]
        mse_missing = (((pred - gt[0]) * (1.0 - mask[0])) ** 2).sum() / ((1.0 - mask[0]).sum() * 3.0)
        print(
            f"{label:28s} | NFE: {res['nfe']:3d} | "
            f"Masked MSE: {mse_missing.item():.4f} | "
            f"Time: {res['wall_time_sec']:.2f}s | VRAM: {res['peak_vram_gb']:.2f} GB"
        )
        panels.append(pred)

    # Save side-by-side strip: [GT | Masked Input | R=0 | Uniform R=9 | Middle R=9]
    out_dir = ROOT_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    strip = torch.cat(panels, dim=2)  # (3, 256, 256*5)
    strip_uint8 = ((strip.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    out_path = out_dir / "smoke_test_sampler.png"
    Image.fromarray(strip_uint8).save(out_path)
    print(f"\n[SUCCESS] Saved visual comparison strip to {out_path.relative_to(ROOT_DIR)}")