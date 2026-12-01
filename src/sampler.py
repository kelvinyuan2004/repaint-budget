# src/sampler.py
"""
Budget-Aware RePaint Sampler (Algorithm 1).
Supports arbitrary resampling allocation vectors n = (n_0, n_5, ..., n_40)
over the 9 jump points s in {0, 5, 10, 15, 20, 25, 30, 35, 40} on an N=50 schedule.

Randomness
----------
Every sample in a batch gets its own pair of RNG streams, derived from its seed:
  - "base":     initial noise, plus the posterior / known-pixel noise of the 50 base steps
  - "resample": jump noise, plus all noise used inside resampling rounds
The base stream is consumed in exactly the same order whatever the allocation, so two
runs with the same seed but different allocations share their base-step noise (common
random numbers). This lowers the variance of LPIPS differences between allocations,
which is what Phase 1 and the additivity check measure.
Because streams are per sample, a sample's result does not depend on batch size or its
position in the batch, as long as you pass per-image seeds (see `sample(seed=...)`).

Precision map (RQ4)
-------------------
`interval_precision_map` is keyed by jump point s. Key s covers every NFE whose step lands
on a state in [s, s+4] -- i.e. the base steps of the interval (s, s+5] AND all resampling
rounds at s. Key 0 also covers the final step to the clean image. States 45..48 belong
to no jump point and always run in FP32.

Densify (RQ2)
-------------
`sample_schedule` runs plain stitched RePaint (no resampling) on any set of original
timesteps, so extra NFE can be spent on more, smaller steps instead of resampling rounds:
  - densify_timesteps(N):            N evenly spaced steps (same spacing rule as the base 50)
  - local_densify_timesteps(s, n):   the base 50 steps, with the interval between states
                                     s+5 and s split into 5(n+1) steps (+5n NFE, like n rounds at s)
`sample_schedule(timesteps=base_timesteps())` reproduces `sample(allocation=0)` exactly.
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

from guided_diffusion import gaussian_diffusion as gd
from guided_diffusion.respace import SpacedDiffusion, space_timesteps
from guided_diffusion.script_util import create_model_and_diffusion

# Schedule constants (JUMP_POINTS = (0, 5, ..., 40), JUMP_LEN = 5, BASE_STEPS = 50)
from src.constants import BASE_STEPS, JUMP_LEN, JUMP_POINTS  # noqa: E402
DEFAULT_CKPT = ROOT_DIR / "data" / "pretrained" / "celeba256_250000.pt"

SeedLike = Union[int, Sequence[int]]
AllocationLike = Optional[Union[Sequence[int], Dict[int, int], int]]


class DummyConf:
    """Minimal config stub for RePaint's internal UNet attribute checks."""
    diffusion_steps = 1000
    use_value_logger = False
    respace_interpolate = False

    def __getattr__(self, name):
        return False


def get_model_config(timestep_respacing: str = "50") -> Dict:
    """Single source of truth for the CelebA-HQ 256 model + diffusion config
    (matches RePaint's confs/face_example.yml). Also used by scripts/verify_setup.py."""
    return dict(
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


def _convert_torso(model, dtype) -> None:
    """Mirror guided-diffusion's convert_to_fp16 for another dtype: convolutions in the input,
    middle and output blocks are cast; the U-Net then runs its torso in `dtype`."""
    convs = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)
    for part in (model.input_blocks, model.middle_block, model.output_blocks):
        for mod in part.modules():
            if isinstance(mod, convs):
                mod.weight.data = mod.weight.data.to(dtype)
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data.to(dtype)
    model.dtype = dtype


def load_model_and_diffusion(
    ckpt_path: Optional[Path] = None,
    device: str = "cuda",
    timestep_respacing: str = "50",
    use_fp16: bool = False,
    use_bf16: bool = False,
):
    """Load the pretrained CelebA-HQ 256x256 U-Net and 50-step SpacedDiffusion.

    use_fp16=True uses guided-diffusion's own half-precision path: the U-Net is built with
    use_fp16 (so its torso runs in float16) and convert_to_fp16() stores the input/middle/output
    block convolutions in float16. Time embedding, normalization and the final output layers stay
    float32, exactly as guided-diffusion's FP16 samplers do. Unlike torch.autocast, this halves
    the weight memory instead of adding float16 copies.
    use_bf16=True does the same with bfloat16 (guided-diffusion has no BF16 converter, so the same
    convolutions are converted here and the torso dtype is set to bfloat16).
    """
    if use_fp16 and use_bf16:
        raise ValueError("Choose at most one of use_fp16 / use_bf16")
    ckpt_path = Path(ckpt_path) if ckpt_path is not None else DEFAULT_CKPT
    cfg = get_model_config(timestep_respacing)
    cfg["use_fp16"] = bool(use_fp16)
    model, diffusion = create_model_and_diffusion(**cfg)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    if use_fp16:
        if not hasattr(model, "convert_to_fp16"):
            raise RuntimeError("This U-Net has no convert_to_fp16(); cannot use FP16 weights.")
        model.convert_to_fp16()
    if use_bf16:
        _convert_torso(model, torch.bfloat16)
    model.to(device)
    model.eval()
    return model, diffusion


def make_spaced_diffusion(use_timesteps: Sequence[int]) -> SpacedDiffusion:
    """Same diffusion settings as get_model_config() (linear betas, learned sigma, eps prediction),
    on any set of original timesteps out of 1000."""
    return SpacedDiffusion(
        use_timesteps=set(int(t) for t in use_timesteps),
        betas=gd.get_named_beta_schedule("linear", 1000, use_scale=True),
        model_mean_type=gd.ModelMeanType.EPSILON,
        model_var_type=gd.ModelVarType.LEARNED_RANGE,
        loss_type=gd.LossType.MSE,
        rescale_timesteps=False,
        conf=DummyConf(),
    )


def densify_timesteps(steps: int) -> List[int]:
    """Original timesteps of an evenly spaced `steps`-step schedule (steps = 50 gives the base one)."""
    return sorted(space_timesteps(1000, str(int(steps))))


def base_timesteps() -> List[int]:
    return densify_timesteps(BASE_STEPS)


def local_densify_timesteps(s: int, n: int, j: int = JUMP_LEN) -> List[int]:
    """Base schedule with the interval between states s+j and s split into j*(n+1) steps
    (j*n extra NFE, the same cost as n resampling rounds at jump point s)."""
    if s not in JUMP_POINTS or n < 0:
        raise ValueError(f"Need a jump point s in {JUMP_POINTS} and n >= 0, got s={s}, n={n}")
    base = base_timesteps()
    lo, hi = base[s], base[s + j]
    inner = np.round(np.linspace(lo, hi, j * (n + 1) + 1)).astype(int).tolist()
    out = sorted(set(t for t in base if t < lo or t > hi) | set(inner))
    if len(out) != BASE_STEPS + j * n:
        raise RuntimeError(f"Densified schedule has {len(out)} steps, expected {BASE_STEPS + j * n}")
    return out


def parse_allocation(allocation: AllocationLike = None) -> Dict[int, int]:
    """
    Convert an allocation specification into a dict {s: n_s} for s in JUMP_POINTS.
    Accepts:
      - None or 0: no resampling (all 0s)
      - Sequence of length 9: (n_0, n_5, n_10, ..., n_40)
      - Dict[int, int]: e.g. {20: 2, 30: 1}
    """
    if allocation is None or (isinstance(allocation, int) and allocation == 0):
        return {s: 0 for s in JUMP_POINTS}
    if isinstance(allocation, dict):
        unknown = set(allocation) - set(JUMP_POINTS)
        if unknown:
            raise ValueError(f"Allocation keys {sorted(unknown)} are not jump points {JUMP_POINTS}.")
        alloc = {s: int(allocation.get(s, 0)) for s in JUMP_POINTS}
    else:
        if len(allocation) != len(JUMP_POINTS):
            raise ValueError(
                f"Allocation sequence must have length {len(JUMP_POINTS)} "
                f"for jump points {JUMP_POINTS}, got length {len(allocation)}."
            )
        alloc = {s: int(n_s) for s, n_s in zip(JUMP_POINTS, allocation)}
    if any(n < 0 for n in alloc.values()):
        raise ValueError(f"Allocation counts must be non-negative, got {alloc}.")
    return alloc


def interval_of(landing_state: int) -> Optional[int]:
    """Jump point whose interval contains a step landing on `landing_state`.
    landing_state = -1 means the final step to the clean image (assigned to interval 0)."""
    if landing_state < 0:
        return 0
    s = (landing_state // JUMP_LEN) * JUMP_LEN
    return s if s in JUMP_POINTS else None


def _derive_seed(seed: int, stream_id: int) -> int:
    """Independent 63-bit seed for (sample seed, stream) via NumPy's SeedSequence."""
    state = np.random.SeedSequence([int(seed), int(stream_id)]).generate_state(2, dtype=np.uint32)
    return (int(state[0]) << 31) ^ int(state[1])


class _NoiseStreams:
    """Per-sample 'base' and 'resample' RNG streams (see module docstring)."""

    BASE, RESAMPLE = 0, 1

    def __init__(self, seeds: Sequence[int], device: torch.device):
        self.device = device
        self.seeds = [int(s) for s in seeds]
        self._gens: Dict[int, List[torch.Generator]] = {}
        for stream_id in (self.BASE, self.RESAMPLE):
            gens = []
            for s in self.seeds:
                g = torch.Generator(device=device)
                g.manual_seed(_derive_seed(s, stream_id))
                gens.append(g)
            self._gens[stream_id] = gens

    def randn(self, stream_id: int, shape: torch.Size) -> torch.Tensor:
        """Draw N(0, I) noise of shape (B, ...), one generator per sample."""
        return torch.stack([
            torch.randn(tuple(shape[1:]), dtype=torch.float32, device=self.device, generator=g)
            for g in self._gens[stream_id]
        ])


def _resolve_seeds(seed: SeedLike, batch_size: int) -> List[int]:
    if isinstance(seed, (int, np.integer)):
        return [int(seed) + i for i in range(batch_size)]
    seeds = [int(s) for s in seed]
    if len(seeds) != batch_size:
        raise ValueError(f"Got {len(seeds)} seeds for a batch of {batch_size}.")
    return seeds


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

    def _schedule(self, timesteps: Optional[Sequence[int]] = None) -> Dict:
        """Diffusion, wrapped model and sqrt(alpha_bar) tables for a timestep set
        (None = the base 50-step schedule this sampler was built with). Cached."""
        if timesteps is None:
            return {"diffusion": self.diffusion, "wrapped": self.wrapped_model,
                    "sqrt_ab": self.sqrt_alphas_cumprod, "sqrt_1mab": self.sqrt_one_minus_alphas_cumprod}
        key = tuple(sorted(int(t) for t in timesteps))
        cache = self.__dict__.setdefault("_schedule_cache", {})
        if key not in cache:
            d = make_spaced_diffusion(key)
            ab = torch.tensor(d.alphas_cumprod, dtype=torch.float32, device=self.device)
            cache[key] = {"diffusion": d, "wrapped": d._wrap_model(self.model),
                          "sqrt_ab": torch.sqrt(ab), "sqrt_1mab": torch.sqrt(1.0 - ab)}
        return cache[key]

    def _sample_known_at_step(
        self, x0: torch.Tensor, s: int, streams: _NoiseStreams, stream_id: int,
        sched: Optional[Dict] = None,
    ) -> torch.Tensor:
        """
        Sample noisy known pixels at step s:
            x_s^{known} = sqrt(alpha_bar_s) * x0 + sqrt(1 - alpha_bar_s) * eps
        """
        sched = sched or self._schedule()
        noise = streams.randn(stream_id, x0.shape)
        return sched["sqrt_ab"][s] * x0 + sched["sqrt_1mab"][s] * noise

    def _denoise_one_step_stitched(
        self,
        x_in: torch.Tensor,
        t_idx: int,
        x0: torch.Tensor,
        mask: torch.Tensor,
        streams: _NoiseStreams,
        stream_id: int,
        precision_dtype: Optional[torch.dtype] = None,
        sched: Optional[Dict] = None,
    ) -> torch.Tensor:
        """
        Perform 1 NFE reverse step from noise index t_idx -> t_idx - 1 (or clean x0 if t_idx == 0),
        and stitch with the known pixels using Eq. (1).
        """
        sched = sched or self._schedule()
        bsz = x_in.shape[0]
        t_batch = torch.full((bsz,), t_idx, device=self.device, dtype=torch.long)

        # Optional low-precision execution for RQ4
        if precision_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type="cuda", dtype=precision_dtype):
                out = sched["diffusion"].p_mean_variance(
                    sched["wrapped"], x_in, t_batch, clip_denoised=True
                )
        else:
            out = sched["diffusion"].p_mean_variance(
                sched["wrapped"], x_in, t_batch, clip_denoised=True
            )

        mean = out["mean"].float()
        log_variance = out["log_variance"].float()

        if t_idx > 0:
            eps = streams.randn(stream_id, x_in.shape)
            x_unknown = mean + torch.exp(0.5 * log_variance) * eps
            # Output is at step s = t_idx - 1; stitch with x_{t_idx - 1}^{known}
            x_known = self._sample_known_at_step(x0, t_idx - 1, streams, stream_id, sched)
            return mask * x_known + (1.0 - mask) * x_unknown
        # Final step t_idx == 0 produces clean output; stitch directly with clean x0
        return mask * x0 + (1.0 - mask) * mean

    def _jump_forward(
        self, x_s: torch.Tensor, s: int, j: int, streams: _NoiseStreams
    ) -> torch.Tensor:
        """
        Jump back j steps from s to s + j by adding noise (Eq. 2, costs 0 NFE):
            x_{s+j} = sqrt(r_s) * x_s + sqrt(1 - r_s) * eps',   r_s = alpha_bar_{s+j} / alpha_bar_s
        """
        r_s = self.alphas_cumprod[s + j] / self.alphas_cumprod[s]
        eps = streams.randn(_NoiseStreams.RESAMPLE, x_s.shape)
        return torch.sqrt(r_s) * x_s + torch.sqrt(1.0 - r_s) * eps

    @staticmethod
    def _check_precision_map(prec_map: Dict[int, torch.dtype]) -> None:
        unknown = set(prec_map) - set(JUMP_POINTS)
        if unknown:
            raise ValueError(
                f"interval_precision_map keys {sorted(unknown)} are not jump points {JUMP_POINTS}. "
                f"Key s covers all steps landing in [s, s+4] (see module docstring)."
            )

    @torch.no_grad()
    def sample(
        self,
        gt: torch.Tensor,
        mask: torch.Tensor,
        allocation: AllocationLike = None,
        seed: SeedLike = 42,
        j: int = JUMP_LEN,
        interval_precision_map: Optional[Dict[int, torch.dtype]] = None,
        return_trajectory: bool = False,
    ) -> Dict[str, Union[torch.Tensor, int, float, Dict]]:
        """
        Run Algorithm 1 on a batch of images `gt` (B, 3, 256, 256) and `mask` (B, 1, 256, 256).

        seed: an int (sample i uses seed + i) or one seed per sample. For results that do not
              depend on batch size, pass per-image seeds, e.g.
              `[run_seed * 100_000 + int(name) for name in batch["name"]]`.
        interval_precision_map: {jump point s: dtype}; see module docstring.

        Returns dict with 'sample', 'nfe', 'wall_time_sec', 'peak_vram_gb', 'allocation',
        'seeds', and 'trajectory' (states at jump points, only if return_trajectory=True).
        """
        x0 = gt.to(self.device, dtype=torch.float32)
        m = mask.to(self.device, dtype=torch.float32)
        alloc_map = parse_allocation(allocation)
        prec_map = dict(interval_precision_map or {})
        self._check_precision_map(prec_map)
        if j != JUMP_LEN and prec_map:
            raise ValueError("interval_precision_map assumes j == JUMP_LEN (intervals of 5 steps).")
        top_jump = max((s for s, n in alloc_map.items() if n > 0), default=0)
        if top_jump + j > BASE_STEPS - 1:
            raise ValueError(f"Jump from s={top_jump} by j={j} exceeds the top of the schedule.")

        seeds = _resolve_seeds(seed, x0.shape[0])
        streams = _NoiseStreams(seeds, self.device)
        BASE, RESAMPLE = _NoiseStreams.BASE, _NoiseStreams.RESAMPLE

        def dtype_for(landing_state: int) -> Optional[torch.dtype]:
            key = interval_of(landing_state)
            return prec_map.get(key) if key is not None else None

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        # Line 1 of Algorithm 1: start from pure Gaussian noise at top of schedule (s = 49)
        x = streams.randn(BASE, x0.shape)
        x = m * self._sample_known_at_step(x0, BASE_STEPS - 1, streams, BASE) + (1.0 - m) * x

        nfe_count = 0
        trajectory = {}

        # Base schedule transitions: t_idx goes from 49 down to 1 (producing states s = 48 down to 0),
        # followed by final step t_idx = 0 after any resampling at s = 0.
        for t_idx in range(BASE_STEPS - 1, 0, -1):
            s = t_idx - 1  # State index reached after this denoising step (s in 48..0)

            # One stitched denoising step from s+1 -> s (1 NFE)
            x = self._denoise_one_step_stitched(
                x, t_idx, x0, m, streams, BASE, precision_dtype=dtype_for(s)
            )
            nfe_count += 1

            # Resampling rounds at jump point s (n_s may be 0)
            for _ in range(alloc_map.get(s, 0)):
                # Line 5: Jump back s -> s + j (0 NFE, Eq. 2)
                x = self._jump_forward(x, s, j, streams)
                # Line 6: Denoise j steps back from s + j -> s with stitching (j NFE)
                for u in range(s + j, s, -1):
                    x = self._denoise_one_step_stitched(
                        x, u, x0, m, streams, RESAMPLE, precision_dtype=dtype_for(u - 1)
                    )
                    nfe_count += 1

            if return_trajectory and s in JUMP_POINTS:
                trajectory[s] = x.detach().cpu()

        # Final denoising step at t_idx = 0 to map state s = 0 (sigma_0 = 0.01) to clean x_0 (1 NFE)
        x_final = self._denoise_one_step_stitched(
            x, 0, x0, m, streams, BASE, precision_dtype=dtype_for(-1)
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
            "seeds": seeds,
            "trajectory": trajectory,
        }

    @torch.no_grad()
    def sample_schedule(
        self,
        gt: torch.Tensor,
        mask: torch.Tensor,
        timesteps: Sequence[int],
        seed: SeedLike = 42,
    ) -> Dict[str, Union[torch.Tensor, int, float, List[int]]]:
        """
        Plain stitched RePaint (no resampling) on any set of original timesteps, 1 NFE per step.
        RQ2 densify: pass densify_timesteps(50 + 5R) or local_densify_timesteps(s, n).
        Same per-sample noise streams as `sample`; with timesteps=base_timesteps() it reproduces
        sample(allocation=0) exactly. With a different number of steps only the initial noise is
        shared with `sample` (the base stream is consumed once per step).
        """
        x0 = gt.to(self.device, dtype=torch.float32)
        m = mask.to(self.device, dtype=torch.float32)
        sched = self._schedule(timesteps)
        n_steps = len(sched["diffusion"].timestep_map)
        seeds = _resolve_seeds(seed, x0.shape[0])
        streams = _NoiseStreams(seeds, self.device)
        BASE = _NoiseStreams.BASE

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        x = streams.randn(BASE, x0.shape)
        x = m * self._sample_known_at_step(x0, n_steps - 1, streams, BASE, sched) + (1.0 - m) * x
        nfe_count = 0
        for t_idx in range(n_steps - 1, -1, -1):  # last step (t_idx = 0) returns the clean image
            x = self._denoise_one_step_stitched(x, t_idx, x0, m, streams, BASE, sched=sched)
            nfe_count += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        else:
            peak_vram_gb = 0.0
        wall_time = time.perf_counter() - t_start
        assert nfe_count == n_steps, f"NFE mismatch: got {nfe_count}, expected {n_steps}"

        return {
            "sample": x.clamp(-1.0, 1.0),
            "nfe": nfe_count,
            "wall_time_sec": wall_time,
            "peak_vram_gb": peak_vram_gb,
            "seeds": seeds,
            "timesteps": list(sched["diffusion"].timestep_map),
        }

    @torch.no_grad()
    def sample_ddnm(
        self, gt: torch.Tensor, mask: torch.Tensor, seed: SeedLike = 42
    ) -> Dict[str, Union[torch.Tensor, int, float]]:
        """
        Zero-shot DDNM baseline (50 NFE): replaces noisy forward stitching with
        null-space projection on the clean Tweedie estimate x_0|t at every step.
        """
        x0 = gt.to(self.device, dtype=torch.float32)
        m = mask.to(self.device, dtype=torch.float32)
        seeds = _resolve_seeds(seed, x0.shape[0])
        streams = _NoiseStreams(seeds, self.device)
        BASE = _NoiseStreams.BASE

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        t_start = time.perf_counter()

        x = streams.randn(BASE, x0.shape)
        nfe_count = 0

        for t_idx in range(BASE_STEPS - 1, -1, -1):
            t_batch = torch.full((x.shape[0],), t_idx, device=self.device, dtype=torch.long)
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
                eps = streams.randn(BASE, x.shape)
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
            "seeds": seeds,
        }


def to_uint8_image(x: torch.Tensor) -> np.ndarray:
    """(3, H, W) tensor in [-1, 1] -> (H, W, 3) uint8, with rounding (not truncation),
    so a uint8 image loaded as k/127.5 - 1 round-trips exactly."""
    arr = (x.detach().cpu().permute(1, 2, 0).numpy() + 1.0) * 127.5
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    # Quick smoke test on 1 validation image across 3 schedules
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

    panels = [gt[0].cpu(), (gt[0] * mask[0]).cpu()]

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
    out_path = out_dir / "smoke_test_sampler.png"
    Image.fromarray(to_uint8_image(strip)).save(out_path)
    print(f"\n[SUCCESS] Saved visual comparison strip to {out_path.relative_to(ROOT_DIR)}")