#!/usr/bin/env python3
"""
Setup check: loads the checkpoint with the exact config the sampler uses, prints the
50-step sigma_s schedule at the 9 jump points, and times a single NFE on the GPU.
Usage:
    python scripts/verify_setup.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.sampler import DEFAULT_CKPT, JUMP_LEN, JUMP_POINTS, BASE_STEPS, load_model_and_diffusion


def print_schedule(diffusion) -> None:
    """Verify respaced schedule and noise levels sigma_s at the 9 jump points."""
    alphas_cumprod = diffusion.alphas_cumprod
    assert len(alphas_cumprod) == BASE_STEPS, f"Expected {BASE_STEPS} steps, got {len(alphas_cumprod)}"
    sigmas = np.sqrt((1.0 - alphas_cumprod) / alphas_cumprod)

    print("=== 50-Step Respaced Schedule Verification ===")
    print(f"{'Step s':>8s} | {'alpha_bar_s':>12s} | {'sigma_s':>10s} | {'r_s = a_{s+5}/a_s':>18s}")
    print("-" * 56)
    for s in reversed(JUMP_POINTS):
        r_s = alphas_cumprod[s + JUMP_LEN] / alphas_cumprod[s]
        print(f"{s:8d} | {alphas_cumprod[s]:12.6f} | {sigmas[s]:10.2f} | {r_s:18.6f}")
    print()


def main():
    assert torch.cuda.is_available(), "CUDA is not available!"
    device = torch.device("cuda:0")
    print(f"[GPU] {torch.cuda.get_device_name(device)}")
    print(f"[VRAM] {torch.cuda.get_device_properties(device).total_memory / (1024**3):.2f} GB\n")

    if not DEFAULT_CKPT.exists():
        print(f"[ERROR] Checkpoint not found at {DEFAULT_CKPT.relative_to(ROOT_DIR)}. "
              f"Run `python scripts/setup_data.py` first.")
        sys.exit(1)

    print(f"Loading weights from {DEFAULT_CKPT.relative_to(ROOT_DIR)}...")
    model, diffusion = load_model_and_diffusion(device=str(device))  # strict=True inside
    print("[SUCCESS] Checkpoint loaded with strict=True.\n")

    print_schedule(diffusion)

    # Single-NFE timing through the respacing wrapper (maps step index s in [0, 49]
    # to the original timestep in [0, 999], exactly as the sampler does).
    wrapped_model = diffusion._wrap_model(model)
    x_dummy = torch.randn(1, 3, 256, 256, device=device)
    t_dummy = torch.tensor([20], device=device, dtype=torch.long)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(3):  # warmup
            wrapped_model(x_dummy, t_dummy)
        torch.cuda.synchronize()

        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        out = wrapped_model(x_dummy, t_dummy)
        end_evt.record()
    torch.cuda.synchronize()

    print(f"[Forward Pass] Output shape: {tuple(out.shape)} (3 mean + 3 learned var channels)")
    print(f"[Single NFE Latency] {start_evt.elapsed_time(end_evt):.2f} ms")
    print(f"[Peak VRAM Allocated] {torch.cuda.max_memory_allocated(device) / (1024**2):.1f} MB")


if __name__ == "__main__":
    main()