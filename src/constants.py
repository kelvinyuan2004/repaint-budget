# src/constants.py
"""Schedule constants shared by the sampler, allocators and theory (no heavy imports)."""
from typing import Tuple

DIFFUSION_STEPS: int = 1000   # original DDPM schedule length
BASE_STEPS: int = 50          # N = 50 respaced steps, states s = 49 ... 0
JUMP_LEN: int = 5             # each resampling round jumps s -> s + 5
# The 9 allowed jump origins (ordered s = 0, 5, ..., 40); allocation vectors use this order
JUMP_POINTS: Tuple[int, ...] = (0, 5, 10, 15, 20, 25, 30, 35, 40)
