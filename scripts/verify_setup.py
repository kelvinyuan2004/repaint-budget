import os
import sys
import time
import numpy as np
import torch

# Add both project root and external/RePaint to sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "external", "RePaint"))

from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

CKPT_PATH = "data/pretrained/celeba256_250000.pt"

class DummyConf:
    """Minimal config stub for RePaint's internal attribute checks."""
    diffusion_steps = 1000
    use_value_logger = False
    respace_interpolate = False

    def __getattr__(self, name):
        return False

def get_celebahq_config():
    """Matches RePaint's confs/face_example.yml for celeba256_250000.pt with N=50 steps."""
    cfg = model_and_diffusion_defaults()
    cfg.update({
        "image_size": 256,
        "num_channels": 256,              # <-- 256 base channels (matches [1024, 256] time_embed)
        "num_res_blocks": 2,
        "num_heads": 4,
        "num_head_channels": 64,
        "learn_sigma": True,
        "class_cond": False,
        "use_scale_shift_norm": True,
        "attention_resolutions": "32,16,8",  # <-- includes 32x32 self-attention blocks
        "resblock_updown": True,
        "use_fp16": False,
        "diffusion_steps": 1000,
        "noise_schedule": "linear",
        "timestep_respacing": "50",       # N = 50 base steps (s = 49 ... 0)
        "conf": DummyConf(),
    })
    return cfg

def main():
    assert torch.cuda.is_available(), "CUDA is not available!"
    device = torch.device("cuda:0")
    print(f"[GPU] {torch.cuda.get_device_name(device)}")
    print(f"[VRAM] {torch.cuda.get_device_properties(device).total_memory / (1024**3):.2f} GB\n")

    cfg = get_celebahq_config()
    model, diffusion = create_model_and_diffusion(**cfg)

    # 1. Verify respaced schedule and noise levels sigma_s at the 9 jump points
    alphas_cumprod = diffusion.alphas_cumprod
    assert len(alphas_cumprod) == 50, f"Expected 50 steps, got {len(alphas_cumprod)}"
    sigmas = np.sqrt((1.0 - alphas_cumprod) / alphas_cumprod)

    jump_points = list(range(0, 45, 5))  # s in {0, 5, 10, 15, 20, 25, 30, 35, 40}
    print("=== 50-Step Respaced Schedule Verification ===")
    print(f"{'Step s':>8s} | {'alpha_bar_s':>12s} | {'sigma_s':>10s} | {'r_s = a_{s+5}/a_s':>18s}")
    print("-" * 56)
    for s in reversed(jump_points):
        a_s = alphas_cumprod[s]
        a_s5 = alphas_cumprod[s + 5]
        r_s = a_s5 / a_s
        print(f"{s:8d} | {a_s:12.6f} | {sigmas[s]:10.2f} | {r_s:18.6f}")
    print()

    # 2. Load checkpoint weights and run a 1-NFE forward pass
    if not os.path.exists(CKPT_PATH):
        print(f"[WARNING] Checkpoint not found at {CKPT_PATH}. Skipping weight load.")
        return

    print(f"Loading weights from {CKPT_PATH}...")
    state_dict = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print("[SUCCESS] Checkpoint loaded with strict=True.")

    # Dummy 1-NFE timing test
    x_dummy = torch.randn(1, 3, 256, 256, device=device)
    t_dummy = torch.tensor([20], device=device, dtype=torch.long)

    # Wrap model so respaced step s in [0, 49] maps to original [0, 999] timestep
    wrapped_model = diffusion._wrap_model(model)

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = wrapped_model(x_dummy, t_dummy)
    torch.cuda.synchronize()

    # Timed single NFE
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        start_evt.record()
        out = wrapped_model(x_dummy, t_dummy)
        end_evt.record()
    torch.cuda.synchronize()

    # Timed single NFE
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        start_evt.record()
        out = model(x_dummy, diffusion._scale_timesteps(t_dummy))
        end_evt.record()
    torch.cuda.synchronize()

    print(f"[Forward Pass] Output shape: {tuple(out.shape)} (3 mean + 3 learned var channels)")
    print(f"[Single NFE Latency] {start_evt.elapsed_time(end_evt):.2f} ms")
    print(f"[Peak VRAM Allocated] {torch.cuda.max_memory_allocated(device) / (1024**2):.1f} MB")

if __name__ == "__main__":
    main()