# src/dataset.py
"""
Deterministic dataset loader for CelebA-HQ faces and RePaint inpainting masks. 
Enforce strict validation/test split separation and normalizes RGB images to
[-1.0, 1.0], and binary masks to {0.0, 1.0} for diffusion model input.

Uses native RePaint folder names ('thick', 'genhalf', 'ex64', 'thin') 
and enforces strict validation/test split separation.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "data" / "datasets"

# Native RePaint mask categories
VALID_MASKS = ["thick", "genhalf", "ex64", "thin", "ev2li", "nn2"]


class RePaintInpaintingDataset(Dataset):
    """
    Deterministic paired dataset of (gt_image, mask, sample_id).
    - gt:   FloatTensor of shape (3, 256, 256) in [-1, 1]
    - mask: FloatTensor of shape (1, 256, 256) in {0.0, 1.0}
            where 1.0 = known pixel (keep), 0.0 = missing pixel (inpaint)
    """

    def __init__(
        self,
        mask_type: str = "thick",
        split: str = "val",
        max_samples: Optional[int] = None,
        data_root: Optional[Path] = None,
    ):
        super().__init__()
        if mask_type not in VALID_MASKS:
            raise ValueError(
                f"Unknown mask_type '{mask_type}'. Choose from {VALID_MASKS}"
            )
        if split not in ("val", "test"):
            raise ValueError("split must be 'val' or 'test'")
        
        self.mask_type = mask_type
        self.split = split
        base_dir = Path(data_root) if data_root else DATASETS_DIR

        self.mask_dir = base_dir / "gt_keep_masks" / mask_type
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")
        all_masks = sorted(self.mask_dir.glob("*.png"))


        # Resolve face directory (150 CelebA-HQ faces: 000000.png ... 000149.png)
        self.face_dir = base_dir / "celebahq"
        if not self.face_dir.exists():
            raise FileNotFoundError(
                f"CelebA-HQ directory not found: {self.face_dir}. Run `python scripts/setup_data.py` first."
            )
        all_faces = sorted(self.face_dir.glob("*.png"))
        if len(all_faces) < 150:
            raise RuntimeError(
                f"Expected 150 faces in {self.face_dir}, found {len(all_faces)}. Run `python scripts/setup_data.py`."
            )

        if split == "test":
            # Test split: 100 faces (000000..000099) paired 1-to-1 with 100 masks (000000..000099)
            face_list = all_faces[:100]
            mask_list = all_masks[:100]
        elif split == "val":
            # Validation split: 50 faces (000100..000149) paired with reversed masks (000099..000050)
            face_list = all_faces[100:150]
            mask_list = all_masks[::-1][:50]

        if max_samples is not None:
            face_list = face_list[:max_samples]
            mask_list = mask_list[:max_samples]

        self.pairs: List[Tuple[Path, Path]] = list(zip(face_list, mask_list))
        if len(self.pairs) == 0:
            raise RuntimeError(f"No valid (face, mask) pairs found for split={split}, mask={mask_type}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        face_path, mask_path = self.pairs[idx]

        # Load RGB image -> [-1, 1], shape (3, 256, 256)
        img_pil = Image.open(face_path).convert("RGB")
        if img_pil.size != (256, 256):
            img_pil = img_pil.resize((256, 256), Image.BICUBIC)
        img_np = np.array(img_pil, dtype=np.float32) / 127.5 - 1.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()

        # Load binary mask -> {0.0, 1.0}, shape (1, 256, 256)
        mask_pil = Image.open(mask_path).convert("L")
        if mask_pil.size != (256, 256):
            mask_pil = mask_pil.resize((256, 256), Image.NEAREST)
        mask_np = (np.array(mask_pil, dtype=np.float32) > 127.5).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).contiguous()

        return {
            "gt": img_tensor,
            "mask": mask_tensor,
            "name": face_path.stem,
            "mask_name": mask_path.stem,
            "mask_type": self.mask_type,
            "missing_ratio": float(1.0 - mask_tensor.mean().item()),
        }


# wrap dataset into standard PyTorch DataLoader (shuffle=False for reproducibility)
def get_dataloader(
    mask_type: str = "thick",
    split: str = "val",
    max_samples: Optional[int] = None,
    batch_size: int = 4,
) -> DataLoader:
    ds = RePaintInpaintingDataset(mask_type=mask_type, split=split, max_samples=max_samples)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)


if __name__ == "__main__":
    for m_type in VALID_MASKS[:4]:  # Test thick, genhalf, ex64, thin
        ds_val = RePaintInpaintingDataset(mask_type=m_type, split="val", max_samples=15)
        ds_test = RePaintInpaintingDataset(mask_type=m_type, split="test", max_samples=30)
        sample = ds_val[0]
        print(
            f"[Mask: {m_type:8s}] Val: {len(ds_val):2d} | Test: {len(ds_test):2d} | "
            f"GT shape: {tuple(sample['gt'].shape)} [{sample['gt'].min():.2f}, {sample['gt'].max():.2f}] | "
            f"Missing area: {sample['missing_ratio']*100:5.1f}%"
        )