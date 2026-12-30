"""Image preprocessing, fast RAM-cached uint8 GPU batch augmentation, and tiling helpers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def pil_to_uint8_tensor(img: Image.Image, img_size: int = 224):
    """Resize a PIL image once via BICUBIC and return contiguous uint8 tensor (3, H, W)."""
    import torch

    rgb = img.convert("RGB")
    if rgb.size != (img_size, img_size):
        rgb = rgb.resize((img_size, img_size), Image.BICUBIC)
    arr = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def build_image_tensor_cache(
    samples,
    img_size: int = 224,
    cache: Optional[Dict[str, object]] = None,
    desc: Optional[str] = None,
) -> Dict[str, object]:
    """Preload unique images as resized uint8 (3, H, W) tensors in RAM (eliminates per-epoch CPU PIL bottleneck)."""
    out: Dict[str, object] = cache if cache is not None else {}
    missing = []
    seen = set()
    for s in samples:
        key = s.image_path or s.image_id
        if key not in out and key not in seen:
            seen.add(key)
            missing.append((key, s))
    if not missing:
        return out
    it = missing
    if desc and len(missing) >= 64:
        from tqdm.auto import tqdm

        it = tqdm(missing, desc=desc, leave=False)
    for key, s in it:
        out[key] = pil_to_uint8_tensor(s.load_image(), img_size=img_size)
    return out


def gpu_batch_transform(
    imgs_uint8,
    train: bool = False,
    flip_p: float = 0.5,
    vflip_p: float = 0.0,
    rot90: bool = False,
    brightness: float = 0.15,
    contrast: float = 0.15,
    saturation: float = 0.10,
    noise_std: float = 0.0,
):
    """Vectorized device-side augmentation + ImageNet normalization on (B, 3, H, W) uint8/float tensor.

    Set `vflip_p=0.5, rot90=True` for strictly top-down nadir UAV imagery (D4 dihedral group = 8x exact
    count-preserving views, zero cropping). Keep defaults (`vflip_p=0.0, rot90=False`) for oblique drone scenes.
    """
    import torch

    x = imgs_uint8.to(dtype=torch.float32)
    if imgs_uint8.dtype == torch.uint8:
        x = x.div_(255.0)
    bsz = x.shape[0]
    dev = x.device

    if train and bsz > 0:
        if flip_p > 0.0:
            flip_mask = torch.rand(bsz, 1, 1, 1, device=dev) < flip_p
            x = torch.where(flip_mask, x.flip(-1), x)
        if vflip_p > 0.0:
            vflip_mask = torch.rand(bsz, 1, 1, 1, device=dev) < vflip_p
            x = torch.where(vflip_mask, x.flip(-2), x)
        if rot90:
            k_vals = torch.randint(0, 4, (bsz,), device=dev)
            for k in (1, 2, 3):
                m = k_vals == k
                if m.any():
                    x[m] = torch.rot90(x[m], k=k, dims=(-2, -1))
        if brightness > 0.0:
            bf = 1.0 + (torch.rand(bsz, 1, 1, 1, device=dev) * 2.0 - 1.0) * brightness
            x = (x * bf).clamp_(0.0, 1.0)
        if contrast > 0.0:
            cf = 1.0 + (torch.rand(bsz, 1, 1, 1, device=dev) * 2.0 - 1.0) * contrast
            mean_sp = x.mean(dim=(-2, -1), keepdim=True)
            x = ((x - mean_sp) * cf + mean_sp).clamp_(0.0, 1.0)
        if saturation > 0.0:
            sf = 1.0 + (torch.rand(bsz, 1, 1, 1, device=dev) * 2.0 - 1.0) * saturation
            lum = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
            x = ((x - lum) * sf + lum).clamp_(0.0, 1.0)
        if noise_std > 0.0:
            x = (x + torch.randn_like(x) * noise_std).clamp_(0.0, 1.0)

    mean = torch.tensor(_IMAGENET_MEAN, dtype=x.dtype, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, dtype=x.dtype, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


def build_eval_transform(img_size: int = 224):
    """Standard ImageNet-normalized evaluation transform."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def build_train_transform(img_size: int = 224):
    """Conservative augmentation safe for counting & flood semantics (no destructive crops!)."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ]
    )


def tile_image(img: Image.Image, grid: Tuple[int, int] = (2, 2), overlap: float = 0.05) -> List[Image.Image]:
    """Split a high-resolution aerial image into overlapping tiles for small-object retention."""
    w, h = img.size
    gx, gy = grid
    step_x = w / gx
    step_y = h / gy
    pad_x = step_x * overlap
    pad_y = step_y * overlap
    tiles: List[Image.Image] = []
    for iy in range(gy):
        for ix in range(gx):
            left = max(0, int(round(ix * step_x - pad_x)))
            top = max(0, int(round(iy * step_y - pad_y)))
            right = min(w, int(round((ix + 1) * step_x + pad_x)))
            bottom = min(h, int(round((iy + 1) * step_y + pad_y)))
            tiles.append(img.crop((left, top, right, bottom)))
    return tiles
