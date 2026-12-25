"""Image preprocessing and optional high-res multi-crop tiling helpers."""

from __future__ import annotations

from typing import List, Tuple

from PIL import Image


def build_eval_transform(img_size: int = 224):
    """Standard ImageNet-normalized evaluation transform."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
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
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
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
