"""Prepare images for classification."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_image(path: Path, size: int = 224) -> Image.Image:
    with Image.open(path) as image:
        rgb_image = image.convert("RGB")
        return ImageOps.fit(
            rgb_image,
            (size, size),
            method=Image.Resampling.BILINEAR,
        )


def image_to_array(image: Image.Image) -> NDArray[np.float32]:
    """Return RGB pixels as a contiguous float32 array shaped (channels, height, width)."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def normalize_imagenet(array: NDArray[np.float32]) -> NDArray[np.float32]:
    """Normalize a scaled RGB array using ImageNet channel statistics."""
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError("expected an array shaped (3, height, width)")
    if array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError("expected finite float32 values")
    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("expected pixel values scaled to [0, 1]")

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return (array - mean) / std
