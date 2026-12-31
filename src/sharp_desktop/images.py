"""Image helpers that do not depend on any 3D engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener(thumbnails=False)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".heic", ".heif", ".tiff", ".tif", ".webp"})
THUMBNAIL_SIZE = (360, 240)


def to_rgb8(image: Image.Image) -> Image.Image:
    """Convert any Pillow mode to 8-bit RGB without losing its brightness range."""
    if image.mode == "RGB":
        return image
    if image.mode.startswith("I"):
        # Pillow clips 16-bit values to 255 instead of scaling them.
        values = np.asarray(image).astype(np.int64)
        if values.max(initial=0) > 255:
            values = values >> 8
        return Image.fromarray(values.clip(0, 255).astype(np.uint8)).convert("RGB")
    if image.mode == "F":
        raise ValueError("32-bit float images are not supported. Save the image as 8-bit first.")
    return image.convert("RGB")


def to_rgb_array(frame: np.ndarray) -> np.ndarray:
    """Normalize a decoded frame to a contiguous three-channel array."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = frame[:, :, None]
    if frame.ndim != 3 or frame.shape[2] == 0:
        raise ValueError(f"Unsupported frame shape: {frame.shape}")
    if frame.shape[2] < 3:
        frame = np.repeat(frame[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(frame[:, :, :3])


def save_as_upright_png(source: Path, target: Path) -> None:
    """Convert an image file to PNG, applying its EXIF orientation."""
    with Image.open(source) as image:
        upright = ImageOps.exif_transpose(image)
        if upright.mode != "RGBA":
            upright = to_rgb8(upright)
        upright.save(target, "PNG")


def save_thumbnail(pixels: np.ndarray, path: Path) -> None:
    """Save a small JPEG version of an 8-bit RGB array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    thumbnail = Image.fromarray(to_rgb_array(pixels))
    thumbnail.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
    thumbnail.save(path, "JPEG", quality=84, optimize=True)


def verify_image(path: Path) -> None:
    """Raise if a file is not a complete, readable image."""
    with Image.open(path) as image:
        image.verify()
