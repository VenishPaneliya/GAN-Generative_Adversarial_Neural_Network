"""Helpers to turn generator output into PNGs. No TensorFlow import, so serving stays light."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def to_uint8(images: np.ndarray) -> np.ndarray:
    """Generator output in [-1, 1], shape (N, H, W, 1) or (N, H, W) -> uint8 (N, H, W)."""
    arr = np.asarray(images, dtype="float32")
    if arr.ndim == 4:
        arr = arr[..., 0]
    return np.clip((arr + 1.0) * 127.5, 0, 255).round().astype("uint8")


def make_grid(images: np.ndarray, rows: int, cols: int, padding: int = 2) -> np.ndarray:
    """Tile uint8 (N, H, W) images into one uint8 image. Empty cells stay black."""
    n, h, w = images.shape
    if n > rows * cols:
        raise ValueError(f"{n} images do not fit a {rows}x{cols} grid")
    grid = np.zeros(
        (rows * h + (rows + 1) * padding, cols * w + (cols + 1) * padding), dtype="uint8"
    )
    for i in range(n):
        r, c = divmod(i, cols)
        y = padding + r * (h + padding)
        x = padding + c * (w + padding)
        grid[y : y + h, x : x + w] = images[i]
    return grid


def png_bytes(image: np.ndarray, scale: int = 1) -> bytes:
    """Encode a uint8 (H, W) array as PNG, optionally upscaled with nearest-neighbour."""
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("expected a uint8 (H, W) array")
    pil = Image.fromarray(image)  # 2-D uint8 -> mode "L"
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
