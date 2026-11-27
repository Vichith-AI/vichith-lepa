"""Deterministic image I/O and colour-space conversion utilities."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Iterable

import numpy as np
import OpenImageIO as oiio


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] float array to sRGB [0, 1] per IEC 61966-2-1."""
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] float array to linear RGB [0, 1] per IEC 61966-2-1."""
    x = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def read_image_float(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read an image file via OpenImageIO as float32 HxWxC in [0, 1] (or HDR range)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing image file: {p}")
    inp = oiio.ImageInput.open(str(p))
    if inp is None:
        raise RuntimeError(f"OpenImageIO failed to open '{p}': {oiio.geterror()}")
    try:
        spec = inp.spec()
        pixels = inp.read_image(format=oiio.FLOAT)
        if pixels is None:
            raise RuntimeError(f"OpenImageIO failed to read pixels from '{p}': {inp.geterror()}")
        arr = np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, spec.nchannels)
        meta = {
            "width": int(spec.width),
            "height": int(spec.height),
            "channels": int(spec.nchannels),
            "colorspace": spec.get_string_attribute("oiio:ColorSpace", ""),
        }
        return arr, meta
    finally:
        inp.close()


def write_png_deterministic(path: str | Path, array: np.ndarray, bit_depth: int = 8) -> None:
    """Write an HxW or HxWxC float array in [0, 1] to PNG deterministically via OpenImageIO."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    arr = np.clip(arr, 0.0, 1.0)

    if bit_depth == 16:
        dtype = oiio.UINT16
        data = np.round(arr * 65535.0).astype(np.uint16)
    else:
        dtype = oiio.UINT8
        data = np.round(arr * 255.0).astype(np.uint8)

    spec = oiio.ImageSpec(w, h, c, dtype)
    spec.attribute("png:compressionLevel", 1)
    out = oiio.ImageOutput.create(str(p))
    if out is None:
        raise RuntimeError(f"OpenImageIO failed to create output for '{p}': {oiio.geterror()}")
    try:
        if not out.open(str(p), spec):
            raise RuntimeError(f"OpenImageIO failed to open '{p}' for writing: {out.geterror()}")
        if not out.write_image(np.ascontiguousarray(data)):
            raise RuntimeError(f"OpenImageIO failed to write '{p}': {out.geterror()}")
    finally:
        out.close()


def image_dimensions(path: str | Path) -> tuple[int, int]:
    """Inspect image width and height without loading full pixel data."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing image file: {p}")
    inp = oiio.ImageInput.open(str(p))
    if inp is None:
        raise RuntimeError(f"OpenImageIO failed to open '{p}': {oiio.geterror()}")
    try:
        spec = inp.spec()
        return int(spec.width), int(spec.height)
    finally:
        inp.close()


def elapsed_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)
