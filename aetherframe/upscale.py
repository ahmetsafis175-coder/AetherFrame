"""Upscaling and sharpening.

Phase 1 uses classical, well-understood building blocks that run everywhere:
  * Lanczos resampling (or bicubic) to the target size
  * CAS-style contrast-adaptive sharpening: sharpen strength adapts to local contrast, so flat
    areas and already-hard edges are not over-sharpened (no halos / noise amplification)
A learned super-resolution network (same training pipeline as AetherNet) is the phase-2 step.
"""
from __future__ import annotations

import cv2
import numpy as np


def cas_sharpen(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Contrast-adaptive sharpening on uint8 BGR. strength in [0,1]."""
    if strength <= 0:
        return img
    f = img.astype(np.float32) / 255.0
    p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    c = f
    n, s = p[:-2, 1:-1], p[2:, 1:-1]
    w, e = p[1:-1, :-2], p[1:-1, 2:]
    mn = np.minimum.reduce([c, n, s, w, e])
    mx = np.maximum.reduce([c, n, s, w, e])
    # adaptive amount: strong where there is headroom, weak near clipping (AMD CAS idea)
    amp = np.sqrt(np.clip(np.minimum(mn, 1.0 - mx) / np.maximum(mx, 1e-3), 0, 1))
    peak = -1.0 / (8.0 - 3.0 * strength)  # strength 0 -> -1/8, strength 1 -> -1/5
    wgt = amp * peak
    out = (c + wgt * (n + s + w + e)) / (1.0 + 4.0 * wgt)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def upscale(img: np.ndarray, scale: float = 2.0, method: str = "lanczos", sharpen: float = 0.5) -> np.ndarray:
    interp = {"lanczos": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}[method]
    h, w = img.shape[:2]
    out = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=interp)
    return cas_sharpen(out, sharpen)
