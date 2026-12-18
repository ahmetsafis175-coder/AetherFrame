"""Optical flow.

AetherFlow is our own coarse-to-fine dense Lucas-Kanade estimator:
  * Gaussian pyramid, optional global-motion seed via phase correlation (game cameras mostly pan),
  * iterative warping with gradient averaging,
  * confidence from the structure tensor's smallest eigenvalue: flat regions borrow flow from
    textured neighbours (confidence-weighted smoothing) and outliers are removed by a median step.

Convention everywhere: flow F(x) is the displacement so that  A(x) ~= B(x + F(x)).
DISFlow wraps OpenCV's DIS as a speed/quality baseline for the benchmark.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img_bgr_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)


_grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def grid(h: int, w: int):
    key = (h, w)
    if key not in _grid_cache:
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        _grid_cache[key] = (gx, gy)
    return _grid_cache[key]


def warp(img: np.ndarray, flow: np.ndarray, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Backward warp: out(x) = img(x + flow(x))."""
    h, w = flow.shape[:2]
    gx, gy = grid(h, w)
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], interp, borderMode=cv2.BORDER_REPLICATE)


def global_shift(a: np.ndarray, b: np.ndarray, size=(160, 96)):
    """Dominant translation a->b (in full-res px) and its confidence via phase correlation."""
    h, w = a.shape
    sa = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
    win = cv2.createHanningWindow(size, cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(sa, sb, win)
    return dx * w / size[0], dy * h / size[1], float(resp)


class AetherFlow:
    name = "aether"

    def __init__(self, levels: int = 5, sigma: float = 2.0, reg: float = 1e-3, conf_k: float = 4e-3,
                 smooth_sigma: float = 2.0, max_step: float = 2.5, global_init: bool = True,
                 min_coarse: int = 20, iters_fine: int = 2, iters_coarse: int = 4,
                 block_init: bool = False, bm_width: int = 100, bm_radius: int = 7, bm_block: int = 7,
                 bm_lambda: float = 0.004):
        self.levels, self.sigma, self.reg, self.conf_k = levels, sigma, reg, conf_k
        self.smooth_sigma, self.max_step, self.global_init = smooth_sigma, max_step, global_init
        self.min_coarse, self.iters_fine, self.iters_coarse = min_coarse, iters_fine, iters_coarse
        self.block_init, self.bm_width, self.bm_radius, self.bm_block, self.bm_lambda = (
            block_init, bm_width, bm_radius, bm_block, bm_lambda)

    # ---- one LK refinement at a pyramid level -------------------------------------------------
    def _step(self, a, b, flow):
        bw = warp(b, flow)
        ix = 0.5 * (cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125) + cv2.Sobel(bw, cv2.CV_32F, 1, 0, ksize=3, scale=0.125))
        iy = 0.5 * (cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125) + cv2.Sobel(bw, cv2.CV_32F, 0, 1, ksize=3, scale=0.125))
        it = bw - a
        s = cv2.GaussianBlur(np.dstack([ix * ix, ix * iy, iy * iy, -ix * it, -iy * it]), (0, 0), self.sigma)
        sxx, sxy, syy, bx, by = (s[..., k] for k in range(5))
        det0 = sxx * syy - sxy * sxy
        tr = sxx + syy
        lam_min = 0.5 * (tr - np.sqrt(np.maximum(tr * tr - 4 * det0, 0)))
        conf = lam_min / (lam_min + self.conf_k)
        sxx = sxx + self.reg
        syy = syy + self.reg
        det = sxx * syy - sxy * sxy
        du = (syy * bx - sxy * by) / det
        dv = (sxx * by - sxy * bx) / det
        du = np.clip(du, -self.max_step, self.max_step)
        dv = np.clip(dv, -self.max_step, self.max_step)
        flow = flow + np.dstack([du, dv]).astype(np.float32)
        # confidence-weighted smoothing: low-confidence pixels take more of their neighbours' flow
        cw = conf + 1e-3
        fs = cv2.GaussianBlur(np.dstack([flow[..., 0] * cw, flow[..., 1] * cw, cw]), (0, 0), self.smooth_sigma)
        sm = fs[..., :2] / fs[..., 2:3]
        m = (1.0 - conf)[..., None] * 0.85
        flow = (1 - m) * flow + m * sm
        for k in range(2):  # outlier removal
            flow[..., k] = cv2.medianBlur(np.ascontiguousarray(flow[..., k]), 3)
        return flow.astype(np.float32)

    @staticmethod
    def _block_match(a, b, radius, block, prior, lam):
        """Exhaustive block matching at a coarse level: every block picks its own best displacement, so
        layers moving at different speeds (parallax, game objects) each get a correct starting point."""
        h, w = a.shape
        pad = radius
        bp = cv2.copyMakeBorder(b, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        best = np.full((h, w), 1e9, np.float32)
        fx = np.zeros((h, w), np.float32)
        fy = np.zeros((h, w), np.float32)
        px, py = prior
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                cost = cv2.boxFilter(np.abs(a - bp[pad + dy:pad + dy + h, pad + dx:pad + dx + w]), -1, (block, block))
                cost += lam * (abs(dx - px) + abs(dy - py))
                m = cost < best
                best[m] = cost[m]
                fx[m] = dx
                fy[m] = dy
        flow = np.dstack([fx, fy])
        for k in range(2):
            flow[..., k] = cv2.medianBlur(np.ascontiguousarray(flow[..., k]), 3)
        return flow

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        h, w = a.shape
        n = max(1, min(self.levels, int(np.log2(min(h, w) / self.min_coarse)) + 1))
        bm_lvl = None
        if self.block_init:
            bm_lvl = next((l for l in range(n) if (w >> l) <= self.bm_width), n - 1)
        pa, pb = [a], [b]
        for _ in range(n - 1):
            pa.append(cv2.pyrDown(pa[-1]))
            pb.append(cv2.pyrDown(pb[-1]))

        flow = None
        start = bm_lvl if bm_lvl is not None else n - 1
        for lvl in range(start, -1, -1):
            la, lb = pa[lvl], pb[lvl]
            lh, lw = la.shape
            if flow is None:
                flow = np.zeros((lh, lw, 2), np.float32)
                prior = (0.0, 0.0)
                if self.global_init:
                    dx, dy, resp = global_shift(a, b)
                    if resp > 0.12 and (abs(dx) > 1 or abs(dy) > 1):
                        prior = (dx / (2 ** lvl), dy / (2 ** lvl))
                        flow[..., 0], flow[..., 1] = prior
                if bm_lvl is not None:
                    flow = self._block_match(la, lb, self.bm_radius, self.bm_block, prior, self.bm_lambda)
            else:
                flow = cv2.resize(flow, (lw, lh), interpolation=cv2.INTER_LINEAR) * 2.0
            iters = self.iters_fine + min(lvl, self.iters_coarse - self.iters_fine)
            for _ in range(iters):
                flow = self._step(la, lb, flow)
        return flow


class DISFlow:
    """OpenCV DIS - baseline only (not our engine)."""

    def __init__(self, preset: str = "medium"):
        p = {"ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
             "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM}[preset]
        self.name = f"dis-{preset}"
        self.dis = cv2.DISOpticalFlow_create(p)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a8 = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
        b8 = np.clip(b * 255 + 0.5, 0, 255).astype(np.uint8)
        return self.dis.calc(a8, b8, None).astype(np.float32)


def make_flow(name: str):
    if name == "aether":
        return AetherFlow()
    if name.startswith("dis"):
        return DISFlow(name.split("-")[1] if "-" in name else "medium")
    raise ValueError(f"unknown flow backend {name}")
