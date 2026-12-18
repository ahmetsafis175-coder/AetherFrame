"""AETHERFRAME frame generator.

Given two consecutive rendered frames f0, f1 and a time t in (0,1) it synthesises the frame at
time t:

  1. bidirectional flow F01, F10 (at a reduced "flow resolution" for speed)
  2. flow projection: both flow fields are soft-max splatted to time t, so every pixel of the
     new frame gets flows t->0 and t->1; moving foreground wins over background through the
     splat weights (photometric agreement + motion magnitude), holes are filled by push-pull
  3. backward warp of f0 and f1 at full resolution
  4. occlusion reasoning from forward/backward flow consistency
  5. blend (hand-written baseline, or AetherNet refinement when a model is supplied)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .flow import grid, make_flow, to_gray, warp


# ------------------------------------------------------------------------------------------
def softmax_splat(values: np.ndarray, weight: np.ndarray, disp: np.ndarray, num: np.ndarray, den: np.ndarray):
    """Bilinear forward-splat `values*weight` (h,w,C) to x+disp, accumulating into num (h*w,C), den (h*w)."""
    h, w, c = values.shape
    gx, gy = grid(h, w)
    tx, ty = gx + disp[..., 0], gy + disp[..., 1]
    x0, y0 = np.floor(tx), np.floor(ty)
    fx, fy = tx - x0, ty - y0
    x0 = x0.astype(np.int32)
    y0 = y0.astype(np.int32)
    vw = (values * weight[..., None]).reshape(-1, c)
    wf = weight.ravel()
    for dx, dy, bw in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = ((xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)).ravel()
        idx = (yi * w + xi).ravel()[ok]
        b = bw.ravel()[ok]
        den += np.bincount(idx, weights=wf[ok] * b, minlength=h * w).astype(np.float32)
        for k in range(c):
            num[:, k] += np.bincount(idx, weights=vw[ok, k] * b, minlength=h * w).astype(np.float32)


def push_pull(field: np.ndarray, valid: np.ndarray, levels: int = 6) -> np.ndarray:
    """Fill invalid pixels of `field` (h,w,C) from valid neighbours with a normalised pyramid."""
    m = valid.astype(np.float32)
    nums, dens = [field * m[..., None]], [m]
    for _ in range(levels):
        if min(nums[-1].shape[:2]) < 4:
            break
        nums.append(cv2.pyrDown(nums[-1]))
        dens.append(cv2.pyrDown(dens[-1]))
    est = nums[-1] / np.maximum(dens[-1], 1e-6)[..., None]
    for lvl in range(len(nums) - 2, -1, -1):
        up = cv2.resize(est, (nums[lvl].shape[1], nums[lvl].shape[0]), interpolation=cv2.INTER_LINEAR)
        conf = np.clip(dens[lvl] * 4.0, 0, 1)[..., None]
        est = conf * (nums[lvl] / np.maximum(dens[lvl], 1e-6)[..., None]) + (1 - conf) * up
    return est.astype(np.float32)


def static_mask(f0: np.ndarray, f1: np.ndarray, thr: int = 3, feather: float = 0.7) -> np.ndarray:
    """1.0 where both frames are (nearly) pixel-identical: HUD, crosshair, letterbox, menus."""
    diff = np.abs(f0.astype(np.int16) - f1.astype(np.int16)).max(axis=2)
    m = (diff <= thr).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), feather) if feather > 0 else m


# ------------------------------------------------------------------------------------------
@dataclass
class Flows:
    f01: np.ndarray
    f10: np.ndarray
    g0: np.ndarray
    g1: np.ndarray


@dataclass
class Features:
    """Everything the blend stage needs, at output resolution (H, W)."""
    i0w: np.ndarray       # f0 warped to time t, float32 [0,1] BGR
    i1w: np.ndarray
    c0: np.ndarray        # flow-consistency residuals (flow-res px, upsampled)
    c1: np.ndarray
    d: np.ndarray         # mean abs difference of the two warped frames
    t: float
    base_alpha: np.ndarray  # hand-written weight of i0w in the blend
    static: np.ndarray      # 1.0 where the screen is unchanged between f0 and f1 (HUD etc.)
    src: np.ndarray         # f0 as float32 [0,1]

    def stack(self) -> np.ndarray:
        """(H,W,15) network input: i0w(3) i1w(3) c0 c1 d t base_alpha static src(3)."""
        h, w = self.d.shape
        return np.dstack([self.i0w, self.i1w, np.minimum(self.c0, 8) / 4, np.minimum(self.c1, 8) / 4,
                          self.d * 4, np.full((h, w), self.t, np.float32), self.base_alpha, self.static,
                          self.src]).astype(np.float32)


class FrameGenerator:
    def __init__(self, flow="aether", flow_scale: float = 0.5, net=None, splat_alpha: float = 10.0,
                 splat_gamma: float = 0.02, occl_sigma: float = 3.0, warp_interp: int = cv2.INTER_LINEAR):
        self.flow = make_flow(flow) if isinstance(flow, str) else flow
        self.flow_scale = flow_scale
        self.net = net
        self.splat_alpha, self.splat_gamma, self.occl_sigma = splat_alpha, splat_gamma, occl_sigma
        self.warp_interp = warp_interp

    # -- step 1 ---------------------------------------------------------------------------
    def estimate_flows(self, f0: np.ndarray, f1: np.ndarray) -> Flows:
        h, w = f0.shape[:2]
        fw, fh = max(32, int(round(w * self.flow_scale))), max(32, int(round(h * self.flow_scale)))
        if (fw, fh) != (w, h):
            s0 = cv2.resize(f0, (fw, fh), interpolation=cv2.INTER_AREA)
            s1 = cv2.resize(f1, (fw, fh), interpolation=cv2.INTER_AREA)
        else:
            s0, s1 = f0, f1
        g0, g1 = to_gray(s0), to_gray(s1)
        return Flows(self.flow(g0, g1), self.flow(g1, g0), g0, g1)

    # -- steps 2-4 ------------------------------------------------------------------------
    def prepare(self, f0: np.ndarray, f1: np.ndarray, t: float, flows: Flows | None = None) -> Features:
        H, W = f0.shape[:2]
        fl = flows or self.estimate_flows(f0, f1)
        f01, f10 = fl.f01, fl.f10
        h, w = f01.shape[:2]
        gx, gy = grid(h, w)

        err0 = np.abs(fl.g0 - warp(fl.g1, f01))
        err1 = np.abs(fl.g1 - warp(fl.g0, f10))
        z0 = -self.splat_alpha * err0 + self.splat_gamma * np.linalg.norm(f01, axis=2)
        z1 = -self.splat_alpha * err1 + self.splat_gamma * np.linalg.norm(f10, axis=2)
        zmax = max(float(z0.max()), float(z1.max()))
        w0, w1 = np.exp(z0 - zmax).astype(np.float32), np.exp(z1 - zmax).astype(np.float32)

        num = np.zeros((h * w, 4), np.float32)
        den = np.zeros(h * w, np.float32)
        v0 = np.concatenate([-t * f01, (1 - t) * f01], axis=2)
        softmax_splat(v0, w0, t * f01, num, den)
        v1 = np.concatenate([t * f10, -(1 - t) * f10], axis=2)
        softmax_splat(v1, w1, (1 - t) * f10, num, den)

        valid = (den > 1e-4 * float(np.exp(-3.0))).reshape(h, w)
        ft = (num / np.maximum(den, 1e-12)[:, None]).reshape(h, w, 4)
        if not valid.all():
            ft = push_pull(ft, valid)
        ft0, ft1 = ft[..., :2], ft[..., 2:]

        # occlusion cues: does the flow at the sampled source point agree with the projected one?
        c0 = np.linalg.norm(warp(f01, ft0) - (ft1 - ft0), axis=2)
        c1 = np.linalg.norm(warp(f10, ft1) - (ft0 - ft1), axis=2)

        def up_flow(f):
            if (w, h) == (W, H):
                return f
            return cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) * np.array([W / w, H / h], np.float32)

        def up_map(m):
            return m if (w, h) == (W, H) else cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)

        i0w = warp(f0.astype(np.float32) * (1 / 255.0), up_flow(ft0), self.warp_interp)
        i1w = warp(f1.astype(np.float32) * (1 / 255.0), up_flow(ft1), self.warp_interp)
        c0u, c1u = up_map(c0), up_map(c1)
        d = np.abs(i0w - i1w).mean(axis=2)

        s2 = self.occl_sigma ** 2
        wa = (1 - t) * np.exp(-(c0u ** 2) / s2)
        wb = t * np.exp(-(c1u ** 2) / s2)
        base_alpha = ((wa + 1e-4 * (1 - t)) / (wa + wb + 1e-4)).astype(np.float32)
        src = f0.astype(np.float32) * (1 / 255.0)
        return Features(i0w, i1w, c0u.astype(np.float32), c1u.astype(np.float32), d.astype(np.float32), float(t),
                        base_alpha, static_mask(f0, f1).astype(np.float32), src)

    # -- step 5 ---------------------------------------------------------------------------
    def blend(self, feat: Features) -> np.ndarray:
        if self.net is not None:
            out = self.net.predict_tiled(feat.stack())
        else:
            a = feat.base_alpha[..., None]
            out = a * feat.i0w + (1 - a) * feat.i1w
            sm = feat.static[..., None]
            out = sm * feat.src + (1 - sm) * out
        return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def interpolate(self, f0: np.ndarray, f1: np.ndarray, t: float = 0.5, flows: Flows | None = None) -> np.ndarray:
        if t <= 0:
            return f0.copy()
        if t >= 1:
            return f1.copy()
        return self.blend(self.prepare(f0, f1, t, flows))

    @staticmethod
    def is_cut(f0: np.ndarray, f1: np.ndarray, thr: float = 0.18) -> bool:
        """Scene cut / loading-screen switch detector: interpolating across a cut would only ghost."""
        a = cv2.resize(f0, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        b = cv2.resize(f1, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        return float(np.abs(a - b).mean()) / 255.0 > thr

    def interpolate_multi(self, f0: np.ndarray, f1: np.ndarray, n_between: int) -> list[np.ndarray]:
        """n_between new frames between f0 and f1 (flows are computed once)."""
        if self.is_cut(f0, f1):
            return [f0.copy() for _ in range(n_between)]
        fl = self.estimate_flows(f0, f1)
        return [self.interpolate(f0, f1, k / (n_between + 1), fl) for k in range(1, n_between + 1)]
