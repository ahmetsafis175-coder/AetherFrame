"""AetherNet - our own small convolutional network, written and trained from scratch in NumPy.

Role: it does NOT hallucinate a frame from nothing. It receives the two flow-warped frames plus
the engine's occlusion cues and decides, per pixel, how to blend them and what residual to add:

    out = static * src + (1 - static) * ( alpha * i0w + (1 - alpha) * i1w + 0.1 * residual )
    alpha = sigmoid( logit(base_alpha) + delta )

Network input: 15 channels (see interp.Features.stack). Layers: 3x3 conv (15->H), 3x3 conv dilation 2
(H->H), 3x3 conv (H->4); receptive field 9x9. Initialised so that the untrained net equals the
hand-written baseline blend, so training can only refine it.

Pure NumPy keeps this phase dependency-free and lets us verify gradients and results here; the
same weights (.npz) are what the GPU port (phase 2) will load.
"""
from __future__ import annotations

import numpy as np

CIN = 15
HALO = 4  # receptive-field radius


def _im2col(x: np.ndarray, dil: int) -> np.ndarray:
    n, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (dil, dil), (dil, dil), (0, 0)))
    cols = np.empty((n, h, w, 9, c), x.dtype)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y0, x0 = dil + dy * dil, dil + dx * dil
            cols[:, :, :, k, :] = xp[:, y0:y0 + h, x0:x0 + w, :]
            k += 1
    return cols.reshape(n * h * w, 9 * c)


def _col2im(dcols: np.ndarray, shape, dil: int) -> np.ndarray:
    n, h, w, c = shape
    d = dcols.reshape(n, h, w, 9, c)
    dxp = np.zeros((n, h + 2 * dil, w + 2 * dil, c), dcols.dtype)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y0, x0 = dil + dy * dil, dil + dx * dil
            dxp[:, y0:y0 + h, x0:x0 + w, :] += d[:, :, :, k, :]
            k += 1
    return dxp[:, dil:dil + h, dil:dil + w, :]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class AetherNet:
    def __init__(self, hidden: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.dil = (1, 2, 1)
        dims = [(CIN, hidden), (hidden, hidden), (hidden, 4)]
        self.p: dict[str, np.ndarray] = {}
        for i, (ci, co) in enumerate(dims):
            scale = np.sqrt(2.0 / (9 * ci)) * (0.02 if i == 2 else 1.0)
            self.p[f"w{i}"] = (rng.standard_normal((9 * ci, co)) * scale).astype(np.float32)
            self.p[f"b{i}"] = np.zeros(co, np.float32)

    @property
    def n_params(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    # ---- forward / backward through the convolutional trunk --------------------------------
    def _trunk(self, x, cache=None):
        h = x
        for i in range(3):
            n, hh, ww, c = h.shape
            cols = _im2col(h, self.dil[i])
            z = cols @ self.p[f"w{i}"] + self.p[f"b{i}"]
            if cache is not None:
                cache.append((cols, h.shape, z))
            z = z.reshape(n, hh, ww, -1)
            h = np.where(z > 0, z, 0.1 * z) if i < 2 else z
        return h

    def _trunk_backward(self, dout, cache):
        grads = {}
        d = dout
        for i in (2, 1, 0):
            cols, shape, z = cache[i]
            n, hh, ww, _ = shape
            d = d.reshape(-1, d.shape[-1])
            if i < 2:
                d = d * np.where(z > 0, 1.0, 0.1).astype(np.float32)
            grads[f"w{i}"] = cols.T @ d
            grads[f"b{i}"] = d.sum(0)
            if i > 0:
                d = _col2im(d @ self.p[f"w{i}"].T, shape, self.dil[i]).astype(np.float32)
        return grads

    # ---- compose --------------------------------------------------------------------------
    @staticmethod
    def _compose(x, out):
        i0, i1, src = x[..., 0:3], x[..., 3:6], x[..., 12:15]
        st = x[..., 11:12]
        base = np.clip(x[..., 10:11], 0.02, 0.98)
        alpha = _sigmoid(np.log(base / (1 - base)) + out[..., 0:1])
        mix = alpha * i0 + (1 - alpha) * i1 + 0.1 * out[..., 1:4]
        return st * src + (1 - st) * mix, alpha, mix

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x: (N,H,W,15) or (H,W,15) float32 -> (.., 3) float32 in [0,1]."""
        single = x.ndim == 3
        xb = x[None] if single else x
        out = self._trunk(xb.astype(np.float32))
        pred = np.clip(self._compose(xb, out)[0], 0, 1)
        return pred[0] if single else pred

    def predict_tiled(self, x: np.ndarray, band: int = 96) -> np.ndarray:
        """Full-frame inference in row bands with a halo, bounding memory (works at 1080p+)."""
        H = x.shape[0]
        res = np.empty((H, x.shape[1], 3), np.float32)
        for r0 in range(0, H, band):
            r1 = min(H, r0 + band)
            lo, hi = max(0, r0 - HALO), min(H, r1 + HALO)
            res[r0:r1] = self.predict(x[lo:hi])[r0 - lo:r0 - lo + (r1 - r0)]
        return res

    # ---- training -------------------------------------------------------------------------
    def loss_grad(self, x: np.ndarray, gt: np.ndarray, margin: int = HALO):
        """Charbonnier loss on the interior (excluding `margin` px, where zero padding differs)."""
        cache: list = []
        out = self._trunk(x, cache)
        pred, alpha, mix = self._compose(x, out)
        diff = pred - gt
        eps = 1e-3
        root = np.sqrt(diff * diff + eps * eps)
        m = np.zeros_like(diff)
        m[:, margin:-margin, margin:-margin, :] = 1.0
        loss = float((root * m).sum() / m.sum())
        dpred = (diff / root) * m / m.sum()

        st = x[..., 11:12]
        dmix = (1 - st) * dpred
        dout = np.empty_like(out)
        dalpha = (dmix * (x[..., 0:3] - x[..., 3:6])).sum(-1, keepdims=True)
        dout[..., 0:1] = dalpha * alpha * (1 - alpha)
        dout[..., 1:4] = 0.1 * dmix
        return loss, self._trunk_backward(dout, cache)

    # ---- io -------------------------------------------------------------------------------
    def save(self, path: str, meta: dict | None = None):
        np.savez(path, hidden=self.hidden, cin=CIN, **self.p, **{f"meta_{k}": v for k, v in (meta or {}).items()})

    @classmethod
    def load(cls, path: str) -> "AetherNet":
        z = np.load(path)
        net = cls(hidden=int(z["hidden"]))
        for k in net.p:
            net.p[k] = z[k].astype(np.float32)
        return net


class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr=2e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads, lr=None):
        self.t += 1
        lr = lr or self.lr
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.params[k] -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(np.float32)
