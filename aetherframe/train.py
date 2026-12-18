"""Build a dataset from synthetic scenes with the real engine in the loop and train AetherNet.

    python -m aetherframe.train --pairs 600 --steps 1500 --out models/aethernet_v1.npz

Every training sample is produced by the *actual* engine (flow -> projection -> warp -> cues), so the
net learns to fix the engine's real mistakes, not an idealised version of them.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .interp import FrameGenerator
from .net import Adam, AetherNet
from .synth import TEST_TEXTURES, TRAIN_TEXTURES, Scene

CROP = 96


def build_dataset(n_pairs: int, seed0: int, textures, speeds=(2, 4, 7, 10, 14, 18), pairs_per_seq: int = 6,
                  crops_per_pair: int = 3, flow_scale: float = 0.5, log=print):
    rng = np.random.default_rng(seed0)
    gen = FrameGenerator("aether", flow_scale=flow_scale)
    X, G = [], []
    n_seq = int(np.ceil(n_pairs / pairs_per_seq))
    t0 = time.time()
    for s in range(n_seq):
        speed = float(rng.choice(speeds))
        frames = Scene(seed0 * 1000 + s, speed=speed, textures=textures, n_frames=22).render(22)
        H, W = frames.shape[1:3]
        for _ in range(pairs_per_seq):
            g = int(rng.choice([2, 2, 2, 3, 4]))
            i = int(rng.integers(0, 22 - g))
            k = int(rng.integers(1, g))
            feat = gen.prepare(frames[i], frames[i + g], k / g)
            x = feat.stack()
            gt = frames[i + k].astype(np.float32) / 255.0
            base_err = np.abs(feat.base_alpha[..., None] * feat.i0w + (1 - feat.base_alpha[..., None]) * feat.i1w - gt).mean(-1)
            cands = [(int(rng.integers(0, H - CROP)), int(rng.integers(0, W - CROP))) for _ in range(10)]
            cands.sort(key=lambda p: -base_err[p[0]:p[0] + CROP, p[1]:p[1] + CROP].mean())
            picks = cands[:crops_per_pair - 1] + [cands[int(rng.integers(0, len(cands)))]]  # hard + one random
            for (y, x0) in picks:
                X.append(x[y:y + CROP, x0:x0 + CROP].astype(np.float16))
                G.append(gt[y:y + CROP, x0:x0 + CROP].astype(np.float16))
        if (s + 1) % 10 == 0:
            log(f"  dataset {s + 1}/{n_seq} sequences  ({time.time() - t0:.0f}s)")
    return np.stack(X), np.stack(G)


def psnr_from_loss_batch(net, X, G, bs=16):
    se, n = 0.0, 0
    for i in range(0, len(X), bs):
        x = X[i:i + bs].astype(np.float32)
        gt = G[i:i + bs].astype(np.float32)
        p = net.predict(x)
        d = (p - gt)[:, HALO_M:-HALO_M, HALO_M:-HALO_M]
        se += float((d ** 2).sum())
        n += d.size
    return float(10 * np.log10(1.0 / (se / n)))


HALO_M = 4


def baseline_psnr(X, G):
    base = np.clip(X[..., 10:11].astype(np.float32), 0.02, 0.98)
    st = X[..., 11:12].astype(np.float32)
    mix = base * X[..., 0:3].astype(np.float32) + (1 - base) * X[..., 3:6].astype(np.float32)
    p = st * X[..., 12:15].astype(np.float32) + (1 - st) * mix
    d = (p - G.astype(np.float32))[:, HALO_M:-HALO_M, HALO_M:-HALO_M]
    return float(10 * np.log10(1.0 / np.mean(d ** 2)))


def train(Xtr, Gtr, Xva, Gva, steps=1500, batch=12, lr=3e-3, hidden=24, seed=0, patch=64, log=print):
    net = AetherNet(hidden=hidden, seed=seed)
    opt = Adam(net.p, lr=lr)
    rng = np.random.default_rng(seed)
    log(f"AetherNet: {net.n_params} parameters; train crops {len(Xtr)}, val crops {len(Xva)}")
    log(f"  baseline (hand-written blend) val PSNR: {baseline_psnr(Xva, Gva):.2f} dB")
    t0 = time.time()
    ema = None
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(Xtr), batch)
        y = int(rng.integers(0, CROP - patch + 1))
        x0 = int(rng.integers(0, CROP - patch + 1))
        xb = Xtr[idx, y:y + patch, x0:x0 + patch].astype(np.float32)
        gb = Gtr[idx, y:y + patch, x0:x0 + patch].astype(np.float32)
        if rng.random() < 0.5:  # horizontal flip (all channels are flip-invariant scalars/images)
            xb, gb = xb[:, :, ::-1], gb[:, :, ::-1]
        if rng.random() < 0.5:
            xb, gb = xb[:, ::-1], gb[:, ::-1]
        xb, gb = np.ascontiguousarray(xb), np.ascontiguousarray(gb)
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        loss, grads = net.loss_grad(xb, gb)
        opt.step(grads, lr=cur_lr)
        ema = loss if ema is None else 0.98 * ema + 0.02 * loss
        if step % 100 == 0 or step == steps:
            log(f"  step {step:5d}/{steps}  loss {ema:.5f}  val PSNR {psnr_from_loss_batch(net, Xva, Gva):.2f} dB  "
                f"({time.time() - t0:.0f}s)")
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=600)
    ap.add_argument("--val-pairs", type=int, default=90)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=24)
    ap.add_argument("--out", default="models/aethernet_v1.npz")
    ap.add_argument("--cache", default="out/dataset.npz")
    a = ap.parse_args()

    import os
    if a.cache and os.path.exists(a.cache):
        z = np.load(a.cache)
        Xtr, Gtr, Xva, Gva = z["Xtr"], z["Gtr"], z["Xva"], z["Gva"]
        print("loaded cached dataset", a.cache)
    else:
        print("building training set (train textures)...")
        Xtr, Gtr = build_dataset(a.pairs, 1, TRAIN_TEXTURES)
        print("building validation set (held-out textures)...")
        Xva, Gva = build_dataset(a.val_pairs, 2, TEST_TEXTURES)
        if a.cache:
            os.makedirs(os.path.dirname(a.cache) or ".", exist_ok=True)
            np.savez(a.cache, Xtr=Xtr, Gtr=Gtr, Xva=Xva, Gva=Gva)
    net = train(Xtr, Gtr, Xva, Gva, steps=a.steps, batch=a.batch, hidden=a.hidden)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    net.save(a.out, meta={"steps": a.steps})
    print("saved", a.out)


if __name__ == "__main__":
    main()
