"""Benchmark: measures quality (against ground-truth frames) and speed. Nothing here is estimated.

    python -m aetherframe.bench                 # full benchmark, writes out/benchmark.md
    python -m aetherframe.bench --quick         # smaller / faster
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np

from .interp import FrameGenerator
from .metrics import psnr, ssim
from .net import AetherNet
from .synth import TEST_TEXTURES, Scene
from .upscale import cas_sharpen


def _blend(f0, f1):
    return ((f0.astype(np.float32) + f1.astype(np.float32)) * 0.5 + 0.5).astype(np.uint8)


def bench_interpolation(model_path, speeds=(3, 8, 14), seeds=(101, 102, 103), pairs=4, flow_scale=0.5):
    net = AetherNet.load(model_path) if model_path and os.path.exists(model_path) else None
    gens = {"AETHER (engine only)": FrameGenerator("aether", flow_scale)}
    if net is not None:
        gens["AETHER + AetherNet"] = FrameGenerator("aether", flow_scale, net=net)
    gens["OpenCV DIS flow (baseline)"] = FrameGenerator("dis-medium", flow_scale)
    rows = []
    for sp in speeds:
        acc = {k: {"psnr": [], "ssim": [], "ms": []} for k in ["Repeat frame", "Linear blend", *gens]}
        for sd in seeds:
            fr = Scene(sd, speed=sp, textures=TEST_TEXTURES, n_frames=2 * pairs + 2).render(2 * pairs + 2)
            for i in range(0, 2 * pairs, 2):
                f0, gt, f1 = fr[i], fr[i + 1], fr[i + 2]
                outs = {"Repeat frame": (f0, 0.0), "Linear blend": (_blend(f0, f1), 0.0)}
                for k, g in gens.items():
                    t = time.perf_counter()
                    o = g.interpolate(f0, f1, 0.5)
                    outs[k] = (o, (time.perf_counter() - t) * 1000)
                for k, (o, ms) in outs.items():
                    acc[k]["psnr"].append(psnr(o, gt))
                    acc[k]["ssim"].append(ssim(o, gt))
                    acc[k]["ms"].append(ms)
        for k, v in acc.items():
            rows.append(dict(speed=sp, method=k, psnr=float(np.mean(v["psnr"])), ssim=float(np.mean(v["ssim"])),
                             ms=float(np.mean(v["ms"]))))
    return rows


def bench_upscale(seeds=(201, 202), n=4):
    rows = {}
    for sd in seeds:
        fr = Scene(sd, speed=5, textures=TEST_TEXTURES, n_frames=n + 1).render(n)
        for f in fr:
            small = cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cands = {
                "Bilinear": cv2.resize(small, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR),
                "Bicubic": cv2.resize(small, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_CUBIC),
                "Lanczos": cv2.resize(small, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LANCZOS4),
            }
            cands["Lanczos + CAS 0.5"] = cas_sharpen(cands["Lanczos"], 0.5)
            cands["Lanczos + CAS 0.8"] = cas_sharpen(cands["Lanczos"], 0.8)
            for k, o in cands.items():
                lap = cv2.Laplacian(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
                ref = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
                rows.setdefault(k, []).append((psnr(o, f), ssim(o, f), lap / ref))
    return {k: tuple(np.mean(v, axis=0)) for k, v in rows.items()}


def bench_speed(model_path, size=(640, 360), flow_scale=0.5, n=8):
    fr = Scene(7, size=size, speed=8, n_frames=n + 2).render(n + 2)
    out = {}
    g = FrameGenerator("aether", flow_scale)
    t = time.perf_counter()
    for i in range(n):
        fl = g.estimate_flows(fr[i], fr[i + 1])
    out["flow (both directions)"] = (time.perf_counter() - t) / n * 1000
    fl = g.estimate_flows(fr[0], fr[1])
    t = time.perf_counter()
    for _ in range(n):
        feat = g.prepare(fr[0], fr[1], 0.5, fl)
    out["projection + warp + cues"] = (time.perf_counter() - t) / n * 1000
    if model_path and os.path.exists(model_path):
        net = AetherNet.load(model_path)
        x = feat.stack()
        t = time.perf_counter()
        for _ in range(3):
            net.predict_tiled(x)
        out["AetherNet inference (NumPy/CPU)"] = (time.perf_counter() - t) / 3 * 1000
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/aethernet_v1.npz")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="out/benchmark.md")
    a = ap.parse_args()

    seeds = (101,) if a.quick else (101, 102, 103)
    pairs = 2 if a.quick else 4
    print("interpolation quality (held-out textures, never used in training)...")
    rows = bench_interpolation(a.model, seeds=seeds, pairs=pairs)
    print("upscaling...")
    up = bench_upscale(seeds=(201,) if a.quick else (201, 202))
    print("speed...")
    sp = bench_speed(a.model)

    md = ["# AETHERFRAME benchmark (measured)\n",
          "Test content: synthetic game-like scenes on **held-out photo textures**; ground truth = the real in-between frame.\n",
          "Speed = camera speed in px per 60-fps frame at 640x360 (the 30-fps input moves twice that between frames).\n",
          "## 30 -> 60 FPS interpolation\n", "| speed | method | PSNR dB | SSIM | ms/frame |", "|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['speed']} | {r['method']} | {r['psnr']:.2f} | {r['ssim']:.4f} | {r['ms']:.0f} |")
    md += ["\n## Upscaling 2x (downscale ground truth by 2, then upscale back)\n",
           "| method | PSNR dB | SSIM | sharpness vs original |", "|---|---|---|---|"]
    for k, (p, s, sh) in up.items():
        md.append(f"| {k} | {p:.2f} | {s:.4f} | {sh:.2f} |")
    md += ["\n## Time per generated frame at 640x360 on this machine (CPU, NumPy/OpenCV)\n", "| stage | ms |", "|---|---|"]
    for k, v in sp.items():
        md.append(f"| {k} | {v:.0f} |")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(dict(interp=rows, upscale={k: list(v) for k, v in up.items()}, speed=sp),
              open(a.out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
