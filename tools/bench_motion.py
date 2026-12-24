#!/usr/bin/env python3
"""bench_motion.py -- measurable synthetic benchmark for the AETHERFRAME frame generator (large motion, occlusion halos,
frame edges, repeating patterns, HUD over a moving background).

Everything is rendered from a continuous-time model, so the exact in-between frame is known and the engine's output can
be scored against it. The engine is the CPU build of the real HLSL kernels (`ae_cpu_test`), so a number here is the number
the GPU path would produce (up to float rounding); it says nothing about GPU speed.

    python3 tools/bench_motion.py --tool build/ae_cpu_test [--scenes pan24,occl,edge,...] [--json out.json] [--keep dir]
                                  [--compare old.json] [--factor 2] [--extra "--no-sharp-warp"]

Metrics per scene (generated frame at t = 0.5, or t = 1/3 and 2/3 when the scene says so, against the exact frame):
  psnr      whole picture
  roi       PSNR inside the scene's region of interest (object boundaries, frame border, HUD surroundings ...)
  mae_roi   mean absolute error (0..255) inside the ROI -- halos and ghosts show up here
  epe       (pan scenes) share of flow-resolution pixels whose forward flow is within 1 px of the true motion
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from skimage import data as skdata

W, H = 960, 540


# ----------------------------------------------------------------------------------------------------------------------
def _tex(name):
    im = getattr(skdata, name)()
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, axis=2)
    return np.ascontiguousarray(im[..., ::-1])


def _mirror(img, ny, nx):
    rows = []
    for j in range(ny):
        row = []
        for i in range(nx):
            t = img
            if i % 2:
                t = t[:, ::-1]
            if j % 2:
                t = t[::-1]
            row.append(t)
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)


def canvas(name, cw, ch, scale=1.0, seed_tint=None):
    img = _tex(name)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ny = int(np.ceil(ch / img.shape[0])) + 1
    nx = int(np.ceil(cw / img.shape[1])) + 1
    c = _mirror(img, ny, nx)[:ch, :cw].astype(np.float32)
    if seed_tint is not None:
        c = np.clip(c * np.asarray(seed_tint, np.float32), 0, 255)
    return c


def shift(img, dx, dy, border=cv2.BORDER_REFLECT):
    """sub-pixel translation sampled with bicubic from a canvas bigger than the frame (view = canvas centre + (dx, dy))"""
    ch, cw = img.shape[:2]
    M = np.float32([[1, 0, -(cw / 2 - W / 2) - dx], [0, 1, -(ch / 2 - H / 2) - dy]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=border)


def blend_bgra(dst, src_bgr, alpha):
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    return dst * (1 - a) + src_bgr * a


def disc_sprite(name, size, seed, soft=2.0, outline=True):
    img = _tex(name)
    rng = np.random.default_rng(seed)
    y0 = int(rng.integers(0, img.shape[0] - size))
    x0 = int(rng.integers(0, img.shape[1] - size))
    patch = cv2.resize(img[y0:y0 + size, x0:x0 + size], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.sqrt(((xx - size / 2 + .5) / (size / 2)) ** 2 + ((yy - size / 2 + .5) / (size / 2)) ** 2)
    alpha = np.clip((1.0 - r) * (size / 2) / soft, 0, 1)
    if outline:
        patch[(r > 0.9) & (alpha > 0)] *= 0.4
    return patch, alpha


def place(frame, patch, alpha, cx, cy):
    """alpha-composite a sprite whose centre is at (cx, cy) with sub-pixel accuracy"""
    s = patch.shape[0]
    M = np.float32([[1, 0, cx - s / 2], [0, 1, cy - s / 2]])
    p = cv2.warpAffine(patch, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = cv2.warpAffine(alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return blend_bgra(frame, p, a), a


def make_hud(opaque=True, translucent=True):
    """returns (bgr float image, alpha float image, rois) in screen space"""
    hud = np.zeros((H, W, 3), np.uint8)
    al = np.zeros((H, W), np.float32)
    rois = []
    if opaque:  # health bar + ammo text
        x0, y0, x1, y1 = 24, H - 54, 24 + 300, H - 24
        cv2.rectangle(hud, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (20, 20, 20), -1)
        cv2.rectangle(hud, (x0, y0), (x0 + 230, y1), (40, 60, 220), -1)
        cv2.rectangle(al, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), 1.0, -1)
        cv2.putText(hud, "HP 87", (x0 + 10, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        rois.append((x0 - 3, y0 - 3, x1 + 3, y1 + 3))
        cv2.putText(hud, "AMMO 24/90", (W - 260, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        # text has no solid background: only glyph pixels are opaque
        tx = np.zeros((H, W), np.uint8)
        cv2.putText(tx, "AMMO 24/90", (W - 260, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2, cv2.LINE_AA)
        al = np.maximum(al, tx.astype(np.float32) / 255.0)
        rois.append((W - 270, H - 62, W - 10, H - 20))
    if translucent:  # half transparent panel (quest log / minimap backing)
        x0, y0, x1, y1 = W - 330, 24, W - 24, 200
        pan = np.zeros((H, W), np.float32)
        cv2.rectangle(pan, (x0, y0), (x1, y1), 0.55, -1)
        pan = cv2.GaussianBlur(pan, (0, 0), 1.0)
        hud[pan > 0] = (25, 25, 25)
        al = np.maximum(al, pan)
        tx = np.zeros((H, W), np.uint8)
        for k, s in enumerate(("QUEST", "Find the key", "Reach the gate")):
            cv2.putText(tx, s, (x0 + 14, y0 + 38 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
        txf = tx.astype(np.float32) / 255.0
        hud[txf > 0] = (255, 255, 255)
        al = np.maximum(al, txf)
        rois.append((x0, y0, x1, y1))
    return hud.astype(np.float32), al, rois


# ----------------------------------------------------------------------------------------------------------------------
class Scenario:
    """name, render(t) -> uint8 BGR, roi(ts)->bool mask, ts list of positions to test (0..1 between the two real frames)"""
    ts = (0.25, 1 / 3, 0.5, 2 / 3, 0.75)   # positions of the generated frames that are scored (x4 and x3 schedules)
    true_flow = None   # (vx, vy) of the dominant motion per base frame, for the EPE metric

    def render(self, t):  # t is continuous: 0 = first real frame, 1 = second real frame
        raise NotImplementedError

    def roi(self, t):
        return np.ones((H, W), bool)


def _dilate(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


class Pan(Scenario):
    def __init__(self, v, name=None, tex="chelsea", ang=0.25):
        self.v = v
        self.vx, self.vy = v * np.cos(ang), v * np.sin(ang)
        self.true_flow = (-self.vx, -self.vy)     # the view moves +v, so the content moves -v
        self.name = name or f"pan{v}"
        self.canvas = canvas(tex, int(W + 6 * abs(v) + 200), int(H + 6 * abs(v) + 200), 1.3)

    def render(self, t):
        return np.clip(shift(self.canvas, self.vx * t, self.vy * t), 0, 255).astype(np.uint8)


class Occl(Scenario):
    """background panning one way, two textured objects crossing it the other way; ROI = band around the object edges"""
    name = "occl"

    def __init__(self, bgv=(-7.0, 1.5), objs=None, tex="coffee", name=None):
        self.bgv = bgv
        self.name = name or self.name
        self.canvas = canvas(tex, W + 600, H + 600, 1.4)
        # (sprite, p0, velocity per base frame)
        self.objs = objs or [(disc_sprite("astronaut", 150, 3), (300, 250), (30.0, 4.0)),
                             (disc_sprite("rocket", 110, 5), (700, 330), (-22.0, -9.0)),
                             (disc_sprite("camera", 90, 7), (480, 120), (6.0, 20.0))]

    def _scene(self, t):
        f = shift(self.canvas, self.bgv[0] * t, self.bgv[1] * t)
        mask = np.zeros((H, W), bool)
        for (patch, alpha), p0, v in self.objs:
            f, a = place(f, patch, alpha, p0[0] + v[0] * t, p0[1] + v[1] * t)
            mask |= a > 0.02
        return f, mask

    def render(self, t):
        return np.clip(self._scene(t)[0], 0, 255).astype(np.uint8)

    def roi(self, t):
        m = np.zeros((H, W), bool)
        for tt in (0.0, t, 1.0):
            msk = self._scene(tt)[1]
            edge = _dilate(msk, 22) & ~cv2.erode(msk.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            m |= edge
        return m


class Edge(Scenario):
    name = "edge"

    def __init__(self, v=22.0, tex="grass"):
        self.vx, self.vy = v, v * 0.35
        self.canvas = canvas(tex, W + 700, H + 700, 1.0)
        self.name = "edge"

    def render(self, t):
        return np.clip(shift(self.canvas, self.vx * t, self.vy * t), 0, 255).astype(np.uint8)

    def roi(self, t):
        m = np.zeros((H, W), bool)
        b = 40
        m[:b] = m[-b:] = True
        m[:, :b] = m[:, -b:] = True
        return m


class Repeat(Scenario):
    """repeating patterns: 'stripes' period p moving v (v close to p/2 is the ambiguous case), 'grid', 'fence' over a photo"""

    def __init__(self, kind, period, v, name=None):
        self.kind, self.p, self.v = kind, period, v
        self.name = name or f"{kind}{period}_{v:g}"
        self.true_flow = (v, 0.0) if kind != "fence" else None
        if kind == "fence":
            self.canvas = canvas("coffee", W + 500, H + 500, 1.3)

    def _pattern(self, t):
        xs = (np.arange(W, dtype=np.float32) - self.v * t)
        if self.kind == "stripes":
            ph = (xs % self.p) / self.p
            row = 0.5 + 0.5 * np.sin(2 * np.pi * ph) * 0.9
            img = np.tile(row[None, :], (H, 1))
            ys = np.arange(H, dtype=np.float32)[:, None]
            img = img * (0.85 + 0.15 * np.sin(ys / 71.0))     # slow vertical shading so the lock is not perfectly 1-D
            return np.dstack([img * 230 + 12, img * 200 + 25, img * 140 + 60]).astype(np.float32)
        if self.kind == "grid":
            yy = np.arange(H, dtype=np.float32)[:, None]
            gx = 0.5 + 0.5 * np.sin(2 * np.pi * (xs[None, :] % self.p) / self.p)
            gy = 0.5 + 0.5 * np.sin(2 * np.pi * (yy % self.p) / self.p)
            img = np.clip(gx * gy * 1.1, 0, 1)
            return np.dstack([img * 240 + 8, img * 220 + 18, img * 200 + 30]).astype(np.float32)
        raise ValueError(self.kind)

    def render(self, t):
        if self.kind == "fence":
            f = shift(self.canvas, -7.0 * t, 1.0 * t)      # background moves one way ...
            xs = (np.arange(W, dtype=np.float32) - self.v * t) % self.p   # ... fence the other (large) way
            bar = (xs < self.p * 0.32).astype(np.float32)
            bar = cv2.GaussianBlur(bar[None, :], (0, 0), sigmaX=0.7, sigmaY=0.01)[0]
            bar_img = np.tile(bar[None, :], (H, 1))
            col = np.zeros((H, W, 3), np.float32)
            col[:] = (30, 40, 55)
            # lighter edge to give the fence its own texture
            f = blend_bgra(f, col + 40 * (np.arange(H, dtype=np.float32)[:, None, None] / H), bar_img)
            return np.clip(f, 0, 255).astype(np.uint8)
        return np.clip(self._pattern(t), 0, 255).astype(np.uint8)


class Hud(Scenario):
    name = "hud"

    def __init__(self, v=16.0, tex="rocket", name=None):
        self.v = v
        self.name = name or f"hud{int(v)}"
        self.canvas = canvas(tex, W + 700, H + 700, 1.2)
        self.hud, self.alpha, self.rois = make_hud()
        self.true_flow = None

    def render(self, t):
        f = shift(self.canvas, self.v * t, self.v * 0.3 * t)
        f = blend_bgra(f, self.hud, self.alpha)
        return np.clip(f, 0, 255).astype(np.uint8)

    def roi(self, t):
        m = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in self.rois:
            r = np.zeros((H, W), np.uint8)
            r[y0:y1, x0:x1] = 1
            m |= _dilate(r, 26)        # the HUD itself and the background around / behind it
        return m


class Game(Scenario):
    """the game-like procedural scene of aetherframe/synth.py (camera pan/zoom/roll + parallax + sprites + HUD + flicker); the two real
    frames are `gap` game frames apart (gap 4 at 60 fps = a 15 fps source), the truth frames are the ones in between"""

    def __init__(self, speed, gap=4, seed=11, name=None):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from aetherframe.synth import Scene as SynthScene, TEST_TEXTURES
        self.sc = SynthScene(seed, size=(W, H), speed=speed, textures=TEST_TEXTURES, n_frames=gap + 12)
        self.gap, self.i0 = gap, 4
        self.name = name or f"game{int(speed)}g{gap}"
        self.ts = tuple(j / gap for j in range(1, gap)) if gap <= 4 else (0.5,)
        self._cache = {}

    def render(self, t):
        k = self.i0 + int(round(t * self.gap))
        if k not in self._cache:
            self._cache[k] = self.sc.render_frame(k)
        return self._cache[k]


def all_scenarios():
    sc = [Pan(8), Pan(16), Pan(24), Pan(36), Pan(48), Pan(64, "pan64"),
          Occl(), Occl((-12.0, 0.0), name="occl_fast"),
          Edge(),
          Repeat("stripes", 20, 9.0), Repeat("stripes", 24, 11.0), Repeat("grid", 32, 14.0), Repeat("fence", 44, 13.0),
          Hud(8.0), Hud(18.0), Game(6, 2), Game(8, 4), Game(16, 4)]
    return {s.name: s for s in sc}


# ----------------------------------------------------------------------------------------------------------------------
def psnr(a, b, mask=None):
    d = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    if mask is not None:
        d = d[mask]
    mse = float(d.mean()) if d.size else 0.0
    return 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)


def mae(a, b, mask):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    return float(d[mask].mean()) if mask.any() else 0.0


def read_flow(path):
    with open(path, "rb") as f:
        w, h, c = np.frombuffer(f.read(12), np.int32)
        return np.frombuffer(f.read(), np.float32).reshape(h, w, c)


def run_tool(tool, f0, f1, t, factor, out, extra, flows=None, prev=None):
    cmd = [tool, "--f0", f0, "--f1", f1, "--t", f"{t:.6f}", "--factor", str(factor), "--out", out, "--no-cut"] + extra
    if prev:
        cmd += ["--prev", prev]
    if flows:
        cmd += ["--flows", flows]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def parse_cost(text):
    """per-stage CPU milliseconds and the dispatch count out of ae_cpu_test's report"""
    import re
    st = {m.group(1): float(m.group(2)) for m in re.finditer(r"stage (\w+)\s+([\d.]+) ms", text)}
    m = re.search(r"dispatches/pair (\d+)", text)
    mt = re.search(r"traffic ([\d.]+) MB read, ([\d.]+) MB written", text)
    st["_traffic_mb"] = (float(mt.group(1)) + float(mt.group(2))) if mt else 0.0
    return st, int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--prev", action="store_true", help="also give the engine the source frame before f0 (rendered at t=-1), as in the live loop: the HUD mask needs the previous pair")
    ap.add_argument("--extra", default="", help="extra arguments for ae_cpu_test, e.g. '--no-sharp-warp'")
    ap.add_argument("--json", default="")
    ap.add_argument("--keep", default="", help="directory to keep the rendered pictures in")
    ap.add_argument("--ts", default="", help="comma separated generated-frame positions to score instead of the scene defaults, e.g. 0.5 or 0.25,0.5,0.75")
    ap.add_argument("--compare", default="", help="json of an earlier run to print deltas against")
    a = ap.parse_args()
    extra = a.extra.split()
    scen = all_scenarios()
    names = [s for s in a.scenes.split(",") if s] or list(scen)
    tmp = a.keep or tempfile.mkdtemp(prefix="aebench-")
    os.makedirs(tmp, exist_ok=True)
    old = json.load(open(a.compare)) if a.compare else {}
    res = {}
    print(f"{'scene':<16}{'t':>5}{'PSNR':>8}{'roi PSNR':>10}{'roi MAE':>9}{'flow<1px':>10}" + ("   (vs old: dPSNR dROI dMAE)" if old else ""))
    for n in names:
        s = scen[n]
        f0, f1 = f"{tmp}/{n}_0.ppm", f"{tmp}/{n}_1.ppm"
        cv2.imwrite(f0, s.render(0.0))
        cv2.imwrite(f1, s.render(1.0))
        fp = None
        if a.prev:
            fp = f"{tmp}/{n}_m1.ppm"
            cv2.imwrite(fp, s.render(-1.0))
        for t in ([float(x) for x in a.ts.split(',')] if a.ts and not isinstance(s, Game) else s.ts):
            gt = s.render(t)
            out = f"{tmp}/{n}_t{t:.2f}.ppm"
            flows = f"{tmp}/{n}_fl" if s.true_flow else None
            txt = run_tool(a.tool, f0, f1, t, a.factor, out, extra, flows, fp)
            stg, disp = parse_cost(txt)
            got = cv2.imread(out)
            roi = s.roi(t)
            r = dict(psnr=psnr(got, gt), roi=psnr(got, gt, roi), mae_roi=mae(got, gt, roi), disp=disp,
                     flow_ms=stg.get("flow", 0.0), total_ms=sum(v for k, v in stg.items() if not k.startswith("_")),
                     traffic_mb=stg.get("_traffic_mb", 0.0))
            if s.true_flow:
                fl = read_flow(flows + ".f01.bin")
                vx, vy = s.true_flow
                ex = np.hypot(fl[..., 0] - vx / a.factor, fl[..., 1] - vy / a.factor)
                r["epe_ok"] = float((ex < 1.0).mean())
                r["epe_mean"] = float(ex.mean())
            key = f"{n}@{t:.2f}"
            res[key] = r
            line = f"{n:<16}{t:>5.2f}{r['psnr']:>8.2f}{r['roi']:>10.2f}{r['mae_roi']:>9.2f}{(r.get('epe_ok', float('nan')) * 100):>9.1f}%"
            if key in old:
                o = old[key]
                line += f"   {r['psnr'] - o['psnr']:+6.2f} {r['roi'] - o['roi']:+6.2f} {r['mae_roi'] - o['mae_roi']:+6.2f}"
            print(line, flush=True)
    avg = {k: float(np.mean([v[k] for v in res.values()])) for k in ("psnr", "roi", "mae_roi", "disp", "flow_ms", "total_ms", "traffic_mb")}
    print(f"{'MEAN':<16}{'':>5}{avg['psnr']:>8.2f}{avg['roi']:>10.2f}{avg['mae_roi']:>9.2f}   dispatches {avg['disp']:.0f}  flow {avg['flow_ms']:.0f} ms  total {avg['total_ms']:.0f} ms (CPU)  traffic {avg['traffic_mb']:.0f} MB")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
