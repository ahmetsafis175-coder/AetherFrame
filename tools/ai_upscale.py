#!/usr/bin/env python3
"""AETHERFRAME "AI" upscaler: reference implementation, trainer and weight exporter.

What this is (and is not)
  * A *learned* sharpening stage that runs after the app's own Lanczos upscale. For every output pixel it
    looks at the local edge direction / strength / coherence (a 2x2 structure tensor), picks one of 216 buckets
    and applies a 9x9 filter that was trained (least squares) to predict what the sharp picture looks like.
    This is the idea behind Google's RAISR. It is machine learning, but it is NOT a DLSS-style deep network.
  * The numpy functions below are the *specification* of the GPU kernels ai_prep / ai_blur_h / ai_blur_v /
    ai_apply in native/shaders/aether_kernels.hlsl (same float32 maths, same edge clamping, same bucket rules).
    `check` runs both on the same picture and compares them.
  * Training data is synthetic (aetherframe.synth scenes: moving textured shapes). Real game frames look
    different, so the numbers it prints are a lab result, not a promise about your game.

Usage (from the repo root; needs numpy, scipy, opencv-python and the CPU tool built from native/):
  python tools/ai_upscale.py train --tool /path/to/ae_cpu_test --header native/engine/ai_weights.h
  python tools/ai_upscale.py eval  --tool /path/to/ae_cpu_test
  python tools/ai_upscale.py check --tool /path/to/ae_cpu_test

Training on YOUR footage (recommended; the synthetic scenes are only a stand-in):
  python tools/ai_dataset.py clip.mp4 --out data/train          # writes data/train/hr/*.png (sharp frames of the game)
  python tools/ai_upscale.py train --tool /path/to/ae_cpu_test --real-hr data/train/hr --header my_weights.h
  python tools/ai_upscale.py eval  --tool /path/to/ae_cpu_test --header my_weights.h --real-hr data/eval/hr   # a different clip
  # optional: --real-lr DIR with the SAME file names, pictures the game really rendered at the lower resolution
  # (aligned with the sharp ones). Without it the low-res side is made by shrinking the sharp picture.
  # copy my_weights.h over native/engine/ai_weights.h and rebuild to use it in the app.
"""
import argparse, os, re, subprocess, sys, tempfile, time
import numpy as np
import cv2
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

NA, NS, NC = 24, 3, 3            # angle / strength / coherence buckets
NB = NA * NS * NC                # 216
R = 4
TAPS = (2 * R + 1) ** 2          # 81
WTEX_W = 21                      # 81 taps packed 4 per texel (84 slots)
ROWS = NB + 1                    # rows per model in the weight texture: 216 buckets + 1 header row
WSCALE = 8192.0                  # int16 fixed point of the stored weights
RATIOS = [1.25, 1.5, 2.0, 3.0]   # destination / source size the models were trained for
W, H = 960, 540                  # training / test picture size
GAIN, OVER = 1.0, 0.25           # defaults of the shipped app (gain of the learned residual, halo limiter)

_g = np.exp(-(np.arange(-4, 5, dtype=np.float64) ** 2) / (2 * 1.5 ** 2))
GK = (_g / _g.sum()).astype(np.float32)          # 9-tap Gaussian, sigma 1.5 (also printed into aether_tables.hlsli)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


# ------------------------------------------------------------------------------------------ reference pipeline
def luma(rgb01):
    return (rgb01[:, :, 0] * LUMA[0] + rgb01[:, :, 1] * LUMA[1] + rgb01[:, :, 2] * LUMA[2]).astype(np.float32)


def tensor(Y):
    """Gaussian-blurred structure tensor (Jxx, Jyy, Jxy) of a luma picture. Edge-clamped central differences."""
    P = np.pad(Y, 1, mode="edge")
    gx = np.float32(0.5) * (P[1:-1, 2:] - P[1:-1, :-2])
    gy = np.float32(0.5) * (P[2:, 1:-1] - P[:-2, 1:-1])
    out = []
    for a in (gx * gx, gy * gy, gx * gy):
        a = ndi.correlate1d(a.astype(np.float32), GK, axis=1, mode="nearest")      # horizontal pass first, as on the GPU
        a = ndi.correlate1d(a, GK, axis=0, mode="nearest")
        out.append(a.astype(np.float32))
    return out


def bucket_of(J, thr):
    jxx, jyy, jxy = J
    half = np.float32(0.5)
    m = half * (jxx + jyy)
    d = half * (jxx - jyy)
    tmp = np.sqrt(d * d + jxy * jxy)
    s = np.sqrt(np.maximum(m + tmp, 0)).astype(np.float32)
    s2 = np.sqrt(np.maximum(m - tmp, 0)).astype(np.float32)
    c = ((s - s2) / (s + s2 + np.float32(1e-6))).astype(np.float32)
    th = np.float32(0.5) * np.arctan2(np.float32(2) * jxy, jxx - jyy)
    ab = np.clip(((th + np.float32(1.5707964)) / np.float32(3.1415927) * np.float32(NA)).astype(np.int32), 0, NA - 1)
    sb = (s >= thr[0]).astype(np.int32) + (s >= thr[1]).astype(np.int32)
    cb = (c >= thr[2]).astype(np.int32) + (c >= thr[3]).astype(np.int32)
    return (ab * NS + sb) * NC + cb, s, c


def patch_matrix(Y, ys, xs):
    Yp = np.pad(Y, R, mode="edge")
    win = sliding_window_view(Yp, (2 * R + 1, 2 * R + 1))
    return win[ys, xs].reshape(len(ys), -1) - Y[ys, xs][:, None]


def apply_ref(base_u8_rgb, model, gain=GAIN, over=OVER, lim=3):
    """base: HxWx3 uint8 RGB (the app's Lanczos output). model: (weights float32 [216,81], thresholds[4])."""
    Wt, thr = model
    h, w = base_u8_rgb.shape[:2]
    U = base_u8_rgb.astype(np.float32) / np.float32(255)
    Y = luma(U)
    b, _, _ = bucket_of(tensor(Y), thr)
    b = b.ravel()
    yy, xx = np.mgrid[0:h, 0:w]
    ys, xs = yy.ravel(), xx.ravel()
    r = np.empty(h * w, np.float32)
    for a in range(0, h * w, 60000):
        P = patch_matrix(Y, ys[a:a + 60000], xs[a:a + 60000])
        r[a:a + 60000] = np.einsum("nk,nk->n", P, Wt[b[a:a + 60000]])
    out = U + np.float32(gain) * r.reshape(h, w)[:, :, None]
    if over >= 0:
        mn = np.stack([ndi.minimum_filter(U[:, :, c], size=lim, mode="nearest") for c in range(3)], 2)
        mx = np.stack([ndi.maximum_filter(U[:, :, c], size=lim, mode="nearest") for c in range(3)], 2)
        o = np.float32(over) * (mx - mn)
        out = np.minimum(np.maximum(out, mn - o), mx + o)
    return (np.clip(out, 0, 1) * np.float32(255) + np.float32(0.5)).astype(np.uint8)


# ------------------------------------------------------------------------------------------ data
class Tool:
    """The app's own scaler, run through the CPU build of the same kernels (native/cpu_ref/ae_cpu_test)."""
    def __init__(self, exe):
        self.exe, self.tmp = exe, tempfile.mkdtemp()

    def up(self, small_bgr, mode=3, sharpen=0, size=(W, H)):
        i, o = self.tmp + "/in.ppm", self.tmp + "/out.ppm"
        write_ppm(i, small_bgr)
        subprocess.run([self.exe, "--upscale", i, "--to", "%dx%d" % size, "--mode", str(mode), "--sharpen", str(sharpen), "--out", o],
                       check=True, stdout=subprocess.DEVNULL)
        return read_ppm(o)


def write_ppm(p, bgr):
    with open(p, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (bgr.shape[1], bgr.shape[0]) + bgr[:, :, ::-1].tobytes())


def read_ppm(p):
    d = open(p, "rb").read()
    parts = d.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], np.uint8).reshape(h, w, 3)[:, :, ::-1].copy()


def make_pairs(tool, seeds, textures, nfr, ratio, aliased_every=0):
    """(ground truth BGR, app Lanczos upscale BGR, small BGR). Every `aliased_every`-th frame is shrunk without
    area filtering (aliased, like a game rendered at a lower resolution) instead of INTER_AREA."""
    from aetherframe.synth import Scene
    out, n = [], 0
    for sd in seeds:
        for gt in Scene(sd, size=(W, H), speed=5, textures=textures, n_frames=nfr + 1).render(nfr):
            size = (int(round(W / ratio)), int(round(H / ratio)))
            alias = aliased_every and n % aliased_every == aliased_every - 1
            small = cv2.resize(gt, size, interpolation=cv2.INTER_LINEAR if alias else cv2.INTER_AREA)
            out.append((gt, tool.up(small, 3, 0), small))
            n += 1
    return out


def hard_edge_scene(seed, textures):
    """A game-UI-like picture: textured or gradient background, flat polygons, thin lines, antialiased text at several sizes."""
    from aetherframe.synth import _texture
    rng = np.random.RandomState(seed)
    if rng.rand() < 0.5:
        img = _texture(str(rng.choice(textures)))
        s = float(rng.uniform(0.8, 1.6))
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        y0, x0 = rng.randint(0, max(1, img.shape[0] - H)), rng.randint(0, max(1, img.shape[1] - W))
        bg = img[y0:y0 + H, x0:x0 + W]
        if bg.shape[:2] != (H, W):
            bg = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        bg = (bg.astype(np.float32) * rng.uniform(0.5, 1.0)).astype(np.uint8)
    else:
        c0, c1 = rng.randint(0, 256, 3), rng.randint(0, 256, 3)
        g = np.linspace(0, 1, W, dtype=np.float32)[None, :, None] if rng.rand() < 0.5 else np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        bg = np.broadcast_to(c0 * (1 - g) + c1 * g, (H, W, 3)).astype(np.uint8).copy()
    img = np.ascontiguousarray(bg)
    col = lambda: tuple(int(v) for v in rng.randint(0, 256, 3))
    for _ in range(rng.randint(6, 16)):
        kind = rng.randint(0, 5)
        if kind == 0:
            pts = rng.randint(0, [W, H], size=(rng.randint(3, 6), 2)).astype(np.int32)
            cv2.fillPoly(img, [pts], col(), cv2.LINE_AA)
        elif kind == 1:
            cv2.rectangle(img, tuple(rng.randint(0, [W, H])), tuple(rng.randint(0, [W, H])), col(), int(rng.choice([-1, 1, 2, 3])), cv2.LINE_AA)
        elif kind == 2:
            cv2.circle(img, tuple(int(v) for v in rng.randint(0, [W, H])), int(rng.randint(5, 120)), col(), int(rng.choice([-1, 1, 2, 4])), cv2.LINE_AA)
        elif kind == 3:
            cv2.line(img, tuple(rng.randint(0, [W, H])), tuple(rng.randint(0, [W, H])), col(), int(rng.randint(1, 4)), cv2.LINE_AA)
        else:
            font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX]))
            txt = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ0123456789 /:%"), rng.randint(4, 14)))
            org = (int(rng.randint(0, W - 100)), int(rng.randint(30, H - 10)))
            sc, th = float(rng.uniform(0.5, 2.2)), int(rng.randint(1, 3))
            cv2.putText(img, txt, (org[0] + 1, org[1] + 1), font, sc, (0, 0, 0), th + 1, cv2.LINE_AA)
            cv2.putText(img, txt, org, font, sc, col() if rng.rand() < 0.5 else (255, 255, 255), th, cv2.LINE_AA)
    return img


def make_hard_pairs(tool, seeds, textures, ratio, aliased_every=0):
    out = []
    for n, sd in enumerate(seeds):
        gt = hard_edge_scene(sd, textures)
        size = (int(round(W / ratio)), int(round(H / ratio)))
        alias = aliased_every and n % aliased_every == aliased_every - 1
        small = cv2.resize(gt, size, interpolation=cv2.INTER_LINEAR if alias else cv2.INTER_AREA)
        out.append((gt, tool.up(small, 3, 0), small))
    return out


def crop169(img):
    """Centre-crop to the 16:9 shape of the training pictures."""
    h, w = img.shape[:2]
    if w * H > h * W:                                   # wider than 16:9
        nw = int(round(h * W / H)); x0 = (w - nw) // 2; img = img[:, x0:x0 + nw]
    elif w * H < h * W:
        nh = int(round(w * H / W)); y0 = (h - nh) // 2; img = img[y0:y0 + nh]
    return img


def fit_hr(img):
    """Any game picture -> W x H (centre-cropped to 16:9 first, area-filtered when shrunk)."""
    img = crop169(img)
    if img.shape[1] != W or img.shape[0] != H:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if img.shape[1] > W else cv2.INTER_CUBIC)
    return np.ascontiguousarray(img)


def list_real(hr_dir, limit, seed=0):
    import glob
    files = sorted(glob.glob(os.path.join(hr_dir, "*.png")) + glob.glob(os.path.join(hr_dir, "*.jpg")) + glob.glob(os.path.join(hr_dir, "*.bmp")))
    if not files:
        sys.exit("no .png / .jpg / .bmp pictures in " + hr_dir)
    if limit and len(files) > limit:
        files = [files[i] for i in sorted(np.random.RandomState(seed).permutation(len(files))[:limit])]
    return files


def make_real_pairs(tool, files, ratio, lr_dir=None, aliased_every=0):
    """(sharp picture, app Lanczos upscale, small picture) from real game pictures. With lr_dir, a picture that has a same-named
    file there (rendered by the game at the lower resolution, ratio within 3%) is used as the small side as it is."""
    size = (int(round(W / ratio)), int(round(H / ratio)))
    out, real_lr = [], 0
    for n, f in enumerate(files):
        raw = cv2.imread(f)
        if raw is None:
            continue
        gt = fit_hr(raw)
        small = None
        if lr_dir:
            q = os.path.join(lr_dir, os.path.basename(f))
            lr = cv2.imread(q) if os.path.exists(q) else None
            if lr is not None and abs(raw.shape[1] / lr.shape[1] / ratio - 1) < 0.03:
                small = cv2.resize(crop169(lr), size, interpolation=cv2.INTER_AREA); real_lr += 1
        if small is None:
            alias = aliased_every and n % aliased_every == aliased_every - 1
            small = cv2.resize(gt, size, interpolation=cv2.INTER_LINEAR if alias else cv2.INTER_AREA)
        out.append((gt, tool.up(small, 3, 0), small))
    return out, real_lr


# ------------------------------------------------------------------------------------------ training
def train_model(pairs, npx=90000, lam_rel=1e-3, seed=0):
    Ys = [luma(U[:, :, ::-1].astype(np.float32) / 255) for _, U, _ in pairs]
    S, C = [], []
    thr0 = (0, 0, 0, 0)
    for Y in Ys:
        _, s, c = bucket_of(tensor(Y), (1e9, 1e9, 1e9, 1e9))
        S.append(s[::4, ::4].ravel()); C.append(c[::4, ::4].ravel())
    S, C = np.concatenate(S), np.concatenate(C)
    m = S > 1.0 / 255
    st = np.quantile(S[m], [0.4, 0.75]); ct = np.quantile(C[m], [0.33, 0.66])
    thr = np.array([st[0], st[1], ct[0], ct[1]], np.float32)
    AtA = np.zeros((NB, TAPS, TAPS)); Atb = np.zeros((NB, TAPS)); cnt = np.zeros(NB)
    rng = np.random.RandomState(seed)
    for (gt, U, _), Y in zip(pairs, Ys):
        Yg = luma(gt[:, :, ::-1].astype(np.float32) / 255)
        b, _, _ = bucket_of(tensor(Y), thr)
        idx = rng.choice(H * W, npx, replace=False)
        ys, xs = idx // W, idx % W
        P = patch_matrix(Y, ys, xs).astype(np.float64)
        r = (Yg - Y)[ys, xs].astype(np.float64)
        bb = b[ys, xs]
        o = np.argsort(bb); P, r, bb = P[o], r[o], bb[o]
        u, first = np.unique(bb, return_index=True)
        last = np.r_[first[1:], len(bb)]
        for k, a, z in zip(u, first, last):
            Pb = P[a:z]
            AtA[k] += Pb.T @ Pb; Atb[k] += Pb.T @ r[a:z]; cnt[k] += z - a
    Wt = np.zeros((NB, TAPS))
    for k in range(NB):
        if cnt[k] > 300:
            A = AtA[k]
            Wt[k] = np.linalg.solve(A + (lam_rel * np.trace(A) / TAPS + 1e-12) * np.eye(TAPS), Atb[k])
    Wq = np.clip(np.rint(Wt * WSCALE), -32768, 32767).astype(np.int16)
    Wt[:, TAPS // 2] = 0                      # the centre tap multiplies (centre - centre) = 0
    Wq[:, TAPS // 2] = 0
    return Wq, thr, cnt


def dequant(Wq):
    return (Wq.astype(np.float32) / np.float32(WSCALE)).astype(np.float32)


# ------------------------------------------------------------------------------------------ metrics
def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    from aetherframe.metrics import ssim as _s
    return float(_s(a, b))


def clarity(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def evaluate(tool, models, label, seeds=(201, 202), frames=3, aliased_every=0, extra=None, hard=False, real=None):
    """real = (list of picture files, lr_dir or None): evaluate on real game pictures instead of the synthetic scenes."""
    from aetherframe.synth import TEST_TEXTURES
    res = {}
    for ratio in RATIOS:
        if real:
            tp, _ = make_real_pairs(tool, real[0], ratio, real[1], aliased_every)
        else:
            tp = make_hard_pairs(tool, range(5000, 5006), TEST_TEXTURES, ratio, aliased_every) if hard else make_pairs(tool, seeds, TEST_TEXTURES, frames, ratio, aliased_every)
        mi = int(np.argmin([abs(np.log(ratio / r)) for r in RATIOS]))
        mdl = (dequant(models[mi][0]), models[mi][1])
        for gt, U, small in tp:
            cand = {"Lanczos": U, "Lanczos + medium 30": tool.up(small, 3, 30), "Lanczos + strong 50": tool.up(small, 3, 50),
                    "Lanczos + very strong 80": tool.up(small, 3, 80)}
            ai = apply_ref(U[:, :, ::-1], mdl)[:, :, ::-1]
            cand["AI (learned)"] = ai
            if extra:
                for name, kw in extra.items():
                    cand[name] = apply_ref(U[:, :, ::-1], mdl, **kw)[:, :, ::-1]
            for k, o in cand.items():
                res.setdefault((ratio, k), []).append((psnr(o, gt), ssim(o, gt), 100 * clarity(o) / clarity(gt)))
    print("== " + label)
    table = {}
    for ratio in RATIOS:
        print("  ratio %.2f" % ratio)
        for (r, k), v in res.items():
            if r != ratio:
                continue
            a = np.mean(v, axis=0)
            table[(r, k)] = a
            print("    %-26s PSNR %.2f dB  SSIM %.4f  clarity %3.0f%%" % (k, *a))
    return table


# ------------------------------------------------------------------------------------------ export
def write_header(path, models, source="synthetic scenes (aetherframe.synth)"):
    ms = len(models)
    with open(path, "w") as f:
        f.write("// ai_weights.h -- GENERATED by tools/ai_upscale.py train. Do not edit by hand.\n"
                "// Learned 9x9 filters of the \"AI (learned)\" upscale mode: %d scale ratios x %d buckets x %d taps (int16, /%d).\n"
                "// Trained on %s as the residual between the app's Lanczos upscale and the true picture.\n"
                "#pragma once\nnamespace ae {\nnamespace aiw {\n" % (ms, NB, TAPS, int(WSCALE), source))
        f.write("constexpr int kModels = %d, kBuckets = %d, kTaps = %d;\n" % (ms, NB, TAPS))
        f.write("constexpr float kWeightScale = %.1ff;\n" % WSCALE)
        f.write("constexpr float kRatios[kModels] = {%s};\n" % ", ".join("%.2ff" % r for r in RATIOS))
        f.write("// strength thresholds (low, high) and coherence thresholds (low, high) of each model\n")
        f.write("constexpr float kThresh[kModels][4] = {\n%s};\n" % ",\n".join(
            "  {%s}" % ", ".join("%.9gf" % v for v in thr) for _, thr, _ in models))
        f.write("static const short kW[kModels][kBuckets][kTaps] = {\n")
        for Wq, _, _ in models:
            f.write(" {\n")
            for k in range(NB):
                f.write("  {%s},\n" % ",".join(str(int(v)) for v in Wq[k]))
            f.write(" },\n")
        f.write("};\n}  // namespace aiw\n}  // namespace ae\n")


def read_header(path):
    t = open(path).read()
    thr = re.search(r"kThresh\[kModels\]\[4\] = \{(.*?)\};", t, re.S).group(1)
    thr = [[float(x.rstrip("f")) for x in row.split(",")] for row in re.findall(r"\{([^}]*)\}", thr)]
    body = t[t.index("kW[kModels]"):]
    nums = np.array([int(x) for x in re.findall(r"-?\d+", body[body.index("= {"):])][:len(thr) * NB * TAPS], np.int16)
    Wq = nums.reshape(len(thr), NB, TAPS)
    return [(Wq[i], np.array(thr[i], np.float32), None) for i in range(len(thr))]


def check(tool, header):
    """Runs the app's AI mode (the HLSL kernels, as C++ on the CPU) and the numpy specification on the same pictures."""
    from aetherframe.synth import Scene, TEST_TEXTURES
    models = read_header(header)
    bad = 0
    for ratio, gain_pct in ((1.25, 0), (1.5, 0), (2.0, 0), (3.0, 0), (2.0, 40)):
        gt = Scene(301, size=(W, H), speed=5, textures=TEST_TEXTURES, n_frames=2).render(1)[0]
        small = cv2.resize(gt, (int(round(W / ratio)), int(round(H / ratio))), interpolation=cv2.INTER_AREA)
        base = tool.up(small, 3, 0)
        app = tool.up(small, 4, gain_pct)
        mi = int(np.argmin([abs(np.log(ratio / r)) for r in RATIOS]))
        ref = apply_ref(base[:, :, ::-1], (dequant(models[mi][0]), models[mi][1]), gain=1.0 + 2.5 * gain_pct / 100.0)[:, :, ::-1]
        d = np.abs(app.astype(int) - ref.astype(int))
        frac = float((d > 1).mean())
        print("ratio %.2f strength %2d%%: app vs numpy  max diff %d levels, pixels off by >1: %.4f%%,  PSNR(app, numpy) %.1f dB   [app vs truth %.2f dB, Lanczos %.2f dB]"
              % (ratio, gain_pct, d.max(), 100 * frac, psnr(app, ref), psnr(app, gt), psnr(base, gt)))
        if frac > 0.001 or psnr(app, ref) < 50:
            bad += 1
    print("PARITY", "FAIL" if bad else "ok")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "check", "gauss"])
    ap.add_argument("--tool", default=os.environ.get("AE_CPU_TEST", ""))
    ap.add_argument("--header", default=os.path.join(os.path.dirname(HERE), "native", "engine", "ai_weights.h"))
    ap.add_argument("--seeds", type=int, default=14)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--hard", type=int, default=24, help="number of hard-edge / UI-like training pictures per ratio")
    ap.add_argument("--real-hr", help="folder of sharp pictures of your game (tools/ai_dataset.py writes it as <out>/hr)")
    ap.add_argument("--real-lr", help="optional folder of same-named pictures the game rendered at the lower resolution")
    ap.add_argument("--real-max", type=int, default=60, help="at most this many real pictures per ratio")
    ap.add_argument("--no-synth", action="store_true", help="train on the real pictures only (needs at least ~30)")
    a = ap.parse_args()
    if a.cmd == "gauss":
        print("{ " + ", ".join("%.9gf" % v for v in GK) + " }")
        return
    tool = Tool(a.tool)
    from aetherframe.synth import TRAIN_TEXTURES
    if a.cmd == "train":
        t0 = time.time(); models = []
        real_files = list_real(a.real_hr, a.real_max) if a.real_hr else []
        if a.no_synth and not real_files:
            sys.exit("--no-synth needs --real-hr")
        for ratio in RATIOS:
            pr = []
            if not a.no_synth:
                pr += make_pairs(tool, range(1, a.seeds + 1), TRAIN_TEXTURES, a.frames, ratio, aliased_every=3)
                pr += make_hard_pairs(tool, range(1000, 1000 + a.hard), TRAIN_TEXTURES, ratio, aliased_every=3)
            nreal = 0
            if real_files:
                rp, nlr = make_real_pairs(tool, real_files, ratio, a.real_lr, aliased_every=3)
                pr += rp; nreal = len(rp)
                print("  ratio %.2f: %d real pictures (%d with a real low-resolution partner)" % (ratio, nreal, nlr), flush=True)
            m = train_model(pr)
            models.append(m)
            print("trained ratio %.2f on %d pictures (%d/%d buckets used)  %.0fs" % (ratio, len(pr), int((m[2] > 300).sum()), NB, time.time() - t0), flush=True)
        src = "synthetic scenes (aetherframe.synth)" if not real_files else ("%d real game pictures" % len(real_files) + ("" if a.no_synth else " plus synthetic scenes"))
        write_header(a.header, models, src)
        print("wrote", a.header)
        if real_files:
            print("Held-out check on real pictures needs OTHER clips: run  eval --real-hr <folder of a different clip's hr pictures>")
        evaluate(tool, models, "held-out scenes, area-filtered shrink", extra={"AI, no halo limiter": {"over": -1}, "AI, gain 0.7": {"gain": 0.7}})
        evaluate(tool, models, "held-out scenes, aliased (unfiltered) shrink", aliased_every=1)
        evaluate(tool, models, "held-out HARD-EDGE / UI-like pictures (text, lines, polygons)", hard=True)
    elif a.cmd == "check":
        sys.exit(1 if check(tool, a.header) else 0)
    elif a.cmd == "eval" and a.real_hr:
        real = (list_real(a.real_hr, a.real_max, seed=1), a.real_lr)
        evaluate(tool, read_header(a.header), "REAL pictures from " + a.real_hr + ", area-filtered shrink", real=real)
        evaluate(tool, read_header(a.header), "REAL pictures, aliased (unfiltered) shrink", aliased_every=1, real=real)
    elif a.cmd == "eval":
        evaluate(tool, read_header(a.header), "held-out scenes, area-filtered shrink")
        evaluate(tool, read_header(a.header), "held-out scenes, aliased (unfiltered) shrink", aliased_every=1)
        evaluate(tool, read_header(a.header), "held-out HARD-EDGE / UI-like pictures (text, lines, polygons)", hard=True)


if __name__ == "__main__":
    main()
