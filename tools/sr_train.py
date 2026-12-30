#!/usr/bin/env python3
"""Train the small neural network of the "AI" upscale mode (then tools/sr_export.py writes it into the shader).

The network looks at the LOW-resolution luma only and predicts, for every input pixel, the 4 pixels of a 2x picture as a
correction to a Catmull-Rom upscale:   conv3x3(1->C) , N x conv3x3(C->C) , conv3x3(C->4) , leaky ReLU 0.1 between them.

Training pictures are made here: text in the installed fonts, shapes, thin lines, synthetic game scenes and the freely
licensed sample photos of scikit-image. The low-resolution side is made three ways, because a game that renders at a
lower resolution does not "shrink a sharp picture": area average, bicubic, and ONE SAMPLE PER PIXEL (no anti-aliasing,
the source of the stair-step "pixels").

  python3 tools/sr_train.py --iters 40000 --ckpt net.pt            (add --resume old.pt, --real-hr my_screenshots/)
  python3 tools/sr_export.py net.pt native/shaders/aether_ai.hlsl
Needs torch, numpy, opencv-python, pillow, scikit-image.
"""
import argparse, glob, os, random, sys, time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
S = 768                     # supersampled canvas (4x the low-res picture)
PHOTOS_TRAIN = ["astronaut", "camera", "coffee", "chelsea", "rocket", "grass", "brick", "coins", "page", "hubble_deep_field", "clock"]
PHOTOS_TEST = ["retina", "gravel", "immunohistochemistry", "moon"]     # = synth.TEST_TEXTURES, never used for training
LUMA = np.array([0.114, 0.587, 0.299], np.float32)          # BGR order


def luma(img):
    return img.astype(np.float32) @ LUMA if img.ndim == 3 else img.astype(np.float32)


def fonts():
    fs = sorted(glob.glob("/usr/share/fonts/**/*.[to]tf", recursive=True))
    out = []
    for f in fs:
        try:
            ft = ImageFont.truetype(f, 20)
            if ft.getbbox("Ag7")[2] > 10:
                out.append(f)
        except Exception:
            pass
    return out


FONTS = None
WORDS = "HP 100 AMMO 30/120 Score Level MAP Wave Boss x2 +250 LOADING Press E to open Health Armor Quest 12:45 FPS 60 ms km/h Inventory Settings Resume Quit GOLD".split()


def text_canvas(rng, train=True):
    global FONTS
    if FONTS is None:
        FONTS = fonts()
    pool = [f for i, f in enumerate(FONTS) if (i % 7 != 0) == train]
    bg = rng.randint(0, 255)
    img = Image.new("L", (S, S), bg)
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(3, 8)):
        x0, y0 = rng.randint(-50, S), rng.randint(-50, S)
        d.rectangle([x0, y0, x0 + rng.randint(40, 400), y0 + rng.randint(40, 300)], fill=rng.randint(0, 255))
    y = rng.randint(0, 30)
    while y < S:
        size = int(2 ** rng.uniform(4.6, 7.0))            # 24 .. 128 canvas px = 6 .. 32 low-res px
        ft = ImageFont.truetype(rng.choice(pool), size)
        x = rng.randint(-20, 60)
        col = rng.randint(0, 255)
        line = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 9)))
        px = img.getpixel((max(0, min(S - 1, x + 10)), max(0, min(S - 1, y + size // 2))))
        if abs(px - col) < 90:
            col = 255 if px < 128 else 0
        d.text((x, y), line, font=ft, fill=col)
        y += int(size * rng.uniform(1.1, 1.6))
    return np.asarray(img, np.float32)


def shape_canvas(rng):
    img = np.full((S, S), rng.randint(0, 255), np.uint8)
    for _ in range(rng.randint(20, 90)):
        c = rng.randint(0, 255)
        p = lambda: (rng.randint(-60, S + 60), rng.randint(-60, S + 60))
        t = rng.randint(0, 4)
        if t == 0:
            cv2.line(img, p(), p(), c, rng.randint(2, 14))
        elif t == 1:
            cv2.circle(img, p(), rng.randint(5, 150), c, rng.choice([-1, 3, 6, 10]))
        elif t == 2:
            cv2.fillPoly(img, [np.array([p() for _ in range(3)])], c)
        elif t == 3:
            x, y = p()
            cv2.rectangle(img, (x, y), (x + rng.randint(8, 200), y + rng.randint(8, 200)), c, rng.choice([-1, -1, 4, 8]))
        else:                                                   # parallel stripes (fences, grids, railings)
            x, y = p()
            ang, step, th = rng.uniform(0, np.pi), rng.randint(14, 40), rng.randint(3, 9)
            dx, dy = np.cos(ang), np.sin(ang)
            for k in range(rng.randint(4, 14)):
                ox, oy = x - dy * step * k, y + dx * step * k
                cv2.line(img, (int(ox), int(oy)), (int(ox + dx * 250), int(oy + dy * 250)), c, th)
    return img.astype(np.float32)


def samples_from_canvas(cv, rng):
    """(hr 384x384, [lr 192x192 ...]) from a supersampled canvas."""
    hr = cv2.resize(cv, (S // 2, S // 2), interpolation=cv2.INTER_AREA)
    area = cv2.resize(hr, (S // 4, S // 4), interpolation=cv2.INTER_AREA)
    cubic = cv2.resize(hr, (S // 4, S // 4), interpolation=cv2.INTER_CUBIC)
    o = rng.choice([1, 2])
    point = cv[o::4, o::4].copy()
    point2 = hr[rng.randint(0, 1)::2, rng.randint(0, 1)::2] * 0.5 + area * 0.5
    return hr, [area, cubic, point, point2]


def photo_samples(name, rng):
    import skimage.data
    im = np.asarray(getattr(skimage.data, name)())
    g = im.astype(np.float32)
    if g.ndim == 3:
        g = g[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    out = []
    for scale in (1.0, 0.75, 0.55):
        h = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else g
        h = h[: h.shape[0] // 2 * 2, : h.shape[1] // 2 * 2]
        if min(h.shape) < 96:
            continue
        half = (h.shape[1] // 2, h.shape[0] // 2)
        out.append((h, [cv2.resize(h, half, interpolation=cv2.INTER_AREA), cv2.resize(h, half, interpolation=cv2.INTER_CUBIC)]))
    return out


def scene_samples(seed, rng):
    from aetherframe.synth import Scene
    sc = Scene(seed, size=(384, 384), speed=4, n_frames=4)
    h = luma(sc.render_frame(1))
    return h, [cv2.resize(h, (192, 192), interpolation=cv2.INTER_AREA), cv2.resize(h, (192, 192), interpolation=cv2.INTER_CUBIC),
               h[rng.randint(0, 1)::2, rng.randint(0, 1)::2] * 0.6 + cv2.resize(h, (192, 192), interpolation=cv2.INTER_AREA) * 0.4]


def noise_samples(rng):
    """Rock / grass / sand like texture: octaves of smooth value noise."""
    acc = np.zeros((S // 2, S // 2), np.float32)
    cell, amp, norm, gain = rng.choice([64, 128, 256]), 1.0, 0.0, rng.uniform(0.5, 0.8)
    while cell >= 2:
        n = max(2, S // 2 // cell + 2)
        g = np.random.rand(n, n).astype(np.float32)
        acc += amp * cv2.resize(g, (n * cell, n * cell), interpolation=cv2.INTER_CUBIC)[: S // 2, : S // 2]
        norm += amp
        cell //= 2; amp *= gain
    acc = (acc / norm - 0.5) * rng.uniform(1.2, 2.8) * 255 + rng.uniform(80, 175)
    h = np.clip(acc, 0, 255)
    return h, [cv2.resize(h, (S // 4, S // 4), interpolation=cv2.INTER_AREA), cv2.resize(h, (S // 4, S // 4), interpolation=cv2.INTER_CUBIC)]


def real_samples(folder):
    """Your own screenshots (sharp, full resolution PNG/JPG): cut into 384x384 tiles."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*"))):
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        for y in range(0, g.shape[0] - 383, 384):
            for x in range(0, g.shape[1] - 383, 384):
                h = g[y:y + 384, x:x + 384].astype(np.float32)
                if h.std() > 8:
                    out.append((h, [cv2.resize(h, (192, 192), interpolation=cv2.INTER_AREA), cv2.resize(h, (192, 192), interpolation=cv2.INTER_CUBIC)]))
    return out


def build_pool(n_text, n_shape, n_scene, seed=1, real=""):
    rng = random.Random(seed)
    np.random.seed(seed)
    pool = []
    for _ in range(n_text):
        pool.append(samples_from_canvas(text_canvas(rng), rng))
    for _ in range(n_shape):
        pool.append(samples_from_canvas(shape_canvas(rng), rng))
    for i in range(n_scene):
        pool.append(scene_samples(1000 + i, rng))
    for _ in range(n_shape):
        pool.append(noise_samples(rng))
    photos = []
    for n in PHOTOS_TRAIN:
        photos += photo_samples(n, rng)
    pool += photos * max(1, (len(pool) * 2 // 5) // max(1, len(photos)))      # photos: about 30 % of the pool
    if real:
        shots = real_samples(real)
        assert shots, "no usable pictures (at least 384x384) in " + real
        pool += shots * max(1, len(pool) // len(shots))                         # half of the training on your own game
    return pool


def degrade(a, rng):
    """A captured game picture is not always clean: sensor-like noise, film grain, video-style compression."""
    r = rng.random()
    if r < 0.07:
        a = a + np.random.normal(0, rng.uniform(1.0, 6.0), a.shape).astype(np.float32)
    elif r < 0.14:
        enc = cv2.imencode(".jpg", np.clip(a + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 90)])[1]
        a = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return np.clip(a, 0, 255).astype(np.float32)


def batch(pool, rng, n, P, dirty=False):
    xs, ys = [], []
    while len(xs) < n:
        hr, lrs = pool[rng.randrange(len(pool))]
        lr = lrs[rng.choices(range(len(lrs)), [0.65, 0.2, 0.1, 0.05][: len(lrs)])[0]]
        y, x = rng.randrange(lr.shape[0] - P + 1), rng.randrange(lr.shape[1] - P + 1)
        a, b = lr[y:y + P, x:x + P], hr[2 * y:2 * y + 2 * P, 2 * x:2 * x + 2 * P]
        if a.std() < 2 and rng.random() < 0.9:
            continue
        k = rng.randrange(8)
        if k & 1:
            a, b = a[:, ::-1], b[:, ::-1]
        if k & 2:
            a, b = a[::-1], b[::-1]
        if k & 4:
            a, b = a.T, b.T
        if dirty:
            a = degrade(np.ascontiguousarray(a), rng)        # the target stays clean
        xs.append(np.ascontiguousarray(a)); ys.append(np.ascontiguousarray(b))
    return torch.from_numpy(np.stack(xs))[:, None] / 255.0, torch.from_numpy(np.stack(ys))[:, None] / 255.0


def cr_weights(t):
    return [((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t]


def base_kernel():
    """4 x 5x5 filters: the Catmull-Rom 2x upscale (output pixel x samples input coordinate (x+0.5)/2-0.5), clamp-to-edge."""
    k = torch.zeros(4, 1, 5, 5)
    taps = {0: (-2, cr_weights(0.75)), 1: (-1, cr_weights(0.25))}   # sub-pixel 0: coordinate i-0.25 ; 1: i+0.25
    for sy in range(2):
        for sx in range(2):
            oy, wy = taps[sy]; ox, wx = taps[sx]
            for j in range(4):
                for i in range(4):
                    k[sy * 2 + sx, 0, 2 + oy + j, 2 + ox + i] = wy[j] * wx[i]
    return k


class Net(nn.Module):
    def __init__(self, c=16, n=3):
        super().__init__()
        self.first = nn.Conv2d(1, c, 3)
        self.mid = nn.ModuleList([nn.Conv2d(c, c, 3) for _ in range(n)])
        self.last = nn.Conv2d(c, 4, 3)
        for m in [self.first, *self.mid]:
            nn.init.kaiming_normal_(m.weight, a=0.1); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.last.weight); nn.init.zeros_(self.last.bias)
        self.register_buffer("base", base_kernel())

    def conv(self, layer, x):
        return layer(F.pad(x, (1, 1, 1, 1), mode="replicate"))

    def forward(self, x):
        h = F.leaky_relu(self.conv(self.first, x - 0.5), 0.1)
        for m in self.mid:
            h = F.leaky_relu(self.conv(m, h), 0.1)
        res = self.conv(self.last, h)
        base = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), self.base)
        return F.pixel_shuffle(base + res, 2)


def loss_fn(p, t):
    l = (p - t).abs().mean()
    gx = ((p[..., 1:] - p[..., :-1]) - (t[..., 1:] - t[..., :-1])).abs().mean()
    gy = ((p[..., 1:, :] - p[..., :-1, :]) - (t[..., 1:, :] - t[..., :-1, :])).abs().mean()
    return l + 0.5 * (gx + gy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--degrade", action="store_true", help="also train on noisy and compressed input")
    ap.add_argument("--resume", default="", help="continue from a saved checkpoint")
    ap.add_argument("--real-hr", default="", help="folder of your own sharp screenshots")
    ap.add_argument("--ckpt", default="/tmp/sr/net.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    net = Net(a.channels, a.layers)
    t0 = time.time()
    if a.resume:
        net.load_state_dict(torch.load(a.resume))
    pool = build_pool(200, 120, 90, real=a.real_hr)
    print("pool", len(pool), "in %.0fs" % (time.time() - t0), flush=True)
    rng = random.Random(2)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    peak = 1.5e-3 if a.resume else 4e-3
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, peak, total_steps=a.iters, pct_start=0.05)
    acc = 0
    for it in range(a.iters):
        x, y = batch(pool, rng, a.batch, a.patch, a.degrade)
        loss = loss_fn(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        acc += loss.item()
        if (it + 1) % 2000 == 0:
            print(it + 1, "loss %.5f  %.0fs" % (acc / 2000, time.time() - t0), flush=True)
            acc = 0
            torch.save(net.state_dict(), a.ckpt)
    print("saved", a.ckpt, "- now run:  python3 tools/sr_export.py", a.ckpt, "native/shaders/aether_ai.hlsl")


if __name__ == "__main__":
    main()
