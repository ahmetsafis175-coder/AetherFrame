"""Procedural game-like scene generator.

We have no game footage here, so we build ground-truth sequences that stress the same things
real game footage does: camera pan / zoom / roll with perspective, parallax layers, fast
independent objects (occlusion + disocclusion), a static HUD, and slight exposure flicker.
Textures are real photographs bundled with scikit-image (no network needed).

All frames are uint8 BGR (OpenCV convention). Rendering is at 60 "game" fps; a 30 fps input is
simply every second frame, and the frame in between is the ground truth for interpolation.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage import data as skdata

# Textures used for training and for held-out testing are disjoint on purpose.
TRAIN_TEXTURES = ["rocket", "coffee", "astronaut", "chelsea", "grass", "brick", "hubble_deep_field", "camera"]
TEST_TEXTURES = ["retina", "gravel", "immunohistochemistry", "moon"]

_cache: dict[str, np.ndarray] = {}


def _texture(name: str) -> np.ndarray:
    if name not in _cache:
        im = getattr(skdata, name)()
        if im.ndim == 2:
            im = np.repeat(im[..., None], 3, axis=2)
        _cache[name] = np.ascontiguousarray(im[..., ::-1])  # RGB -> BGR
    return _cache[name]


def _mirror_tile(img: np.ndarray, ny: int, nx: int) -> np.ndarray:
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


def _make_canvas(rng, names, cw, ch):
    img = _texture(str(rng.choice(names)))
    s = float(rng.uniform(0.9, 1.5))
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    ny = int(np.ceil(ch / img.shape[0]))
    nx = int(np.ceil(cw / img.shape[1]))
    tiled = _mirror_tile(img, max(ny, 1), max(nx, 1))[:ch, :cw].astype(np.float32)
    tint = rng.uniform(0.75, 1.2, size=3).astype(np.float32)
    return np.clip(tiled * tint, 0, 255).astype(np.uint8)


def _smooth_signal(rng, n, periods):
    t = np.arange(n, dtype=np.float32)
    sig = np.zeros(n, dtype=np.float32)
    for k, p in enumerate(periods):
        sig += (0.6 ** k) * np.sin(2 * np.pi * t / p + rng.uniform(0, 2 * np.pi))
    return sig


class Scene:
    """A reproducible game-like scene. `speed` is the mean camera speed in px/frame at 60 fps."""

    def __init__(self, seed: int, size=(640, 360), speed: float = 6.0, textures=None, n_sprites: int = 4,
                 n_frames: int = 64):
        self.rng = np.random.default_rng(seed)
        self.W, self.H = size
        self.speed = float(speed)
        self.n = n_frames
        textures = textures or TRAIN_TEXTURES
        rng = self.rng
        W, H = self.W, self.H

        cw, ch = int(3.4 * W), int(2.6 * H)
        self.bg = _make_canvas(rng, textures, cw, ch)

        # parallax mid layer: blobs with their own texture, moving faster than the background
        self.fg_tex = _make_canvas(rng, textures, cw, ch)
        noise = rng.random((ch // 10 + 1, cw // 10 + 1)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), 2.2)
        noise = cv2.resize(noise, (cw, ch), interpolation=cv2.INTER_CUBIC)
        lo, hi = np.percentile(noise, [62, 70])
        self.fg_alpha = np.clip((noise - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)
        self.fg_bgra = np.dstack([self.fg_tex.astype(np.float32), self.fg_alpha * 255]).astype(np.uint8)

        # camera trajectory (60 fps, px/frame)
        n = n_frames
        self.vx = speed * 1.1 * _smooth_signal(rng, n, (47, 83, 29))
        self.vy = speed * 0.45 * _smooth_signal(rng, n, (61, 37))
        self.cx = cw / 2 + np.cumsum(self.vx) - self.vx.sum() * 0.5
        self.cy = ch / 2 + np.cumsum(self.vy) - self.vy.sum() * 0.5
        self.zoom = 1.0 + 0.0016 * speed * _smooth_signal(rng, n, (71, 43))
        self.rot = 0.0016 * speed * _smooth_signal(rng, n, (89, 53))
        self.p1 = 1.4e-4 * min(speed / 6, 2.0) * _smooth_signal(rng, n, (97,))
        self.p2 = 1.0e-4 * min(speed / 6, 2.0) * _smooth_signal(rng, n, (73,))
        self.flicker_phase = rng.uniform(0, 6.28)

        # independent sprites (screen-space game objects)
        self.sprites = []
        for _ in range(n_sprites):
            src = _texture(str(rng.choice(textures)))
            sz = int(rng.integers(44, 96))
            y0 = int(rng.integers(0, src.shape[0] - sz))
            x0 = int(rng.integers(0, src.shape[1] - sz))
            patch = cv2.resize(src[y0:y0 + sz, x0:x0 + sz], (sz, sz), interpolation=cv2.INTER_AREA)
            yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
            r = np.sqrt(((xx - sz / 2) / (sz / 2)) ** 2 + ((yy - sz / 2) / (sz / 2 * rng.uniform(0.7, 1.0))) ** 2)
            alpha = np.clip((1.0 - r) * (sz / 6), 0, 1)
            edge = (np.clip((1.0 - r) * (sz / 6), 0, 1) < 1) & (alpha > 0)
            patch = patch.astype(np.float32)
            patch[edge] *= 0.45  # dark outline, typical for game sprites
            bgra = np.dstack([patch, alpha * 255]).astype(np.uint8)
            ang = rng.uniform(0, 2 * np.pi)
            v = speed * rng.uniform(0.5, 1.6)
            self.sprites.append(dict(
                bgra=bgra, pos=np.array([rng.uniform(0.15 * W, 0.85 * W), rng.uniform(0.15 * H, 0.85 * H)]),
                vel=np.array([np.cos(ang), np.sin(ang)]) * v, spin=rng.uniform(-0.05, 0.05) * min(speed / 4, 2),
                angle=rng.uniform(0, 6.28), sz=sz, wob=rng.uniform(0, 6.28)))

        self.hud = self._make_hud(rng, textures)

    def _make_hud(self, rng, textures):
        W, H = self.W, self.H
        hud = np.zeros((H, W, 4), np.uint8)
        # health bar
        x0, y0, x1, y1 = 16, H - 34, 16 + 190, H - 16
        cv2.rectangle(hud, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (20, 20, 20, 255), -1)
        cv2.rectangle(hud, (x0, y0), (x0 + 150, y1), (40, 60, 220, 255), -1)
        cv2.putText(hud, "HP 87", (x0 + 8, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255, 255), 1, cv2.LINE_AA)
        # minimap
        mm = cv2.resize(_texture(str(rng.choice(textures)))[:200, :200], (90, 90), interpolation=cv2.INTER_AREA)
        hud[12:102, W - 102:W - 12, :3] = mm
        hud[12:102, W - 102:W - 12, 3] = 255
        cv2.rectangle(hud, (W - 102, 12), (W - 13, 101), (230, 230, 230, 255), 2)
        # crosshair + ammo
        cx, cy = W // 2, H // 2
        for dx, dy in ((-14, 0), (6, 0), (0, -14), (0, 6)):
            cv2.line(hud, (cx + dx, cy + dy), (cx + dx + (8 if dx else 0), cy + dy + (8 if dy else 0)),
                     (255, 255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(hud, "AMMO 24/90", (W - 130, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255, 255), 1,
                    cv2.LINE_AA)
        return hud

    def _warp(self, canvas, cx, cy, z, th, p1, p2, border=cv2.BORDER_REFLECT):
        W, H = self.W, self.H
        T1 = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1]], np.float64)
        P = np.array([[1, 0, 0], [0, 1, 0], [p1, p2, 1]], np.float64)
        S = np.diag([1.0 / z, 1.0 / z, 1.0])
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)
        T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], np.float64)
        M = T2 @ R @ S @ P @ T1
        return cv2.warpPerspective(canvas, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=border)

    def render_frame(self, i: int) -> np.ndarray:
        W, H = self.W, self.H
        frame = self._warp(self.bg, self.cx[i], self.cy[i], self.zoom[i], self.rot[i], self.p1[i], self.p2[i])
        frame = frame.astype(np.float32)

        # parallax layer: translation amplified, so it slides faster than the ground
        cw, ch = self.bg.shape[1], self.bg.shape[0]
        fcx = cw / 2 + (self.cx[i] - cw / 2) * 1.7
        fcy = ch / 2 + (self.cy[i] - ch / 2) * 1.7
        layer = self._warp(self.fg_bgra, fcx, fcy, self.zoom[i] * 1.05, self.rot[i], self.p1[i], self.p2[i])
        a = layer[..., 3:4].astype(np.float32) / 255.0
        frame = frame * (1 - a) + layer[..., :3].astype(np.float32) * a

        # sprites
        for sp in self.sprites:
            t = i
            pos = sp["pos"] + sp["vel"] * t
            # bounce inside the screen
            for k, lim in enumerate((W, H)):
                period = 2 * (lim - 80)
                p = (pos[k] - 40) % period
                pos[k] = 40 + (p if p < period / 2 else period - p)
            wob = 1.0 + 0.08 * np.sin(0.15 * t + sp["wob"])
            M = cv2.getRotationMatrix2D((sp["sz"] / 2, sp["sz"] / 2), np.degrees(sp["angle"] + sp["spin"] * t), wob)
            M[:, 2] += pos - sp["sz"] / 2
            spr = cv2.warpAffine(sp["bgra"], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))
            a = spr[..., 3:4].astype(np.float32) / 255.0
            frame = frame * (1 - a) + spr[..., :3].astype(np.float32) * a

        frame *= 1.0 + 0.015 * np.sin(2 * np.pi * i / 23 + self.flicker_phase)
        a = self.hud[..., 3:4].astype(np.float32) / 255.0
        frame = frame * (1 - a) + self.hud[..., :3].astype(np.float32) * a
        return np.clip(frame, 0, 255).astype(np.uint8)

    def render(self, n: int | None = None) -> np.ndarray:
        n = n or self.n
        return np.stack([self.render_frame(i) for i in range(n)])


def write_demo_video(path: str, seed: int = 7, speed: float = 8.0, seconds: float = 4.0, fps: int = 30,
                     size=(640, 360), textures=None):
    """Render a 30-fps demo clip (every 2nd frame of the 60-fps scene) for trying the CLI."""
    n60 = int(seconds * fps * 2)
    sc = Scene(seed, size=size, speed=speed, textures=textures, n_frames=n60)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(0, n60, 2):
        vw.write(sc.render_frame(i))
    vw.release()
    return path
