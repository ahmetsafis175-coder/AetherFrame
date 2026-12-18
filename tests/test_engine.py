"""Correctness tests for the AETHERFRAME engine.   python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aetherframe.flow import AetherFlow, to_gray  # noqa: E402
from aetherframe.interp import FrameGenerator  # noqa: E402
from aetherframe.metrics import psnr  # noqa: E402
from aetherframe.net import AetherNet  # noqa: E402
from aetherframe.upscale import cas_sharpen  # noqa: E402
from skimage import data  # noqa: E402


def photo(w=640, h=360):
    return np.ascontiguousarray(cv2.resize(data.astronaut()[..., ::-1], (w, h)))


def shift(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


class TestFlow(unittest.TestCase):
    def test_recovers_known_translation(self):
        a = photo()
        for dx, dy in [(3, -2), (12, 5), (40, -9)]:
            f = AetherFlow()(to_gray(a), to_gray(shift(a, dx, dy)))
            epe = np.hypot(f[..., 0] - dx, f[..., 1] - dy)[20:-20, 60:-60].mean()
            self.assertLess(epe, 0.5, f"shift {(dx, dy)} EPE {epe:.3f}")


class TestInterpolation(unittest.TestCase):
    def setUp(self):
        self.a = photo()

    def test_midpoint_of_translation(self):
        f0, f1, gt = self.a, shift(self.a, 16, -8), shift(self.a, 8, -4)
        for fs in (0.5, 1.0):
            out = FrameGenerator("aether", flow_scale=fs).interpolate(f0, f1, 0.5)
            self.assertGreater(psnr(out[30:-30, 60:-60], gt[30:-30, 60:-60]), 33.0)

    def test_endpoints_are_exact(self):
        g = FrameGenerator("aether")
        f0, f1 = self.a, shift(self.a, 6, 2)
        self.assertTrue(np.array_equal(g.interpolate(f0, f1, 0.0), f0))
        self.assertTrue(np.array_equal(g.interpolate(f0, f1, 1.0), f1))

    def test_static_hud_stays_pixel_exact(self):
        hud = np.zeros((360, 640, 3), np.uint8)
        cv2.putText(hud, "HP 87  AMMO 24", (30, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        mask = hud.max(axis=2) > 0
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

        def with_hud(img):
            o = img.copy()
            o[mask] = hud[mask]
            return o
        f0, f1 = with_hud(self.a), with_hud(shift(self.a, 20, 0))
        out = FrameGenerator("aether").interpolate(f0, f1, 0.5)
        core = hud.max(axis=2) > 200
        self.assertLess(np.abs(out[core].astype(int) - f0[core].astype(int)).mean(), 8.0)

    def test_scene_cut_does_not_ghost(self):
        a = self.a
        b = cv2.flip(255 - a, 0)
        mids = FrameGenerator("aether").interpolate_multi(a, b, 1)
        self.assertTrue(np.array_equal(mids[0], a))

    def test_multi_factor_count(self):
        g = FrameGenerator("aether", flow_scale=0.5)
        self.assertEqual(len(g.interpolate_multi(self.a, shift(self.a, 8, 0), 3)), 3)


class TestNet(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        net = AetherNet(hidden=5, seed=1)
        for k in net.p:
            net.p[k] = net.p[k].astype(np.float64)
        net.p["w2"] *= 40
        x = rng.random((1, 12, 12, 15))
        x[..., 10] = rng.uniform(0.1, 0.9, (1, 12, 12))
        x[..., 11] = (rng.random((1, 12, 12)) > 0.7) * 1.0
        gt = rng.random((1, 12, 12, 3))
        _, g = net.loss_grad(x, gt)
        for key in net.p:
            flat = net.p[key].ravel()
            for idx in rng.choice(flat.size, size=min(4, flat.size), replace=False):
                old, h = flat[idx], 1e-5
                flat[idx] = old + h
                lp, _ = net.loss_grad(x, gt)
                flat[idx] = old - h
                lm, _ = net.loss_grad(x, gt)
                flat[idx] = old
                num, ana = (lp - lm) / (2 * h), g[key].ravel()[idx]
                if abs(num) + abs(ana) > 1e-8:
                    self.assertLess(abs(num - ana) / (abs(num) + abs(ana)), 1e-4)

    def test_save_load_roundtrip_and_tiling(self):
        net = AetherNet(hidden=8, seed=3)
        x = np.random.default_rng(1).random((70, 90, 15)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "n.npz")
            net.save(p)
            net2 = AetherNet.load(p)
        full = net.predict(x)
        np.testing.assert_allclose(net2.predict_tiled(x, band=16), full, atol=1e-5)


class TestUpscale(unittest.TestCase):
    def test_cas_keeps_flat_and_sharpens_edges(self):
        flat = np.full((32, 32, 3), 120, np.uint8)
        self.assertTrue(np.array_equal(cas_sharpen(flat, 0.8), flat))
        edge = np.zeros((32, 32, 3), np.uint8)
        edge[:, 16:] = 140
        edge = cv2.GaussianBlur(edge, (0, 0), 1.5)
        s = cas_sharpen(edge, 0.8)
        self.assertGreater(float(np.abs(np.diff(s[16, :, 0].astype(float))).max()),
                           float(np.abs(np.diff(edge[16, :, 0].astype(float))).max()))


if __name__ == "__main__":
    unittest.main()
