"""Image-enhancement test: how close does the app's upscaler / sharpener get back to the original picture?

  python3 -I tools/make_upscale_compare.py --tool /path/to/ae_cpu_test --out outdir

Method (a real test with an answer key):
  1. render a game-like test picture at 960x540 (aetherframe/synth.py; synthetic, NOT a real game) = the "original";
  2. shrink it to 480x270 with an area filter (as if the game rendered at half resolution);
  3. scale it back to 960x540 with the Windows app's own upscaler kernels (run on the CPU through `ae_cpu_test --upscale`)
     in every mode: nearest / bilinear / bicubic (Catmull-Rom) / Lanczos, Lanczos + sharpening 15 / 30 / 50 / 80 (the app's Light / Medium / Strong / Very strong),
     and the learned "AI" mode at strength Off / Light / Medium;
  4. compare each result with the original: PSNR and SSIM (higher = closer) and "sharpness" = how much fine contrast
     the picture has compared with the original (100 % = the same, above 100 % = over-sharpened).
Needs numpy, opencv-python and a built ae_cpu_test (cmake -S native -B build && cmake --build build --target ae_cpu_test).
Writes stats.json and the crops used on the website into --out.
"""
import argparse, json, os, subprocess, sys, tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aetherframe.metrics import psnr, ssim                  # noqa: E402
from aetherframe.synth import Scene, TEST_TEXTURES          # noqa: E402

W, H = 960, 540
CONFIGS = [  # key, (mode, sharpen 0..100): the sharpen values are the app's Light / Medium / Strong
    ("nearest", (0, 0)), ("bilinear", (1, 0)), ("bicubic", (2, 0)), ("lanczos", (3, 0)),
    ("lanczos_light", (3, 15)), ("lanczos_medium", (3, 30)), ("lanczos_strong", (3, 50)), ("lanczos_vstrong", (3, 80)),
    ("ai", (4, 0)), ("ai_light", (4, 15)), ("ai_medium", (4, 30)),     # "AI (learned)" at the app's Off / Light / Medium strength
]
SLIDER = (300, 170, 350, 196)      # x, y, w, h of the before/after crop (centre: sprite, crosshair, gravel)
TILE = (14, 498, 56, 32)           # x, y, w, h of the small zoom tile (HUD text "HP 87"); shown x3


def write_ppm(path, bgr):
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (bgr.shape[1], bgr.shape[0]) + bgr[:, :, ::-1].tobytes())


def read_ppm(path):
    d = open(path, "rb").read()
    parts = d.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], np.uint8).reshape(h, w, 3)[:, :, ::-1].copy()


def sharp(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def crop(img, c):
    x, y, w, h = c
    return img[y:y + h, x:x + w]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, help="path to the built ae_cpu_test")
    ap.add_argument("--out", default="upscale_out")
    ap.add_argument("--seeds", type=int, nargs="*", default=[201, 202])
    ap.add_argument("--frames", type=int, default=4, help="frames per seed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp()
    rows = {k: [] for k, _ in CONFIGS}
    first = None
    for sd in a.seeds:
        frames = Scene(sd, size=(W, H), speed=5, textures=TEST_TEXTURES, n_frames=a.frames + 1).render(a.frames)
        for fi, gt in enumerate(frames):
            small = cv2.resize(gt, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            write_ppm(tmp + "/in.ppm", small)
            ref_sharp = sharp(gt)
            outs = {}
            for key, (mode, sh) in CONFIGS:
                subprocess.run([a.tool, "--upscale", tmp + "/in.ppm", "--to", "%dx%d" % (W, H), "--mode", str(mode), "--sharpen", str(sh),
                                "--out", tmp + "/out.ppm"], check=True, stdout=subprocess.DEVNULL)
                o = read_ppm(tmp + "/out.ppm")
                outs[key] = o
                rows[key].append((psnr(o, gt), ssim(o, gt), 100.0 * sharp(o) / ref_sharp))
            if first is None:
                first = (gt, outs)
        print("seed", sd, "done", flush=True)
    stats = {k: {"psnr": round(float(np.mean([r[0] for r in v])), 2), "ssim": round(float(np.mean([r[1] for r in v])), 4),
                 "sharp": round(float(np.mean([r[2] for r in v])), 1)} for k, v in rows.items()}
    stats["_meta"] = {"size": "%dx%d" % (W, H), "input": "%dx%d" % (W // 2, H // 2), "frames": len(a.seeds) * a.frames}
    json.dump(stats, open(a.out + "/stats.json", "w"), indent=1)
    gt, outs = first
    cv2.imwrite(a.out + "/slider_before.png", crop(outs["bilinear"], SLIDER))
    cv2.imwrite(a.out + "/slider_after.png", crop(outs["ai_light"], SLIDER))
    cv2.imwrite(a.out + "/slider_original.png", crop(gt, SLIDER))
    tiles = dict(outs, original=gt)
    for k, img in tiles.items():
        t = crop(img, TILE)
        cv2.imwrite("%s/tile_%s.png" % (a.out, k), cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
