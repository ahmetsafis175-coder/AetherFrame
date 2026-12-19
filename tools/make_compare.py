"""Comparison video + ground-truth test on ANY gameplay clip.

  python3 -I tools/make_compare.py clip60.mp4 --out compare.mp4 [--width 640] [--start 0] [--seconds 5]

How it works (so the result is a real test, not a mock-up):
  * the clip must be recorded at ~60 FPS. Frames are numbered 0,1,2,3 ...
  * the EVEN frames play the part of a game running at 30 FPS (this is the input);
  * the ODD frames are real in-between frames; they are hidden from the engine and used only as the answer key;
  * the engine (same algorithm as the Windows app, Python reference build) generates every in-between frame;
  * we report PSNR against the real in-between frame for: frame repeat, linear blend, AETHERFRAME;
  * the output video (60 FPS, two panels stacked) shows the top panel = frame repeat, bottom = AETHERFRAME.

Run it from the AETHERFRAME root. Needs numpy, opencv-python and ffmpeg on the PATH.
A clip recorded at 30 FPS cannot be tested (there are no real in-between frames); the tool refuses it.
"""
import argparse, json, os, shutil, subprocess, sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from aetherframe.flow import AetherFlow            # noqa: E402
from aetherframe.interp import FrameGenerator      # noqa: E402
from aetherframe.metrics import psnr               # noqa: E402


def read_clip(path, width, start, seconds):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit("cannot open video: " + path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps < 50:
        sys.exit("the clip is %.1f FPS. The test needs a clip recorded at about 60 FPS (it hides every second real frame "
                 "and checks the engine against it)." % fps)
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(width) // 2 * 2
    h = int(round(h0 * w / w0)) // 2 * 2
    skip, take = int(round(start * fps)), int(round(seconds * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, skip)
    frames = []
    while len(frames) < take:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) if (w, h) != (w0, h0) else f)
    if len(frames) % 2:
        frames.pop()
    if len(frames) < 20:
        sys.exit("the clip is too short after --start (got %d frames)" % len(frames))
    return frames, fps, (w, h)


def label(img, text):
    out = img.copy()
    h, w = out.shape[:2]
    bar = max(22, h // 12)
    out[:bar] = (out[:bar] * 0.35).astype(np.uint8)
    scale = bar / 34.0
    cv2.putText(out, text, (8, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, int(scale + 0.5)), cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--out", default="compare.mp4")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--flow-scale", type=float, default=0.5)
    ap.add_argument("--crf", type=int, default=27)
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on the PATH")

    frames, fps, (w, h) = read_clip(a.clip, a.width, a.start, a.seconds)
    src, truth = frames[0::2], frames[1::2]
    gen = FrameGenerator(AetherFlow(global_init=False), a.flow_scale)   # the Windows app's algorithm (see tools/parity.py)
    n = len(src) - 1
    print("clip: %dx%d at %.1f FPS, %d frame pairs" % (w, h, fps, n))

    ffm = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (w, h * 2), "-r", "60",
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    top_txt, bot_txt = "30 FPS: every frame shown twice", "AETHERFRAME: 30 -> 60 FPS"
    res = {"repeat": [], "blend": [], "aether": []}
    for i in range(n):
        f0, f1, gt = src[i], src[i + 1], truth[i]
        mid = gen.interpolate(f0, f1, 0.5)
        blend = ((f0.astype(np.float32) + f1.astype(np.float32)) * 0.5 + 0.5).astype(np.uint8)
        res["repeat"].append(psnr(f0, gt)); res["blend"].append(psnr(blend, gt)); res["aether"].append(psnr(mid, gt))
        top0, top1 = label(f0, top_txt), label(f0, top_txt)
        bot0, bot1 = label(f0, bot_txt), label(mid, bot_txt)
        ffm.stdin.write(np.vstack([top0, bot0]).tobytes())
        ffm.stdin.write(np.vstack([top1, bot1]).tobytes())
        if (i + 1) % 20 == 0:
            print("\r%d/%d" % (i + 1, n), end="", flush=True)
    ffm.stdin.close(); ffm.wait()
    stats = {k: {"mean": round(float(np.mean(v)), 2), "min": round(float(np.min(v)), 2)} for k, v in res.items()}
    stats.update(pairs=n, width=w, height=h, source_fps=round(fps, 1), bytes=os.path.getsize(a.out))
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(stats, f, indent=1)
    print("\n" + json.dumps(stats))


if __name__ == "__main__":
    main()
