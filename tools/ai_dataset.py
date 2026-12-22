#!/usr/bin/env python3
"""Cut real gameplay clips into the pictures the AETHERFRAME AI tools need.

  python3 -I tools/ai_dataset.py clip1.mp4 clip2.mkv --out data/train
  python3 -I tools/ai_dataset.py other_clip.mp4       --out data/eval      # a DIFFERENT clip for the honest test

What it writes under --out:
  triplets/<clip>_<frame>/f0.png f1.png f2.png meta.json
      three consecutive source frames. The app gets f0 and f2 (a 30 fps pair when the clip is 60 fps) and has to
      invent f1; f1 is the truth to compare against (tools/ai_eval.py does that).
  hr/<clip>_<frame>.png
      sharp full pictures for training the "AI (learned)" upscale filters (tools/ai_upscale.py train --real-hr).
  report.txt
      what was kept and why the rest was dropped.

What it throws away (they would only spoil the numbers):
  * scene cuts and fades (nothing to interpolate)    * standing still (the answer is trivially right)
  * clips below ~50 fps: the middle frame is then not "half a frame in between" for the game's real speed.

Clip advice: 1080p, 60 fps, high bitrate or lossless (recorded with OBS at CQP 14-18 or similar), 10-30 s each, from
different places / speeds of the game. HUD ON, like you really play. The pictures are scaled to --width (960 by default;
16:9 clips are not cropped, other shapes are centre-cropped to 16:9).
"""
import argparse, json, os, re, shutil, subprocess, sys
import numpy as np
import cv2


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate,nb_frames",
                        "-of", "json", path], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("ffprobe cannot read %s: %s" % (path, r.stderr.strip()[:200]))
    s = json.loads(r.stdout)["streams"][0]
    n, d = (s.get("avg_frame_rate") or "0/1").split("/")
    fps = float(n) / float(d) if float(d) else 0.0
    return int(s["width"]), int(s["height"]), fps


def frames(path, w, h, ow, oh, skip_s=0.0, max_s=0.0):
    """Yield BGR frames of the clip, centre-cropped to the output shape and scaled to ow x oh (decoded by ffmpeg)."""
    ar = ow / oh
    cw = w if w / h <= ar else int(round(h * ar)) // 2 * 2         # centre crop to the output aspect
    ch = h if w / h >= ar else int(round(w / ar)) // 2 * 2
    vf = "crop=%d:%d,scale=%d:%d:flags=area" % (min(cw, w), min(ch, h), ow, oh)
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(skip_s)] if skip_s else []) + ["-i", path] + (["-t", str(max_s)] if max_s else []) + \
          ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = ow * oh * 3
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                return
            yield np.frombuffer(b, np.uint8).reshape(oh, ow, 3)
    finally:
        p.stdout.close()
        p.terminate()
        p.wait()


def small_gray(f):
    return cv2.cvtColor(cv2.resize(f, (192, 108), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def is_cut(g_prev, g_cur, corr_thr):
    """A scene cut changes the whole brightness histogram; a fast camera pan moves the picture but keeps its histogram."""
    h0 = cv2.calcHist([g_prev], [0], None, [48], [0, 256])
    h1 = cv2.calcHist([g_cur], [0], None, [48], [0, 256])
    corr = cv2.compareHist(h0, h1, cv2.HISTCMP_CORREL)
    return corr < corr_thr or abs(float(g_cur.mean()) - float(g_prev.mean())) > 40.0


def motion_px(f0, f2, out_w):
    """Rough size of the biggest motions between f0 and f2 in pixels of the output picture (90th percentile of a quick Farneback flow)."""
    a = cv2.cvtColor(cv2.resize(f0, (320, int(320 * f0.shape[0] / f0.shape[1])), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(f2, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 5, 1.1, 0)
    mag = np.hypot(fl[..., 0], fl[..., 1])
    return float(np.percentile(mag, 90)) * out_w / a.shape[1]


def bucket(px, out_w):
    r = px / (out_w / 960.0)            # thresholds are for a 960 px wide picture, per two source frames
    return "small" if r < 6 else ("medium" if r < 20 else "large")


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(name))[0])[:40] or "clip"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960, help="width of the saved pictures (height follows 16:9)")
    ap.add_argument("--stride", type=int, default=12, help="frames between the starts of two triplets (default 12 = 5 per second at 60 fps)")
    ap.add_argument("--hr-every", type=int, default=24, help="one sharp picture for the upscaler training every N frames")
    ap.add_argument("--max-triplets", type=int, default=400, help="per clip")
    ap.add_argument("--cut-corr", type=float, default=0.80, help="brightness-histogram correlation below which two neighbouring frames are a scene cut")
    ap.add_argument("--static-thr", type=float, default=0.35, help="mean absolute difference between f0 and f2 below which the picture stands still")
    ap.add_argument("--min-fps", type=float, default=50.0)
    ap.add_argument("--skip", type=float, default=0.0, help="seconds to skip at the start of every clip (menus, loading)")
    ap.add_argument("--seconds", type=float, default=0.0, help="read at most this many seconds of every clip (0 = all)")
    a = ap.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("ffmpeg / ffprobe are not on the PATH")
    ow = a.width // 2 * 2
    oh = int(round(ow * 9 / 16)) // 2 * 2
    td, hd = os.path.join(a.out, "triplets"), os.path.join(a.out, "hr")
    os.makedirs(td, exist_ok=True)
    os.makedirs(hd, exist_ok=True)
    lines, tot = [], {"triplets": 0, "hr": 0, "cut": 0, "static": 0, "small": 0, "medium": 0, "large": 0}
    used = set()
    for clip in a.clips:
        w, h, fps = probe(clip)
        name = safe(clip)
        while name in used:
            name += "x"
        used.add(name)
        note = ""
        if fps and fps < a.min_fps:
            note = "  WARNING: %.1f fps - the middle frame is not a real in-between at that speed; use a 60 fps recording" % fps
        lines.append("%s: %dx%d, %.2f fps%s" % (clip, w, h, fps, note))
        print(lines[-1], flush=True)
        buf, g, kept, cut_n, stat_n, hr_n = [], [], 0, 0, 0, 0
        last_cut = -10 ** 9
        next_start = 0
        for i, f in enumerate(frames(clip, w, h, ow, oh, a.skip, a.seconds)):
            gi = small_gray(f)
            if g and is_cut(g[-1], gi, a.cut_corr):
                last_cut = i
            buf.append(f); g.append(gi)
            buf, g = buf[-3:], g[-3:]
            if a.hr_every and i % a.hr_every == 0 and i - last_cut > 2 and hr_n < a.max_triplets:
                cv2.imwrite(os.path.join(hd, "%s_%06d.png" % (name, i)), f)
                hr_n += 1
            if len(buf) < 3 or i < next_start or kept >= a.max_triplets:
                continue
            if i - last_cut < 3:                       # a cut inside or right before the three frames
                cut_n += 1
                continue
            if float(np.abs(g[0].astype(np.float32) - g[2].astype(np.float32)).mean()) < a.static_thr:
                stat_n += 1
                continue
            px = motion_px(buf[0], buf[2], ow)
            b = bucket(px, ow)
            d = os.path.join(td, "%s_%06d" % (name, i - 1))
            os.makedirs(d, exist_ok=True)
            for k in range(3):
                cv2.imwrite(os.path.join(d, "f%d.png" % k), buf[k])
            with open(os.path.join(d, "meta.json"), "w") as m:
                json.dump({"clip": name, "frame": i - 1, "fps": fps, "motion_px_p90": round(px, 2), "bucket": b, "size": [ow, oh]}, m)
            kept += 1
            tot[b] += 1
            next_start = i + a.stride
        tot["triplets"] += kept; tot["hr"] += hr_n; tot["cut"] += cut_n; tot["static"] += stat_n
        lines.append("  kept %d triplets, %d sharp pictures; dropped %d near scene cuts, %d standing still" % (kept, hr_n, cut_n, stat_n))
        print(lines[-1], flush=True)
    lines.append("TOTAL %d triplets (small motion %d, medium %d, large %d), %d sharp pictures" % (tot["triplets"], tot["small"], tot["medium"], tot["large"], tot["hr"]))
    print(lines[-1])
    if tot["triplets"] and (tot["large"] == 0):
        lines.append("note: no large-motion triplets - add a clip with fast camera turns if you want to test that case")
        print(lines[-1])
    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    if not tot["triplets"]:
        sys.exit("no usable triplets: the clips may be too short, static, or all scene cuts")


if __name__ == "__main__":
    main()
