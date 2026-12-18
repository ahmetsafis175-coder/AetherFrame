"""AETHERFRAME command line.

    python -m aetherframe demo   demo_30fps.mp4            # make a test clip
    python -m aetherframe interp in.mp4 out.mp4 --factor 2 # 30 -> 60 FPS (or --factor 3 / 4)
    python -m aetherframe interp in.mp4 out.mp4 --factor 2 --upscale 2 --sharpen 0.5
    python -m aetherframe bench                            # measured quality + speed report
    python -m aetherframe live  --source screen            # real-time viewer (see realtime/README)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(HERE, "models", "aethernet_v1.npz")


def _load_net(path, use):
    """AetherNet is opt-in: in phase 1 it adds ~0.1-0.3 dB for ~7x the CPU time (see benchmark)."""
    if not use:
        return None
    from .net import AetherNet
    if path and os.path.exists(path):
        return AetherNet.load(path)
    print(f"[warn] model not found at {path}; running engine without AetherNet", file=sys.stderr)
    return None


def cmd_demo(a):
    from .synth import write_demo_video
    write_demo_video(a.output, seed=a.seed, speed=a.speed, seconds=a.seconds)
    print("wrote", a.output)


def cmd_interp(a):
    from .interp import FrameGenerator
    from .upscale import cas_sharpen, upscale
    from .videoio import VideoSink, open_video, read_frames

    cap, fps, (w, h), n = open_video(a.input)
    net = _load_net(a.model, a.net)
    gen = FrameGenerator(a.flow, flow_scale=a.flow_scale, net=net)
    ow, oh = (int(round(w * a.upscale)), int(round(h * a.upscale))) if a.upscale != 1 else (w, h)
    sink = VideoSink(a.output, fps * a.factor, (ow, oh))

    def emit(f):
        if a.upscale != 1:
            f = upscale(f, a.upscale, sharpen=a.sharpen)
        elif a.sharpen > 0:
            f = cas_sharpen(f, a.sharpen)
        sink.write(f)

    prev, count, t0 = None, 0, time.time()
    for f in read_frames(cap):
        if prev is not None:
            emit(prev)
            for mid in gen.interpolate_multi(prev, f, a.factor - 1):
                emit(mid)
            count += 1
            if count % 10 == 0:
                el = time.time() - t0
                print(f"\r{count}/{max(n - 1, 1)} pairs  {count / el:.1f} pairs/s", end="", flush=True)
        prev = f
    if prev is not None:
        emit(prev)
    sink.close()
    print(f"\ndone: {a.output}  ({fps:.0f} -> {fps * a.factor:.0f} fps, {ow}x{oh}, "
          f"model={'AetherNet' if net else 'engine only'})")


def cmd_bench(a):
    from . import bench
    sys.argv = ["bench"] + (["--quick"] if a.quick else []) + ["--model", a.model]
    bench.main()


def cmd_live(a):
    from .realtime.run import main as live_main
    live_main(a)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aetherframe", description="AETHERFRAME frame generation engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="generate a 30 fps synthetic game-like test clip")
    d.add_argument("output")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--speed", type=float, default=8.0)
    d.add_argument("--seconds", type=float, default=4.0)
    d.set_defaults(fn=cmd_demo)

    i = sub.add_parser("interp", help="multiply the frame rate of a video")
    i.add_argument("input")
    i.add_argument("output")
    i.add_argument("--factor", type=int, default=2, choices=[2, 3, 4])
    i.add_argument("--flow", default="aether", help="aether | dis-fast | dis-medium")
    i.add_argument("--flow-scale", type=float, default=0.5, help="flow resolution (1.0 = full, 0.5 = half)")
    i.add_argument("--model", default=DEFAULT_MODEL)
    i.add_argument("--net", action="store_true", help="enable AetherNet refinement (slow on CPU; for the GPU phase)")
    i.add_argument("--upscale", type=float, default=1.0)
    i.add_argument("--sharpen", type=float, default=0.0, help="0..1 contrast-adaptive sharpening")
    i.set_defaults(fn=cmd_interp)

    b = sub.add_parser("bench", help="measured quality / speed benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--model", default=DEFAULT_MODEL)
    b.set_defaults(fn=cmd_bench)

    l = sub.add_parser("live", help="real-time capture -> generate -> display (Windows target)")
    l.add_argument("--source", default="screen", help="screen | window:<title> | video:<path> | synth")
    l.add_argument("--mode", default="window", choices=["window", "fullscreen", "overlay"])
    l.add_argument("--factor", type=int, default=2, choices=[2, 3, 4])
    l.add_argument("--flow-scale", type=float, default=0.0, help="flow resolution relative to capture; 0 = auto (~480 px wide)")
    l.add_argument("--fps", type=float, default=30.0, help="frame rate for synth/video sources")
    l.add_argument("--model", default=DEFAULT_MODEL)
    l.add_argument("--net", action="store_true", help="enable AetherNet refinement (CPU-heavy)")
    l.add_argument("--sharpen", type=float, default=0.0)
    l.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Esc/q)")
    l.add_argument("--headless", action="store_true", help="no window; just measure the pipeline")
    l.set_defaults(fn=cmd_live)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
