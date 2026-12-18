"""Real-time pipeline: capture -> generate -> present, with adaptive quality.

  main thread : reads each new source frame, generates the in-between frames, queues them
  presenter   : its own thread, shows frames at evenly spaced times (owns the OpenCV window)

Cost model: for a source frame interval T, one pair must be processed in < T. The controller
measures this and steps down a quality ladder (AetherNet off -> lower flow resolution) when the
machine cannot keep up, and steps back up when there is headroom. Frames are never allowed to
stall the display: if generation is late, the real frame is shown as-is.

Phase-1 note: this is the Python reference pipeline. It proves the design and measures what a
given PC can do; the 1080p/60 target needs the native GPU engine (phase 2).
"""
from __future__ import annotations

import os
import queue
import threading
import time

import cv2
import numpy as np

from ..interp import FrameGenerator
from ..net import AetherNet
from ..upscale import cas_sharpen
from . import win32
from .sources import make_source

TITLE = "AETHERFRAME"


class NullViewer:
    def show(self, frame):
        pass

    def poll(self):
        return False

    def close(self):
        pass


class Viewer:
    def __init__(self, mode: str, size):
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        if mode == "fullscreen":
            cv2.setWindowProperty(TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(TITLE, min(size[0], 1280), min(size[1], 720))
        cv2.imshow(TITLE, np.zeros((size[1], size[0], 3), np.uint8))
        cv2.waitKey(1)
        if mode == "overlay":
            print("overlay:", win32.make_overlay(TITLE))

    def show(self, frame):
        cv2.imshow(TITLE, frame)

    def poll(self):
        return (cv2.waitKey(1) & 0xFF) in (27, ord("q"))

    def close(self):
        cv2.destroyAllWindows()


class Presenter(threading.Thread):
    def __init__(self, viewer):
        super().__init__(daemon=True)
        self.viewer, self.q = viewer, queue.Queue(maxsize=16)
        self.shown, self.stop_req, self.times = 0, False, []

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, due = item
            wait = due - time.perf_counter()
            if wait > 0.002:
                time.sleep(wait - 0.001)
            while time.perf_counter() < due:
                pass
            self.viewer.show(frame)
            self.times.append(time.perf_counter())
            self.shown += 1
            if self.viewer.poll():
                self.stop_req = True

    def push(self, frame, due):
        try:
            self.q.put_nowait((frame, due))
            return True
        except queue.Full:
            return False


class Grabber(threading.Thread):
    """Reads the source continuously (like a game that keeps running) and always exposes the newest
    frame plus the *true* source cadence, so a slow generator can skip frames instead of stalling."""

    def __init__(self, src):
        super().__init__(daemon=True)
        self.src, self.cv, self.latest, self.seq, self.dt, self.stop = src, threading.Condition(), None, 0, None, False
        self._last_t = None

    def run(self):
        while not self.stop:
            f, t = self.src.read()
            with self.cv:
                if self._last_t is not None and t - self._last_t > 1e-4:
                    g = t - self._last_t
                    self.dt = g if self.dt is None else 0.95 * self.dt + 0.05 * g
                self._last_t = t
                self.latest, self.seq = (f, t), self.seq + 1
                self.cv.notify_all()

    def next(self, last_seq, timeout=2.0):
        with self.cv:
            self.cv.wait_for(lambda: self.seq > last_seq, timeout)
            return (*self.latest, self.seq) if self.latest else (None, None, last_seq)


class Controller:
    """Quality ladder: (use_net, flow_scale multiplier)."""

    def __init__(self, has_net: bool):
        self.ladder = ([(True, 1.0)] if has_net else []) + [(False, 1.0), (False, 0.7), (False, 0.5), (False, 0.35)]
        self.lvl, self.ema, self.calm = 0, None, 0

    def update(self, compute_s: float, budget_s: float):
        self.ema = compute_s if self.ema is None else 0.8 * self.ema + 0.2 * compute_s
        if self.ema > 0.85 * budget_s and self.lvl < len(self.ladder) - 1:
            self.lvl += 1
            self.ema, self.calm = None, 0
        elif self.ema < 0.4 * budget_s and self.lvl > 0:
            self.calm += 1
            if self.calm > 90:
                self.lvl -= 1
                self.ema, self.calm = None, 0
        else:
            self.calm = 0

    @property
    def setting(self):
        return self.ladder[self.lvl]


def main(a):
    net = None
    if a.net and os.path.exists(a.model):
        net = AetherNet.load(a.model)
    src = make_source(a.source, a.fps)
    f, _ = src.read()
    h, w = f.shape[:2]
    base_fs = a.flow_scale if a.flow_scale > 0 else min(1.0, 480.0 / w)
    gen = FrameGenerator("aether", flow_scale=base_fs, net=net)
    ctl = Controller(net is not None)

    viewer = NullViewer() if a.headless else Viewer(a.mode, (w, h))
    pres = Presenter(viewer)
    pres.start()
    print(f"source {w}x{h} | factor x{a.factor} | flow {int(w * base_fs)}px wide | AetherNet={'on' if net else 'off'} "
          f"| Esc/q to quit")

    grab = Grabber(src)
    grab.start()
    prev, prev_t, prev_seq = f, time.perf_counter(), 0
    slot_end = time.perf_counter()
    comp_hist, late, pairs, skipped, t_begin, last_print = [], 0, 0, 0, time.perf_counter(), time.perf_counter()
    try:
        while not pres.stop_req:
            cur, ts, seq = grab.next(prev_seq)
            if cur is None or seq <= prev_seq or grab.dt is None:
                continue
            cadence = grab.dt                      # true source frame interval
            gap = ts - prev_t                      # real time spanned by this pair (>= cadence if frames were skipped)
            skipped += seq - prev_seq - 1
            use_net, mult = ctl.setting
            gen.net = net if use_net else None
            gen.flow_scale = base_fs * mult

            t0 = time.perf_counter()
            mids = gen.interpolate_multi(prev, cur, a.factor - 1)
            comp = time.perf_counter() - t0
            ctl.update(comp, cadence)
            comp_hist.append(comp)
            late += comp > cadence
            pairs += 1

            step = gap / a.factor
            start = max(time.perf_counter(), slot_end)
            seq_frames = [prev] + mids
            for k, fr in enumerate(seq_frames):
                out = cas_sharpen(fr, a.sharpen) if a.sharpen > 0 else fr
                pres.push(out, start + k * step)
            slot_end = start + len(seq_frames) * step
            prev, prev_t, prev_seq = cur, ts, seq

            now = time.perf_counter()
            if now - last_print >= 1.0:
                el = now - t_begin
                recent = comp_hist[-30:]
                print(f"\rsrc {1 / cadence:5.1f} fps -> out {pres.shown / el:5.1f} fps | compute {np.mean(recent) * 1000:5.1f} ms "
                      f"(budget {cadence * 1000:4.1f}) | quality L{ctl.lvl} | skipped src frames {skipped}   ",
                      end="", flush=True)
                last_print = now
            if a.seconds and now - t_begin > a.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        grab.stop = True
        pres.q.put(None)
        pres.join(timeout=2)
        src.close()
        viewer.close()
    el = time.perf_counter() - t_begin
    print(f"\n\nsummary: {pairs} source pairs in {el:.1f}s | displayed {pres.shown} frames = {pres.shown / el:.1f} fps"
          f" | source {1 / grab.dt:.1f} fps | mean compute {np.mean(comp_hist) * 1000:.1f} ms, p95 {np.percentile(comp_hist, 95) * 1000:.1f} ms "
          f"| late pairs {100 * late / max(pairs, 1):.0f}% | skipped source frames {skipped} | final quality level L{ctl.lvl}")
