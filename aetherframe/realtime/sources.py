"""Frame sources for the live pipeline. Each source exposes read() -> (frame_bgr_uint8, t_seconds),
blocking until a NEW frame exists, and close()."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from . import win32


class _Paced:
    """Base for file/synthetic sources that must be paced like a live game."""

    def __init__(self, fps: float):
        self.dt = 1.0 / fps
        self._next = None

    def _wait(self):
        now = time.perf_counter()
        if self._next is None:
            self._next = now
        if self._next > now:
            time.sleep(self._next - now)
        self._next += self.dt
        return time.perf_counter()

    def close(self):
        pass


class SynthSource(_Paced):
    """Game-like synthetic scene, rendered ahead of time and looped."""

    def __init__(self, fps=30.0, size=(960, 540), speed=8.0, seconds=4):
        super().__init__(fps)
        from ..synth import Scene
        n = int(fps * seconds * 2)
        sc = Scene(3, size=size, speed=speed, n_frames=n)
        self.frames = [sc.render_frame(i) for i in range(0, n, 2)]
        self.i = 0

    def read(self):
        t = self._wait()
        f = self.frames[self.i % len(self.frames)]
        self.i += 1
        return f, t


class VideoSource(_Paced):
    def __init__(self, path: str, fps: float = 0.0):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(path)
        super().__init__(fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.cap = cap

    def read(self):
        t = self._wait()
        ok, f = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        return f, t

    def close(self):
        self.cap.release()


class ScreenSource:
    """Desktop / window capture. Prefers `dxcam` (DXGI Desktop Duplication, GPU-fast), falls back to `mss`.
    window:<title> captures the client area of that window (the game should be in borderless/windowed mode)."""

    def __init__(self, window_title: str | None = None):
        self.region = None
        if window_title:
            hwnd = win32.find_window(window_title)
            if not hwnd:
                raise RuntimeError(f"window containing '{window_title}' not found (Windows only)")
            self.region = win32.client_rect(hwnd)
        self.backend, self._cam, self._last_t = None, None, 0.0
        try:
            import dxcam
            self._cam = dxcam.create(output_color="BGR")
            self._cam.start(region=self.region, target_fps=0, video_mode=False)
            self.backend = "dxcam"
        except Exception:
            try:
                import mss
                self._mss = mss.mss()
                l, t, r, b = self.region or (0, 0, *self._screen_size())
                self._mon = {"left": l, "top": t, "width": r - l, "height": b - t}
                self.backend = "mss"
            except Exception as e:
                raise RuntimeError("screen capture needs `pip install dxcam` (recommended) or `pip install mss`") from e
        self._lock = threading.Lock()

    @staticmethod
    def _screen_size():
        if win32.IS_WINDOWS:
            return win32.user32.GetSystemMetrics(0), win32.user32.GetSystemMetrics(1)
        import mss
        m = mss.mss().monitors[1]
        return m["width"], m["height"]

    def read(self):
        if self.backend == "dxcam":
            while True:
                f = self._cam.get_latest_frame()
                t = time.perf_counter()
                if f is not None and t - self._last_t > 0.002:
                    self._last_t = t
                    return f, t
                time.sleep(0.001)
        shot = np.asarray(self._mss.grab(self._mon))[:, :, :3]
        return np.ascontiguousarray(shot), time.perf_counter()

    def close(self):
        if self._cam is not None:
            try:
                self._cam.stop()
            except Exception:
                pass


def make_source(spec: str, fps: float):
    if spec == "synth":
        return SynthSource(fps)
    if spec.startswith("video:"):
        return VideoSource(spec[6:], fps)
    if spec == "screen":
        return ScreenSource()
    if spec.startswith("window:"):
        return ScreenSource(spec[7:])
    raise ValueError("source must be screen | window:<title> | video:<path> | synth")
