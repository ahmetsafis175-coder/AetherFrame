"""Video input/output helpers (OpenCV for decode, OpenCV or ffmpeg for encode)."""
from __future__ import annotations

import os
import shutil
import subprocess

import cv2


def open_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, (w, h), n


def read_frames(cap):
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


class VideoSink:
    """Writes frames to mp4; if ffmpeg exists the result is re-encoded to H.264 (small, plays everywhere)."""

    def __init__(self, path: str, fps: float, size, h264: bool = True):
        self.path, self.size = path, size
        self.h264 = h264 and shutil.which("ffmpeg") is not None
        self._tmp = path + ".tmp.mp4" if self.h264 else path
        self.vw = cv2.VideoWriter(self._tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.vw.isOpened():
            raise RuntimeError("cannot open video writer")

    def write(self, frame):
        self.vw.write(frame)

    def close(self):
        self.vw.release()
        if self.h264:
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self._tmp, "-c:v", "libx264", "-crf", "18",
                                "-preset", "veryfast", "-pix_fmt", "yuv420p", self.path])
            if r.returncode == 0:
                os.remove(self._tmp)
            else:  # keep the mp4v file if re-encode failed
                os.replace(self._tmp, self.path)
