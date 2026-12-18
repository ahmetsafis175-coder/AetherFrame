"""Windows-only helpers (ctypes, no extra packages): find a game window, make our viewer a
borderless, always-on-top, click-through overlay that is excluded from screen capture
(so the capture never sees our own output = no feedback loop).

NOT TESTED in the build environment (Linux). Everything is guarded by try/except and reports why.
"""
from __future__ import annotations

import sys

IS_WINDOWS = sys.platform.startswith("win")

if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    _ENUM = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    GWL_STYLE, GWL_EXSTYLE = -16, -20
    WS_CAPTION, WS_THICKFRAME = 0x00C00000, 0x00040000
    WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = 0x00080000, 0x00000020, 0x00000080
    HWND_TOPMOST = -1
    SWP_FRAMECHANGED, SWP_SHOWWINDOW = 0x0020, 0x0040
    WDA_EXCLUDEFROMCAPTURE = 0x00000011


def find_window(title_part: str):
    """HWND of the first visible top-level window whose title contains `title_part` (case-insensitive)."""
    if not IS_WINDOWS:
        return None
    found = []

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if title_part.lower() in buf.value.lower():
                    found.append(hwnd)
        return True

    user32.EnumWindows(_ENUM(cb), 0)
    return found[0] if found else None


def client_rect(hwnd):
    """(left, top, right, bottom) of a window's client area in screen coordinates."""
    rc = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, pt.x + rc.right, pt.y + rc.bottom


def make_overlay(title: str, rect=None) -> str:
    """Turn the OpenCV window called `title` into a borderless topmost click-through overlay."""
    if not IS_WINDOWS:
        return "overlay mode needs Windows"
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return "viewer window not found"
    user32.SetWindowLongW(hwnd, GWL_STYLE, user32.GetWindowLongW(hwnd, GWL_STYLE) & ~(WS_CAPTION | WS_THICKFRAME))
    ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE) | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex)
    user32.SetLayeredWindowAttributes(hwnd, 0, 255, 2)  # LWA_ALPHA, fully opaque but click-through
    l, t, r, b = rect or (0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
    user32.SetWindowPos(hwnd, HWND_TOPMOST, l, t, r - l, b - t, SWP_SHOWWINDOW | SWP_FRAMECHANGED)
    ok = user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)  # Windows 10 2004+
    return "ok" if ok else "overlay active, but capture-exclusion unavailable (needs Windows 10 2004+)"
