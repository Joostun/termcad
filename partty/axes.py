"""X/Y/Z orientation marker drawn over a rendered Frame, bottom-left."""
from __future__ import annotations

import numpy as np

from .types import Camera, Frame


def _rotation(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ rz


AXIS_RGB = np.array([(235, 80, 80), (80, 200, 90), (90, 140, 255)], float)   # X red, Y green, Z blue
AXIS_W, AXIS_H = 15, 7                                  # marker box in cells, bottom-left corner
AXES_MIN = (40, 14)                                     # smaller views get no marker


def draw_axes(frame: Frame, cam: Camera, style: str) -> Frame:
    """Overlay an X/Y/Z marker in the bottom-left corner, turned by the camera; only its own cells change.

    Same rotation and 2:1 cell correction as the part, no zoom or pan. Farthest axis first, letters last.
    An axis along the line of sight puts its letter at the origin: bright (upper case) toward the viewer,
    dim (lower case) away, so it reads without colour too.
    """
    rows, cols = frame.chars.shape
    chars = frame.chars.copy()
    fg = frame.fg.copy() if frame.fg is not None else np.full((rows, cols, 3), 255, np.uint8)
    bg = frame.bg.copy() if frame.bg is not None else None
    oy, ox = rows - 1 - AXIS_H // 2, AXIS_W // 2          # origin cell
    reach = AXIS_W // 2 - 1                               # 6 columns = 3 rows: the 2:1 cell shape
    p = _rotation(cam.yaw, cam.pitch)                     # columns are the rotated X, Y, Z axes
    marks = []                                            # (row, col, char, rgb), painted in order

    def put(r, c, ch, rgb):
        marks.append((r, c, ch, rgb))

    order = np.argsort(-p[1])                             # nearness is -y': farthest axis first
    letters, centre = [], None
    for i in order:
        sx, sz, near = p[0, i], p[2, i], -p[1, i]
        if np.hypot(sx, sz) < 0.25:                       # pointing along the line of sight
            centre = (i, near > 0)
            continue
        dx, dy = sx * reach, -sz * reach / 2
        angle = np.degrees(np.arctan2(-dy * 2, dx)) % 180 # visual angle, 0 = horizontal
        ch = "-" if angle < 22.5 or angle >= 157.5 else "/" if angle < 67.5 else "|" if angle < 112.5 else "\\"
        n = int(max(abs(round(dx)), abs(round(dy)), 1))
        for k in range(1, n):                             # n <= 6 cells per axis, three axes
            put(oy + round(dy * k / n), ox + round(dx * k / n), ch, AXIS_RGB[i])
        letters.append((oy + round(dy), ox + round(dx), "XYZ"[i], AXIS_RGB[i]))
    put(oy, ox, "+", np.array([200, 200, 200.0]))
    marks += letters
    if centre is not None:
        i, toward = centre
        put(oy, ox, "XYZ"[i] if toward else "xyz"[i], AXIS_RGB[i] if toward else AXIS_RGB[i] * 0.45)
    for r, c, ch, rgb in marks:
        if 0 <= r < rows and 0 <= c < cols:
            chars[r, c] = ch
            fg[r, c] = np.rint(rgb)
            if bg is not None:
                bg[r, c] = 0
    return Frame(chars, fg=fg, bg=bg)
