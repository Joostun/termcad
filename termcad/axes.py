"""X/Y/Z orientation marker drawn over a rendered Frame, bottom-left, in braille dots."""
from __future__ import annotations

import numpy as np

from .types import Camera, Frame


def _rotation(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ rz


AXIS_RGB = np.array([(220, 95, 95), (100, 190, 110), (105, 145, 235)], float)  # X red, Y green, Z blue, softened
DIM = 0.5                                               # away-pointing letter at the origin
AXIS_W, AXIS_H = 15, 7                                  # marker area in cells
AXES_MIN = (40, 14)                                     # smaller views get no marker
DOT_W, DOT_H = 2 * AXIS_W, 4 * AXIS_H                   # 30 x 28 braille dots, roughly square
ORIGIN = (15, 14)                                       # origin dot (x right, y down): cell (7, 3)
AXIS_LEN = 11                                           # dots per axis before projection
LETTER_GAP = 3                                          # letter sits this many dots past the line end
HIDE_LEN = 0.15                                         # shorter projection = along the line of sight
# braille bit for dot (dx, dy) inside a 2x4 cell: left column 1,2,4,64; right column 8,16,32,128
_BIT = np.array([[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]])


def _layout(cam: Camera):
    """Marker geometry in dot / cell coordinates of the 15x7 area (x right, y down).

    Returns (axes, letters): axes is a far-to-near list of (axis, set of (x, y) dots); letters is a
    far-to-near list of (axis, (row, col), char, rgb). Pure function, used by draw_axes and the tests.
    """
    p = _rotation(cam.yaw, cam.pitch)                   # columns are the rotated X, Y, Z axes
    ox, oy = ORIGIN
    axes, letters = [], []
    for i in np.argsort(-p[1]):                         # nearness is -y': farthest axis first
        sx, sz, near = p[0, i], -p[2, i], -p[1, i]      # screen right, screen down, toward the viewer
        length = np.hypot(sx, sz)
        if length < HIDE_LEN:                           # along the line of sight: letter only, at origin
            toward = near > 0
            ch, rgb = ("XYZ"[i], AXIS_RGB[i]) if toward else ("xyz"[i], AXIS_RGB[i] * DIM)
            letters.append((i, (oy // 4, ox // 2), ch, rgb))
            continue
        n = int(np.ceil(AXIS_LEN * length * 3)) + 1     # <= 1/3 dot per step: rounded samples stay 8-connected
        t = np.linspace(0, AXIS_LEN, n + 1)
        xs, ys = np.rint(ox + sx * t).astype(int), np.rint(oy + sz * t).astype(int)
        keep = (xs >= 0) & (xs < DOT_W) & (ys >= 0) & (ys < DOT_H)
        axes.append((i, set(zip(xs[keep].tolist(), ys[keep].tolist()))))
        reach = AXIS_LEN * length + LETTER_GAP          # in dots, along the projected direction
        lx = min(max(int(round(ox + sx / length * reach)), 0), DOT_W - 1)
        ly = min(max(int(round(oy + sz / length * reach)), 0), DOT_H - 1)
        letters.append((i, (ly // 4, lx // 2), "XYZ"[i], AXIS_RGB[i]))
    return axes, letters


def draw_axes(frame: Frame, cam: Camera, style: str) -> Frame:
    """Overlay an X/Y/Z marker bottom-left, turned by the camera; only its own cells change.

    The 15x7-cell area sits 1 column from the left edge and 1 row above the status line: the status
    line is the row directly under the frame, so the area covers frame rows rows-8 .. rows-2 and
    columns 1 .. 15, and the frame's last row is left alone. Each axis is an 11-dot braille line from
    the origin; cells shared by lines OR their dots and take the nearer axis's colour (farthest drawn
    first). Letters go last, about 3 dots past each line end, and replace whatever braille was in their
    cell; nearer letters win. A cell that gets dots or a letter replaces the part's cell entirely
    (char, fg, and bg = 0 when the frame has a bg, e.g. "blocks"); all other cells keep the part.
    An axis along the line of sight shows only its letter at the origin: upper case and bright toward
    the viewer, lower case and dim away, so it reads without colour too. Works for any style string.
    """
    rows, cols = frame.chars.shape
    chars = frame.chars.copy()
    fg = frame.fg.copy() if frame.fg is not None else np.full((rows, cols, 3), 255, np.uint8)
    bg = frame.bg.copy() if frame.bg is not None else None
    top, left = rows - 1 - AXIS_H, 1                    # frame position of the area's top-left cell
    axes, letters = _layout(cam)
    bits = np.zeros((AXIS_H, AXIS_W), int)
    rgb = np.zeros((AXIS_H, AXIS_W, 3))
    for i, dots in axes:                                # far to near: nearer colour overwrites
        for x, y in dots:
            bits[y // 4, x // 2] |= _BIT[x % 2, y % 4]
            rgb[y // 4, x // 2] = AXIS_RGB[i]
    cells = {(r, c): (chr(0x2800 + bits[r, c]), rgb[r, c]) for r, c in zip(*np.nonzero(bits))}
    for _, rc, ch, col in letters:                      # far to near: nearer letter keeps a shared cell
        cells[rc] = (ch, col)
    for (r, c), (ch, col) in cells.items():
        fr, fc = top + r, left + c
        if 0 <= fr < rows and 0 <= fc < cols:
            chars[fr, fc] = ch
            fg[fr, fc] = np.rint(col)
            if bg is not None:
                bg[fr, fc] = 0
    return Frame(chars, fg=fg, bg=bg)
