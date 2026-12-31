"""Vectorised orthographic scanline renderer: triangles or a flat image -> Frame of characters."""
from __future__ import annotations

import keyword
import re
from functools import cache
from pathlib import Path

import numpy as np

from .types import Camera, Frame

STYLES = ("ascii", "color", "code", "blocks")
RAMP = np.array(list(".,-~:;=!*#$@"))
MAX_TRIS = 150_000
AMBIENT = 0.25
MIN_LUM = 110.0        # darkest base colour; with TINT_FLOOR shading keeps colours above ~70
TINT_FLOOR = 0.6      # colour styles scale by TINT_FLOOR + (1 - TINT_FLOOR) * shade
# Light fixed to the camera, in view space (x right, y away from viewer, z up): upper left, toward viewer.
LIGHT = np.array([-0.5, -0.6, 0.8]) / np.linalg.norm([-0.5, -0.6, 0.8])
BLOCK_RGB = np.array([205, 215, 235], float)            # light grey with a cool tint
PALETTE = {                                             # syntax colours for "code" style
    "ident": (139, 233, 253), "punct": (255, 184, 108), "digit": (189, 147, 249),
    "keyword": (255, 121, 198), "string": (241, 250, 140), "comment": (98, 114, 164),
}


class Scene:
    """Triangles centred on the bbox centre, scaled into the unit bounding sphere, with unit face normals."""

    def __init__(self, tris, colors=None):
        v = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
        c = None if colors is None else np.asarray(colors, np.uint8).reshape(-1, 3)
        ok = np.isfinite(v).all(axis=(1, 2))
        v = v[ok]
        c = None if c is None else c[ok]
        if len(v):
            lo, hi = v.reshape(-1, 3).min(0), v.reshape(-1, 3).max(0)
            centre = (lo + hi) / 2
            radius = np.sqrt(((v.reshape(-1, 3) - centre) ** 2).sum(1).max())
            v = (v - centre) / (radius if radius > 0 else 1.0)
        if len(v) > MAX_TRIS:
            v, sel = _decimate(v, MAX_TRIS)
            c = None if c is None else c[sel]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        length = np.linalg.norm(n, axis=1)
        good = length > 1e-12
        self.v = np.ascontiguousarray(v[good])
        self.normals = n[good] / length[good, None]
        self.colors = None if c is None else _readable(c[good])  # (n, 3) float, never near black
        self.n = len(self.v)


def _decimate(v, target):
    """Snap vertices to an adaptive grid and drop collapsed/duplicate triangles so about `target` remain."""
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum()
    v32 = v.astype(np.float32)

    def snap(h):
        k = np.floor(v32 * np.float32(1 / h)).astype(np.int64) + int(2 / h) + 2
        size = int(4 / h) + 6                            # keys fit in int64 for h > ~1e-6
        key = k[..., 0] + size * (k[..., 1] + size * k[..., 2])
        keep = (key[:, 0] != key[:, 1]) & (key[:, 1] != key[:, 2]) & (key[:, 0] != key[:, 2])
        return k, key, keep

    h = max(np.sqrt(2 * area / target), 1e-5)            # ~2 surviving triangles per surface cell
    lo = hi = None                                        # lo: too many survive, hi: few enough
    for _ in range(40):
        count = int(snap(h)[2].sum())
        if count > target:
            lo = h
        else:
            hi = h
        if lo is not None and hi is not None:
            break
        h = h * 1.6 if hi is None else h / 1.6
    for _ in range(6):                                    # geometric bisection between lo and hi
        if lo is None or hi is None:
            break
        mid = np.sqrt(lo * hi)
        if snap(mid)[2].sum() > target:
            lo = mid
        else:
            hi = mid
    h = hi if hi is not None else h
    _, key, keep = snap(h)
    sel = np.flatnonzero(keep)
    key = key[keep]
    _, first = np.unique(np.sort(key, axis=1), axis=0, return_index=True)
    first.sort()
    key = key[first]
    # Each surviving vertex moves to the mean of the original vertices in its cell, not the cell centre,
    # so curved surfaces stay smooth instead of turning into staircase facets.
    cells, inv = np.unique(key.ravel(), return_inverse=True)
    src = v[keep][first].reshape(-1, 3)
    count = np.bincount(inv, minlength=len(cells))
    mean = np.stack([np.bincount(inv, src[:, i], len(cells)) for i in range(3)], 1) / count[:, None]
    return mean[inv].reshape(-1, 3, 3), sel[first]


def _readable(rgb):
    """Lift dark colours with grey so that, after shading, no colour falls near black."""
    rgb = rgb.astype(np.float64)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    return np.clip(rgb + np.maximum(MIN_LUM - lum, 0)[:, None], 0, 255)


def _rotation(yaw, pitch):
    a, b = np.radians(yaw), np.radians(pitch)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ rz


def _expand(counts):
    """For counts [2, 0, 3] return owner [0, 0, 2, 2, 2] and position-within-owner [0, 1, 0, 1, 2]."""
    owner = np.repeat(np.arange(len(counts)), counts)
    starts = np.cumsum(counts) - counts
    return owner, np.arange(len(owner)) - starts[owner]


def _mn(a):
    """Min over a length-3 last axis; much faster than a.min(-1) for many short rows."""
    return np.minimum(np.minimum(a[:, 0], a[:, 1]), a[:, 2])


def _mx(a):
    return np.maximum(np.maximum(a[:, 0], a[:, 1]), a[:, 2])


def _raster(scene, cam, w, h, aspect):
    """Return (h, w) brightness, NaN where empty. `aspect` = pixel height / pixel width."""
    shade = np.full(h * w, np.nan)
    tri_of = np.full(h * w, -1, np.int64)
    if scene.n == 0:
        return shade.reshape(h, w), tri_of.reshape(h, w)
    r = _rotation(cam.yaw, cam.pitch)
    p = (scene.v.reshape(-1, 3) @ r.T).reshape(-1, 3, 3)   # view space
    s = cam.zoom * min(w, h * aspect) / 2                 # unit sphere diameter fits the view at zoom 1
    x = p[..., 0] * s + w / 2 + cam.pan_x * w
    y = h / 2 - cam.pan_y * h - p[..., 2] * (s / aspect)
    d = -p[..., 1]                                        # bigger = nearer

    # Rows whose centres lie in [ymin, ymax); cull triangles that hit no pixel centre or are off-screen.
    ymin, ymax = _mn(y), _mx(y)
    r0 = np.maximum(np.ceil(ymin - 0.5), 0).astype(np.int64)
    r1 = np.minimum(np.ceil(ymax - 0.5) - 1, h - 1).astype(np.int64)
    keep = (r1 >= r0) & (_mx(x) > 0) & (_mn(x) < w)
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return shade.reshape(h, w), tri_of.reshape(h, w)
    x, y, d, r0, r1 = x[idx], y[idx], d[idx], r0[idx], r1[idx]

    # Edges with endpoints ordered by y, so a shared edge is computed bit-identically by both triangles.
    a, b = y[:, [0, 1, 2]], y[:, [1, 2, 0]]
    xa, xb = x[:, [0, 1, 2]], x[:, [1, 2, 0]]
    swap = a > b
    ylo, yhi = np.where(swap, b, a), np.where(swap, a, b)
    x0, x1 = np.where(swap, xb, xa), np.where(swap, xa, xb)
    dy = yhi - ylo
    slope = np.where(dy > 0, (x1 - x0) / np.where(dy > 0, dy, 1), 0)

    # Depth plane d = c + gx*x + gy*y.
    e1x, e1y, e1d = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0], d[:, 1] - d[:, 0]
    e2x, e2y, e2d = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0], d[:, 2] - d[:, 0]
    det = e1x * e2y - e1y * e2x
    det = np.where(det == 0, np.inf, det)
    gx = (e1d * e2y - e2d * e1y) / det
    gy = (e1x * e2d - e2x * e1d) / det
    c = d[:, 0] - gx * x[:, 0] - gy * y[:, 0]

    # Expand triangles into rows, find the span [xl, xr) at the row centre.
    t, k = _expand(r1 - r0 + 1)
    row = r0[t] + k
    yc = (row + 0.5)[:, None]
    lo_t, hi_t = ylo[t], yhi[t]
    cross = (yc >= lo_t) & (yc < hi_t)
    xs = x0[t] + (yc - lo_t) * slope[t]
    xl = _mn(np.where(cross, xs, np.inf))
    xr = _mx(np.where(cross, xs, -np.inf))
    c0 = np.maximum(np.ceil(xl - 0.5), 0).astype(np.int64)
    c1 = np.minimum(np.ceil(xr - 0.5) - 1, w - 1).astype(np.int64)

    # Expand rows into pixels.
    u, k = _expand(np.maximum(c1 - c0 + 1, 0))
    tri, row, col = t[u], row[u], c0[u] + k
    depth = c[tri] + gx[tri] * (col + 0.5) + gy[tri] * (row + 0.5)
    depth = np.clip(depth, _mn(d)[tri], _mx(d)[tri])

    # Z-buffer: pack quantised depth (high 32 bits) and triangle index (low 32) into one int64 key.
    q = np.clip((depth + 1.0) * 2.0**30, 0, 2**31 - 1).astype(np.int64)
    zbuf = np.full(h * w, -1, np.int64)
    np.maximum.at(zbuf, row * w + col, (q << 32) | idx[tri])
    hit = zbuf >= 0
    win = zbuf[hit] & 0xFFFFFFFF

    nrm = scene.normals[win] @ r.T
    nrm[nrm[:, 1] > 0] *= -1                              # face the viewer (bad winding is common)
    shade[hit] = AMBIENT + (1 - AMBIENT) * np.maximum(nrm @ LIGHT, 0)
    tri_of[hit] = win
    return shade.reshape(h, w), tri_of.reshape(h, w)


def _sample_image(img, cam, w, h, aspect):
    """Nearest-neighbour map of a flat (ih, iw) image into an (h, w) view with zoom/pan; NaN outside."""
    img = np.asarray(img, dtype=np.float64)
    ih, iw = img.shape
    if ih == 0 or iw == 0:
        return np.full((h, w), np.nan)
    s = cam.zoom * min(w / iw, h * aspect / ih)           # view width-units per image pixel
    ix = np.floor(((np.arange(w) + 0.5) - w / 2 - cam.pan_x * w) / s + iw / 2).astype(np.int64)
    iy = np.floor(((np.arange(h) + 0.5) - h / 2 + cam.pan_y * h) * aspect / s + ih / 2).astype(np.int64)
    okx, oky = (ix >= 0) & (ix < iw), (iy >= 0) & (iy < ih)
    out = img[np.clip(iy, 0, ih - 1)[:, None], np.clip(ix, 0, iw - 1)[None, :]]
    out[~(oky[:, None] & okx[None, :])] = np.nan
    return np.clip(out, 0, 1)


@cache
def _source():
    """partty's own source, whitespace removed, with a per-character RGB array (syntax colours)."""
    text = "\n".join(p.read_text(errors="replace") for p in sorted(Path(__file__).parent.rglob("*.py")))
    chars = np.array(list(text)) if text else np.array(["#"])
    cls = np.full(len(chars), "punct", dtype=object)
    cls[np.char.isalpha(chars) | (chars == "_")] = "ident"
    cls[np.char.isdigit(chars)] = "digit"
    kw = r"\b(?:" + "|".join(keyword.kwlist + ["self"]) + r")\b"
    token = re.compile(r"(?P<string>'''.*?'''|\"\"\".*?\"\"\"|'[^'\n]*'|\"[^\"\n]*\")|(?P<comment>#[^\n]*)"
                       r"|(?P<keyword>" + kw + ")", re.S)
    for m in token.finditer(text):                        # once, at first use
        cls[m.start():m.end()] = m.lastgroup
    keep = ~np.char.isspace(chars)
    rgb = np.array([PALETTE[c] for c in cls[keep]], float).reshape(-1, 3)
    return chars[keep], rgb


def _style(shade, style, rows, cols, base=None):
    """`base`: (h, w, 3) float colour per pixel from the triangles' colours, or None for uncoloured parts."""
    filled = ~np.isnan(shade)
    lum = np.where(filled, shade, 0.0)
    if style in ("ascii", "color"):
        chars = np.where(filled, RAMP[np.clip(np.rint(lum * (len(RAMP) - 1)), 0, len(RAMP) - 1).astype(int)], " ")
        if style == "ascii" or base is None:
            return Frame(chars.astype("<U1"))
        fg = base * (TINT_FLOOR + (1 - TINT_FLOOR) * lum)[..., None]
        return Frame(chars.astype("<U1"), fg=np.rint(fg).astype(np.uint8))
    if style == "code":
        src, rgb = _source()
        k = (np.cumsum(filled.ravel()) - 1) % len(src)  # k-th filled cell gets the k-th character
        chars = np.where(filled.ravel(), src[k], " ").reshape(rows, cols)
        fg = (rgb[k] * lum.ravel()[:, None]).reshape(rows, cols, 3)
        return Frame(chars.astype("<U1"), fg=np.rint(fg).astype(np.uint8))
    top, bot = filled[0::2], filled[1::2]
    if base is None:
        rgb = np.rint(lum[..., None] * BLOCK_RGB).astype(np.uint8)
    else:
        rgb = np.rint(base * (TINT_FLOOR + (1 - TINT_FLOOR) * lum)[..., None]).astype(np.uint8)
    ctop, cbot = rgb[0::2], rgb[1::2]
    chars = np.where(top, "▀", np.where(bot, "▄", " ")).astype("<U1")
    fg = np.where(top[..., None], ctop, cbot)
    bg = np.where(top[..., None], cbot, 0).astype(np.uint8)
    return Frame(chars, fg=fg, bg=bg)


AXIS_RGB = np.array([(235, 80, 80), (80, 200, 90), (90, 140, 255)], float)   # X red, Y green, Z blue
AXIS_W, AXIS_H = 15, 7                                  # marker box in cells, bottom-left corner
AXES_MIN = (40, 14)                                     # smaller views get no marker


def _axes(frame: Frame, cam: Camera, style: str) -> Frame:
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


def draw(scene_or_image, camera: Camera, cols: int, rows: int, style: str = "ascii", axes: bool = False) -> Frame:
    """Render a Scene (or a 2-D brightness image, NaN = empty) into a cols x rows Frame.

    axes=True adds the X/Y/Z marker for a Scene in views of at least 40x14 (never for a flat image)."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose one of {', '.join(STYLES)}")
    cols, rows = max(int(cols), 0), max(int(rows), 0)
    h, aspect = (2 * rows, 1.0) if style == "blocks" else (rows, 2.0)
    base = None
    if cols == 0 or rows == 0:
        shade = np.full((h, cols), np.nan)
    elif isinstance(scene_or_image, Scene):
        shade, tri_of = _raster(scene_or_image, camera, cols, h, aspect)
        colors = scene_or_image.colors
        if colors is not None and style in ("color", "blocks"):
            base = colors[np.maximum(tri_of, 0)]
    else:
        shade = _sample_image(scene_or_image, camera, cols, h, aspect)
    frame = _style(shade, style, rows, cols, base)
    if axes and isinstance(scene_or_image, Scene) and cols >= AXES_MIN[0] and rows >= AXES_MIN[1]:
        frame = _axes(frame, camera, style)
    return frame
