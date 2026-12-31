"""Vectorised orthographic scanline renderer: triangles or a flat image -> Frame of characters.

Pixels are square: SUB_X x SUB_Y = 2 x 4 per terminal cell (a cell is about twice as tall as wide). "hd"
turns each pixel into one braille dot; ascii/code average a cell's 8 pixels (antialiased edges,
smooth shading); blocks uses one pixel per half block. Shading is Gouraud with crease-aware corner
normals, so a small turn changes shading smoothly instead of flipping whole facets between ramp levels,
and every dither is anchored to the screen so its pattern never crawls with the part.

Colour is a separate choice from the style (COLOR_MODES): "off" (white; blocks grey, code syntax colours),
"file" (the part's own per-triangle colours), "direction" (tint by which way the surface faces, in model
space, so it is fixed to the part: X red, Y green, Z blue like the axis marker, interpolated per pixel from
the corner normals so curves blend smoothly) and "solid" (one colour). Colour only tints: the characters
still carry the shading, and the tint never drops below a readable floor.

Parts of the model can be hidden or highlighted (the tree panel): draw(hidden=..., highlight=...) take
ranges or masks of Model.tris indices; Scene.src maps each drawn triangle back to its Model.tris index
(through dropped, non-finite and decimated triangles), so a selection survives everything Scene does.
Hidden triangles are culled before raster; highlighted cells are re-tinted HIGHLIGHT_RGB on top of any
style and colour mode, still shaded by the same characters.

Detail: a Scene keeps two meshes, scene.full (every triangle, up to FULL_MAX_TRIS) and scene.fast
(decimated to about MAX_TRIS; the same object for smaller parts). draw(..., detail="fast") is for every
frame while the view moves (under 33 ms at 120x40 for a 1M-triangle part); detail="full" is for the one
frame drawn when input stops, or a still picture. Selections map through each mesh's own src.

Bounded work: every frame rasterises in pieces of at most CHUNK_PIXELS pixels, nearest triangles first
when it needs more than one, and stops after FRAME_PIXELS pixels / FRAME_ROWS rows with Frame.partial
set, so thousands of stacked full-view sheets or huge triangles zoomed far in cannot exhaust memory.
"""
from __future__ import annotations

import keyword
import re
from functools import cache
from pathlib import Path

import numpy as np

from .axes import AXES_MIN, AXIS_RGB, draw_axes
from .types import Camera, Frame

STYLES = ("hd", "ascii", "code", "blocks")
COLOR_MODES = ("off", "file", "direction", "solid")
DEFAULT_SOLID = (255, 136, 0)
RAMP = np.array(list(".,-~:;=!*#$@"))
MAX_TRIS = 400_000         # the moving ("fast") mesh is decimated to about this many triangles
FULL_MAX_TRIS = 1_500_000  # the "full" mesh too, above this
DECIMATE_PIECE = 1 << 20   # _decimate snaps this many triangles at a time
INPUT_MAX_TRIS = 1_500_000  # limit_input's cap (run in the loader process, so the viewer never gets more)
# Scene memory (measured on macOS, 1M / 1.5M-triangle tori): it keeps ~200 bytes per full-mesh triangle,
# plus ~85 MB for the fast mesh when the input is above MAX_TRIS, and its build peaks at ~460 bytes per
# input triangle of process RSS (1M: +458 MB; 1.5M: +680 MB). macOS keeps freed memory for reuse, so the
# process stays near that peak. At INPUT_MAX_TRIS the input array (108 MB) plus the build stay under 1 GB.
DETAILS = ("fast", "full")
# Raster work bounds: memory per piece and work per frame stay fixed however much the triangles cover
# (thousands of stacked sheets, a few huge triangles zoomed far in). A frame that hits FRAME_* keeps the
# nearest triangles and sets Frame.partial.
CHUNK_PIXELS = 1 << 22     # pixels (~4M) expanded at once
CHUNK_ROWS = 1 << 20       # triangle rows expanded at once
FRAME_PIXELS = 1 << 24     # pixels per frame (~16M; 1M-triangle parts at 400x100 use well under 1M)
FRAME_ROWS = 1 << 23       # rows per frame
CELL_ASPECT = 2.0      # terminal cell height / width
SUB_X, SUB_Y = 2, 4    # pixels per cell; pixel aspect = CELL_ASPECT * SUB_X / SUB_Y = 1
AMBIENT = 0.25
MIN_LUM = 110.0        # darkest base colour; with TINT_FLOOR shading keeps colours above ~70
TINT_FLOOR = 0.6      # colour styles scale by TINT_FLOOR + (1 - TINT_FLOOR) * shade
# Light fixed to the camera, in view space (x right, y away from viewer, z up): upper left, toward viewer.
LIGHT = np.array([-0.5, -0.6, 0.8]) / np.linalg.norm([-0.5, -0.6, 0.8])
GRAZE = 0.25           # |n . view| below this fades the side-light term, so near edge-on flips don't jump
SMOOTH_COS = np.cos(np.radians(35))   # corners whose faces bend less than this share a smooth normal
CREASE_COS = np.cos(np.radians(40))   # hd draws an edge where neighbouring faces bend more than this
EDGE_DEPTH = 2.0       # hd draws an edge where depth jumps by more than this many pixels
FIT = 0.94             # fit_zoom fills this fraction of the view's tighter dimension
BLOCK_RGB = np.array([205, 215, 235], float)            # light grey with a cool tint
PALETTE = {                                             # syntax colours for "code" style
    "ident": (139, 233, 253), "punct": (255, 184, 108), "digit": (189, 147, 249),
    "keyword": (255, 121, 198), "string": (241, 250, 140), "comment": (98, 114, 164),
}


def _bayer(n):
    """n x n ordered-dither thresholds in (0, 1)."""
    m = np.zeros((1, 1), int)
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


# Ordered dither, anchored to the screen (index by absolute pixel / cell position, never by the part), so a
# small change in shade flips a few scattered dots or cells instead of a whole face at once.
BAYER_PX = _bayer(8)       # hd: per pixel; one level step flips 1 dot in 64 (one cell in 8)
BAYER_CELL = _bayer(4)     # ascii: per cell, between the two nearest ramp characters
DITHER = 0.5               # ramp dither amplitude, in ramp steps
# Braille bit of the dot at (row, col) inside a cell's 4x2 pixels.
BRAILLE_BIT = np.array([[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]])
BRAILLE = np.array([" "] + [chr(0x2800 + i) for i in range(1, 256)])   # no dots -> blank, never U+2800
BLOCK_SUB = 1               # blocks: pixels per half block, each way (square pixels either way)
HD_DENSITY = (0.12, 0.80)   # dot density for the darkest / brightest shade; edges are solid
HIGHLIGHT_RGB = np.array([217, 119, 87], float)   # the accent colour (#d97757) for the selected component


class Mesh:
    """One drawable version of a Scene's triangles: corners in the unit bounding sphere, unit face
    normals and per-corner normals (smoothed across gentle bends, the face normal across creases).

    src[i] is the index in the input `tris` of drawn triangle i (after decimation: of the original
    triangle it was kept from), so ranges of Model.tris map onto drawn triangles (see select)."""

    def __init__(self, xyz, c, src, n_src):
        """xyz: (3, n, 3) contiguous x, y, z of each corner, kept as is (not copied) when every
        triangle is non-degenerate; c: (n, 3) uint8 colours or None; src: (n,) input indices."""
        n = _face_cross(xyz)
        length = np.linalg.norm(n, axis=1)
        good = length > 1e-12
        if good.all():
            n /= length[:, None]
        else:
            xyz, n, length, src = xyz[:, good], n[good] / length[good, None], length[good], src[good]
            c = None if c is None else c[good]
        self.n_src = n_src
        self.xyz = xyz                                    # (3, n, 3): x, y, z of each corner
        self.normals = n
        self.n = xyz.shape[1]
        self.corner_normals, self.points = _corner_normals(xyz, n, length)
        del length
        self.colors = None if c is None else _readable(c)  # (n, 3) float, never near black
        self.src = src
        self._masks = {}                                  # "hidden"/"highlight" -> (selection, mask)

    @property
    def v(self):
        """(n, 3, 3) corners (a view of xyz; the corners are stored once)."""
        return self.xyz.transpose(1, 2, 0)

    def select(self, sel, slot=None):
        """Boolean mask over drawn triangles for a selection of input triangles: a (start, stop) range,
        a list of ranges, or a boolean array over the input; None -> None. With a slot name the last
        answer is cached, so passing the same selection every frame costs nothing."""
        if sel is None:
            return None
        if slot is not None:
            hit = self._masks.get(slot)
            if hit is not None and (hit[0] is sel or (not isinstance(sel, np.ndarray)
                                                      and not isinstance(hit[0], np.ndarray) and hit[0] == sel)):
                return hit[1]
        if isinstance(sel, np.ndarray) and sel.dtype == bool:
            src_mask = np.zeros(self.n_src, bool)
            k = min(len(sel), self.n_src)
            src_mask[:k] = sel[:k]
            mask = src_mask[self.src]
        else:
            ranges = [sel] if len(sel) == 2 and np.isscalar(sel[0]) else list(sel)
            if len(ranges) == 1:
                a, b = ranges[0]
                mask = (self.src >= a) & (self.src < b)
            else:
                src_mask = np.zeros(self.n_src, bool)
                for a, b in ranges:
                    src_mask[max(int(a), 0):max(int(b), 0)] = True
                mask = src_mask[self.src]
        if slot is not None:
            self._masks[slot] = (sel if isinstance(sel, np.ndarray) else _frozen(sel), mask)
        return mask


class Scene:
    """Triangles centred on the bbox centre and scaled into the unit bounding sphere, kept at two levels
    of detail (each a Mesh, with its own src map back to the input):

      scene.full  every finite, non-degenerate input triangle (decimated only above FULL_MAX_TRIS)
      scene.fast  decimated to about MAX_TRIS for drawing while the view moves; the same object as
                  scene.full when the input has at most MAX_TRIS triangles

    draw(..., detail="fast" | "full") picks one; scene.mesh(detail) returns it. The attributes n, v,
    normals, colors, xyz, corner_normals, points, src and select() of the Scene itself are those of
    scene.fast (what draw draws by default). fit_zoom and focus measure scene.full."""

    def __init__(self, tris, colors=None):
        v = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
        c = None if colors is None else np.asarray(colors, np.uint8).reshape(-1, 3)
        self.n_src = len(v)
        ok = np.isfinite(v).all(axis=(1, 2))
        src = np.flatnonzero(ok)
        if len(src) < len(v):
            v = v[ok]
            c = None if c is None else c[ok]
        del ok
        # Centred and scaled into the unit sphere, written straight into the (3, n, 3) layout one axis at a
        # time, so the build never holds more than the input and one normalised copy of it.
        xyz = np.empty((3, len(v), 3))
        if len(v):
            centre, radius = _sphere(v)
            for a in range(3):
                np.subtract(v[..., a], centre[a], out=xyz[a])
                xyz[a] /= radius if radius > 0 else 1.0
        del v
        self.fast = None
        if xyz.shape[1] > MAX_TRIS:                       # the moving mesh, decimated as it always was
            fv, sel = _decimate(xyz.transpose(1, 2, 0), MAX_TRIS)
            self.fast = Mesh(_layout(fv), None if c is None else c[sel], src[sel], self.n_src)
            del fv
        if xyz.shape[1] > FULL_MAX_TRIS:
            fv, sel = _decimate(xyz.transpose(1, 2, 0), FULL_MAX_TRIS)
            xyz = _layout(fv)
            del fv
            c = None if c is None else c[sel]
            src = src[sel]
        self.full = Mesh(xyz, c, src, self.n_src)
        if self.fast is None:
            self.fast = self.full

    def mesh(self, detail="fast"):
        """The Mesh drawn at this level of detail (one of DETAILS)."""
        if detail not in DETAILS:
            raise ValueError(f"unknown detail {detail!r}; choose one of {', '.join(DETAILS)}")
        return self.full if detail == "full" else self.fast

    n = property(lambda self: self.fast.n)
    v = property(lambda self: self.fast.v)
    normals = property(lambda self: self.fast.normals)
    colors = property(lambda self: self.fast.colors)
    xyz = property(lambda self: self.fast.xyz)
    corner_normals = property(lambda self: self.fast.corner_normals)
    points = property(lambda self: self.fast.points)
    src = property(lambda self: self.fast.src)

    def select(self, sel, slot=None, detail="fast"):
        """Mesh.select on the mesh of this detail."""
        return self.mesh(detail).select(sel, slot)


def _sphere(v):
    """Bounding-box centre of (n, 3, 3) finite corners (n > 0) and the radius about it that holds them all,
    one axis and DECIMATE_PIECE triangles at a time (min / max are exact, so pieces change nothing)."""
    step = DECIMATE_PIECE
    lo = np.array([min(v[i:i + step, :, a].min() for i in range(0, len(v), step)) for a in range(3)])
    hi = np.array([max(v[i:i + step, :, a].max() for i in range(0, len(v), step)) for a in range(3)])
    centre = (lo + hi) / 2
    far = 0.0
    for i in range(0, len(v), step):
        r2 = None
        for a in range(3):
            d = v[i:i + step, :, a] - centre[a]
            d *= d
            r2 = d if r2 is None else np.add(r2, d, out=r2)
        far = max(far, r2.max())
    return centre, np.sqrt(far)


def limit_input(tris, colors=None):
    """At most INPUT_MAX_TRIS triangles of a loaded mesh: (tris, colors, warning); see limit_input_src."""
    return limit_input_src(tris, colors)[:3]


def limit_input_src(tris, colors=None):
    """At most INPUT_MAX_TRIS triangles of a loaded mesh: (tris, colors, warning, src).

    Unchanged (the same objects, warning None) when tris has at most INPUT_MAX_TRIS triangles. Otherwise
    non-finite triangles are dropped and the rest decimated like Scene's meshes (vertices snapped to a grid
    and moved to the mean of their cell, in the input's own units), colours kept aligned, and warning
    says so. src is None when nothing changed, else the sorted indices in tris of the kept triangles,
    which come out in input order (so a (start, stop) range of input triangles maps to
    np.searchsorted(src, (start, stop))). Meant for the loader process, before the mesh reaches the
    viewer: it holds the input, a float32 copy (half its size), pieces of DECIMATE_PIECE triangles and
    the result."""
    v = np.asarray(tris)
    n = v.size // 9 if v.ndim else 0
    if n <= INPUT_MAX_TRIS:
        return tris, colors, None, None
    v = np.asarray(v, np.float64).reshape(-1, 3, 3)
    keep = np.empty(len(v), bool)
    for i in range(0, len(v), DECIMATE_PIECE):
        keep[i:i + DECIMATE_PIECE] = np.isfinite(v[i:i + DECIMATE_PIECE]).all(axis=(1, 2))
    kept = None
    if not keep.all():
        kept = np.flatnonzero(keep)
        v = v[keep]
    del keep
    if len(v) == 0:
        out, sel = np.zeros((0, 3, 3)), np.zeros(0, np.int64)
    else:
        centre, radius = _sphere(v)
        out, sel = _decimate(v, INPUT_MAX_TRIS, centre, radius)
        if len(out) > INPUT_MAX_TRIS:                     # never expected; the cap is a promise
            pick = np.linspace(0, len(out) - 1, INPUT_MAX_TRIS).astype(np.int64)
            out, sel = out[pick], sel[pick]
    del v
    if kept is not None:
        sel = kept[sel]
    c = None if colors is None else np.asarray(colors).reshape(-1, 3)[sel]
    return out, c, f"Simplified from {n:,} to {len(out):,} triangles to fit in memory.", sel


def _layout(v):
    """(n, 3, 3) corners -> contiguous (3, n, 3) x, y, z of each corner."""
    return np.ascontiguousarray(v.transpose(2, 0, 1))


def _face_cross(xyz):
    """(n, 3) unnormalised face normals (edge 0->1 x edge 0->2) from the (3, n, 3) layout; the same
    numbers as np.cross on (n, 3, 3) corners, without its (n, 3) temporaries."""
    e1 = [c[:, 1] - c[:, 0] for c in xyz]
    e2 = [c[:, 2] - c[:, 0] for c in xyz]
    n = np.empty((xyz.shape[1], 3))
    for a, (p, q) in enumerate(((1, 2), (2, 0), (0, 1))):
        np.multiply(e1[p], e2[q], out=n[:, a])
        n[:, a] -= e1[q] * e2[p]
    return n


def _frozen(sel):
    """A copy of a range selection that later edits to the caller's list cannot change."""
    if len(sel) == 2 and np.isscalar(sel[0]):
        return tuple(sel)
    return [tuple(r) for r in sel]


def _mix(x):
    """splitmix64 finaliser on a uint64 array (wrapping arithmetic)."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _corner_normals(xyz, fn, weight):
    """(n, 3, 3) unit normal per triangle corner, on the same side as its face normal, and the unique
    vertices. Corners are welded by exact position; the vertex normal is the area-weighted mean of its
    faces (each first turned to agree with the others, as winding is often inconsistent); a corner whose
    face bends more than SMOOTH_COS away from that keeps the face normal, so boxes stay flat-shaded.
    xyz: (3, n, 3) corners; fn: (n, 3) unit face normals; weight: (n,) face areas (any common scale)."""
    nc = 3 * xyz.shape[1]
    if nc == 0:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    # 64-bit hash of each corner's exact position (+ 0.0 turns -0.0 into 0.0); collisions ~n^2/2^65.
    key = None
    for a in range(3):
        bits = (xyz[a].reshape(-1) + 0.0).view(np.uint64)
        key = _mix(bits) if key is None else _mix(key + bits)
        del bits
    # Corners sorted by vertex (stable, so a vertex's corners stay in index order and are contiguous);
    # vid = vertex of each corner, first = its first corner (what np.unique would give, in one sort).
    order = np.argsort(key, kind="stable")
    sk = key[order]
    del key
    head = np.empty(nc, bool)
    head[0] = True
    np.not_equal(sk[1:], sk[:-1], out=head[1:])
    del sk
    first = order[head]
    points = np.stack([xyz[a].reshape(-1)[first] + 0.0 for a in range(3)], 1)
    del first
    idx = np.int32 if nc < 2**31 else np.int64           # corner indices: half the memory
    order = order.astype(idx)
    vid = np.empty(nc, idx)
    vid[order] = np.cumsum(head, dtype=idx) - 1
    del head
    # Pair every corner with every corner at the same vertex and sum the area-weighted normals of the
    # faces that bend less than SMOOTH_COS from it, turned to its side. Vertices with very many faces
    # (big fans) keep face normals; pieces of 32k corners bound memory (a corner's pairs never straddle two pieces, so
    # the sums do not depend on the piece size). Face-level arrays: corner c belongs to face c // 3.
    fx, fy, fz = (fn[:, a] for a in range(3))
    deg = np.bincount(vid).astype(idx)
    start = np.cumsum(deg, dtype=idx) - deg
    vs = vid[order]
    del vid
    cdeg, cstart = deg[vs], start[vs]
    del vs, deg, start
    ok = np.flatnonzero((cdeg > 1) & (cdeg <= 96)).astype(idx)
    acc = np.zeros((nc, 3))
    for part in np.split(ok, np.arange(1 << 15, len(ok), 1 << 15)):   # <= 96 pairs per corner
        if len(part) == 0:
            continue
        own, k = _expand(cdeg[part])
        mine = part[own]                                  # sorted position of each pair's own corner
        fi, fj = order[mine] // 3, order[cstart[mine] + k] // 3
        del own, k
        dot = fx[fi] * fx[fj]
        dot += fy[fi] * fy[fj]
        dot += fz[fi] * fz[fj]
        use = np.abs(dot) >= SMOOTH_COS
        mine, fj = mine[use], fj[use]
        sw = np.sign(dot[use]) * weight[fj]
        del dot, use, fi
        # The piece's own corners are the sorted positions part[0]..part[-1]: sum there, then scatter.
        lo, hi = int(part[0]), int(part[-1]) + 1
        mine -= lo
        corners = order[lo:hi]
        for axis, f in enumerate((fx, fy, fz)):
            acc[corners, axis] += np.bincount(mine, f[fj] * sw, hi - lo)
    del order, cdeg, cstart, ok
    # In place and without (nc, 3) temporaries: |acc| (the same sums as np.linalg.norm), the smoothed
    # normal where it is long enough, else the corner's face normal.
    length = acc[:, 0] * acc[:, 0]
    length += acc[:, 1] * acc[:, 1]
    length += acc[:, 2] * acc[:, 2]
    np.sqrt(length, out=length)
    flat_corners = np.flatnonzero(~(length > 1e-12))
    length[flat_corners] = 1.0
    cn = acc
    cn /= length[:, None]
    del length
    cn[flat_corners] = fn[flat_corners // 3]
    return cn.reshape(-1, 3, 3), points


def _decimate(v, target, centre=None, radius=None):
    """Snap vertices to an adaptive grid and drop collapsed/duplicate triangles so about `target` remain.
    v: (n, 3, 3) corners (any layout), in the unit sphere, or raw with that sphere's centre and radius
    given (then the result is in v's own units). Returns the new (m, 3, 3) corners and the index in v
    of the triangle each was kept from (ascending). Holds a float32 copy of v (36 bytes per triangle)
    and works on pieces of DECIMATE_PIECE triangles beyond that."""
    piece = DECIMATE_PIECE
    if centre is None:
        area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum()
        v32 = v.astype(np.float32)
    else:
        v32 = np.empty(v.shape, np.float32)
        area = 0.0
        for a0 in range(0, len(v), piece):
            part = v32[a0:a0 + piece]
            for a in range(3):
                part[..., a] = (v[a0:a0 + piece, :, a] - centre[a]) / (radius if radius > 0 else 1.0)
            cross = _face_cross(part.transpose(2, 0, 1))
            area += 0.5 * np.sqrt((cross * cross).sum(1)).sum()
            del cross

    def snap(h, keys=False):
        """Surviving-triangle count at cell size h; keys=True: (their indices, their corner keys)."""
        inv, off = np.float32(1 / h), int(2 / h) + 2
        size = int(4 / h) + 6                            # keys fit in int64 for h > ~1e-6
        count, sels, kept = 0, [], []
        for a0 in range(0, len(v32), piece):
            part = v32[a0:a0 + piece]
            key = None                                    # k0 + size * (k1 + size * k2), one axis at a time
            for a in (2, 1, 0):
                f = part[..., a] * inv
                np.floor(f, out=f)
                k = f.astype(np.int64)
                del f
                k += off
                if key is None:
                    key = k
                else:
                    key *= size
                    key += k
                del k
            keep = (key[:, 0] != key[:, 1]) & (key[:, 1] != key[:, 2]) & (key[:, 0] != key[:, 2])
            if keys:
                sels.append(np.flatnonzero(keep) + a0)
                kept.append(key[keep])
            else:
                count += int(keep.sum())
        if keys:
            return (np.concatenate(sels), np.concatenate(kept)) if sels else \
                (np.zeros(0, np.int64), np.zeros((0, 3), np.int64))
        return count

    h = max(np.sqrt(2 * area / target), 1e-5)            # ~2 surviving triangles per surface cell
    lo = hi = None                                        # lo: too many survive, hi: few enough
    for _ in range(40):
        count = snap(h)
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
        if snap(mid) > target:
            lo = mid
        else:
            hi = mid
    h = hi if hi is not None else h
    sel, key = snap(h, keys=True)
    del v32
    _, first = np.unique(np.sort(key, axis=1), axis=0, return_index=True)
    first.sort()
    key = key[first]
    # Each surviving vertex moves to the mean of the original vertices in its cell, not the cell centre,
    # so curved surfaces stay smooth instead of turning into staircase facets.
    cells, inv = np.unique(key.ravel(), return_inverse=True)
    src = v[sel[first]].reshape(-1, 3)
    count = np.bincount(inv, minlength=len(cells))
    mean = np.stack([np.bincount(inv, src[:, i], len(cells)) for i in range(3)], 1) / count[:, None]
    return mean[inv].reshape(-1, 3, 3), sel[first]


def _readable(rgb):
    """Lift dark colours with grey so that, after shading, no colour falls near black."""
    rgb = rgb.astype(np.float64)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    return np.clip(rgb + np.maximum(MIN_LUM - lum, 0)[:, None], 0, 255)


def parse_hex(text):
    """'#rrggbb' or '#rgb' (the '#' optional) -> (r, g, b), or None if it isn't one."""
    t = str(text).strip().lstrip("#")
    if len(t) == 3:
        t = "".join(ch * 2 for ch in t)
    if len(t) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in t):
        return None
    return int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)


def hex_of(rgb):
    return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in rgb))


def _rotation(yaw, pitch):
    a, b = np.radians(yaw % 360), np.radians(pitch % 360)   # a full turn gives the identical matrix
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ rz


def _scale(cam, w, h):
    """Pixels per model unit: the unit bounding sphere's diameter fits the view at zoom 1."""
    return cam.zoom * min(w, h) / 2


def fit_zoom(scene, camera: Camera, cols: int, rows: int, style: str = "hd") -> float:
    """Zoom at which the part's outline, seen from `camera`, fills FIT of the view's tighter dimension.

    The pivot stays at the scene centre (pan is not touched), so the extent is measured symmetrically
    about it and the part never clips while it turns about that point at this camera. Images, empty
    scenes and empty views give 1.0. `style` is accepted for the contract; all styles share one grid."""
    if not isinstance(scene, Scene) or scene.n == 0 or int(cols) <= 0 or int(rows) <= 0:
        return 1.0
    w, h = int(cols) * SUB_X, int(rows) * SUB_Y
    p = scene.full.points @ _rotation(camera.yaw, camera.pitch).T
    ex, ez = np.abs(p[:, 0]).max(), np.abs(p[:, 2]).max()
    s1 = min(w, h) / 2
    fits = [FIT * half / (e * s1) for e, half in ((ex, w / 2), (ez, h / 2)) if e > 1e-9]
    return float(min(min(fits), 1e4)) if fits else 1.0


def focus(scene, camera: Camera, cols: int, rows: int, sel) -> tuple[float, np.ndarray] | None:
    """Zoom that makes the selected input triangles (see Scene.select) fill FIT of the view at `camera`
    when their bounding-box centre is in the middle of the view, and that centre (scene coordinates; give
    it to pan_to). None if nothing of the selection is drawn."""
    if not isinstance(scene, Scene) or int(cols) <= 0 or int(rows) <= 0:
        return None
    mask = scene.select(sel, detail="full")
    if mask is None or not mask.any():
        return None
    p = scene.full.v[mask].reshape(-1, 3)
    centre = (p.min(0) + p.max(0)) / 2
    q = (p - centre) @ _rotation(camera.yaw, camera.pitch).T
    w, h = int(cols) * SUB_X, int(rows) * SUB_Y
    ex, ez = np.abs(q[:, 0]).max(), np.abs(q[:, 2]).max()
    s1 = min(w, h) / 2
    fits = [FIT * half / (e * s1) for e, half in ((ex, w / 2), (ez, h / 2)) if e > 1e-9]
    return (float(min(min(fits), 1e4)) if fits else 1e4), centre


def pan_to(point, camera: Camera, cols: int, rows: int) -> tuple[float, float]:
    """camera.pan_x / pan_y that put `point` (scene coordinates) in the middle of a cols x rows view at
    the camera's angle and zoom. The same for every style (all share the view's aspect)."""
    w, h = max(int(cols), 1) * SUB_X, max(int(rows), 1) * SUB_Y
    r = _rotation(camera.yaw, camera.pitch)
    s = _scale(camera, w, h)
    p = np.asarray(point, float)
    return float(-(p @ r[0]) * s / w), float(-(p @ r[2]) * s / h)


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


def _plane(x, y, f, det):
    """Coefficients (c, gx, gy) of f = c + gx*x + gy*y through the three corners."""
    e1x, e1y, e1f = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0], f[:, 1] - f[:, 0]
    e2x, e2y, e2f = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0], f[:, 2] - f[:, 0]
    gx = (e1f * e2y - e2f * e1y) / det
    gy = (e1x * e2f - e2x * e1f) / det
    return f[:, 0] - gx * x[:, 0] - gy * y[:, 0], gx, gy


class _Pixels:
    """Raster result on the (h, w) pixel grid: shade (NaN = empty), global triangle index (-1 = empty)
    and, for edge detection, depth and its per-pixel gradients."""

    def __init__(self, h, w):
        self.shade = np.full((h, w), np.nan)
        self.tri = np.full((h, w), -1, np.int64)
        self.depth = self.gx = self.gy = None
        self.scale = 1.0
        self.facing = None                                # (m, 3) face normals turned toward the viewer, of
        self.slot = None                                  # the m triangles seen; (h, w) index into facing, -1 empty
        self.rgb = None                                   # (h, w, 3) direction tint, 0 where empty
        self.partial = False                              # the frame's work budget was hit


def _pieces(cum, step, limit):
    """Split consecutive items, given their inclusive running total `cum`, into pieces [a, b) of total
    size at most `step` (an item bigger than step gets a piece of its own), stopping before the running
    total passes `limit`. Returns (pieces, whether items were left out)."""
    pieces, a, base = [], 0, 0
    while a < len(cum):
        b = int(np.searchsorted(cum, min(base + step, limit), "right"))
        if b <= a:
            if cum[a] > limit:
                break
            b = a + 1
        pieces.append((a, b))
        base, a = int(cum[b - 1]), b
    return pieces, a < len(cum)


def _raster(scene, cam, w, h, direction=False, skip=None):
    """Rasterise a Mesh (a Scene: its fast mesh) onto an (h, w) grid of square pixels. direction=True
    also fills px.rgb with the direction tint, interpolated per pixel like the shade. skip: mask of
    triangles not to draw. Work is bounded per frame (see FRAME_PIXELS); out.partial says it was hit."""
    if isinstance(scene, Scene):
        scene = scene.fast
    out = _Pixels(h, w)
    if scene.n == 0 or w == 0 or h == 0:
        return out
    r = _rotation(cam.yaw, cam.pitch)
    s = _scale(cam, w, h)
    out.scale = s
    vx, vy, vz = scene.xyz                                # (n, 3) each; much faster than (n*3, 3) @ r.T

    def view(coef, offset):
        acc = vx * coef[0]
        acc += vy * coef[1]
        acc += vz * coef[2]
        acc += offset
        return acc

    x = view(r[0] * s, w / 2 + cam.pan_x * w)            # pixels, right
    y = view(-r[2] * s, h / 2 - cam.pan_y * h)           # pixels, down

    # Rows whose centres lie in [ymin, ymax); cull triangles whose bounding box holds no pixel centre on
    # screen (they cover none, so nothing changes; most of a dense mesh's sub-pixel triangles go here).
    r0 = np.maximum(np.ceil(_mn(y) - 0.5), 0).astype(np.int64)
    r1 = np.minimum(np.ceil(_mx(y) - 0.5) - 1, h - 1).astype(np.int64)
    keep = r1 >= r0
    keep &= np.minimum(np.ceil(_mx(x) - 0.5) - 1, w - 1) >= np.maximum(np.ceil(_mn(x) - 0.5), 0)
    if skip is not None:
        keep &= ~skip
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return out
    x, y, r0, r1 = x[idx], y[idx], r0[idx], r1[idx]
    vx, vy, vz = vx[idx], vy[idx], vz[idx]
    d = view(-r[1], 0.0)                                  # bigger = nearer

    # Corners sorted by y (three compare-swaps). Every edge is then evaluated from its upper endpoint,
    # so an edge shared by two triangles gives bit-identical x in both: no cracks, no double cover.
    ya, yb, yz = y[:, 0], y[:, 1], y[:, 2]
    xa, xb, xz = x[:, 0], x[:, 1], x[:, 2]
    for (p, q) in ((0, 1), (1, 2), (0, 1)):
        ys, xs = (ya, yb, yz), (xa, xb, xz)
        sw = ys[p] > ys[q]
        lo_y, hi_y = np.where(sw, ys[q], ys[p]), np.where(sw, ys[p], ys[q])
        lo_x, hi_x = np.where(sw, xs[q], xs[p]), np.where(sw, xs[p], xs[q])
        if p == 0:
            ya, yb, xa, xb = lo_y, hi_y, lo_x, hi_x
        else:
            yb, yz, xb, xz = lo_y, hi_y, lo_x, hi_x

    def slope(x0, y0, x1, y1):
        dy = y1 - y0
        return np.where(dy > 0, (x1 - x0) / np.where(dy > 0, dy, 1), 0)

    s_long = slope(xa, ya, xz, yz)
    # Short edges interleaved per triangle: [2t] = top to middle, [2t + 1] = middle to bottom.
    ey, ex = np.stack([ya, yb], 1).ravel(), np.stack([xa, xb], 1).ravel()
    es = np.stack([slope(xa, ya, xb, yb), slope(xb, yb, xz, yz)], 1).ravel()

    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (y[:, 1] - y[:, 0]) * (x[:, 2] - x[:, 0])
    det = np.where(det == 0, np.inf, det)
    c, gx, gy = _plane(x, y, d, det)                      # depth plane

    # Expand triangles into rows (row centres in [ymin, ymax)) and rows into pixels, in pieces of at most
    # CHUNK_ROWS rows and CHUNK_PIXELS pixels, so memory stays bounded however much the triangles cover.
    # The z-buffer keeps the max key, so the order of pieces never changes the picture; when more than
    # one piece is needed the nearest triangles go first, and a frame stops after FRAME_ROWS rows or
    # FRAME_PIXELS pixels (out.partial), keeping what is in front.
    zbuf = np.full(h * w, -1, np.int64)
    nrow = r1 - r0 + 1
    order = None
    if nrow.sum() > CHUNK_ROWS or (nrow * (np.minimum(_mx(x), w) - np.maximum(_mn(x), 0) + 1)).sum() > CHUNK_PIXELS:
        order = np.argsort(-_mx(d), kind="stable")
    pieces, out.partial = _pieces(np.cumsum(nrow if order is None else nrow[order]), CHUNK_ROWS, FRAME_ROWS)
    pixels_left = FRAME_PIXELS
    for a, b in pieces:
        if pixels_left <= 0:
            out.partial = True
            break
        sub = np.arange(a, b) if order is None else order[a:b]
        # Rows of these triangles; the span [xl, xr) at each row's centre.
        t, k = _expand(nrow[sub])
        t = sub[t]
        row = r0[t] + k
        yc = row + 0.5
        x_long = xa[t] + (yc - ya[t]) * s_long[t]
        e = 2 * t + (yc >= yb[t])
        x_short = ex[e] + (yc - ey[e]) * es[e]
        c0 = np.maximum(np.ceil(np.minimum(x_long, x_short) - 0.5), 0).astype(np.int64)
        c1 = np.minimum(np.ceil(np.maximum(x_long, x_short) - 0.5) - 1, w - 1).astype(np.int64)
        n = np.maximum(c1 - c0 + 1, 0)
        del k, yc, x_long, e, x_short, c1
        cuts, cut = _pieces(np.cumsum(n), CHUNK_PIXELS, pixels_left)
        out.partial |= cut
        for pa, pb in cuts:
            # Rows into pixels.
            u, k = _expand(n[pa:pb])
            u += pa
            tri, col = t[u], c0[u] + k
            del k
            pix = row[u] * w + col
            del u
            depth = c[tri] + gx[tri] * (col + 0.5) + gy[tri] * ((pix // w) + 0.5)
            del col
            # Z-buffer: pack quantised depth (high bits) and local triangle index (low 32) into one int64
            # key. Depth is quantised to 2^-22 of the radius, so coplanar overlaps tie and the index
            # decides, stably.
            q = np.clip((depth + 1.0) * 2.0**22, 0, 2**31 - 1).astype(np.int64)
            del depth
            q <<= 32
            q |= tri
            del tri
            np.maximum.at(zbuf, pix, q)
            pixels_left -= len(pix)
            del pix, q
        if cut:
            break
    hit = np.flatnonzero(zbuf >= 0)
    lt = zbuf[hit] & 0xFFFFFFFF                           # local (kept) triangle per hit pixel
    hc, hr = hit % w + 0.5, hit // w + 0.5

    # Gouraud shading: shade the kept triangles' corners, interpolate with a plane per triangle.
    mark = np.zeros(len(idx), bool)
    mark[lt] = True
    used = np.flatnonzero(mark)
    inv = (np.cumsum(mark) - 1)[lt]
    g = idx[used]
    cn = scene.corner_normals[g].reshape(-1, 3)
    toward = -r[1]                                        # toward the viewer, in model space
    lv = -LIGHT[1]                                        # light's component toward the viewer
    lp = LIGHT @ r - lv * toward                          # the rest of the light, in model space
    nv = cn @ toward
    # n turned to face the viewer: |n.v| lv + sign(n.v) n.lp; sign is softened near edge-on.
    diffuse = np.abs(nv) * lv + np.clip(nv / GRAZE, -1, 1) * (cn @ lp)
    sh = (AMBIENT + (1 - AMBIENT) * np.maximum(diffuse, 0)).reshape(-1, 3)
    sc, sgx, sgy = _plane(x[used], y[used], sh, det[used])
    shade = sc[inv] + sgx[inv] * hc + sgy[inv] * hr
    out.shade.ravel()[hit] = np.clip(shade, _mn(sh)[inv], _mx(sh)[inv])
    out.tri.ravel()[hit] = g[inv]
    if direction:
        out.rgb = np.zeros((h, w, 3))
        flat = out.rgb.reshape(-1, 3)
        crgb = _direction_rgb(cn).reshape(-1, 3, 3)       # (used, corner, channel)
        for ch in range(3):
            f = np.ascontiguousarray(crgb[:, :, ch])
            pc, pgx, pgy = _plane(x[used], y[used], f, det[used])
            flat[hit, ch] = np.clip(pc[inv] + pgx[inv] * hc + pgy[inv] * hr, _mn(f)[inv], _mx(f)[inv])

    out.depth = np.zeros((h, w))
    out.gx, out.gy = np.zeros((h, w)), np.zeros((h, w))
    out.depth.ravel()[hit] = c[lt] + gx[lt] * hc + gy[lt] * hr
    out.gx.ravel()[hit], out.gy.ravel()[hit] = gx[lt], gy[lt]
    fn = scene.normals[g]
    out.facing = fn * np.where(fn @ toward < 0, -1.0, 1.0)[:, None]
    out.slot = np.full((h, w), -1, np.int64)
    out.slot.ravel()[hit] = inv
    return out


def _direction_rgb(n):
    """Direction tint of model-space normals (m, 3): the axis colours weighted by n_i^2 (which sum to 1
    for a unit normal), so a face along an axis gets that axis's pure colour and curves blend smoothly.
    The sign is ignored: a face and its back get the same colour, and the colour never depends on the
    camera. Every mix of the axis colours is well above MIN_LUM, so it stays readable."""
    w = n * n
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return w @ AXIS_RGB


def _edges(px):
    """(h, w) mask of outline pixels: filled next to empty (silhouette), or the nearer of two neighbours
    whose depths don't continue each other's planes (occluding contour) or whose faces bend more than
    CREASE_COS (crease)."""
    filled = px.tri >= 0
    edge = np.zeros_like(filled)
    edge[:, :-1] |= filled[:, :-1] & ~filled[:, 1:]
    edge[:, 1:] |= filled[:, 1:] & ~filled[:, :-1]
    edge[:-1] |= filled[:-1] & ~filled[1:]
    edge[1:] |= filled[1:] & ~filled[:-1]
    if px.depth is None:
        return edge
    tol = EDGE_DEPTH / px.scale
    for axis, grad in ((1, px.gx), (0, px.gy)):
        a = (slice(None), slice(None, -1)) if axis == 1 else (slice(None, -1), slice(None))
        b = (slice(None), slice(1, None)) if axis == 1 else (slice(1, None), slice(None))
        ta, tb = px.tri[a], px.tri[b]
        pair = (ta >= 0) & (tb >= 0) & (ta != tb)
        ia, ib = np.nonzero(pair)
        if len(ia) == 0:
            continue
        ja, jb = (ia, ib + 1) if axis == 1 else (ia + 1, ib)
        da, db = px.depth[ia, ib], px.depth[ja, jb]
        ga, gb = grad[ia, ib], grad[ja, jb]
        jump = np.minimum(np.abs(db - da - ga), np.abs(da - db + gb)) > tol
        bend = (px.facing[px.slot[ia, ib]] * px.facing[px.slot[ja, jb]]).sum(1) < CREASE_COS
        on = jump | bend
        near_a = da >= db
        edge[ia[on & near_a], ib[on & near_a]] = True
        edge[ja[on & ~near_a], jb[on & ~near_a]] = True
    return edge


def _sample_image(img, cam, w, h):
    """Nearest-neighbour map of a flat (ih, iw) image into an (h, w) view of square pixels; NaN outside."""
    img = np.asarray(img, dtype=np.float64)
    ih, iw = img.shape
    if ih == 0 or iw == 0:
        return np.full((h, w), np.nan)
    s = cam.zoom * min(w / iw, h / ih)                    # view pixels per image pixel
    ix = np.floor(((np.arange(w) + 0.5) - w / 2 - cam.pan_x * w) / s + iw / 2).astype(np.int64)
    iy = np.floor(((np.arange(h) + 0.5) - h / 2 + cam.pan_y * h) / s + ih / 2).astype(np.int64)
    okx, oky = (ix >= 0) & (ix < iw), (iy >= 0) & (iy < ih)
    out = img[np.clip(iy, 0, ih - 1)[:, None], np.clip(ix, 0, iw - 1)[None, :]]
    out[~(oky[:, None] & okx[None, :])] = np.nan
    return np.clip(out, 0, 1)


@cache
def _source():
    """termcad's own source, whitespace removed, with a per-character RGB array (syntax colours)."""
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
    rgb = _readable(np.array([PALETTE[c] for c in cls[keep]], float).reshape(-1, 3))
    return chars[keep], rgb


def _cells(a, rows, cols, sy=SUB_Y, sx=SUB_X):
    """Sum an (rows*sy, cols*sx, ...) pixel array over each block of sy x sx pixels."""
    return a.reshape(rows, sy, cols, sx, *a.shape[2:]).sum(axis=(1, 3))


def _tint(base, lum):
    return base * (TINT_FLOOR + (1 - TINT_FLOOR) * lum)[..., None]


def _style(px, style, rows, cols, base=None, edge=None):
    """Turn the pixel grid into a Frame. `base`: tint per pixel (h, w, 3), one colour (3,), or None for
    the style's own colouring ("off"); `edge`: hd outline."""
    shade = px.shade
    filled = ~np.isnan(shade)
    lum = np.where(filled, shade, 0.0)
    if style == "blocks":                                 # BLOCK_SUB^2 pixels per half block
        b = BLOCK_SUB
        count = _cells(filled, 2 * rows, cols, b, b)
        on = count >= max(1, b * b // 2)
        rgb = lum[..., None] * BLOCK_RGB if base is None else _tint(base, lum)
        rgb = _cells(np.where(filled[..., None], rgb, 0.0), 2 * rows, cols, b, b) / np.maximum(count, 1)[..., None]
        rgb = np.where(on[..., None], np.rint(rgb), 0).astype(np.uint8)
        top, bot = on[0::2], on[1::2]
        chars = np.where(top, "▀", np.where(bot, "▄", " ")).astype("<U1")
        fg = np.where(top[..., None], rgb[0::2], rgb[1::2])
        bg = np.where(top[..., None], rgb[1::2], 0).astype(np.uint8)
        return Frame(chars, fg=fg, bg=bg)
    count = _cells(filled, rows, cols)
    total = _cells(lum, rows, cols)
    mean = total / np.maximum(count, 1)                   # mean shade of the covered pixels
    if base is None or base.ndim == 1:
        cbase = base
    else:
        cbase = _cells(base, rows, cols) / np.maximum(count, 1)[..., None]
    if style == "hd":
        density = HD_DENSITY[0] + (HD_DENSITY[1] - HD_DENSITY[0]) * (lum - AMBIENT) / (1 - AMBIENT)
        threshold = np.tile(BAYER_PX, (rows // 2 + 1, cols // 4 + 1))[:4 * rows, :2 * cols]
        dots = filled & ((density > threshold) | (edge if edge is not None else False))
        code = _cells(dots * np.tile(BRAILLE_BIT, (rows, cols)), rows, cols)
        chars = BRAILLE[code]
        fg = None
        if cbase is not None:
            fg = np.where((code > 0)[..., None], np.rint(_tint(cbase, mean)), 0).astype(np.uint8)
        return Frame(chars.astype("<U1"), fg=fg)
    if style == "ascii":
        cov = total / (SUB_X * SUB_Y)                     # coverage-weighted: edges antialias
        level = cov * (len(RAMP) - 1)
        t = 0.5 + DITHER * (np.tile(BAYER_CELL, (rows // 4 + 1, cols // 4 + 1))[:rows, :cols] - 0.5)
        idx = np.clip(np.floor(level) + (level - np.floor(level) > t), 0, len(RAMP) - 1).astype(int)
        chars = np.where(count > 0, RAMP[idx], " ").astype("<U1")
        if cbase is None:
            return Frame(chars)
        fg = np.where((count > 0)[..., None], np.rint(_tint(cbase, mean)), 0).astype(np.uint8)
        return Frame(chars, fg=fg)
    # code: characters anchored to the screen cell, so a cell appearing elsewhere moves nothing
    src, rgb = _source()
    on = count >= (SUB_X * SUB_Y) // 2
    k = np.arange(rows * cols) % len(src)
    chars = np.where(on.ravel(), src[k], " ").reshape(rows, cols)
    tint = rgb[k] if cbase is None else np.broadcast_to(cbase, (rows, cols, 3)).reshape(-1, 3)
    fg = np.where(on.ravel()[:, None], _tint(tint, mean.ravel()), 0).reshape(rows, cols, 3)
    return Frame(chars.astype("<U1"), fg=np.rint(fg).astype(np.uint8))


def _highlight(frame, px, on_px, style, rows, cols):
    """Re-tint, in HIGHLIGHT_RGB shaded like the rest, every character cell (blocks: half block) whose
    covered pixels are mostly highlighted triangles. Characters are untouched, so shading still reads."""
    filled = ~np.isnan(px.shade)
    lum = np.where(filled, px.shade, 0.0)
    if style == "blocks":
        b = BLOCK_SUB
        count = _cells(filled, 2 * rows, cols, b, b)
        hits = _cells(on_px, 2 * rows, cols, b, b)
        mean = _cells(lum, 2 * rows, cols, b, b) / np.maximum(count, 1)
        sel = (hits > 0) & (2 * hits >= count) & (count >= max(1, b * b // 2))
        if not sel.any():
            return frame
        rgb = np.rint(_tint(HIGHLIGHT_RGB, mean)).astype(np.uint8)
        top = frame.chars == "▀"
        fg, bg = frame.fg.copy(), frame.bg.copy()
        t, u = sel[0::2], sel[1::2]
        fg[top & t] = rgb[0::2][top & t]
        bg[top & u] = rgb[1::2][top & u]
        only_bottom = ~top & u
        fg[only_bottom] = rgb[1::2][only_bottom]
        return Frame(frame.chars, fg=fg, bg=bg)
    count = _cells(filled, rows, cols)
    hits = _cells(on_px, rows, cols)
    sel = (hits > 0) & (2 * hits >= count)
    if not sel.any():
        return frame
    mean = _cells(lum, rows, cols) / np.maximum(count, 1)
    fg = np.full((rows, cols, 3), 255, np.uint8) if frame.fg is None else frame.fg.copy()
    fg[sel] = np.rint(_tint(HIGHLIGHT_RGB, mean[sel]))
    return Frame(frame.chars, fg=fg, bg=frame.bg)


def draw(scene_or_image, camera: Camera, cols: int, rows: int, style: str = "hd", axes: bool = False,
         mode: str | None = None, solid=DEFAULT_SOLID, highlight=None, hidden=None,
         detail: str = "fast") -> Frame:
    """Render a Scene (or a 2-D brightness image, NaN = empty) into a cols x rows Frame.

    mode is one of COLOR_MODES; None means "file" when the scene has colours, else "off". "file" without
    colours and "direction" on a flat image fall back to "off". solid: (r, g, b) for mode "solid".
    axes=True adds the X/Y/Z marker for a Scene in views of at least 40x14 (never for a flat image).
    hidden / highlight select input triangles (Model.tris indices, see Scene.select: a (start, stop)
    range, a list of ranges or a boolean mask): hidden ones are not drawn, highlighted ones are tinted
    HIGHLIGHT_RGB in every style and mode. Both are ignored for a flat image.
    detail (one of DETAILS) picks the Scene's mesh: "fast" (the default; decimated to about MAX_TRIS,
    for every frame while the view moves) or "full" (every triangle up to FULL_MAX_TRIS, for the one
    frame drawn once input stops, or a still picture). The two are identical below MAX_TRIS triangles.
    Every frame's raster work is bounded (FRAME_PIXELS, FRAME_ROWS): when a frame hits the bound it
    keeps the nearest triangles and comes back with Frame.partial = True."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose one of {', '.join(STYLES)}")
    if detail not in DETAILS:
        raise ValueError(f"unknown detail {detail!r}; choose one of {', '.join(DETAILS)}")
    is_scene = isinstance(scene_or_image, Scene)
    mesh = scene_or_image.mesh(detail) if is_scene else None
    colors = mesh.colors if is_scene else None
    if mode is None:
        mode = "file" if colors is not None else "off"
    if mode not in COLOR_MODES:
        raise ValueError(f"unknown colour mode {mode!r}; choose one of {', '.join(COLOR_MODES)}")
    cols, rows = max(int(cols), 0), max(int(rows), 0)
    w, h = (cols * BLOCK_SUB, rows * 2 * BLOCK_SUB) if style == "blocks" else (cols * SUB_X, rows * SUB_Y)
    edge = None
    hl = None
    if is_scene:
        skip = mesh.select(hidden, "hidden")
        hl = mesh.select(highlight, "highlight")
        if hl is not None and skip is not None:
            hl = hl & ~skip
        if hl is not None and not hl.any():
            hl = None
        px = _raster(mesh, camera, w, h, direction=mode == "direction", skip=skip)
        if style == "hd":
            edge = _edges(px)
    else:
        px = _Pixels(h, w)
        px.tri = None
        if w and h:
            px.shade = _sample_image(scene_or_image, camera, w, h)
    base = None
    if mode == "solid":
        base = _readable(np.asarray(solid, float).reshape(1, 3))[0]
    elif mode == "file" and colors is not None and len(colors):
        filled = px.tri >= 0
        base = np.where(filled[..., None], colors[np.maximum(px.tri, 0)], 0.0)
    elif mode == "direction" and px.rgb is not None:
        base = px.rgb
    frame = _style(px, style, rows, cols, base, edge)
    if hl is not None and w and h:
        frame = _highlight(frame, px, (px.tri >= 0) & hl[np.maximum(px.tri, 0)], style, rows, cols)
    if axes and is_scene and cols >= AXES_MIN[0] and rows >= AXES_MIN[1]:
        frame = draw_axes(frame, camera, style)
    frame.partial = bool(getattr(px, "partial", False))
    return frame
