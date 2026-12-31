"""Experimental: the triangles SolidWorks saved for display, read from Contents/DisplayLists.

SolidWorks keeps a copy of each body's display tessellation in the file so it can draw the part before
rebuilding it. The format is undocumented; this decoder was worked out from real files and only accepts
what it can check:

- Arrays are tagged records. A float32 xyz array is  int32 12, int32 100, int32 2, int32 n, then n*3
  float32 (metres). An int32 array is  int32 4, int32 8, int32 2, int32 n, then n int32.
- Each face's vertices come as a position array followed by a normal array of the same length (unit
  vectors). Just before them is an int32 array of triangle-strip lengths whose sum is the vertex count.
- Each strip of length L gives L-2 triangles, alternating winding.

Nothing is guessed: a position array with no matching strip-length array is skipped and counted, and
the caller reports it. The result is checked for being a closed mesh, which an undamaged solid is.

Work and memory are capped, independently of the record size (records may be up to 256 MB):
- at most MAX_ARRAYS tagged arrays are looked at;
- the bytes examined (every array's data, plus ARRAY_COST per array) may not exceed MAX_WORK times the
  record size + 1 MB, nor MAX_WORK_BYTES. Real records hold their arrays one after another (under 1.5x
  the record); a damaged one can be full of headers whose arrays overlap, each claiming the rest of it;
- at most MAX_TRIS triangles are kept (72 bytes each, about 110 at the peak while the result is built).
Past a cap decode() raises ValueError, which the loader reports as "Display mesh could not be read".
Faces are checked and triangulated in vectorised batches of about CHUNK vertices, so a record of many
tiny faces costs little more than one of a few big ones.
"""
from __future__ import annotations

import re
import struct
from collections import deque

import numpy as np

F3 = struct.pack("<3i", 12, 100, 2)
I1 = struct.pack("<3i", 4, 8, 2)
MAX_VERTS = 5_000_000            # per array
MAX_TRIS = 3_000_000             # kept; the result is 72 bytes a triangle, ~110 at the peak
MAX_ARRAYS = 400_000             # tagged arrays looked at in one record (real files: ~1 per 200 bytes)
MAX_WORK = 4                     # bytes examined, as a multiple of the record size (real files: under 1.5)
MAX_WORK_BYTES = 128 << 20       # and in absolute terms
ARRAY_COST = 64                  # bytes of work charged per array, on top of its size
CHUNK = 1 << 18                  # vertices checked / triangulated per vectorised batch
RECORD = "Contents/DisplayLists"

_TAGS = re.compile(re.escape(F3) + b"|" + re.escape(I1))   # neither tag can overlap itself or the other


def _headers(b: bytes):
    """(offset, is_float_xyz, n) of every tagged array whose count fits in the blob, in file order."""
    size = len(b)
    unpack = struct.Struct("<i").unpack_from
    for m in _TAGS.finditer(b):
        i = m.start()
        if i + 16 > size:
            continue
        n = unpack(b, i + 12)[0]
        f3 = b[i] == 12
        if 0 < n <= MAX_VERTS and i + 16 + (12 if f3 else 4) * n <= size:
            yield i, f3, n


def _arrays(b: bytes):
    """Every tagged array in the blob, in file order: (offset, kind, data)."""
    out = []
    for i, f3, n in _headers(b):
        if f3:
            out.append((i, "f3", np.frombuffer(b, "<f4", 3 * n, i + 16).reshape(n, 3)))
        else:
            out.append((i, "i", np.frombuffer(b, "<i4", n, i + 16)))
    return out


class _Work:
    def __init__(self, size: int):
        self.left = min(MAX_WORK * size + (1 << 20), MAX_WORK_BYTES)
        self.size = size
        self.arrays = 0

    def array(self) -> None:
        self.arrays += 1
        if self.arrays > MAX_ARRAYS:
            raise ValueError(f"display data is damaged or too detailed: more than {MAX_ARRAYS:,} arrays")
        self.spend(ARRAY_COST)

    def spend(self, nbytes: int) -> None:
        self.left -= nbytes
        if self.left < 0:
            raise ValueError(f"display data is damaged: its arrays overlap too much to read "
                             f"(over {min(MAX_WORK * self.size + (1 << 20), MAX_WORK_BYTES) / 1e6:.0f} MB "
                             f"examined in a {self.size / 1e6:.1f} MB record)")


def _strip_lengths(b: bytes, off: int, n: int, work: _Work):
    """(all >= 3, sum) of the int array at off; charged once."""
    work.spend(4 * n)
    if n == 1:
        v = struct.unpack_from("<i", b, off + 16)[0]
        return v >= 3, v
    d = np.frombuffer(b, "<i4", n, off + 16)
    return bool((d >= 3).all()), int(d.sum())


def _faces(b: bytes, work: _Work) -> list[tuple[int, int, int, int]]:
    """Pass 1 (headers only): every float-xyz array as (offset, n, strip array offset, strip count), the
    strip array being the nearest of the 3 arrays before it that is an int array of lengths >= 3 summing to
    n (offset -1 if none)."""
    faces = []
    recent: deque = deque(maxlen=3)            # [is_f3, n, offset, (ok, sum) or None]
    for i, f3, n in _headers(b):
        work.array()
        if f3:
            work.spend(12 * n)
            so, sc = -1, 0
            for r in reversed(recent):         # strip lengths sit just before the positions
                if r[0]:
                    continue
                if r[3] is None:
                    r[3] = _strip_lengths(b, r[2], r[1], work)
                if r[3][0] and r[3][1] == n:
                    so, sc = r[2], r[1]
                    break
            faces.append((i, n, so, sc))
        recent.append([f3, n, i, None])
    return faces


def _ragged(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """concatenate([arange(s, s + l) for s, l in zip(starts, lengths)])."""
    lengths = np.asarray(lengths, np.int64)
    first = np.cumsum(lengths) - lengths
    return np.repeat(np.asarray(starts, np.int64) - first, lengths) + np.arange(int(lengths.sum()))


def _gather(b: bytes, views: dict, dtype: str, offs: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The items (4-byte dtype) of the arrays whose data start at offs, `counts` items each, concatenated."""
    if len(offs) == 1:
        return np.frombuffer(b, dtype, int(counts[0]), int(offs[0]))
    out = np.empty(int(counts.sum()), dtype)
    dst0 = np.cumsum(counts) - counts
    align = offs % 4
    for a in np.unique(align).tolist():
        key = (dtype, a)
        if key not in views:
            views[key] = np.frombuffer(b, dtype, (len(b) - a) // 4, a)
        m = align == a
        out[_ragged(dst0[m], counts[m])] = views[key][_ragged((offs[m] - a) // 4, counts[m])]
    return out


def decode(b: bytes) -> tuple[np.ndarray, int]:
    """(triangles in mm (n, 3, 3) float64, number of faces skipped). Empty array if nothing decodes.
    Raises ValueError past a work or size cap (see the module notes)."""
    work = _Work(len(b))
    faces = _faces(b, work)
    views: dict = {}
    tris, skipped, total = [], 0, 0
    k = 0
    while k < len(faces):
        j, verts = k, 0
        while j < len(faces) and (j == k or verts + faces[j][1] <= CHUNK):
            verts += faces[j][1]
            j += 1
        batch = np.array(faces[k:j], dtype=np.int64).reshape(-1, 4)
        k = j
        n = batch[:, 1]
        pos = _gather(b, views, "<f4", batch[:, 0] + 16, 3 * n).reshape(-1, 3)
        first = np.cumsum(n) - n
        finite = np.logical_and.reduceat(np.isfinite(pos).all(axis=1), first)
        unit = np.logical_and.reduceat(np.abs(np.linalg.norm(pos, axis=1).astype(np.float64) - 1.0)
                                       <= 1e-3 + 1e-5 * 1.0, first)
        wanted = finite & ~unit                            # not damaged, not a normal array
        has = batch[:, 2] >= 0
        skipped += int((wanted & ~has).sum())
        keep = np.nonzero(wanted & has)[0]
        if not len(keep):
            continue
        counts = batch[keep, 3]
        lengths = _gather(b, views, "<i4", batch[keep, 2] + 16, counts).astype(np.int64)
        per = lengths - 2
        total += int(per.sum())
        if total > MAX_TRIS:
            raise ValueError(f"display data has more than {MAX_TRIS:,} triangles")
        # strip s starts at its face's first vertex + the lengths of the face's earlier strips
        face_of = np.repeat(np.arange(len(keep)), counts)
        before = np.cumsum(lengths) - lengths
        face_first_strip = np.cumsum(counts) - counts
        vstart = first[keep][face_of] + before - before[face_first_strip][face_of]
        strip = np.repeat(np.arange(len(lengths)), per)
        t = np.arange(int(per.sum())) - (np.cumsum(per) - per)[strip]
        base = vstart[strip] + t
        odd = t % 2
        tris.append(np.stack([pos[base + odd], pos[base + 1 - odd], pos[base + 2]], axis=1))
    if not tris:
        return np.zeros((0, 3, 3)), skipped
    out = np.empty((total, 3, 3), dtype=np.float64)   # filled batch by batch, each freed once copied
    w = 0
    tris.reverse()
    while tris:
        t = tris.pop()
        out[w:w + len(t)] = t                          # float32 -> float64 is exact
        w += len(t)
        del t
    out *= 1000.0                                      # metres -> mm
    w = 0                                              # drop degenerate triangles, compacting in place
    for s in range(0, total, 1 << 20):
        o = out[s:s + (1 << 20)]
        sel = o[np.linalg.norm(np.cross(o[:, 1] - o[:, 0], o[:, 2] - o[:, 0]), axis=1) > 1e-12]
        out[w:w + len(sel)] = sel
        w += len(sel)
        del o, sel
    if w < total:
        out.resize((w, 3, 3), refcheck=False)
    return out, skipped


def open_edges(tris: np.ndarray, decimals: int = 4) -> int:
    """Edges not shared by exactly two triangles; 0 for a closed solid."""
    if len(tris) == 0:
        return 0
    v = np.round(tris.reshape(-1, 3), decimals)
    _, inv = np.unique(v, axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts != 2).sum())
