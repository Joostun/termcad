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

Work is capped: real records hold their arrays one after another, so the bytes the decoder looks at
add up to less than the record itself. A damaged record can be full of headers whose arrays overlap
(each one claiming the rest of the record), which would make the decoder re-read the record once per
header; past MAX_WORK times the record size (plus ARRAY_COST per array) decode() stops and raises.
"""
from __future__ import annotations

import heapq
import struct

import numpy as np

F3 = struct.pack("<3i", 12, 100, 2)
I1 = struct.pack("<3i", 4, 8, 2)
MAX_VERTS = 5_000_000            # per array; the record is already capped in size by swfile
MAX_TRIS = 10_000_000
RECORD = "Contents/DisplayLists"
MAX_WORK = 4                     # bytes examined, as a multiple of the record size (real files: under 1.5)
ARRAY_COST = 64                  # bytes of work charged per array, on top of its size


def _tagged(b: bytes, tag: bytes, kind: str, width: int):
    i = b.find(tag)
    while i >= 0:
        if i + 16 <= len(b):
            n = struct.unpack_from("<i", b, i + 12)[0]
            if 0 < n <= MAX_VERTS and i + 16 + width * n <= len(b):
                if kind == "f3":
                    data = np.frombuffer(b, "<f4", 3 * n, i + 16).reshape(n, 3)
                else:
                    data = np.frombuffer(b, "<i4", n, i + 16)
                yield i, kind, data
        i = b.find(tag, i + 1)


def _iter_arrays(b: bytes):
    """Every tagged array in the blob, in file order: (offset, kind, data); found lazily."""
    return heapq.merge(_tagged(b, F3, "f3", 12), _tagged(b, I1, "i", 4), key=lambda a: a[0])


def _arrays(b: bytes):
    return list(_iter_arrays(b))


class _Work:
    def __init__(self, size: int):
        self.left = MAX_WORK * size + (1 << 20)
        self.size = size

    def spend(self, nbytes: int) -> None:
        self.left -= nbytes
        if self.left < 0:
            raise ValueError(f"display data is damaged: its arrays overlap too much to read "
                             f"(over {MAX_WORK}x the {self.size / 1e6:.1f} MB record examined)")


def decode(b: bytes) -> tuple[np.ndarray, int]:
    """(triangles in mm (n, 3, 3) float64, number of faces skipped). Empty array if nothing decodes.
    Raises ValueError when the record's arrays overlap so much that reading it would take too long."""
    work = _Work(len(b))
    arrs = []
    tris, skipped, total = [], 0, 0
    for k, arr in enumerate(_iter_arrays(b)):
        arrs.append(arr)
        _, kind, pos = arr
        work.spend(ARRAY_COST)
        if kind != "f3":
            continue
        work.spend(pos.nbytes)
        if not np.isfinite(pos).all():
            continue
        if _unit(np.linalg.norm(pos, axis=1)):
            continue                                   # a normal array
        strips = None
        for j in range(k - 1, max(k - 4, -1), -1):     # strip lengths sit just before the positions
            _, kj, dj = arrs[j]
            if kj == "i":
                work.spend(dj.nbytes)
            if kj == "i" and (dj >= 3).all() and int(dj.sum()) == len(pos):
                strips = dj
                break
        if strips is None:
            skipped += 1
            continue
        total += int(strips.sum()) - 2 * len(strips)
        if total > MAX_TRIS:
            raise ValueError(f"display data has more than {MAX_TRIS:,} triangles")
        tris.append(_strip_tris(pos.astype(np.float64), strips.astype(np.int64)))
    if not tris:
        return np.zeros((0, 3, 3)), skipped
    out = np.concatenate(tris) * 1000.0                # metres -> mm
    area = np.linalg.norm(np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0]), axis=1)
    return out[area > 1e-12], skipped


def _unit(norms: np.ndarray) -> bool:
    """np.allclose(norms, 1.0, atol=1e-3), without its per-call overhead (same float64 arithmetic)."""
    return bool((np.abs(norms.astype(np.float64) - 1.0) <= 1e-3 + 1e-5 * 1.0).all())


def _strip_tris(v: np.ndarray, strips: np.ndarray) -> np.ndarray:
    """Strips of lengths `strips` over the vertices v, one after another -> (sum(L - 2), 3, 3) triangles;
    strip triangle t uses vertices t, t+1, t+2, with the first two swapped on odd t (alternate winding)."""
    if len(strips) == 1:
        t = np.arange(int(strips[0]) - 2)
        odd = t % 2
        return np.stack([v[t + odd], v[t + 1 - odd], v[t + 2]], axis=1)
    per = strips - 2
    strip = np.repeat(np.arange(len(strips)), per)
    t = np.arange(int(per.sum())) - (np.cumsum(per) - per)[strip]
    base = (np.cumsum(strips) - strips)[strip] + t
    odd = t % 2
    return np.stack([v[base + odd], v[base + 1 - odd], v[base + 2]], axis=1)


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
