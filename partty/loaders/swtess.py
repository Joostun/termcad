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
"""
from __future__ import annotations

import struct

import numpy as np

F3 = struct.pack("<3i", 12, 100, 2)
I1 = struct.pack("<3i", 4, 8, 2)
MAX_VERTS = 5_000_000            # per array; the record is already capped in size by swfile
MAX_TRIS = 10_000_000
RECORD = "Contents/DisplayLists"


def _arrays(b: bytes):
    """Every tagged array in the blob, in file order: (offset, kind, data)."""
    out = []
    for tag, kind, width in ((F3, "f3", 12), (I1, "i", 4)):
        i = b.find(tag)
        while i >= 0:
            if i + 16 <= len(b):
                n = struct.unpack_from("<i", b, i + 12)[0]
                if 0 < n <= MAX_VERTS and i + 16 + width * n <= len(b):
                    if kind == "f3":
                        data = np.frombuffer(b, "<f4", 3 * n, i + 16).reshape(n, 3)
                    else:
                        data = np.frombuffer(b, "<i4", n, i + 16)
                    out.append((i, kind, data))
            i = b.find(tag, i + 1)
    out.sort(key=lambda a: a[0])
    return out


def decode(b: bytes) -> tuple[np.ndarray, int]:
    """(triangles in mm (n, 3, 3) float64, number of faces skipped). Empty array if nothing decodes."""
    arrs = _arrays(b)
    tris, skipped, total = [], 0, 0
    for k, (_, kind, pos) in enumerate(arrs):
        if kind != "f3" or not np.isfinite(pos).all():
            continue
        if np.allclose(np.linalg.norm(pos, axis=1), 1.0, atol=1e-3):
            continue                                   # a normal array
        strips = None
        for j in range(k - 1, max(k - 4, -1), -1):     # strip lengths sit just before the positions
            _, kj, dj = arrs[j]
            if kj == "i" and (dj >= 3).all() and int(dj.sum()) == len(pos):
                strips = dj
                break
        if strips is None:
            skipped += 1
            continue
        start = 0
        for n in strips.tolist():
            v = pos[start:start + n].astype(np.float64)
            start += n
            t = np.arange(n - 2)
            a, c = t + np.where(t % 2 == 0, 0, 1), t + np.where(t % 2 == 0, 1, 0)
            tris.append(np.stack([v[a], v[c], v[t + 2]], axis=1))
            total += n - 2
            if total > MAX_TRIS:
                raise ValueError(f"display data has more than {MAX_TRIS:,} triangles")
    if not tris:
        return np.zeros((0, 3, 3)), skipped
    out = np.concatenate(tris) * 1000.0                # metres -> mm
    area = np.linalg.norm(np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0]), axis=1)
    return out[area > 1e-12], skipped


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
