import struct
from pathlib import Path

import numpy as np
import pytest

from termcad.loaders import swfile, swtess


def f3(points):
    p = np.asarray(points, np.float32)
    return struct.pack("<4i", 12, 100, 2, len(p)) + p.tobytes()


def ints(values):
    return struct.pack("<4i", 4, 8, 2, len(values)) + np.asarray(values, "<i4").tobytes()


def face(strips, positions):
    """One face as SolidWorks writes it: strip lengths, positions (metres), unit normals."""
    normals = np.tile([0.0, 0.0, 1.0], (len(positions), 1))
    return ints(strips) + b"\0" * 8 + f3(positions) + ints([1, 2, 3]) + f3(normals)


SQUARE = [(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0), (0.01, 0.01, 0)]       # one strip, two triangles


def test_strip_becomes_triangles_in_mm_with_alternating_winding():
    tris, skipped = swtess.decode(b"junk" + face([4], SQUARE) + b"tail")
    assert skipped == 0 and tris.shape == (2, 3, 3)
    assert np.allclose(tris.reshape(-1, 3).max(0), [10, 10, 0])          # metres -> mm
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    assert (np.sign(n[:, 2]) == np.sign(n[0, 2])).all()                  # strip winding alternates back


def test_several_strips_and_faces():
    two = face([3, 4], [(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0)] + SQUARE)
    tris, skipped = swtess.decode(two + face([4], SQUARE))
    assert len(tris) == 1 + 2 + 2 and skipped == 0


def test_positions_without_matching_strip_lengths_are_skipped_not_guessed():
    bad = ints([5]) + f3(SQUARE) + f3(np.tile([0, 0, 1.0], (4, 1)))      # 5 != 4 vertices
    tris, skipped = swtess.decode(bad)
    assert len(tris) == 0 and skipped == 1


def test_damaged_and_hostile_blobs():
    assert len(swtess.decode(b"")[0]) == 0
    assert len(swtess.decode(b"\0" * 1000)[0]) == 0
    huge = struct.pack("<4i", 12, 100, 2, 2**30) + b"\0" * 64             # count far past the end
    assert len(swtess.decode(huge)[0]) == 0
    nan = face([4], [(np.nan, 0, 0)] + SQUARE[1:])
    assert len(swtess.decode(nan)[0]) == 0
    trunc = face([4], SQUARE)[:-20]                                       # normals cut short: still fine
    assert len(swtess.decode(trunc)[0]) == 2


def test_open_edges():
    cube = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
    assert swtess.open_edges(cube) == 4                                   # a lone square has 4 boundary edges
    assert swtess.open_edges(np.zeros((0, 3, 3))) == 0


def real(name):
    root = Path(__file__).resolve().parent.parent / "samples"
    hits = [p for p in root.rglob(name)] if root.exists() else []
    if not hits:
        pytest.skip(f"{name} not in samples/")
    return hits[0]


@pytest.mark.parametrize("name, n, size", [
    ("template.SLDPRT", 1126, (200, 85, 150)),
    ("BlockA.SLDPRT", 452, (45, 45, 45)),                                 # old OLE format
    ("transform-rotation.SLDASM", 12, (89.9, 50.1, 10)),                  # = its part's swBoundingBox
])
def test_real_samples_decode_to_closed_solids(name, n, size):
    f = swfile.open_file(real(name))
    try:
        tris = next(t for t, _ in map(swtess.decode, f.stream(swtess.RECORD)) if len(t))
    finally:
        f.close()
    pts = tris.reshape(-1, 3)
    assert len(tris) == n
    assert np.allclose(pts.max(0) - pts.min(0), size, atol=0.1)
    assert swtess.open_edges(tris) == 0
