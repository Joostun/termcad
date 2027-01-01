"""Loader stand-ins for tests/test_audit_A.py, run inside the sandbox child (load_isolated(..., _target=...))."""
import json
import os
import time
from pathlib import Path

import numpy as np

from termcad import stopping
from termcad.types import LoadError, Model

EVIL = "\x1b]0;pwn\x07\x1b[2J\x9bevil"


def _mark(path, suffix, text=""):
    Path(str(path) + suffix).write_text(text)


def polite(path):
    """Honours a stop request: cleans up (writes a marker), then stops."""
    _mark(path, ".pid", str(os.getpid()))
    while not stopping.stop_requested():
        time.sleep(0.02)
    _mark(path, ".cleaned")
    stopping.check()
    return Model(path)


def stubborn(path, **opts):
    """Ignores stop requests."""
    _mark(path, ".pid", str(os.getpid()))
    time.sleep(600)
    return Model(path)


def evil_model(path):
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=np.float64)
    return Model(path, tris=tri, note="note " + EVIL, warnings=["warn " + EVIL])


def evil_error(path):
    raise LoadError(f"{Path(path).name}: bad data {EVIL}")


def evil_export(path, out, convert_big=False):
    Path(out).write_bytes(b"x")
    return Model(path, note=json.dumps({"source": "file", "meshes": 1, "instances": 1, "triangles": 1}),
                 warnings=["warn " + EVIL])


# ---------------------------------------------------------------- review round 1: input limit

def _tris(n):
    t = np.zeros((n, 3, 3))
    t[:, 1, 0] = 1
    t[:, 2, 1] = 1
    t[:, :, 2] = np.arange(n)[:, None]
    return t


def limited(path):
    """5,000 triangles; a stand-in render.limit_input_src (as lane B defines it) keeps the first 100."""
    from termcad import render

    def stand_in(tris, colors):
        if len(tris) <= 100:
            return tris, colors, None, None
        return (tris[:100], None if colors is None else colors[:100], "kept 100 of 5,000 triangles",
                np.arange(100))
    render.limit_input_src = stand_in
    return Model(path, tris=_tris(5000), colors=np.full((5000, 3), 7, np.uint8), warnings=["w0"])


def _no_limit():
    from termcad import render
    render.limit_input_src = lambda tris, colors: (tris, colors, None, None)


def unlimited(path):
    """A child whose limit is bypassed (as a compromised child could): 5,000 triangles reach the files."""
    _no_limit()
    return Model(path, tris=_tris(5000))


def bad_dtype(path):
    _no_limit()
    return Model(path, tris=_tris(10).astype(np.int64))


def bad_shape(path):
    _no_limit()
    return Model(path, tris=np.zeros((10, 4, 3)))


def bad_colors(path):
    _no_limit()
    return Model(path, tris=_tris(10), colors=np.zeros((11, 3), np.uint8))


def colors_only(path):
    return Model(path, colors=np.zeros((10, 3), np.uint8), image=np.zeros((4, 4)))


def huge_image(path):
    return Model(path, image=np.zeros((3000, 3000), np.float32))


def fine_image(path):
    return Model(path, image=np.full((30, 40), 0.5, np.float32))


def hog_after_stop(path):
    """Once asked to stop (or orphaned), allocates 10 MB at a time up to 400 MB (bounded), then waits."""
    _mark(path, ".pid", str(os.getpid()))
    while not stopping.stop_requested():
        time.sleep(0.02)
    keep = []
    for _ in range(40):
        keep.append(np.ones(10 * 1024 * 1024 // 8))
        time.sleep(0.02)
    _mark(path, ".reached")
    time.sleep(600)


# ---------------------------------------------------------------- review round 2: result size

def big_tree(path):
    """300 rows with 1,000 children each: 300,300 rows."""
    from termcad.types import Node
    tree = [Node(f"r{i}", children=[Node(f"c{i}.{j}") for j in range(1000)]) for i in range(300)]
    return Model(path, image=np.zeros((2, 2)), tree=tree)


def long_text(path):
    from termcad.types import Node
    big = "x" * 1_000_000
    node = Node(big, type=big, details={big: big, "ok": "short", **{f"k{i}": "v" for i in range(500)}})
    return Model(path, image=np.zeros((2, 2)), note=big, tree=[node], warnings=[big] + [f"w{i}" for i in range(1000)])
