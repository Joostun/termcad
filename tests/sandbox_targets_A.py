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


def stubborn(path):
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
