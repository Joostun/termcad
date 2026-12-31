"""Loader stand-ins run inside the sandbox child by tests/test_safety.py (load_isolated(..., _target=...))."""
import os
import time

import numpy as np

from termcad.types import LoadError, Model, Node


def hog(path):
    """Allocate (and touch) 50 MB at a time, forever."""
    keep = []
    while True:
        keep.append(np.ones(50 * 1024 * 1024 // 8))
        time.sleep(0.01)


def sleep(path):
    time.sleep(600)
    return Model(path)


def crash(path):
    os._exit(3)


def refuse(path):
    raise LoadError("part.sldprt: file is damaged.")


def boom(path):
    raise ZeroDivisionError("oops")


def big(path):
    n = 10_000_000 // 9 + 1                      # >= 10M floats
    tris = np.arange(n * 9, dtype=np.float64).reshape(n, 3, 3)
    return Model(path, tris=tris, note="big", tree=[Node("a", children=[Node("b")])], warnings=["w"])


def spawn_grandchild_hog(path):
    """Memory is used by a grandchild, not the child itself."""
    import subprocess
    import sys
    subprocess.run([sys.executable, "-c",
                    "import numpy as np, time\nk=[]\nwhile True:\n k.append(np.ones(6553600))\n time.sleep(0.01)"])
    time.sleep(600)
