"""Frame-time benchmark for termcad.render. Run: .venv/bin/python bench.py  (exits 1 on FAIL)."""
import sys
import time

import numpy as np

from termcad.render import STYLES, Scene, draw
from termcad.types import Camera

BUDGET_MS = 33.0
COLS, ROWS = 120, 40          # judged against the budget
BIG = (200, 60)               # reported for information
REPEATS = 3                   # per view; a view's time is its best run, so other processes' noise is ignored


def grid_mesh(points):
    """Triangulate a periodic (nu, nv, 3) grid of surface points into (2*nu*nv, 3, 3) triangles."""
    nu, nv = points.shape[:2]
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a, b = points[i, j], points[(i + 1) % nu, j]
    c, d = points[(i + 1) % nu, (j + 1) % nv], points[i, (j + 1) % nv]
    return np.concatenate([np.stack([a, b, c], -2), np.stack([a, c, d], -2)]).reshape(-1, 3, 3)


def torus(nu, nv, big=40.0, small=15.0):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False),
                       np.linspace(0, 2 * np.pi, nv, endpoint=False), indexing="ij")
    ring = big + small * np.cos(v)
    return grid_mesh(np.stack([ring * np.cos(u), ring * np.sin(u), small * np.sin(v)], -1))


def bumpy_sphere(nu, nv, radius=30.0):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False),
                       np.linspace(1e-3, np.pi - 1e-3, nv), indexing="ij")
    rr = radius * (1 + 0.05 * np.sin(8 * u) * np.sin(6 * v))
    return grid_mesh(np.stack([rr * np.sin(v) * np.cos(u), rr * np.sin(v) * np.sin(u), rr * np.cos(v)], -1))


def main():
    meshes = [("torus ~4k", torus(60, 36)), ("bumpy sphere ~100k", bumpy_sphere(320, 160)),
              ("torus ~1M", torus(1000, 500))]
    cams = [Camera(yaw=y, pitch=p) for y in range(-180, 180, 30) for p in (-60, -20, 30, 75)]
    cams += [Camera(zoom=3.0), Camera(zoom=0.3), Camera(pan_x=0.4, pan_y=-0.3)]
    ok = True
    for name, tris in meshes:
        t = time.perf_counter()
        colors = (np.arange(len(tris))[:, None] * [37, 91, 53] % 256).astype(np.uint8)  # coloured: default mode "file" tints every style
        scene = Scene(tris, colors)
        build = (time.perf_counter() - t) * 1000
        print(f"{name}: {len(tris):,} input -> {scene.n:,} drawn, Scene build {build:.0f} ms")
        n = len(tris)
        # Tree panel: a third of the part hidden, a fifth highlighted (the selected component).
        tree = {"hidden": [(0, n // 3)], "highlight": (n // 3, n // 3 + n // 5)}
        runs_of = [(style, None, {}) for style in STYLES] + [("hd", "direction", {}), ("ascii", "direction", {})]
        runs_of += [("hd", None, tree), ("blocks", None, tree)]
        for style, mode, extra in runs_of:
            for cols, rows in ((COLS, ROWS), BIG):
                draw(scene, cams[0], cols, rows, style, mode=mode, **extra)   # warm-up (also loads source text)
                times, raw = [], []
                for cam in cams:
                    runs = []
                    for _ in range(REPEATS):
                        t = time.perf_counter()
                        draw(scene, cam, cols, rows, style, mode=mode, **extra)
                        runs.append((time.perf_counter() - t) * 1000)
                    times.append(min(runs))
                    raw.append(max(runs))
                med, worst = float(np.median(times)), max(times)
                if (cols, rows) == (COLS, ROWS):
                    verdict = "PASS" if worst < BUDGET_MS else "FAIL"
                    ok &= verdict == "PASS"
                else:
                    verdict = "(info)"
                label = style if mode is None else f"{style}+{mode[:3]}"
                label += "+tree" if extra else ""
                print(f"  {label:11s} {cols}x{rows}: median {med:5.1f} ms  max {worst:5.1f} ms  "
                      f"(slowest single run {max(raw):5.1f} ms, {len(cams)} views)  {verdict}")
    print("PASS" if ok else "FAIL", f"(budget {BUDGET_MS:.0f} ms per frame)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
