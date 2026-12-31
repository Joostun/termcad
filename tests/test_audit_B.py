"""Audit lane B (render): item 2 (bounded raster work per frame) and item 10a (fast / full detail)."""
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

import termcad
from termcad import render
from termcad.render import STYLES, Scene, draw
from termcad.types import Camera
from tests.test_render import box, torus

MEM_LIMIT = int(1.5 * 2**30)        # the child is killed above this


def sheets(n, colors=False):
    """n full-size square sheets (2 triangles each) stacked along z, nearest (top) last."""
    q = np.array([[[-1, -1, 0], [1, -1, 0], [1, 1, 0]], [[-1, -1, 0], [1, 1, 0], [-1, 1, 0]]], float)
    tris = np.repeat(q[None], n, 0)
    tris[..., 2] = np.linspace(0, 1, n)[:, None, None]
    tris = tris.reshape(-1, 3, 3)
    if not colors:
        return tris
    rgb = np.zeros((len(tris), 3), np.uint8)
    rgb[:] = (40, 40, 220)
    rgb[-2:] = (230, 30, 30)                                # the top sheet is red
    return tris, rgb


FACE_ON = Camera(yaw=0, pitch=90, zoom=3.0)                 # looking down z; the sheets cover the view


def run_watched(code, timeout=120):
    """Run `code` in a child python, killed above MEM_LIMIT; -> (peak RSS bytes, seconds, killed, stdout)."""
    env = dict(os.environ, PYTHONPATH=str(Path(termcad.__file__).resolve().parent.parent))
    start = time.perf_counter()
    p = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], env=env, stdout=subprocess.PIPE, text=True,
                         cwd=str(Path(__file__).resolve().parent.parent))
    proc, peak, killed = psutil.Process(p.pid), 0, False
    while p.poll() is None:
        try:
            rss = proc.memory_info().rss
        except psutil.Error:
            break
        peak = max(peak, rss)
        if rss > MEM_LIMIT or time.perf_counter() - start > timeout:
            p.kill()
            killed = True
            break
        time.sleep(0.02)
    out = p.communicate()[0]
    return peak, time.perf_counter() - start, killed or p.returncode != 0, out


# ---------------------------------------------------------------- item 2: bounded raster work

def test_2000_stacked_sheets_stay_bounded_in_every_style():
    peak, secs, failed, out = run_watched("""
        import time
        import numpy as np
        from termcad.render import STYLES, Scene, draw
        from termcad.types import Camera
        from tests.test_audit_B import sheets, FACE_ON
        scene = Scene(sheets(2000))
        for style in STYLES:
            f = draw(scene, FACE_ON, 120, 40, style)
            print(style, f.partial, int((f.chars != " ").sum()))
        # few but huge triangles: a handful of sheets zoomed far in, at a big terminal
        big = Scene(sheets(400))
        f = draw(big, Camera(yaw=0, pitch=90, zoom=1e4), 300, 100, "hd")
        print("zoomed", f.partial, int((f.chars != " ").sum()))
    """)
    assert not failed, f"child killed or failed (peak {peak / 2**20:.0f} MB, {secs:.1f} s)"
    assert peak < 2**30 and secs < 60
    lines = dict(line.split(" ", 1) for line in out.strip().splitlines())
    for style in STYLES:
        partial, filled = lines[style].split()
        assert partial == "True" and int(filled) == 120 * 40     # the whole view is drawn, and flagged
    assert lines["zoomed"].split() == ["True", str(300 * 100)]


@pytest.mark.parametrize("style", STYLES)
def test_hitting_the_budget_keeps_the_nearest_sheet(style, monkeypatch):
    tris, rgb = sheets(300, colors=True)
    scene = Scene(tris, rgb)
    monkeypatch.setattr(render, "FRAME_PIXELS", 60_000)     # a few sheets' worth at 120x40
    f = draw(scene, FACE_ON, 120, 40, style)
    assert f.partial
    assert (f.chars != " ").all()
    fg = f.fg[f.chars != " "].astype(int)
    assert (fg[:, 0] > 2 * fg[:, 2]).all()                  # every cell shows the red top sheet


def test_row_budget_also_bounds_a_frame(monkeypatch):
    monkeypatch.setattr(render, "FRAME_ROWS", 2_000)
    f = draw(Scene(sheets(100)), FACE_ON, 120, 40, "ascii")
    assert f.partial and (f.chars != " ").all()


def test_pieces_never_exceed_the_chunk_size(monkeypatch):
    sizes = []
    expand = render._expand

    def spy(counts):
        sizes.append(int(np.sum(counts)))
        return expand(counts)

    monkeypatch.setattr(render, "CHUNK_PIXELS", 3_000)
    monkeypatch.setattr(render, "CHUNK_ROWS", 400)
    scene = Scene(sheets(50))
    monkeypatch.setattr(render, "_expand", spy)
    f = draw(scene, FACE_ON, 120, 40, "hd")
    assert not f.partial and max(sizes) <= 3_000 and len(sizes) > 10


@pytest.mark.parametrize("style", STYLES)
def test_small_pieces_draw_exactly_the_same_picture(style, monkeypatch):
    scene = Scene(torus(80, 40), (np.arange(6400)[:, None] * [37, 91, 53] % 256).astype(np.uint8))
    cams = [Camera(), Camera(yaw=60, pitch=-20, zoom=3), Camera(yaw=10, pitch=75, zoom=0.4)]
    ref = [draw(scene, c, 120, 40, style, mode="direction", highlight=(0, 900), axes=True) for c in cams]
    monkeypatch.setattr(render, "CHUNK_PIXELS", 700)
    monkeypatch.setattr(render, "CHUNK_ROWS", 90)
    for c, a in zip(cams, ref):
        b = draw(scene, c, 120, 40, style, mode="direction", highlight=(0, 900), axes=True)
        assert not a.partial and not b.partial
        assert (a.chars == b.chars).all()
        for x, y in ((a.fg, b.fg), (a.bg, b.bg)):
            assert (x is None and y is None) or (x == y).all()


@pytest.mark.parametrize("style", STYLES)
def test_normal_parts_are_never_partial(style):
    for tris in (box(), torus(), torus(300, 150)):
        scene = Scene(tris)
        for cam in (Camera(), Camera(yaw=123, pitch=45, zoom=8), Camera(zoom=0.3), Camera(pan_x=0.4)):
            for size in ((120, 40), (300, 90)):
                for detail in render.DETAILS:
                    assert not draw(scene, cam, *size, style, detail=detail).partial


def test_pieces_helper():
    assert render._pieces(np.cumsum([3, 3, 3, 3]), 6, 100) == ([(0, 2), (2, 4)], False)
    assert render._pieces(np.cumsum([9, 1, 1]), 5, 100) == ([(0, 1), (1, 3)], False)   # oversize item alone
    assert render._pieces(np.cumsum([3, 3, 3, 3]), 6, 7) == ([(0, 2)], True)
    assert render._pieces(np.cumsum([3, 0, 0, 3]), 100, 3) == ([(0, 3)], True)
    assert render._pieces(np.cumsum([5]), 6, 4) == ([], True)
    assert render._pieces(np.zeros(0, np.int64), 6, 4) == ([], False)


# ---------------------------------------------------------------- item 10a: fast / full detail

@pytest.fixture
def small_limits(monkeypatch):
    """A 4,800-triangle torus counts as 'big': the fast mesh is decimated to about 1,500."""
    monkeypatch.setattr(render, "MAX_TRIS", 1_500)
    return torus(80, 30)


def test_scene_keeps_full_and_fast_meshes(small_limits):
    tris = small_limits
    scene = Scene(tris)
    assert scene.full.n == len(tris) and 0.6 * 1_500 <= scene.fast.n <= 1.05 * 1_500
    assert scene.mesh("full") is scene.full and scene.mesh("fast") is scene.fast
    assert scene.n == scene.fast.n and (scene.src == scene.fast.src).all()   # Scene's own = fast, as before
    assert (scene.full.src == np.arange(len(tris))).all()
    small = Scene(box())
    assert small.full is small.fast
    with pytest.raises(ValueError):
        scene.mesh("medium")
    with pytest.raises(ValueError):
        draw(scene, Camera(), 40, 20, detail="medium")


@pytest.mark.parametrize("style", STYLES)
def test_full_detail_draws_every_triangle(style, small_limits, monkeypatch):
    tris = small_limits
    scene = Scene(tris)
    monkeypatch.setattr(render, "MAX_TRIS", 10**9)
    undecimated = Scene(tris)
    for cam in (Camera(), Camera(yaw=50, pitch=-30, zoom=2)):
        a = draw(scene, cam, 120, 40, style, detail="full")
        b = draw(undecimated, cam, 120, 40, style)
        assert (a.chars == b.chars).all()
        assert draw(scene, cam, 120, 40, style).chars.tolist() == draw(scene, cam, 120, 40, style,
                                                                       detail="fast").chars.tolist()


def test_hidden_and_highlight_ranges_in_both_details(small_limits):
    tris = small_limits
    n = len(tris)
    right = tris[:, :, 0].mean(1) > 0
    order = np.argsort(~right, kind="stable")              # the right half first, as one component
    tris = tris[order]
    k = int(right.sum())
    scene = Scene(tris)
    for detail in render.DETAILS:
        mesh = scene.mesh(detail)
        mask = scene.select((0, k), detail=detail)
        assert (mask == (mesh.src < k)).all() and mask.any() and not mask.all()
        cam = Camera(yaw=0, pitch=90)
        hidden = draw(scene, cam, 120, 40, "ascii", hidden=(0, k), detail=detail)
        full = draw(scene, cam, 120, 40, "ascii", detail=detail)
        cols = np.flatnonzero((hidden.chars != " ").any(0))
        assert cols.max() < 64 and (full.chars[:, 70:] != " ").any()    # only the left half remains
        lit = draw(scene, cam, 120, 40, "ascii", highlight=(0, k), detail=detail)
        hot = (np.abs(lit.fg.astype(int) - render.HIGHLIGHT_RGB).sum(-1) < 120) & (lit.chars != " ")
        assert hot[:, 70:].any() and not hot[:, :50].any()
        assert len(mesh.select([(0, 10), (n - 10, n)])) == mesh.n


def test_full_mesh_is_capped(monkeypatch):
    monkeypatch.setattr(render, "MAX_TRIS", 1_000)
    monkeypatch.setattr(render, "FULL_MAX_TRIS", 3_000)
    scene = Scene(torus(80, 40))                              # 6,400
    assert scene.fast.n <= 1_050 and 0.6 * 3_000 <= scene.full.n <= 3_150
    assert scene.full.src.max() < 6_400


def test_fit_and_focus_measure_the_full_mesh(small_limits):
    scene = Scene(small_limits)
    z = render.fit_zoom(scene, Camera(), 120, 40)
    p = scene.full.points @ render._rotation(Camera().yaw, Camera().pitch).T
    w, h = 240, 160
    assert z == pytest.approx(min(render.FIT * w / 2 / (np.abs(p[:, 0]).max() * h / 2),
                                  render.FIT * h / 2 / (np.abs(p[:, 2]).max() * h / 2)))
    assert render.focus(scene, Camera(), 120, 40, (0, 100)) is not None


def test_detail_is_a_keyword_of_draw_and_accepted_for_flat_images():
    import inspect
    assert inspect.signature(draw).parameters["detail"].default == "fast"
    img = np.full((10, 20), 0.5)
    for detail in render.DETAILS:
        f = draw(img, Camera(), 40, 10, "ascii", detail=detail)
        assert (f.chars != " ").any() and f.partial is False


# ---------------------------------------------------------------- review round 1: Scene memory, limit_input

def test_scene_build_peak_memory_per_triangle():
    """A 1M-triangle Scene (full + fast mesh) builds in under 450 bytes of process RSS per input triangle
    on top of the input, measured inside a child killed at 1.5 GB (here, after making the torus warmed the
    allocator: ~344 MB now, ~605 MB before review round 1)."""
    peak, secs, failed, out = run_watched("""
        import threading, time, gc
        import numpy as np, psutil
        from termcad.render import Scene
        import bench
        t = bench.torus(1000, 500)
        gc.collect()
        p = psutil.Process(); base = p.memory_info().rss; top = [base]; done = []
        def poll():
            while not done:
                top[0] = max(top[0], p.memory_info().rss); time.sleep(0.003)
        th = threading.Thread(target=poll); th.start()
        s = Scene(t)
        done.append(1); th.join()
        print(s.full.n, s.fast.n, top[0] - base)
    """)
    assert not failed, f"child killed or failed (peak {peak / 2**20:.0f} MB)"
    full, fast, build = map(int, out.split())
    assert full == 1_000_000 and fast < 410_000
    assert build < 450 * 1_000_000, f"Scene build peak +{build / 2**20:.0f} MB"


def test_decimation_pieces_change_nothing(monkeypatch):
    t = torus(120, 60)                                     # 14,400
    monkeypatch.setattr(render, "MAX_TRIS", 3_000)
    a = Scene(t)
    monkeypatch.setattr(render, "DECIMATE_PIECE", 1_000)
    b = Scene(t)
    assert (a.fast.src == b.fast.src).all() and (a.fast.xyz == b.fast.xyz).all()
    assert (a.fast.corner_normals == b.fast.corner_normals).all()


def _index_colors(n):
    i = np.arange(n)
    return np.stack([i & 255, (i >> 8) & 255, (i >> 16) & 255], 1).astype(np.uint8)


def test_limit_input_caps_and_keeps_colours_aligned(monkeypatch):
    t = torus(80, 40) * 50 + 7                             # 6,400, in its own units
    t[17, 1, 2] = np.nan                                   # one broken triangle
    colors = _index_colors(len(t))
    same = render.limit_input(t, colors)
    assert same[0] is t and same[1] is colors and same[2] is None
    monkeypatch.setattr(render, "INPUT_MAX_TRIS", 2_000)
    out, c, warning = render.limit_input(t, colors)
    assert 1_000 <= len(out) <= 2_000 and out.shape[1:] == (3, 3) and np.isfinite(out).all()
    assert warning == f"Simplified from 6,400 to {len(out):,} triangles to fit in memory."
    src = c[:, 0].astype(int) | c[:, 1].astype(int) << 8 | c[:, 2].astype(int) << 16
    assert 17 not in src and (np.diff(src) > 0).all()
    near = np.linalg.norm(out.mean(1) - t[src].mean(1), axis=1)
    assert near.max() < 0.1 * np.ptp(t[np.isfinite(t).all((1, 2))].reshape(-1, 3), 0).max()   # same units
    assert render.limit_input(t, None)[1] is None
    scene = Scene(out, c)                                  # what the viewer then builds
    assert scene.full.n == len(out)


def test_limit_input_memory_is_a_small_multiple_of_the_input(monkeypatch):
    import tracemalloc
    t = torus(600, 500)                                    # 600k triangles, 43 MB
    monkeypatch.setattr(render, "INPUT_MAX_TRIS", 50_000)
    monkeypatch.setattr(render, "DECIMATE_PIECE", 1 << 17)
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out, _, warning = render.limit_input(t, None)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert len(out) <= 50_000 and warning
    assert peak < 0.8 * t.nbytes, f"limit_input peak {peak / 2**20:.0f} MB for a {t.nbytes / 2**20:.0f} MB input"


def test_limit_input_src_maps_ranges(monkeypatch):
    t = torus(80, 40)                                      # 6,400
    t[5, 0, 0] = np.inf
    colors = _index_colors(len(t))
    assert render.limit_input_src(t, colors)[2:] == (None, None)
    monkeypatch.setattr(render, "INPUT_MAX_TRIS", 1_500)
    out, c, warning, src = render.limit_input_src(t, colors)
    assert warning and len(src) == len(out) <= 1_500 and src.dtype.kind == "i"
    assert (np.diff(src) > 0).all() and 5 not in src
    assert (src == (c[:, 0].astype(int) | c[:, 1].astype(int) << 8 | c[:, 2].astype(int) << 16)).all()
    a, b = np.searchsorted(src, (1_000, 3_000))           # a tree node's range, remapped
    assert ((src[a:b] >= 1_000) & (src[a:b] < 3_000)).all() and b - a > 0
    plain = render.limit_input(t, colors)
    assert len(plain) == 3 and (plain[0] == out).all() and (plain[1] == c).all()
