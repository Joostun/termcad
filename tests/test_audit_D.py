"""Audit lane D: SolidWorks loader and export (items 7, 8b, 9, 11a).

There is no real SolidWorks here: the COM route is tested only with the fakes of tests/test_solidworks.py.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time

import numpy as np
import pytest

from termcad.loaders import solidworks as sw
from termcad.loaders import swtess


# ---------------------------------------------------------------- 11a: one cache_key / cache_dir / merge_stls

def test_cache_helpers_are_defined_once():
    import inspect
    src = inspect.getsource(sw)
    for name in ("cache_dir", "cache_key", "merge_stls"):
        assert src.count(f"\ndef {name}(") == 1, name


def test_cache_key_pinned(tmp_path):
    p = tmp_path / "a.sldprt"
    p.write_bytes(b"one")
    st = p.stat()
    want = lambda extra: hashlib.sha256(                                    # noqa: E731
        f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{extra}".encode()).hexdigest()[:32]
    assert sw.cache_key(p) == want("")
    assert sw.cache_key(p, "Default|v1") == want("Default|v1")
    assert sw.cache_key(p, "a") != sw.cache_key(p, "b")                    # configurations get their own entry


# ---------------------------------------------------------------- 9: bounded work in swtess.decode

SIZE = 2_400_000


def overlapping_headers(step: int) -> bytes:
    """A 2.4 MB record of float-xyz array headers every `step` bytes, each claiming every vertex up to the
    end of the record: the scanner looks at ~SIZE / step arrays of ~SIZE / 2 bytes each."""
    b = bytearray(SIZE)
    for i in range(0, SIZE - 16, step):
        b[i:i + 16] = struct.pack("<4i", 12, 100, 2, (SIZE - i - 16) // 12)
    return bytes(b)


@pytest.mark.parametrize("step", [200, 16])     # before the cap: 7.6 s, and over 60 s
def test_overlapping_headers_fail_fast_with_a_clear_message(step):
    blob = overlapping_headers(step)
    t = time.perf_counter()
    with pytest.raises(ValueError, match="overlap"):
        swtess.decode(blob)
    assert time.perf_counter() - t < 0.5


def test_overlapping_headers_become_a_display_mesh_warning(tmp_path):
    from tests import swbuild as b
    p = b.write(tmp_path / "bad.sldprt", b.record(swtess.RECORD, overlapping_headers(200)))
    f = sw.swfile.open_file(p)
    try:
        t = time.perf_counter()
        tris, warnings = sw._display_from(f)
        assert time.perf_counter() - t < 0.5
    finally:
        f.close()
    assert tris is None and len(warnings) == 1
    assert warnings[0].startswith("Display mesh could not be read") and "overlap" in warnings[0]


def test_honest_dense_record_still_decodes():
    """Many small faces (valid data, ~66k arrays) are not mistaken for overlapping ones."""
    one = (struct.pack("<4i", 4, 8, 2, 1) + struct.pack("<i", 3) + struct.pack("<4i", 12, 100, 2, 3)
           + np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]], "<f4").tobytes())
    tris, skipped = swtess.decode(one * (SIZE // len(one)))
    assert len(tris) == SIZE // len(one) and skipped == 0


# ---------------------------------------------------------------- 7: exports hold every triangle

from termcad import assembly                                               # noqa: E402
from termcad.loaders import termcad_file as pf                             # noqa: E402
from tests import swbuild as b                                             # noqa: E402
from tests.test_solidworks import FakeSW, fake_assembly, fake_com          # noqa: E402,F401

BIG = 100_000          # triangles per part: two parts are over the 150k drawing budget


def dense(n: int, seed: int, size: float = 50.0) -> np.ndarray:
    """n small triangles scattered through a size-mm cube (float32-exact, so STL round trips are exact)."""
    rng = np.random.default_rng(seed)
    c = rng.random((n, 1, 3)) * size
    return (c + rng.random((n, 3, 3)) - 0.5).astype(np.float32).astype(np.float64)


def write_stl(path, tris):
    path.write_bytes(pf.stl_bytes(tris))


def big_direct_asm(tmp_path):
    """asm.sldasm: two parts, each with a 100k-triangle neighbour STL; part a used twice."""
    meshes = {"a": dense(BIG, 1), "c": dense(BIG, 2)}
    for k, t in meshes.items():
        write_stl(tmp_path / f"{k}.stl", t)
    box = "0 0 0 0.05 0.05 0.05"
    models = [{"id": "2", "name": "a", "bbox": box}, {"id": "3", "name": "c", "bbox": box},
              {"id": "1", "name": "asm", "refs": [
                  {"name": "a", "num": 1, "model": "2"},
                  {"name": "a", "num": 2, "model": "2", "transform": b.translate(0.1, 0, 0)},
                  {"name": "c", "num": 1, "model": "3", "transform": b.translate(0, 0.1, 0)}]}]
    p = b.write(tmp_path / "asm.sldasm", b.record(sw.COMPONENT_TREE, b.component_tree(models, "1")))
    return p, meshes


def test_direct_assembly_export_keeps_every_triangle_viewing_keeps_budget(tmp_path):
    src, meshes = big_direct_asm(tmp_path)
    out = tmp_path / "asm.termcad"
    summary = sw.export_target(src, str(out))
    back = pf.read(out)
    assert sorted(len(t) for _, t in back.meshes) == [BIG, BIG]
    for name, t in back.meshes:
        assert np.array_equal(t, meshes[name])                             # every triangle, unchanged
    assert json.loads(summary.note)["triangles"] == 3 * BIG
    assert not [w for w in summary.warnings if "simplif" in w or "budget" in w]
    assert [n.tris for n in back.tree] == [(0, 2 * BIG), (2 * BIG, 3 * BIG)]

    seen = sw.load(src)                                                    # viewing: the drawing budget
    assert 0 < len(seen.tris) <= assembly.TOTAL_TRIS
    opened = pf.load(out)                                                  # and so does opening the export
    assert 0 < len(opened.tris) <= assembly.TOTAL_TRIS
    assert any("budget" in w for w in opened.warnings)


def test_com_assembly_export_keeps_every_triangle_viewing_keeps_budget(fake_com, tmp_path):
    app = fake_com.app
    src = fake_assembly(app, tmp_path)
    bolt = dense(BIG, 3, 0.5)
    plate = dense(BIG, 4, 0.5)
    app.docs[str((tmp_path / "bolt.SLDPRT").resolve())].tris = bolt
    app.docs[str((tmp_path / "plate.SLDPRT").resolve())].tris = plate
    out = tmp_path / "top.termcad"
    summary = sw.export_target(src, str(out))
    back = pf.read(out)
    by_name = {name: t for name, t in back.meshes}
    assert np.array_equal(by_name["bolt"], bolt) and np.array_equal(by_name["plate"], plate)
    assert json.loads(summary.note)["triangles"] == 4 * BIG                # 3 bolts + the plate (nut hidden)
    assert not [w for w in summary.warnings if "simplif" in w or "budget" in w]
    seen = sw.load(src)                                                    # from the (full-detail) cache
    assert 0 < len(seen.tris) <= assembly.TOTAL_TRIS
    assert "Meshes simplified to fit the 150k triangle budget" in seen.warnings


def test_export_warns_when_the_file_limit_forces_simplification(tmp_path, monkeypatch):
    src, _ = big_direct_asm(tmp_path)
    monkeypatch.setattr(pf, "MAX_MESH_TRIS", 120_000)
    out = tmp_path / "asm.termcad"
    summary = sw.export_target(src, str(out))
    back = pf.read(out)
    assert sum(len(t) for _, t in back.meshes) <= 120_000
    assert any("simplified" in w and "120,000" in w for w in summary.warnings)
    m = pf.to_model(back, out, budget=10 ** 9)                             # tree ranges still cover the copies
    assert [n.tris for n in m.tree][-1][1] == len(m.tris)


def test_fit_file_limit_remaps_tree_ranges():
    from termcad.types import Node
    t = dense(1000, 5)
    bun = pf.Bundle("x.sldasm", meshes=[("p", t)], instances=[(0, np.eye(4)), (0, np.eye(4))],
                    tree=[Node("p-1", kind="component", tris=(0, 1000)), Node("p-2", kind="component", tris=(1000, 2000))])
    sw.fit_file_limit(bun, limit=500)
    n = len(bun.meshes[0][1])
    assert n <= 500 and [x.tris for x in bun.tree] == [(0, n), (n, 2 * n)]
    assert "simplified from 1,000" in bun.warnings[-1]
    untouched = pf.Bundle("y", meshes=[("p", t)], instances=[(0, np.eye(4))])
    sw.fit_file_limit(untouched, limit=1000)
    assert untouched.meshes[0][1] is t and not untouched.warnings


# ---------------------------------------------------------------- 8b: stopping and cleaning up (fake COM only)

import threading                                                           # noqa: E402

from termcad import stopping                                               # noqa: E402
from termcad.types import LoadError                                        # noqa: E402
from tests.test_solidworks import FakeFeature, chain, check_never_saved, part_features   # noqa: E402,F401


@pytest.fixture
def stop():
    ev = threading.Event()
    stopping.install(event=ev)
    yield ev
    stopping.uninstall()


def stop_after(app, method: str, ev, n: int = 1):
    """Make app.<method> (or a document method, "doc:SaveAs") request a stop on its n-th call."""
    calls = [0]

    def wrap(fn):
        def inner(*a, **kw):
            r = fn(*a, **kw)
            calls[0] += 1
            if calls[0] == n:
                ev.set()
            return r
        return inner

    if method.startswith("doc:"):
        for d in app.docs.values():
            setattr(d, method[4:], wrap(getattr(d, method[4:])))
    else:
        setattr(app, method, wrap(getattr(app, method)))


def cleaned_up(app, cache, *, ours: set[str], exited: bool):
    assert app.prefs == FakeSW().prefs                                     # STL preferences restored
    closed = [c[1] for c in app.calls if c[0] == "CloseDoc"]
    assert sorted(closed) == sorted(ours)                                  # exactly the documents we opened
    assert app.names().count("ExitApp") == (1 if exited else 0)
    if exited:
        assert app.names()[-1] == "ExitApp"
    check_never_saved(app, cache)


def test_stop_mid_assembly_cleans_up_our_instance(fake_com, tmp_path, stop):
    app = fake_com.app
    src = fake_assembly(app, tmp_path, n_bolts=3)
    stop_after(app, "doc:SaveAs", stop)                                    # the first part export asks to stop
    with pytest.raises(LoadError, match="Load cancelled"):
        sw.load(src)                                                       # no fallback to the file itself
    assert [c[0] for c in app.calls].count("SaveAs") == 1                  # nothing exported after the stop
    cleaned_up(app, fake_com.cache, ours={"top.SLDASM"}, exited=True)
    assert not (fake_com.cache / f"{sw.cache_key(src, f'v{sw.CACHE_VERSION}')}.termcad").exists()


def test_stop_mid_assembly_leaves_the_users_solidworks_and_documents(fake_com, tmp_path, stop):
    fake_com.running = FakeSW()
    app = fake_com.running
    src = fake_assembly(app, tmp_path)
    app.already_open = {str(src.resolve())}                               # the user has the assembly open
    stop_after(app, "doc:SaveAs", stop, n=2)
    with pytest.raises(LoadError, match="Load cancelled"):
        sw.load(src)
    assert not fake_com.created
    cleaned_up(app, fake_com.cache, ours=set(), exited=False)


def test_stop_while_opening_a_lightweight_part_closes_it(fake_com, tmp_path, stop):
    app = fake_com.app
    src = fake_assembly(app, tmp_path)
    original = app.OpenDoc6

    def open_then_stop(name, *a):
        doc = original(name, *a)
        if name.lower().endswith(".sldprt"):
            stop.set()
        return doc
    app.OpenDoc6 = open_then_stop
    with pytest.raises(LoadError, match="Load cancelled"):
        sw.load(src)
    cleaned_up(app, fake_com.cache, ours={"top.SLDASM", "plate.SLDPRT"}, exited=True)


def test_stop_during_feature_walk(fake_com, stop):
    feats = part_features()
    fake_com.app.add(fake_com.src, features=feats)
    original = feats[3].GetNextFeature
    feats[3].GetNextFeature = lambda: (stop.set(), original())[1]
    with pytest.raises(LoadError, match="Load cancelled"):
        sw.load(fake_com.src)
    assert "SaveAs" not in fake_com.app.names()
    cleaned_up(fake_com.app, fake_com.cache, ours={"part.sldprt"}, exited=True)


def test_stop_before_start_does_not_start_solidworks(fake_com, stop):
    fake_com.app.add(fake_com.src, features=part_features())
    stop.set()
    with pytest.raises(LoadError, match="Load cancelled"):
        sw.load(fake_com.src)
    assert not fake_com.created and not fake_com.app.calls


def test_exception_setting_prefs_restores_closes_and_exits(fake_com, tmp_path):
    app = fake_com.app
    src = fake_assembly(app, tmp_path)

    def broken(k, v):
        raise OSError("preference call failed")
    app.SetUserPreferenceIntegerValue = broken                             # after the toggles were changed
    original = app.SetUserPreferenceToggle
    restore_fails = [True]

    def toggle(k, v):                                                      # and one restore fails too
        if k == sw.SW_STL_BINARY and v is False and restore_fails[0]:
            restore_fails[0] = False
            raise OSError("restore failed")
        original(k, v)
    app.SetUserPreferenceToggle = toggle
    with pytest.raises(LoadError, match="preference call failed"):        # the fake file has no fallback
        sw.load(src)
    want = {k: v for k, v in FakeSW().prefs.items() if k != sw.SW_STL_BINARY}
    assert {k: v for k, v in app.prefs.items() if k != sw.SW_STL_BINARY} == want   # ...every other pref restored
    assert sorted(c[1] for c in app.calls if c[0] == "CloseDoc") == ["top.SLDASM"]
    assert app.names()[-1] == "ExitApp"


def test_exception_closing_still_exits(fake_com, tmp_path):
    app = fake_com.app
    app.add(fake_com.src, features=part_features())
    original = app.CloseDoc

    def close(title):
        original(title)
        raise OSError("CloseDoc failed")
    app.CloseDoc = close
    sw.load(fake_com.src)                                                  # the export itself worked
    assert app.names() == ["OpenDoc6", "SaveAs", "CloseDoc", "ExitApp"]


def test_exception_hiding_new_instance_still_exits(fake_com, tmp_path):
    p = b.write(tmp_path / "real.sldprt", b.record(sw.KEYWORDS, b.keywords(['<Feature id="2" Name="Front Plane" Type="Plane"/>'])),
                b.record("PreviewPNG", __import__("tests.test_solidworks", fromlist=["png_bytes"]).png_bytes()))

    class Stubborn(FakeSW):
        def __setattr__(self, k, v):
            if k == "Visible" and getattr(self, "ready", False):
                raise OSError("cannot hide")
            super().__setattr__(k, v)
    fake_com.app = Stubborn()
    fake_com.app.ready = True
    fake_com.app.add(p)
    m = sw.load(p)
    assert "cannot hide" in m.warnings[0]
    assert fake_com.app.names() == ["ExitApp"]
