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


# ---------------------------------------------------------------- review round 1: previews never reach Ghostscript

EPS = (b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n%%EndComments\n"
       b"newpath 0 0 moveto 10 10 lineto stroke\nshowpage\n%%EOF\n")


@pytest.fixture
def no_ghostscript(monkeypatch):
    """Any use of Pillow's EPS plugin (which runs `gs` from PATH) is recorded and fails."""
    from PIL import EpsImagePlugin
    ran = []

    def ghostscript(*a, **kw):
        ran.append(a)
        raise OSError("Ghostscript must not run")
    monkeypatch.setattr(EpsImagePlugin, "Ghostscript", ghostscript)
    monkeypatch.setattr(EpsImagePlugin, "gs_binary", "gs", raising=False)   # absent before Pillow 10.1
    return ran


def test_eps_preview_never_reaches_ghostscript(no_ghostscript):
    assert sw._decode(EPS) is None
    assert sw._decode(sw._with_bmp_header(EPS)) is None
    assert no_ghostscript == []


def test_eps_in_old_ole_file_previews(tmp_path, no_ghostscript):
    import olefile  # noqa: F401  (old-format files are OLE; build one with the EPS in both preview streams)
    p = tmp_path / "evil.sldprt"
    p.write_bytes(_ole({"PreviewPNG": EPS, "Preview": EPS}))
    with pytest.raises(LoadError):
        sw.load(p)
    assert no_ghostscript == []


def test_eps_preview_in_termcad_file_refused(tmp_path, no_ghostscript):
    import zipfile
    out = tmp_path / "x.termcad"
    pf.write(pf.Bundle("x.sldprt", image=np.ones((4, 4))), out)
    with zipfile.ZipFile(out, "a") as zf:
        zf.writestr("evil.eps", EPS)
    d = json.loads(zipfile.ZipFile(out).read(pf.JSON_NAME))
    d["preview"] = "evil.eps"
    fixed = tmp_path / "y.termcad"
    with zipfile.ZipFile(out) as src, zipfile.ZipFile(fixed, "w") as dst:
        for i in src.infolist():
            if i.filename != pf.JSON_NAME:
                dst.writestr(i, src.read(i))
        dst.writestr(pf.JSON_NAME, json.dumps(d))
    with pytest.raises(LoadError, match="preview"):
        pf.read(fixed)
    assert no_ghostscript == []


def test_real_previews_still_decode():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "samples"
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".sldprt", ".sldasm"))
    if not files:
        pytest.skip("no samples/")
    for p in files:
        f = sw.swfile.open_file(p)
        try:
            assert sw._preview(f) is not None, p.name
        finally:
            f.close()


def _ole(streams: dict[str, bytes]) -> bytes:
    """A minimal OLE compound file (v3, 512-byte sectors) holding the given small root streams, each padded
    to 4096 bytes so they live in regular sectors (no mini stream)."""
    sec = 512
    datas = [v.ljust(4096, b"\n") for v in streams.values()]
    names = list(streams)
    n_dir = 1 + len(names)
    dir_secs = (n_dir * 128 + sec - 1) // sec
    data_secs = [len(d) // sec for d in datas]
    total = 1 + dir_secs + sum(data_secs)            # 1 FAT sector first
    FREE, END, FATSEC = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD
    fat = [FATSEC]
    chain = lambda start, n: [start + i + 1 for i in range(n - 1)] + [END]   # noqa: E731
    fat += chain(1, dir_secs)
    starts, pos = [], 1 + dir_secs
    for n in data_secs:
        starts.append(pos)
        fat += chain(pos, n)
        pos += n
    assert total <= 128
    fat += [FREE] * (128 - len(fat))
    hdr = bytearray(sec)
    hdr[0:8] = bytes.fromhex("D0CF11E0A1B11AE1")
    struct.pack_into("<HHHHH", hdr, 24, 0x3E, 3, 0xFFFE, 9, 6)
    struct.pack_into("<IIIIIIII", hdr, 40, 0, 1, 1, 0, 4096, END, 0, END)
    struct.pack_into("<I", hdr, 72, 0)
    struct.pack_into("<I", hdr, 76, 0)
    for i in range(1, 109):
        struct.pack_into("<I", hdr, 76 + 4 * i, FREE)

    def entry(name, typ, start, size, child=FREE, left=FREE, right=FREE):
        e = bytearray(128)
        u = name.encode("utf-16-le") + b"\0\0"
        e[:len(u)] = u
        struct.pack_into("<HBB", e, 64, len(u), typ, 1)
        struct.pack_into("<III", e, 68, left, right, child)
        struct.pack_into("<II", e, 116, start, size)
        return bytes(e)
    ents = [entry("Root Entry", 5, END, 0, child=1)]
    for i, (nm, st, d) in enumerate(zip(names, starts, datas)):
        ents.append(entry(nm, 2, st, len(d), right=i + 2 if i + 1 < len(names) else FREE))
    dirs = b"".join(ents).ljust(dir_secs * sec, b"\0")
    return bytes(hdr) + struct.pack("<128I", *fat) + dirs + b"".join(datas)


# ---------------------------------------------------------------- review round 1: drawing-budget messages and ranges

def boxes_bundle(copies: int):
    from termcad.types import Node
    box = assembly.box_tris(np.array([[0, 0, 0], [5, 5, 5.]]))
    insts = []
    for i in range(copies):
        m = np.eye(4)
        m[3, :3] = i * 10, 0, 0
        insts.append((0, m))
    return pf.Bundle("Boxes.SLDASM", tree=[Node("Box", kind="component", count=copies, tris=(0, 12 * copies)),
                                           Node("Last", kind="component", tris=(12 * copies - 12, 12 * copies))],
                     meshes=[("Box", box)], instances=insts)


def test_budget_drops_copies_without_claiming_simplification():
    m = pf.to_model(boxes_bundle(100), "Boxes.SLDASM", budget=1000)     # 1200 triangles of 12-triangle boxes
    assert len(m.tris) == 996
    assert m.warnings == ["17 components not drawn (over 1k triangle budget)"]
    assert m.tree[0].tris == (0, 996) and "over triangle budget" in m.tree[0].details["not drawn"]
    assert m.tree[1].tris is None and m.tree[1].details["not drawn"] == "over triangle budget"


def test_budget_simplification_still_said():
    t = dense(2000, 7)
    bun = pf.Bundle("x.sldprt", meshes=[("p", t)], instances=[(0, np.eye(4))])
    m = pf.to_model(bun, "x.sldprt", budget=1000)
    assert len(m.tris) <= 1000 and m.warnings == ["Meshes simplified to fit the 1k triangle budget"]


def test_viewing_assembly_says_when_the_planner_simplifies(tmp_path):
    src, _ = big_direct_asm(tmp_path)
    m = sw.load(src)
    assert len(m.tris) <= assembly.TOTAL_TRIS
    assert "2 parts simplified to fit the 150k triangle budget: a, c" in m.warnings


def test_small_assembly_view_has_no_simplification_warning(tmp_path):
    write_stl(tmp_path / "a.stl", dense(100, 8))
    models = [{"id": "2", "name": "a", "bbox": "0 0 0 0.05 0.05 0.05"},
              {"id": "1", "name": "asm", "refs": [{"name": "a", "num": 1, "model": "2"}]}]
    p = b.write(tmp_path / "s.sldasm", b.record(sw.COMPONENT_TREE, b.component_tree(models, "1")))
    m = sw.load(p)
    assert len(m.tris) == 100 and not [w for w in m.warnings if "simplified" in w]


def test_fit_file_limit_updates_triangles_per_copy(tmp_path, monkeypatch):
    import re
    src, _ = big_direct_asm(tmp_path)
    full = sw.bundle(src, full=True)
    assert [n.details["geometry"] for n in full.tree] == [f"a.stl ({BIG} triangles per copy)",
                                                          f"c.stl ({BIG} triangles per copy)"]
    sw.fit_file_limit(full, limit=100_000)
    sizes = {name: len(t) for name, t in full.meshes}
    for n in full.tree:
        per = int(re.search(r"\((\d+) triangles per copy\)", n.details["geometry"]).group(1))
        assert per == sizes[n.name.split("-")[0]] < BIG and n.tris[1] - n.tris[0] == per * n.count


# ---------------------------------------------------------------- review round 1: absolute caps in swtess.decode

def chain(size: int, pad: int) -> bytes:
    """Units of an int strip array [3] then a float-xyz header claiming 3 vertices (the next unit's bytes)."""
    unit = struct.pack("<4i", 4, 8, 2, 1) + struct.pack("<i", 3) + struct.pack("<4i", 12, 100, 2, 3) + bytes(pad)
    return unit * (size // len(unit)) + bytes(64)


@pytest.mark.parametrize("pad", [0, 8])          # before: 0.63 s and 0.55 s
def test_chain_of_tiny_faces_is_fast(pad):
    t = time.perf_counter()
    try:
        tris, skipped = swtess.decode(chain(SIZE, pad))
        assert skipped == 0 and len(tris) == 0                 # the claimed vertices are all zero: degenerate
    except ValueError as e:
        assert "overlap" in str(e)
    assert time.perf_counter() - t < 0.5


def test_big_chain_hits_the_array_cap_quickly():
    t = time.perf_counter()                                    # 24 MB: before, 5.6 s and over 600 MB
    with pytest.raises(ValueError, match="more than 400,000 arrays"):
        swtess.decode(chain(24_000_000, 8))
    assert time.perf_counter() - t < 1.0


def test_caps_do_not_depend_on_record_size(monkeypatch):
    monkeypatch.setattr(swtess, "MAX_WORK_BYTES", 1 << 20)     # the absolute work cap wins over 4x the size
    blob = overlapping_headers(100_000) + bytes(8_000_000)
    with pytest.raises(ValueError, match="overlap"):
        swtess.decode(blob)
    monkeypatch.setattr(swtess, "MAX_TRIS", 1000)
    one = (struct.pack("<4i", 4, 8, 2, 1) + struct.pack("<i", 3) + struct.pack("<4i", 12, 100, 2, 3)
           + np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]], "<f4").tobytes())
    with pytest.raises(ValueError, match="more than 1,000 triangles"):
        swtess.decode(one * 1001)


def test_batches_match_face_by_face_decoding(monkeypatch):
    """Faces of several sizes, strips, odd alignments, damaged and degenerate faces and normals, decoded with
    tiny batches and with one batch, give the same triangles as decoding each face on its own."""
    rng = np.random.default_rng(3)

    def f3(p):
        p = np.asarray(p, np.float32)
        return struct.pack("<4i", 12, 100, 2, len(p)) + p.tobytes()

    def ints(v):
        return struct.pack("<4i", 4, 8, 2, len(v)) + np.asarray(v, "<i4").tobytes()

    faces, blob = [], b""
    for k in range(60):
        ls = [int(x) for x in rng.integers(3, 9, rng.integers(1, 4))]
        pos = rng.random((sum(ls), 3)) * 0.05
        if k % 13 == 0:
            pos[0, 1] = np.nan                                   # damaged: not drawn, not counted
        if k % 17 == 0:
            pos[:] = pos[:1]                                     # degenerate: dropped
        nrm = rng.normal(size=pos.shape)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        piece = ints(ls) + bytes(int(rng.integers(0, 4))) + f3(pos) + f3(nrm) + bytes(int(rng.integers(0, 7)))
        faces.append(piece)
        blob += piece
    blob += ints([5]) + f3(rng.random((4, 3)))                   # no matching strips: skipped
    want = [swtess.decode(f)[0] for f in faces]
    want = np.concatenate([w for w in want if len(w)])
    for chunk in (1, 7, 1 << 20):
        monkeypatch.setattr(swtess, "CHUNK", chunk)
        got, skipped = swtess.decode(blob)
        assert skipped == 1 and got.dtype == np.float64 and np.array_equal(got, want)


# ---------------------------------------------------------------- review round 2: per-copy counts when drawing

def _per_copy(node) -> int:
    import re
    return int(re.search(r"\((\d+) triangles per copy\)", node.details["geometry"]).group(1))


def test_reopened_export_over_budget_says_drawn_triangles_per_copy(tmp_path):
    src, _ = big_direct_asm(tmp_path)
    out = tmp_path / "asm.termcad"
    sw.export_target(src, str(out))
    m = pf.load(out)                                                       # 300k placed: over the 150k budget
    assert len(m.tris) <= assembly.TOTAL_TRIS
    for n in m.tree:
        assert _per_copy(n) < BIG and (n.tris[1] - n.tris[0]) == _per_copy(n) * n.count
    direct = sw.load(src)                                                  # the direct view agrees with itself
    for n in direct.tree:
        assert (n.tris[1] - n.tris[0]) == _per_copy(n) * n.count


def test_per_copy_follows_the_first_copy_when_copies_are_dropped():
    from termcad.types import Node
    t = dense(100, 9)
    bun = pf.Bundle("x.sldasm", meshes=[("p", t)], instances=[(0, np.eye(4))] * 20,
                    tree=[Node("p", kind="component", count=20, tris=(0, 2000),
                               details={"geometry": "p.stl (100 triangles per copy)"})])
    m = pf.to_model(bun, "x.sldasm", budget=1000)
    n = m.tree[0]
    drawn = n.tris[1] - n.tris[0]
    assert drawn <= 1000 and _per_copy(n) < 100 and drawn % _per_copy(n) == 0


# ---------------------------------------------------------------- review round 2: feature rows are capped

def count_rows(nodes) -> int:
    return sum(1 + count_rows(n.children) for n in nodes)


def keywords_part(tmp_path, n: int, sketches: bool = False):
    from tests.test_solidworks import png_bytes
    ents = []
    for i in range(2, n + 2):
        if sketches and i % 2:
            ents.append(f'<Sketch id="{i}" Name="Sketch{i}" Type="ProfileFeature"/>')
        else:
            kids = f' DissectableChildren="{i + 1}"' if sketches else ""
            ents.append(f'<Feature id="{i}" Name="f{i}" Type="Extrusion"{kids}/>')
    return b.write(tmp_path / f"kw{n}.sldprt", b.record(sw.KEYWORDS, b.keywords(ents)),
                   b.record("PreviewPNG", png_bytes()))


def test_feature_list_is_cut_with_a_warning(tmp_path):
    p = keywords_part(tmp_path, 30_000)
    m = sw.load(p)
    assert count_rows(m.tree) == sw.MAX_FEATURE_ROWS + 1                 # + the row saying so
    assert m.tree[-1].name == f"Feature list cut to {sw.MAX_FEATURE_ROWS:,} of 30,000 rows"
    assert f"Feature list cut to {sw.MAX_FEATURE_ROWS:,} of 30,000 rows" in m.warnings
    assert [n.name for n in m.tree[:2]] == ["f2", "f3"]                   # the first ones by id are kept


def test_nested_sketches_count_as_rows(tmp_path):
    p = keywords_part(tmp_path, 2 * sw.MAX_FEATURE_ROWS + 10, sketches=True)
    m = sw.load(p)
    assert count_rows(m.tree) == sw.MAX_FEATURE_ROWS + 1
    assert m.tree[0].children and m.tree[0].children[0].name == "Sketch3"


def test_small_feature_list_not_cut(tmp_path):
    m = sw.load(keywords_part(tmp_path, 100))
    assert count_rows(m.tree) == 100 and not [w for w in m.warnings if "cut" in w]
