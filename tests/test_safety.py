"""Safety: caps on SolidWorks containers, assembly budget, and the sandboxed loader."""
import threading
import time
import tracemalloc
import zlib

import numpy as np
import psutil
import pytest

from termcad import assembly, sandbox
from termcad.loaders import load, swfile
from termcad.loaders import solidworks as sw
from termcad.types import LoadError
from tests import swbuild as b
from tests.test_solidworks import binary_stl, png_bytes

CUBE_BBOX = "0 0 0 0.01 0.01 0.01"      # 10 mm cube, in metres


def preview():
    return b.record("PreviewPNG", png_bytes())


def asm_file(tmp_path, models, top="1", name="asm.sldasm", extra=()):
    tree = b.component_tree(models, top)
    return b.write(tmp_path / name, b.record("swXmlContents/COMPINSTANCETREE", tree), preview(), *extra)


def one_part_asm(tmp_path, copies, part_name="bolt", bbox=CUBE_BBOX, spacing=0.02):
    side = int(np.ceil(np.sqrt(copies)))
    refs = [{"name": part_name, "num": i + 1, "model": "2",
             "transform": b.translate((i % side) * spacing, (i // side) * spacing, 0)} for i in range(copies)]
    return asm_file(tmp_path, [{"id": "2", "name": part_name, "bbox": bbox},
                               {"id": "1", "name": "asm", "refs": refs}])


# ---------------------------------------------------------------- damaged files

def test_truncated_record_falls_back_to_preview(tmp_path):
    rec = b.record("swXmlContents/COMPINSTANCETREE", b.component_tree(
        [{"id": "2", "name": "p", "bbox": CUBE_BBOX}, {"id": "1", "name": "a", "refs": [{"name": "p", "model": "2"}]}],
        "1"))
    p = tmp_path / "a.sldasm"
    p.write_bytes(preview() + rec[:-30])           # body cut short: declared size runs past the end
    m = sw.load(p)
    assert m.image is not None and m.tree[0].name == sw.NEEDS_SW_COMPONENTS
    assert any("truncated" in w for w in m.warnings)


def test_bad_deflate(tmp_path):
    p = b.write(tmp_path / "a.sldasm", b.record("swXmlContents/COMPINSTANCETREE", b"x" * 100,
                                                 body=b"\xff" * 80), preview())
    m = sw.load(p)
    assert m.image is not None and any("damaged" in w for w in m.warnings)


def test_garbage_xml(tmp_path):
    p = b.write(tmp_path / "a.sldprt", b.record("swXmlContents/KeyWords", b"<Keywords><Feature id=\"1\""),
                preview())
    m = sw.load(p)
    assert m.tree[0].name == sw.NEEDS_SW_FEATURES
    assert any("could not be read" in w for w in m.warnings)


def test_bad_numbers(tmp_path):
    refs = [{"name": "p", "num": 1, "model": "2", "transform": "1 0 zero"},
            {"name": "p", "num": 2, "model": "2", "transform": "1 0 0 0 0 1 0 0 0 0 1 0 nan 0 0 1"},
            {"name": "p", "num": 3, "model": "2"},
            {"name": "q", "num": 1, "model": "3"}]
    p = asm_file(tmp_path, [{"id": "2", "name": "p", "bbox": CUBE_BBOX},
                            {"id": "3", "name": "q", "bbox": "0 0 0 1e99 1 1"},
                            {"id": "1", "name": "a", "refs": refs}])
    m = sw.load(p)
    assert m.tris.shape == (12, 3, 3)               # only p-3 has a usable transform and box
    bad = [n for n in m.tree if n.details.get("not drawn") == "position unreadable"]
    assert bad and bad[0].count == 2
    assert any("no bounding box" in w for w in m.warnings)


def test_doctype_and_entities_refused():
    bomb = (b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            b'<Keywords>&lol2;</Keywords>')
    with pytest.raises(swfile.XmlRefused):
        swfile.parse_xml(bomb)
    with pytest.raises(swfile.XmlRefused):
        swfile.parse_xml(b'<?xml version="1.0"?><!DOCTYPE x SYSTEM "file:///etc/passwd"><x/>')


def test_xml_depth_cap():
    deep = b"<a>" * (swfile.MAX_XML_DEPTH + 1) + b"</a>" * (swfile.MAX_XML_DEPTH + 1)
    with pytest.raises(swfile.XmlRefused, match="nested"):
        swfile.parse_xml(deep)


def test_record_count_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(swfile, "MAX_RECORDS", 10)
    p = b.write(tmp_path / "a.sldprt", *[b.record(f"Contents/R{i}", b"x") for i in range(11)])
    with pytest.raises(LoadError, match="more than 10 records"):
        sw.load(p)


def test_file_size_cap(tmp_path, monkeypatch):
    p = tmp_path / "a.sldprt"
    p.write_bytes(b"x" * 2000)
    monkeypatch.setattr(swfile, "MAX_FILE_BYTES", 1000)
    with pytest.raises(LoadError, match="over the"):
        sw.load(p)


def test_router_file_size_cap(tmp_path, monkeypatch):
    import termcad.loaders as loaders
    p = tmp_path / "a.stl"
    p.write_bytes(b"x" * 2000)
    monkeypatch.setattr(loaders, "MAX_FILE_BYTES", 1000)
    with pytest.raises(LoadError, match="over the"):
        load(p)


# ---------------------------------------------------------------- size claims and bombs

def test_huge_declared_size_refused_before_inflating(tmp_path, monkeypatch):
    tree = b.component_tree([{"id": "1", "name": "a", "refs": []}], "1")
    rec = b.record("swXmlContents/COMPINSTANCETREE", tree, unp=0xFFFF_FFFF)   # claims 4 GB
    p = b.write(tmp_path / "a.sldasm", rec, preview())
    calls = []
    real = zlib.decompressobj
    monkeypatch.setattr(swfile.zlib, "decompressobj", lambda *a: calls.append(a) or real(*a))
    tracemalloc.start()
    m = sw.load(p)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(calls) == 1                          # only the preview was inflated, not the 4 GB claim
    assert any("declares 4.0 GB" in w for w in m.warnings)
    assert peak < 50 * 2 ** 20


def test_decompression_bomb_capped(tmp_path):
    payload = b"<" + b" " * (200 * 2 ** 20)         # 200 MB of spaces deflates to ~200 KB
    rec = b.record("swXmlContents/KeyWords", payload, unp=1000)   # lies: says 1000 bytes
    p = b.write(tmp_path / "a.sldprt", rec, preview())
    tracemalloc.start()
    m = sw.load(p)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert any("past its declared size" in w for w in m.warnings)
    assert m.tree[0].name == sw.NEEDS_SW_FEATURES
    assert peak < 20 * 2 ** 20


def test_impossible_ratio_refused():
    f = swfile.SwFile(b.record("Contents/X", b"a" * 10, unp=50_000_000))
    assert list(f.stream("Contents/X")) == []
    assert "ratio" in str(f._problems[0])


def test_total_inflate_cap(monkeypatch):
    monkeypatch.setattr(swfile, "MAX_TOTAL_BYTES", 1500)
    data = b.container(*[b.record("Contents/X", b"a" * 1000) for _ in range(2)])
    f = swfile.SwFile(data)
    got = list(f.stream("Contents/X"))
    assert len(got) == 1 and "in total" in str(f._problems[0])


# ---------------------------------------------------------------- assembly structure

def test_circular_assembly(tmp_path):
    p = asm_file(tmp_path, [{"id": "1", "name": "A", "refs": [{"name": "B", "model": "2"}]},
                            {"id": "2", "name": "B", "refs": [{"name": "A", "model": "1"}]}])
    with pytest.raises(LoadError, match="circular reference: A → B → A"):
        sw.load(p)


def test_self_reference(tmp_path):
    p = asm_file(tmp_path, [{"id": "1", "name": "A", "refs": [{"name": "A", "model": "1"}]}])
    with pytest.raises(LoadError, match="circular reference: A → A"):
        sw.load(p)


def test_depth_cap(tmp_path):
    n = assembly.MAX_DEPTH + 3
    models = [{"id": str(i), "name": f"L{i}", "refs": [{"name": f"L{i + 1}", "model": str(i + 1)}]}
              for i in range(1, n)] + [{"id": str(n), "name": "leaf", "bbox": CUBE_BBOX}]
    with pytest.raises(LoadError, match="nested more than"):
        sw.load(asm_file(tmp_path, models))


def test_component_cap_stops_exponential_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, "MAX_COMPONENTS", 500)
    # 8 levels x 10 copies each = 10^8 leaf copies if expanded
    models = [{"id": str(i), "name": f"L{i}", "refs": [{"name": f"L{i + 1}", "num": k, "model": str(i + 1)}
                                                      for k in range(10)]} for i in range(1, 9)]
    models.append({"id": "9", "name": "leaf", "bbox": CUBE_BBOX})
    t = time.perf_counter()
    m = sw.load(asm_file(tmp_path, models))
    assert time.perf_counter() - t < 5
    assert any("more than 500 components" in w for w in m.warnings)
    assert len(m.tris) <= assembly.TOTAL_TRIS


def test_neighbour_lookup_cannot_recurse(tmp_path, monkeypatch):
    p = tmp_path / "x.stl"
    binary_stl(p, [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    monkeypatch.setattr(assembly, "_LOADING", [p.resolve()])
    with pytest.raises(LoadError, match="circular reference"):
        assembly._load_mesh(p)


# ---------------------------------------------------------------- 5,000 copies of one part

def grid_stl(path, n):
    """n-ish triangles of a bumpy 10 mm plate."""
    k = int(np.sqrt(n / 2)) + 1
    x, y = np.meshgrid(np.linspace(0, 10, k), np.linspace(0, 10, k))
    z = np.sin(x) * np.cos(y)
    v = np.stack([x, y, z], -1)
    a, b_, c, d = v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]
    tris = np.concatenate([np.stack([a, b_, c], 2).reshape(-1, 3, 3), np.stack([a, c, d], 2).reshape(-1, 3, 3)])
    binary_stl(path, tris)
    return len(tris)


@pytest.mark.parametrize("copies", [5000, 200])
def test_many_copies_loaded_once(tmp_path, monkeypatch, copies):
    grid_stl(tmp_path / "BOLT.STL", 20_000)
    p = one_part_asm(tmp_path, copies)
    loads = []
    real = assembly._load_mesh
    monkeypatch.setattr(assembly, "_load_mesh", lambda f: loads.append(f) or real(f))
    tracemalloc.start()
    m = sw.load(p)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(m.tris) <= assembly.TOTAL_TRIS
    assert m.tree[0].count == copies and m.tree[0].tris == (0, len(m.tris))
    assert peak < 120 * 2 ** 20
    if copies == 5000:     # 150k / 5000 = 30 triangles a copy: not worth a mesh, boxes, said so
        assert loads == []
        assert m.tree[0].approx and len(m.tris) == 12 * 5000
        assert "1 small part (5,000 copies) drawn as boxes (over 150k triangle budget)" in m.warnings
    else:                  # one load, simplified once, shared by all copies
        assert len(loads) == 1
        assert not m.tree[0].approx and len(m.tris) > 12 * copies
        assert "BOLT.STL" in m.tree[0].details["geometry"]


def test_boxes_over_budget_drop_smallest(tmp_path):
    copies = assembly.TOTAL_TRIS // 12 + 100
    refs = [{"name": "p", "num": i, "model": "2", "transform": b.translate(i * 0.02, 0, 0)} for i in range(copies)]
    refs.append({"name": "big", "num": 1, "model": "3"})
    p = asm_file(tmp_path, [{"id": "2", "name": "p", "bbox": CUBE_BBOX},
                            {"id": "3", "name": "big", "bbox": "0 0 0 1 1 1"},
                            {"id": "1", "name": "a", "refs": refs}])
    m = sw.load(p)
    assert len(m.tris) <= assembly.TOTAL_TRIS
    big = [n for n in m.tree if n.name == "big-1"][0]
    assert big.tris is not None                       # the biggest survives
    assert any("smallest components not drawn" in w for w in m.warnings)


def test_budget_split_and_small_parts_as_boxes(tmp_path):
    grid_stl(tmp_path / "plate.stl", 200_000)
    grid_stl(tmp_path / "tiny.stl", 5_000)
    refs = [{"name": "plate", "num": 1, "model": "2"}] + \
           [{"name": "tiny", "num": i, "model": "3", "transform": b.translate(0.001 * i, 0, 0)} for i in range(1, 2001)]
    p = asm_file(tmp_path, [{"id": "2", "name": "plate", "bbox": "0 0 -0.001 0.5 0.5 0.001"},
                            {"id": "3", "name": "tiny", "bbox": "0 0 0 0.0001 0.0001 0.0001"},
                            {"id": "1", "name": "a", "refs": refs}])
    m = sw.load(p)
    assert len(m.tris) <= assembly.TOTAL_TRIS
    plate, tiny = m.tree
    assert not plate.approx and plate.tris[1] - plate.tris[0] > 50_000
    assert tiny.approx and tiny.count == 2000
    assert any("1 small part (2,000 copies) drawn as boxes" in w for w in m.warnings)


# ---------------------------------------------------------------- sandbox

T = "tests.sandbox_targets:"


def _no_children():
    """Live descendants other than multiprocessing's own resource tracker."""
    out = []
    for c in psutil.Process().children(recursive=True):
        try:
            if c.status() != psutil.STATUS_ZOMBIE and "resource_tracker" not in " ".join(c.cmdline()):
                out.append(c)
        except psutil.Error:
            pass
    return out


def test_sandbox_memory_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(LoadError, match=r"Stopped: loading used more than 200 MB of memory \(limit 200 MB\)\."):
        sandbox.load_isolated(tmp_path / "x.sldprt", mem_limit=200 * 2 ** 20, _target=T + "hog")
    assert sandbox.last_stats["outcome"] == "memory"
    assert not _no_children()
    assert not list(tmp_path.glob("termcad-load-*"))


def test_sandbox_memory_limit_counts_grandchildren(tmp_path):
    with pytest.raises(LoadError, match="Stopped: loading used more than"):
        sandbox.load_isolated(tmp_path / "x.sldprt", mem_limit=300 * 2 ** 20, timeout=30,
                              _target=T + "spawn_grandchild_hog")
    time.sleep(0.2)
    assert not _no_children()


def test_sandbox_timeout(tmp_path):
    t = time.perf_counter()
    with pytest.raises(LoadError, match=r"Stopped: loading took longer than 1 s\."):
        sandbox.load_isolated(tmp_path / "x.sldprt", timeout=1.0, _target=T + "sleep", stop_grace=1.0)
    assert time.perf_counter() - t < 5        # 1 s, then 1 s to stop when asked (SolidWorks), then killed


def test_sandbox_cancel(tmp_path):
    ev = threading.Event()
    threading.Timer(0.5, ev.set).start()
    t = time.perf_counter()
    with pytest.raises(LoadError, match=r"^Load cancelled\.$"):
        sandbox.load_isolated(tmp_path / "x.sldprt", cancel=ev, _target=T + "sleep", stop_grace=0.5)
    assert time.perf_counter() - t < 3
    deadline = time.monotonic() + 5          # a SolidWorks child is asked to stop, killed 0.5 s later
    while _no_children() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _no_children()


def test_sandbox_crash(tmp_path):
    with pytest.raises(LoadError, match=r"The loader crashed \(exit code 3\)\."):
        sandbox.load_isolated(tmp_path / "x.sldprt", _target=T + "crash")


def test_sandbox_errors_pass_through(tmp_path):
    with pytest.raises(LoadError, match="^part.sldprt: file is damaged.$"):
        sandbox.load_isolated(tmp_path / "x.sldprt", _target=T + "refuse")
    with pytest.raises(LoadError, match="ZeroDivisionError"):
        sandbox.load_isolated(tmp_path / "x.sldprt", _target=T + "boom")


def test_sandbox_big_result_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.tempfile, "tempdir", str(tmp_path))
    t = time.perf_counter()
    m = sandbox.load_isolated(tmp_path / "x.sldprt", _target=T + "big")
    dt = time.perf_counter() - t
    assert m.tris.size >= 10_000_000 and m.tris[1, 2, 2] == 17
    assert m.tree[0].children[0].name == "b" and m.warnings == ["w"]
    assert dt < 10
    assert not list(tmp_path.glob("termcad-load-*"))


def test_sandbox_real_loader(tmp_path):
    p = one_part_asm(tmp_path, 3)
    m = sandbox.load_isolated(p)
    assert m.tris.shape == (36, 3, 3) and m.tree[0].count == 3
    m2 = sandbox.load(p)                     # SolidWorks always goes through the child
    assert sandbox.last_stats["outcome"] == "ok" and len(m2.tris) == 36
    with pytest.raises(LoadError, match="no such file"):
        sandbox.load_isolated(tmp_path / "missing.sldprt")


def test_small_stl_loads_in_process(tmp_path):
    p = tmp_path / "t.stl"
    binary_stl(p, [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
    sandbox.last_stats.clear()
    assert len(sandbox.load(p).tris) == 1
    assert sandbox.last_stats == {}
