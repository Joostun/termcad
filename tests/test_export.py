""".termcad export / load, its safety caps, `termcad export`, ConfirmNeeded across the sandbox, icons."""
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from termcad import cli, sandbox
from termcad.loaders import load, termcad_file as pf
from termcad.loaders import solidworks as sw
from termcad.types import LoadError, Node
from tests import swbuild as b
from tests.test_solidworks import BBOX, TRI, binary_stl, png_bytes, real_samples

T = "tests.test_export:"


def synthetic_asm(tmp_path):
    """Assembly with a neighbour STL (mesh), a box part, a sub-assembly, a hidden copy."""
    binary_stl(tmp_path / "bolt.stl", [TRI, [[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 0, 2], [2, 0, 2], [0, 2, 2]]])
    models = [{"id": "2", "name": "bolt", "bbox": BBOX}, {"id": "3", "name": "plate", "bbox": BBOX},
              {"id": "4", "name": "sub", "refs": [{"name": "bolt", "num": 7, "model": "2",
                                                   "transform": "0 1 0 0 -1 0 0 0 0 0 1 0 0 0 0.05 1"}]},
              {"id": "1", "name": "asm", "refs": [
                  {"name": "bolt", "num": 1, "model": "2", "transform": b.translate(0.1, 0, 0)},
                  {"name": "bolt", "num": 2, "model": "2", "transform": b.translate(0.2, 0, 0)},
                  {"name": "plate", "num": 1, "model": "3", "transform": b.translate(0, 0.3, 0)},
                  {"name": "plate", "num": 2, "model": "3", "hidden": True},
                  {"name": "sub", "num": 1, "model": "4", "transform": b.translate(0, 0, 0.4)}]}]
    tree = b.component_tree(models, "1")
    return b.write(tmp_path / "x.SLDASM", b.record("swXmlContents/COMPINSTANCETREE", tree),
                   b.record("PreviewPNG", png_bytes()))


def same_tree(a, c):
    return [pf.node_dict(n) for n in a] == [pf.node_dict(n) for n in c]


def test_direct_round_trip(tmp_path):
    src = synthetic_asm(tmp_path)
    m = load(src)
    out = tmp_path / "x.termcad"
    sw.export_target(src, str(out))
    bk = load(out)
    assert np.allclose(bk.tris, m.tris, atol=1e-4) and len(bk.tris) == len(m.tris) == 3 * 3 + 12
    assert same_tree(bk.tree, m.tree) and bk.warnings == m.warnings and bk.note == m.note
    d = json.loads(zipfile.ZipFile(out).read("termcad.json"))
    assert d["format"] == "termcad" and d["version"] == 1 and d["source"] == "direct"
    assert d["units"] == "mm" and d["up"] == "Z" and d["file"] == "x.SLDASM"
    assert [x["name"] for x in d["meshes"]] == ["bolt", "plate"] and len(d["instances"]) == 4
    assert "inputs" not in d


def test_part_export_keeps_preview_and_tree(tmp_path):
    kw = b.keywords(['<Feature id="2" Name="Front Plane" Type="Plane"/>',
                     '<Extrusion id="10" Name="Cut-Extrude1" DissectableChildren="9"/>',
                     '<Sketch id="9" Name="Sketch1"/>'])
    src = b.write(tmp_path / "p.SLDPRT", b.record("swXmlContents/KeyWords", kw), b.record("PreviewPNG", png_bytes()))
    m = load(src)
    sw.export_target(src, str(tmp_path / "p.termcad"))
    bk = load(tmp_path / "p.termcad")
    assert bk.tris is None and bk.image.shape == m.image.shape
    assert np.array_equal(np.isnan(bk.image), np.isnan(m.image))
    assert np.allclose(np.nan_to_num(bk.image), np.nan_to_num(m.image), atol=1 / 255)
    assert same_tree(bk.tree, m.tree) and m.tree[1].details["icon"] == "cut"


def test_budget_applies_and_ranges_follow(tmp_path):
    rng = np.random.default_rng(1)
    big = rng.random((4000, 3, 3))
    bd = pf.Bundle("a.SLDASM", meshes=[("big", big), ("small", np.array([TRI], float))],
                   instances=[(0, np.eye(4)), (1, np.eye(4)), (0, np.eye(4) + np.diag([0, 0, 0, 0]))],
                   tree=[Node("big-1", tris=(0, 4000)), Node("rest", tris=(4000, 8001))])
    pf.write(bd, tmp_path / "a.termcad")
    m = pf.to_model(pf.read(tmp_path / "a.termcad"), tmp_path / "a.termcad", budget=1000)
    assert len(m.tris) <= 1000
    n0, n1 = m.tree[0].tris, m.tree[1].tris
    assert n0[0] == 0 and n0[1] == n1[0] and n1[1] == len(m.tris)
    assert any("simplified" in w for w in m.warnings)


# ---------------------------------------------------------------- safety

def write_zip(path, entries: dict, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", compression) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def good_entries():
    bd = pf.Bundle("a.SLDASM", meshes=[("m", np.array([TRI], float))], instances=[(0, np.eye(4))],
                   tree=[Node("m-1", kind="component", tris=(0, 1))])
    return {"termcad.json": json.dumps(pf.manifest(bd)), "meshes/0.stl": pf.stl_bytes(np.array([TRI], float))}


def test_good_minimal_file(tmp_path):
    m = load(write_zip(tmp_path / "a.termcad", good_entries()))
    assert len(m.tris) == 1 and m.tree[0].tris == (0, 1)


@pytest.mark.parametrize("change, match", [
    (lambda e: e.update({"../evil.stl": b"x"}), "unsafe entry name"),
    (lambda e: e.update({"/abs.stl": b"x"}), "unsafe entry name"),
    (lambda e: e.update({"C:/x.stl": b"x"}), "unsafe entry name"),
    (lambda e: e.update({"termcad.json": b"{not json"}), "not valid JSON"),
    (lambda e: e.update({"termcad.json": b"[1, 2]"}), "not a termcad manifest"),
    (lambda e: e.update({"termcad.json": b'{"format": "termcad", "version": 99}'}), "newer termcad"),
    (lambda e: e.pop("meshes/0.stl"), "missing meshes/0.stl"),
    (lambda e: e.update({"meshes/0.stl": b"short"}), "not a binary STL"),
    (lambda e: e.pop("termcad.json"), "missing termcad.json"),
])
def test_bad_files_refused(tmp_path, change, match):
    e = good_entries()
    change(e)
    with pytest.raises(LoadError, match=match):
        load(write_zip(tmp_path / "a.termcad", e))


def manifest_with(**kw):
    d = json.loads(good_entries()["termcad.json"])
    d.update(kw)
    return json.dumps(d)


@pytest.mark.parametrize("kw, match", [
    ({"instances": [{"mesh": 5, "transform": list(np.eye(4).flat)}]}, "not in the file"),
    ({"instances": [{"mesh": 0, "transform": [1, 2]}]}, "16 numbers"),
    ({"instances": [{"mesh": 0, "transform": [float("nan")] * 16}]}, "not finite"),
    ({"meshes": [{"file": "meshes/../../x.stl"}]}, "missing"),
    ({"units": "inch"}, "units"),
])
def test_bad_manifest_values(tmp_path, kw, match):
    e = good_entries()
    e["termcad.json"] = manifest_with(**kw)
    with pytest.raises(LoadError, match=match):
        load(write_zip(tmp_path / "a.termcad", e))


def test_deep_tree_refused(tmp_path):
    node = {"name": "leaf"}
    for _ in range(pf.MAX_DEPTH + 5):
        node = {"name": "n", "children": [node]}
    e = good_entries()
    e["termcad.json"] = manifest_with(tree=[node])
    with pytest.raises(LoadError, match="nested"):
        load(write_zip(tmp_path / "a.termcad", e))
    e["termcad.json"] = "[" * 100_000 + "]" * 100_000      # json itself recursing
    with pytest.raises(LoadError):
        load(write_zip(tmp_path / "b.termcad", e))


def test_zip_bomb_refused_before_inflating(tmp_path, monkeypatch):
    e = good_entries()
    e["meshes/0.stl"] = b"\0" * (8 << 20)                 # 8 MB of zeros -> ~8 KB deflated
    p = write_zip(tmp_path / "a.termcad", e)
    assert p.stat().st_size < 1 << 16
    monkeypatch.setattr(pf, "MAX_ENTRY", 1 << 20)
    with pytest.raises(LoadError, match="over the limit"):
        load(p)
    monkeypatch.setattr(pf, "MAX_ENTRY", 64 << 20)
    monkeypatch.setattr(pf, "MAX_TOTAL", 4 << 20)
    with pytest.raises(LoadError, match="contents are over"):
        load(p)
    monkeypatch.setattr(pf, "MAX_TOTAL", 1 << 30)
    monkeypatch.setattr(pf, "MAX_RATIO", 100)            # zeros compress ~1000:1
    with pytest.raises(LoadError, match="compression ratio"):
        load(p)


def test_lying_declared_size_refused(tmp_path):
    e = good_entries()
    p = write_zip(tmp_path / "a.termcad", e, zipfile.ZIP_STORED)
    data = bytearray(p.read_bytes())
    # shrink the declared size of the mesh in the central directory: reading must not trust it
    with zipfile.ZipFile(p) as zf:
        info = zf.getinfo("meshes/0.stl")
    for at in [i for i in range(len(data) - 4) if data[i:i + 4] == b"PK\x01\x02"]:
        n = int.from_bytes(data[at + 28:at + 30], "little")
        if data[at + 46:at + 46 + n] == b"meshes/0.stl":
            data[at + 24:at + 28] = (info.file_size - 10).to_bytes(4, "little")
    p.write_bytes(bytes(data))
    with pytest.raises(LoadError):
        load(p)


def test_too_many_entries(tmp_path):
    e = good_entries()
    e.update({f"junk/{i}": b"" for i in range(pf.MAX_ENTRIES + 1)})
    with pytest.raises(LoadError, match="entries"):
        load(write_zip(tmp_path / "a.termcad", e))


def test_write_is_atomic(tmp_path, monkeypatch):
    out = tmp_path / "a.termcad"
    out.write_bytes(b"old")
    bd = pf.Bundle("a", meshes=[("m", np.array([TRI], float))], instances=[(0, np.eye(4))])
    monkeypatch.setattr(pf, "stl_bytes", lambda t: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        pf.write(bd, out)
    assert out.read_bytes() == b"old" and [p.name for p in tmp_path.iterdir()] == ["a.termcad"]


# ---------------------------------------------------------------- ConfirmNeeded through the sandbox

def confirm_target(path, convert_big=False):
    if not convert_big:
        raise sw.ConfirmNeeded("Arm.SLDASM has 340 components. Convert it through SolidWorks? "
                               "This can take a while.", 340)
    from termcad.types import Model
    return Model(Path(path), tris=np.zeros((1, 3, 3)), note="converted")


def test_confirm_needed_crosses_sandbox(tmp_path):
    p = tmp_path / "Arm.SLDASM"
    p.write_bytes(b"x")
    with pytest.raises(sw.ConfirmNeeded) as e:
        sandbox.load(p, _target=T + "confirm_target")
    assert e.value.count == 340 and "340 components" in str(e.value)
    assert sandbox.last_stats["outcome"] == "confirm"
    m = sandbox.load(p, _target=T + "confirm_target", convert_big=True)
    assert m.note == "converted"


def test_sandbox_passes_options_to_real_loader(tmp_path):
    src = synthetic_asm(tmp_path)
    m = sandbox.load(src, convert_big=True)                # accepted (and ignored off Windows)
    assert len(m.tris) == 21
    stl = tmp_path / "bolt.stl"
    assert len(sandbox.load(stl, convert_big=True).tris) == 3   # in-process small STL path too


# ---------------------------------------------------------------- CLI

def test_cli_export_and_print(tmp_path, capsys):
    src = synthetic_asm(tmp_path)
    assert cli.main(["export", str(src)]) == 0
    out = tmp_path / "x.termcad"
    assert out.is_file()
    said = capsys.readouterr().out
    assert "Wrote" in said and "no SolidWorks" in said
    assert cli.main(["export", str(src)]) == 1                       # exists
    assert "--force" in capsys.readouterr().err
    before = out.stat().st_mtime_ns
    assert cli.main(["export", str(src), "--force"]) == 0
    assert out.stat().st_mtime_ns >= before
    assert cli.main(["export", str(src), "-o", str(tmp_path / "other")]) == 0
    assert (tmp_path / "other.termcad").is_file()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    capsys.readouterr()
    assert cli.main([str(out), "--print", "--size", "40x12"]) == 0
    assert capsys.readouterr().out.strip()


def test_cli_export_refuses_bad_input(tmp_path, capsys):
    stl = tmp_path / "a.stl"
    binary_stl(stl, [TRI])
    assert cli.main(["export", str(stl)]) == 1
    assert cli.main(["export", str(tmp_path / "missing.sldasm")]) == 1


def test_cli_file_named_export_still_opens(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    binary_stl(tmp_path / "export.stl", [TRI])
    assert cli.main(["./export.stl", "--print", "--size", "20x8"]) == 0


def test_cli_export_failure_leaves_nothing(tmp_path, capsys):
    p = tmp_path / "bad.sldasm"
    p.write_bytes(b"garbage")
    assert cli.main(["export", str(p)]) == 1
    assert sorted(x.name for x in tmp_path.iterdir()) == ["bad.sldasm"]


# ---------------------------------------------------------------- icons and dimension text

@pytest.mark.parametrize("typ, name, kind, icon", [
    ("Extrusion", "Boss-Extrude1", "feature", "extrude"), ("Extrusion", "Cut-Extrude2", "feature", "cut"),
    ("Boss-Extrude", "Boss-Extrude1", "feature", "extrude"), ("Cut", "Cut-Extrude1", "feature", "cut"),
    ("ICE", "Cut-Extrude1", "feature", "cut"), ("CutThin", "x", "feature", "cut"), ("BossThin", "x", "feature", "extrude"),
    ("Fillet", "Fillet1", "feature", "fillet"), ("VarFillet", "x", "feature", "fillet"),
    ("Chamfer", "Chamfer1", "feature", "chamfer"), ("HoleWzd", "M6 Hole", "feature", "hole"),
    ("HoleWizard", "1/4-28 Tapped Hole1", "feature", "hole"), ("Hole Thread", "Hole Thread1", "feature", "hole"),
    ("CosmeticThread", "x", "feature", "hole"), ("LPattern", "x", "feature", "pattern"),
    ("CirPattern", "x", "feature", "pattern"), ("MirrorSolid", "x", "feature", "pattern"),
    ("TablePattern", "x", "feature", "pattern"), ("ProfileFeature", "Sketch1", "sketch", "sketch"),
    ("3DProfileFeature", "3DSketch1", "feature", "sketch"), ("Plane", "Front Plane", "feature", "other"),
    ("Origin", "Origin", "feature", "other"), ("MultiBoss-Extrude", "MultiBoss-Extrude1", "feature", "extrude"),
    ("SweepCut", "x", "feature", "cut"),
])
def test_icon_category(typ, name, kind, icon):
    assert sw.icon_category(typ, name, kind) == icon
    assert icon in sw.ICONS


@pytest.mark.parametrize("raw, shown", [
    ("<MOD-DIAM>0.74", "⌀0.74"), ("R0.2", "R0.2"), ("45.00°", "45.00°"), (" 5 ", "5"),
    ("<MOD-PLMI>0.1", "±0.1"), ("<MOD-WEIRD>3", "WEIRD 3"),
])
def test_dimension_tokens(raw, shown):
    assert sw.dim_text(raw) == shown


def test_keywords_dimension_tokens_and_icons(tmp_path):
    kw = b.keywords(['<Extrusion id="10" Name="Cut-Extrude1" DissectableChildren="9"/>',
                     '<Sketch id="9" Name="Sketch2"><Dimension Name="D1">&lt;MOD-DIAM&gt;0.74</Dimension></Sketch>',
                     '<Feature id="11" Name="Lights and Cameras" Type="Lights and Cameras"/>',
                     '<Feature id="12" Name="Fillet2" Type="Fillet"><Dimension Name="D1">R0.2</Dimension></Feature>'])
    p = b.write(tmp_path / "p.sldprt", b.record("swXmlContents/KeyWords", kw), b.record("PreviewPNG", png_bytes()))
    m = sw.load(p)
    assert [(n.name, n.details["icon"]) for n in m.tree] == [("Cut-Extrude1", "cut"), ("Fillet2", "fillet")]
    assert m.tree[0].children[0].details == {"icon": "sketch", "id": "9", "order": "approximate (by internal id)",
                                             "dimensions": "D1 = ⌀0.74"}
    assert m.tree[1].details["dimensions"] == "D1 = R0.2"


# ---------------------------------------------------------------- real samples

ASSEMBLIES = [p for p in real_samples() if p.suffix.lower() == ".sldasm"]


@pytest.mark.skipif(not ASSEMBLIES, reason="samples/ has no assemblies")
@pytest.mark.parametrize("path", ASSEMBLIES, ids=lambda p: p.name)
def test_real_samples_export_and_reload(path, tmp_path):
    out = tmp_path / (path.stem + ".termcad")
    before = path.stat().st_mtime_ns
    assert cli.main(["export", str(path), "-o", str(out)]) == 0
    assert path.stat().st_mtime_ns == before and not path.with_suffix(".termcad").exists()
    m, bk = load(path), load(out)
    if m.tris is not None:
        assert np.allclose(bk.tris, m.tris, atol=1e-3)
    else:
        assert bk.image is not None
    assert same_tree(bk.tree, m.tree) and bk.warnings == m.warnings


# ---------------------------------------------------------------- saved display meshes (termcad.loaders.swtess)

import struct  # noqa: E402

CUBE_FACES = [  # each face as a 4-vertex triangle strip, unit cube, metres scaled by `size`
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1)],
    [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1)], [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)],
    [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1)], [(1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]]


def display_lists(size=0.01, faces=CUBE_FACES, offset=(0, 0, 0)) -> bytes:
    """Contents/DisplayLists payload: per face, int32 strip lengths, float32 xyz positions, normals."""
    out = b"\x00" * 16
    for f in faces:
        pos = (np.array(f, np.float32) + offset) * size
        nrm = np.tile(np.array([0, 0, 1], np.float32), (len(f), 1))
        out += struct.pack("<4i", 4, 8, 2, 1) + struct.pack("<i", len(f))
        out += struct.pack("<4i", 12, 100, 2, len(f)) + pos.astype("<f4").tobytes()
        out += struct.pack("<4i", 12, 100, 2, len(f)) + nrm.astype("<f4").tobytes()
    return out


def part_with_mesh(path, **kw):
    kwd = b.keywords(['<Feature id="2" Name="Front Plane" Type="Plane"/>'])
    return b.write(path, b.record("swXmlContents/KeyWords", kwd), b.record("Contents/DisplayLists", display_lists(**kw)),
                   b.record("PreviewPNG", png_bytes()))


def test_part_display_mesh(tmp_path):
    m = sw.load(part_with_mesh(tmp_path / "cube.SLDPRT", size=0.02))
    assert m.tris.shape == (12, 3, 3) and m.note == sw.DISPLAY_NOTE and not m.warnings
    v = m.tris.reshape(-1, 3)
    assert np.allclose(v.min(0), [0, -20, 0]) and np.allclose(v.max(0), [20, 0, 20])   # Y-up turned to Z-up
    assert [n.name for n in m.tree] == ["Front Plane"]


def test_part_open_display_mesh_warns(tmp_path):
    m = sw.load(part_with_mesh(tmp_path / "sheet.SLDPRT", faces=CUBE_FACES[:1]))
    assert len(m.tris) == 2 and m.warnings == ["Display mesh is not closed (4 open edges)"]


def test_display_decoder_failure_falls_back(tmp_path, monkeypatch):
    from termcad.loaders import swtess
    p = part_with_mesh(tmp_path / "cube.SLDPRT")
    monkeypatch.setattr(swtess, "decode", lambda blob: (_ for _ in ()).throw(ValueError("bad strips")))
    m = sw.load(p)
    assert m.image is not None and m.warnings == ["Display mesh could not be read (ValueError: bad strips)"]


def asm_of_sldprt(tmp_path, with_stl=False):
    files = [{"id": "9", "type": "PART", "path": "C:\\\\work\\\\Cube.SLDPRT"},
             {"id": "8", "type": "PART", "path": "C:\\\\work\\\\Other.SLDPRT"}]
    part_with_mesh(tmp_path / "cube.sldprt", size=0.02)                   # beside the assembly, name case differs
    if with_stl:
        binary_stl(tmp_path / "cube.stl", [TRI])
    models = [{"id": "2", "name": "Cube", "bbox": "0 0 0 0.02 0.02 0.02", "file": "9"},
              {"id": "3", "name": "Other", "bbox": BBOX, "file": "8"},
              {"id": "1", "name": "asm", "refs": [
                  {"name": "Cube", "num": 1, "model": "2", "transform": b.translate(0.1, 0, 0)},
                  {"name": "Cube", "num": 2, "model": "2"},
                  {"name": "Other", "num": 1, "model": "3"}]}]
    tree = b.component_tree(models, "1", files)
    return b.write(tmp_path / "a.SLDASM", b.record("swXmlContents/COMPINSTANCETREE", tree))


def test_assembly_uses_neighbour_part_display_mesh(tmp_path):
    src = asm_of_sldprt(tmp_path)
    m = sw._load(src)
    cube, other = m.tree
    assert cube.count == 2 and not cube.approx and "display mesh saved in cube.sldprt" in cube.details["geometry"]
    assert other.approx and len(m.tris) == 12 * 2 + 12
    assert np.allclose(m.tris[:12].reshape(-1, 3).min(0), [100, 0, 0])
    assert np.allclose(m.tris[:12].reshape(-1, 3).max(0), [120, 20, 20])
    out = tmp_path / "a.termcad"
    sw.export_target(src, str(out))
    d = json.loads(zipfile.ZipFile(out).read("termcad.json"))
    assert [x.get("from") for x in d["meshes"]] == ["cube.sldprt", "box from bounding box"]
    assert np.allclose(load(out).tris, sw.load(src).tris, atol=1e-4)


def test_neighbour_stl_beats_part_display_mesh(tmp_path):
    m = sw.load(asm_of_sldprt(tmp_path, with_stl=True))
    assert "cube.stl" in m.tree[0].details["geometry"] and len(m.tris) == 2 + 12


def test_virtual_part_name_does_not_match_sldprt(tmp_path):
    part_with_mesh(tmp_path / "Part1.SLDPRT")
    models = [{"id": "2", "name": "Part1^asm", "bbox": BBOX},
              {"id": "1", "name": "asm", "refs": [{"name": "Part1^asm", "model": "2"}]}]
    p = b.write(tmp_path / "a.sldasm", b.record("swXmlContents/COMPINSTANCETREE", b.component_tree(models, "1")))
    assert sw.load(p).tree[0].approx


REAL_PARTS = [p for p in real_samples() if p.suffix.lower() == ".sldprt"]


@pytest.mark.skipif(not REAL_PARTS, reason="samples/ has no parts")
@pytest.mark.parametrize("path", REAL_PARTS, ids=lambda p: p.name)
def test_real_parts_export_display_mesh(path, tmp_path):
    out = tmp_path / (path.stem + ".termcad")
    assert cli.main(["export", str(path), "-o", str(out)]) == 0
    m, bk = load(path), load(out)
    assert len(m.tris) and np.allclose(bk.tris, m.tris, atol=1e-3) and same_tree(bk.tree, m.tree)
