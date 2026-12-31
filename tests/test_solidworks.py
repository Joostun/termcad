import io
import struct
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from partty.loaders import solidworks as sw
from partty.types import LoadError

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


# ---------------------------------------------------------------- helpers

def png_bytes(mode="RGB"):
    """40x30 white (or transparent) picture with a 20x10 gradient block and one background hole."""
    bg = (255, 255, 255, 0) if mode == "RGBA" else (255, 255, 255)
    im = Image.new(mode, (40, 30), bg)
    for x in range(5, 25):
        for y in range(10, 20):
            g = 40 + 6 * (x - 5)
            im.putpixel((x, y), (g, g, g, 255)[:len(mode)])
    im.putpixel((15, 15), bg)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def record(payload, name=b"Preview", extra=b"xx"):
    header = sw.RECORD_SIG + b"\x00" * 16 + struct.pack("<HH", len(name), len(extra))
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    return header + name + extra + comp.compress(payload) + comp.flush()


def fake_new_format(tmp_path, png):
    junk = bytes(range(256)) * 4
    false_match = sw.RECORD_SIG + b"\x00" * 16 + struct.pack("<HH", 3, 0) + b"abc" + b"\xff" * 64
    plain_record = record(b"not a picture at all " * 20, name=b"Contents")
    p = tmp_path / "part.sldprt"
    p.write_bytes(junk + false_match + junk + plain_record + record(b"hdr" + png) + junk)
    return p


def binary_stl(path, tris):
    tris = np.asarray(tris, dtype="<f4")
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(b"\0" * 12 + t.tobytes() + b"\0\0")


TRI = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


# ---------------------------------------------------------------- thumbnail route

def check_image(img):
    assert img.shape == (10, 20)                       # cropped to the block
    assert np.isnan(img[5, 10])                        # the background hole
    assert np.isnan(img).sum() == 1
    assert np.nanmin(img) == 0 and np.nanmax(img) == 1  # contrast stretched
    assert np.nanmean(img[:, :3]) < np.nanmean(img[:, -3:])


def test_new_format_preview(tmp_path):
    m = sw.load(fake_new_format(tmp_path, png_bytes()))
    assert m.tris is None
    check_image(m.image)
    assert "can't rotate" in m.note and "STL or 3MF" in m.note


def test_transparent_background():
    img = sw._decode(png_bytes("RGBA"))
    check_image(img)


def test_bare_dib_with_length_prefix_decodes():
    im = Image.new("RGB", (40, 30), "white")
    im.paste((50, 50, 50), (5, 10, 25, 20))
    buf = io.BytesIO()
    im.save(buf, "BMP")
    dib = buf.getvalue()[14:]                          # drop BITMAPFILEHEADER, as in the OLE 'Preview' stream
    img = sw._decode(sw._with_bmp_header(dib))
    assert img.shape == (10, 20)


@pytest.mark.parametrize("data", [
    b"",
    b"garbage" * 1000,
    b"\xd0\xcf\x11\xe0" + b"\x00" * 600,              # OLE magic, broken body
    b"junk" + sw.RECORD_SIG + b"\x00" * 10,           # truncated record header
    b"junk" + record(b"no picture here"),
    b"junk" + record(b"\x89PNG\r\n\x1a\n" + b"broken"),  # PNG signature but undecodable
    b"junk" + record(png_bytes())[:-40],              # truncated deflate stream
])
def test_bad_files_raise_load_error(tmp_path, data):
    p = tmp_path / "part.sldprt"
    p.write_bytes(data)
    with pytest.raises(LoadError, match="Export STL or 3MF"):
        sw.load(p)


def test_uniform_picture_has_no_preview():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, "PNG")
    assert sw._decode(buf.getvalue()) is None


def real_samples():
    return sorted(p for p in SAMPLES.rglob("*") if p.suffix.lower() in (".sldprt", ".sldasm")) \
        if SAMPLES.is_dir() else []


@pytest.mark.skipif(not real_samples(), reason="samples/ has no SolidWorks files")
@pytest.mark.parametrize("path", real_samples(), ids=lambda p: p.name)
def test_real_samples(path):
    m = sw.load(path)
    assert m.tree                                       # every sample has a readable tree
    if m.image is not None:                             # parts, and assemblies with nothing to draw
        assert m.image.ndim == 2 and min(m.image.shape) > 20
        assert 0 < np.isnan(m.image).mean() < 1
    else:
        assert path.suffix.lower() == ".sldasm"
        assert len(m.tris) % 12 == 0 and all(n.kind == "component" for n in m.tree)
        assert "Components are approximate boxes from their bounding boxes" in m.warnings
    if path.suffix.lower() == ".sldprt":
        assert all(n.kind in ("feature", "sketch") for n in m.tree)
        assert m.tree[0].name in ("Front Plane", "Front")


def sample(name):
    hits = [p for p in real_samples() if p.name == name]
    if not hits:
        pytest.skip(f"{name} not in samples/")
    return hits[0]


def test_real_translation_matches_assembly_bbox():
    m = sw._load(sample("transform-translation.SLDASM"))
    lo, hi = m.tris.reshape(-1, 3).min(0), m.tris.reshape(-1, 3).max(0)
    # part box 0..89.86 x 0..50.09 x 0..10 mm moved by (75, -50, -100) mm
    assert np.allclose(lo, [75, -50, -100], atol=1e-6)
    assert np.allclose(hi, [164.8628, 0.0899, -90], atol=1e-3)


def test_real_rotation_is_row_vector():
    m = sw._load(sample("transform-rotation.SLDASM"))
    lo, hi = m.tris.reshape(-1, 3).min(0), m.tris.reshape(-1, 3).max(0)
    # the assembly's own recorded bbox (which also holds a sketch) shares these faces with the part
    assert np.isclose(lo[0], -67.5634, atol=1e-3) and np.isclose(lo[2], -35.3141, atol=1e-3)
    assert np.isclose(hi[1], 79.8637, atol=1e-3) and np.isclose(hi[2], 61.9227, atol=1e-3)


def test_real_arm_subassemblies_and_suppressed():
    m = sw.load(sample("Arm.SLDASM"))
    names = [(n.name, n.count) for n in m.tree]
    assert names == [("Arm_base-1", 1), ("Arm_link-1", 1), ("Arm_link", 2)]
    link1 = m.tree[1]
    sup = [c for c in link1.children if c.suppressed]
    assert sup and sup[0].count == 2 and sup[0].hidden and sup[0].tris is None
    assert link1.tris == (12, 60) and link1.approx
    assert len(m.tris) == 12 * (1 + 4 + 6 + 6)          # suppressed braces not drawn


def test_real_part_feature_tree():
    m = sw.load(sample("template.SLDPRT"))
    names = [n.name for n in m.tree]
    assert names[:5] == ["Front Plane", "Top Plane", "Right Plane", "Origin", "Base"]
    assert "Annotations" not in names and "Solid Bodies" not in names and "Lights, Cameras and Scene" not in names
    boss2 = m.tree[names.index("Boss-Extrude2")]
    assert [c.name for c in boss2.children] == ["Sketch3"]
    assert "Fillet1" in names and m.tree[names.index("Chamfer1")].details["dimensions"] == "D2 = 45.00°, D1 = 10.00"
    assert all("approximate" in n.details["order"] for n in m.tree)


# ---------------------------------------------------------------- reading the file directly

from tests import swbuild as b   # noqa: E402

BBOX = "0 0 0 0.01 0.02 0.03"


def asm(tmp_path, models, top="1", name="asm.sldasm", files=None, extra=()):
    tree = b.component_tree(models, top, files)
    return b.write(tmp_path / name, b.record("swXmlContents/COMPINSTANCETREE", tree),
                   b.record("PreviewPNG", png_bytes()), *extra)


@pytest.mark.parametrize("r", range(8))
def test_names_decode_at_any_rotation(r):
    assert sw.swfile.decode_name(b.rot(b"swXmlContents/KeyWords", r)) == "swXmlContents/KeyWords"


def test_assembly_boxes_with_transform(tmp_path):
    rot90z = "0 1 0 0 -1 0 0 0 0 0 1 0 0.1 0 0 1"        # row-vector: x -> y, y -> -x, then +100 mm x
    p = asm(tmp_path, [{"id": "2", "name": "Part1^asm", "bbox": BBOX},
                       {"id": "1", "name": "asm", "refs": [{"name": "Part1^asm", "model": "2", "transform": rot90z}]}])
    m = sw._load(p)
    lo, hi = m.tris.reshape(-1, 3).min(0), m.tris.reshape(-1, 3).max(0)
    assert np.allclose(lo, [80, 0, 0]) and np.allclose(hi, [100, 10, 30])
    n = m.tree[0]
    assert n.name == "Part1^asm-1" and n.approx and n.tris == (0, 12) and n.kind == "component"
    assert n.details["bbox mm"] == "0 0 0 .. 10 20 30" and n.details["position mm"] == "100 0 0"
    assert m.image is None and "approximate" in m.note


def test_neighbour_mesh_replaces_box(tmp_path):
    binary_stl(tmp_path / "PART1.stl", [TRI, [[0, 0, 1], [1, 0, 1], [0, 1, 1]]])
    p = asm(tmp_path, [{"id": "2", "name": "Part1^asm", "bbox": BBOX},
                       {"id": "1", "name": "asm", "refs": [{"name": "Part1^asm", "model": "2",
                                                           "transform": b.translate(0, 0, 0.5)}]}])
    m = sw._load(p)
    assert m.tris.shape == (2, 3, 3) and np.isclose(m.tris[:, :, 2].min(), 500)
    assert not m.tree[0].approx and "PART1.stl" in m.tree[0].details["geometry"]
    assert "Components are approximate boxes from their bounding boxes" not in m.warnings


def test_neighbour_by_recorded_file_name(tmp_path):
    binary_stl(tmp_path / "bracket.STL", [TRI])
    files = [{"id": "9", "type": "PART", "path": "C:\\work\\Bracket.SLDPRT"}]
    p = asm(tmp_path, [{"id": "2", "name": "renamed", "bbox": BBOX, "file": "9"},
                       {"id": "1", "name": "asm", "refs": [{"name": "renamed", "model": "2"}]}], files=files)
    m = sw.load(p)
    assert len(m.tris) == 1 and m.tree[0].details["file"] == "Bracket.SLDPRT"


def test_suppressed_hidden_listed_not_drawn_and_grouped(tmp_path):
    refs = [{"name": "bolt", "num": i, "model": "2", "transform": b.translate(i * 0.05, 0, 0)} for i in (1, 2, 3)]
    refs += [{"name": "bolt", "num": 4, "model": "2", "suppressed": True},
             {"name": "nut", "num": 1, "model": "3", "hidden": True}]
    p = asm(tmp_path, [{"id": "2", "name": "bolt", "bbox": BBOX}, {"id": "3", "name": "nut", "bbox": BBOX},
                       {"id": "1", "name": "asm", "refs": refs}])
    m = sw.load(p)
    assert [(n.name, n.count, n.suppressed, n.hidden) for n in m.tree] == \
        [("bolt", 3, False, False), ("bolt-4", 1, True, False), ("nut-1", 1, False, True)]
    assert m.tree[0].tris == (0, 36) and m.tree[1].tris is None and m.tree[2].tris is None
    assert len(m.tris) == 36 and "bolt-1, bolt-2, bolt-3" == m.tree[0].details["copies"]
    assert m.tree[2].details["not drawn"] == "hidden"


def test_subassembly_transforms_compose(tmp_path):
    p = asm(tmp_path, [{"id": "3", "name": "leaf", "bbox": BBOX},
                       {"id": "2", "name": "sub", "refs": [{"name": "leaf", "model": "3", "transform": b.translate(0, 1, 0)}]},
                       {"id": "1", "name": "asm", "refs": [{"name": "sub", "model": "2", "transform": b.translate(1, 0, 0)}]}])
    m = sw._load(p)
    assert np.allclose(m.tris.reshape(-1, 3).min(0), [1000, 1000, 0])
    assert m.tree[0].type == "assembly" and m.tree[0].children[0].tris == (0, 12)


def test_stale_record_copy_skipped(tmp_path):
    good = b.component_tree([{"id": "2", "name": "p", "bbox": BBOX},
                             {"id": "1", "name": "a", "refs": [{"name": "p", "model": "2"}]}], "1")
    stale = b.record("swXmlContents/COMPINSTANCETREE", good, body=b"\xff" * 40)
    p = b.write(tmp_path / "a.sldasm", b.record("swXmlContents/COMPINSTANCETREE", good), stale)
    m = sw.load(p)
    assert len(m.tris) == 12 and m.warnings == ["Components are approximate boxes from their bounding boxes"]


def test_assembly_without_tree_uses_preview(tmp_path):
    p = b.write(tmp_path / "a.sldasm", b.record("PreviewPNG", png_bytes()))
    m = sw.load(p)
    assert m.image is not None and m.tree[0].name == "Component tree needs SolidWorks"


def test_part_keywords_tree(tmp_path):
    kw = b.keywords(['<Feature id="1" Name="Annotations" Type="Annotations"/>',
                     '<Feature id="2" Name="Front Plane" Type="Plane"/>',
                     '<Extrusion id="10" Name="Boss-Extrude1" DissectableChildren="9"><Dimension Name="D1">5</Dimension></Extrusion>',
                     '<Sketch id="9" Name="Sketch1" Dissectable="true"/>',
                     '<Feature id="100" Name="Fillet1" Type="Fillet"/>',
                     '<Feature id="-1" Name="" Type="Sheet-Metal Master"/>',
                     '<Feature id="20" Name="Material &lt;x&gt;" Type="SOLIDWORKS Materials"/>',
                     '<Reference id="5" Name="x-1" Type="x-"/>',
                     '<Sketch id="5" Name="Origin" Type="Origin"/>'])
    p = b.write(tmp_path / "p.sldprt", b.record("swXmlContents/KeyWords", kw), b.record("PreviewPNG", png_bytes()))
    m = sw.load(p)
    assert [(n.name, n.kind, n.type) for n in m.tree] == [
        ("Front Plane", "feature", "Plane"), ("Origin", "feature", "Origin"),
        ("Boss-Extrude1", "feature", "Extrusion"), ("Fillet1", "feature", "Fillet")]   # numeric id order
    assert [(c.name, c.kind) for c in m.tree[2].children] == [("Sketch1", "sketch")]
    assert m.tree[2].details["dimensions"] == "D1 = 5" and not any(n.suppressed for n in m.tree)
    assert m.image is not None


def test_part_without_keywords(tmp_path):
    p = b.write(tmp_path / "p.sldprt", b.record("PreviewPNG", png_bytes()))
    m = sw.load(p)
    assert [n.name for n in m.tree] == ["Feature list needs SolidWorks"] and m.tree[0].kind == "folder"


def test_never_writes_next_to_the_file(tmp_path):
    p = asm(tmp_path, [{"id": "2", "name": "p", "bbox": BBOX},
                       {"id": "1", "name": "a", "refs": [{"name": "p", "model": "2"}]}])
    before = {q: (q.stat().st_mtime_ns, q.read_bytes()) for q in tmp_path.iterdir()}
    sw.load(p)
    assert {q: (q.stat().st_mtime_ns, q.read_bytes()) for q in tmp_path.iterdir()} == before


# ---------------------------------------------------------------- COM route helpers

def test_cache_key_changes_with_file(tmp_path):
    p = tmp_path / "a.sldprt"
    p.write_bytes(b"one")
    k1 = sw.cache_key(p)
    assert k1 == sw.cache_key(tmp_path / "." / "a.sldprt")
    p.write_bytes(b"three")
    assert sw.cache_key(p) != k1


def test_cache_dir_xdg(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert sw.cache_dir() == tmp_path / "partty"


def test_merge_stls(tmp_path):
    binary_stl(tmp_path / "a.stl", [TRI])
    binary_stl(tmp_path / "b.STL", [TRI, TRI])
    (tmp_path / "notes.txt").write_text("ignored")
    tris = sw.merge_stls(tmp_path)
    assert tris.shape == (3, 3, 3) and tris.dtype == np.float64


def test_merge_stls_empty_folder(tmp_path):
    with pytest.raises(RuntimeError):
        sw.merge_stls(tmp_path)


# ---------------------------------------------------------------- COM route with a fake SolidWorks

class FakeDoc:
    def __init__(self, app, title):
        self.app, self.title = app, title
        self.Extension = self

    def GetTitle(self):
        return self.title

    def SaveAs(self, out, version, options, export_data, errors, warnings):
        self.app.calls.append(("SaveAs", options, dict(self.app.prefs)))
        stem = Path(out).with_suffix("")
        binary_stl(f"{stem}-1.stl", [TRI])             # one STL per component, like an assembly
        binary_stl(f"{stem}-2.stl", [TRI])
        return True


class FakeSW:
    def __init__(self, already_open=False):
        self.prefs = {sw.SW_STL_BINARY: False, sw.SW_STL_SHOW_INFO: True, sw.SW_STL_ONE_FILE: False,
                      sw.SW_STL_UNITS: 3}
        self.calls = []
        self.doc = FakeDoc(self, "part.sldprt")
        self.already_open = already_open
        self.Visible = True

    def GetOpenDocumentByName(self, name):
        return self.doc if self.already_open else None

    def OpenDoc6(self, name, kind, options, config, errors, warnings):
        self.calls.append(("OpenDoc6", kind, options))
        return self.doc

    def CloseDoc(self, title):
        self.calls.append(("CloseDoc", title))

    def ExitApp(self):
        self.calls.append(("ExitApp",))

    def GetUserPreferenceToggle(self, k):
        return self.prefs[k]

    def SetUserPreferenceToggle(self, k, v):
        self.prefs[k] = v

    GetUserPreferenceIntegerValue = GetUserPreferenceToggle
    SetUserPreferenceIntegerValue = SetUserPreferenceToggle


@pytest.fixture
def fake_com(monkeypatch, tmp_path):
    state = types.SimpleNamespace(running=None, created=[])

    def get_active(progid):
        if state.running is None:
            raise OSError("Operation unavailable")
        return state.running

    def dispatch_ex(progid):
        state.created.append(FakeSW())
        return state.created[-1]

    client = types.ModuleType("win32com.client")
    client.GetActiveObject, client.DispatchEx = get_active, dispatch_ex
    client.VARIANT = lambda vt, value: types.SimpleNamespace(vt=vt, value=value)
    win32com = types.ModuleType("win32com")
    win32com.client = client
    pythoncom = types.ModuleType("pythoncom")
    pythoncom.CoInitialize = pythoncom.CoUninitialize = lambda: None
    pythoncom.VT_BYREF, pythoncom.VT_I4, pythoncom.VT_DISPATCH = 0x4000, 3, 9
    monkeypatch.setitem(sys.modules, "win32com", win32com)
    monkeypatch.setitem(sys.modules, "win32com.client", client)
    monkeypatch.setitem(sys.modules, "pythoncom", pythoncom)
    monkeypatch.setattr(sw, "cache_dir", lambda: tmp_path / "cache")
    src = tmp_path / "part.sldprt"
    src.write_bytes(b"not really solidworks")
    state.src = src
    return state


def test_com_new_instance_is_hidden_closed_and_exited(fake_com):
    tris = sw._load_3d(fake_com.src)
    assert tris.shape == (2, 3, 3)                     # both component STLs merged
    app = fake_com.created[0]
    assert app.Visible is False
    names = [c[0] for c in app.calls]
    assert names == ["OpenDoc6", "SaveAs", "CloseDoc", "ExitApp"]
    assert app.calls[0][1:] == (sw.SW_DOC_PART, sw.SW_OPEN_SILENT | sw.SW_OPEN_READONLY)
    _, options, prefs_during = app.calls[1]
    assert options == sw.SW_SAVEAS_SILENT | sw.SW_SAVEAS_COPY
    assert prefs_during[sw.SW_STL_BINARY] is True and prefs_during[sw.SW_STL_UNITS] == sw.SW_MM
    assert app.prefs == FakeSW().prefs                 # restored


def test_com_reuses_running_instance_and_open_doc(fake_com):
    fake_com.running = FakeSW(already_open=True)
    sw._load_3d(fake_com.src)
    assert not fake_com.created
    assert [c[0] for c in fake_com.running.calls] == ["SaveAs"]   # no open, close or exit
    assert fake_com.running.prefs == FakeSW().prefs


def test_com_restores_prefs_and_closes_on_failure(fake_com):
    fake_com.running = FakeSW()
    fake_com.running.doc.SaveAs = lambda *a: False
    with pytest.raises(RuntimeError, match="STL export failed"):
        sw._load_3d(fake_com.src)
    assert [c[0] for c in fake_com.running.calls] == ["OpenDoc6", "CloseDoc"]
    assert fake_com.running.prefs == FakeSW().prefs


def test_com_cache_hit_skips_com(fake_com):
    first = sw._load_3d(fake_com.src)
    fake_com.created.clear()
    sys.modules["win32com.client"].DispatchEx = None   # any COM use would now fail
    assert np.array_equal(sw._load_3d(fake_com.src), first)


def test_windows_falls_back_to_preview_with_reason(fake_com, monkeypatch, tmp_path):
    p = fake_new_format(tmp_path, png_bytes())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sw, "_export_stl", lambda src, out: (_ for _ in ()).throw(RuntimeError("no licence")))
    m = sw.load(p)
    assert m.image is not None and "no licence" in m.note


def test_huge_preview_canvas_is_shrunk(tmp_path):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (6000, 6000), 255).save(buf, "PNG")  # compresses to a few KB
    p = tmp_path / "bomb.sldprt"
    p.write_bytes(record(buf.getvalue()))
    with pytest.raises(LoadError):                      # all background: no preview, but no 4 GB array either
        sw.load(p)


def test_load_turns_solidworks_y_up_into_z_up(tmp_path):
    """SolidWorks' up (+Y) becomes partty's up (+Z); its toward-viewer (+Z) becomes partty's -Y."""
    p = sample("transform-translation.SLDASM")
    raw, turned = sw._load(p).tris, sw.load(p).tris
    assert np.allclose(turned[..., 0], raw[..., 0])
    assert np.allclose(turned[..., 1], -raw[..., 2])
    assert np.allclose(turned[..., 2], raw[..., 1])
