import io
import struct
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from termcad.loaders import solidworks as sw
from termcad.types import LoadError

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
    if m.image is not None:                             # assemblies with nothing to draw
        assert path.suffix.lower() == ".sldasm"
        assert m.image.ndim == 2 and min(m.image.shape) > 20
        assert 0 < np.isnan(m.image).mean() < 1
    elif path.suffix.lower() == ".sldasm":
        assert len(m.tris) % 12 == 0 and all(n.kind == "component" for n in m.tree)
        assert "Components are approximate boxes from their bounding boxes" in m.warnings
    else:                                               # parts: the display mesh saved in the file
        assert len(m.tris) > 0 and m.note == sw.DISPLAY_NOTE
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
    assert sw.cache_dir() == tmp_path / "termcad"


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

def com_matrix(tx=0.0, ty=0.0, tz=0.0, rot=None):
    """Transform2.ArrayData: 9 rotation, 3 translation (metres), scale, 3 unused."""
    r = np.eye(3) if rot is None else np.asarray(rot, float)
    return list(r.reshape(9)) + [tx, ty, tz, 1.0, 0.0, 0.0, 0.0]


class FakeFeature:
    def __init__(self, name, typ, suppressed=False, subs=(), broken=False):
        self.Name, self.typ, self.suppressed, self.subs, self.broken = name, typ, suppressed, list(subs), broken
        self.next = self.next_sub = None
        for a, b2 in zip(self.subs, self.subs[1:]):
            a.next_sub = b2

    def GetTypeName2(self):
        if self.broken:
            raise OSError("COM call failed")
        return self.typ

    def IsSuppressed2(self, opts, names):
        assert opts == sw.SW_THIS_CONFIGURATION
        return (self.suppressed,)

    def GetNextFeature(self):
        return self.next

    def GetFirstSubFeature(self):
        return self.subs[0] if self.subs else None

    def GetNextSubFeature(self):
        return self.next_sub


def chain(feats):
    for a, b2 in zip(feats, feats[1:]):
        a.next = b2
    return feats


class FakeComp:
    def __init__(self, name, path, m=None, suppressed=False, visible=True, children=(), resolved=True, config="Default"):
        self.Name2, self.path, self.suppressed = name, str(path), suppressed
        self.Visible = 1 if visible else 0
        self.Transform2 = types.SimpleNamespace(ArrayData=tuple(m or com_matrix()))
        self.children, self.resolved, self.ReferencedConfiguration = list(children), resolved, config
        self.app = None

    def IsSuppressed(self):
        return self.suppressed

    def GetPathName(self):
        return self.path

    def GetChildren(self):
        return tuple(self.children)

    def GetModelDoc2(self):
        return self.app.docs[self.path] if self.resolved and not self.suppressed else None


class FakeDoc:
    def __init__(self, app, path, tris=None, features=(), comps=()):
        self.app, self.path = app, str(path)
        self.title = Path(path).name
        self.tris = [TRI] if tris is None else tris
        self.features, self.comps = chain(list(features)), list(comps)
        self.Extension = self
        self.ConfigurationManager = types.SimpleNamespace(ActiveConfiguration=types.SimpleNamespace(Name="Default"))

    def GetTitle(self):
        return self.title

    def SaveAs(self, out, version, options, export_data, errors, warnings):
        self.app.calls.append(("SaveAs", self.title, options, dict(self.app.prefs), str(out)))
        if self.app.fail_export:
            return False
        binary_stl(out, self.tris)
        return True

    def Save(self, *a):
        self.app.calls.append(("Save", self.title))

    Save3 = Save

    def FirstFeature(self):
        if self.app.fail_features:
            raise OSError("feature walk failed")
        return self.features[0] if self.features else None

    def GetComponents(self, top_only):
        if top_only:
            return tuple(self.comps)
        out, todo = [], list(self.comps)
        while todo:
            c = todo.pop()
            out.append(c)
            todo += c.children
        return tuple(out)

    def GetComponentCount(self, top_only):
        return len(self.GetComponents(top_only))


class FakeSW:
    def __init__(self, already_open=()):
        self.prefs = {sw.SW_STL_BINARY: False, sw.SW_STL_SHOW_INFO: True, sw.SW_STL_ONE_FILE: False,
                      sw.SW_STL_DONT_TRANSLATE: False, sw.SW_STL_UNITS: 3}
        self.calls, self.docs = [], {}
        self.already_open = {str(Path(p).resolve()) for p in already_open}
        self.Visible = True
        self.fail_export = self.fail_features = False

    def add(self, path, **kw):
        path = Path(path).resolve()
        self.docs[str(path)] = FakeDoc(self, path, **kw)
        for c in self._all(kw.get("comps", ())):
            c.app = self
        return self.docs[str(path)]

    def _all(self, comps):
        for c in comps:
            yield c
            yield from self._all(c.children)

    def GetOpenDocumentByName(self, name):
        return self.docs.get(name) if name in self.already_open else None

    def OpenDoc6(self, name, kind, options, config, errors, warnings):
        self.calls.append(("OpenDoc6", Path(name).name, kind, options))
        return self.docs.get(name)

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

    def names(self):
        return [c[0] for c in self.calls]


def check_never_saved(app, cache):
    """No Save of any document; every SaveAs is a silent Copy to an .stl inside the cache folder."""
    assert not [c for c in app.calls if c[0] in ("Save", "Save3")]
    for c in app.calls:
        if c[0] == "SaveAs":
            assert c[2] == sw.SW_SAVEAS_SILENT | sw.SW_SAVEAS_COPY
            assert Path(c[4]).suffix == ".stl" and Path(c[4]).resolve().is_relative_to(cache.resolve())


@pytest.fixture
def fake_com(monkeypatch, tmp_path):
    state = types.SimpleNamespace(running=None, created=[], app=FakeSW(), cache=tmp_path / "cache")

    def get_active(progid):
        if state.running is None:
            raise OSError("Operation unavailable")
        return state.running

    def dispatch_ex(progid):
        state.created.append(state.app)
        return state.app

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
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sw, "_solidworks_installed", lambda: True)
    src = tmp_path / "part.sldprt"
    src.write_bytes(b"not really solidworks")
    state.src = src
    return state


def part_features():
    return [FakeFeature("Comments", "CommentsFolder"), FakeFeature("Annotations", "DetailCabinet"),
            FakeFeature("Solid Bodies", "SolidBodyFolder", subs=[FakeFeature("Body1", "Body")]),
            FakeFeature("Lights, Cameras and Scene", "EnvFolder"), FakeFeature("Front Plane", "RefPlane"),
            FakeFeature("Origin", "OriginProfileFeature"),
            FakeFeature("Sketch1", "ProfileFeature"),
            FakeFeature("Boss-Extrude1", "Extrusion", subs=[FakeFeature("Sketch1", "ProfileFeature")]),
            FakeFeature("Sketch2", "ProfileFeature"),
            FakeFeature("Cut-Extrude1", "Cut", suppressed=True, subs=[FakeFeature("Sketch2", "ProfileFeature")]),
            FakeFeature("Fillet1", "Fillet"), FakeFeature("Chamfer1", "Chamfer"),
            FakeFeature("M6 Hole1", "HoleWzd", subs=[FakeFeature("Sketch4", "ProfileFeature"),
                                                     FakeFeature("Sketch5", "3DProfileFeature")]),
            FakeFeature("LPattern1", "LPattern"), FakeFeature("Mirror1", "MirrorSolid"),
            FakeFeature("My folder", "FtrFolder")]


def test_com_part_feature_tree(fake_com):
    fake_com.app.add(fake_com.src, features=part_features(), tris=[TRI, [[0, 0, 1], [1, 0, 1], [0, 1, 1]]])
    m = sw.load(fake_com.src)
    rows = [(n.name, n.kind, n.type, n.suppressed, n.details["icon"]) for n in m.tree]
    assert rows == [
        ("Front Plane", "feature", "RefPlane", False, "other"),
        ("Origin", "feature", "OriginProfileFeature", False, "other"),
        ("Boss-Extrude1", "feature", "Extrusion", False, "extrude"),
        ("Cut-Extrude1", "feature", "Cut", True, "cut"),
        ("Fillet1", "feature", "Fillet", False, "fillet"),
        ("Chamfer1", "feature", "Chamfer", False, "chamfer"),
        ("M6 Hole1", "feature", "HoleWzd", False, "hole"),
        ("LPattern1", "feature", "LPattern", False, "pattern"),
        ("Mirror1", "feature", "MirrorSolid", False, "pattern"),
        ("My folder", "folder", "FtrFolder", False, "other")]
    assert [(c.name, c.kind, c.details["icon"]) for c in m.tree[2].children] == [("Sketch1", "sketch", "sketch")]
    assert [c.name for c in m.tree[6].children] == ["Sketch4", "Sketch5"]
    assert m.tree[3].details["suppressed"] == "yes"
    assert m.tris.shape == (2, 3, 3) and np.isclose(m.tris[1, :, 1], -1).all()   # SolidWorks +Z -> termcad -Y
    assert "SolidWorks" in m.note and not m.warnings


def test_com_new_instance_is_hidden_closed_and_exited(fake_com):
    app = fake_com.app
    app.add(fake_com.src, features=part_features())
    sw.load(fake_com.src)
    assert app.Visible is False
    assert app.names() == ["OpenDoc6", "SaveAs", "CloseDoc", "ExitApp"]
    assert app.calls[0][2:] == (sw.SW_DOC_PART, sw.SW_OPEN_SILENT | sw.SW_OPEN_READONLY)
    prefs_during = app.calls[1][3]
    assert prefs_during[sw.SW_STL_BINARY] is True and prefs_during[sw.SW_STL_UNITS] == sw.SW_MM
    assert prefs_during[sw.SW_STL_DONT_TRANSLATE] is True
    assert app.prefs == FakeSW().prefs                 # restored
    check_never_saved(app, fake_com.cache)


def test_com_reuses_running_instance_and_open_doc(fake_com):
    fake_com.running = FakeSW(already_open=[fake_com.src])
    fake_com.running.add(fake_com.src, features=part_features())
    sw.load(fake_com.src)
    assert not fake_com.created
    assert fake_com.running.names() == ["SaveAs"]      # no open, close or exit: the user's document is only read
    assert fake_com.running.prefs == FakeSW().prefs
    check_never_saved(fake_com.running, fake_com.cache)


def test_com_export_failure_closes_restores_and_falls_back(fake_com, tmp_path):
    kw = b.keywords(['<Feature id="2" Name="Front Plane" Type="Plane"/>'])
    p = b.write(tmp_path / "real.sldprt", b.record("swXmlContents/KeyWords", kw), b.record("PreviewPNG", png_bytes()))
    fake_com.running = FakeSW()
    fake_com.running.add(p, features=part_features())
    fake_com.running.fail_export = True
    m = sw.load(p)
    assert fake_com.running.names() == ["OpenDoc6", "SaveAs", "CloseDoc"]
    assert fake_com.running.prefs == FakeSW().prefs
    assert m.image is not None and [n.name for n in m.tree] == ["Front Plane"]
    assert m.warnings[0].startswith("SolidWorks export failed: STL export failed") and "STL export failed" in m.note


def test_com_unavailable_falls_back_with_warning(fake_com, tmp_path):
    p = fake_new_format(tmp_path, png_bytes())
    sys.modules["win32com.client"].DispatchEx = lambda progid: (_ for _ in ()).throw(OSError("no licence"))
    m = sw.load(p)
    assert m.image is not None and "no licence" in m.note and "no licence" in m.warnings[0]


def test_com_feature_walk_failure_uses_file_list(fake_com, tmp_path):
    kw = b.keywords(['<Feature id="2" Name="Front Plane" Type="Plane"/>'])
    p = b.write(tmp_path / "real.sldprt", b.record("swXmlContents/KeyWords", kw))
    fake_com.app.add(p, features=part_features())
    fake_com.app.fail_features = True
    m = sw.load(p)
    assert len(m.tris) == 1 and [n.name for n in m.tree] == ["Front Plane"]
    assert "Could not read the feature tree through SolidWorks" in m.warnings[0]


def test_com_cache_hit_skips_com(fake_com):
    fake_com.app.add(fake_com.src, features=part_features())
    first = sw.load(fake_com.src)
    sys.modules["win32com.client"].DispatchEx = None   # any COM use would now fail
    again = sw.load(fake_com.src)
    assert np.array_equal(again.tris, first.tris.astype(np.float32).astype(np.float64))
    assert [n.name for n in again.tree] == [n.name for n in first.tree] and not again.warnings
    fake_com.src.write_bytes(b"changed")               # a changed file is converted again
    with pytest.raises(LoadError):
        sw.load(fake_com.src)


def fake_assembly(app, tmp_path, n_bolts=2):
    """asm: bolt-1..n (resolved), nut-1 hidden, sub-1 (bolt-9 inside, bracket-1 suppressed), plate-1 lightweight."""
    paths = {k: tmp_path / f"{k}.SLDPRT" for k in ("bolt", "nut", "bracket", "plate")}
    for k, pth in paths.items():
        pth.write_bytes(b"part")
        app.add(pth, tris=[TRI] * {"bolt": 2, "nut": 3, "bracket": 4, "plate": 5}[k])
    sub_path = tmp_path / "sub.SLDASM"
    sub_path.write_bytes(b"asm")
    bolts = [FakeComp(f"bolt-{i + 1}", paths["bolt"], com_matrix(0.1 * i)) for i in range(n_bolts)]
    rot = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    sub = FakeComp("sub-1", sub_path, com_matrix(0, 0.5, 0), children=[
        FakeComp("sub-1/bolt-9", paths["bolt"], com_matrix(0, 0.5, 0.2, rot)),
        FakeComp("sub-1/bracket-1", paths["bracket"], suppressed=True)])
    comps = bolts + [FakeComp("nut-1", paths["nut"], visible=False), sub,
                     FakeComp("plate-1", paths["plate"], com_matrix(0, 0, -0.1), resolved=False)]
    src = tmp_path / "top.SLDASM"
    src.write_bytes(b"not really solidworks")
    app.add(src, comps=comps)
    return src


def test_com_assembly_tree_and_meshes(fake_com, tmp_path):
    app = fake_com.app
    src = fake_assembly(app, tmp_path)
    m = sw._load(src)                                  # SolidWorks coordinates
    rows = [(n.name, n.count, n.type, n.suppressed, n.hidden, n.tris) for n in m.tree]
    assert rows == [("bolt", 2, "part", False, False, (0, 4)), ("nut-1", 1, "part", False, True, None),
                    ("sub-1", 1, "assembly", False, False, (4, 6)), ("plate-1", 1, "part", False, False, (6, 11))]
    sub = m.tree[2]
    assert [(c.name, c.suppressed, c.tris) for c in sub.children] == [("bolt-9", False, (4, 6)), ("bracket-1", True, None)]
    assert np.allclose(m.tris[2:4].reshape(-1, 3).min(0), [100, 0, 0])            # bolt-2 at x = 100 mm
    v = m.tris[4:6].reshape(-1, 3)                     # bolt-9: TRI rotated 90 deg about z (row-vector), at (0, 500, 200)
    assert np.allclose(v.min(0), [-1, 500, 200]) and np.allclose(v.max(0), [0, 501, 200])
    assert np.allclose(m.tris[6:].reshape(-1, 3)[:, 2], -100)
    # each needed part exported once; lightweight plate opened from its file and closed; nothing saved
    saved = [c[1] for c in app.calls if c[0] == "SaveAs"]
    assert sorted(saved) == ["bolt.SLDPRT", "nut.SLDPRT", "plate.SLDPRT"]
    assert ("OpenDoc6", "plate.SLDPRT", sw.SW_DOC_PART, sw.SW_OPEN_SILENT | sw.SW_OPEN_READONLY) in app.calls
    assert app.names()[-3:] == ["CloseDoc", "CloseDoc", "ExitApp"]
    assert {c[1] for c in app.calls if c[0] == "CloseDoc"} == {"plate.SLDPRT", "top.SLDASM"}
    check_never_saved(app, fake_com.cache)
    assert "SolidWorks" in m.note and not m.warnings


def test_com_big_assembly_asks_first(fake_com, tmp_path):
    app = fake_com.app
    src = fake_assembly(app, tmp_path, n_bolts=sw.BIG_ASSEMBLY)
    with pytest.raises(sw.ConfirmNeeded) as e:
        sw.load(src)
    assert e.value.count == sw.BIG_ASSEMBLY + 5 and isinstance(e.value, LoadError)
    assert str(e.value) == f"top.SLDASM has {sw.BIG_ASSEMBLY + 5} components. Convert it through SolidWorks? " \
                           "This can take a while."
    assert app.names() == ["OpenDoc6", "CloseDoc", "ExitApp"]       # nothing exported, closed, exited
    m = sw.load(src, convert_big=True)
    assert m.tree[0].count == sw.BIG_ASSEMBLY
    from termcad.loaders import load as dispatch
    assert len(dispatch(src, convert_big=True).tris) == len(m.tris)   # the dispatcher passes it through (cached)


def test_com_small_assembly_does_not_ask(fake_com, tmp_path):
    src = fake_assembly(fake_com.app, tmp_path, n_bolts=sw.BIG_ASSEMBLY - 5)
    assert len(sw.load(src).tree) == 4


def test_confirm_needed_pickles():
    import pickle
    e = pickle.loads(pickle.dumps(sw.ConfirmNeeded("x has 3 components", 3)))
    assert isinstance(e, sw.ConfirmNeeded) and e.count == 3 and str(e) == "x has 3 components"


def test_com_component_failure_falls_back_to_file(fake_com, tmp_path):
    good = b.component_tree([{"id": "2", "name": "p", "bbox": BBOX},
                             {"id": "1", "name": "a", "refs": [{"name": "p", "model": "2"}]}], "1")
    p = b.write(tmp_path / "a.sldasm", b.record("swXmlContents/COMPINSTANCETREE", good))
    doc = fake_com.app.add(p, comps=[])
    doc.GetComponents = lambda top: (_ for _ in ()).throw(OSError("GetComponents failed"))
    m = sw.load(p)
    assert len(m.tris) == 12 and m.tree[0].name == "p-1"
    assert "GetComponents failed" in m.warnings[0]
    assert fake_com.app.names() == ["OpenDoc6", "CloseDoc", "ExitApp"]


def test_com_export_round_trip(fake_com, tmp_path):
    from termcad.loaders import termcad_file as pf
    src = fake_assembly(fake_com.app, tmp_path)
    m = sw.load(src)
    out = tmp_path / "top.termcad"
    sw.export_target(src, str(out))
    back = pf.load(out)
    assert np.allclose(back.tris, m.tris, atol=1e-4)
    assert [pf.node_dict(n) for n in back.tree] == [pf.node_dict(n) for n in m.tree]
    assert back.warnings == m.warnings
    assert pf.read(out).source == "solidworks" and not pf.read(out).inputs   # no local paths in an export


def test_huge_preview_canvas_is_shrunk(tmp_path):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (6000, 6000), 255).save(buf, "PNG")  # compresses to a few KB
    p = tmp_path / "bomb.sldprt"
    p.write_bytes(record(buf.getvalue()))
    with pytest.raises(LoadError):                      # all background: no preview, but no 4 GB array either
        sw.load(p)


def test_load_turns_solidworks_y_up_into_z_up(tmp_path):
    """SolidWorks' up (+Y) becomes termcad's up (+Z); its toward-viewer (+Z) becomes termcad's -Y."""
    p = sample("transform-translation.SLDASM")
    raw, turned = sw._load(p).tris, sw.load(p).tris
    assert np.allclose(turned[..., 0], raw[..., 0])
    assert np.allclose(turned[..., 1], -raw[..., 2])
    assert np.allclose(turned[..., 2], raw[..., 1])


def test_windows_without_solidworks_reads_the_file_quietly(tmp_path, monkeypatch):
    # Seen on GitHub's Windows runners (pywin32 installed, no SolidWorks): every SolidWorks file came with
    # "SolidWorks export failed: com_error: (-2147221005, 'Invalid class string')". Not having SolidWorks is
    # normal: the file's own data is shown, with no warning, and SolidWorks is never asked for.
    from tests.test_export import part_with_mesh
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sw, "_solidworks_installed", lambda: False)
    monkeypatch.setattr(sw, "_com_bundle", lambda *a: pytest.fail("SolidWorks must not be asked for"))
    m = sw.load(part_with_mesh(tmp_path / "cube.SLDPRT", size=0.02))
    assert m.tris.shape == (12, 3, 3) and m.note == sw.DISPLAY_NOTE and not m.warnings


def test_solidworks_installed_reads_the_registry(monkeypatch):
    import types as t
    calls = []

    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def open_key(root, sub):
        calls.append(sub)
        if sub != "SldWorks.Application\\CLSID":
            raise OSError("not found")
        return Key()
    winreg = t.SimpleNamespace(HKEY_CLASSES_ROOT=0, OpenKey=open_key)
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    assert sw._solidworks_installed() is True
    winreg.OpenKey = lambda root, sub: (_ for _ in ()).throw(OSError("not found"))
    assert sw._solidworks_installed() is False
    monkeypatch.setitem(sys.modules, "winreg", None)          # not Windows: no winreg at all
    assert sw._solidworks_installed() is False
