import struct
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from termcad.loaders import stl, threemf
from termcad.types import LoadError

TRI = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                [[0, 0, 1], [1, 0, 1], [0, 1, 1]]], dtype=np.float64)


def write_binary_stl(p: Path, tris, header=b"termcad test", count=None, extra=b""):
    tris = np.asarray(tris, dtype="<f4")
    body = b"".join(struct.pack("<3f", 0, 0, 1) + t.tobytes() + b"\0\0" for t in tris)
    p.write_bytes(header.ljust(80, b" ") + struct.pack("<I", len(tris) if count is None else count) + body + extra)
    return p


def ascii_stl(tris):
    out = ["solid test"]
    for t in tris:
        out += ["  facet normal 0 0 1", "    outer loop"]
        out += [f"      vertex {x:e} {y:e} {z:e}" for x, y, z in t]
        out += ["    endloop", "  endfacet"]
    return "\n".join(out + ["endsolid test"]) + "\n"


# ---------------------------------------------------------------- STL

def test_binary_stl(tmp_path):
    m = stl.load(write_binary_stl(tmp_path / "a.stl", TRI))
    assert m.tris.shape == (2, 3, 3) and m.tris.dtype == np.float64
    np.testing.assert_allclose(m.tris, TRI)
    assert m.image is None


def test_binary_stl_header_starting_with_solid(tmp_path):
    m = stl.load(write_binary_stl(tmp_path / "a.stl", TRI, header=b"solid facet vertex lies"))
    np.testing.assert_allclose(m.tris, TRI)


def test_binary_stl_zero_padding_accepted(tmp_path):
    m = stl.load(write_binary_stl(tmp_path / "a.stl", TRI, extra=b"\0" * 10))
    assert len(m.tris) == 2


def test_binary_stl_drops_nonfinite(tmp_path):
    bad = TRI.copy()
    bad[1, 0, 0] = np.nan
    m = stl.load(write_binary_stl(tmp_path / "a.stl", bad))
    assert len(m.tris) == 1


def test_ascii_stl(tmp_path):
    p = tmp_path / "a.stl"
    p.write_text(ascii_stl(TRI * 2.5))
    np.testing.assert_allclose(stl.load(p).tris, TRI * 2.5)


def test_ascii_stl_uppercase(tmp_path):
    p = tmp_path / "a.stl"
    p.write_text(ascii_stl(TRI).upper())
    assert len(stl.load(p).tris) == 2


def test_stl_truncated_binary(tmp_path):
    p = write_binary_stl(tmp_path / "t.stl", TRI, count=10)
    with pytest.raises(LoadError, match=r"truncated \(expected 10 triangles, found 2\)"):
        stl.load(p)


def test_stl_truncated_binary_solid_header(tmp_path):
    p = write_binary_stl(tmp_path / "t.stl", TRI, header=b"solid thing", count=10)
    with pytest.raises(LoadError, match="truncated"):
        stl.load(p)


def test_stl_truncated_ascii(tmp_path):
    p = tmp_path / "t.stl"
    text = ascii_stl(TRI)
    p.write_text(text[: text.rindex("vertex")])
    with pytest.raises(LoadError):
        stl.load(p)


@pytest.mark.parametrize("content", [
    b"",
    b"hello",
    b"x" * 80 + struct.pack("<I", 0),  # valid binary, zero triangles
    b"solid empty\nendsolid empty\n",
    b"solid x\nfacet normal 0 0 1\nouter loop\nvertex a b c\nvertex 1 2 3\nvertex 1 2 3\nendloop\nendfacet\n",
    bytes(range(256)) * 40,
])
def test_stl_bad(tmp_path, content):
    p = tmp_path / "bad.stl"
    p.write_bytes(content)
    with pytest.raises(LoadError):
        stl.load(p)


# ---------------------------------------------------------------- 3MF

RELS = ('<?xml version="1.0" encoding="UTF-8"?><Relationships '
        'xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/{target}" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
CT = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
      '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')


def mesh(tris=TRI):
    """Mesh XML from (n,3,3) triangles (vertices not shared)."""
    v = np.asarray(tris).reshape(-1, 3)
    vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in v)
    ts = "".join(f'<triangle v1="{3*i}" v2="{3*i+1}" v3="{3*i+2}"/>' for i in range(len(v) // 3))
    return f"<mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh>"


def model(body, unit="millimeter"):
    return (f'<?xml version="1.0" encoding="UTF-8"?><model unit="{unit}" xml:lang="en-US" '
            f'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            f'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">{body}</model>')


def write_3mf(p: Path, parts: dict, main="3D/3dmodel.model", rels=True):
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CT)
        if rels:
            z.writestr("_rels/.rels", RELS.format(target=main))
        for name, text in parts.items():
            z.writestr(name, text)
    return p


def T(*vals):
    return " ".join(str(v) for v in vals)


IDENT_T = (1, 0, 0, 0, 1, 0, 0, 0, 1)


def test_3mf_basic_and_unused_object_skipped(tmp_path):
    body = (f'<resources><object id="1" type="model">{mesh()}</object>'
            f'<object id="2" type="model">{mesh(TRI + 100)}</object></resources>'
            f'<build><item objectid="1"/></build>')
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(body)}))
    assert m.tris.shape == (2, 3, 3)
    np.testing.assert_allclose(m.tris, TRI)


def test_3mf_unit_inch(tmp_path):
    body = (f'<resources><object id="1">{mesh()}</object></resources>'
            f'<build><item objectid="1" transform="{T(*IDENT_T, 1, 0, 0)}"/></build>')
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(body, "inch")}))
    np.testing.assert_allclose(m.tris, (TRI + [1, 0, 0]) * 25.4)


def test_3mf_build_transform(tmp_path):
    # rotate 90 deg about Z (row vectors: x -> y), then translate
    rot = (0, 1, 0, -1, 0, 0, 0, 0, 1)
    body = (f'<resources><object id="1">{mesh()}</object></resources>'
            f'<build><item objectid="1" transform="{T(*rot, 10, 20, 30)}"/></build>')
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(body)}))
    expect = TRI @ np.array(rot, float).reshape(3, 3) + [10, 20, 30]
    np.testing.assert_allclose(m.tris, expect)
    np.testing.assert_allclose(m.tris[0, 1], [10, 21, 30])  # (1,0,0) -> (0,1,0) + t


def test_3mf_nested_components_child_first(tmp_path):
    # object 1: mesh; object 2: component of 1 scaled x2; object 3: component of 2 translated.
    # child first: v' = (v * 2) + t   (not (v + t) * 2)
    body = (f'<resources><object id="1">{mesh()}</object>'
            f'<object id="2"><components><component objectid="1" transform="{T(2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0)}"/>'
            f'</components></object>'
            f'<object id="3"><components><component objectid="2" transform="{T(*IDENT_T, 5, 0, 0)}"/>'
            f'</components></object></resources>'
            f'<build><item objectid="3" transform="{T(*IDENT_T, 0, 0, 1)}"/></build>')
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(body)}))
    np.testing.assert_allclose(m.tris, TRI * 2 + [5, 0, 1])


def test_3mf_bambu_style_ppath(tmp_path):
    # root has component-only objects pointing into /3D/Objects/object_1.model (in cm here)
    root = (f'<resources><object id="2" p:UUID="0001" type="model"><components>'
            f'<component p:path="/3D/Objects/object_1.model" objectid="1" transform="{T(*IDENT_T, 1, 0, 0)}"/>'
            f'</components></object>'
            f'<object id="4" type="model"><components>'
            f'<component p:path="/3D/Objects/object_1.model" objectid="3"/></components></object></resources>'
            f'<build p:UUID="b1"><item objectid="2" p:UUID="i1" transform="{T(*IDENT_T, 100, 0, 0)}"/></build>')
    sub = model(f'<resources><object id="1" type="model">{mesh()}</object>'
                f'<object id="3" type="model">{mesh(TRI + 50)}</object></resources><build/>', "centimeter")
    p = write_3mf(tmp_path / "bambu.3mf", {"3D/3dmodel.model": model(root), "3D/Objects/object_1.model": sub,
                                           "Metadata/model_settings.config": "<config/>"})
    m = threemf.load(p)
    # sub-part vertices in cm -> mm; root translations in mm; object 4 unused -> skipped
    np.testing.assert_allclose(m.tris, TRI * 10 + [101, 0, 0])


def test_3mf_ppath_on_build_item(tmp_path):
    root = '<resources/><build><item p:path="/3D/other.model" objectid="7"/></build>'
    sub = model(f'<resources><object id="7">{mesh()}</object></resources><build/>')
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(root), "3D/other.model": sub}))
    np.testing.assert_allclose(m.tris, TRI)


def test_3mf_no_rels_falls_back_to_model_file(tmp_path):
    body = f'<resources><object id="1">{mesh()}</object></resources><build><item objectid="1"/></build>'
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/thing.model": model(body)}, rels=False))
    assert len(m.tris) == 2


def test_3mf_shared_vertices(tmp_path):
    body = ('<resources><object id="1"><mesh><vertices>'
            '<vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/>'
            '<vertex x="0" y="0" z="1"/></vertices><triangles>'
            '<triangle v1="0" v2="1" v3="2"/><triangle v1="0" v2="1" v3="3"/><triangle v1="0" v2="2" v3="3"/>'
            '</triangles></mesh></object></resources><build><item objectid="1"/></build>')
    m = threemf.load(write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(body)}))
    assert m.tris.shape == (3, 3, 3)
    np.testing.assert_allclose(m.tris[1, 2], [0, 0, 1])


def bad_3mf_cases():
    good_obj = f'<object id="1">{mesh()}</object>'
    return {
        "no_triangles": model('<resources><object id="1"><mesh><vertices/><triangles/></mesh></object>'
                              '</resources><build><item objectid="1"/></build>'),
        "empty_build_target": model('<resources/><build/>'),
        "index_out_of_range": model('<resources><object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/>'
                                    '</vertices><triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh>'
                                    '</object></resources><build><item objectid="1"/></build>'),
        "truncated_xml": model(f'<resources>{good_obj}</resources><build><item objectid="1"/></build>')[:-40],
        "missing_object": model(f'<resources>{good_obj}</resources><build><item objectid="9"/></build>'),
        "cycle": model('<resources><object id="1"><components><component objectid="2"/></components></object>'
                       '<object id="2"><components><component objectid="1"/></components></object>'
                       '</resources><build><item objectid="1"/></build>'),
        "missing_part": model('<resources><object id="1"><components><component p:path="/3D/nope.model" '
                              'objectid="1"/></components></object></resources><build><item objectid="1"/></build>'),
        "bad_number": model('<resources><object id="1"><mesh><vertices><vertex x="zero" y="0" z="0"/>'
                            '</vertices><triangles/></mesh></object></resources><build><item objectid="1"/></build>'),
        "missing_attr": model('<resources><object id="1"><mesh><vertices><vertex x="0" y="0"/>'
                              '</vertices><triangles/></mesh></object></resources><build><item objectid="1"/></build>'),
        "bad_transform": model(f'<resources>{good_obj}</resources><build><item objectid="1" transform="1 2 3"/></build>'),
        "bad_unit": model(f'<resources>{good_obj}</resources><build><item objectid="1"/></build>', "furlong"),
    }


@pytest.mark.parametrize("case", sorted(bad_3mf_cases()))
def test_3mf_bad(tmp_path, case):
    p = write_3mf(tmp_path / f"{case}.3mf", {"3D/3dmodel.model": bad_3mf_cases()[case]})
    with pytest.raises(LoadError):
        threemf.load(p)


def test_3mf_no_triangles_message(tmp_path):
    p = write_3mf(tmp_path / "x.3mf", {"3D/3dmodel.model": bad_3mf_cases()["no_triangles"]})
    with pytest.raises(LoadError, match="x.3mf: contains no triangles"):
        threemf.load(p)


def test_3mf_broken_zip(tmp_path):
    good = write_3mf(tmp_path / "g.3mf", {"3D/3dmodel.model": model(
        f'<resources><object id="1">{mesh()}</object></resources><build><item objectid="1"/></build>')})
    data = good.read_bytes()
    for i, content in enumerate([b"", b"not a zip at all", data[: len(data) // 2], data[:-30]]):
        p = tmp_path / f"b{i}.3mf"
        p.write_bytes(content)
        with pytest.raises(LoadError):
            threemf.load(p)


def test_3mf_zip_without_model(tmp_path):
    p = tmp_path / "e.3mf"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("readme.txt", "hi")
    with pytest.raises(LoadError, match="no 3D model"):
        threemf.load(p)


# ---------------------------------------------------------------- real samples (optional)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.mark.parametrize("path", sorted(SAMPLES.glob("*.stl")) + sorted(SAMPLES.glob("*.3mf"))
                         if SAMPLES.is_dir() else [], ids=lambda p: p.name)
def test_real_samples(path):
    loader = stl if path.suffix == ".stl" else threemf
    t = time.perf_counter()
    m = loader.load(path)
    assert m.tris.ndim == 3 and m.tris.shape[1:] == (3, 3) and len(m.tris) > 0
    assert np.isfinite(m.tris).all()
    print(f"{path.name}: {len(m.tris)} tris in {time.perf_counter() - t:.2f}s")


def test_3mf_component_explosion_refused_quickly(tmp_path):
    # Each object uses the next one twice: 2**24 triangles from a few KB. Must fail fast, not expand.
    objs = [f'<object id="1" type="model">{mesh()}</object>']
    for i in range(2, 26):
        objs.append(f'<object id="{i}" type="model"><components><component objectid="{i-1}"/>'
                    f'<component objectid="{i-1}"/></components></object>')
    body = f'<resources>{"".join(objs)}</resources><build><item objectid="25"/></build>'
    p = write_3mf(tmp_path / "dag.3mf", {"3D/3dmodel.model": model(body)})
    t = time.perf_counter()
    with pytest.raises(LoadError, match="too many triangles"):
        threemf.load(p)
    assert time.perf_counter() - t < 2


def test_3mf_encrypted_and_huge_numbers_give_load_error(tmp_path):
    from termcad.loaders import load
    body = ('<resources><object id="1" type="model"><mesh><vertices><vertex x="0" y="0" z="0"/></vertices>'
            '<triangles><triangle v1="99999999999999999999" v2="0" v3="0"/></triangles></mesh></object>'
            '</resources><build><item objectid="1"/></build>')
    p = write_3mf(tmp_path / "big.3mf", {"3D/3dmodel.model": model(body)})
    with pytest.raises(LoadError):
        load(p)


# ---------------------------------------------------------------- colours

MAT = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"


def colour_model(body):
    return model(body).replace("<model ", f'<model xmlns:m="{MAT}" ', 1)


def test_3mf_basematerials_object_colour(tmp_path):
    body = ('<resources><basematerials id="5"><base name="a" displaycolor="#FF0000"/>'
            '<base name="b" displaycolor="#00FF00FF"/></basematerials>'
            f'<object id="1" type="model" pid="5" pindex="1">{mesh()}</object></resources>'
            '<build><item objectid="1"/></build>')
    m = threemf.load(write_3mf(tmp_path / "c.3mf", {"3D/3dmodel.model": colour_model(body)}))
    assert m.colors.dtype == np.uint8 and m.colors.shape == (len(m.tris), 3)
    assert (m.colors == (0, 255, 0)).all()


def test_3mf_colorgroup_per_triangle_and_uncoloured_grey(tmp_path):
    tris = np.array(TRI.tolist() * 3, float).reshape(-1, 3, 3)
    v = tris.reshape(-1, 3)
    vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in v)
    ts = ('<triangle v1="0" v2="1" v3="2" pid="7" p1="1"/>'
          '<triangle v1="3" v2="4" v3="5" pid="7" p1="0"/>'
          '<triangle v1="6" v2="7" v3="8"/>')
    body = (f'<resources><m:colorgroup id="7"><m:color color="#0000FF"/><m:color color="#FFFF00"/></m:colorgroup>'
            f'<object id="1" type="model"><mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh></object>'
            '</resources><build><item objectid="1"/></build>')
    m = threemf.load(write_3mf(tmp_path / "g.3mf", {"3D/3dmodel.model": colour_model(body)}))
    assert m.colors.tolist() == [[255, 255, 0], [0, 0, 255], [200, 200, 200]]


def test_3mf_several_bodies_get_distinct_colours_single_body_none(tmp_path):
    body = (f'<resources><object id="1" type="model">{mesh()}</object>'
            f'<object id="2" type="model">{mesh()}</object></resources>'
            '<build><item objectid="1"/><item objectid="2"/></build>')
    m = threemf.load(write_3mf(tmp_path / "two.3mf", {"3D/3dmodel.model": model(body)}))
    assert len({tuple(c) for c in m.colors}) == 2
    body = f'<resources><object id="1" type="model">{mesh()}</object></resources><build><item objectid="1"/></build>'
    assert threemf.load(write_3mf(tmp_path / "one.3mf", {"3D/3dmodel.model": model(body)})).colors is None


def test_stl_has_no_colours(tmp_path):
    p = tmp_path / "a.stl"
    write_binary_stl(p, TRI)
    assert stl.load(p).colors is None


def test_zip_renamed_to_stl_says_so(tmp_path):
    p = write_3mf(tmp_path / "x.3mf", {"3D/3dmodel.model": model(f'<resources><object id="1">{mesh()}</object></resources>')})
    q = tmp_path / "x.stl"
    q.write_bytes(p.read_bytes())
    with pytest.raises(LoadError, match="ZIP archive.*rename it to .3mf"):
        stl.load(q)
