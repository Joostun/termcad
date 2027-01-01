"""Lane C (3MF) audit items: 3b component expansion cap, 6 slicer part subtypes."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from termcad.loaders import threemf
from termcad.types import LoadError
from tests.test_mesh import TRI, mesh, model, write_3mf


CHILD = """
import json, sys, time
from termcad.loaders import threemf
t = time.perf_counter()
try:
    m = threemf.load(sys.argv[1])
    r = {"tris": len(m.tris), "warnings": m.warnings,
         "colors": None if m.colors is None else [m.colors[0].tolist(), sorted({tuple(c) for c in m.colors[1:].tolist()})]}
except Exception as e:
    r = {"error": f"{type(e).__name__}: {e}"}
r["seconds"] = time.perf_counter() - t
print(json.dumps(r))
"""


def _load_in_child(path, timeout=10):
    """threemf.load in a child process, so a regression that makes the load run away fails in `timeout`
    seconds instead of hanging the suite. Returns the child's summary (with the load's own time)."""
    root = str(Path(__file__).resolve().parent.parent)
    try:
        r = subprocess.run([sys.executable, "-c", CHILD, str(path)], capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, PYTHONPATH=root), cwd=root)
    except subprocess.TimeoutExpired:
        pytest.fail(f"loading {Path(path).name} ran for over {timeout} s")
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- 3b: component copies cap

def _wide_empty_tree(levels, width, empty_mesh=True):
    """Object 1 is empty; each level above holds `width` copies of the one below: width**levels copies."""
    empty = "<mesh><vertices/><triangles/></mesh>" if empty_mesh else ""
    objs = [f'<object id="1" type="model">{empty}</object>', f'<object id="99" type="model">{mesh()}</object>']
    for i in range(2, levels + 2):
        objs.append(f'<object id="{i}" type="model"><components>'
                    + f'<component objectid="{i - 1}"/>' * width + "</components></object>")
    return ("<resources>" + "".join(objs) + "</resources>"
            f'<build><item objectid="{levels + 1}"/><item objectid="99"/></build>')


@pytest.mark.parametrize("empty_mesh", [True, False])
def test_wide_tree_of_empty_objects_is_refused_fast(tmp_path, empty_mesh):
    p = write_3mf(tmp_path / "wide.3mf", {"3D/3dmodel.model": model(_wide_empty_tree(30, 2, empty_mesh))})
    assert p.stat().st_size < 4096                        # tiny file, 2**30 (> 1e9) expansions
    r = _load_in_child(p)
    assert re.fullmatch(r"LoadError: wide\.3mf: too many component copies \(2,147,483,\d+; termcad opens up to "
                        r"100,000\)\.", r.get("error", "")), r
    assert r["seconds"] < 0.5


def test_copies_cap_boundary_and_existing_caps(tmp_path):
    # 2**16 - 1 placements + the triangle object = 65,536: under the cap, loads (only the real triangles are drawn)
    ok = write_3mf(tmp_path / "ok.3mf", {"3D/3dmodel.model": model(_wide_empty_tree(15, 2))})
    assert len(threemf.load(ok).tris) == 2
    over = write_3mf(tmp_path / "over.3mf", {"3D/3dmodel.model": model(_wide_empty_tree(16, 2))})
    with pytest.raises(LoadError, match="too many component copies"):
        threemf.load(over)
    cyc = ('<resources><object id="1" type="model"><components><component objectid="2"/></components></object>'
           '<object id="2" type="model"><components><component objectid="1"/></components></object></resources>'
           '<build><item objectid="1"/></build>')
    with pytest.raises(LoadError, match="component cycle"):
        threemf.load(write_3mf(tmp_path / "cyc.3mf", {"3D/3dmodel.model": model(cyc)}))


# ---------------------------------------------------------------- 6: slicer part subtypes

def _bambu(tmp_path, subtypes, filament=("#FF0000", "#00FF00", "#0000FF"), name="s.3mf"):
    """One object (id 10) with one part per subtype; part k (object k) has k triangles and extruder k."""
    objs, comps, cfg = [], [], ['<?xml version="1.0"?><config><object id="10">'
                                '<metadata key="extruder" value="1"/>']
    for k, sub in enumerate(subtypes, 1):
        objs.append(f'<object id="{k}" type="model">{mesh(np.repeat(TRI[:1], k, axis=0) + k)}</object>')
        comps.append(f'<component p:path="/3D/Objects/o.model" objectid="{k}"/>')
        cfg.append(f'<part id="{k}" subtype="{sub}"><metadata key="extruder" value="{k}"/></part>')
    parts = {
        "3D/Objects/o.model": model("<resources>" + "".join(objs) + "</resources>"),
        "3D/3dmodel.model": model('<resources><object id="10" type="model"><components>' + "".join(comps)
                                  + '</components></object></resources><build><item objectid="10"/></build>'),
        "Metadata/model_settings.config": "".join(cfg) + "</object></config>",
        "Metadata/project_settings.config": json.dumps({"filament_colour": list(filament)}),
    }
    return threemf.load(write_3mf(tmp_path / name, parts))


def test_slicer_volumes_are_not_drawn_and_colours_stay_aligned(tmp_path):
    m = _bambu(tmp_path, ["normal_part", "modifier_part", "normal_part", "negative_part"])
    # parts 1 (1 triangle, extruder 1 red) and 3 (3 triangles, extruder 3 blue) are drawn
    assert len(m.tris) == 4 and m.colors.shape == (4, 3)
    assert m.colors.tolist() == [[255, 0, 0]] + [[0, 0, 255]] * 3
    np.testing.assert_allclose(m.tris[0], TRI[0] + 1)
    np.testing.assert_allclose(m.tris[1:], np.repeat(TRI[:1], 3, axis=0) + 3)
    assert m.warnings == ["2 slicer parts not drawn (1 modifier, 1 negative part)"]


def test_support_volumes_skipped_and_counted(tmp_path):
    m = _bambu(tmp_path, ["support_blocker", "normal_part", "support_enforcer", "support_enforcer"])
    assert len(m.tris) == 2 and (m.colors == (0, 255, 0)).all()
    assert m.warnings == ["3 slicer parts not drawn (1 support blocker, 2 support enforcers)"]


def test_normal_parts_only_has_no_warning(tmp_path):
    m = _bambu(tmp_path, ["normal_part", "normal_part"])
    assert len(m.tris) == 3 and m.warnings == []


def test_every_part_skipped_is_a_clear_error(tmp_path):
    with pytest.raises(LoadError, match=r"nothing to draw: every part is a slicer modifier.*"
                                         r"2 slicer parts not drawn \(1 modifier, 1 negative part\)"):
        _bambu(tmp_path, ["modifier_part", "negative_part"])


def test_caps_count_only_parts_that_are_drawn(tmp_path, monkeypatch):
    # part 1: 1 triangle, drawn; part 2: 2 triangles, a modifier. Drawn: 1 triangle, 2 placements
    # (the object and part 1). The skipped part must not push the file over either cap.
    monkeypatch.setattr(threemf, "MAX_TRIS", 1)
    monkeypatch.setattr(threemf, "MAX_COPIES", 2)
    m = _bambu(tmp_path, ["normal_part", "modifier_part"])
    assert len(m.tris) == 1 and m.warnings == ["1 slicer part not drawn (1 modifier)"]
    monkeypatch.setattr(threemf, "MAX_COPIES", 1)          # the drawn ones still count
    with pytest.raises(LoadError, match="too many component copies"):
        _bambu(tmp_path, ["normal_part", "modifier_part"])
    monkeypatch.setattr(threemf, "MAX_COPIES", 2)
    monkeypatch.setattr(threemf, "MAX_TRIS", 0)
    with pytest.raises(LoadError, match="too many triangles"):
        _bambu(tmp_path, ["normal_part", "modifier_part"])


# ---------------------------------------------------------------- slicer paint decoding budget

def _paint_file(path, n, filament=True):
    """n triangles, each with a distinct maximal-length paint code that decodes slowly (like a hostile
    file: ~256 KB on disk for n = 2500). Triangle i = 0 has a plain whole-triangle code "8" (extruder 2)."""
    import zipfile
    verts = '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="0" y="10" z="0"/>'
    body = "3" * (threemf.MAX_PAINT - 8)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        if filament:
            z.writestr("Metadata/project_settings.config", json.dumps({"filament_colour": ["#FF0000", "#00FF00"]}))
        with z.open("3D/3dmodel.model", "w") as f:
            f.write(b'<?xml version="1.0"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/'
                    b'3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices>'
                    + verts.encode() + b'</vertices><triangles><triangle v1="0" v2="1" v3="2" paint_color="8"/>')
            for i in range(n):
                f.write(f'<triangle v1="0" v2="1" v3="2" paint_color="{i:08X}{body}"/>'.encode())
            f.write(b'</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    return path


def test_paint_decoding_is_bounded_per_file(tmp_path):
    p = _paint_file(tmp_path / "paint.3mf", 2500)
    assert p.stat().st_size < 300_000
    r = _load_in_child(p)
    assert r.get("tris") == 2501, r
    assert r["colors"] == [[0, 255, 0], [[255, 0, 0]]]       # short code still decoded; the rest: base colour
    assert len(r["warnings"]) == 1 and "painted triangles drawn in their base colour" in r["warnings"][0]
    assert r["seconds"] < 4.0, r     # CI runners took 1.3-2.0 s; unbounded paint used up the 60 s load timeout


def test_paint_within_budget_has_no_warning(tmp_path):
    m = threemf.load(_paint_file(tmp_path / "p.3mf", 2))
    assert m.warnings == [] and m.colors[0].tolist() == [0, 255, 0]


def _painted_mesh(n, digits, first=0):
    """n triangles; triangle i's paint code is `digits` hex digits, distinct, and decodes to extruder 2
    (the last digit, read first, is a whole-triangle "8"; the rest is never read)."""
    vs = '<vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/>'
    ts = "".join(f'<triangle v1="0" v2="1" v3="2" paint_color="{first + i:0{digits - 1}X}8"/>' for i in range(n))
    return f"<mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh>"


def test_paint_budget_is_spent_only_on_drawn_parts(tmp_path, monkeypatch):
    # A painted modifier listed first, and an object not in the build, together hold 3x the budget; the
    # drawn part holds a third of it. Only the drawn part is charged: it keeps all its paint, no warning.
    monkeypatch.setattr(threemf, "MAX_PAINT_WORK", 30_000)
    sub = model('<resources>'
                f'<object id="1" type="model">{_painted_mesh(60, 1000)}</object>'            # modifier
                f'<object id="2" type="model">{_painted_mesh(10, 1000, first=100)}</object>'  # drawn
                f'<object id="3" type="model">{_painted_mesh(30, 1000, first=200)}</object>'  # not in the build
                '</resources>')
    main = model('<resources><object id="50" type="model"><components>'
                 '<component p:path="/3D/Objects/o.model" objectid="1"/>'
                 '<component p:path="/3D/Objects/o.model" objectid="2"/></components></object></resources>'
                 '<build><item objectid="50"/></build>')
    cfg = ('<?xml version="1.0"?><config><object id="50"><metadata key="extruder" value="1"/>'
           '<part id="1" subtype="modifier_part"/><part id="2" subtype="normal_part"/></object></config>')
    fil = json.dumps({"filament_colour": ["#FF0000", "#00FF00"]})
    p = write_3mf(tmp_path / "pmod.3mf", {"3D/3dmodel.model": main, "3D/Objects/o.model": sub,
                                          "Metadata/model_settings.config": cfg,
                                          "Metadata/project_settings.config": fil})
    m = threemf.load(p)
    assert len(m.tris) == 10 and (m.colors == (0, 255, 0)).all()
    assert m.warnings == ["1 slicer part not drawn (1 modifier)"]
    monkeypatch.setattr(threemf, "MAX_PAINT_WORK", 5_000)            # drawn part over budget: only it counts
    m = threemf.load(p)
    assert m.colors[:5].tolist() == [[0, 255, 0]] * 5 and (m.colors[5:] == (255, 0, 0)).all()
    assert m.warnings == ["5 painted triangles drawn in their base colour (paint too detailed to decode)",
                          "1 slicer part not drawn (1 modifier)"]
    monkeypatch.setattr(threemf, "MAX_PAINT_WORK", 500_000)
    monkeypatch.setattr(threemf, "MAX_PAINT_STORE", 60_500)   # modifier codes fill the store: drawn ones not kept
    m = threemf.load(p)
    assert (m.colors == (255, 0, 0)).all()
    assert m.warnings[0].startswith("10 painted triangles drawn in their base colour")
