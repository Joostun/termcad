"""Colour: modes (off / file / direction / solid) in every style, the app's c and /color, the CLI's
--colors, and colours read from files (3MF materials, Bambu / Orca extruders and paint; STL none)."""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

import termcad.app as app_mod
from termcad import render
from termcad.loaders import stl, threemf
from termcad.render import COLOR_MODES, STYLES, Scene, draw, hex_of, parse_hex
from termcad.types import Camera, Model
from tests.test_app import TRI as APP_TRI, fake_load, fr, settle, status, tiny_stl  # noqa: F401  (fr is a fixture)
from tests.test_mesh import TRI, colour_model, mesh, model, write_3mf
from tests.test_render import box, torus

LUMA = np.array([0.299, 0.587, 0.114])
READABLE = 60          # no tinted non-empty cell is darker than this (0..255 luma)


def sphere(nu=96, nv=48):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(0, np.pi, nv + 1), indexing="ij")
    p = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a, b, c, d = p[i, j], p[(i + 1) % nu, j], p[(i + 1) % nu, j + 1], p[i, j + 1]
    t = np.concatenate([np.stack([a, b, c], -2), np.stack([a, c, d], -2)]).reshape(-1, 3, 3)
    return t[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12]


# ---------------------------------------------------------------- render

def test_parse_hex():
    assert parse_hex("#ff8800") == (255, 136, 0) and parse_hex("FF8800") == (255, 136, 0)
    assert parse_hex("#f80") == (255, 136, 0) and parse_hex("#ABC") == (170, 187, 204)
    for bad in ("#ff88", "#gggggg", "", "#", "#ff88001", "red"):
        assert parse_hex(bad) is None, bad
    assert hex_of((255, 136, 0)) == "#ff8800"


def test_direction_matches_the_axis_marker_colours():
    """A box's +X/+Y/+Z faces take exactly the marker's X/Y/Z colours (crease corners keep face normals)."""
    s = Scene(box())
    px = render._raster(s, Camera(), 160, 120, direction=True)
    axis = np.abs(s.normals).argmax(1)
    for i, rgb in enumerate(render.AXIS_RGB):
        hit = (px.tri >= 0) & (axis[np.maximum(px.tri, 0)] == i)
        assert hit.sum() > 100 and np.allclose(px.rgb[hit], rgb, atol=0.5)


def test_direction_is_fixed_to_the_part_not_the_camera():
    """The same surface keeps its colour when the camera turns: per triangle, at two yaws and pitches."""
    s = Scene(sphere())
    means = []
    for cam in (Camera(yaw=-35, pitch=30), Camera(yaw=10, pitch=5)):
        px = render._raster(s, cam, 240, 160, direction=True)
        t = px.tri[px.tri >= 0]
        rgb = px.rgb[px.tri >= 0]
        n = np.bincount(t, minlength=s.n)
        means.append((n, np.stack([np.bincount(t, rgb[:, c], s.n) for c in range(3)], 1) / np.maximum(n, 1)[:, None]))
    (n0, m0), (n1, m1) = means
    both = (n0 >= 4) & (n1 >= 4)                            # triangles seen well from both cameras
    assert both.sum() > 100
    assert np.abs(m0[both] - m1[both]).max() < 6           # same colour from both sides of the turn
    # ... and a turn changes the shading but not the hue: the frame's tints agree after the shade is divided out
    f0 = draw(s, Camera(yaw=0, pitch=0), 80, 30, "ascii", mode="direction")
    f1 = draw(s, Camera(yaw=360, pitch=0), 80, 30, "ascii", mode="direction")
    assert (f0.fg == f1.fg).all()


def test_direction_is_smooth_on_curves():
    """On a sphere neighbouring pixels differ little, and no more across a triangle edge than inside a
    triangle: the tint is interpolated from corner normals, so the facets don't show."""
    s = Scene(sphere())
    px = render._raster(s, Camera(yaw=0, pitch=0), 240, 160, direction=True)
    on = px.tri >= 0
    flat = render._direction_rgb(s.normals)[np.maximum(px.tri, 0)]     # what per-triangle colour would give
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        both = on[a] & on[b]
        edge = both & (px.tri[a] != px.tri[b])
        step = np.abs(px.rgb[a] - px.rgb[b]).max(-1)
        assert np.percentile(step[both], 99) < 6 and step[both].max() < 20
        assert step[edge].mean() < 1.5 * step[both & ~edge].mean() + 0.5
        assert step[edge].mean() < 0.7 * np.abs(flat[a] - flat[b]).max(-1)[edge].mean()
    lum = px.rgb[on] @ LUMA
    assert len(np.unique(np.rint(px.rgb[on]), axis=0)) > 500 and lum.min() > render.MIN_LUM


@pytest.mark.parametrize("style", STYLES)
def test_every_mode_works_in_every_style_and_only_tints(style):
    t = box()
    black = Scene(t, np.zeros((len(t), 3), np.uint8))       # the darkest possible file colour
    frames = {m: draw(black, Camera(), 60, 24, style, mode=m, solid=(0, 0, 0)) for m in COLOR_MODES}
    for m, f in frames.items():
        assert (f.chars == frames["off"].chars).all(), m      # colour never changes the characters
        if m == "off" or f.fg is None:
            continue
        on = f.chars != " "
        lum = f.fg[on] @ LUMA
        assert lum.min() > READABLE, (style, m)               # never dark enough to be hard to read
    assert frames["off"].fg is None or style in ("code", "blocks")
    if style in ("hd", "ascii"):
        assert frames["off"].fg is None                       # off: the terminal's own white
    d = frames["direction"].fg[frames["direction"].chars != " "]
    assert len(np.unique(d, axis=0)) >= 3                     # three faces, three hues


def test_solid_mode_one_hue_shaded():
    f = draw(Scene(torus()), Camera(), 80, 30, "hd", mode="solid", solid=(255, 136, 0))
    fg = f.fg[f.chars != " "].astype(float)
    hue = fg / fg.max(1, keepdims=True)
    assert np.allclose(hue, hue[0], atol=0.03)               # one colour ...
    assert fg.max(1).min() < fg.max(1).max() - 30            # ... shaded


def test_mode_default_and_fallbacks():
    t = box()
    assert draw(Scene(t), Camera(), 40, 20, "ascii").fg is None                     # no colours: off
    red = Scene(t, np.tile([[200, 30, 30]], (len(t), 1)).astype(np.uint8))
    assert draw(red, Camera(), 40, 20, "ascii").fg is not None                      # colours: file
    assert draw(Scene(t), Camera(), 40, 20, "ascii", mode="file").fg is None        # file without colours: off
    img = np.full((10, 10), 0.5)
    assert draw(img, Camera(), 40, 20, "ascii", mode="direction").fg is None        # flat image: no normals
    assert draw(img, Camera(), 40, 20, "ascii", mode="solid").fg is not None
    with pytest.raises(ValueError):
        draw(Scene(t), Camera(), 40, 20, "ascii", mode="rainbow")


def test_code_style_off_keeps_syntax_colours_and_modes_tint_it():
    s = Scene(torus())
    off = draw(s, Camera(), 80, 30, "code", mode="off")
    solid = draw(s, Camera(), 80, 30, "code", mode="solid", solid=(255, 136, 0))
    on = off.chars != " "
    assert len(np.unique(off.fg[on], axis=0)) > 5 and (off.fg[on] @ LUMA).min() > READABLE
    sfg = solid.fg[on].astype(float)
    assert (sfg[:, 0] > sfg[:, 2]).all()                     # orange tint replaces the syntax colours


# ---------------------------------------------------------------- app

def coloured_load(path, cancel=None):
    path = Path(path)
    if path.name.startswith("col"):
        return Model(path, tris=APP_TRI.copy(), colors=np.full((1, 3), 200, np.uint8))
    return fake_load(path)


async def test_c_cycles_modes_without_refit_one_frame_each(fr, monkeypatch):
    app = app_mod.Termcad("part.stl")
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        assert app.color_mode == "off" and fr.mode == "off"
        fits = len(fr.fits)
        seen = []
        for _ in range(3):
            n = fr.draws
            await pilot.press("c")
            await pilot.pause()
            assert fr.draws - n == 1                          # one key, one frame
            seen.append(app.color_mode)
        assert seen == ["direction", "solid", "off"]          # file skipped: this part has no colours
        assert len(fr.fits) == fits                           # changing colour never refits
        await pilot.press("c")
        await pilot.pause()
        assert fr.mode == "direction" and status(app).rstrip().endswith("iso   1.0x   hd   direction")


async def test_file_default_and_carry_over(fr, monkeypatch):
    monkeypatch.setattr(app_mod, "load", coloured_load)
    app = app_mod.Termcad("col.3mf")
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        assert app.color_mode == "file"                       # default when the file has colours
        await pilot.press("c")
        assert app.color_mode == "direction"
        app.run_command("/open part.stl")                     # a picked mode carries over
        await settle(app, pilot)
        assert app.color_mode == "direction"
        app.run_command("/color file")
        await pilot.pause()
        assert app.color_mode == "direction" and "This file has no colors" in status(app)
        app.run_command("/open col2.3mf")
        await settle(app, pilot)
        app.run_command("/color file")
        await settle(app, pilot)
        assert app.color_mode == "file"
        app.run_command("/open part.stl")                     # file -> off, silently
        await settle(app, pilot)
        assert app.color_mode == "off" and "colors" not in status(app)
        app.run_command("/open col3.3mf")                     # ... and back to file where it applies
        await settle(app, pilot)
        assert app.color_mode == "file"


async def test_color_command_hex_list_and_errors(fr):
    app = app_mod.Termcad("part.stl")
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        fits = len(fr.fits)
        app.run_command("/color #ff8800")
        await pilot.pause()
        assert app.color_mode == "solid" and fr.solid == (255, 136, 0) and fr.mode == "solid"
        assert status(app).rstrip().endswith("hd   #ff8800")
        app.run_command("/color #0af")
        await pilot.pause()
        assert fr.solid == (0, 170, 255)
        app.run_command("/color")
        await pilot.pause()
        assert "off file direction solid" in status(app)
        app.run_command("/color rainbow")
        await pilot.pause()
        assert app.error and app.color_mode == "solid"
        app.run_command("/color off")
        await pilot.pause()
        assert app.color_mode == "off" and len(fr.fits) == fits


async def test_color_completion_and_listing(fr):
    from termcad.app import CommandList, PathSuggester
    s = PathSuggester()
    assert await s.get_suggestion("/col") == "/color "
    assert await s.get_suggestion("/color di") == "/color direction"
    app = app_mod.Termcad("part.stl")
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        await pilot.press("slash", "c")
        await pilot.pause()
        assert "/color" in str(app.query_one(CommandList).render())
    text = app_mod.help_text(72).plain
    assert "color mode" in text and "/color <mode|#hex>" in text


async def test_no_color_keeps_colors_off(fr, monkeypatch):
    monkeypatch.setattr(app_mod, "load", coloured_load)
    app = app_mod.Termcad("col.3mf")
    app.no_color = True
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        assert app.color_mode == "off"
        await pilot.press("c")
        await pilot.pause()
        assert app.color_mode == "off" and "NO_COLOR" in status(app)


async def test_cli_colors_reaches_the_app(monkeypatch):
    from termcad import cli
    seen = {}
    monkeypatch.setattr(app_mod.Termcad, "run", lambda self: seen.update(pref=self.color_pref, solid=self.solid))
    assert cli.main(["x.stl", "--colors", "#123456"]) == 0
    assert seen == {"pref": "solid", "solid": (0x12, 0x34, 0x56)}
    assert cli.main(["x.stl", "--colors", "direction"]) == 0 and seen["pref"] == "direction"


def test_cli_colors_print(tmp_path, capsys):
    from termcad.cli import main
    f = tmp_path / "t.stl"
    tiny_stl(f)
    assert main([str(f), "--print", "--size", "40x12", "--colors", "direction", "--color"]) == 0
    out = capsys.readouterr()
    codes = set(__import__("re").findall(r"38;2;(\d+;\d+;\d+)", out.out))
    assert len(codes) > 3                                     # several directions, several tints
    assert main([str(f), "--print", "--size", "40x12", "--colors", "direction"]) == 0
    assert "\x1b[" not in capsys.readouterr().out             # plain unless --color
    assert main([str(f), "--print", "--size", "40x12", "--colors", "file", "--color"]) == 0
    out = capsys.readouterr()
    assert "This file has no colors" in out.err and "\x1b[" not in out.out   # falls back to off (white)
    assert main([str(f), "--print", "--size", "40x12", "--colors", "#f80", "--color"]) == 0
    assert "38;2;" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([str(f), "--print", "--colors", "rainbow"])


# ---------------------------------------------------------------- files

def test_stl_ignores_attribute_bytes(tmp_path):
    p = tmp_path / "attr.stl"
    data = b"\0" * 80 + struct.pack("<I", 2)
    for t, attr in zip(TRI, (0x801F, 0x7C00)):              # VisCAM / SolidView style "colour" bits
        data += struct.pack("<3f", 0, 0, 1) + np.asarray(t, "<f4").tobytes() + struct.pack("<H", attr)
    p.write_bytes(data)
    m = stl.load(p)
    assert m.colors is None and len(m.tris) == 2


def test_paint_codes():
    s = threemf._paint_state
    assert [s(c) for c in ("4", "8", "0C", "1C", "2C", "DC")] == [1, 2, 3, 4, 5, 16]   # whole triangle
    assert s("") == 0 and s("0") == 0                          # unpainted leaf
    # split in 2 (nibble 1), children "4" and "4": both halves extruder 1
    assert s("441") == 1
    # split in 4 (nibble 3): three children extruder 2, one unpainted -> 2
    assert s("08883") == 2
    # split in 4: halves at depth 2 - one child split again into 4 x extruder 1, others 2, 2, unpainted
    assert s("8" + "8" + "0" + "4444" + "3" + "3") in (2,)     # 2 has 1/2, 1 has 1/4, unpainted 1/4
    for bad in ("3", "xyz", "F" * 10, "1" * (threemf.MAX_PAINT + 1)):
        assert s(bad) == 0                                    # malformed or too long: unpainted


def bambu_3mf(tmp_path, filament=None, paint=None, extruders=("1", "2"), material=False, name="b.3mf"):
    """Two parts of one object in a sub-model (like Bambu Studio / OrcaSlicer), extruders per part."""
    tri = TRI[:1]
    ts = '<triangle v1="0" v2="1" v3="2"{a}/><triangle v1="0" v2="2" v3="1"{b}/>'
    vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in tri.reshape(-1, 3))
    pa = (f' paint_color="{paint}"' if paint else "")
    pb = ' pid="9" p1="0"' if material else ""
    sub_mesh = f"<mesh><vertices>{vs}</vertices><triangles>{ts.format(a=pa, b=pb)}</triangles></mesh>"
    mat = '<m:colorgroup id="9"><m:color color="#102030"/></m:colorgroup>' if material else ""
    sub = colour_model(f'<resources>{mat}<object id="1" type="model">{sub_mesh}</object>'
                       f'<object id="2" type="model">{mesh(tri)}</object></resources>')
    main = model('<resources><object id="5" type="model"><components>'
                 '<component p:path="/3D/Objects/o.model" objectid="1"/>'
                 '<component p:path="/3D/Objects/o.model" objectid="2"/></components></object></resources>'
                 '<build><item objectid="5"/></build>')
    parts = {"3D/3dmodel.model": main, "3D/Objects/o.model": sub}
    cfg = '<?xml version="1.0"?><config><object id="5"><metadata key="extruder" value="1"/>'
    for pid, e in zip(("1", "2"), extruders):
        cfg += f'<part id="{pid}" subtype="normal_part"><metadata key="extruder" value="{e}"/></part>'
    parts["Metadata/model_settings.config"] = cfg + "</object></config>"
    if filament is not None:
        parts["Metadata/project_settings.config"] = json.dumps({"filament_colour": filament})
    return threemf.load(write_3mf(tmp_path / name, parts))


def test_bambu_part_extruders_use_filament_colours(tmp_path):
    m = bambu_3mf(tmp_path, filament=["#FF0000", "#00FF00", "#0000FFFF"])
    assert m.colors.tolist() == [[255, 0, 0], [255, 0, 0], [0, 255, 0]]   # part 1: extruder 1, part 2: 2
    m = bambu_3mf(tmp_path, filament=None)                    # no filament colours: palette per extruder
    assert len({tuple(c) for c in m.colors}) == 2
    # One filament and no filament colours: no extruder colour is invented; the parts fall back to the
    # usual one-colour-per-body palette, as without the metadata. "0" means inherit the object's extruder.
    for ext in (("1", "1"), ("1", "0")):
        m = bambu_3mf(tmp_path, filament=None, extruders=ext)
        assert m.colors.tolist() == threemf.BODY_PALETTE[[0, 0, 1]].tolist()
    m = bambu_3mf(tmp_path, filament=["#FF0000"], extruders=("1", "0"))  # real filament colour: used
    assert (m.colors == (255, 0, 0)).all()


def test_bambu_paint_and_priority(tmp_path):
    fil = ["#FF0000", "#00FF00", "#0000FF"]
    m = bambu_3mf(tmp_path, filament=fil, paint="0C", material=True, extruders=("1", "1"))
    # part 1: triangle 0 painted extruder 3 (paint wins), triangle 1 has a per-triangle material (wins over
    # the extruder); part 2: extruder 1
    assert m.colors.tolist() == [[0, 0, 255], [16, 32, 48], [255, 0, 0]]
    m = bambu_3mf(tmp_path, filament=fil, paint="8", extruders=("1", "1"))
    assert m.colors[0].tolist() == [0, 255, 0]
    m = bambu_3mf(tmp_path, filament=None, paint="8", extruders=("1", "1"))   # paint alone makes 2 colours
    assert len({tuple(c) for c in m.colors}) == 2


def test_bambu_broken_metadata_is_ignored(tmp_path):
    parts = {"3D/3dmodel.model": model(f'<resources><object id="1" type="model">{mesh()}</object></resources>'
                                       '<build><item objectid="1"/></build>'),
             "Metadata/model_settings.config": "<config><object id='1'><metadata key='extruder' value='x'",
             "Metadata/project_settings.config": "{not json"}
    m = threemf.load(write_3mf(tmp_path / "broken.3mf", parts))
    assert m.colors is None and len(m.tris) == 2


ORCA_BADGE = Path(__file__).resolve().parent.parent / "samples" / "OrcaBadge.3mf"


@pytest.mark.skipif(not ORCA_BADGE.exists(), reason="samples/OrcaBadge.3mf not present")
def test_real_orca_badge_has_four_extruder_colours():
    m = threemf.load(ORCA_BADGE)
    assert m.colors is not None and len({tuple(c) for c in m.colors}) == 4
