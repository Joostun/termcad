import numpy as np
import pytest

from termcad.axes import AXIS_H, AXIS_W, _layout, _rotation
from termcad.render import STYLES, Scene, draw
from termcad.types import Camera

from .test_render import box


# ---------------------------------------------------------------- axis marker
# The 15x7 area covers frame rows rows-8 .. rows-2 and columns 1 .. 15; the origin is its cell (3, 7).

ROWS, COLS = 20, 60
TOP, LEFT = ROWS - 1 - AXIS_H, 1
OY, OX = TOP + 3, LEFT + 7                                 # origin cell in the frame


def is_braille(ch):
    return 0x2800 <= ord(ch) <= 0x28FF


def marker(cam, style="ascii"):
    """Letter positions relative to the origin cell (dx right, dy up), and the frame."""
    f = draw(Scene(box()), cam, COLS, ROWS, style, axes=True)
    plain = draw(Scene(box()), cam, COLS, ROWS, style, axes=False)
    pos = {}
    for r in range(TOP, TOP + AXIS_H):
        for c in range(LEFT, LEFT + AXIS_W):
            ch = f.chars[r, c]
            # Only cells the marker drew: the code style's background is termcad's own source text,
            # whose letters move whenever that source changes.
            if ch in "XYZxyz" and (ch != plain.chars[r, c] or f.fg is not None and plain.fg is not None
                                   and (f.fg[r, c] != plain.fg[r, c]).any()):
                pos[ch] = (c - OX, OY - r)
    return pos, f


@pytest.mark.parametrize("view, right, up, centre", [
    ((0, 0), "X", "Z", "y"),        # front: Y points away from the viewer
    ((0, 90), "X", "Y", "Z"),       # top: Z points at the viewer
    ((-90, 0), "Y", "Z", "X"),      # right: X points at the viewer
])
def test_axis_marker_preset_views(view, right, up, centre):
    pos, f = marker(Camera(yaw=view[0], pitch=view[1]))
    assert pos[right][0] > 0 and pos[right][1] == 0
    assert pos[up][0] == 0 and pos[up][1] > 0
    assert pos[centre] == (0, 0)                          # hidden axis: letter only, at the origin
    assert "+" not in f.chars


def test_axis_marker_braille_lines_without_gaps_at_iso():
    cam = Camera()
    pos, f = marker(cam)
    assert set(pos) == {"X", "Y", "Z"}                    # iso: all three letters visible, none covered
    area = f.chars[TOP:TOP + AXIS_H, LEFT:LEFT + AXIS_W]
    assert sum(is_braille(ch) for ch in area.ravel()) >= 8
    assert not np.isin(area, list("/\\|-+")).any()        # no more ASCII stairs
    axes, _ = _layout(cam)
    assert len(axes) == 3
    for _, dots in axes:
        assert len(dots) >= 8 and connected(dots)
    for yaw in range(-180, 180, 7):                       # no gaps from any angle
        for pitch in (-60, 0, 33, 75):
            for _, dots in _layout(Camera(yaw=yaw, pitch=pitch))[0]:
                assert connected(dots)


def connected(dots):
    """True if the dot set is one 8-connected piece."""
    seen, todo = set(), [next(iter(dots))]
    while todo:
        x, y = todo.pop()
        if (x, y) in seen or (x, y) not in dots:
            continue
        seen.add((x, y))
        todo += [(x + a, y + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return seen == dots


def test_axis_marker_colours_and_overlay():
    cam = Camera()
    pos, f = marker(cam)
    rgb = {ch: f.fg[OY - dy, OX + dx].astype(int) for ch, (dx, dy) in pos.items()}
    assert rgb["X"].argmax() == 0 and rgb["Y"].argmax() == 1 and rgb["Z"].argmax() == 2
    assert all(c.max() < 250 for c in rgb.values())       # softer than pure colours
    plain = draw(Scene(box()), cam, COLS, ROWS, "ascii")
    changed = f.chars != plain.chars
    assert not changed[:TOP].any() and not changed[-1].any() and not changed[:, LEFT + AXIS_W:].any()
    assert not changed[:, :LEFT].any()                    # only marker cells change
    untouched = ~changed
    assert (f.fg[untouched] == 255).all()                 # rest of an ascii frame stays white
    area_plain = plain.chars[TOP:TOP + AXIS_H, LEFT:LEFT + AXIS_W]
    area = f.chars[TOP:TOP + AXIS_H, LEFT:LEFT + AXIS_W]
    blank = np.array([not is_braille(ch) and ch not in "XYZxyz" for ch in area.ravel()]).reshape(area.shape)
    assert (area[blank] == area_plain[blank]).all()       # cells without marker keep the part


def test_axis_marker_nearer_wins_shared_cells():
    cam = Camera(yaw=-45, pitch=0)                         # X and Y project onto the same line
    p = _rotation(cam.yaw, cam.pitch)
    assert -p[1, 0] > -p[1, 1]                             # X is the nearer one
    pos, f = marker(cam)
    assert "X" in pos and "Y" not in pos                   # same letter cell: X keeps it
    dx, dy = pos["X"]
    assert dy == 0 and dx > 0
    line = [OX + k for k in range(1, dx) if is_braille(f.chars[OY, OX + k])]
    assert line and all(f.fg[OY, c].argmax() == 0 for c in line)   # shared dots take X's colour


def test_axis_marker_dim_when_pointing_away_and_hidden_when_small_or_flat():
    pos, f = marker(Camera(yaw=0, pitch=0))
    assert f.chars[OY, OX] == "y" and f.fg[OY, OX].max() < 150   # dim y at the origin
    pos, f = marker(Camera(yaw=0, pitch=90))
    assert f.chars[OY, OX] == "Z" and f.fg[OY, OX][2] > 200      # bright Z
    small = draw(Scene(box()), Camera(), 39, 14, "ascii", axes=True)
    assert small.fg is None and not np.isin(small.chars, list("XYZ")).any()
    assert not any(is_braille(ch) for ch in small.chars.ravel())
    img = np.linspace(0, 1, 100).reshape(10, 10)
    flat = draw(img, Camera(), COLS, ROWS, "ascii", axes=True)
    assert not np.isin(flat.chars, list("XYZ")).any()


def test_axis_marker_short_axis_still_drawn():
    cam = Camera(yaw=0, pitch=80)                          # Y projects to about 0.17
    axes, _ = _layout(cam)
    assert 1 in {i for i, _ in axes}


@pytest.mark.parametrize("style", tuple(dict.fromkeys(STYLES + ("hd", "unknown"))))
def test_axis_marker_every_style(style):
    from termcad.axes import draw_axes
    cam = Camera()
    if style in STYLES:
        pos, g = marker(cam, style)
        if style == "blocks":
            assert g.bg is not None and (g.bg[OY - pos["X"][1], OX + pos["X"][0]] == 0).all()
    else:                                                  # styles render.py may add: treated like ascii
        base = draw(Scene(box()), cam, COLS, ROWS, "ascii")
        g = draw_axes(base, cam, style)
        pos = {ch: 1 for ch in g.chars.ravel() if ch in "XYZ"}
        assert g.bg is None and g.fg is not None
    assert set(pos) == {"X", "Y", "Z"}
    assert g.chars.shape == (ROWS, COLS)
