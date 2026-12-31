import numpy as np
import pytest

from partty.render import STYLES, Scene, draw
from partty.types import Camera

from .test_render import box


# ---------------------------------------------------------------- axis marker

def marker(cam, style="ascii", cols=60, rows=20):
    """Letter positions relative to the origin cell (dx right, dy up), and the frame."""
    f = draw(Scene(box()), cam, cols, rows, style, axes=True)
    oy, ox = rows - 4, 7
    pos = {}
    for r in range(rows - 7, rows):
        for c in range(15):
            ch = f.chars[r, c]
            if ch in "XYZxyz":
                pos[ch] = (c - ox, oy - r)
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
    assert pos[centre] == (0, 0)                          # letter at the origin, no "+"
    assert "+" not in f.chars[-7:, :15]


def test_axis_marker_colours_order_and_overlay():
    cam = Camera()
    pos, f = marker(cam)
    assert set(pos) == {"X", "Y", "Z"}                    # iso: all three letters visible, none covered
    oy = 20 - 4
    assert f.chars[oy, 7] == "+"
    rgb = {ch: tuple(f.fg[oy - dy, 7 + dx]) for ch, (dx, dy) in pos.items()}
    assert rgb["X"][0] > 200 and rgb["Y"][1] > 180 and rgb["Z"][2] > 200
    plain = draw(Scene(box()), cam, 60, 20, "ascii")
    changed = f.chars != plain.chars
    assert not changed[:-7].any() and not changed[:, 15:].any()   # only marker cells change
    assert (f.fg[:-7] == 255).all()                       # rest of an ascii frame stays white
    for style in STYLES:
        pos, g = marker(cam, style)
        assert set(pos) == {"X", "Y", "Z"}
        assert g.chars.shape == (20, 60)


def test_axis_marker_dim_when_pointing_away_and_hidden_when_small_or_flat():
    pos, f = marker(Camera(yaw=0, pitch=0))
    assert f.fg[16, 7].max() < 150                         # dim y at the origin
    pos, f = marker(Camera(yaw=0, pitch=90))
    assert f.fg[16, 7][2] > 200                            # bright Z
    small = draw(Scene(box()), Camera(), 39, 14, "ascii", axes=True)
    assert small.fg is None and not np.isin(small.chars, list("XYZ+")).any()
    img = np.linspace(0, 1, 100).reshape(10, 10)
    flat = draw(img, Camera(), 60, 20, "ascii", axes=True)
    assert not np.isin(flat.chars, list("XYZ")).any()
