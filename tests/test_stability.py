"""Temporal stability: a tiny turn must change few cells, and a full turn must come back exactly.

Measured at 120x40 (fraction of cells, among cells non-empty in either frame, whose character changes or
whose colour moves by more than COLOR_TOL in any channel), worst of VIEWS x {yaw + 1, pitch + 1}:

    style    torus  box   benchy     before this change (same metric)
    hd       0.23   0.23  0.37       (style did not exist)
    ascii    0.21   0.20  0.28       0.20 / 0.88 / 0.36   flat faces snapped a whole ramp step at once
    code     0.05   0.05  0.05       0.98 / 0.97 / 0.98   every character shifted when one cell appeared
    blocks   0.05   0.07  0.17       0.04 / 0.07 / 0.18

What is left is mostly real motion: the outline moves ~1.4 dots per degree at this size, curved
surfaces carry their shading along with them, and the camera-fixed light changes a face's shade by ~1%
per degree, which flips a few scattered dither dots (hd) or cells (ascii) rather than a whole face.
The limits sit a margin above the measurements, so a regression (characters shifting again, faces
snapping between ramp levels, flipping normals) fails while ordinary outline motion passes.
"""
from pathlib import Path

import numpy as np
import pytest

from termcad.render import STYLES, Scene, draw
from termcad.types import Camera
from tests.test_render import box, torus

COLS, ROWS = 120, 40
COLOR_TOL = 24
VIEWS = [(-35, 30), (60, -20), (123, 45), (10, 75), (-150, 15)]
BENCHY = Path(__file__).resolve().parent.parent / "samples" / "3DBenchy.stl"
LIMIT = {  # (torus, box, benchy) worst-view changed fraction for a 1-degree turn
    "hd": (0.30, 0.30, 0.45), "ascii": (0.28, 0.28, 0.36),
    "code": (0.10, 0.10, 0.10), "blocks": (0.10, 0.12, 0.24),
}


def changed_fraction(a, b):
    """Fraction of cells non-empty in either frame that look different."""
    live = (a.chars != " ") | (b.chars != " ")
    diff = a.chars != b.chars
    for x, y in ((a.fg, b.fg), (a.bg, b.bg)):
        if x is not None and y is not None:
            diff |= (np.abs(x.astype(int) - y.astype(int)) > COLOR_TOL).any(-1)
    return float(diff[live].mean()) if live.any() else 0.0


def worst_turn(scene, style, render=draw):
    worst = 0.0
    for yaw, pitch in VIEWS:
        here = render(scene, Camera(yaw=yaw, pitch=pitch), COLS, ROWS, style)
        for cam in (Camera(yaw=yaw + 1, pitch=pitch), Camera(yaw=yaw, pitch=pitch + 1)):
            worst = max(worst, changed_fraction(here, render(scene, cam, COLS, ROWS, style)))
    return worst


def _colored(tris):
    """Colour by region, like a multi-part 3MF: red where x > 0, blue elsewhere."""
    right = tris[:, :, 0].mean(1) > tris[:, :, 0].mean()
    return Scene(tris, np.where(right[:, None], [[200, 60, 50]], [[60, 90, 210]]).astype(np.uint8))


SCENES = {"torus": lambda: _colored(torus(80, 40)), "box": lambda: _colored(box((0, 0, 0), (3, 2, 1)))}


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("name", ["torus", "box", "benchy"])
def test_one_degree_turn_changes_few_cells(name, style):
    if name == "benchy":
        if not BENCHY.exists():
            pytest.skip("samples/3DBenchy.stl not present")
        from termcad.loaders import load
        scene = Scene(load(BENCHY).tris)
    else:
        scene = SCENES[name]()
    limit = LIMIT[style][["torus", "box", "benchy"].index(name)]
    assert worst_turn(scene, style) < limit


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("name", ["torus", "box"])
def test_direction_colours_stay_put_on_a_turn(name, style):
    """Direction tint is fixed to the part, so a 1-degree turn changes no more than shading already does."""
    limit = LIMIT[style][["torus", "box", "benchy"].index(name)]
    assert worst_turn(SCENES[name](), style, lambda *a: draw(*a, mode="direction")) < limit


@pytest.mark.parametrize("style", STYLES)
def test_full_turn_in_steps_returns_identical_frame(style):
    scene = SCENES["torus"]()
    cam = Camera(yaw=-35, pitch=30)
    first = draw(scene, cam, 80, 30, style)
    for _ in range(72):
        cam.yaw += 5
        draw(scene, cam, 80, 30, style)
    last = draw(scene, cam, 80, 30, style)
    assert cam.yaw == 325
    assert (first.chars == last.chars).all()
    for x, y in ((first.fg, last.fg), (first.bg, last.bg)):
        assert (x is None) == (y is None) and (x is None or (x == y).all())


def test_pan_does_not_crawl_the_dither():
    """hd's ordered dither is anchored to the screen: panning by a whole dither tile (8 dots = 4 cells
    across) just moves the picture, dot for dot."""
    scene = Scene(torus())
    a = draw(scene, Camera(zoom=0.5), 80, 30, "hd").chars
    b = draw(scene, Camera(zoom=0.5, pan_x=16 / 80), 80, 30, "hd").chars
    assert (a[:, :64] == b[:, 16:]).all()
