import numpy as np
import pytest

from partty.render import STYLES, Scene, draw
from partty.types import Camera

RAMP = ".,-~:;=!*#$@"


def box(lo=(0, 0, 0), hi=(1, 1, 1)):
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(faces)]


def octahedron(r=0.5):
    p = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]], float)
    return np.array([[p[a], p[b], p[c]] for a in (0, 1) for b in (2, 3) for c in (4, 5)])


def torus(nu=80, nv=40, big=1.0, small=0.4):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False),
                       np.linspace(0, 2 * np.pi, nv, endpoint=False), indexing="ij")
    ring = big + small * np.cos(v)
    p = np.stack([ring * np.cos(u), ring * np.sin(u), small * np.sin(v)], -1)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a, b = p[i, j], p[(i + 1) % nu, j]
    c, d = p[(i + 1) % nu, (j + 1) % nv], p[i, (j + 1) % nv]
    return np.concatenate([np.stack([a, b, c], -2), np.stack([a, c, d], -2)]).reshape(-1, 3, 3)


def levels(scene, cam, cols=81, rows=41):
    """Ascii ramp index per cell, -1 = empty."""
    chars = draw(scene, cam, cols, rows, "ascii").chars
    lut = {ch: i for i, ch in enumerate(RAMP)} | {" ": -1}
    return np.vectorize(lut.__getitem__)(chars)


def solid_spans(mask):
    """True if every row and column of the mask is one unbroken run (convex silhouette, no cracks)."""
    for m in (mask, mask.T):
        for row in m:
            idx = np.flatnonzero(row)
            if len(idx) and not row[idx[0]:idx[-1] + 1].all():
                return False
    return True


def test_cube_iso_three_uniform_distinct_faces_no_holes():
    s = levels(Scene(box()), Camera(), 80, 40)
    vals, counts = np.unique(s[s >= 0], return_counts=True)
    assert len(vals) == 3                                  # exactly three shades: uniform faces
    assert vals.max() - vals.min() >= 4 and np.diff(vals).min() >= 2   # clearly distinguishable
    assert solid_spans(s >= 0)


def test_cube_iso_shows_front_right_top():
    s = levels(Scene(box()), Camera(), 80, 40)
    rows, cols = np.indices(s.shape)
    centre = lambda v: (rows[s == v].mean(), cols[s == v].mean())
    v = np.unique(s[s >= 0])
    top = max(v, key=lambda x: -centre(x)[0])              # highest on screen
    others = sorted(set(v) - {top}, key=lambda x: centre(x)[1])
    left, right = others                                   # front face on screen left, +X face on the right
    assert top == v.max()                                  # light from above: top brightest
    assert centre(right)[1] > 40 > centre(left)[1]


def test_torus_top_view_has_hole_and_unbroken_ring():
    s = levels(Scene(torus()), Camera(yaw=0, pitch=90), 80, 40) >= 0
    yy, xx = np.indices(s.shape)
    r = np.hypot((xx + 0.5 - 40) / 40, (yy + 0.5 - 20) / 20) * 1.4    # model units (outer radius 1.4)
    assert not s[r < 0.52].any()                           # the hole (inner radius 0.6)
    assert s[(r > 0.68) & (r < 1.32)].all()                # the ring, no gaps
    assert not s[r > 1.48].any()


@pytest.mark.parametrize("yaw,pitch", [(-35, 30), (10, 80), (60, -20), (123, 45), (0, 0)])
def test_no_cracks_blocks_torus(yaw, pitch):
    f = draw(Scene(torus(150, 70)), Camera(yaw=yaw, pitch=pitch), 100, 40, "blocks")
    filled = np.zeros((80, 100), bool)
    filled[0::2] = f.chars == "▀"
    filled[1::2] = (f.chars == "▄") | ((f.chars == "▀") & f.bg.any(-1))
    inner = filled[1:-1, 1:-1]
    surrounded = filled[:-2, 1:-1] & filled[2:, 1:-1] & filled[1:-1, :-2] & filled[1:-1, 2:]
    assert not (~inner & surrounded).any()                # no isolated empty pixel = no crack


# An octahedron with a big thin plate on one side. If the plate is between us and the octahedron we see one
# flat shade; if it is behind, the octahedron's tilted faces show several shades.
PLATES = {"front": ((-2, -1.1, -2), (2, -1, 2)), "back": ((-2, 1, -2), (2, 1.1, 2)),
          "left": ((-1.1, -2, -2), (-1, 2, 2)), "right": ((1, -2, -2), (1.1, 2, 2)),
          "bottom": ((-2, -2, -1.1), (2, 2, -1)), "top": ((-2, -2, 1), (2, 2, 1.1))}
VIEWS = {"front": (0, 0), "left": (90, 0), "right": (-90, 0), "back": (180, 0), "top": (0, 90), "bottom": (0, -90)}


@pytest.mark.parametrize("side", list(VIEWS))
def test_named_views(side):
    yaw, pitch = VIEWS[side]
    for plate, (lo, hi) in PLATES.items():
        s = levels(Scene(np.concatenate([octahedron(), box(lo, hi)])), Camera(yaw=yaw, pitch=pitch))
        shades = len(np.unique(s[s >= 0]))
        if plate == side:
            assert shades == 1, plate
        elif plate == {"front": "back", "back": "front", "left": "right", "right": "left",
                       "top": "bottom", "bottom": "top"}[side]:
            assert shades > 1, plate


def weighted_end(axis, sign):
    """A thin rod along `axis` (centred, so the bbox stays centred) with a fat block on its `sign` end."""
    lo, hi = np.full(3, -0.05), np.full(3, 0.05)
    lo[axis], hi[axis] = -1, 1
    blo, bhi = np.full(3, -0.2), np.full(3, 0.2)
    blo[axis], bhi[axis] = (0.6, 1) if sign > 0 else (-1, -0.6)
    return Scene(np.concatenate([box(lo, hi), box(blo, bhi)]))


def centre_of_mass(scene, cam):
    return np.argwhere(levels(scene, cam) >= 0).mean(0) - (20, 40)       # (down, right) from view centre


def test_screen_axes_and_rotation_direction():
    front = Camera(yaw=0, pitch=0)
    assert centre_of_mass(weighted_end(0, +1), front)[1] > 5       # +X is screen right
    assert centre_of_mass(weighted_end(2, +1), front)[0] < -3      # +Z is screen up
    # Right arrow (yaw += 5) brings the screen-left side toward the viewer, so the front (-Y) end swings right.
    assert centre_of_mass(weighted_end(1, -1), Camera(yaw=20, pitch=0))[1] > 3
    # Up arrow (pitch += 5) brings the top into view, so the front end moves down the screen.
    assert centre_of_mass(weighted_end(1, -1), Camera(yaw=0, pitch=20))[0] > 1.5


def test_zoom_and_pan():
    scene = Scene(box())
    area = lambda cam: (levels(scene, cam) >= 0).sum()
    assert area(Camera(zoom=0.8)) > 3 * area(Camera(zoom=0.4))
    centre = lambda cam: np.argwhere(levels(scene, cam) >= 0).mean(0)
    base = centre(Camera(zoom=0.5))
    right_up = centre(Camera(zoom=0.5, pan_x=0.2, pan_y=0.2))
    assert right_up[1] - base[1] == pytest.approx(0.2 * 81, abs=1.5)
    assert base[0] - right_up[0] == pytest.approx(0.2 * 41, abs=1.5)


@pytest.mark.parametrize("style", STYLES)
def test_bounding_sphere_never_clips(style):
    tris = np.concatenate([box((0, 0, 0), (3, 1, 0.5)), box((2.5, 0, 0), (3, 1, 2))])   # off-centre, long
    scene = Scene(tris * 100 + 50)
    for yaw in range(0, 360, 20):
        for pitch in range(-90, 91, 30):
            small = draw(scene, Camera(yaw=yaw, pitch=pitch), 60, 20, style).chars != " "
            # Same pixel scale on a canvas twice as big: nothing may lie outside the small view.
            big = draw(scene, Camera(yaw=yaw, pitch=pitch, zoom=0.5), 120, 40, style).chars != " "
            assert small.sum() == big.sum() > 0
            assert (big[10:30, 30:90] == small).all()


def test_decimation_keeps_about_150k():
    scene = Scene(torus(1000, 500))                        # 1M triangles
    assert 100_000 <= scene.n <= 155_000
    s = levels(scene, Camera(yaw=0, pitch=90), 80, 40) >= 0
    assert not s[18:22, 36:44].any() and s[(np.indices(s.shape)[0] == 20)].sum() > 20


def test_scene_normals_and_degenerates():
    tris = np.concatenate([box(), [[[0, 0, 0], [1, 1, 1], [2, 2, 2]]], [[[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]]]])
    scene = Scene(tris)
    assert scene.n == 12
    assert np.allclose(np.linalg.norm(scene.normals, axis=1), 1)
    assert np.abs(scene.v.reshape(-1, 3)).max() <= 1 + 1e-9


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("cols,rows", [(0, 0), (0, 5), (5, 0), (1, 1), (2, 1), (3, 2), (120, 40)])
def test_shapes_dtypes_and_tiny_sizes(style, cols, rows):
    for subject in (Scene(box()), Scene(np.zeros((0, 3, 3))), np.full((4, 6), 0.5)):
        f = draw(subject, Camera(zoom=50, pan_x=3), cols, rows, style)
        f = draw(subject, Camera(), cols, rows, style)
        assert f.chars.shape == (rows, cols) and f.chars.dtype == np.dtype("<U1")
        for c in (f.fg, f.bg):
            assert c is None or (c.shape == (rows, cols, 3) and c.dtype == np.uint8)
        if style == "code":
            assert f.fg is not None
        if style == "blocks":
            assert f.fg is not None and f.bg is not None


def test_unknown_style():
    with pytest.raises(ValueError):
        draw(Scene(box()), Camera(), 10, 10, "fancy")


def test_flat_image():
    img = np.full((20, 40), np.nan)
    img[5:15, 10:30] = np.linspace(0, 1, 20)               # brightness ramp left to right
    f = draw(img, Camera(), 80, 20, "ascii")               # 40x20 px image fills the view
    filled = f.chars != " "
    cols = np.flatnonzero(filled.any(0))
    assert len(cols) == 40 and filled.sum() == 40 * 10     # fits height: 2 cols, 1 row per pixel
    row = f.chars[10][filled[10]]
    assert row[0] == "." and row[-1] == "@"
    assert (draw(img, Camera(yaw=90, pitch=60), 80, 20, "ascii").chars == f.chars).all()   # ignores rotation
    zoomed = draw(img, Camera(zoom=2), 80, 20, "ascii").chars != " "
    assert zoomed.sum() > 1.5 * filled.sum()
    panned = draw(img, Camera(pan_x=0.25), 80, 20, "ascii").chars != " "
    assert np.flatnonzero(panned.any(0)).mean() == pytest.approx(cols.mean() + 20, abs=1)
    b = draw(img, Camera(), 80, 20, "blocks")
    assert (b.fg[b.chars == " "] == 0).all()


def test_code_style_flows_through_filled_cells_only():
    f = draw(Scene(torus()), Camera(yaw=0, pitch=90), 80, 40, "code")
    filled = f.chars != " "
    assert not filled[18:22, 36:44].any()                  # hole stays empty
    text = "".join(f.chars[filled])
    from partty.render import _source
    src = "".join(_source()[0])
    assert text == src[:len(text)] and "import" in text      # partty's own source, in order, no whitespace
    assert len(np.unique(f.fg[filled].reshape(-1, 3), axis=0)) > 5   # syntax colours * shading
    assert (f.fg[~filled] == 0).all()


def test_blocks_half_blocks():
    f = draw(Scene(box()), Camera(), 60, 20, "blocks")
    assert set(np.unique(f.chars)) <= {" ", "▀", "▄"} and (f.chars == "▀").any()
    lower = f.chars == "▄"
    assert (f.bg[lower] == 0).all() and (f.fg[lower] > 0).any()
    assert (f.fg[f.chars == " "] == 0).all() and (f.bg[f.chars == " "] == 0).all()


def test_decimation_keeps_shading_smooth():
    t = torus(600, 300)                                   # 360k triangles, decimated to ~150k
    full_scene = Scene(t[:0])
    import partty.render as r
    keep, r.MAX_TRIS = r.MAX_TRIS, 10**9
    try:
        full = Scene(t)
    finally:
        r.MAX_TRIS = keep
    dec = Scene(t)
    assert dec.n < full.n and full_scene.n == 0
    a, b = levels(full, Camera(), 120, 60), levels(dec, Camera(), 120, 60)
    both = (a >= 0) & (b >= 0)
    assert np.mean(np.abs(a - b)[both] > 2) < 0.02       # >2 ramp steps off on under 2% of pixels


# ---------------------------------------------------------------- colour

def test_scene_keeps_colours_aligned_through_drops_and_decimation():
    tris = np.concatenate([box(), [[[0, 0, 0], [1, 1, 1], [2, 2, 2]]], [[[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]]]])
    colors = np.zeros((len(tris), 3), np.uint8)
    colors[:6] = (255, 0, 0)
    colors[6:12] = (0, 0, 255)
    s = Scene(tris, colors)
    assert s.colors.shape == (12, 3)
    assert (s.colors[:6, 0] > s.colors[:6, 2]).all() and (s.colors[6:, 2] > s.colors[6:, 0]).all()
    t = torus(1000, 500)                                  # 1M triangles, decimated
    half = (t[:, :, 0].mean(1) > 0)
    c = np.where(half[:, None], [[255, 0, 0]], [[0, 0, 255]]).astype(np.uint8)
    d = Scene(t, c)
    assert d.colors.shape == (d.n, 3)
    x = d.v[:, :, 0].mean(1)
    assert (d.colors[x > 0.05, 0] > 200).all() and (d.colors[x < -0.05, 2] > 200).all()


def test_color_style_tints_and_stays_readable():
    t = box()
    black = Scene(t, np.zeros((len(t), 3), np.uint8))
    f = draw(black, Camera(), 60, 24, "color")
    plain = draw(Scene(t), Camera(), 60, 24, "ascii")
    assert (f.chars == plain.chars).all()                 # same characters as ascii
    lum = f.fg[f.chars != " "] @ np.array([0.299, 0.587, 0.114])
    assert lum.min() > 60                                 # black parts never vanish into a dark terminal
    red = draw(Scene(t, np.tile([[200, 30, 30]], (len(t), 1)).astype(np.uint8)), Camera(), 60, 24, "color")
    px = red.fg[red.chars != " "].astype(int)
    assert (px[:, 0] > px[:, 1]).all()
    assert draw(Scene(t), Camera(), 60, 24, "color").fg is None   # no colours: plain
    assert draw(Scene(t, np.zeros((len(t), 3), np.uint8)), Camera(), 60, 24, "ascii").fg is None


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
