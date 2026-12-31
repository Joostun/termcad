import numpy as np
import pytest

from termcad import render
from termcad.render import STYLES, Scene, draw
from termcad.types import Camera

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


def shades(scene, cam, cols=81, rows=41):
    """Shading of every pixel (4x2 per cell) as a ramp index, -1 = empty: the antialiasing and dither of
    the ascii characters left out, so a flat face reads as exactly one value."""
    shade = render._raster(scene, cam, cols * render.SUB_X, rows * render.SUB_Y).shade
    return np.where(np.isnan(shade), -1, np.rint(np.nan_to_num(shade) * (len(RAMP) - 1))).astype(int)


def solid_spans(mask):
    """True if every row and column of the mask is one unbroken run (convex silhouette, no cracks)."""
    for m in (mask, mask.T):
        for row in m:
            idx = np.flatnonzero(row)
            if len(idx) and not row[idx[0]:idx[-1] + 1].all():
                return False
    return True


def test_cube_iso_three_uniform_distinct_faces_no_holes():
    s = shades(Scene(box()), Camera(), 80, 40)
    vals, counts = np.unique(s[s >= 0], return_counts=True)
    assert len(vals) == 3                                  # exactly three shades: uniform faces
    assert vals.max() - vals.min() >= 4 and np.diff(vals).min() >= 2   # clearly distinguishable
    assert solid_spans(s >= 0) and solid_spans(levels(Scene(box()), Camera(), 80, 40) >= 0)
    for style in STYLES:                                   # every style shows the same solid outline
        assert solid_spans(draw(Scene(box()), Camera(), 80, 40, style).chars != " ") or style == "hd"


def test_ascii_faces_mostly_one_character():
    """Antialiased edges and a light dither near ramp boundaries, but each face reads as one shade
    (or two neighbouring ramp characters when its shade sits near a boundary)."""
    s = levels(Scene(box()), Camera(), 80, 40)
    vals, counts = np.unique(s[s >= 0], return_counts=True)
    assert np.sort(counts)[-6:].sum() > 0.93 * counts.sum()


def test_cube_iso_shows_front_right_top():
    s = shades(Scene(box()), Camera(), 80, 40)
    rows, cols = np.indices(s.shape)
    centre = lambda v: (rows[s == v].mean(), cols[s == v].mean())
    v = np.unique(s[s >= 0])
    top = max(v, key=lambda x: -centre(x)[0])              # highest on screen
    others = sorted(set(v) - {top}, key=lambda x: centre(x)[1])
    left, right = others                                   # front face on screen left, +X face on the right
    assert top == v.max()                                  # light from above: top brightest
    assert centre(right)[1] > s.shape[1] / 2 > centre(left)[1]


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
        s = shades(Scene(np.concatenate([octahedron(), box(lo, hi)])), Camera(yaw=yaw, pitch=pitch))
        n = len(np.unique(s[s >= 0]))
        if plate == side:
            assert n == 1, plate
        elif plate == {"front": "back", "back": "front", "left": "right", "right": "left",
                       "top": "bottom", "bottom": "top"}[side]:
            assert n > 1, plate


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


def test_decimation_keeps_about_max_tris():
    scene = Scene(torus(1000, 500))                        # 1M triangles
    assert 0.66 * render.MAX_TRIS <= scene.n <= 1.03 * render.MAX_TRIS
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


def test_code_style_characters_anchored_to_the_screen():
    f = draw(Scene(torus()), Camera(yaw=0, pitch=90), 80, 40, "code")
    filled = f.chars != " "
    assert not filled[18:22, 36:44].any()                  # hole stays empty
    src = render._source()[0]
    k = np.arange(80 * 40).reshape(40, 80) % len(src)      # cell (r, c) always shows source char r*cols+c
    assert (f.chars[filled] == src[k][filled]).all()
    assert "import" in "".join(src[:3000])                  # termcad's own source, in order, no whitespace
    turned = draw(Scene(torus()), Camera(yaw=3, pitch=87), 80, 40, "code")
    both = filled & (turned.chars != " ")
    assert (turned.chars[both] == f.chars[both]).all()     # a turn never shifts characters
    assert len(np.unique(f.fg[filled].reshape(-1, 3), axis=0)) > 5   # syntax colours * shading
    assert (f.fg[~filled] == 0).all()


def test_blocks_half_blocks():
    f = draw(Scene(box()), Camera(), 60, 20, "blocks")
    assert set(np.unique(f.chars)) <= {" ", "▀", "▄"} and (f.chars == "▀").any()
    lower = f.chars == "▄"
    assert (f.bg[lower] == 0).all() and (f.fg[lower] > 0).any()
    assert (f.fg[f.chars == " "] == 0).all() and (f.bg[f.chars == " "] == 0).all()


def test_decimation_keeps_shading_smooth():
    t = torus(800, 400)                                   # 640k triangles, decimated to about MAX_TRIS
    full_scene = Scene(t[:0])
    import termcad.render as r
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


def test_ascii_tints_with_file_colours_and_stays_readable():
    t = box()
    black = Scene(t, np.zeros((len(t), 3), np.uint8))
    f = draw(black, Camera(), 60, 24, "ascii")
    plain = draw(Scene(t), Camera(), 60, 24, "ascii")
    assert (f.chars == plain.chars).all()                 # same characters as ascii
    lum = f.fg[f.chars != " "] @ np.array([0.299, 0.587, 0.114])
    assert lum.min() > 60                                 # black parts never vanish into a dark terminal
    red = draw(Scene(t, np.tile([[200, 30, 30]], (len(t), 1)).astype(np.uint8)), Camera(), 60, 24, "ascii")
    px = red.fg[red.chars != " "].astype(int)
    assert (px[:, 0] > px[:, 1]).all()
    assert draw(Scene(t), Camera(), 60, 24, "ascii").fg is None   # no colours: plain
    assert draw(Scene(t, np.zeros((len(t), 3), np.uint8)), Camera(), 60, 24, "ascii", mode="off").fg is None


# ---------------------------------------------------------------- hd (braille) and fit_zoom

def dots(frame):
    """(4*rows, 2*cols) bool grid of the braille dots in an hd frame."""
    code = np.vectorize(lambda ch: 0 if ch == " " else ord(ch) - 0x2800)(frame.chars)
    rows, cols = code.shape
    out = np.zeros((rows, 4, cols, 2), bool)
    for (r, c), bit in np.ndenumerate(render.BRAILLE_BIT):
        out[:, r, :, c] = (code & bit) > 0
    return out.reshape(4 * rows, 2 * cols)


def test_hd_is_the_default_and_uses_braille():
    assert STYLES[0] == "hd"
    f = draw(Scene(torus()), Camera(), 80, 30)
    codes = np.array([ord(c) for c in f.chars.ravel()])
    assert ((codes == 32) | ((codes > 0x2800) & (codes <= 0x28FF))).all()   # blank is " ", never U+2800
    assert (codes > 0x2800).sum() > 300 and f.fg is None                     # uncoloured: terminal default
    assert draw(Scene(np.zeros((0, 3, 3))), Camera(), 20, 10, "hd").chars.tolist() == [[" "] * 20] * 10


def test_hd_outline_is_solid_and_shading_is_dot_density():
    scene = Scene(box())
    f = draw(scene, Camera(), 60, 20, "hd")
    d = dots(f)
    px = render._raster(scene, Camera(), 120, 80)
    filled = px.tri >= 0
    assert not (d & ~filled).any()                         # dots only on the part
    inner = np.zeros_like(filled)
    inner[1:-1, 1:-1] = filled[:-2, 1:-1] & filled[2:, 1:-1] & filled[1:-1, :-2] & filled[1:-1, 2:]
    assert d[filled & ~inner].all()                        # every silhouette pixel is a dot
    s = shades(scene, Camera(), 60, 20)
    lo, hi = s[s >= 0].min(), s[s >= 0].max()
    dark, bright = d[(s == lo) & inner].mean(), d[(s == hi) & inner].mean()
    assert 0.1 < dark < bright < 0.95                      # darker faces get fewer dots, none is solid


def test_hd_draws_creases():
    """The cube's three visible faces meet in a Y of crease lines inside the outline; flat faces don't."""
    scene = Scene(box())
    px = render._raster(scene, Camera(), 120, 80)
    edge = render._edges(px)
    filled = px.tri >= 0
    inner = np.zeros_like(filled)
    inner[1:-1, 1:-1] = filled[:-2, 1:-1] & filled[2:, 1:-1] & filled[1:-1, :-2] & filled[1:-1, 2:]
    face = np.where(filled, np.argmax(np.abs(scene.normals[px.tri]), -1), -1)   # 0/1/2: which axis faces
    border = np.zeros_like(filled)                         # pixels next to a pixel of another face
    border[:, :-1] |= inner[:, :-1] & (face[:, :-1] != face[:, 1:])
    border[:, 1:] |= inner[:, 1:] & (face[:, 1:] != face[:, :-1])
    border[:-1] |= inner[:-1] & (face[:-1] != face[1:])
    border[1:] |= inner[1:] & (face[1:] != face[:-1])
    crease = edge & inner
    assert crease.sum() > 60                               # three lines of dots inside the outline
    assert (crease <= border).all()                        # ... exactly where faces meet,
    assert crease.sum() >= 0.45 * border.sum()             # ... along all of it (one side of each pair)


def test_hd_colours_cells_by_part_colour():
    t = box()
    red = draw(Scene(t, np.tile([[200, 30, 30]], (len(t), 1)).astype(np.uint8)), Camera(), 60, 24, "hd")
    on = red.chars != " "
    px = red.fg[on].astype(int)
    assert (px[:, 0] > px[:, 1]).all() and (px @ [0.299, 0.587, 0.114]).min() > 60
    assert (red.fg[~on] == 0).all()
    black = draw(Scene(t, np.zeros((len(t), 3), np.uint8)), Camera(), 60, 24, "hd")
    assert (black.fg[black.chars != " "] @ np.array([0.299, 0.587, 0.114])).min() > 60   # readable


def test_hd_flat_image():
    img = np.full((20, 40), np.nan)
    img[5:15, 10:30] = np.linspace(0.2, 1, 20)
    d = dots(draw(img, Camera(), 80, 20, "hd"))
    assert d.any() and not d[:20].any()                    # dots only where the image is
    assert d[:, 80:120].mean() > d[:, 40:80].mean() > 0    # brighter to the right


def test_fit_zoom_fills_the_tighter_dimension():
    long_part = Scene(np.concatenate([box((0, 0, 0), (4, 1, 1)), box((3, 0, 0), (4, 1, 2.5))]))
    for cam in (Camera(), Camera(yaw=0, pitch=0), Camera(yaw=90, pitch=10), Camera(yaw=20, pitch=89)):
        for cols, rows in ((120, 40), (60, 40), (40, 40)):
            z = render.fit_zoom(long_part, cam, cols, rows, "hd")
            cam.zoom = z
            for style in ("hd", "ascii"):
                on = draw(long_part, cam, cols, rows, style).chars != " "
                r, c = np.flatnonzero(on.any(1)) + 0.5, np.flatnonzero(on.any(0)) + 0.5
                # Reach from the pivot (view centre), as a fraction of the half view; the tighter
                # dimension is the one that reaches further.
                reach = max(np.abs(r - rows / 2).max() / (rows / 2), np.abs(c - cols / 2).max() / (cols / 2))
                assert 0.9 <= reach <= 0.98, (cam, cols, rows, style, reach)
                assert not (on[0].any() or on[-1].any() or on[:, 0].any() or on[:, -1].any())
            cam.zoom = 1.0
    assert render.fit_zoom(long_part, Camera(), 120, 40, "ascii") > 1.2       # larger than the old fit


def test_fit_zoom_keeps_pan_and_pivot():
    scene = Scene(box((0, 0, 0), (3, 1, 1)))
    cam = Camera(yaw=30, pitch=20, pan_x=0.1)
    z = render.fit_zoom(scene, cam, 100, 40, "hd")
    assert cam.pan_x == 0.1 and cam.zoom == 1.0            # pure function, camera untouched
    centre = lambda cam: np.argwhere(draw(scene, cam, 100, 40, "ascii").chars != " ").mean(0)
    a = centre(Camera(yaw=30, pitch=20, zoom=z))
    b = centre(Camera(yaw=31, pitch=20, zoom=z))
    assert np.abs(a - (19.5, 49.5)).max() < 1.5 and np.abs(a - b).max() < 0.5   # centred, no drift


def test_fit_zoom_edge_cases():
    assert render.fit_zoom(np.full((4, 6), 0.5), Camera(), 80, 24, "hd") == 1.0
    assert render.fit_zoom(Scene(np.zeros((0, 3, 3))), Camera(), 80, 24, "hd") == 1.0
    for cols, rows in ((0, 0), (0, 10), (10, 0), (-3, 5)):
        assert render.fit_zoom(Scene(box()), Camera(), cols, rows, "hd") == 1.0
    flat = Scene([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])     # seen edge-on from the front: zero height
    z = render.fit_zoom(flat, Camera(yaw=0, pitch=0), 80, 24, "hd")
    assert np.isfinite(z) and z > 0
    for style in STYLES:
        assert render.fit_zoom(Scene(box()), Camera(), 80, 24, style) == pytest.approx(
            render.fit_zoom(Scene(box()), Camera(), 80, 24, "hd"))


# ---------------------------------------------------------------- tree: hidden / highlight

def two_boxes():
    """Box A (triangles 0..12) on the left, box B (12..24) on the right, a dropped triangle in between."""
    bad = [[[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]]]
    return np.concatenate([box((0, 0, 0), (1, 1, 1)), bad, box((2, 0, 0), (3, 1, 1))])


def test_scene_src_maps_drawn_triangles_to_input_indices():
    s = Scene(two_boxes())
    assert s.n == 24 and list(s.src) == list(range(12)) + list(range(13, 25))
    assert s.select((13, 25)).sum() == 12 and not s.select((13, 25))[:12].any()
    assert s.select([(0, 1), (24, 25)]).sum() == 2
    mask = np.zeros(25, bool)
    mask[:12] = True
    assert (s.select(mask) == (np.arange(24) < 12)).all()
    t = torus(1000, 500)                                  # 1M triangles, decimated
    d = Scene(t)
    assert d.src.shape == (d.n,) and (np.diff(d.src) > 0).all() and d.src.max() < len(t)
    near = np.abs(d.v - (t[d.src] - 0) / np.abs(t).max()).max()   # each kept triangle sits near its source
    assert near < 0.05
    half = len(t) // 2
    m = d.select((0, half))
    assert 0.4 < m.mean() < 0.6                                     # about half the drawn ones


@pytest.mark.parametrize("style", STYLES)
def test_hidden_triangles_are_not_drawn(style):
    s = Scene(two_boxes())
    cam = Camera(yaw=0, pitch=0)
    full = draw(s, cam, 60, 20, style).chars != " "
    a_hidden = draw(s, cam, 60, 20, style, hidden=(0, 12)).chars != " "
    only_b = draw(Scene(box((2, 0, 0), (3, 1, 1)) * 1.0), cam, 60, 20, style)
    assert a_hidden.sum() < full.sum() and not a_hidden[:, :28].any()     # box A (left) is gone
    assert a_hidden[:, 32:].sum() == full[:, 32:].sum()                   # box B untouched
    assert draw(s, cam, 60, 20, style, hidden=[(0, 12), (13, 25)]).chars.tolist() == \
        np.full((20, 60), " ").tolist()
    assert only_b.chars.shape == (20, 60)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("mode", ["off", "direction", "solid"])
def test_highlight_tints_only_its_cells_in_every_style_and_mode(style, mode):
    s = Scene(two_boxes())
    cam = Camera(yaw=0, pitch=30)                                      # front and top: two shades
    plain = draw(s, cam, 60, 20, style, mode=mode)
    hl = draw(s, cam, 60, 20, style, mode=mode, highlight=(13, 25))   # box B, on the right
    assert (hl.chars == plain.chars).all()                             # shading characters untouched
    fg = hl.fg
    on = hl.chars != " "
    pf = plain.fg if plain.fg is not None else np.full_like(fg, 255)
    changed = (fg != pf).any(-1) & on
    if style == "blocks":
        changed |= (hl.bg != plain.bg).any(-1) & on
    assert changed[:, 32:].sum() > 0.8 * on[:, 32:].sum()               # box B: accent
    assert not changed[:, :28].any()                                  # box A: as before
    rgb = fg[:, 32:][on[:, 32:]].astype(float)
    accent = render.HIGHLIGHT_RGB / render.HIGHLIGHT_RGB.max()
    tint = rgb / rgb.max(1, keepdims=True)
    assert np.abs(tint - accent).max() < 0.05                         # the accent hue, shaded
    assert rgb.min() > 60                                             # and readable
    assert len(np.unique(rgb.sum(1))) > 1 or style == "blocks"        # still shaded, not flat


def test_highlight_of_hidden_or_nothing_changes_nothing():
    s = Scene(two_boxes())
    cam = Camera()
    plain = draw(s, cam, 60, 20, "hd")
    for sel in (None, (100, 200), []):
        f = draw(s, cam, 60, 20, "hd", highlight=sel)
        assert (f.chars == plain.chars).all() and f.fg is None
    f = draw(s, cam, 60, 20, "hd", highlight=(0, 12), hidden=(0, 12))
    assert f.fg is None
    img = draw(np.ones((4, 4)), cam, 20, 10, "hd", highlight=(0, 3), hidden=(0, 3))   # flat image: ignored
    assert (img.chars != " ").any()


def test_focus_and_pan_to_centre_a_component():
    s = Scene(two_boxes())
    cam = Camera(yaw=0, pitch=0)
    zoom, centre = render.focus(s, cam, 60, 20, (13, 25))
    assert zoom > render.fit_zoom(s, cam, 60, 20) and centre[0] > 0.3
    cam.zoom = zoom
    cam.pan_x, cam.pan_y = render.pan_to(centre, cam, 60, 20)
    on = draw(s, cam, 60, 20, "ascii", hidden=(0, 12)).chars != " "
    rows, cols = np.nonzero(on)
    assert abs((cols.min() + cols.max()) / 2 - 29.5) <= 1 and abs((rows.min() + rows.max()) / 2 - 9.5) <= 1
    assert rows.max() - rows.min() + 1 >= 0.85 * 20 or cols.max() - cols.min() + 1 >= 0.85 * 60   # fills the view
    assert render.focus(s, cam, 60, 20, (100, 200)) is None
