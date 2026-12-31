import asyncio
import os
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from textual import events

import termcad.app as app_mod
from termcad.app import CommandList, Panel, Termcad, Prompt, View, frame_to_strips, help_text, norm_yaw, parse_path
from termcad.types import Frame, LoadError, Model


class FakeRender:
    STYLES = ("hd", "ascii", "code", "blocks")
    FIT = 2.0  # fit_zoom's answer: the part fills the view at twice the bounding-sphere zoom

    def __init__(self):
        self.draws = 0
        self.fits = []  # (yaw, pitch, cols, rows, style) for every fit_zoom call
        self.Scene = lambda tris, colors=None: SimpleNamespace(n=len(tris))

    def fit_zoom(self, scene, camera, cols, rows, style):
        self.fits.append((camera.yaw, camera.pitch, cols, rows, style))
        return self.FIT

    def focus(self, scene, camera, cols, rows, sel):
        self.focused = sel
        return 8.0, np.array([0.5, 0.0, 0.0])

    def pan_to(self, point, camera, cols, rows):
        return float(-point[0] * camera.zoom), 0.0

    def draw(self, source, camera, cols, rows, style, axes=False, mode=None, solid=None, highlight=None,
             hidden=None):
        self.draws += 1
        self.axes = axes
        self.highlight, self.hidden = highlight, hidden
        self.mode, self.solid = mode, solid
        chars = np.full((rows, cols), "#", dtype="<U1")
        fg = np.zeros((rows, cols, 3), np.uint8)
        fg[:, : cols // 2] = 200
        return Frame(chars, fg)


TRI = np.array([[[0, 0, 0], [84, 0, 0], [0, 40, 22.5]]], float)
GATE = threading.Event()


def fake_load(path, cancel=None):
    path = Path(path)
    if path.name.startswith("bad"):
        raise LoadError(f"{path.name}: file is damaged")
    if path.name.startswith("slow"):
        GATE.wait(5)
    if path.name.startswith("flat"):
        return Model(path, image=np.zeros((4, 4)), note="flat preview: cannot turn")
    return Model(path, tris=TRI.copy())


@pytest.fixture
def fr(monkeypatch):
    r = FakeRender()
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", fake_load)
    GATE.clear()
    return r


async def settle(app, pilot):
    await app.workers.wait_for_complete()
    t = getattr(app, "_load_thread", None)              # loads run in their own thread
    while t is not None and t.is_alive():
        await asyncio.sleep(0.005)
    await pilot.pause()
    await pilot.pause()


def status(app):
    return str(app.query_one("#status").render())


async def test_idle_draws_nothing(fr, monkeypatch):
    details = []
    plain_draw = fr.draw

    def draw(source, camera, cols, rows, style, detail="full", **kw):   # a renderer with simplified frames
        details.append(detail)
        return plain_draw(source, camera, cols, rows, style, **kw)

    monkeypatch.setattr(fr, "draw", draw)
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert fr.draws >= 1 and details[-1] == "full"
        n = fr.draws
        await asyncio.sleep(2)
        assert fr.draws == n                          # idle after a full frame: nothing at all
        await pilot.press("right")
        await pilot.pause()
        await asyncio.sleep(2)
        assert details[n:] == ["fast", "full"]        # a turn: one simplified frame, then one full frame
        assert fr.draws == n + 2                      # and then nothing while idle


async def test_fifty_arrows_coalesce_and_stop(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        n = fr.draws
        for _ in range(50):  # queue all 50 at once, faster than any frame
            app.post_message(events.Key("right", None))
        await pilot.pause()
        await pilot.pause()
        assert app.camera.yaw == norm_yaw(-35 + 250) == -145
        used = fr.draws - n
        assert 1 <= used <= 3
        await pilot.pause(0.3)
        assert fr.draws - n == used
        assert "yaw -145" in status(app)


async def test_keys(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        c = app.camera
        await pilot.press("shift+right")
        assert c.yaw == 10
        await pilot.press("shift+up", "shift+up", "shift+up")
        assert c.pitch == 90
        await pilot.press("down")
        assert c.pitch == 85
        await pilot.press("shift+down", "shift+down", "shift+down", "shift+down", "shift+down")
        assert c.pitch == -90
        for key, (yaw, pitch) in zip("1234567", app_mod.VIEWS.values()):
            await pilot.press(key)
            assert (app.camera.yaw, app.camera.pitch) == (yaw, pitch)
        assert app.style == "hd"                          # default style is STYLES[0]
        await pilot.press("m")
        assert app.style == "ascii"
        await pilot.press("m", "m", "m")
        assert app.style == "hd"
        await pilot.press("plus")
        await pilot.pause()
        assert app.user_zoom == pytest.approx(1.25) and app.camera.zoom == pytest.approx(2.5)
        await pilot.press("minus", "minus")
        assert app.user_zoom == pytest.approx(0.8) and app.camera.zoom == pytest.approx(1.6)
        await pilot.press("d", "w")
        assert (app.camera.pan_x, app.camera.pan_y) == pytest.approx((0.05, 0.05))
        await pilot.press("a", "a", "s")
        assert (app.camera.pan_x, app.camera.pan_y) == pytest.approx((-0.05, 0.0))
        await pilot.press("left", "r")
        await pilot.pause()
        assert vars(app.camera) == vars(app_mod.Camera(zoom=fr.FIT)) and app.user_zoom == 1.0
        await pilot.press("slash")
        prompt = app.query_one(Prompt)
        assert prompt.has_focus and prompt.value == "/"
        await pilot.press("escape")
        assert app.query_one(View).has_focus and prompt.value == ""
        await pilot.press("q")
        assert not app.is_running


async def test_bad_open_keeps_model(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        old = app.model
        assert "84.0 x 40.0 x 22.5 mm" in str(app.query_one("#header").render())
        await pilot.press("slash", *"open bad.stl", "enter")
        await settle(app, pilot)
        assert app.model is old
        assert "bad.stl: file is damaged" in status(app)


async def test_stale_result_discarded(fr):
    app = Termcad()
    async with app.run_test(size=(80, 30)) as pilot:
        app.open_path(Path("slow.stl"))
        await pilot.pause()
        app.open_path(Path("fast.stl"))
        await pilot.pause(0.2)
        GATE.set()
        await settle(app, pilot)
        assert app.model.path.name == "fast.stl"


async def test_flat_preview_arrow_shows_note(fr):
    app = Termcad("flat.sldprt")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        app.message = ""
        await pilot.press("right", "plus")
        assert app.camera.yaw == -35 and app.camera.zoom == pytest.approx(1.25)
        assert "flat preview: cannot turn" in status(app)
        assert "flat preview" in str(app.query_one("#header").render())


async def test_browse_and_paste(fr, tmp_path):
    for name in ("b.stl", "a.STL", "c.3mf", "notes.txt"):
        (tmp_path / name).write_text("x")
    app = Termcad(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert app.model.path.name == "a.STL"
        await pilot.press("right_square_bracket")
        await settle(app, pilot)
        assert app.model.path.name == "b.stl"
        await pilot.press("left_square_bracket", "left_square_bracket")
        await settle(app, pilot)
        assert app.model.path.name == "c.3mf"
        app.query_one(View).post_message(app_mod.events.Paste(f"'{tmp_path / 'b.stl'}'"))
        await settle(app, pilot)
        assert app.model.path.name == "b.stl"
        await pilot.press("slash", *"nope", "enter")
        await pilot.pause()
        assert "unknown command" in status(app)


def test_parse_path():
    assert parse_path("'/a b/c.stl'") == Path("/a b/c.stl")
    assert parse_path('"/a b/c.stl"\n') == Path("/a b/c.stl")
    assert parse_path("file:///tmp/my%20part.stl") == Path("/tmp/my part.stl")
    assert parse_path("~/x.stl") == Path.home() / "x.stl"
    if os.name != "nt":
        assert parse_path(r"/a\ b/c\ d.stl") == Path("/a b/c d.stl")
    assert parse_path("   ") is None


async def test_suggester(tmp_path, monkeypatch):
    (tmp_path / "bracket.stl").write_text("x")
    (tmp_path / "sub").mkdir()
    s = app_mod.PathSuggester()
    assert await s.get_suggestion("/op") == "/open "
    assert await s.get_suggestion("/view to") == "/view top"
    assert await s.get_suggestion(f"/open {tmp_path}/br") == f"/open {tmp_path}/bracket.stl"
    assert await s.get_suggestion(f"/open {tmp_path}/su") == f"/open {tmp_path}/sub/"


def test_frame_to_strips_groups_runs():
    chars = np.array([list("ab  "), list("cdef")], dtype="<U1")
    fg = np.zeros((2, 4, 3), np.uint8)
    fg[:, 2:] = 255
    strips = frame_to_strips(Frame(chars, fg))
    assert [s.text for s in strips] == ["ab  ", "cdef"]
    assert [len(list(s)) for s in strips] == [2, 2]
    assert frame_to_strips(Frame(chars))[1].text == "cdef"


def tiny_stl(path):
    tris = [((0, 0, 0), (10, 0, 0), (0, 10, 0)), ((0, 0, 0), (0, 10, 0), (0, 0, 10)),
            ((0, 0, 0), (0, 0, 10), (10, 0, 0)), ((10, 0, 0), (0, 0, 10), (0, 10, 0))]
    data = b"\0" * 80 + struct.pack("<I", len(tris))
    for t in tris:
        data += struct.pack("<12fH", 0, 0, 0, *[v for p in t for v in p], 0)
    path.write_bytes(data)


def test_cli_print(tmp_path, capsys):
    from termcad.cli import main

    f = tmp_path / "t.stl"
    tiny_stl(f)
    assert main([str(f), "--print", "--size", "40x20", "--view", "iso"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) <= 20 and any(l.strip() for l in lines)
    assert all(l == l.rstrip() for l in lines) and "\x1b" not in out

    bad = tmp_path / "bad.stl"
    bad.write_bytes(b"garbage")
    assert main([str(bad), "--print", "--size", "40x20"]) == 1
    err = capsys.readouterr().err
    assert "termcad:" in err and "Traceback" not in err


def test_cli_passes_style_and_view_to_app(monkeypatch):
    from termcad import cli
    seen = {}
    monkeypatch.setattr(app_mod.Termcad, "run", lambda self: seen.update(style=self.style, cam=self.camera))
    assert cli.main(["x.stl", "--style", "blocks", "--view", "top"]) == 0
    assert seen["style"] == "blocks" and (seen["cam"].yaw, seen["cam"].pitch) == (0, 90)
    with pytest.raises(SystemExit):
        cli.main(["x.stl", "--style", "nope"])


def test_cli_print_plain_unless_color(tmp_path, capsys):
    from termcad.cli import main
    f = tmp_path / "t.stl"
    tiny_stl(f)
    assert main([str(f), "--print", "--style", "code", "--size", "40x12"]) == 0
    assert "\x1b[" not in capsys.readouterr().out
    assert main([str(f), "--print", "--style", "code", "--size", "40x12", "--color"]) == 0
    assert "\x1b[" in capsys.readouterr().out


async def test_colour_hint_and_accent_errors(fr, monkeypatch):
    monkeypatch.setattr(app_mod, "load", lambda p, cancel=None: Model(Path(p), tris=TRI.copy(), colors=np.zeros((1, 3), np.uint8))
                        if not Path(p).name.startswith("bad") else fake_load(p))
    app = Termcad("part.3mf")
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        assert app.color_mode == "file" and status(app).rstrip().endswith("hd   file")
        app.run_command("/open bad.stl")
        await settle(app, pilot)
        assert app.error and "damaged" in status(app)
        assert app.model.colors is not None                # old part kept


async def test_x_toggles_axes_without_extra_redraws(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert fr.axes is True
        n = fr.draws
        await pilot.press("x")
        await pilot.pause()
        assert fr.axes is False and fr.draws == n + 1     # one key, one frame
        await pilot.pause(0.5)
        assert fr.draws == n + 1


def test_status_line_hints_and_view(fr):
    app = Termcad()
    app.status_text  # bound method works without mounting for pure formatting
    t = app.status_text(100).plain
    assert t.startswith("←↑↓→ turn   +/- zoom   m style   c color   ? help") and t.endswith("iso   1.0x   hd   off")
    assert len(t) == 100
    app.camera.yaw = -120
    app.camera.pitch = 15
    assert app.status_text(100).plain.endswith("yaw -120  pitch 15   1.0x   hd   off")
    app.camera.yaw, app.camera.pitch = 0, 0
    assert "front" in app.status_text(100).plain
    narrow = app.status_text(50).plain                    # hints drop from the right, "? help" stays
    assert "? help" in narrow and "m style" not in narrow and narrow.endswith("front   1.0x   hd   off")
    assert "? help" in app.status_text(24).plain
    keys = [s for s in app.status_text(100).spans if s.style.bold]
    assert keys                                            # keys are bold


def test_help_panel_fits_80x24_two_columns_and_one_column_when_narrow():
    wide = help_text(72).plain.split("\n")
    assert max(map(len, wide)) <= 80 - 6 and len(wide) <= 24 - 4
    assert "MOVE" in wide[0] and "VIEW" in wide[0]
    narrow = help_text(40).plain.split("\n")
    assert max(map(len, narrow)) <= 32 and not any("MOVE" in l and "VIEW" in l for l in narrow)
    text = "\n".join(wide)
    assert "TREE" in wide[0]                                  # three columns at 80x24
    for key in ("shift+↑↓←→", "ctrl+↑↓←→", "w a s d", "axis marker", "previous file", "/open <path>", "/info", "q  quit",
                "show / hide panel", "tree ↔ part", "collapse / expand", "zoom to it", "hide / show it"):
        assert key in text


async def test_help_opens_and_closes_without_drawing(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        n = fr.draws
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(app.screen, Panel)
        await pilot.press("question_mark")
        await pilot.pause()
        assert not isinstance(app.screen, Panel)
        app.run_command("/help")
        await pilot.pause()
        assert isinstance(app.screen, Panel)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, Panel)
        await pilot.press("right")                          # keys reach the view again
        await pilot.pause()
        assert app.camera.yaw == -30
        assert fr.draws - n <= 2


async def test_slash_lists_matching_commands(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        prompt = app.query_one(Prompt)
        assert prompt.placeholder == "Press / for commands, or drop a file here"
        listing = app.query_one(CommandList)
        assert not listing.display
        await pilot.press("slash")
        await pilot.pause()
        assert listing.display and "/open" in str(listing.render()) and "/quit" in str(listing.render())
        await pilot.press("s")
        await pilot.pause()
        shown = str(listing.render())
        assert "/style" in shown and "hd ascii code blocks" in shown and "/open" not in shown
        await pilot.press("escape")
        await pilot.pause()
        assert not listing.display


async def test_keys_in_same_read_as_slash_go_to_prompt(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        style, cam = app.style, (app.camera.pan_x, app.camera.pan_y)
        for ch in "/view top":                           # one burst, like tmux send-keys or a text expander
            key = {"/": "slash", " ": "space"}.get(ch, ch)
            app.post_message(events.Key(key, ch))
        await pilot.pause()
        await pilot.pause()
        assert app.query_one(Prompt).value == "/view top"
        assert app.style == style and (app.camera.pan_x, app.camera.pan_y) == cam   # m/s/w... not taken as view keys
        await pilot.press("enter")
        await pilot.pause()
        assert (app.camera.yaw, app.camera.pitch) == (0, 90)


async def test_lone_slash_and_slash_then_drop(fr, tmp_path):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        app.run_command("/")
        assert app.message == "" and app.current == Path("part.stl")
        await pilot.press("slash")
        await pilot.pause()
        prompt = app.query_one(Prompt)
        prompt.post_message(events.Paste(f"'{tmp_path}/cu be.stl'"))
        await pilot.pause()
        assert prompt.value == f"'{tmp_path}/cu be.stl'"
        await pilot.press("enter")
        await settle(app, pilot)
        assert app.model.path == tmp_path / "cu be.stl"


async def test_browse_uses_part_on_screen_after_failed_open(fr, tmp_path):
    for n in ("a.stl", "b.stl"):
        (tmp_path / n).write_bytes(b"")
    other = tmp_path / "other"
    other.mkdir()
    (other / "bad.stl").write_bytes(b"")
    (other / "zzz.stl").write_bytes(b"")
    app = Termcad(tmp_path / "a.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        app.zoom_by(2)
        app.open_path(other / "bad.stl")
        await settle(app, pilot)
        assert app.error and app.current == tmp_path / "a.stl"
        assert app.user_zoom == 2                         # failed load changes nothing
        await pilot.press("]")
        await settle(app, pilot)
        assert app.model.path == tmp_path / "b.stl"
        assert app.user_zoom == 1.0 and app.camera.zoom == fr.FIT   # a new part starts fitted


async def test_ambiguous_path_completion_lists_candidates(fr, tmp_path):
    for n in ("OrcaA.3mf", "OrcaB.3mf", "Other.stl"):
        (tmp_path / n).write_bytes(b"")
    from termcad.app import PathSuggester
    s = PathSuggester()
    assert await s.get_suggestion(f"/open {tmp_path}/Or") == f"/open {tmp_path}/Orca"   # common prefix only
    assert await s.get_suggestion(f"/open {tmp_path}/Orca") is None
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        prompt = app.query_one(Prompt)
        prompt.value = f"/open {tmp_path}/Orca"
        await pilot.pause()
        shown = str(app.query_one(CommandList).render())
        assert "OrcaA.3mf" in shown and "OrcaB.3mf" in shown and "Other" not in shown


async def test_fit_on_load_reset_preset_style_resize_but_never_on_turns(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert len(fr.fits) == 1 and fr.fits[0][4] == "hd"           # load
        assert app.camera.zoom == fr.FIT and "1.0x" in status(app)     # shown relative to fit
        view = app.query_one(View)
        fr.FIT = 3.0                                                   # what a refit would now return
        await pilot.press("right", "shift+up", "ctrl+left", "alt+down", "plus", "w")
        view.on_mouse_down(SimpleNamespace(screen_x=10, screen_y=10))
        for x in range(11, 30):
            view.on_mouse_move(SimpleNamespace(screen_x=x, screen_y=10 - (x - 10) // 3, button=1))
        view.on_mouse_up(SimpleNamespace())
        await pilot.pause()
        assert len(fr.fits) == 1                                       # turning never refits
        assert app.camera.zoom == pytest.approx(2.0 * 1.25)            # so the scale stays put
        assert "1.25x" in status(app)
        for key, count in (("1", 2), ("m", 3), ("r", 4)):
            await pilot.press(key)
            await pilot.pause()
            assert len(fr.fits) == count, key
        assert fr.fits[2][4] == "ascii"                                # fitted for the new style
        assert app.camera.zoom == 3.0 and app.user_zoom == 1.0         # reset keeps the fit, drops user zoom
        await pilot.press("plus")
        app.run_command("/view top")
        await pilot.pause()
        assert len(fr.fits) == 5 and fr.fits[-1][:2] == (0, 90)         # fitted at the new view
        assert app.camera.zoom == pytest.approx(3.0 * 1.25)             # user zoom survives a refit
        app.camera.pan_x = 0.1
        await pilot.resize_terminal(100, 40)
        await settle(app, pilot)
        assert len(fr.fits) == 6 and fr.fits[-1][2:4] == (100, app.query_one(View).size.height)
        assert app.camera.pan_x == 0.1                                  # a resize refit keeps the pan


async def test_flat_preview_fit_stays_one(fr):
    app = Termcad("flat.sldprt")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert fr.fits == [] and app.camera.zoom == 1.0
        await pilot.press("plus")
        assert app.camera.zoom == pytest.approx(1.25)


async def test_drag_is_pure_function_of_distance_and_returns_exactly(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        view, c = app.query_one(View), app.camera
        start = (c.yaw, c.pitch)
        view.on_mouse_down(SimpleNamespace(screen_x=20, screen_y=10))
        mv = lambda x, y: view.on_mouse_move(SimpleNamespace(screen_x=x, screen_y=y, button=1))
        mv(21, 10)
        assert (c.yaw, c.pitch) == (start[0] + 1.5, start[1])          # 1.5 degrees per column
        mv(20, 9)
        assert (c.yaw, c.pitch) == (start[0], start[1] + 3)            # 3 degrees per row: twice a column
        path = [(20 + i * 0.1, 10 - i * 0.07) for i in range(1, 80)]   # fractional, wandering, out ...
        path += [(27.9 - i * 0.37, 4.47 + i * 0.29) for i in range(1, 15)] + [(50, 30), (3, -2)]
        for x, y in path + path[::-1] + [(20, 10)]:                    # ... and back
            mv(x, y)
        assert (c.yaw, c.pitch) == start and app.view_name() == "iso"
        view.on_mouse_up(SimpleNamespace())
        for _ in range(37):                                             # many tiny turns: no float creep
            await pilot.press("ctrl+right", "alt+up")
        for _ in range(37):
            await pilot.press("ctrl+left", "alt+down")
        assert (c.yaw, c.pitch) == start and "iso" in status(app)
        await pilot.press("ctrl+right")
        assert c.yaw == start[0] + 1                                    # fine turn is 1 degree


async def test_one_input_one_frame_including_refits(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        view = app.query_one(View)
        for key in ("right", "ctrl+right", "shift+left", "plus", "1", "m", "r", "x"):
            n = fr.draws
            await pilot.press(key)
            await pilot.pause()
            assert fr.draws - n == 1, key
        n = fr.draws
        view.on_mouse_down(SimpleNamespace(screen_x=5, screen_y=5))
        for x in range(6, 40):                                          # a burst of drag events
            view.on_mouse_move(SimpleNamespace(screen_x=x, screen_y=5, button=1))
        await pilot.pause()
        await pilot.pause()
        assert fr.draws - n == 1
        n = fr.draws
        view.on_mouse_move(SimpleNamespace(screen_x=39, screen_y=5, button=1))   # no movement: no frame
        await pilot.pause()
        assert fr.draws == n
        await pilot.pause(0.5)
        assert fr.draws == n


async def test_esc_cancels_a_running_load_and_keeps_the_part(fr, monkeypatch):
    import threading
    started, released = threading.Event(), threading.Event()

    def slow_load(path, cancel=None):
        if "slow" not in str(path):
            return fake_load(path)
        started.set()
        assert cancel is not None and cancel.wait(5)      # the app sets the event on Esc
        released.set()
        raise LoadError("Load cancelled.")

    monkeypatch.setattr(app_mod, "load", slow_load)
    app = Termcad("part.stl")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        before = app.scene
        app.open_path(Path("slow.stl"))
        await pilot.pause()
        assert started.wait(5)
        assert "Esc cancels" in status(app)
        await pilot.press("escape")
        assert released.wait(5)
        await pilot.pause()
        assert app.scene is before                        # the part on screen stays
        assert "Load cancelled." in status(app)


async def test_load_warnings_show_in_status(fr, monkeypatch):
    monkeypatch.setattr(app_mod, "load", lambda p, cancel=None: Model(
        Path(p), tris=TRI.copy(), warnings=["3 small parts drawn as boxes (over 150k triangle budget)"]))
    app = Termcad("part.stl")
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert "3 small parts drawn as boxes" in status(app)


# ---- tree panel ----------------------------------------------------------
from termcad.app import TreePanel, TreeView  # noqa: E402
from termcad.tree import Details  # noqa: E402
from termcad.types import Node  # noqa: E402

TRIS3 = np.concatenate([TRI, TRI + 100, TRI + 200])


def tree_model(path):
    sub = Node("Sub-1", kind="component", type="assembly", tris=(1, 3), children=[
        Node("bolt-1", kind="component", type="part", tris=(1, 2), details={"file": "bolt.SLDPRT"}),
        Node("bolt-2", kind="component", type="part", tris=(2, 3), details={"file": "bolt.SLDPRT"})])
    return Model(Path(path), tris=TRIS3.copy(), tree=[
        Node("A-1", kind="component", type="part", tris=(0, 1), approx=True, details={"file": "a.SLDPRT"}),
        sub,
        Node("Fillet1", kind="feature", type="Fillet", suppressed=True, details={"dimensions": "D1 = R5.00"})])


@pytest.fixture
def tree_fr(fr, monkeypatch):
    def load_(path, cancel=None):
        return tree_model(path) if "tree" in str(path) else fake_load(path, cancel)
    monkeypatch.setattr(app_mod, "load", load_)
    return fr


def panel(app):
    return app.query_one(TreePanel)


def tv(app):
    return app.query_one(TreeView)


async def test_tree_panel_visibility_rules(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        assert panel(app).display and panel(app).outer_size.width == 30           # wide terminal + a tree: open
        assert app.query_one(View).size.width == 90
        assert "t tree" in status(app)
        await pilot.resize_terminal(90, 30)
        await settle(app, pilot)
        assert not panel(app).display and app.query_one(View).size.width == 90   # under 100 columns: hidden
        await pilot.press("t")
        await settle(app, pilot)
        assert panel(app).display and app.screen.focused is tv(app)         # t opens it and focuses it
        await pilot.resize_terminal(120, 30)
        await pilot.press("t")
        await settle(app, pilot)
        assert not panel(app).display and isinstance(app.screen.focused, View)
        await pilot.resize_terminal(130, 30)                                # the user's choice holds
        await settle(app, pilot)
        assert not panel(app).display
        app.open_path(Path("part.stl"))                                      # no tree: hidden, t says so
        await settle(app, pilot)
        await pilot.press("t")
        await pilot.pause()
        assert not panel(app).display and "no feature tree" in status(app) and "t tree" not in status(app)


async def test_tree_hidden_by_default_when_narrow_and_no_tree(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(99, 30)) as pilot:
        await settle(app, pilot)
        assert not panel(app).display
    app = Termcad("part.stl")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        assert not panel(app).display


async def test_tab_moves_focus_and_arrows_in_tree_never_turn(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        assert isinstance(app.screen.focused, View)
        await pilot.press("tab")
        assert app.screen.focused is tv(app)
        cam = (app.camera.yaw, app.camera.pitch)
        await pilot.press("down", "up", "shift+left", "ctrl+right", "down")
        assert (app.camera.yaw, app.camera.pitch) == cam                    # arrows never turn from the tree
        assert tv(app).item.node.name == "Sub-1"
        await pilot.press("right")                                          # expand
        assert [r.label() for r in tv(app).rows] == ["A-1", "Sub-1", "bolt x2", "Fillet1"]
        await pilot.press("right")                                          # open already: to first child
        assert tv(app).item.label() == "bolt x2"
        await pilot.press("left")                                           # closed: to the parent
        assert tv(app).item.label() == "Sub-1"
        await pilot.press("left")                                           # open: collapse
        assert len(tv(app).rows) == 3
        await pilot.press("end")
        assert tv(app).item.node.name == "Fillet1"
        await pilot.press("home")
        assert tv(app).sel == 0
        await pilot.press("m")                                              # view keys still work
        assert app.style == "ascii"
        await pilot.press("tab")
        assert isinstance(app.screen.focused, View)
        await pilot.press("right")
        assert app.camera.yaw == cam[0] + 5                                 # arrows turn again
        await pilot.press("tab", "escape")                                  # Esc in the tree: back to the view
        assert isinstance(app.screen.focused, View)
        await pilot.press("tab", "slash")                                   # / still opens the prompt
        assert isinstance(app.screen.focused, Prompt)


async def test_highlight_components_only_and_details_for_features(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        assert tree_fr.highlight is None                                    # nothing picked yet
        await pilot.press("tab")
        await pilot.pause()
        assert tree_fr.highlight == [(0, 1)]                                # selected component, accent tint
        n = tree_fr.draws
        await pilot.press("down", "right", "down")
        await pilot.pause()
        assert tree_fr.highlight == [(1, 2), (2, 3)]                        # "bolt x2": both copies
        assert tree_fr.draws - n <= 3
        await pilot.press("end")
        await pilot.pause()
        assert tree_fr.highlight is None                                    # a feature: details only
        details = str(app.query_one(Details).render())
        assert "Fillet1" in details and "Fillet" in details and "D1 = R5.00" in details and "suppressed" in details
        n = tree_fr.draws
        await pilot.press("up", "down")                                     # back to the feature
        await pilot.pause()
        assert tree_fr.highlight is None
        await pilot.press("t")                                              # closed panel: no highlight
        await settle(app, pilot)
        await pilot.press("t", "home")
        await settle(app, pilot)
        assert tree_fr.highlight == [(0, 1)]
        await pilot.press("t")
        await settle(app, pilot)
        assert tree_fr.highlight is None


async def test_feature_moves_draw_nothing(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        await pilot.press("tab", "end")
        await pilot.pause()
        n = tree_fr.draws
        await pilot.press("h")                                              # a feature cannot hide
        await pilot.pause()
        assert tree_fr.draws == n and tree_fr.hidden is None and "only components hide" in status(app)


async def test_h_hides_and_shows_a_component(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        await pilot.press("tab", "down", "h")
        await pilot.pause()
        assert tree_fr.hidden == [(1, 3)]
        assert tree_fr.highlight is None or tree_fr.highlight == [(1, 3)]
        line = "".join(s.text for s in tv(app).render_line(1))
        assert "hidden" in line and "Sub-1" in line
        assert any(s.style and s.style.dim for s in tv(app).render_line(1) if s.text.strip() == "Sub-1")
        await pilot.press("up", "h")
        await pilot.pause()
        assert sorted(tree_fr.hidden) == [(0, 1), (1, 3)]
        await pilot.press("h", "down", "h")
        await pilot.pause()
        assert tree_fr.hidden is None and "hidden" not in "".join(s.text for s in tv(app).render_line(1))


async def test_enter_zooms_to_component_and_pivots_there(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        await pilot.press("tab", "down", "enter")
        await pilot.pause()
        assert tree_fr.focused == [(1, 3)]
        assert app.camera.zoom == pytest.approx(8.0) and app.user_zoom == pytest.approx(8.0 / tree_fr.FIT)
        assert app.camera.pan_x == pytest.approx(-0.5 * 8.0)               # pivot moved to the middle
        await pilot.press("tab", "plus")
        await pilot.pause()
        assert app.camera.pan_x == pytest.approx(-0.5 * 8.0 * 1.25)        # zoom keeps the pivot centred
        await pilot.press("r")
        await pilot.pause()
        assert app.pivot is None and app.camera.pan_x == 0
        await pilot.press("tab", "end", "enter")                            # a feature: nothing to zoom to
        await pilot.pause()
        assert app.camera.pan_x == 0 and "nothing to zoom to" in status(app)


async def test_tree_rows_icons_grouping_and_dim_suppressed(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        text = lambda y: "".join(s.text for s in tv(app).render_line(y))
        assert text(0).startswith("   □ A-1~") and text(1).startswith(" ▸ □ Sub-1")
        assert text(2).startswith("   ( Fillet1")
        assert len(text(0)) == 29
        fillet = [s for s in tv(app).render_line(2) if "Fillet1" in s.text]
        assert fillet and fillet[0].style.dim                               # suppressed: dim
        assert not [s for s in tv(app).render_line(0) if "A-1" in s.text][0].style.dim


async def test_confirm_needed_asks_then_converts(fr, monkeypatch):
    class ConfirmNeeded(LoadError):
        def __init__(self, msg, count):
            super().__init__(msg)
            self.count = count

    calls = []

    def load_(path, cancel=None, **kw):
        calls.append(kw)
        if not kw.get("convert_big"):
            raise ConfirmNeeded("big", 340)
        return Model(Path(path), tris=TRI.copy())

    monkeypatch.setattr(app_mod, "load", load_)
    app = Termcad("Arm.SLDASM")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        assert "Arm.SLDASM has 340 components. Convert it through SolidWorks? y/n" in status(app)
        assert app.model is None
        await pilot.press("n")
        await settle(app, pilot)
        assert app.model is None and "not converted" in status(app) and len(calls) == 1
        app.open_path(Path("Arm.SLDASM"))
        await settle(app, pilot)
        await pilot.press("y")
        await settle(app, pilot)
        assert calls[-1] == {"convert_big": True} and app.model is not None


async def test_one_frame_per_tree_key(tree_fr):
    app = Termcad("tree.sldasm")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        await pilot.press("tab")
        await settle(app, pilot)
        for key in ("down", "right", "down", "up", "h", "h", "enter", "t", "t"):
            n = tree_fr.draws
            await pilot.press(key)
            await settle(app, pilot)
            assert tree_fr.draws - n <= 1, key
        n = tree_fr.draws
        await pilot.pause(0.5)
        assert tree_fr.draws == n                                            # nothing while idle
