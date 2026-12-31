import asyncio
import os
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from textual import events

import partty.app as app_mod
from partty.app import CommandList, Panel, Partty, Prompt, View, frame_to_strips, help_text, norm_yaw, parse_path
from partty.types import Frame, LoadError, Model


class FakeRender:
    STYLES = ("ascii", "color", "code", "blocks")

    def __init__(self):
        self.draws = 0
        self.Scene = lambda tris, colors=None: SimpleNamespace(n=len(tris))

    def draw(self, source, camera, cols, rows, style, axes=False):
        self.draws += 1
        self.axes = axes
        chars = np.full((rows, cols), "#", dtype="<U1")
        fg = np.zeros((rows, cols, 3), np.uint8)
        fg[:, : cols // 2] = 200
        return Frame(chars, fg)


TRI = np.array([[[0, 0, 0], [84, 0, 0], [0, 40, 22.5]]], float)
GATE = threading.Event()


def fake_load(path):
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
    await pilot.pause()
    await pilot.pause()


def status(app):
    return str(app.query_one("#status").render())


async def test_idle_draws_nothing(fr):
    app = Partty("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert fr.draws >= 1
        n = fr.draws
        await asyncio.sleep(2)
        assert fr.draws == n


async def test_fifty_arrows_coalesce_and_stop(fr):
    app = Partty("part.stl")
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
    app = Partty("part.stl")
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
        await pilot.press("m")
        assert app.style == "color"
        await pilot.press("m", "m", "m")
        assert app.style == "ascii"
        await pilot.press("plus")
        assert app.camera.zoom == pytest.approx(1.25)
        await pilot.press("minus", "minus")
        assert app.camera.zoom == pytest.approx(0.8)
        await pilot.press("d", "w")
        assert (app.camera.pan_x, app.camera.pan_y) == pytest.approx((0.05, 0.05))
        await pilot.press("a", "a", "s")
        assert (app.camera.pan_x, app.camera.pan_y) == pytest.approx((-0.05, 0.0))
        await pilot.press("left", "r")
        assert vars(app.camera) == vars(app_mod.Camera())
        await pilot.press("slash")
        prompt = app.query_one(Prompt)
        assert prompt.has_focus and prompt.value == "/"
        await pilot.press("escape")
        assert app.query_one(View).has_focus and prompt.value == ""
        await pilot.press("q")
        assert not app.is_running


async def test_bad_open_keeps_model(fr):
    app = Partty("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        old = app.model
        assert "84.0 x 40.0 x 22.5 mm" in str(app.query_one("#header").render())
        await pilot.press("slash", *"open bad.stl", "enter")
        await settle(app, pilot)
        assert app.model is old
        assert "bad.stl: file is damaged" in status(app)


async def test_stale_result_discarded(fr):
    app = Partty()
    async with app.run_test(size=(80, 30)) as pilot:
        app.open_path(Path("slow.stl"))
        await pilot.pause()
        app.open_path(Path("fast.stl"))
        await pilot.pause(0.2)
        GATE.set()
        await settle(app, pilot)
        assert app.model.path.name == "fast.stl"


async def test_flat_preview_arrow_shows_note(fr):
    app = Partty("flat.sldprt")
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
    app = Partty(tmp_path)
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
    from partty.cli import main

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
    assert "partty:" in err and "Traceback" not in err


def test_cli_passes_style_and_view_to_app(monkeypatch):
    from partty import cli
    seen = {}
    monkeypatch.setattr(app_mod.Partty, "run", lambda self: seen.update(style=self.style, cam=self.camera))
    assert cli.main(["x.stl", "--style", "blocks", "--view", "top"]) == 0
    assert seen["style"] == "blocks" and (seen["cam"].yaw, seen["cam"].pitch) == (0, 90)
    with pytest.raises(SystemExit):
        cli.main(["x.stl", "--style", "nope"])


def test_cli_print_plain_unless_color(tmp_path, capsys):
    from partty.cli import main
    f = tmp_path / "t.stl"
    tiny_stl(f)
    assert main([str(f), "--print", "--style", "code", "--size", "40x12"]) == 0
    assert "\x1b[" not in capsys.readouterr().out
    assert main([str(f), "--print", "--style", "code", "--size", "40x12", "--color"]) == 0
    assert "\x1b[" in capsys.readouterr().out


async def test_colour_hint_and_accent_errors(fr, monkeypatch):
    monkeypatch.setattr(app_mod, "load", lambda p: Model(Path(p), tris=TRI.copy(), colors=np.zeros((1, 3), np.uint8))
                        if not Path(p).name.startswith("bad") else fake_load(p))
    app = Partty("part.3mf")
    async with app.run_test(size=(100, 30)) as pilot:
        await settle(app, pilot)
        assert "/style color" in status(app)
        app.run_command("/open bad.stl")
        await settle(app, pilot)
        assert app.error and "damaged" in status(app)
        assert app.model.colors is not None                # old part kept


async def test_x_toggles_axes_without_extra_redraws(fr):
    app = Partty("part.stl")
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
    app = Partty()
    app.status_text  # bound method works without mounting for pure formatting
    t = app.status_text(100).plain
    assert t.startswith("←↑↓→ turn   +/- zoom   m style   ? help") and t.endswith("iso   1.0x   ascii")
    assert len(t) == 100
    app.camera.yaw = -120
    app.camera.pitch = 15
    assert app.status_text(100).plain.endswith("yaw -120  pitch 15   1.0x   ascii")
    app.camera.yaw, app.camera.pitch = 0, 0
    assert "front" in app.status_text(100).plain
    narrow = app.status_text(50).plain                    # hints drop from the right, "? help" stays
    assert "? help" in narrow and "m style" not in narrow and narrow.endswith("front   1.0x   ascii")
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
    for key in ("shift+↑↓←→", "w a s d", "axis marker", "previous file", "/open <path>", "/info", "q  quit"):
        assert key in text


async def test_help_opens_and_closes_without_drawing(fr):
    app = Partty("part.stl")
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
    app = Partty("part.stl")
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
        assert "/style" in shown and "ascii color code blocks" in shown and "/open" not in shown
        await pilot.press("escape")
        await pilot.pause()
        assert not listing.display


async def test_keys_in_same_read_as_slash_go_to_prompt(fr):
    app = Partty("part.stl")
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
    app = Partty("part.stl")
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
    app = Partty(tmp_path / "a.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        app.zoom_by(2)
        app.open_path(other / "bad.stl")
        await settle(app, pilot)
        assert app.error and app.current == tmp_path / "a.stl"
        assert app.camera.zoom == 2                       # failed load changes nothing
        await pilot.press("]")
        await settle(app, pilot)
        assert app.model.path == tmp_path / "b.stl"
        assert app.camera.zoom == 1.0                     # a new part starts fitted


async def test_ambiguous_path_completion_lists_candidates(fr, tmp_path):
    for n in ("OrcaA.3mf", "OrcaB.3mf", "Other.stl"):
        (tmp_path / n).write_bytes(b"")
    from partty.app import PathSuggester
    s = PathSuggester()
    assert await s.get_suggestion(f"/open {tmp_path}/Or") == f"/open {tmp_path}/Orca"   # common prefix only
    assert await s.get_suggestion(f"/open {tmp_path}/Orca") is None
    app = Partty("part.stl")
    async with app.run_test(size=(80, 24)) as pilot:
        await settle(app, pilot)
        prompt = app.query_one(Prompt)
        prompt.value = f"/open {tmp_path}/Orca"
        await pilot.pause()
        shown = str(app.query_one(CommandList).render())
        assert "OrcaA.3mf" in shown and "OrcaB.3mf" in shown and "Other" not in shown
