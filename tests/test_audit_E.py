"""Audit lane E (interface): quitting cancels loads (4), file text shown safely (5), the "too dense"
notice (2), and simplified frames while moving with one full-detail frame after (10b)."""
import threading
import time
from pathlib import Path

import pytest

import termcad.app as app_mod
from termcad.app import Termcad
from termcad.types import LoadError

from tests.test_app import FakeRender, fake_load, settle, status  # noqa: F401


@pytest.fixture
def fr(monkeypatch):
    r = FakeRender()
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", fake_load)
    return r


# ---- 4: q, /quit and Ctrl+C cancel a running load ---------------------------------------------
@pytest.mark.parametrize("keys", [("q",), ("slash", "q", "u", "i", "t", "enter"), ("ctrl+c",)])
async def test_quit_cancels_running_load(fr, monkeypatch, keys):
    started, seen = threading.Event(), {}

    def slow_load(path, cancel=None, **opts):
        started.set()
        seen["cancelled"] = cancel.wait(5)            # sandbox.load raises promptly once this is set
        seen["at"] = time.monotonic()
        raise LoadError("Load cancelled.")

    monkeypatch.setattr(app_mod, "load", slow_load)
    app = Termcad("slow.stl")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert started.wait(5)
        t0 = time.monotonic()
        await pilot.press(*keys)
        await pilot.pause()
    deadline = time.monotonic() + 5
    while "at" not in seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen.get("cancelled") is True
    assert seen["at"] - t0 < 1.0


# ---- 5: file text on screen is cleaned, and markup in it is shown literally --------------------
import re  # noqa: E402

import numpy as np  # noqa: E402

from termcad.app import CommandList, Panel  # noqa: E402
from termcad.tree import Details, TreeView, details_text, group  # noqa: E402
from termcad.types import Model, Node  # noqa: E402
from tests.test_app import TRI  # noqa: E402

EVIL = "e\x1b]0;pwned\x07v\x9b31mi\x1b[2Jl[bold red]x[/][/]"   # OSC title, C1 CSI, clear screen, markup
FEVIL = EVIL.replace("/", "")                                          # the same, as a file name
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def add_file(monkeypatch, folder: Path, name: str) -> None:
    """Create an empty file. Windows refuses control characters in file names: there the folder
    listing is made to report the name instead, so the same code paths are tested."""
    import os
    import sys
    no_such_names = sys.platform == "win32" or os.environ.get("TERMCAD_TEST_AS_WINDOWS")   # the latter: try it here
    if not no_such_names or not CONTROL.search(name):
        (folder / name).write_bytes(b"")
        return
    real = app_mod.folder_entries

    def entries(f):
        out = list(real(f))
        if Path(f).resolve() == folder.resolve():
            out.append((name, False, True))
            out.sort(key=lambda x: x[0].lower())
        return out

    monkeypatch.setattr(app_mod, "folder_entries", entries)


def screen_text(app) -> str:
    strips = app.screen._compositor.render_strips()
    return "\n".join("".join(seg.text for seg in s) for s in strips)


def assert_safe(text: str, *literal: str) -> None:
    assert not CONTROL.search(text.replace("\n", "")), repr(text)
    for lit in literal:
        assert lit in text, (lit, text)


def evil_model(path, cancel=None):
    path = Path(path)
    if path.name.startswith("bad"):
        raise LoadError(f"{path.name}: damaged {EVIL}\nsecond line")
    tree = [Node(f"comp{EVIL}", kind="component", type=f"t{EVIL}", tris=(0, 1),
                 details={f"k{EVIL}": f"v{EVIL}", "file": f"f{EVIL}"}),
            Node(f"bolt{EVIL}-1", kind="component", tris=(0, 1)),
            Node(f"bolt{EVIL}-2", kind="component", tris=(0, 1))]
    return Model(path, tris=TRI.copy(), note=f"note {EVIL}", tree=tree)


async def test_file_text_is_cleaned_and_literal_everywhere(fr, monkeypatch, tmp_path):
    monkeypatch.setattr(app_mod, "load", evil_model)
    name = f"p{FEVIL}.stl"
    app = Termcad(name)
    async with app.run_test(size=(200, 40)) as pilot:
        await settle(app, pilot)
        shown = screen_text(app)
        assert_safe(shown, "e]0;pwnedv31mi[2Jl[bold red]x[/][/]")       # header, status (note), tree
        assert "pe]0;pwnedv31mi[2Jl[bold red]x[][].stl" in str(app.query_one("#header").render())
        tv = app.query_one(TreeView)
        for i, it in enumerate(tv.rows):
            strip = tv.row_strip(it, 28, i == 0)
            assert_safe("".join(seg.text for seg in strip))
        for it in tv.rows:
            assert_safe(details_text(it).plain, "[bold red]x[/]")
        assert "bolt" in tv.rows[1].label() and tv.rows[1].label().endswith("x2")   # grouping unchanged
        app.run_command("/info")
        await pilot.pause()
        await pilot.pause()
        assert isinstance(app.screen, Panel)
        assert_safe(screen_text(app), "note e]0;pwned", "[bold red]x[/][/]")
        await pilot.press("escape")
        app.open_path(Path("bad" + FEVIL + ".stl"))
        await settle(app, pilot)
        assert_safe(status(app), "damaged", "[bold red]")
        assert "second line" not in status(app)                      # still only the first line
        # completion list: file names with control characters and markup
        for n in (f"a{FEVIL}.stl", "a[b]c.stl", "a[x].stl"):
            add_file(monkeypatch, tmp_path, n)
        await pilot.press("slash")
        prompt = app.query_one("Prompt")
        prompt.value = f"/open {tmp_path}/a"
        await pilot.pause()
        await pilot.pause()
        listing = app.query_one(CommandList)
        assert listing.display
        assert_safe(str(listing.render()), "a[b]c.stl", "a[x].stl", "[bold red]x[][]")
        assert_safe(screen_text(app))


def test_completion_never_suggests_a_name_with_control_characters(tmp_path, monkeypatch):
    add_file(monkeypatch, tmp_path, f"z{FEVIL}.stl")
    assert app_mod.complete_path(f"{tmp_path}/z", "/open ") is None
    (tmp_path / "y[b].stl").write_bytes(b"")
    __import__("os").utime(tmp_path, ns=(1, 10**18))   # the folder changed (Windows may lag in saying so)
    assert app_mod.complete_path(f"{tmp_path}/y", "/open ") == f"/open {tmp_path}/y[b].stl"


def test_tree_labels_and_details_are_clean():
    items = group([Node(f"n{EVIL}", type=f"T{EVIL}", details={"a": EVIL}),
                   Node(f"c{EVIL}-1", kind="component"), Node(f"c{EVIL}-2", kind="component")], 0, None)
    for it in items:
        assert not CONTROL.search(it.label())
        assert not CONTROL.search(details_text(it).plain.replace("\n", ""))
    assert items[1].label().endswith(" x2")


# ---- 2: "too dense to draw fully" while Frame.partial is set -----------------------------------
DENSE = "too dense to draw fully"


class PartialRender(FakeRender):
    def __init__(self):
        super().__init__()
        self.partial = False

    def draw(self, *a, **kw):
        frame = super().draw(*a, **kw)
        frame.partial = self.partial
        return frame


async def test_too_dense_notice_follows_frame_partial(monkeypatch):
    r = PartialRender()
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", fake_load)
    app = Termcad("part.stl")
    async with app.run_test(size=(120, 30)) as pilot:
        await settle(app, pilot)
        assert DENSE not in status(app)
        r.partial = True
        await pilot.press("right")
        await pilot.pause()
        assert DENSE in status(app)
        app.say("bad.stl: file is damaged", error=True)                  # an error is never hidden by it
        await pilot.pause()
        assert "file is damaged" in status(app) and DENSE in status(app)
        app.say("x" * 300, error=True)                                    # no room: the error wins
        await pilot.pause()
        assert "xxxx" in status(app) and DENSE not in status(app)
        app.say("")
        r.partial = False
        await pilot.press("left")
        await pilot.pause()
        assert DENSE not in status(app)


# ---- 10b: simplified frames while moving, then exactly one full-detail frame -----------------
from types import SimpleNamespace  # noqa: E402

from textual import events  # noqa: E402

from termcad.app import View  # noqa: E402


class DetailRender(FakeRender):
    """A renderer that takes detail="fast" | "full" (lane B's draw)."""

    def __init__(self):
        super().__init__()
        self.details = []

    def draw(self, source, camera, cols, rows, style, detail="full", **kw):
        self.details.append(detail)
        return super().draw(source, camera, cols, rows, style, **kw)


@pytest.fixture
def dr(monkeypatch):
    r = DetailRender()
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", fake_load)
    return r


async def quiet(pilot, r, seconds=None):
    """Wait past the settle delay; return the frames drawn meanwhile."""
    n = len(r.details)
    await pilot.pause(app_mod.SETTLE + 0.4 if seconds is None else seconds)
    return r.details[n:]


async def test_moving_draws_fast_then_one_full_frame_then_nothing(dr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        assert dr.details and dr.details[-1] == "full"                   # the loaded part: full detail
        assert await quiet(pilot, dr) == []                              # no extra frame after it
        for key in ("right", "shift+up", "ctrl+left", "plus", "minus", "w", "d"):
            n = len(dr.details)
            await pilot.press(key)
            await pilot.pause()
            assert dr.details[n:] == ["fast"], key                       # one simplified frame per input
            assert await quiet(pilot, dr) == ["full"], key               # then exactly one full frame
            assert await quiet(pilot, dr, 1.0) == [], key                # then nothing


async def test_keys_held_down_draw_no_full_frame_until_they_stop(dr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        n = len(dr.details)
        for _ in range(8):                                               # auto-repeat: a key every 50 ms
            await pilot.press("right")
            await pilot.pause(0.05)
        assert set(dr.details[n:]) == {"fast"} and len(dr.details) - n <= 8
        assert await quiet(pilot, dr) == ["full"]
        n = len(dr.details)
        for _ in range(50):                                              # a burst queued at once
            app.post_message(events.Key("left", None))
        await pilot.pause()
        await pilot.pause()
        assert set(dr.details[n:]) == {"fast"}
        assert await quiet(pilot, dr) == ["full"]
        assert await quiet(pilot, dr, 1.0) == []


async def test_drag_and_wheel_settle_to_one_full_frame(dr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        view = app.query_one(View)
        n = len(dr.details)
        view.on_mouse_down(SimpleNamespace(screen_x=5, screen_y=5))
        for x in range(6, 30):
            view.on_mouse_move(SimpleNamespace(screen_x=x, screen_y=5, button=1))
        await pilot.pause()
        assert dr.details[n:] == ["fast"]
        view.on_mouse_up(SimpleNamespace())
        assert await quiet(pilot, dr) == ["full"]
        view.on_mouse_scroll_up(SimpleNamespace(stop=lambda: None))
        await pilot.pause()
        assert dr.details[-1] == "fast"
        assert await quiet(pilot, dr) == ["full"]
        assert await quiet(pilot, dr, 1.0) == []


async def test_full_detail_inputs_get_no_extra_frame(dr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        for key in ("1", "m", "x", "c", "r"):                            # preset, style, axes, colour, reset
            n = len(dr.details)
            await pilot.press(key)
            await pilot.pause()
            assert dr.details[n:] == ["full"], key
            assert await quiet(pilot, dr) == [], key
        await pilot.press("right")                                       # a move then a preset before the
        await pilot.pause()                                              # settle: the preset is full, and
        await pilot.press("2")                                           # no full frame follows it
        await pilot.pause()
        assert dr.details[-2:] == ["fast", "full"]
        assert await quiet(pilot, dr) == []


async def test_renderer_without_detail_is_called_as_before(fr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        n = fr.draws
        await pilot.press("right")                                       # FakeRender.draw has no detail=
        await pilot.pause()
        assert fr.draws - n == 1
        await pilot.pause(0.6)
        assert fr.draws - n == 1                                         # every frame is full: no settle


# ---- review round 1 -------------------------------------------------------------------------
def test_copies_in_different_configurations_are_separate_rows():
    def bolt(i, cfg, size):
        return Node(f"Bolt-{i}", kind="component", type="part", tris=(i, i + 1),
                    details={"file": "Bolt.SLDPRT", "configuration": cfg, "bbox mm": f"0 0 0 .. 6 {size} 6",
                             "position mm": f"{i} 0 0", "rotation": "1 0 0 / 0 1 0 / 0 0 1"})
    rows = group([bolt(0, "M6x20", 20), bolt(1, "M6x80", 80), bolt(2, "M6x80", 80)], 0, None)
    assert [r.label() for r in rows] == ["Bolt-0", "Bolt x2"]       # placement alone does not split copies
    assert rows[1].node.details["configuration"] == "M6x80"
    assert "M6x20" in details_text(rows[0]).plain


def test_details_list_only_a_few_copies_each_short():
    base = "A" * 4000
    rows = group([Node(f"{base}-{i}", kind="component", tris=(0, 1)) for i in range(300)], 0, None)
    assert len(rows) == 1 and rows[0].count == 300
    text = details_text(rows[0]).plain
    assert len(text) < 6000, len(text)                       # was 300 x 4000 characters
    assert "and 280 more" in text
    big = Node("n", details={f"k{i}" + "K" * 5000: "V" * 100_000 for i in range(500)})
    text = details_text(group([big], 0, None)[0]).plain
    assert len(text) < 40 * 800 and "and 460 more details" in text


def test_folder_listing_is_read_once_per_change_and_capped(tmp_path, monkeypatch):
    import os
    for i in range(30):
        (tmp_path / f"p{i:02d}.stl").write_bytes(b"")
    (tmp_path / "sub").mkdir()
    calls = []
    real = os.scandir

    def counting(p):
        calls.append(p)
        return real(p)

    monkeypatch.setattr(app_mod.os, "scandir", counting)
    app_mod._listing.clear()
    head, tail, names = app_mod.path_matches(f"{tmp_path}/p1")
    assert names == [f"p1{i}.stl" for i in range(10)]
    app_mod.path_matches(f"{tmp_path}/p")
    assert len(app_mod.supported_files(tmp_path)) == 30
    assert app_mod.complete_path(f"{tmp_path}/s", "/open ") == f"/open {tmp_path}/sub/"
    assert len(calls) == 1                                    # one read of the folder for all of them
    (tmp_path / "p99.stl").write_bytes(b"")
    os.utime(tmp_path, ns=(1, 10**18))                        # the folder changed
    assert "p99.stl" in app_mod.path_matches(f"{tmp_path}/p9")[2]
    assert len(calls) == 2
    monkeypatch.setattr(app_mod, "MAX_ENTRIES", 10)
    app_mod._listing.clear()
    assert len(app_mod.supported_files(tmp_path)) <= 10       # a huge folder is read only so far


async def test_one_folder_read_per_keystroke_in_the_prompt(fr, tmp_path, monkeypatch):
    import os
    for i in range(5):
        (tmp_path / f"p{i}.stl").write_bytes(b"")
    calls = []
    real = os.scandir
    monkeypatch.setattr(app_mod.os, "scandir", lambda p: calls.append(p) or real(p))
    app_mod._listing.clear()
    app = Termcad()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("slash")
        prompt = app.query_one("Prompt")
        prompt.value = f"/open {tmp_path}/"
        await pilot.pause()
        await pilot.pause()
        for ch in "p":
            await pilot.press(ch)
        await pilot.pause()
        assert len(calls) == 1


async def test_quit_does_not_wait_for_a_scene_build(monkeypatch):
    r = FakeRender()
    building = threading.Event()

    def slow_scene(tris, colors=None):            # building a Scene cannot be cancelled
        building.set()
        time.sleep(3)
        return SimpleNamespace(n=len(tris))

    r.Scene = slow_scene
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", fake_load)
    app = Termcad("part.stl")
    async with app.run_test(size=(100, 30)) as pilot:
        assert building.wait(5)
        t0 = time.monotonic()
        await pilot.press("q")
    assert time.monotonic() - t0 < 1.0
    t = app._load_thread
    assert t.daemon and t.is_alive()              # left behind: the process exits without it


async def test_a_crash_during_a_load_cancels_it(monkeypatch):
    seen = {}

    def slow_load(path, cancel=None, **opts):
        seen["cancel"] = cancel
        cancel.wait(10)
        raise LoadError("Load cancelled.")

    monkeypatch.setattr(app_mod, "render", FakeRender())
    monkeypatch.setattr(app_mod, "load", slow_load)
    app = Termcad("slow.3mf")
    with pytest.raises(ZeroDivisionError):
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert "cancel" in seen
            app.call_later(lambda: 1 / 0)
            await pilot.pause(0.5)
    assert seen["cancel"].is_set()


@pytest.mark.parametrize("initial", [0.375, 0.5, 0.66, 1.0])   # macOS, Windows, X11 defaults; a slow setting
async def test_holding_a_key_with_os_repeat_delay_draws_no_full_frame(dr, initial):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        for attempt in range(3):
            n = len(dr.details)
            await pilot.press("right")                   # key down
            await pilot.pause(initial)                   # the OS waits before repeating
            gaps, last = [], time.monotonic()
            for _ in range(20):                          # then repeats every 33 ms
                await pilot.press("right")
                await pilot.pause(0.033)
                gaps.append(time.monotonic() - last)
                last = time.monotonic()
            held = dr.details[n:]
            stalled = max(gaps) >= app_mod.SETTLE_REPEAT  # a busy CI runner paused the "key": a full frame is right
            if not stalled:
                assert held and set(held) == {"fast"}, held
            assert await quiet(pilot, dr) == ([] if stalled and held[-1:] == ["full"] else ["full"])
            assert await quiet(pilot, dr, 1.0) == []
            if not stalled:
                return
        pytest.skip(f"the test machine stalled over {app_mod.SETTLE_REPEAT} s between repeats in 3 tries")


# ---- review round 2 -------------------------------------------------------------------------
class Builds:
    """Counts loads and Scene builds running at once (both take a while and ignore cancel)."""

    def __init__(self, load_s=0.15, scene_s=0.15):
        self.lock = threading.Lock()
        self.now = self.most = 0
        self.loads, self.scenes = [], []
        self.load_s, self.scene_s = load_s, scene_s
        self.gate = None          # an Event: loads wait for it (the ] presses all land meanwhile)

    def busy(self, seconds, gate=None):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        if gate is not None:
            gate.wait(10)
        time.sleep(seconds)
        with self.lock:
            self.now -= 1

    def load(self, path, cancel=None, **opts):
        self.loads.append(Path(path).name)
        self.busy(self.load_s, self.gate)
        return fake_load(path)

    def scene(self, tris, colors=None):
        self.scenes.append(len(tris))
        self.busy(self.scene_s)
        return SimpleNamespace(n=len(tris))


async def wait_idle(app, pilot, timeout=10):
    end = time.monotonic() + timeout
    while app.load_busy() and time.monotonic() < end:
        await pilot.pause(0.02)
    await pilot.pause()
    await pilot.pause()


async def test_many_next_presses_build_one_at_a_time_and_show_the_last(tmp_path, monkeypatch):
    for n in "abcdefg":
        (tmp_path / f"{n}.stl").write_bytes(b"")
    b = Builds()
    r = FakeRender()
    r.Scene = b.scene
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", b.load)
    app = Termcad(str(tmp_path / "a.stl"))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_idle(app, pilot)
        assert app.model.path.name == "a.stl"
        b.loads.clear(), b.scenes.clear()
        b.gate = threading.Event()
        for _ in range(5):                                  # ] five times while b.stl is still loading
            await pilot.press("right_square_bracket")
            await pilot.pause(0.03)
        b.gate.set()
        await wait_idle(app, pilot)
        assert app.model.path.name == "f.stl"               # a + 5: each ] steps from the file asked for
        assert b.most == 1                                  # never two loads / builds at once
        assert b.loads == ["b.stl", "f.stl"]                # c, d, e were replaced before they started
        assert len(b.scenes) == 1                           # and b, replaced while loading, built no Scene
        assert "f.stl" in str(app.query_one("#header").render())
        await pilot.press("left_square_bracket")            # and back from the part on screen
        await wait_idle(app, pilot)
        assert app.model.path.name == "e.stl"


async def test_big_part_releases_the_old_scene_before_building_the_new(tmp_path, monkeypatch):
    for n in "ab":
        (tmp_path / f"{n}.stl").write_bytes(b"")
    big = np.zeros((app_mod.RELEASE_TRIS, 3, 3))
    def load(path, cancel=None, **opts):
        return Model(Path(path), tris=big)

    def scene(tris, colors=None):
        time.sleep(1.0)
        return SimpleNamespace(n=len(tris))

    r = FakeRender()
    monkeypatch.setattr(app_mod, "render", r)
    monkeypatch.setattr(app_mod, "load", load)
    app = Termcad(str(tmp_path / "a.stl"))
    r.Scene = lambda tris, colors=None: SimpleNamespace(n=len(tris))
    async with app.run_test(size=(100, 30)) as pilot:
        await wait_idle(app, pilot)
        r.Scene = scene
        await pilot.press("right_square_bracket")
        await pilot.pause(0.15)
        assert app.scene is None and app.query_one(View).strips is not None   # last frame stays shown
        n = r.draws
        await pilot.press("right")                          # nothing to turn meanwhile: no frame, no crash
        await pilot.pause()
        assert r.draws == n
        await pilot.press("escape")                         # too late to cancel: it is being prepared
        assert "being prepared" in status(app)
        await wait_idle(app, pilot)
        assert app.model.path.name == "b.stl" and app.scene is not None


async def test_a_single_tap_waits_longer_than_a_key_repeat_stream(dr):
    app = Termcad("part.stl")
    async with app.run_test(size=(80, 30)) as pilot:
        await settle(app, pilot)
        n = len(dr.details)
        await pilot.press("right")                          # one tap: the full frame comes after SETTLE
        await pilot.pause(app_mod.SETTLE - 0.25)
        assert dr.details[n:] == ["fast"]
        await pilot.pause(0.5)
        assert dr.details[n:] == ["fast", "full"]
        for _ in range(10):                                 # a repeat stream: soon after the last one
            await pilot.press("right")
            await pilot.pause(0.033)
        n = len(dr.details)
        await pilot.pause(app_mod.SETTLE_REPEAT + 0.25)
        assert dr.details[n:] == ["full"]
        assert await quiet(pilot, dr, 1.0) == []
