"""The interactive viewer: header, the part, a status line and a prompt at the bottom.

The part never moves on its own: input handlers only change the camera and ask for a
render; at most one render is pending at a time, so a burst of keys draws one frame.

Detail: while the part is being turned, zoomed or panned (keys, drag, wheel) frames use the renderer's
simplified mesh (draw(detail="fast")); SETTLE (a single input) or SETTLE_REPEAT (after a stream of inputs,
e.g. auto-repeat) seconds after the last such input one full-detail frame
is drawn, then nothing. Every other frame (load, preset view, style, colour, resize, tree) is full
detail and needs no extra frame. A renderer whose draw() has no `detail` argument draws full frames only.

Scale: camera.zoom = fit * user_zoom. `fit` makes the part fill the view and is recomputed
only on load, reset, preset views, style change and resize, never while turning or changing the colour
mode, so a turn never changes the scale. The status line shows user_zoom (1.0x = fitted).

Tree panel (termcad.tree): shown on the left when the file has a SolidWorks tree and the terminal is at
least 100 columns wide; t toggles it, and that choice then holds across resizes. Tab moves focus
between the tree and the part. In the tree the arrows move the selection (they never turn the part),
Enter zooms to the selected component, h hides or shows it; the other view keys work as usual. The
selected component is drawn in the accent colour; a feature only shows its details. Enter also makes the
component's centre the pivot: turning, zooming and resizing keep it in the middle of the view until r
(reset), w/a/s/d (pan) or another file.
"""
from __future__ import annotations

import inspect
import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.message import Message
from textual.containers import Horizontal, VerticalScroll
from textual.screen import ModalScreen
from textual.strip import Strip
from textual.suggester import Suggester
from textual.widget import Widget
from textual.widgets import Input, Static

import threading

from termcad.loaders import EXTENSIONS
from termcad.textsafe import clean
from termcad.sandbox import load  # parses in a watched child process (memory and time limits)
from termcad.types import Camera, LoadError

from termcad import render
from termcad.render import COLOR_MODES, DEFAULT_SOLID, hex_of, parse_hex
from termcad.tree import Details, TreePanel, TreeView, details_text

TREE_MIN_WIDTH = 100   # the tree panel opens by itself only in terminals at least this wide

ACCENT = "#d97757"  # the one accent colour: prompt, file name, errors


class FromLoad(Message):
    """A load worker's result, posted (never waited for) so a worker can finish while the app exits."""

    def __init__(self, callback, *args) -> None:
        super().__init__()
        self.callback, self.args = callback, args

VIEWS = {
    "front": (0, 0), "back": (180, 0), "left": (90, 0), "right": (-90, 0),
    "top": (0, 90), "bottom": (0, -90), "iso": (-35, 30),
}
COMMANDS = {
    "/open": "open a file or folder", "/view": "front back left right top bottom iso",
    "/style": "hd ascii code blocks", "/color": "off file direction solid #rrggbb",
    "/info": "details of the open file",
    "/help": "keys and commands", "/quit": "leave termcad",
}
KEY = Style(bold=True, color="bright_white")   # keys: bright bold white
DESC = Style(color="grey70")                    # descriptions: softer, still easy to read
HEAD = Style(bold=True, color=ACCENT)
HINTS = [("←↑↓→", "turn"), ("+/-", "zoom"), ("m", "style"), ("c", "color")]  # dropped from the right when narrow
GAP = "   "
DENSE = "too dense to draw fully"   # status notice while the renderer sets Frame.partial

# Help panel: (key, description) rows per group; a key of None is a plain line.
HELP_GROUPS = {
    "MOVE": [("← →", "turn"), ("↑ ↓", "tilt"), ("shift+↑↓←→", "turn 45°"), ("ctrl+↑↓←→", "turn 1°"),
             ("+ -", "zoom"), ("w a s d", "pan"), ("r", "reset")],
    "VIEW": [("1", "front", "5", "top"), ("2", "back", "6", "bottom"), ("3", "left", "7", "iso"),
             ("4", "right"), ("m", "change style"), ("c", "color mode"), ("x", "axis marker")],
    "FILES": [("[", "previous file"), ("]", "next file"), (None, "drop a file to open it"), ("q", "quit")],
    "TREE": [("t", "show / hide panel"), ("tab", "tree ↔ part"), ("↑ ↓", "select"),
             ("← →", "collapse / expand"), ("enter", "zoom to it"), ("h", "hide / show it")],
    "COMMANDS": [("/open", "<path>"), ("/view", "<name>"), ("/style", "<name>"), ("/color", "<mode|#hex>"),
                 ("/info", "")],
}
# Layouts by available width: three columns of COL_W3 (fits 80x24), two of COL_W, else one.
HELP_COLUMNS3 = (("MOVE", "FILES"), ("VIEW", "COMMANDS"), ("TREE",))
HELP_COLUMNS = (("MOVE", "TREE", "FILES"), ("VIEW", "COMMANDS"))
COL_W3 = 24
COL_W = 30  # width of the left column in the two-column panel

# Mouse drag: degrees per cell. Cells are about twice as tall as wide, so a column turns
# half as far as a row: the same hand movement turns the same amount either way.
DRAG_YAW = 1.5
DRAG_PITCH = 3.0
RELEASE_TRIS = 200_000   # a new part this big: the old Scene is dropped before the new one is built
LOAD_JOIN = 0.1   # seconds run() waits, on the way out, for a cancelled load to finish
# Seconds after the last move input before the one full-detail frame. After a fresh input (none in the
# REPEAT_GAP before it) the wait is SETTLE, longer than the OS key-repeat delay (macOS ~375 ms, Windows
# 500 ms, X11 660 ms by default, about 1 s at the slow end), so holding an arrow draws no full frame
# before the first repeat. Once inputs come as a stream (auto-repeat, drag, wheel) it is SETTLE_REPEAT
# after the last one.
SETTLE = 1.1
SETTLE_REPEAT = 0.3
REPEAT_GAP = 0.15
ARROW_STEP = 5    # degrees per arrow tap
BIG_STEP = 45     # shift+arrow
FINE_STEP = 1     # ctrl+arrow (macOS Terminal/iTerm2 option+←/→ arrive as ctrl+←/→ too) or alt+arrow


def tidy(a: float) -> float:
    """Round an angle so repeated small turns never pile up float error (and presets stay exact)."""
    a = round(a, 6)
    return 0.0 if a == 0 else a


def _help_block(name: str) -> list[Text]:
    rows = HELP_GROUPS[name]
    keyw = max(len(r[0]) for r in rows if r[0]) + 2
    if name == "COMMANDS":
        keyw = 0
    lines = [Text(name, HEAD)]
    for r in rows:
        t = Text()
        if r[0] is None:
            t.append(r[1], DESC)
        elif name == "COMMANDS":
            t.append(r[0], KEY)
            t.append(" " + r[1] if r[1] else "", DESC)
        else:
            t.append(r[0].ljust(keyw), KEY)
            t.append(r[1], DESC)
            if len(r) == 4:  # second view preset on the same row
                t.append(" " * (10 - len(r[1])))
                t.append(r[2].ljust(keyw), KEY)
                t.append(r[3], DESC)
        lines.append(t)
    return lines


def help_text(width: int) -> Text:
    """The help panel: three aligned columns when they fit (80x24), else two, else one (it scrolls)."""
    out: list[Text] = []
    if width >= 2 * COL_W + 2:
        layout, col_w = (HELP_COLUMNS3, COL_W3) if width >= 3 * COL_W3 else (HELP_COLUMNS, COL_W)
        cols = []
        for names in layout:
            lines: list[Text] = []
            for name in names:
                lines += ([Text()] if lines else []) + _help_block(name)
            cols.append(lines)
        for i in range(max(map(len, cols))):
            t = Text()
            for j, col in enumerate(cols):
                if i < len(col):
                    t.append_text(col[i])
                if j < len(cols) - 1:
                    t.pad_right((j + 1) * col_w - len(t))
            t.rstrip()
            out.append(t)
        out.append(Text())
    else:
        for name in ("MOVE", "VIEW", "TREE", "FILES", "COMMANDS"):
            out += _help_block(name) + [Text()]
    out.append(Text.assemble(("? ", KEY), ("or ", DESC), ("Esc ", KEY), ("closes this panel", DESC)))
    return Text("\n").join(out)


def is_confirm(e: Exception) -> bool:
    """The SolidWorks loader's "ask before converting this big assembly" (ConfirmNeeded, with .count)."""
    try:
        from termcad.loaders import solidworks
        cls = getattr(solidworks, "ConfirmNeeded", None)
    except Exception:  # the loader may not be importable here; fall back to the class name
        cls = None
    if cls is not None and isinstance(e, cls):
        return True
    return any(c.__name__ == "ConfirmNeeded" for c in type(e).__mro__)


def norm_yaw(a: float) -> float:
    a = (tidy(a) + 180) % 360 - 180
    return 180.0 if a == -180 else tidy(a)


def parse_path(text: str) -> Path | None:
    """Turn pasted or dropped text into a path: quotes, escaped spaces, file:// URLs, ~."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    s = lines[0]
    if s.startswith("& "):  # PowerShell-style drop: & 'C:\x.stl'
        s = s[2:].strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    elif s.lower().startswith("file://"):
        u = urlparse(s)
        s = unquote(u.path)
        if u.netloc and u.netloc != "localhost":
            s = f"//{u.netloc}{s}"
        if re.match(r"^/[A-Za-z]:", s):  # file:///C:/x -> C:/x
            s = s[1:]
    elif os.name == "nt":
        s = s.replace("\\ ", " ")
    else:
        s = re.sub(r"\\(.)", r"\1", s)
    return Path(s).expanduser() if s else None


MAX_ENTRIES = 20_000   # entries read from one folder for completion and [ ] browsing
_listing: dict[str, tuple[int, list[tuple[str, bool, bool]]]] = {}   # folder -> (mtime, entries)


def folder_entries(folder: Path) -> list[tuple[str, bool, bool]]:
    """(name, is folder, is a supported file) for up to MAX_ENTRIES entries, sorted by lower-case name. Kept until
    the folder's modification time changes, so typing in /open reads a big folder once, not per key."""
    try:
        key = os.path.abspath(folder)
        mtime = os.stat(key).st_mtime_ns
    except (OSError, ValueError):
        return []
    hit = _listing.get(key)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    out = []
    try:
        with os.scandir(key) as it:
            for e in it:
                if len(out) >= MAX_ENTRIES:
                    break
                try:
                    is_dir = e.is_dir()
                    ok = (not is_dir and os.path.splitext(e.name)[1].lower() in EXTENSIONS
                          and e.is_file())
                except OSError:
                    continue
                out.append((e.name, is_dir, ok))
    except OSError:
        return []
    out.sort(key=lambda x: x[0].lower())
    if len(_listing) >= 16:
        _listing.pop(next(iter(_listing)))
    _listing[key] = (mtime, out)
    return out


def supported_files(folder: Path) -> list[Path]:
    return [folder / name for name, _, ok in folder_entries(folder) if ok]


def frame_to_strips(frame) -> list[Strip]:
    """One Strip per row; runs of equal fg/bg become one Segment."""
    chars = np.ascontiguousarray(frame.chars, dtype="<U1")
    rows, cols = chars.shape
    if cols == 0:
        return [Strip([]) for _ in range(rows)]
    chars = np.where(chars == "", " ", chars)  # NUL cells would corrupt the line
    lines = chars.view(f"<U{cols}").ravel()  # one str per row, no Python loop over cells
    colour = [c for c in (frame.fg, frame.bg) if c is not None]
    if not colour:
        return [Strip([Segment(str(line).ljust(cols))], cols) for line in lines]
    key = np.concatenate([c.astype(np.uint8) for c in colour], axis=2)  # (rows, cols, 3|6)
    change = np.any(key[:, 1:] != key[:, :-1], axis=2)
    styles: dict[bytes, Style] = {}
    strips = []
    for r in range(rows):
        line = str(lines[r]).ljust(cols)
        starts = np.concatenate(([0], np.flatnonzero(change[r]) + 1))
        ends = np.append(starts[1:], cols)
        segs = []
        for a, b in zip(starts.tolist(), ends.tolist()):
            k = key[r, a]
            kb = k.tobytes()
            st = styles.get(kb)
            if st is None:
                fg = bg = None
                i = 0
                if frame.fg is not None:
                    if k[:3].tolist() != [255, 255, 255]:  # white = the terminal's own text colour
                        fg = "rgb({},{},{})".format(*k[:3].tolist())
                    i = 3
                if frame.bg is not None and k[i:i + 3].any():  # black = the terminal's own background
                    bg = "rgb({},{},{})".format(*k[i:i + 3].tolist())
                st = styles[kb] = Style(color=fg, bgcolor=bg)
            segs.append(Segment(line[a:b], st))
        strips.append(Strip(segs, cols))
    return strips


class PathSuggester(Suggester):
    """Completes command names, view/style names and filesystem paths after /open."""

    def __init__(self) -> None:
        super().__init__(use_cache=False, case_sensitive=True)

    async def get_suggestion(self, value: str) -> str | None:
        if not value.startswith("/"):
            return None
        if " " not in value:
            return next((c + " " for c in COMMANDS if c.startswith(value) and c != value), None)
        cmd, _, arg = value.partition(" ")
        if cmd == "/view":
            names = list(VIEWS)
        elif cmd == "/style":
            names = list(render.STYLES)
        elif cmd == "/color":
            names = list(COLOR_MODES)
        elif cmd == "/open":
            return complete_path(arg, value[: len(value) - len(arg)])
        else:
            return None
        return next((f"{cmd} {n}" for n in names if n.startswith(arg) and n != arg), None)


def path_matches(arg: str) -> tuple[str, str, list[str]]:
    """(folder part, typed name part, matching entries: folders with '/', supported files)."""
    cut = max(arg.rfind("/"), arg.rfind("\\") if os.name == "nt" else -1) + 1
    head, tail = arg[:cut], arg[cut:]
    folder = Path(os.path.expanduser(head)) if head else Path(".")
    hidden = tail.startswith(".")
    names = [
        name + ("/" if is_dir else "")
        for name, is_dir, ok in folder_entries(folder)
        if (is_dir or ok) and name.startswith(tail) and (hidden or not name.startswith("."))
    ]
    return head, tail, names


def complete_path(arg: str, prefix: str) -> str | None:
    """Complete as far as all matches agree (like a shell); several matches are listed, not guessed."""
    head, tail, names = path_matches(arg)
    if not names:
        return None
    best = names[0] if len(names) == 1 else os.path.commonprefix(names)
    if clean(best) != best:  # a name with control characters is never put on screen as typed text
        return None
    return None if best == tail else prefix + head + best


class Panel(ModalScreen):
    """A centred, bordered panel over the part (help or /info). ? or Esc closes it."""

    DEFAULT_CSS = f"""
    Panel {{ align: center middle; background: transparent; }}
    Panel > VerticalScroll {{ width: auto; height: auto; max-width: 100%; max-height: 100%;
        border: round {ACCENT}; padding: 0 2; background: $background; }}
    Panel Static {{ width: auto; }}
    """
    BINDINGS = [Binding("escape", "close", show=False), Binding("question_mark", "close", show=False)]

    def __init__(self, build) -> None:
        super().__init__()
        self.build = build  # width -> Text, so a resize can switch to one column

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static(self.build(self.app.size.width - 8))

    def on_resize(self, event: events.Resize) -> None:
        self.query_one(Static).update(self.build(event.size.width - 8))

    def action_close(self) -> None:
        self.dismiss()


class StatusLine(Widget):
    """One line: key hints on the left (or the latest message), view status on the right."""

    DEFAULT_CSS = "StatusLine { height: 1; padding: 0 1; }"

    def render(self) -> Text:
        return self.app.status_text(self.content_size.width)


class CommandList(Static):
    """Matching commands with a short description, just above the prompt while typing /..."""

    DEFAULT_CSS = """
    CommandList { layer: overlay; dock: bottom; margin: 0 1 3 1; height: auto; padding: 0 1;
        background: $background; display: none; }
    """


class Prompt(Input):
    BINDINGS = [
        Binding("tab", "complete", "Complete", show=False),
        Binding("escape", "leave", "Back", show=False),
    ]

    def action_complete(self) -> None:
        if self._suggestion and len(self._suggestion) > len(self.value):
            self.value = self._suggestion
            self.cursor_position = len(self.value)

    def on_mount(self) -> None:
        self.cursor_blink = False  # a blinking cursor would write to the terminal while idle

    def _on_paste(self, event: events.Paste) -> None:
        if self.value == "/":  # pressed / and then dropped a file: the path replaces the lone /
            self.value = ""  # Input's own _on_paste then inserts the text (Textual calls each class's handler)

    def action_leave(self) -> None:
        self.app.cancel_load()
        self.value = ""
        self.app.query_one(View).focus()


class View(Widget, can_focus=True):
    """Shows the last drawn Frame, or a hint when nothing is loaded."""

    DEFAULT_CSS = "View { height: 1fr; width: 1fr; }"

    def __init__(self) -> None:
        super().__init__()
        self.strips: list[Strip] | None = None
        self._drag: tuple[float, float, float, float] | None = None  # start x, y, yaw, pitch

    def render_line(self, y: int) -> Strip:
        w = self.size.width
        if self.strips is None:
            hint = ["Nothing open.", "", "Type /open <path>, paste a path, or drop a file here.",
                    "termcad opens " + " ".join(EXTENSIONS)]
            top = (self.size.height - len(hint)) // 2
            i = y - top
            text = hint[i] if 0 <= i < len(hint) else ""
            return Strip([Segment(text.center(w), Style(dim=i > 0))], w)
        if y < len(self.strips):
            return self.strips[y].crop_extend(0, w, None)
        return Strip.blank(w)

    def on_resize(self, event: events.Resize) -> None:
        if self.app.tree_pref is None:      # the panel opens / closes by itself with the terminal width
            self.app.update_tree_panel()
        if (event.size.width, event.size.height) != self.app._drawn_size:
            self.app.refit()                # not when a frame was already drawn at this size

    def on_key(self, event: events.Key) -> None:
        focused = self.screen.focused
        if isinstance(focused, Prompt):  # keys that were queued behind "/" belong to the prompt
            focused.post_message(events.Key(event.key, event.character))
            event.stop()
            event.prevent_default()
            return
        if event.key == "tab" and self.app.tree_visible():
            self.app.focus_tree()
            event.stop()
            event.prevent_default()
            return
        if self.app.handle_view_key(event.key, event.character):
            event.stop()
            event.prevent_default()

    def on_paste(self, event: events.Paste) -> None:
        event.stop()
        self.app.open_text(event.text)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        c = self.app.camera
        self._drag = (event.screen_x, event.screen_y, c.yaw, c.pitch)
        self.capture_mouse()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        self._drag = None
        self.release_mouse()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self._drag is None or not event.button:
            return
        # The angle is a function of the total distance from where the drag started, so tiny
        # moves never round away and dragging out and back lands exactly on the start angle.
        x0, y0, yaw0, pitch0 = self._drag
        dx, dy = event.screen_x - x0, event.screen_y - y0
        self.app.set_angles(yaw0 + dx * DRAG_YAW, pitch0 - dy * DRAG_PITCH)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self.app.zoom_by(1.25)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self.app.zoom_by(1 / 1.25)


class Termcad(App):
    CSS = """
    #header { border: round $foreground 50%; border-title-color: #d97757; height: 3; padding: 0 1; }
    Screen { layers: base overlay; }
    Prompt { border: round $foreground 50%; height: 3; }
    Prompt:focus { border: round #d97757; }
    #main { height: 1fr; }
    """
    BINDINGS = [Binding("ctrl+c", "quit", "Quit", show=False, priority=True)]

    def __init__(self, path: str | Path | None = None, style: str | None = None, view: str = "iso",
                 color: str | None = None) -> None:
        super().__init__(ansi_color=True)
        self.start_path = path
        yaw, pitch = VIEWS[view]
        self.camera = Camera(yaw=yaw, pitch=pitch)
        self.style = style or render.STYLES[0]
        self.user_zoom = 1.0  # what + / - and the wheel change; shown in the status line
        self.fit = 1.0        # zoom at which the part fills the view (see refit)
        self._refit = True    # recompute fit at the next render, when the view size is known
        self.model = None
        self.scene = None
        self.bbox = None
        self.current: Path | None = None  # last file asked for, for [ / ] browsing
        self.message = ""
        self.error = False  # message is an error: shown in the accent colour
        self.axes = True    # X/Y/Z marker in the corner; x toggles
        # Colour mode: color_mode is what is drawn; color_pref is the mode the user picked (None = the
        # default: "file" when the part has colours, else "off"), carried over to the next file.
        self.solid = DEFAULT_SOLID
        self.color_pref = None
        if color:
            rgb = parse_hex(color) if color.startswith("#") else None
            if rgb is not None:
                self.solid, self.color_pref = rgb, "solid"
            elif color in COLOR_MODES:
                self.color_pref = color
        self.color_mode = "off"
        self.generation = 0
        self._pending = False
        self.tree_pref: bool | None = None   # None: automatic (wide terminal + a tree); t sets it
        self.tree_picked = False   # the user has used the tree since the load: highlight its selection
        self.pivot = None          # scene point kept in the middle of the view (Enter on a component)
        self.hidden = None         # ranges of Model.tris the user hid in the tree (h), or None
        self.confirm = None        # (path, count) while asking whether to convert a big assembly
        self._drawn_highlight = None
        self.partial = False       # the last frame was too dense to draw fully (Frame.partial)
        self._full_next = True     # a render asked for full detail since the last frame
        self._drawn_fast = False   # the last frame used the simplified mesh: one full frame is owed
        self._settle_timer = None
        self._settle_delay = SETTLE
        self._last_move = float("-inf")   # time.monotonic() of the last move input
        self._detail_fn = self._detail_ok = None
        self._drawn_size = None    # (cols, rows) of the last frame drawn
        # Loading: one daemon thread runs one load (and its Scene build) at a time. A newer open replaces
        # the queued one, so a burst of [ / ] builds only the file asked for last.
        self._load_cv = threading.Condition()
        self._load_next = None     # (path, gen, cancel, convert_big) waiting for the thread
        self._load_running = False
        self._load_thread = None
        self.loading_path = None   # the file asked for while its load is pending: [ / ] step from it
        self._released_gen = None  # the load for which the old Scene was dropped (see RELEASE_TRIS)

    def exit(self, *args, **kwargs) -> None:
        """q, /quit and Ctrl+C: stop a running load first, so its loader child is stopped too."""
        self.cancel_load(quiet=True)
        super().exit(*args, **kwargs)

    async def _shutdown(self) -> None:
        # Every way out, a crash included, stops a running load.
        self.cancel_load(quiet=True)
        await super()._shutdown()

    def run(self, *args, **kwargs):
        try:
            return super().run(*args, **kwargs)
        finally:
            self.cancel_load(quiet=True)
            t = getattr(self, "_load_thread", None)
            if t is not None and self.load_busy():
                t.join(LOAD_JOIN)   # a moment for a cancelled load to stop its child; never longer

    def compose(self) -> ComposeResult:
        header = Static("no file", id="header")
        header.border_title = "termcad"
        yield header
        with Horizontal(id="main"):
            yield TreePanel()
            yield View()
        yield StatusLine(id="status")
        yield CommandList()
        yield Prompt(placeholder="Press / for commands, or drop a file here", suggester=PathSuggester(),
                     select_on_focus=False)

    def on_mount(self) -> None:
        self.query_one(View).focus()
        self.query_one(TreeView).set_tree(None)
        self.update_status()
        if self.start_path:
            self.open_path(Path(self.start_path).expanduser())

    # ---- rendering -------------------------------------------------------
    def request_render(self, moving: bool = False) -> None:
        """Schedule one render after the queued input is handled; never more than one. `moving`: the
        input turns, zooms or pans, so the frame may use the simplified mesh (see SETTLE)."""
        if moving:
            self._stop_settle()            # still moving: the full-detail frame waits for the input to stop
            now = time.monotonic()
            self._settle_delay = SETTLE_REPEAT if now - self._last_move <= REPEAT_GAP else SETTLE
            self._last_move = now
        else:
            self._full_next = True
        if not self._pending:
            self._pending = True
            self.query_one(View).call_later(self._render)

    def _render(self) -> None:
        self._pending = False
        view = self.query_one(View)
        cols, rows = view.size.width, view.size.height
        source = self.scene if self.scene is not None else (self.model.image if self.model else None)
        if source is not None and cols > 0 and rows > 0:
            if self._refit:
                self._refit = False
                self.fit = 1.0
                if self.scene is not None:
                    try:
                        self.fit = float(render.fit_zoom(self.scene, self.camera, cols, rows, self.style))
                    except Exception:  # a fitting bug must not stop the part from drawing
                        self.fit = 1.0
                self.apply_zoom()
            if self.pivot is not None and self.scene is not None:
                self.camera.pan_x, self.camera.pan_y = render.pan_to(self.pivot, self.camera, cols, rows)
            self._drawn_highlight = self.highlight()
            self._drawn_size = (cols, rows)
            fast = self._takes_detail() and not self._full_next
            self._full_next = False
            extra = {"detail": "fast" if fast else "full"} if self._takes_detail() else {}
            try:
                frame = render.draw(source, self.camera, cols, rows, self.style, axes=self.axes,
                                    mode=self.color_mode, solid=self.solid,
                                    highlight=self._drawn_highlight, hidden=self.hidden, **extra)
                view.strips = frame_to_strips(frame)
                self.partial = bool(getattr(frame, "partial", False))
            except Exception as e:  # a renderer bug must not crash the viewer
                self.message, self.error = f"draw failed: {e}", True
                self.partial = fast = False
            self._drawn_fast = fast
            self._stop_settle()
            if fast:
                self._settle_timer = self.set_timer(self._settle_delay, self._settle)
        view.refresh()
        self.update_status()

    def _takes_detail(self) -> bool:
        """Whether render.draw takes detail= (checked once per draw function)."""
        fn = render.draw
        if fn is not self._detail_fn:
            self._detail_fn = fn
            try:
                self._detail_ok = "detail" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                self._detail_ok = False
        return bool(self._detail_ok)

    def _stop_settle(self) -> None:
        if self._settle_timer is not None:
            self._settle_timer.stop()
            self._settle_timer = None

    def _settle(self) -> None:
        """Input stopped: replace the simplified frame with one full-detail frame (once)."""
        self._settle_timer = None
        if self._drawn_fast and not self._pending:
            self.request_render()

    def update_status(self) -> None:
        self.query_one(StatusLine).refresh()

    def view_name(self) -> str:
        c = self.camera
        name = next((n for n, v in VIEWS.items() if v == (tidy(c.yaw), tidy(c.pitch))), None)
        return name or f"yaw {c.yaw:g}  pitch {c.pitch:g}"

    def status_text(self, width: int) -> Text:
        z = f"{self.user_zoom:.2f}".rstrip("0")
        z += "0" if z.endswith(".") else ""
        right = Text(GAP.join((self.view_name(), f"{z}x", self.style, self.color_label())), DESC)
        help_hint = Text.assemble(("?", KEY), (" help", DESC))
        room = width - len(right) - len(GAP)
        left = Text()
        # Priority for the room on the left: an error, then the "too dense" notice, then other messages.
        dense = Text(DENSE, Style(color=ACCENT)) if self.partial else None
        dense_w = len(dense) + len(GAP) if dense is not None else 0
        if self.message:
            first = clean(self.message.partition("\n")[0])   # file names and loader text: no escapes
            msg = Text(first, Style(bold=True, color=ACCENT) if self.error else DESC)
            msg_room = room - len(help_hint) - len(GAP)
            if not self.error:
                msg_room -= dense_w
            msg.truncate(max(msg_room, 0), overflow="ellipsis")
            if len(msg):
                left.append_text(msg)
                left.append(GAP)
        if dense is not None and len(left) + dense_w + len(help_hint) <= room:
            left.append_text(dense)
            left.append(GAP)
        if not self.message:
            hints = HINTS + ([("t", "tree")] if self.has_tree() else [])
            for key, desc in hints:
                pair = Text.assemble((key, KEY), (" " + desc, DESC), GAP)
                if len(left) + len(pair) + len(help_hint) > room:
                    break
                left.append_text(pair)
        left.append_text(help_hint)
        pad = width - len(left) - len(right)
        if pad < 1:
            return left
        return Text.assemble(left, " " * pad, right)

    def open_panel(self, build) -> None:
        if not isinstance(self.screen, Panel):
            self.push_screen(Panel(build))

    def say(self, message: str, error: bool = False) -> None:
        self.message, self.error = message, error
        self.update_status()

    def has_colors(self) -> bool:
        return self.model is not None and self.model.colors is not None and not self.no_color

    def color_label(self) -> str:
        return hex_of(self.solid) if self.color_mode == "solid" else self.color_mode

    def modes(self) -> list[str]:
        """Colour modes that make sense for the open part, in c's cycling order."""
        if self.model is not None and self.model.tris is None:   # flat preview: only white or one colour
            return ["off", "solid"]
        return [m for m in COLOR_MODES if m != "file" or self.has_colors()]

    def default_mode(self) -> str:
        """The mode for a newly opened part: the user's pick where it applies, else file / off."""
        if self.no_color:
            return "off"
        pick = self.color_pref or ("file" if self.has_colors() else "off")
        return pick if pick in self.modes() else "off"

    def set_color(self, name: str) -> None:
        """Switch colour mode (or a #hex solid colour). Never refits: only the tint changes."""
        if self.no_color:
            self.say("NO_COLOR is set: colors are off")
            return
        rgb = parse_hex(name) if name.startswith("#") else None
        if rgb is not None:
            self.solid, name = rgb, "solid"
        elif name not in COLOR_MODES:
            self.say("colors: " + " ".join(COLOR_MODES) + " #rrggbb", error=True)
            return
        if name == "file" and not self.has_colors():
            self.say("This file has no colors")
            return
        if name not in self.modes():
            self.say(f"{name} colors need a 3D part")
            return
        self.color_pref = self.color_mode = name
        self.say(f"color {self.color_label()}")
        self.request_render()

    def cycle_color(self) -> None:
        if self.no_color:
            self.say("NO_COLOR is set: colors are off")
            return
        modes = self.modes()
        i = modes.index(self.color_mode) if self.color_mode in modes else -1
        self.set_color(modes[(i + 1) % len(modes)])

    # ---- camera ----------------------------------------------------------
    def flat(self) -> bool:
        return self.model is not None and self.model.image is not None and self.scene is None

    def turn(self, dyaw: float, dpitch: float) -> None:
        self.set_angles(self.camera.yaw + dyaw, self.camera.pitch + dpitch)

    def set_angles(self, yaw: float, pitch: float) -> None:
        """Turn to an absolute angle. Never refits: turning must not change the scale."""
        if self.flat():
            self.say(self.model.note or "flat preview: it cannot be turned")
            return
        c = self.camera
        yaw, pitch = norm_yaw(yaw), tidy(max(-90.0, min(90.0, pitch)))
        if (yaw, pitch) == (c.yaw, c.pitch):
            return  # e.g. a mouse move inside the same cell: nothing to draw
        c.yaw, c.pitch = yaw, pitch
        self.message = ""
        self.request_render(moving=True)

    def apply_zoom(self) -> None:
        self.camera.zoom = self.fit * self.user_zoom

    def refit(self) -> None:
        """Fit the part to the view again at the next render (load, reset, preset, style, resize)."""
        self._refit = True
        self.request_render()

    def zoom_by(self, f: float) -> None:
        # Enter on a small component may zoom past 50x; +/- then work from there.
        self.user_zoom = max(0.05, min(max(50.0, self.user_zoom), self.user_zoom * f))
        self.apply_zoom()
        self.request_render(moving=True)

    def set_view(self, name: str) -> None:
        if self.flat():
            self.say(self.model.note or "flat preview: it cannot be turned")
            return
        self.camera.yaw, self.camera.pitch = VIEWS[name]
        self.camera.pan_x = self.camera.pan_y = 0.0
        self.say(name)
        self.refit()

    def set_style(self, name: str) -> None:
        self.style = name
        self.refit()  # blocks cells have a different aspect, so the fit changes

    def handle_view_key(self, key: str, char: str | None) -> bool:
        arrows = {"right": (1, 0), "left": (-1, 0), "up": (0, 1), "down": (0, -1)}
        pans = {"w": (0, 0.05), "s": (0, -0.05), "a": (-0.05, 0), "d": (0.05, 0)}
        if self.answer_confirm(key, char):
            return True
        if key == "escape":
            return self.cancel_load()
        mod, _, base = key.rpartition("+")
        steps = {"": ARROW_STEP, "shift": BIG_STEP, "ctrl": FINE_STEP, "alt": FINE_STEP}
        if base in arrows and mod in steps:
            dy, dp = arrows[base]
            self.turn(dy * steps[mod], dp * steps[mod])
        elif char in ("+", "="):
            self.zoom_by(1.25)
        elif char == "-":
            self.zoom_by(1 / 1.25)
        elif char in pans:
            self.pivot = None                    # panning leaves the component pivot (pan stays as it is)
            self.camera.pan_x += pans[char][0]
            self.camera.pan_y += pans[char][1]
            self.request_render(moving=True)
        elif char and char in "1234567":
            self.set_view(list(VIEWS)[int(char) - 1])
        elif char == "m":
            styles = list(render.STYLES)
            self.set_style(styles[(styles.index(self.style) + 1) % len(styles)] if self.style in styles else styles[0])
        elif char == "c":
            self.cycle_color()
        elif char == "x":
            self.axes = not self.axes
            self.request_render()
        elif char == "t":
            self.toggle_tree()
        elif char == "r":
            self.pivot = None
            self.camera = Camera()
            self.user_zoom = 1.0
            self.message = ""
            self.refit()
        elif char in ("[", "]"):
            self.browse(1 if char == "]" else -1)
        elif char == "/":
            prompt = self.query_one(Prompt)
            self.screen.set_focus(prompt)  # now, so keys queued behind "/" are passed on to the prompt
            prompt.value = "/"
            prompt.cursor_position = 1
        elif char == "?":
            self.open_panel(help_text)
        elif char == "q":
            self.exit()
        else:
            return False
        return True

    # ---- tree panel --------------------------------------------------------
    def has_tree(self) -> bool:
        return self.model is not None and bool(getattr(self.model, "tree", None))

    def tree_visible(self) -> bool:
        return self.query_one(TreePanel).display

    def update_tree_panel(self) -> None:
        """Show the panel for a file with a tree: automatically when the terminal is wide enough, or as
        the user last chose with t. Hidden when there is no tree. A change resizes the view (one refit)."""
        want = self.has_tree() and (self.tree_pref if self.tree_pref is not None
                                    else self.size.width >= TREE_MIN_WIDTH)
        panel = self.query_one(TreePanel)
        if panel.display != want:
            panel.display = want
            if not want and isinstance(self.screen.focused, TreeView):
                self.focus_view()
            # No render here: the view's width changes, and its resize refits and draws one frame.

    def toggle_tree(self) -> None:
        if not self.has_tree():
            self.say("this file has no feature tree")
            return
        self.tree_pref = not self.tree_visible()
        self.update_tree_panel()
        if self.tree_pref:
            self.focus_tree()

    def focus_tree(self) -> None:
        if self.tree_visible():
            self.query_one(TreeView).focus()

    def focus_view(self) -> None:
        self.query_one(View).focus()

    def selected_item(self):
        return self.query_one(TreeView).item if self.has_tree() else None

    def highlight(self):
        """Triangle ranges of the selected component, while the panel is open and the user has used the
        tree since the load; never for features (they have no triangles of their own)."""
        if not (self.tree_picked and self.has_tree() and self.tree_visible() and self.scene is not None):
            return None
        it = self.selected_item()
        return it.ranges() if it is not None and it.is_part() else None

    def show_details(self) -> None:
        it = self.selected_item()
        self.query_one(Details).update(details_text(it) if it is not None else "")

    def tree_selected(self) -> None:
        """The selection moved: new details; a frame only if the highlight changes."""
        self.tree_picked = True
        self.show_details()
        if self.highlight() != self._drawn_highlight:
            self.request_render()

    def tree_focus_changed(self) -> None:
        if isinstance(self.screen.focused, TreeView) and not self.tree_picked:
            self.tree_selected()

    def zoom_to_selected(self) -> None:
        """Enter: fit the view to the selected component and turn about its centre from now on."""
        it = self.selected_item()
        if it is None:
            return
        self.tree_selected()
        if not it.is_part():
            self.say(f"{it.label()}: a {it.node.kind}, nothing to zoom to")
            return
        if self.scene is None:
            return
        view = self.query_one(View)
        cols, rows = view.size.width, view.size.height
        got = render.focus(self.scene, self.camera, cols, rows, it.ranges())
        if got is None:
            self.say(f"{it.label()}: not drawn")
            return
        zoom, centre = got
        self.pivot = centre
        self.user_zoom = zoom / self.fit if self.fit else 1.0
        self.apply_zoom()
        self.say(f"zoomed to {it.label()}  (r resets)")
        self.request_render()

    def toggle_hidden(self) -> None:
        """h: hide or show the selected component (and everything under it)."""
        tv = self.query_one(TreeView)
        it = tv.item
        if it is None:
            return
        if not it.ranges():
            what = "not drawn in this file" if it.node.kind == "component" else f"a {it.node.kind}: only components hide"
            self.say(f"{it.label()}: {what}")
            return
        it.hidden = not it.hidden
        ranges = [r for h in tv.hidden_items() for r in h.ranges()]
        self.hidden = ranges or None
        tv.refresh()
        self.tree_selected()
        self.say(f"{'hid' if it.hidden else 'showing'} {it.label()}" + ("  (h shows it again)" if it.hidden else ""))
        self.request_render()

    # ---- files -----------------------------------------------------------
    def browse(self, step: int) -> None:
        here = self.loading_path or self.current    # a repeated ] steps on from the file already asked for
        if here is None:
            self.say("no file open")
            return
        files = supported_files(here.parent)
        if not files:
            self.say("no supported files in this folder", error=True)
            return
        names = [p.name for p in files]
        if here.name in names:
            i = (names.index(here.name) + step) % len(files)
        else:
            i = 0 if step > 0 else len(files) - 1
        self.open_path(files[i])

    def open_text(self, text: str) -> None:
        path = parse_path(text)
        if path is not None:
            self.open_path(path)

    def open_path(self, path: Path, convert_big: bool = False) -> None:
        if path.is_dir():
            files = supported_files(path)
            if not files:
                self.say(f"{path}: no {', '.join(EXTENSIONS)} files in this folder", error=True)
                return
            path = files[0]
        self.cancel_load(quiet=True)             # a newer open replaces a load still running
        self.confirm = None
        self.generation += 1
        self._cancel = threading.Event()
        self.loading_path = path
        self.say(f"loading {path.name} …  (Esc cancels)")
        with self._load_cv:
            self._load_next = (path, self.generation, self._cancel, convert_big)   # replaces a queued one
            self._load_cv.notify()
            if self._load_thread is None or not self._load_thread.is_alive():
                # A daemon thread, not a Textual worker: those run in asyncio's default executor, which is
                # joined at exit, so quitting would wait for a Scene build that cannot be cancelled.
                self._load_thread = threading.Thread(target=self._loader, name="termcad-load", daemon=True)
                self._load_thread.start()

    def _loader(self) -> None:
        """The load thread: one load at a time, always the latest request."""
        while True:
            with self._load_cv:
                while self._load_next is None:
                    self._load_running = False
                    self._load_cv.wait()
                job, self._load_next = self._load_next, None
                self._load_running = True
            self._load(*job)

    def load_busy(self) -> bool:
        """A load is running or waiting for the load thread."""
        with self._load_cv:
            return self._load_running or self._load_next is not None

    def cancel_load(self, quiet: bool = False) -> bool:
        """Stop the running load, if any; the part on screen stays. Returns True if one was running.
        Esc (not quiet) cannot cancel a big part whose file is already read: the old part was dropped
        to make room for it (RELEASE_TRIS), so it is shown when ready. A newer open or quitting can."""
        ev = getattr(self, "_cancel", None)
        if ev is None or ev.is_set():
            return False
        if not quiet and self._released_gen == self.generation:
            self.say(f"too late to cancel: {self.loading_path.name} is being prepared")
            return True
        ev.set()
        self.generation += 1                     # its result, if it still arrives, is ignored
        self.loading_path = None
        if not quiet:
            self.say("Load cancelled.")
        return True

    def _release_old(self, gen: int) -> None:
        """The next big part is read: drop the old Scene so both are never in memory at once. The last
        frame stays on screen; input is not drawn until the new part is ready."""
        if gen == self.generation and self.scene is not None:
            self.scene = None
            self._released_gen = gen

    def _load(self, path: Path, gen: int, cancel: threading.Event, convert_big: bool = False) -> None:
        try:
            model = load(path, cancel=cancel, convert_big=True) if convert_big else load(path, cancel=cancel)
            if cancel.is_set():
                return                           # replaced or cancelled meanwhile: build nothing for it
            scene = bbox = None
            if model.tris is not None:
                if len(model.tris) >= RELEASE_TRIS:
                    self._from_load(self._release_old, gen)
                pts = model.tris.reshape(-1, 3)
                bbox = (pts.min(axis=0), pts.max(axis=0)) if len(pts) else None
                scene = render.Scene(model.tris, model.colors)
                if scene.n == 0:
                    raise LoadError(f"{path.name}: every triangle has zero area; nothing to draw.")
            elif model.image is None:
                raise LoadError(f"{path.name}: nothing to show in this file.")
        except LoadError as e:
            if is_confirm(e):
                self._from_load(self._ask_convert, gen, path, getattr(e, "count", None), str(e))
            else:
                self._from_load(self._failed, gen, str(e))
        except Exception as e:  # never show a traceback for a bad file
            self._from_load(self._failed, gen, f"{path.name}: could not open ({type(e).__name__}: {e})")
        else:
            self._from_load(self._loaded, gen, model, scene, bbox)

    def _from_load(self, callback, *args) -> None:
        """Hand a result to the app without waiting: call_from_thread would block forever once the app
        has stopped (quit during a load), and the process could not exit until this thread ends."""
        try:
            self.post_message(FromLoad(callback, *args))
        except RuntimeError:  # the app's loop is closed: nobody is left to show it
            pass

    def on_from_load(self, message: FromLoad) -> None:
        message.callback(*message.args)

    def _failed(self, gen: int, message: str) -> None:
        if gen == self.generation:
            self._cancel.set()
            self.loading_path = None
            if self._released_gen == gen:        # the old part was already dropped for this one
                self._released_gen = None
                self.model = self.scene = self.bbox = None
                self.query_one(View).strips = None
                self.query_one(TreeView).set_tree(None)
                self.update_tree_panel()
                self.show_details()
                self.query_one("#header", Static).update(self.header_text())
                self.query_one(View).refresh()
            self.say(message, error=True)

    def _ask_convert(self, gen: int, path: Path, count, message: str) -> None:
        """The loader wants a yes before converting a big assembly through SolidWorks (slow)."""
        if gen != self.generation:
            return
        self._cancel.set()
        self.loading_path = None
        self.confirm = (path, count)
        n = f"{count:,} components" if isinstance(count, int) else "many components"
        self.say(f"{path.name} has {n}. Convert it through SolidWorks? y/n")

    def answer_confirm(self, key: str, char: str | None) -> bool:
        """y / n (or Esc) while the convert question is up. Other keys keep working."""
        if self.confirm is None or not (char in ("y", "n", "Y", "N") or key == "escape"):
            return False
        path, _ = self.confirm
        self.confirm = None
        if char in ("y", "Y"):
            self.open_path(path, convert_big=True)
        else:
            self.say(f"{path.name}: not converted")
        return True

    def _loaded(self, gen: int, model, scene, bbox) -> None:
        if gen != self.generation:
            return  # a newer file was opened meanwhile, or the load was cancelled
        self._cancel.set()
        self.loading_path = self._released_gen = None
        self.model, self.scene, self.bbox = model, scene, bbox
        self.pivot, self.hidden, self.tree_picked = None, None, False
        self.query_one(TreeView).set_tree(getattr(model, "tree", None))
        self.update_tree_panel()
        self.show_details()
        self.current = model.path  # [ and ] browse the folder of the part on screen, not of a failed load
        c = self.camera
        c.pan_x, c.pan_y = 0.0, 0.0  # a new part starts fitted and centred; turn and style carry over
        self.user_zoom = 1.0
        warnings = list(getattr(model, "warnings", None) or [])
        self.message = "; ".join(warnings) if warnings else model.note   # warnings first, e.g. parts drawn as boxes
        self.error = False
        self.color_mode = self.default_mode()   # a picked mode carries over where it applies, else off
        self.query_one("#header", Static).update(self.header_text())
        self.refit()

    def header_text(self) -> Text:
        m = self.model
        if m is None:
            return Text("no file")
        name = Text(clean(m.path.name), Style(color=ACCENT, bold=True))
        if m.tris is None:
            return name + "    flat preview"
        size = "empty"
        if self.bbox is not None:
            d = self.bbox[1] - self.bbox[0]
            size = f"{d[0]:.1f} x {d[1]:.1f} x {d[2]:.1f} mm"
        return name + f"    {size}    {len(m.tris):,} tris"

    # ---- prompt ----------------------------------------------------------
    def on_input_changed(self, event: Input.Changed) -> None:
        listing = self.query_one(CommandList)
        v = event.value
        matches = [c for c in COMMANDS if c.startswith(v)] if v.startswith("/") and " " not in v else []
        if matches:
            w = max(map(len, matches)) + 3
            listing.update(Text("\n").join(Text.assemble((c.ljust(w), KEY), (COMMANDS[c], DESC)) for c in matches))
        elif v.startswith("/open ") and v[6:]:
            names = path_matches(v[6:].lstrip())[2]
            if len(names) > 1:  # ambiguous: show the candidates instead of guessing one
                more = f"   … {len(names) - 8} more" if len(names) > 8 else ""
                listing.update(Text("   ".join(clean(n) for n in names[:8]) + more, DESC))
                matches = names
        listing.display = bool(matches)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        self.query_one(View).focus()
        if text:
            self.run_command(text)

    def on_paste(self, event: events.Paste) -> None:
        # A paste that reached the app (not consumed by the prompt) opens the path.
        self.open_text(event.text)

    def run_command(self, text: str) -> None:
        if text == "/":
            return  # a lone slash is not a path to the filesystem root
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        if cmd not in (*COMMANDS, "/exit", "/q"):
            # Not a command: a pasted or typed path. "/word" alone is a typo'd command.
            if re.fullmatch(r"/\w*", text) and not Path(text).exists():
                self.say(f"unknown command {text}, try /help", error=True)
            else:
                self.open_text(text)
            return
        if cmd == "/open":
            if arg:
                self.open_text(arg)
            else:
                self.say("usage: /open <path>")
        elif cmd == "/view":
            if arg in VIEWS:
                self.set_view(arg)
            else:
                self.say("views: " + " ".join(VIEWS))
        elif cmd == "/style":
            if arg in render.STYLES:
                self.set_style(arg)
                self.say(f"style {arg}")
            else:
                self.say("styles: " + " ".join(render.STYLES))
        elif cmd == "/color":
            if arg:
                self.set_color(arg)
            else:
                self.say("colors: " + " ".join(COLOR_MODES) + " #rrggbb   (now " + self.color_label() + ")")
        elif cmd == "/info":
            info = self.info_text()
            self.open_panel(lambda w: Text("\n").join(
                [Text("INFO", HEAD)] + [Text(clean(p), DESC) for p in info.split("  |  ")]))
        elif cmd == "/help":
            self.open_panel(help_text)
        else:
            self.exit()

    def info_text(self) -> str:
        m = self.model
        if m is None:
            return "no file open"
        try:
            size = f"{m.path.stat().st_size / 1e6:.2f} MB"
        except OSError:
            size = "?"
        parts = [str(m.path), size]
        if m.tris is not None:
            drawn = getattr(self.scene, "n", len(m.tris))
            parts.append(f"{drawn:,} of {len(m.tris):,} tris drawn")
            if self.bbox is not None:
                lo, hi = self.bbox
                parts.append("bbox " + " .. ".join("(" + ", ".join(f"{v:.1f}" for v in p) + ")" for p in (lo, hi)))
        else:
            parts.append("flat preview")
        if m.note:
            parts.append(m.note)
        return "  |  ".join(parts)
