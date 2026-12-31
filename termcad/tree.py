"""The left panel: the SolidWorks feature / component tree (Model.tree), virtualised.

Only expanded nodes are flattened into `rows` (one Item per visible line) and only the lines on screen
are rendered, so a tree of 10,000 items scrolls, expands and moves the selection as fast as a small one:
no widget per row, nothing proportional to the tree's size per key except the rows an expand inserts or
a collapse removes.

Rows: indent, expander (▸ collapsed / ▾ open), an icon, the name. Icons: + extrude, - cut, ( fillet,
/ chamfer, o hole, # pattern or mirror, . sketch, □ component, ▤ folder, blank for anything else
(planes, origin). Repeats are grouped as "M6 bolt x24" (the loader's Node.count, plus identical sibling
components the loader left apart, e.g. "bolt-1", "bolt-2" -> "bolt x2", never a loader-grouped row). Suppressed and hidden rows are
dim; hidden ones say so on the right; "~" marks a component drawn as an approximate box.
"""
from __future__ import annotations

import re

from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events
from textual.containers import Vertical
from textual.strip import Strip
from textual.widget import Widget
from textual.widgets import Static

from termcad.textsafe import clean
from termcad.types import Node

ACCENT = "#d97757"
PANEL_W = 30            # columns, border included
ICONS = {"extrude": "+", "cut": "-", "fillet": "(", "chamfer": "/", "hole": "o", "pattern": "#",
         "sketch": ".", "other": " "}
COMPONENT_ICON, FOLDER_ICON = "□", "▤"
# Fallback when the loader gives no Node.details["icon"]: first match in "type name", in this order
# (cut before extrude: SolidWorks calls a cut-extrude an "Extrusion" too).
_GUESS = [("cut", "cut"), ("fillet", "fillet"), ("chamfer", "chamfer"), ("hole", "hole"),
          ("pattern", "pattern"), ("mirror", "pattern"), ("profilefeature", "sketch"), ("sketch", "sketch"),
          ("extru", "extrude"), ("boss", "extrude"), ("base", "extrude"), ("revolv", "extrude"),
          ("sweep", "extrude"), ("loft", "extrude")]
MAX_INDENT = 8          # depth beyond this is not indented further, so deep trees keep their names
DIM = Style(dim=True)
NAME = Style()
SEL_FOCUS = Style(color="black", bgcolor=ACCENT, bold=True)
SEL_BLUR = Style(bgcolor="grey27")


def icon_of(node: Node) -> str:
    if node.kind == "component":
        return COMPONENT_ICON
    if node.kind == "folder":
        return FOLDER_ICON
    cat = node.details.get("icon") if isinstance(node.details, dict) else None
    if cat in ICONS:
        return ICONS[cat]
    if node.kind == "sketch":
        return ICONS["sketch"]
    text = f"{node.type} {node.name}".lower()
    return next((ICONS[c] for word, c in _GUESS if word in text), ICONS["other"])


def node_ranges(node: Node) -> list[tuple[int, int]]:
    """Triangle ranges drawn for a node: its own, else its descendants'."""
    if node.tris is not None:
        return [tuple(node.tris)]
    out: list[tuple[int, int]] = []
    for c in node.children:
        out += node_ranges(c)
    return out


class Item:
    """One row: a node, or several identical sibling components grouped into one."""

    __slots__ = ("node", "members", "depth", "parent", "kids", "expanded", "hidden")

    def __init__(self, members: list[Node], depth: int, parent: Item | None) -> None:
        self.node = members[0]
        self.members = members
        self.depth = depth
        self.parent = parent
        self.kids: list[Item] | None = None   # built on first expand
        self.expanded = False
        self.hidden = False                   # hidden by the user (h)

    @property
    def count(self) -> int:
        return sum(max(int(m.count), 1) for m in self.members)

    @property
    def has_kids(self) -> bool:
        return bool(self.node.children)

    def children(self) -> list[Item]:
        if self.kids is None:
            self.kids = group(self.node.children, self.depth + 1, self)
        return self.kids

    def label(self) -> str:
        name = self.node.name if len(self.members) == 1 else base_name(self.node.name)
        name = clean(name)  # names come from the file: no escape sequences on screen
        return f"{name} x{self.count}" if self.count > 1 else name

    def ranges(self) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for m in self.members:
            out += node_ranges(m)
        return out

    def is_part(self) -> bool:
        """A component (or folder of them) with triangles: selecting it highlights them."""
        return self.node.kind in ("component", "folder") and bool(self.ranges())

    def dim_hidden(self) -> bool:
        """Hidden here or by an ancestor, by the user or in the file."""
        it = self
        while it is not None:
            if it.hidden or it.node.hidden:
                return True
            it = it.parent
        return False

    def suppressed(self) -> bool:
        it = self
        while it is not None:
            if it.node.suppressed:
                return True
            it = it.parent
        return False


def base_name(name: str) -> str:
    return re.sub(r"-\d+$", "", name)


def _signature(n: Node) -> tuple:
    return (n.name, n.kind, n.type, n.suppressed, n.hidden, n.count, tuple(_signature(c) for c in n.children))


PER_COPY = ("position mm", "rotation")   # details that differ between copies placed apart


def _shared_details(n: Node) -> tuple:
    """Details that must match for copies to share a row: everything shown except where each copy is
    placed (file, configuration, bounding box, geometry, ...); one row shows only the first copy's."""
    d = n.details if isinstance(n.details, dict) else {}
    return tuple(sorted((str(k), str(v)) for k, v in d.items() if k not in PER_COPY))


def group(nodes: list[Node], depth: int, parent: Item | None) -> list[Item]:
    """Items for sibling nodes; components equal but for their "-N" instance suffix (same file,
    configuration and other details, state and children) become one row. Nodes the loader grouped already (count > 1) are left as they are, so
    no copy is counted twice and a copy the loader kept apart (e.g. other suppressions) stays apart."""
    out: list[Item] = []
    groups: dict[tuple, list[Node]] = {}
    for n in nodes:
        if n.kind != "component" or n.count > 1:
            out.append(Item([n], depth, parent))
            continue
        key = (base_name(n.name), n.type, n.approx, n.suppressed, n.hidden, _shared_details(n),
               tuple(_signature(c) for c in n.children))
        if key in groups:
            groups[key].append(n)
        else:
            groups[key] = [n]
            out.append(Item(groups[key], depth, parent))   # members list shared: later copies join it
    return out


MAX_COPIES = 20         # copy names listed in the details; the rest are counted
MAX_NAME = 120          # characters of a name shown in the details
MAX_VALUE = 600         # characters of a detail value (keys count as names)
MAX_DETAILS = 40        # detail entries shown


def short(text: str, limit: int = MAX_NAME) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def details_text(item: Item) -> Text:
    """What the details area shows for the selected row (bounded: a file can hold thousands of copies
    with long names)."""
    n = item.node
    t = Text(short(item.label()), Style(bold=True, color=ACCENT))
    lines = [t]
    kind = n.kind if not n.type else f"{n.kind}  {n.type}"
    lines.append(Text(clean(kind), DIM))
    flags = [w for w, on in (("suppressed", item.suppressed()), ("hidden", item.dim_hidden()),
                             ("approximate box", n.approx)) if on]
    if flags:
        lines.append(Text(", ".join(flags), Style(color=ACCENT)))
    if len(item.members) > 1:
        names = ", ".join(short(clean(m.name)) for m in item.members[:MAX_COPIES])
        more = len(item.members) - MAX_COPIES
        if more > 0:
            names += f" and {more:,} more"
        lines.append(Text.assemble(("copies ", DIM), names))
    shown = [(k, v) for k, v in (n.details or {}).items() if k not in ("icon", "suppressed", "hidden")]
    for k, v in shown[:MAX_DETAILS]:
        lines.append(Text.assemble((f"{short(clean(k))} ", DIM), short(clean(v), MAX_VALUE)))
    if len(shown) > MAX_DETAILS:
        lines.append(Text(f"and {len(shown) - MAX_DETAILS:,} more details", DIM))
    if not item.is_part():
        lines.append(Text("details only: no geometry to highlight", DIM))
    return Text("\n").join(lines)


class TreeView(Widget, can_focus=True):
    """The rows of the tree; draws only the lines on screen."""

    DEFAULT_CSS = "TreeView { height: 1fr; }"

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[Item] = []
        self.sel = 0
        self.top = 0

    # ---- content ---------------------------------------------------------
    def set_tree(self, nodes: list[Node] | None) -> None:
        self.rows = group(list(nodes or []), 0, None)
        self.sel = self.top = 0
        self.refresh()

    @property
    def item(self) -> Item | None:
        return self.rows[self.sel] if 0 <= self.sel < len(self.rows) else None

    def page(self) -> int:
        return max(self.size.height - 1, 1)

    def select(self, i: int) -> None:
        if not self.rows:
            return
        i = max(0, min(i, len(self.rows) - 1))
        if i == self.sel:
            return
        self.sel = i
        self.scroll_to_sel()
        self.refresh()
        self.app.tree_selected()

    def scroll_to_sel(self) -> None:
        h = max(self.size.height, 1)
        if self.sel < self.top:
            self.top = self.sel
        elif self.sel >= self.top + h:
            self.top = self.sel - h + 1
        self.top = max(0, min(self.top, max(len(self.rows) - h, 0)))

    def expand(self) -> None:
        """Open the selected row, or step to its first child if it is open already."""
        it = self.item
        if it is None or not it.has_kids:
            return
        if it.expanded:
            self.select(self.sel + 1)
            return
        it.expanded = True
        self.rows[self.sel + 1:self.sel + 1] = self._visible(it)
        self.refresh()

    def _visible(self, it: Item) -> list[Item]:
        """The rows under an open item (open descendants stay open)."""
        out: list[Item] = []
        stack = list(reversed(it.children()))
        while stack:
            k = stack.pop()
            out.append(k)
            if k.expanded:
                stack += reversed(k.children())
        return out

    def collapse(self) -> None:
        """Close the selected row, or step to its parent if it is closed."""
        it = self.item
        if it is None:
            return
        if it.expanded:
            it.expanded = False
            end = self.sel + 1
            while end < len(self.rows) and self.rows[end].depth > it.depth:
                end += 1
            del self.rows[self.sel + 1:end]
            self.scroll_to_sel()
            self.refresh()
        elif it.parent is not None:
            i = self.sel - 1
            while i >= 0 and self.rows[i] is not it.parent:
                i -= 1
            self.select(i)

    def hidden_items(self) -> list[Item]:
        """Every built item the user hid (only built items can have been hidden)."""
        out: list[Item] = []
        stack = list(self.rows_roots())
        while stack:
            it = stack.pop()
            if it.hidden:
                out.append(it)
            if it.kids:
                stack += it.kids
        return out

    def rows_roots(self) -> list[Item]:
        return [r for r in self.rows if r.depth == 0]

    # ---- drawing ---------------------------------------------------------
    def render_line(self, y: int) -> Strip:
        w = self.size.width
        i = self.top + y
        if not self.rows:
            if y == 0:
                return Strip([Segment(" no tree".ljust(w)[:w], DIM)], w)
            return Strip.blank(w)
        if i >= len(self.rows):
            return Strip.blank(w)
        return self.row_strip(self.rows[i], w, i == self.sel)

    def row_strip(self, it: Item, w: int, selected: bool) -> Strip:
        hidden, dim = it.dim_hidden(), it.suppressed()
        base = DIM if (hidden or dim) else NAME
        mark = ("▾" if it.expanded else "▸") if it.has_kids else " "
        prefix = " " + "  " * min(it.depth, MAX_INDENT) + mark + " " + icon_of(it.node) + " "
        tag = " hidden " if hidden else ""
        approx = "~" if it.node.approx else ""
        room = max(w - len(prefix) - len(tag) - len(approx), 0)
        name = it.label()
        if len(name) > room:
            name = name[:max(room - 1, 0)] + "…" if room > 0 else ""
        pad = " " * max(w - len(prefix) - len(name) - len(approx) - len(tag), 0)
        segs = [(prefix, base), (name, base), (approx, DIM), (pad, NAME), (tag, Style(dim=True, italic=True))]
        if selected:
            sel = SEL_FOCUS if self.has_focus else SEL_BLUR
            segs = [(s, st + sel) for s, st in segs]
        return Strip([Segment(s, st) for s, st in segs if s], w).crop_extend(0, w, None)

    def on_resize(self, event: events.Resize) -> None:
        self.scroll_to_sel()

    def on_focus(self, event: events.Focus) -> None:
        self.refresh()
        self.app.tree_focus_changed()

    def on_blur(self, event: events.Blur) -> None:
        self.refresh()
        self.app.tree_focus_changed()

    # ---- input -----------------------------------------------------------
    def on_key(self, event: events.Key) -> None:
        focused = self.screen.focused
        if focused is not self:                     # keys queued behind "/" belong to the prompt
            focused.post_message(events.Key(event.key, event.character))
            event.stop()
            event.prevent_default()
            return
        if self.handle(event.key, event.character):
            event.stop()
            event.prevent_default()

    def handle(self, key: str, char: str | None) -> bool:
        app = self.app
        if app.answer_confirm(key, char):
            return True
        base = key.rpartition("+")[2]
        if base in ("up", "down", "left", "right"):  # arrows move in the tree; they never turn the part
            if key == "up":
                self.select(self.sel - 1)
            elif key == "down":
                self.select(self.sel + 1)
            elif key == "right":
                self.expand()
            elif key == "left":
                self.collapse()
            return True
        if key == "pageup":
            self.select(self.sel - self.page())
        elif key == "pagedown":
            self.select(self.sel + self.page())
        elif key == "home":
            self.select(0)
        elif key == "end":
            self.select(len(self.rows) - 1)
        elif key == "enter":
            app.zoom_to_selected()
        elif key == "space":
            (self.collapse if self.item is not None and self.item.expanded else self.expand)()
        elif char == "h":
            app.toggle_hidden()
        elif key == "tab":
            app.focus_view()
        elif key == "escape":
            app.cancel_load()
            app.focus_view()
        else:
            return app.handle_view_key(key, char)
        return True

    def on_click(self, event: events.Click) -> None:
        i = self.top + event.y
        if 0 <= i < len(self.rows):
            it = self.rows[i]
            self.select(i)
            mark_x = 1 + 2 * min(it.depth, MAX_INDENT)
            if it.has_kids and event.x == mark_x:
                (self.collapse if it.expanded else self.expand)()
            self.app.tree_selected()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()
        self.top = max(self.top - 3, 0)
        self.refresh()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()
        self.top = max(0, min(self.top + 3, len(self.rows) - self.size.height))
        self.refresh()


class Details(Static):
    DEFAULT_CSS = f"""
    Details {{ height: auto; max-height: 45%; border-top: solid {ACCENT} 40%; padding: 0 1; }}
    """


class TreePanel(Vertical):
    """About 30 columns on the left: the tree, and the selected row's details under it."""

    DEFAULT_CSS = f"""
    TreePanel {{ width: {PANEL_W}; height: 1fr; border-right: solid $foreground 30%; display: none; }}
    """

    def compose(self):
        yield TreeView()
        yield Details("")
