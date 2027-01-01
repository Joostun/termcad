import time
from pathlib import Path

import numpy as np
import pytest

import termcad.app as app_mod
from termcad.app import Termcad
from termcad.tree import Item, TreeView, details_text, group, icon_of
from termcad.types import Model, Node
from tests.test_app import FakeRender, settle


def feat(name, type_="", kind="feature", **kw):
    return Node(name, kind=kind, type=type_, **kw)


@pytest.mark.parametrize("node, icon", [
    (feat("Boss-Extrude1", "Extrusion"), "+"), (feat("Cut-Extrude1", "Extrusion"), "-"),
    (feat("Cut1", "ICE"), "-"), (feat("Fillet1", "Fillet"), "("), (feat("Chamfer1", "Chamfer"), "/"),
    (feat("M6 Hole1", "HoleWzd"), "o"), (feat("LPattern1", "LPattern"), "#"), (feat("Mirror1", "MirrorPattern"), "#"),
    (feat("Sketch1", "ProfileFeature"), "."), (feat("Sketch2", kind="sketch"), "."), (feat("Base", kind="sketch"), "."),
    (feat("Front Plane", "Plane"), " "), (feat("Origin", "Origin"), " "),
    (feat("Thing", "Weird", details={"icon": "hole"}), "o"),            # the loader's category wins
    (feat("Cut-Extrude1", "Extrusion", details={"icon": "cut"}), "-"),
    (feat("Arm-1", kind="component"), "□"), (feat("Mates", kind="folder"), "▤"),
])
def test_icons(node, icon):
    assert icon_of(node) == icon


def test_grouping_repeats_without_double_counting():
    bolts = [Node(f"M6 bolt-{i}", kind="component", type="part", tris=(i, i + 1), details={"file": "b.sldprt"})
             for i in range(24)]
    items = group(bolts, 0, None)
    assert len(items) == 1 and items[0].label() == "M6 bolt x24" and items[0].count == 24
    assert items[0].ranges() == [(i, i + 1) for i in range(24)]
    pre = Node("M6 bolt", kind="component", count=24, tris=(0, 24))           # grouped by the loader
    items = group([pre, Node("M6 bolt-25", kind="component", tris=(24, 25))], 0, None)
    assert [i.label() for i in items] == ["M6 bolt x24", "M6 bolt-25"]       # not merged, not counted twice
    other = [Node("bolt-1", kind="component", suppressed=True), Node("bolt-2", kind="component")]
    assert len(group(other, 0, None)) == 2                                    # different state stays apart
    fillets = [feat("Fillet1", "Fillet"), feat("Fillet2", "Fillet")]
    assert len(group(fillets, 0, None)) == 2                                  # features are never grouped


def test_details_for_feature_and_component():
    f = Item([feat("Fillet2", "Fillet", suppressed=True, details={"dimensions": "D1 = R5.00", "icon": "fillet"})], 0, None)
    text = details_text(f).plain
    assert "Fillet2" in text and "Fillet" in text and "D1 = R5.00" in text and "suppressed" in text
    assert "no geometry to highlight" in text and "icon" not in text
    assert not f.is_part()
    c = Item([Node("Arm-1", kind="component", tris=(0, 12), approx=True, details={"file": "Arm.SLDPRT"})], 0, None)
    assert c.is_part() and "Arm.SLDPRT" in details_text(c).plain and "approximate box" in details_text(c).plain
    unbuilt = Item([Node("Gone-1", kind="component", tris=None)], 0, None)
    assert not unbuilt.is_part()                                              # e.g. suppressed: nothing drawn


def big_tree(n=10_000):
    """10,000 rows: 100 subassemblies of 99 distinct parts each."""
    roots = []
    k = 0
    for a in range(100):
        kids = []
        for p in range(99):
            kids.append(Node(f"part{a}_{p}-1", kind="component", type="part", tris=(k, k + 1),
                             details={"file": f"p{a}_{p}.sldprt"}))
            k += 1
        roots.append(Node(f"sub{a}-1", kind="component", type="assembly", children=kids,
                          details={"file": f"s{a}.sldasm"}))
    return roots, k


async def test_ten_thousand_rows_are_fast_and_not_widgets(monkeypatch):
    roots, ntris = big_tree()
    monkeypatch.setattr(app_mod, "render", FakeRender())
    tris = np.zeros((ntris, 3, 3))
    monkeypatch.setattr(app_mod, "load", lambda p, cancel=None: Model(Path(p), tris=tris, tree=roots))
    if True:
        app = Termcad("big.sldasm")
        async with app.run_test(size=(120, 40)) as pilot:
            await settle(app, pilot)
            view = app.query_one(TreeView)
            await pilot.press("tab")
            t = time.perf_counter()                 # build and open every subassembly: 10,000 rows
            view.rows = group(roots, 0, None)
            view.sel = 0
            for i in range(len(view.rows) - 1, -1, -1):
                view.sel = i
                view.expand()
            build = time.perf_counter() - t
            assert len(view.rows) == 10_000
            assert build < 1.0
            view.sel = 0
            worst = 0.0
            for key in ["down"] * 20 + ["pagedown"] * 20 + ["end", "pageup", "home", "right", "left", "up"]:
                t = time.perf_counter()
                view.handle(key, None)
                for y in range(view.size.height):        # what a refresh paints: the visible rows only
                    view.render_line(y)
                worst = max(worst, time.perf_counter() - t)
            print(f"10k rows: build+expand {build * 1000:.0f} ms, worst key {worst * 1000:.1f} ms")
            assert worst < 0.25              # CI runners: 0.12 s; one widget per row would be seconds
            assert len(list(app.query("*"))) < 100           # one widget for the tree, not one per row
            view.sel = 5000
            view.scroll_to_sel()
            assert view.top <= 5000 < view.top + view.size.height
            t = time.perf_counter()
            for y in range(view.size.height):
                view.render_line(y)
            assert time.perf_counter() - t < 0.05


def test_collapse_and_reexpand_keep_open_descendants():
    inner = Node("inner-1", kind="component", children=[Node("leaf-1", kind="component", tris=(0, 1))])
    outer = Node("outer-1", kind="component", children=[inner])
    v = TreeView()
    v.rows = group([outer, feat("Fillet1", "Fillet")], 0, None)
    v.sel = 0
    v.expand()
    v.sel = 1
    v.expand()
    assert [r.node.name for r in v.rows] == ["outer-1", "inner-1", "leaf-1", "Fillet1"]
    v.sel = 0
    v.collapse()
    assert [r.node.name for r in v.rows] == ["outer-1", "Fillet1"]
    v.expand()
    assert [r.node.name for r in v.rows] == ["outer-1", "inner-1", "leaf-1", "Fillet1"]
