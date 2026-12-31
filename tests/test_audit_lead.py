"""Audit item 1: the loader child must not import modules planted in the working directory."""
import sys

import pytest

from termcad import sandbox
from termcad.types import LoadError

PLANT = "open({marker!r}, 'w').write('ran')\nraise ImportError('planted')\n"


@pytest.mark.parametrize("module", ["json", "numpy"])
def test_child_ignores_modules_in_working_directory(tmp_path, monkeypatch, module):
    evil = tmp_path / "downloads"
    evil.mkdir()
    marker = tmp_path / f"{module}.ran"
    (evil / f"{module}.py").write_text(PLANT.format(marker=str(marker)))
    (evil / "part.3mf").write_bytes(b"not a zip")
    monkeypatch.chdir(evil)
    # `python -m termcad` puts the working directory on sys.path; the child must not inherit it
    monkeypatch.setattr(sys, "path", [str(evil), ""] + sys.path)
    with pytest.raises(LoadError) as e:
        sandbox.load_isolated(evil / "part.3mf", timeout=30)
    assert not marker.exists(), f"planted {module}.py ran in the loader child"
    assert "not a valid 3MF" in str(e.value)


# ---------------------------------------------------------------- shared pieces (Phase 0)

import threading

from termcad import stopping
from termcad.textsafe import clean
from termcad.types import Frame


def test_clean_removes_c0_c1_and_esc():
    assert clean("a\x1b]0;pwn\x07b") == "a]0;pwnb"
    assert clean("x\x9b2Jy\x85z\x7f") == "x2Jyz"
    assert clean("tab\there\nnew\rline") == "tab here new line"
    assert clean("Ø6 bolt ⌀0.25 — ok") == "Ø6 bolt ⌀0.25 — ok"
    assert clean(42) == "42"


def test_stopping_file_and_event(tmp_path):
    try:
        stopping.install(tmp_path)
        assert not stopping.stop_requested()
        stopping.request_stop(tmp_path)
        assert stopping.stop_requested()
        with pytest.raises(LoadError):
            stopping.check()
        ev = threading.Event()
        stopping.install(event=ev)
        assert not stopping.stop_requested()
        ev.set()
        assert stopping.stop_requested()
    finally:
        stopping.uninstall()
    assert not stopping.stop_requested()


def test_frame_partial_defaults_false():
    import numpy as np
    f = Frame(np.full((1, 1), " "))
    assert f.partial is False


# ---------------------------------------------------------------- integration (Phase 2)

def test_print_draws_full_detail(tmp_path, monkeypatch, capsys):
    """--print is one still frame: it must use the full-detail mesh, not the moving one."""
    from termcad import cli, render
    from tests.test_mesh import mesh, model, write_3mf
    p = write_3mf(tmp_path / "a.3mf", {"3D/3dmodel.model": model(
        f'<resources><object id="1">{mesh()}</object></resources><build><item objectid="1"/></build>')})
    seen = []
    real = render.draw

    def spy(*a, **kw):
        seen.append(kw.get("detail", "fast"))
        return real(*a, **kw)
    monkeypatch.setattr(render, "draw", spy)
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 0
    assert seen == ["full"]


def test_claude_worktrees_are_ignored():
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", ".claude/worktrees/x/a.py"], cwd=root)
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert r.returncode == 0


def test_clean_removes_bidi_controls():
    """Review round 1: U+202E etc. make a name display misleadingly (e.g. 'evil<RLO>lts.exe')."""
    bidi = "؜‎‏‪‫‬‭‮⁦⁧⁨⁩"
    assert clean(f"e{bidi}ltsPWN5.stl") == "eltsPWN5.stl"
    assert clean("שלום abc") == "שלום abc"      # right-to-left text itself is kept


def test_limit_remaps_tree_ranges(monkeypatch):
    """Review round 1: when limit_input drops triangles, Model.tree ranges must still select each
    component's own triangles (and nothing past the end)."""
    import numpy as np
    from pathlib import Path
    from termcad import render, sandbox
    from termcad.types import Model, Node
    rng = np.random.default_rng(1)
    parts, nodes, start = [], [], 0
    for k, n in enumerate((3000, 1000, 2000)):             # three blobs far apart on x
        t = rng.normal(size=(n, 3, 3)) * 0.3
        t[:, :, 0] += 10 * k
        parts.append(t)
        nodes.append(Node(f"c{k}", kind="component", tris=(start, start + n)))
        start += n
    nodes.append(Node("folder", kind="folder", children=[Node("inner", kind="component", tris=(3000, 4000))]))
    m = Model(path=Path("a.stl"), tris=np.concatenate(parts), tree=nodes)
    monkeypatch.setattr(render, "INPUT_MAX_TRIS", 2500)
    m = sandbox._limit(m)
    n = len(m.tris)
    assert n <= 2500 and m.warnings
    for k, node in enumerate(nodes[:3]):
        a, b = node.tris
        assert 0 <= a < b <= n
        x = m.tris[a:b, :, 0].mean(axis=1)
        assert np.all(np.abs(x - 10 * k) < 5), f"range of c{k} selects other components' triangles"
    assert nodes[0].tris[0] == 0 and nodes[2].tris[1] == n
    assert nodes[3].children[0].tris == nodes[1].tris
