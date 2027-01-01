"""Audit lane A (loading): 3a --print through the sandbox, 5 clean CLI text, 8a polite stop on cancel/timeout."""
import inspect
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from termcad import cli, sandbox
from termcad.types import LoadError
from tests.sandbox_targets_A import EVIL
from tests.test_mesh import TRI, mesh, model, write_3mf

T = "tests.sandbox_targets_A:"
ROOT = Path(__file__).resolve().parent.parent
CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")   # anything but newline


def small_3mf(p):
    body = f'<resources><object id="1">{mesh()}</object></resources><build><item objectid="1"/></build>'
    return write_3mf(p, {"3D/3dmodel.model": model(body)})


def wait_for(cond, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def child_pid(p, timeout=15):
    f = Path(str(p) + ".pid")
    assert wait_for(lambda: f.exists() and f.read_text(), timeout), "loader child never started"
    return int(f.read_text())


@pytest.fixture
def polite(monkeypatch):
    """The polite stop is for SolidWorks, which only runs on Windows; force it here."""
    monkeypatch.setattr(sandbox, "POLITE_STOP", True)


@pytest.fixture
def tmpd(tmp_path, monkeypatch):
    d = tmp_path / "tmp"
    d.mkdir()
    monkeypatch.setattr(sandbox.tempfile, "tempdir", str(d))
    return d


def no_folders(d):
    return not list(d.glob("termcad-load-*"))


def cancel_when_started(p, ev, box):
    def run():
        box["pid"] = child_pid(p)
        box["set"] = time.monotonic()
        ev.set()
    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------- 3a

def test_print_loads_through_the_sandbox(tmp_path, capsys):
    p = small_3mf(tmp_path / "a.3mf")
    sandbox.last_stats.clear()
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 0
    assert capsys.readouterr().out.strip()
    assert sandbox.last_stats.get("outcome") == "ok"      # parsed in the watched child, not in-process


def test_print_passes_cancel_free_call(tmp_path, capsys, monkeypatch):
    seen = []
    real = sandbox.load
    monkeypatch.setattr(sandbox, "load", lambda path, **kw: seen.append(Path(path)) or real(path, **kw))
    p = small_3mf(tmp_path / "a.3mf")
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 0
    assert seen == [p]


# ---------------------------------------------------------------- 5

def assert_clean(*texts):
    for t in texts:
        assert not CONTROL.search(t), repr(t)


# Windows refuses file names with control characters (1-31): there, files that must exist get plain
# names (their contents still carry the escapes) and names are tested on paths that don't exist.
NAMES_OK = sys.platform != "win32"


def evil_name(stem, suffix):
    return f"{stem}{EVIL if NAMES_OK else ''}{suffix}"


@pytest.mark.parametrize("exists", [False, pytest.param(True, marks=pytest.mark.skipif(
    not NAMES_OK, reason="Windows refuses control characters in file names"))])
def test_print_cleans_file_name_in_errors(tmp_path, capsys, exists):
    p = tmp_path / f"bad{EVIL}.stl"
    if exists:
        p.write_bytes(b"not an stl at all")
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 1
    out, err = capsys.readouterr()
    assert "pwn" in err and "evil" in err
    assert_clean(out, err)


def test_print_cleans_note_and_loader_errors(tmp_path, capsys, monkeypatch):
    real = sandbox.load
    target = {"t": T + "evil_model"}
    monkeypatch.setattr(sandbox, "load", lambda path, **kw: real(path, _target=target["t"], **kw))
    p = small_3mf(tmp_path / evil_name("a", ".3mf"))
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 0
    out, err = capsys.readouterr()
    assert "note" in err and "pwn" in err
    assert_clean(out, err)
    target["t"] = T + "evil_error"
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 1
    out, err = capsys.readouterr()
    assert "bad data" in err
    assert_clean(out, err)


def test_print_cleans_unexpected_errors(tmp_path, capsys, monkeypatch):
    def boom(path, **kw):
        raise ValueError(f"weird {EVIL}")
    monkeypatch.setattr(sandbox, "load", boom)
    p = small_3mf(tmp_path / evil_name("a", ".3mf"))
    assert cli.main([str(p), "--print"]) == 1
    out, err = capsys.readouterr()
    assert "ValueError" in err and "weird" in err
    assert_clean(out, err)


def test_export_cleans_names_and_warnings(tmp_path, capsys, monkeypatch):
    real = sandbox.load_isolated
    monkeypatch.setattr(sandbox, "load_isolated",
                        lambda path, **kw: real(path, **{**kw, "_target": T + "evil_export"}))
    src = tmp_path / evil_name("p", ".sldprt")
    src.write_bytes(b"junk")
    assert cli.main(["export", str(src)]) == 0
    out, err = capsys.readouterr()
    assert "Wrote" in out and "warn" in err
    assert_clean(out, err)
    for args, quoted in ((["export", str(src)], NAMES_OK),                         # exists
                         (["export", str(tmp_path / f"m{EVIL}.sldprt")], True),    # no such file
                         (["export", str(tmp_path / f"m{EVIL}.stl")], True)):      # wrong kind
        assert cli.main(args) == 1
        out, err = capsys.readouterr()
        assert ("pwn" in err) == quoted
        assert_clean(out, err)


# ---------------------------------------------------------------- 8a

def test_default_grace_periods():
    assert sandbox.STOP_GRACE == 10.0 and sandbox.CHILD_STOP_GRACE == 30.0
    sig = inspect.signature(sandbox.load_isolated).parameters
    assert sig["stop_grace"].default == 10.0 and sig["child_grace"].default == 30.0


def test_cancel_returns_at_once_polite_child_cleans_up(tmp_path, tmpd, polite):
    p = tmp_path / "x.sldprt"
    ev, box = threading.Event(), {}
    cancel_when_started(p, ev, box)
    with pytest.raises(LoadError, match=r"^Load cancelled\.$"):
        sandbox.load_isolated(p, cancel=ev, _target=T + "polite", stop_grace=5)
    assert time.monotonic() - box["set"] < 0.5                 # not after the grace period
    assert wait_for(lambda: Path(str(p) + ".cleaned").exists(), 5)
    assert wait_for(lambda: not alive(box["pid"]), 5)
    assert wait_for(lambda: no_folders(tmpd), 5)


def test_cancel_stubborn_child_killed_after_grace(tmp_path, tmpd, polite):
    p = tmp_path / "x.sldasm"
    ev, box = threading.Event(), {}
    cancel_when_started(p, ev, box)
    with pytest.raises(LoadError, match=r"^Load cancelled\.$"):
        sandbox.load_isolated(p, cancel=ev, _target=T + "stubborn", stop_grace=1.5)
    assert time.monotonic() - box["set"] < 0.5
    time.sleep(0.5)
    assert alive(box["pid"])                                   # asked, given time
    folders = list(tmpd.glob("termcad-load-*"))
    assert len(folders) == 1 and (folders[0] / "stop").exists()
    assert wait_for(lambda: not alive(box["pid"]), 5)          # then killed
    assert time.monotonic() - box["set"] > 1.4
    assert wait_for(lambda: no_folders(tmpd), 5)


def test_cancel_non_solidworks_killed_at_once(tmp_path, tmpd):
    p = tmp_path / "x.3mf"
    ev, box = threading.Event(), {}
    cancel_when_started(p, ev, box)
    with pytest.raises(LoadError, match=r"^Load cancelled\.$"):
        sandbox.load_isolated(p, cancel=ev, _target=T + "stubborn", stop_grace=5)
    assert time.monotonic() - box["set"] < 0.5
    assert not alive(box["pid"])
    assert no_folders(tmpd)


def test_timeout_polite_child_cleans_up_before_error(tmp_path, tmpd, polite):
    p = tmp_path / "x.sldprt"
    t = time.monotonic()
    with pytest.raises(LoadError, match=r"took longer than 1 s"):
        sandbox.load_isolated(p, timeout=1.0, _target=T + "polite", stop_grace=5)
    assert time.monotonic() - t < 4
    assert Path(str(p) + ".cleaned").exists()
    assert sandbox.last_stats["outcome"] == "timeout"
    assert no_folders(tmpd)


def test_timeout_stubborn_child_killed_after_grace(tmp_path, tmpd, polite):
    p = tmp_path / "x.sldprt"
    t = time.monotonic()
    with pytest.raises(LoadError, match=r"took longer than 1 s"):
        sandbox.load_isolated(p, timeout=1.0, _target=T + "stubborn", stop_grace=1.0)
    dt = time.monotonic() - t
    assert 1.9 < dt < 6
    assert not alive(child_pid(p))
    assert no_folders(tmpd)


def test_timeout_non_solidworks_killed_at_once(tmp_path, tmpd):
    p = tmp_path / "x.3mf"
    t = time.monotonic()
    with pytest.raises(LoadError, match=r"took longer than 1 s"):
        sandbox.load_isolated(p, timeout=1.0, _target=T + "stubborn", stop_grace=5)
    assert time.monotonic() - t < 2.5
    assert not alive(child_pid(p))


def test_child_exits_on_its_own_after_stop(tmp_path, tmpd, polite):
    """The parent waits long, the child's own watchdog ends it child_grace after the stop request."""
    p = tmp_path / "x.sldprt"
    ev, box = threading.Event(), {}
    cancel_when_started(p, ev, box)
    with pytest.raises(LoadError, match=r"^Load cancelled\.$"):
        sandbox.load_isolated(p, cancel=ev, _target=T + "stubborn", stop_grace=60, child_grace=1.0)
    assert wait_for(lambda: not alive(box["pid"]), 6)
    assert time.monotonic() - box["set"] > 0.9
    assert wait_for(lambda: no_folders(tmpd), 5)


PARENT = """
import os, sys, threading, tempfile, time
from pathlib import Path
from termcad import sandbox
tempfile.tempdir = sys.argv[2]
p = Path(sys.argv[1])
threading.Thread(target=lambda: sandbox.load_isolated(p, _target=sys.argv[3], child_grace=1.0),
                 daemon=True).start()
f = Path(str(p) + ".pid")
while not (f.exists() and f.read_text()):
    time.sleep(0.02)
os._exit(0)
"""


@pytest.mark.parametrize("target", ["polite", "stubborn"])
def test_child_exits_when_parent_dies(tmp_path, tmpd, target):
    p = tmp_path / "x.sldprt"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", PARENT, str(p), str(tmpd), T + target], cwd=ROOT, env=env,
                   timeout=30, check=True)
    pid = child_pid(p)
    assert wait_for(lambda: not alive(pid), 8), "orphaned loader child kept running"
    if target == "polite":
        assert Path(str(p) + ".cleaned").exists()             # treated as a stop request: it cleaned up
    assert wait_for(lambda: no_folders(tmpd), 5)              # and removed its own load folder


QUITTER = """
import sys, threading, tempfile, time
from pathlib import Path
from termcad import sandbox
from termcad.types import LoadError
tempfile.tempdir = sys.argv[2]
sandbox.POLITE_STOP = True
p = Path(sys.argv[1])
ev = threading.Event()
def go():
    f = Path(str(p) + ".pid")
    while not (f.exists() and f.read_text()):
        time.sleep(0.02)
    ev.set()
threading.Thread(target=go, daemon=True).start()
try:
    sandbox.load_isolated(p, cancel=ev, _target=sys.argv[3], child_grace=1.0)
except LoadError as e:
    print(e)
"""


@pytest.mark.parametrize("target", ["polite", "stubborn"])
def test_quitting_after_cancel_does_not_wait(tmp_path, tmpd, target):
    """Cancel, then exit normally: the process ends at once (default 10 s grace not awaited), the child
    stops by itself (its watchdog, child_grace) and its load folder is still removed."""
    p = tmp_path / "x.sldprt"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    t = time.monotonic()
    r = subprocess.run([sys.executable, "-c", QUITTER, str(p), str(tmpd), T + target], cwd=ROOT, env=env,
                       timeout=30, check=True, capture_output=True, text=True)
    pid = child_pid(p)
    assert r.stdout.strip() == "Load cancelled."
    assert time.monotonic() - t < 8                            # not stop_grace (10 s) on top of start-up
    assert wait_for(lambda: not alive(pid), 8)
    assert wait_for(lambda: no_folders(tmpd), 5)


# ---------------------------------------------------------------- review round 1: input limit (finding 1)

def test_child_applies_render_limit_input(tmp_path):
    m = sandbox.load_isolated(tmp_path / "x.3mf", _target=T + "limited")
    assert m.tris.shape == (100, 3, 3) and m.colors.shape == (100, 3)
    assert m.warnings == ["w0", "kept 100 of 5,000 triangles"]


@pytest.mark.parametrize("target,match", [
    ("unlimited", r"5,000 triangles"),
    ("bad_dtype", r"triangles"),
    ("bad_shape", r"triangles"),
    ("bad_colors", r"colours"),
    ("colors_only", r"colours"),
    ("huge_image", r"preview"),
])
def test_parent_refuses_oversized_or_odd_arrays_before_loading(tmp_path, tmpd, monkeypatch, target, match):
    from termcad import render
    monkeypatch.setattr(render, "INPUT_MAX_TRIS", 1000, raising=False)
    monkeypatch.setattr(sandbox, "IMAGE_MAX_PIXELS", 1_000_000)
    loaded = []
    real = np.load
    monkeypatch.setattr(sandbox.np, "load", lambda *a, **k: loaded.append(a) or real(*a, **k))
    with pytest.raises(LoadError, match=match):
        sandbox.load_isolated(tmp_path / "x.3mf", _target=T + target)
    assert not [a for a in loaded if str(a[0]).endswith(("tris.npy", "image.npy"))]
    assert no_folders(tmpd)


def test_parent_accepts_arrays_within_limits(tmp_path, monkeypatch):
    from termcad import render
    monkeypatch.setattr(render, "INPUT_MAX_TRIS", 5000, raising=False)
    assert sandbox.load_isolated(tmp_path / "x.3mf", _target=T + "unlimited").tris.shape == (5000, 3, 3)
    assert sandbox.load_isolated(tmp_path / "x.3mf", _target=T + "fine_image").image.shape == (30, 40)


def test_parent_refuses_oversized_result_pickle(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "RESULT_MAX_BYTES", 100)
    with pytest.raises(LoadError, match="too large"):
        sandbox.load_isolated(tmp_path / "x.3mf", _target=T + "evil_model")


def test_small_stl_in_process_is_limited_too(tmp_path, monkeypatch):
    from termcad import render
    from tests.test_mesh import write_binary_stl
    p = write_binary_stl(tmp_path / "s.stl", np.tile(TRI, (50, 1, 1)))
    monkeypatch.setattr(render, "limit_input_src",
                        lambda t, c: (t[:10], None if c is None else c[:10], "kept 10", np.arange(10)),
                        raising=False)
    m = sandbox.load(p)
    assert len(m.tris) == 10 and m.warnings[-1] == "kept 10"


# ---------------------------------------------------------------- review round 1: findings 2 and 5

def test_polite_stop_only_on_windows():
    assert sandbox.POLITE_STOP == (sys.platform == "win32")


def test_cancel_solidworks_killed_at_once_without_solidworks(tmp_path, tmpd, monkeypatch):
    monkeypatch.setattr(sandbox, "POLITE_STOP", False)
    p = tmp_path / "x.sldprt"
    ev, box = threading.Event(), {}
    cancel_when_started(p, ev, box)
    with pytest.raises(LoadError, match=r"^Load cancelled\.$"):
        sandbox.load_isolated(p, cancel=ev, _target=T + "polite")
    assert not alive(box["pid"]) and no_folders(tmpd)
    assert not Path(str(p) + ".cleaned").exists()


def test_orphaned_child_enforces_memory_limit_itself(tmp_path, tmpd):
    p = tmp_path / "x.sldprt"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    script = PARENT.replace("child_grace=1.0", "child_grace=20.0, mem_limit=250 << 20")
    subprocess.run([sys.executable, "-c", script, str(p), str(tmpd), T + "hog_after_stop"], cwd=ROOT, env=env,
                   timeout=30, check=True)
    pid = child_pid(p)
    assert wait_for(lambda: not alive(pid), 10), "orphaned child ran past its memory limit"
    assert not Path(str(p) + ".reached").exists()
    assert wait_for(lambda: no_folders(tmpd), 5)


def interrupt_when_started(p, box):
    import _thread

    def run():
        box["pid"] = child_pid(p)
        _thread.interrupt_main()
    threading.Thread(target=run, daemon=True).start()


def test_ctrl_c_takes_the_polite_path(tmp_path, tmpd, polite):
    p = tmp_path / "x.sldasm"
    box = {}
    interrupt_when_started(p, box)
    with pytest.raises(KeyboardInterrupt):
        sandbox.load_isolated(p, _target=T + "polite", stop_grace=5)
    assert wait_for(lambda: Path(str(p) + ".cleaned").exists(), 5)
    assert wait_for(lambda: not alive(box["pid"]), 5)
    assert wait_for(lambda: no_folders(tmpd), 5)


def test_ctrl_c_kills_at_once_when_not_polite(tmp_path, tmpd, monkeypatch):
    monkeypatch.setattr(sandbox, "POLITE_STOP", False)
    p = tmp_path / "x.sldasm"
    box = {}
    interrupt_when_started(p, box)
    with pytest.raises(KeyboardInterrupt):
        sandbox.load_isolated(p, _target=T + "polite")
    assert not alive(box["pid"]) and no_folders(tmpd)


# ---------------------------------------------------------------- review round 1: finding 3

def test_print_shows_warnings_cleaned(tmp_path, capsys, monkeypatch):
    real = sandbox.load
    monkeypatch.setattr(sandbox, "load", lambda path, **kw: real(path, _target=T + "evil_model", **kw))
    p = small_3mf(tmp_path / "a.3mf")
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 0
    out, err = capsys.readouterr()
    assert "warning: warn" in err and "pwn" in err
    assert_clean(out, err)


# ---------------------------------------------------------------- review round 2: result size (finding 1)

def count_rows(nodes):
    n, stack = 0, list(nodes)
    while stack:
        x = stack.pop()
        n += 1
        stack.extend(x.children)
    return n


def test_tree_cut_to_cap_depth_first(tmp_path):
    m = sandbox.load_isolated(tmp_path / "x.3mf", _target=T + "big_tree")
    assert sandbox.MAX_TREE_ROWS == 50_000
    assert count_rows(m.tree) == 50_000
    assert len(m.tree) == 50 and all(len(r.children) == 1000 for r in m.tree[:49])
    assert len(m.tree[49].children) == 50_000 - 49 * 1001 - 1 and m.tree[49].children[-1].name == "c49.949"
    assert m.warnings[0] == "Tree cut to 50,000 of 300,300 rows."


def test_long_text_and_many_warnings_capped(tmp_path):
    m = sandbox.load_isolated(tmp_path / "x.3mf", _target=T + "long_text")
    cap = sandbox.MAX_TEXT
    assert cap == 4000 and len(m.note) <= cap
    node = m.tree[0]
    assert len(node.name) <= cap and len(node.type) <= cap
    assert len(node.details) <= sandbox.MAX_DETAILS and node.details["ok"] == "short"
    assert all(len(k) <= cap and len(v) <= cap for k, v in node.details.items())
    assert len(m.warnings) == sandbox.MAX_WARNINGS == 100
    assert all(len(w) <= cap for w in m.warnings) and "more warnings" in m.warnings[-1]


def test_tree_text_budget(monkeypatch):
    from termcad.types import Model, Node
    monkeypatch.setattr(sandbox, "TREE_TEXT_BUDGET", 100)
    m = Model("x", tree=[Node("a" * 60, children=[Node("b" * 60), Node("c" * 60)])])
    sandbox._limit(m)
    names = [m.tree[0].name, m.tree[0].children[0].name, m.tree[0].children[1].name]
    assert sum(map(len, names)) <= 100 + 2 and names[0] == "a" * 60


def test_result_cap_is_16_mb():
    assert sandbox.RESULT_MAX_BYTES == 16 << 20


def test_tree_budget_also_bounds_details(monkeypatch):
    from termcad.types import Model, Node
    monkeypatch.setattr(sandbox, "TREE_TEXT_BUDGET", 1000)
    m = Model("x", tree=[Node(f"n{i}", details={f"k{j}": j for j in range(200)}) for i in range(100)])
    sandbox._limit(m)
    assert sum(len(n.details) for n in m.tree) <= 1000 // 8 + 1


# ---------------------------------------------------------------- review round 2: Ctrl+C in the CLI (finding 2)

def test_ctrl_c_during_print_is_a_short_message(tmp_path, tmpd, capsys, monkeypatch):
    real = sandbox.load
    monkeypatch.setattr(sandbox, "load", lambda path, **kw: real(path, _target=T + "stubborn", **kw))
    p = small_3mf(tmp_path / "x.3mf")
    box = {}
    interrupt_when_started(p, box)
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 130
    out, err = capsys.readouterr()
    assert err == "termcad: interrupted\n" and "Traceback" not in out + err
    assert not alive(box["pid"]) and no_folders(tmpd)


def test_ctrl_c_during_export_is_a_short_message(tmp_path, tmpd, capsys, monkeypatch):
    real = sandbox.load_isolated
    monkeypatch.setattr(sandbox, "load_isolated",
                        lambda path, **kw: real(path, **{**kw, "_target": T + "stubborn"}))
    src = tmp_path / "p.sldprt"
    src.write_bytes(b"junk")
    box = {}
    interrupt_when_started(src, box)
    assert cli.main(["export", str(src)]) == 130
    assert capsys.readouterr().err == "termcad: interrupted\n"
    # Windows stops SolidWorks loads politely: the child has up to STOP_GRACE before it is killed
    assert wait_for(lambda: not alive(box["pid"]), sandbox.STOP_GRACE + 10 if sandbox.POLITE_STOP else 5)
    assert wait_for(lambda: no_folders(tmpd), 10)
    assert not (tmp_path / "p.termcad").exists() and not list(tmp_path.glob(".p.termcad.*"))
