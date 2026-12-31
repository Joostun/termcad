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
from tests.test_mesh import TRI, model, mesh, write_3mf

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


def test_print_cleans_file_name_in_errors(tmp_path, capsys):
    p = tmp_path / f"bad{EVIL}.stl"
    p.write_bytes(b"not an stl at all")
    assert cli.main([str(p), "--print", "--size", "30x10"]) == 1
    out, err = capsys.readouterr()
    assert "pwn" in err and "evil" in err
    assert_clean(out, err)


def test_print_cleans_note_and_loader_errors(tmp_path, capsys, monkeypatch):
    real = sandbox.load
    target = {"t": T + "evil_model"}
    monkeypatch.setattr(sandbox, "load", lambda path, **kw: real(path, _target=target["t"], **kw))
    p = small_3mf(tmp_path / f"a{EVIL}.3mf")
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
    p = small_3mf(tmp_path / f"a{EVIL}.3mf")
    assert cli.main([str(p), "--print"]) == 1
    out, err = capsys.readouterr()
    assert "ValueError" in err and "weird" in err
    assert_clean(out, err)


def test_export_cleans_names_and_warnings(tmp_path, capsys, monkeypatch):
    real = sandbox.load_isolated
    monkeypatch.setattr(sandbox, "load_isolated",
                        lambda path, **kw: real(path, **{**kw, "_target": T + "evil_export"}))
    src = tmp_path / f"p{EVIL}.sldprt"
    src.write_bytes(b"junk")
    assert cli.main(["export", str(src)]) == 0
    out, err = capsys.readouterr()
    assert "Wrote" in out and "warn" in err
    assert_clean(out, err)
    for args in (["export", str(src)],                                 # exists
                 ["export", str(tmp_path / f"m{EVIL}.sldprt")],        # no such file
                 ["export", str(tmp_path / f"m{EVIL}.stl")]):          # wrong kind
        assert cli.main(args) == 1
        out, err = capsys.readouterr()
        assert "pwn" in err
        assert_clean(out, err)
