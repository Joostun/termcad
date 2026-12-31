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
