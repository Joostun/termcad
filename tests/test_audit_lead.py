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
