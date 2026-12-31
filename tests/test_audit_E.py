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
