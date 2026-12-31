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
