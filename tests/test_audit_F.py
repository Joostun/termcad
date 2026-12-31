"""Lane F (project): sample generator, samples/ git rules, dependency floors, CI workflow."""
import importlib.util
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from termcad.loaders import load

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "samples" / "make_samples.py"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def generator():
    spec = importlib.util.spec_from_file_location("make_samples", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 12: generated samples

def test_generator_writes_loadable_stl_and_3mf(tmp_path):
    written = generator().make(tmp_path)
    assert sorted(p.name for p in written) == ["cube.stl", "torus_ascii.stl", "two_parts.3mf"]
    cube, torus, parts = (load(tmp_path / n) for n in ("cube.stl", "torus_ascii.stl", "two_parts.3mf"))
    assert cube.tris.shape == (12, 3, 3)
    assert np.allclose(cube.tris.min((0, 1)), 0) and np.allclose(cube.tris.max((0, 1)), 20)
    assert torus.tris.shape == (576, 3, 3)
    assert parts.tris.shape == (18, 3, 3)
    assert parts.colors is not None and len({tuple(c) for c in parts.colors}) == 2
    assert np.isclose(parts.tris[:, :, 0].max(), 48)              # pyramid moved +40 in x, half-base 8
    for m in (cube, torus, parts):
        assert np.isfinite(m.tris).all()


@pytest.mark.parametrize("name", ["cube.stl", "torus_ascii.stl"])
def test_generated_solids_are_closed_and_face_outward(tmp_path, name):
    from termcad.loaders import swtess
    generator().make(tmp_path)
    tris = load(tmp_path / name).tris
    assert swtess.open_edges(tris) == 0
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(b - a, c - a)
    centre = tris.reshape(-1, 3).mean(0)
    out = (n * (tris.mean(1) - centre)).sum(1)
    if name == "torus_ascii.stl":                                 # outward = away from the tube's axis circle
        mid = tris.mean(1)
        ring = mid.copy()
        ring[:, 2] = 0
        ring[:, :2] *= (20 / np.linalg.norm(mid[:, :2], axis=1))[:, None]
        out = (n * (mid - ring)).sum(1)
    assert (out > 0).all()


def test_generator_output_is_repeatable(tmp_path):
    g = generator()
    g.make(tmp_path / "a")
    g.make(tmp_path / "b")
    for p in (tmp_path / "a").iterdir():
        assert p.read_bytes() == (tmp_path / "b" / p.name).read_bytes(), p.name


def test_generator_runs_as_a_script(tmp_path):
    r = subprocess.run([sys.executable, str(GENERATOR), "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert {p.name for p in tmp_path.iterdir()} == {"cube.stl", "torus_ascii.stl", "two_parts.3mf"}


# ---------------------------------------------------------------- 12: samples/ stays third-party-free

@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
@pytest.mark.parametrize("path, ignored", [
    ("samples/3DBenchy.stl", True),
    ("samples/OrcaBadge.3mf", True),
    ("samples/some_download/sub/part.SLDPRT", True),
    ("samples/cube.stl", True),                                  # generated output is not committed either
    ("samples/make_samples.py", False),
])
def test_samples_gitignore(path, ignored):
    r = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", path], timeout=30)
    assert (r.returncode == 0) == ignored


# ---------------------------------------------------------------- 11b: dependency floors

def test_dependency_floors_are_the_tested_ones():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert "textual>=1.0" in deps          # 0.89.1 and older fail: no Input(select_on_focus=)
    assert "numpy>=1.26" in deps           # lowest numpy with Python 3.12 wheels, tested together with the rest


MIN_VERSIONS = ROOT / ".github" / "min-versions.txt"


def test_min_versions_file_pins_every_pyproject_floor():
    """The CI floor job installs these pins; they must be exactly the floors pyproject promises."""
    import re
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    floors = {}
    for d in deps:
        if ";" in d:                       # platform-only (pywin32): not installable on the floor job's OS
            continue
        name, ver = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([0-9.]+)", d).groups()
        floors[name.lower()] = ver
    pins = {}
    for line in MIN_VERSIONS.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, ver = line.split("==")
            pins[name.strip().lower()] = ver.strip()
    assert set(pins) == set(floors)
    for name, floor in floors.items():
        pin = pins[name].removesuffix(".*").split(".")
        want = floor.split(".")
        assert pin[:len(want)] == want and all(p == "0" for p in pin[len(want):]), (name, pins[name], floor)


def test_ci_floor_job_tests_the_minimum_versions():
    job = workflow()["jobs"]["minimum-versions"]
    runs = [s.get("run", "") for s in job["steps"]]
    install = next(i for i, r in enumerate(runs) if ".[test]" in r)
    assert "-c .github/min-versions.txt" in runs[install]
    assert any("pytest" in r for r in runs[install + 1:])


# ---------------------------------------------------------------- 12: CI workflow

def workflow():
    import yaml                            # in the test extras: a missing PyYAML must fail, not skip
    return yaml.safe_load(WORKFLOW.read_text())


def test_test_extras_install_pyyaml():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["test"]
    assert any(e.lower().startswith("pyyaml") for e in extras)


def test_ci_workflow_matrix():
    wf = workflow()
    job = wf["jobs"]["test"]
    m = job["strategy"]["matrix"]
    assert set(m["os"]) == {"ubuntu-latest", "macos-latest", "windows-latest"}
    assert set(m["python-version"]) == {"3.11", "3.12"}
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert ".[test]" in runs and "samples/make_samples.py" in runs and "pytest" in runs


def test_ci_steps_stop_at_the_first_failing_command():
    # GitHub runs shell: bash as "bash -eo pipefail"; Windows' default pwsh only reports the last exit code.
    wf = workflow()
    assert wf["defaults"]["run"]["shell"] == "bash"
    for job in wf["jobs"].values():
        assert all(s.get("shell", "bash") == "bash" for s in job["steps"])
