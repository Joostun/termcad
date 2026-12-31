"""Load a file in a separate process that is watched and killed if it misbehaves.

    load_isolated(path, cancel=None, mem_limit=None, timeout=60.0) -> Model

The child is a fresh interpreter (subprocess of sys.executable: the same on macOS, Linux and Windows,
and unlike multiprocessing "spawn" it never re-imports the app's __main__) that runs
termcad.loaders.load(path), in its own session (POSIX) / process group without a console (Windows), with
stdin/stdout/stderr on the null device, so it can't touch the terminal or receive Ctrl-C.
Every POLL seconds the parent sums the RSS of the child and all its descendants (psutil) and kills the
whole tree when it passes `mem_limit` (default min(25% of system RAM, 4 GB)), when `timeout` seconds
pass, or when `cancel` (a threading.Event, e.g. set by Esc) is set. Errors come back as LoadError with a message for the status line.

Results: arrays (tris, colors, image) are written by the child to .npy files in a private temporary
folder and read back by the parent, so a 10-million-float array costs one file write and one read;
everything else (note, tree, warnings) is a small pickle in the same folder, which is always removed.
A child that exits without writing its result (or with a non-zero code) is reported as a crash.

load(path, cancel=None, **opts) is the entry point for the app (opts such as convert_big=True reach the
loader; ConfirmNeeded, with its count, crosses back from the child): it loads small STL files (<= INPROCESS_STL_BYTES,
at most ~40k triangles, no decompression) in-process, because a child costs ~0.2-0.5 s to start, and
everything else (SolidWorks always, 3MF always since a tiny zip can inflate to gigabytes) in a child.

last_stats holds the outcome, peak child memory (polled, and the child's own lifetime peak when it
finishes) and time of the last isolated load. The memory check is a poll: a loader that allocates very
fast can pass the limit by what it allocates in one POLL interval before it is killed.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from termcad.types import LoadError, Model

GB = 1 << 30
MAX_MEM = 4 * GB
MEM_FRACTION = 0.25
TIMEOUT = 60.0
POLL = 0.05
INPROCESS_STL_BYTES = 2 * 1024 * 1024
ARRAYS = ("tris", "colors", "image")
DEFAULT_TARGET = "termcad.loaders:load"

last_stats: dict = {}


def default_mem_limit() -> int:
    return int(min(psutil.virtual_memory().total * MEM_FRACTION, MAX_MEM))


def _fmt(n: float) -> str:
    return f"{n / GB:.1f} GB" if n >= GB else f"{n / (1 << 20):.0f} MB"


ISOLATION_KW = ("mem_limit", "timeout", "_target")
SW_TIMEOUT = 600.0          # SolidWorks through COM on Windows: starting it and converting take a while


def load(path, cancel: threading.Event | None = None, **opts) -> Model:
    """opts: mem_limit / timeout / _target go to load_isolated; the rest (e.g. convert_big=True) to the
    loader, termcad.loaders.load(path, **opts). A ConfirmNeeded from the child is raised again here."""
    p = Path(path).expanduser()
    iso = {k: opts.pop(k) for k in ISOLATION_KW if k in opts}
    try:
        small_stl = p.suffix.lower() == ".stl" and p.is_file() and p.stat().st_size <= INPROCESS_STL_BYTES
    except OSError:
        small_stl = False
    if small_stl:
        from termcad.loaders import load as _load
        return _load(p, **opts)
    if sys.platform == "win32" and p.suffix.lower() in (".sldprt", ".sldasm"):
        iso.setdefault("timeout", SW_TIMEOUT)
    return load_isolated(p, cancel=cancel, opts=opts, **iso)


# ---------------------------------------------------------------- child side

_BOOT = ("import sys, json; d = sys.argv[1]; spec = json.load(open(d + '/spec.json', encoding='utf-8')); "
         "sys.path[:] = spec['sys_path']; from termcad.sandbox import _child_main; _child_main(d, spec)")


def _resolve(target: str):
    import importlib
    mod, _, fn = target.partition(":")
    return getattr(importlib.import_module(mod), fn)


def _child_main(outdir: str, spec: dict) -> None:
    path = spec["path"]
    try:
        model = _resolve(spec["target"])(path, **spec.get("opts", {}))
        meta = {}
        for name in ARRAYS:
            a = getattr(model, name, None)
            if a is not None:
                np.save(os.path.join(outdir, name + ".npy"), np.ascontiguousarray(a), allow_pickle=False)
                setattr(model, name, None)
                meta[name] = True
        result = ("ok", (model, meta))
    except LoadError as e:
        count = getattr(e, "count", None)
        if type(e).__name__ == "ConfirmNeeded" and isinstance(count, int):
            result = ("confirm", (str(e), count))
        else:
            result = ("error", str(e))
    except MemoryError:
        result = ("error", f"{Path(path).name}: too large to load into memory.")
    except BaseException as e:   # report anything; the parent turns it into a LoadError
        result = ("error", f"{Path(path).name}: loader failed ({type(e).__name__}: {e}).")
    tmp = os.path.join(outdir, "result.tmp")
    with open(tmp, "wb") as f:
        pickle.dump((result, _own_peak_rss()), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, os.path.join(outdir, "result.pkl"))   # appears whole or not at all


def _own_peak_rss() -> int:
    """This process's lifetime peak resident memory, in bytes (0 if unknown)."""
    try:
        if sys.platform == "win32":
            return int(psutil.Process().memory_info().peak_wset)
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except Exception:
        return 0


# ---------------------------------------------------------------- parent side

def _tree_rss(proc: psutil.Process) -> int:
    total = 0
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        kids = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        kids = []
    for k in kids:
        try:
            k.kill()
        except psutil.Error:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        pass


def _spawn(outdir: str) -> subprocess.Popen:
    kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True      # no terminal signals (Ctrl-C, resize) and no terminal reads
    # -P: don't put the working directory (or the script's folder) on the child's sys.path, so a
    # json.py or numpy.py planted next to a downloaded part is never imported.
    return subprocess.Popen([sys.executable, "-P", "-c", _BOOT, outdir], **kw)


def _child_sys_path() -> list[str]:
    """The parent's sys.path for the child, minus '' and the working directory (`python -m termcad`
    adds it), plus the folder termcad itself is imported from, so the child can always import it."""
    import termcad
    cwd = os.path.realpath(os.getcwd())
    home = os.path.dirname(os.path.dirname(os.path.realpath(termcad.__file__)))
    out = [home]
    for p in sys.path:
        if not p or p in out:
            continue
        try:
            if os.path.realpath(p) == cwd and os.path.realpath(p) != home:
                continue
        except OSError:
            continue
        out.append(p)
    return out


def load_isolated(path, cancel: threading.Event | None = None, mem_limit: int | None = None,
                  timeout: float = TIMEOUT, _target: str = DEFAULT_TARGET, opts: dict | None = None) -> Model:
    path = Path(path).expanduser()
    limit = int(mem_limit or default_mem_limit())
    outdir = tempfile.mkdtemp(prefix="termcad-load-")
    start = time.monotonic()
    peak = 0
    proc = None
    stats = {"peak_child_rss": 0, "seconds": 0.0, "outcome": ""}
    result_file = os.path.join(outdir, "result.pkl")
    try:
        with open(os.path.join(outdir, "spec.json"), "w", encoding="utf-8") as f:
            json.dump({"target": _target, "path": str(path), "sys_path": _child_sys_path(),
                       "opts": dict(opts or {})}, f)
        proc = _spawn(outdir)
        try:
            ps = psutil.Process(proc.pid)
        except psutil.Error:
            ps = None
        while True:
            code = proc.poll()
            if code is not None:
                break
            rss = _tree_rss(ps) if ps is not None else 0
            peak = max(peak, rss)
            if rss > limit:
                _kill_tree(proc)
                stats["outcome"] = "memory"
                raise LoadError(f"Stopped: loading used more than {_fmt(limit)} of memory "
                                f"(limit {_fmt(limit)}).")
            if cancel is not None and cancel.is_set():
                _kill_tree(proc)
                stats["outcome"] = "cancelled"
                raise LoadError("Load cancelled.")
            if time.monotonic() - start > timeout:
                _kill_tree(proc)
                stats["outcome"] = "timeout"
                raise LoadError(f"Stopped: loading took longer than {timeout:g} s.")
            if cancel is not None:
                cancel.wait(POLL)
            else:
                time.sleep(POLL)
        if code != 0 or not os.path.exists(result_file):
            stats["outcome"] = "crashed"
            raise LoadError(f"The loader crashed (exit code {code}).")
        with open(result_file, "rb") as f:
            (kind, payload), child_peak = pickle.load(f)
        peak = max(peak, child_peak)
        if kind == "error":
            stats["outcome"] = "error"
            raise LoadError(payload)
        if kind == "confirm":
            from termcad.loaders.solidworks import ConfirmNeeded
            stats["outcome"] = "confirm"
            raise ConfirmNeeded(*payload)
        model, meta = payload
        for name in meta:
            setattr(model, name, np.load(os.path.join(outdir, name + ".npy"), allow_pickle=False))
        stats["outcome"] = "ok"
        return model
    finally:
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)
        stats["peak_child_rss"] = peak
        stats["seconds"] = time.monotonic() - start
        last_stats.clear()
        last_stats.update(stats)
        shutil.rmtree(outdir, ignore_errors=True)
