"""Load a file in a separate process that is watched and killed if it misbehaves.

    load_isolated(path, cancel=None, mem_limit=None, timeout=60.0, stop_grace=10.0, child_grace=30.0) -> Model

The child is a fresh interpreter (subprocess of sys.executable: the same on macOS, Linux and Windows,
and unlike multiprocessing "spawn" it never re-imports the app's __main__) that runs
termcad.loaders.load(path), in its own session (POSIX) / process group without a console (Windows), with
stdin/stdout/stderr on the null device, so it can't touch the terminal or receive Ctrl-C.
Every POLL seconds the parent sums the RSS of the child and all its descendants (psutil) and kills the
whole tree when it passes `mem_limit` (default min(25% of system RAM, 4 GB)), when `timeout` seconds
pass, or when `cancel` (a threading.Event, e.g. set by Esc) is set. Errors come back as LoadError with a message for the status line.

Stopping politely (cancel, timeout, and any exception in the parent such as KeyboardInterrupt from
Ctrl+C; a memory breach always kills at once). On Windows (POLITE_STOP) a SolidWorks load (.sldprt,
.sldasm) may be driving SolidWorks itself, which should close its documents and restore its settings, so
instead of killing it the parent asks it to stop (termcad.stopping.request_stop on its load folder; the
loader sees stopping.stop_requested()) and kills it only if it is still running `stop_grace` seconds later
(default STOP_GRACE = 10 s). Any other file, and SolidWorks files elsewhere (no SolidWorks to clean up,
only the file parser), is killed at once. An exception other than LoadError (e.g. KeyboardInterrupt) is
re-raised at once, the stop going on in the background as for a cancel.
  - cancel: load_isolated raises LoadError("Load cancelled.") promptly (within one POLL), never after the
    grace period. The wait-then-kill goes on in a daemon thread ("termcad-stop"), which also still kills at
    once on a memory breach and removes the load folder once the child has exited. Being a daemon, it never
    keeps the app's process alive: quitting does not wait for it.
  - timeout: the caller does wait (up to stop_grace) for the child to stop, then gets the timeout error;
    if `cancel` is set during that wait it returns at once as above.
  - the child guards itself too: a watchdog thread in it hard-exits `child_grace` seconds (default
    CHILD_STOP_GRACE = 30 s) after a stop request, and treats its parent's death (the app quit, or was
    killed, while the stop was pending) as a stop request: it cleans up and exits within child_grace.
    Once stopping (or orphaned) it also enforces `mem_limit` on itself and its descendants (psutil), so an
    orphan can't run away while the parent is no longer watching.
    After any stop request the child removes its own load folder as it exits (the parent, which also
    removes it, may already be gone).
So an app that quits during a load only has to set `cancel` (before or as it exits) and let the thread that
called load_isolated return: nothing here registers atexit hooks or starts non-daemon threads.

Results: arrays (tris, colors, image) are written by the child to .npy files in a private temporary
folder and read back by the parent, so a 10-million-float array costs one file write and one read;
everything else (note, tree, warnings) is a small pickle in the same folder, which is always removed.
The memory limit covers the child only, so the parent bounds what it takes back: the child passes tris
and colors through render.limit_input_src (at most render.INPUT_MAX_TRIS triangles, its warning appended to
Model.warnings), the rest of the result is capped (_cap_result: at most MAX_TREE_ROWS tree rows kept
depth-first with a "Tree cut to ..." warning, MAX_TEXT characters per string, MAX_WARNINGS warnings,
MAX_DETAILS details per row, TREE_TEXT_BUDGET characters in the whole tree), and the parent reads each .npy header before loading it and refuses (LoadError) a tris
array with more than INPUT_MAX_TRIS triangles or not (n, 3, 3) float, colours that aren't (n, 3) uint8
matching tris, an image that isn't 2-D float or has more than IMAGE_MAX_PIXELS pixels, and a result
pickle over RESULT_MAX_BYTES. The in-process small-STL path goes through render.limit_input_src and
_cap_result too; tree ranges are remapped onto the kept triangles.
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

from termcad import stopping
from termcad.types import LoadError, Model

GB = 1 << 30
MAX_MEM = 4 * GB
MEM_FRACTION = 0.25
TIMEOUT = 60.0
POLL = 0.05
INPROCESS_STL_BYTES = 2 * 1024 * 1024
ARRAYS = ("tris", "colors", "image")
FALLBACK_MAX_TRIS = 5_000_000   # used only while render.INPUT_MAX_TRIS doesn't exist
IMAGE_MAX_PIXELS = 4096 * 4096  # as termcad_file.MAX_PREVIEW_PIXELS; previews are thumbnailed to 1024
RESULT_MAX_BYTES = 16 << 20     # the pickled rest of the Model (note, tree, warnings), after the caps below
MAX_TREE_ROWS = 50_000          # tree Nodes kept, depth-first (about 1 KB each in the viewer)
MAX_TEXT = 4000                 # characters of a note, warning, name, type, detail key or value
MAX_WARNINGS = 100
MAX_DETAILS = 200               # entries of one Node.details
TREE_TEXT_BUDGET = 2_000_000    # characters of text in the whole tree (<= 8 MB of pickle)
DEFAULT_TARGET = "termcad.loaders:load"
STOP_GRACE = 10.0           # parent: seconds a SolidWorks child gets to stop after a stop request, then killed
CHILD_STOP_GRACE = 30.0     # child: hard-exits this long after a stop request (or its parent's death)
POLITE_SUFFIXES = (".sldprt", ".sldasm")
POLITE_STOP = sys.platform == "win32"   # SolidWorks (something to clean up) runs only on Windows
WATCH_POLL = 0.1            # the child's watchdog
EXIT_STOPPED = 75           # exit code of a child its own watchdog ended

last_stats: dict = {}


def default_mem_limit() -> int:
    return int(min(psutil.virtual_memory().total * MEM_FRACTION, MAX_MEM))


def _fmt(n: float) -> str:
    return f"{n / GB:.1f} GB" if n >= GB else f"{n / (1 << 20):.0f} MB"


ISOLATION_KW = ("mem_limit", "timeout", "_target", "stop_grace", "child_grace")
SW_TIMEOUT = 600.0          # SolidWorks through COM on Windows: starting it and converting take a while


def load(path, cancel: threading.Event | None = None, **opts) -> Model:
    """opts: mem_limit / timeout / stop_grace / child_grace / _target go to load_isolated; the rest (e.g.
    convert_big=True) to the loader, termcad.loaders.load(path, **opts). A ConfirmNeeded from the child is raised again here."""
    p = Path(path).expanduser()
    iso = {k: opts.pop(k) for k in ISOLATION_KW if k in opts}
    try:
        small_stl = p.suffix.lower() == ".stl" and p.is_file() and p.stat().st_size <= INPROCESS_STL_BYTES
    except OSError:
        small_stl = False
    if small_stl:
        from termcad.loaders import load as _load
        return _limit(_load(p, **opts))
    if sys.platform == "win32" and p.suffix.lower() in (".sldprt", ".sldasm"):
        iso.setdefault("timeout", SW_TIMEOUT)
    return load_isolated(p, cancel=cancel, opts=opts, **iso)


# ---------------------------------------------------------------- child side

_BOOT = ("import sys, json; d = sys.argv[1]; spec = json.load(open(d + '/spec.json', encoding='utf-8')); "
         "sys.path[:] = spec['sys_path']; from termcad.sandbox import _child_main; _child_main(d, spec)")


def _max_tris() -> int:
    from termcad import render
    return int(getattr(render, "INPUT_MAX_TRIS", FALLBACK_MAX_TRIS))


def _clip(text, n: int = MAX_TEXT) -> str:
    text = text if isinstance(text, str) else str(text)
    return text if len(text) <= n else text[:max(0, n - 1)] + "…"


def _cut_tree(roots: list, cap: int) -> tuple[list, int]:
    """The first `cap` rows of the tree in depth-first order (children lists are cut), and the total."""
    out: list = []
    total = kept = 0
    stack = [(roots, out, 0)]           # (source list, kept list or None, next index)
    while stack:
        src, dst, i = stack.pop()
        if i >= len(src):
            continue
        stack.append((src, dst, i + 1))
        node = src[i]
        total += 1
        kids = list(getattr(node, "children", None) or [])
        if dst is not None and kept < cap:
            kept += 1
            node.children = []
            dst.append(node)
            stack.append((kids, node.children, 0))
        else:
            stack.append((kids, None, 0))   # only counted
    return out, total


def _cap_result(model):
    """Bound the pickled part of the Model: tree rows, text lengths, warnings (see the module doc)."""
    all_warnings = list(getattr(model, "warnings", None) or [])
    tree = getattr(model, "tree", None)
    if tree:
        tree, total = _cut_tree(list(tree), MAX_TREE_ROWS)
        if total > MAX_TREE_ROWS:
            all_warnings.insert(0, f"Tree cut to {MAX_TREE_ROWS:,} of {total:,} rows.")
        budget = [TREE_TEXT_BUDGET]

        def text(v, n=MAX_TEXT):
            v = _clip(v, min(n, max(1, budget[0])))
            budget[0] -= len(v)
            return v
        stack = list(tree)
        while stack:
            node = stack.pop()
            node.name, node.type, node.kind = text(node.name), text(node.type), _clip(node.kind, 40)
            d = node.details if isinstance(node.details, dict) else {}
            details = {}
            for k, v in list(d.items())[:MAX_DETAILS]:
                if budget[0] <= 0:          # out of text: no more details at all
                    break
                if v is None or isinstance(v, (int, float, bool)):
                    budget[0] -= 8
                else:
                    v = text(v)
                details[text(k)] = v
            node.details = details
            stack.extend(node.children)
        model.tree = tree
    if len(all_warnings) > MAX_WARNINGS:
        more = len(all_warnings) - MAX_WARNINGS + 1
        all_warnings = all_warnings[:MAX_WARNINGS - 1] + [f"{more:,} more warnings not shown."]
    model.warnings = [_clip(w) for w in all_warnings]
    model.note = _clip(getattr(model, "note", "") or "")
    return model


def _limit(model):
    """Pass the model's triangles through render.limit_input_src (if render has it), keeping its warning
    and remapping the tree's triangle ranges onto the kept triangles; then cap tree and text (_cap_result)."""
    from termcad import render
    limit_src = getattr(render, "limit_input_src", None)
    if limit_src is not None and getattr(model, "tris", None) is not None:
        model.tris, model.colors, warning, src = limit_src(model.tris, model.colors)
        if src is not None:
            _remap_tree(getattr(model, "tree", None), np.asarray(src))
        if warning:
            model.warnings = list(model.warnings or []) + [warning]
    return _cap_result(model)


def _remap_tree(nodes, src) -> None:
    """Map every Node.tris (start, stop) range of input triangles onto the kept ones (src: sorted input
    indices of the triangles limit_input kept, in input order). A range with nothing kept loses it."""
    stack = list(nodes or [])
    while stack:
        node = stack.pop()
        stack.extend(getattr(node, "children", None) or [])
        r = getattr(node, "tris", None)
        if r is None:
            continue
        a, b = (int(i) for i in np.searchsorted(src, r))
        node.tris = (a, b) if b > a else None


def _resolve(target: str):
    import importlib
    mod, _, fn = target.partition(":")
    return getattr(importlib.import_module(mod), fn)


def _parent_gone(parent) -> bool:
    if not parent:
        return False
    pid, created = parent
    if sys.platform != "win32":
        return os.getppid() != pid          # an orphan is adopted by init/launchd
    try:
        p = psutil.Process(pid)
        return abs(p.create_time() - created) > 1.0 or p.status() == psutil.STATUS_ZOMBIE
    except psutil.Error:
        return True


def _end_self(outdir: str) -> None:
    """Child side: kill our descendants, remove the load folder, exit at once."""
    try:
        for k in psutil.Process().children(recursive=True):
            try:
                k.kill()
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    shutil.rmtree(outdir, ignore_errors=True)   # after a stop nobody reads it; the parent may be gone
    os._exit(EXIT_STOPPED)


def _watchdog(outdir: str, parent, grace: float, limit: int | None = None) -> None:
    """Child side: hard-exit `grace` s after a stop request; the parent's death counts as one. While
    stopping, also exit at once when this process and its descendants use more than `limit` bytes."""
    stop_at, gone = None, False
    me = psutil.Process()
    while True:
        if not gone and _parent_gone(parent):
            gone = True
            stopping.request_stop(outdir)   # let the loader clean up as for a cancel
        if stop_at is None and (gone or os.path.exists(stopping.stop_file(outdir))):
            stop_at = time.monotonic()
        if stop_at is not None and (time.monotonic() - stop_at >= grace or (limit and _tree_rss(me) > limit)):
            _end_self(outdir)
        time.sleep(WATCH_POLL)


def _child_main(outdir: str, spec: dict) -> None:
    path = spec["path"]
    parent = spec.get("parent")
    stopping.install(outdir)
    threading.Thread(target=_watchdog, args=(outdir, parent, float(spec.get("child_grace", CHILD_STOP_GRACE)),
                                             spec.get("mem_limit")),
                     name="termcad-watchdog", daemon=True).start()
    try:
        model = _limit(_resolve(spec["target"])(path, **spec.get("opts", {})))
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
    if stopping.stop_requested() or _parent_gone(parent):
        # After a stop request the parent never reads the result, and it may have quit before it could
        # remove the folder (its "termcad-stop" thread is a daemon), so the child removes it too.
        shutil.rmtree(outdir, ignore_errors=True)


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


def _stop_later(proc: subprocess.Popen, ps, outdir: str, limit: int, grace: float) -> None:
    """After a cancel: give the child `grace` s to stop (it has been asked), kill it at once on a memory
    breach or when the time is up, then remove its load folder. Runs in a daemon thread."""
    def run():
        end = time.monotonic() + grace
        try:
            while proc.poll() is None:
                if time.monotonic() >= end or (ps is not None and _tree_rss(ps) > limit):
                    _kill_tree(proc)
                    break
                time.sleep(POLL)
        finally:
            shutil.rmtree(outdir, ignore_errors=True)
    threading.Thread(target=run, name="termcad-stop", daemon=True).start()


def _npy_header(file: str):
    """(shape, dtype) from a .npy header, without reading the data."""
    fmt = np.lib.format
    try:
        with open(file, "rb") as f:
            version = fmt.read_magic(f)
            if version == (1, 0):
                shape, _, dtype = fmt.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, _, dtype = fmt.read_array_header_2_0(f)
            else:
                raise ValueError(version)
    except (OSError, ValueError, TypeError) as e:
        raise LoadError(f"The loader returned an unreadable array ({type(e).__name__}).") from None
    return shape, dtype


def _check_arrays(outdir: str, names) -> None:
    """Refuse arrays the parent shouldn't load: too many triangles, odd shapes or types, huge images."""
    h = {n: _npy_header(os.path.join(outdir, n + ".npy")) for n in names}
    floats = (np.dtype(np.float32), np.dtype(np.float64))
    n = None
    if "tris" in h:
        shape, dtype = h["tris"]
        if len(shape) != 3 or shape[1:] != (3, 3) or dtype not in floats:
            raise LoadError(f"The loader returned malformed triangles ({shape}, {dtype}).")
        n, cap = shape[0], _max_tris()
        if n > cap:
            raise LoadError(f"The loader returned {n:,} triangles, more than the {cap:,} termcad takes in.")
    if "colors" in h:
        shape, dtype = h["colors"]
        if n is None or shape != (n, 3) or dtype != np.dtype(np.uint8):
            raise LoadError(f"The loader returned colours that don't match the triangles ({shape}, {dtype}).")
    if "image" in h:
        shape, dtype = h["image"]
        if len(shape) != 2 or dtype not in floats:
            raise LoadError(f"The loader returned a malformed preview ({shape}, {dtype}).")
        if shape[0] * shape[1] > IMAGE_MAX_PIXELS:
            raise LoadError(f"The loader returned a preview of {shape[0]:,} x {shape[1]:,} pixels, "
                            f"more than {IMAGE_MAX_PIXELS:,}.")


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
    """The parent's sys.path for the child, minus '' and the working directory (`python -m
    termcad.cli`, `python -c ...` or an interactive interpreter put them there), plus the folder termcad
    itself is imported from, so the child can always import it."""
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
                  timeout: float = TIMEOUT, _target: str = DEFAULT_TARGET, opts: dict | None = None,
                  stop_grace: float = STOP_GRACE, child_grace: float = CHILD_STOP_GRACE) -> Model:
    path = Path(path).expanduser()
    limit = int(mem_limit or default_mem_limit())
    polite = POLITE_STOP and path.suffix.lower() in POLITE_SUFFIXES and stop_grace > 0
    too_slow = f"Stopped: loading took longer than {timeout:g} s."
    outdir = tempfile.mkdtemp(prefix="termcad-load-")
    start = time.monotonic()
    peak = 0
    proc = ps = None
    stop_at = None          # when the child was asked to stop after the timeout
    detached = False        # the child (and its folder) was handed to _stop_later
    stats = {"peak_child_rss": 0, "seconds": 0.0, "outcome": ""}
    result_file = os.path.join(outdir, "result.pkl")
    try:
        with open(os.path.join(outdir, "spec.json"), "w", encoding="utf-8") as f:
            json.dump({"target": _target, "path": str(path), "sys_path": _child_sys_path(),
                       "opts": dict(opts or {}), "child_grace": float(child_grace), "mem_limit": limit,
                       "parent": [os.getpid(), psutil.Process().create_time()]}, f)
        proc = _spawn(outdir)
        stats["pid"] = proc.pid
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
            now = time.monotonic()
            if cancel is not None and cancel.is_set():
                stats["outcome"] = "cancelled"
                if not polite:
                    _kill_tree(proc)
                raise LoadError("Load cancelled.")       # a polite child is handed over in `finally`
            if stop_at is None and now - start > timeout:
                stats["outcome"] = "timeout"
                if not polite:
                    _kill_tree(proc)
                    raise LoadError(too_slow)
                stopping.request_stop(outdir)
                stop_at = now
            elif stop_at is not None and now - stop_at > stop_grace:
                _kill_tree(proc)
                raise LoadError(too_slow)
            if cancel is not None:
                cancel.wait(POLL)
            else:
                time.sleep(POLL)
        if stop_at is not None:             # ran out of time and then stopped when asked
            raise LoadError(too_slow)
        if code != 0 or not os.path.exists(result_file):
            stats["outcome"] = "crashed"
            raise LoadError(f"The loader crashed (exit code {code}).")
        if os.path.getsize(result_file) > RESULT_MAX_BYTES:
            stats["outcome"] = "error"
            raise LoadError(f"The loader's result is too large (over {_fmt(RESULT_MAX_BYTES)}).")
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
        names = [n for n in ARRAYS if n in meta]    # never a file name chosen by the child
        try:
            _check_arrays(outdir, names)
        except LoadError:
            stats["outcome"] = "error"
            raise
        for name in names:
            setattr(model, name, np.load(os.path.join(outdir, name + ".npy"), allow_pickle=False))
        stats["outcome"] = "ok"
        return model
    finally:
        if not detached and proc is not None and proc.poll() is None:
            if polite:      # e.g. KeyboardInterrupt (Ctrl+C in the CLI): let SolidWorks clean up too
                stopping.request_stop(outdir)
                left = stop_grace if stop_at is None else max(0.0, stop_at + stop_grace - time.monotonic())
                _stop_later(proc, ps, outdir, limit, left)
                detached = True
            else:
                _kill_tree(proc)
        stats["peak_child_rss"] = peak
        stats["seconds"] = time.monotonic() - start
        last_stats.clear()
        last_stats.update(stats)
        if not detached:
            shutil.rmtree(outdir, ignore_errors=True)
