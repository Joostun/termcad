"""Audit lane D: SolidWorks loader and export (items 7, 8b, 9, 11a).

There is no real SolidWorks here: the COM route is tested only with the fakes of tests/test_solidworks.py.
"""
from __future__ import annotations

import hashlib

from termcad.loaders import solidworks as sw


# ---------------------------------------------------------------- 11a: one cache_key / cache_dir / merge_stls

def test_cache_helpers_are_defined_once():
    import inspect
    src = inspect.getsource(sw)
    for name in ("cache_dir", "cache_key", "merge_stls"):
        assert src.count(f"\ndef {name}(") == 1, name


def test_cache_key_pinned(tmp_path):
    p = tmp_path / "a.sldprt"
    p.write_bytes(b"one")
    st = p.stat()
    want = lambda extra: hashlib.sha256(                                    # noqa: E731
        f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|{extra}".encode()).hexdigest()[:32]
    assert sw.cache_key(p) == want("")
    assert sw.cache_key(p, "Default|v1") == want("Default|v1")
    assert sw.cache_key(p, "a") != sw.cache_key(p, "b")                    # configurations get their own entry
