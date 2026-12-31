"""Audit lane D: SolidWorks loader and export (items 7, 8b, 9, 11a).

There is no real SolidWorks here: the COM route is tested only with the fakes of tests/test_solidworks.py.
"""
from __future__ import annotations

import hashlib
import struct
import time

import numpy as np
import pytest

from termcad.loaders import solidworks as sw
from termcad.loaders import swtess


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


# ---------------------------------------------------------------- 9: bounded work in swtess.decode

SIZE = 2_400_000


def overlapping_headers(step: int) -> bytes:
    """A 2.4 MB record of float-xyz array headers every `step` bytes, each claiming every vertex up to the
    end of the record: the scanner looks at ~SIZE / step arrays of ~SIZE / 2 bytes each."""
    b = bytearray(SIZE)
    for i in range(0, SIZE - 16, step):
        b[i:i + 16] = struct.pack("<4i", 12, 100, 2, (SIZE - i - 16) // 12)
    return bytes(b)


@pytest.mark.parametrize("step", [200, 16])     # before the cap: 7.6 s, and over 60 s
def test_overlapping_headers_fail_fast_with_a_clear_message(step):
    blob = overlapping_headers(step)
    t = time.perf_counter()
    with pytest.raises(ValueError, match="overlap"):
        swtess.decode(blob)
    assert time.perf_counter() - t < 0.5


def test_overlapping_headers_become_a_display_mesh_warning(tmp_path):
    from tests import swbuild as b
    p = b.write(tmp_path / "bad.sldprt", b.record(swtess.RECORD, overlapping_headers(200)))
    f = sw.swfile.open_file(p)
    try:
        t = time.perf_counter()
        tris, warnings = sw._display_from(f)
        assert time.perf_counter() - t < 0.5
    finally:
        f.close()
    assert tris is None and len(warnings) == 1
    assert warnings[0].startswith("Display mesh could not be read") and "overlap" in warnings[0]


def test_honest_dense_record_still_decodes():
    """Many small faces (valid data, ~66k arrays) are not mistaken for overlapping ones."""
    one = (struct.pack("<4i", 4, 8, 2, 1) + struct.pack("<i", 3) + struct.pack("<4i", 12, 100, 2, 3)
           + np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0]], "<f4").tobytes())
    tris, skipped = swtess.decode(one * (SIZE // len(one)))
    assert len(tris) == SIZE // len(one) and skipped == 0
