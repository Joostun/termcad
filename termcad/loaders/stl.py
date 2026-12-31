"""STL loader: binary (one np.frombuffer) or ASCII (one regex over the whole text). STL has no units: mm assumed."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from termcad.types import LoadError, Model

_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", re.IGNORECASE)
_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])  # 50 bytes


def load(path) -> Model:
    path = Path(path)
    data = path.read_bytes()
    name = path.name
    size = len(data)
    count = int.from_bytes(data[80:84], "little") if size >= 84 else -1
    expected = 84 + 50 * count

    if data[:4] == b"PK\x03\x04":
        raise LoadError(f"{name}: this is a ZIP archive, not an STL. If it is a 3MF, rename it to .3mf.")
    if size == expected:
        tris = _binary(data, count)
    elif _looks_ascii(data):
        tris = _ascii(data, name)
    elif size < 84:
        raise LoadError(f"{name}: file is too short to be an STL ({size} bytes).")
    elif size < expected:
        found = (size - 84) // 50
        raise LoadError(f"{name}: file is truncated (expected {count} triangles, found {found}).")
    elif count > 0 and not any(data[expected:]):
        tris = _binary(data, count)  # trailing zero padding only: accept
    else:
        raise LoadError(f"{name}: not a valid STL file (size does not match its triangle count "
                        f"of {count}, and it is not ASCII STL).")

    tris = tris[np.isfinite(tris).all(axis=(1, 2))]
    if len(tris) == 0:
        raise LoadError(f"{name}: contains no triangles.")
    return Model(path=path, tris=tris)


def _binary(data: bytes, count: int) -> np.ndarray:
    rec = np.frombuffer(data, dtype=_RECORD, count=count, offset=84)
    return rec["v"].astype(np.float64)


def _looks_ascii(data: bytes) -> bool:
    head = data[:4096].lower()
    return head.lstrip().startswith(b"solid") and b"facet" in head and b"vertex" in data[:65536].lower()


def _ascii(data: bytes, name: str) -> np.ndarray:
    vals = _VERTEX.findall(data)
    if len(vals) % 3:
        raise LoadError(f"{name}: ASCII STL is damaged or truncated ({len(vals)} vertices, not a multiple of 3).")
    try:
        xyz = np.array(vals, dtype=np.float64).reshape(-1, 3, 3)
    except ValueError:
        raise LoadError(f"{name}: ASCII STL has a malformed vertex line.") from None
    return xyz
