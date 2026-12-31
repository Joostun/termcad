"""3MF loader: zip of XML, parsed with expat (no tree kept, so large meshes stay cheap).

Handles units, build-item and nested component transforms (row vectors, v' = [x y z 1] @ M,
child first) and production-extension p:path references to other .model parts in the zip.
"""
from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from urllib.parse import unquote
from xml.parsers import expat

import numpy as np

from partty.types import LoadError, Model

MAX_TRIS = 10_000_000  # after expanding components; guards against tiny files that multiply out

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
MATERIAL = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
UNITS = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0,
         "inch": 25.4, "foot": 304.8, "meter": 1000.0}


DEFAULT_RGB = (200, 200, 200)
BODY_PALETTE = np.array([                     # distinct and readable on dark and light terminals
    (86, 180, 233), (230, 159, 0), (0, 190, 140), (240, 110, 150),
    (170, 140, 250), (230, 220, 70), (90, 210, 220), (250, 130, 80),
], np.uint8)


def _rgb(s: str) -> tuple[int, int, int]:
    """'#RRGGBB' or '#RRGGBBAA' -> (r, g, b)."""
    s = s.strip().lstrip("#")
    if len(s) not in (6, 8):
        raise ValueError(f"bad colour {s!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


class _Part:
    """One parsed .model file: objects {id: {"v", "t", "comps"}}, build items, unit scale."""

    def __init__(self, name: str, scale: float):
        self.name, self.scale = name, scale
        self.objects: dict[str, dict] = {}
        self.props: dict[str, list] = {}  # basematerials / colorgroup id -> list of (r, g, b)
        self.items: list[tuple[str | None, str, np.ndarray]] = []


def load(path) -> Model:
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as zf:
            return _load(path, zf)
    except zipfile.BadZipFile as e:
        raise LoadError(f"{path.name}: not a valid 3MF file (damaged zip: {e}).") from None
    except (zlib.error, EOFError) as e:
        raise LoadError(f"{path.name}: 3MF archive is damaged ({e}).") from None


def _load(path: Path, zf: zipfile.ZipFile) -> Model:
    name = path.name
    files = {n.lower(): n for n in zf.namelist()}
    root = _main_model(zf, files, name)
    parts: dict[str, _Part] = {}

    def part(p: str | None, current: str) -> _Part:
        key = current if not p else p.lstrip("/")
        real = files.get(key.lower()) or files.get(unquote(key).lower())
        if real is None:
            raise LoadError(f"{name}: missing model part '{key}'.")
        if real not in parts:
            parts[real] = _parse(zf, real, name)
        return parts[real]

    out: list[np.ndarray] = []
    cols: list[np.ndarray | None] = []  # per emitted body: (n, 3) uint8 from the file, or None
    counts: dict = {}

    def count(pt: _Part, oid: str, stack: tuple) -> int:
        """Triangles an object expands to, memoised, so a tiny file that multiplies out is refused cheaply."""
        key = (pt.name, oid)
        if key in stack:
            raise LoadError(f"{name}: component cycle at object {oid} in {pt.name}.")
        if key not in counts:
            obj = pt.objects.get(oid)
            if obj is None:
                raise LoadError(f"{name}: reference to missing object {oid} in {pt.name}.")
            own = len(obj["t"]) if obj["t"] is not None else 0
            counts[key] = own + sum(count(part(p, pt.name), c, stack + (key,)) for p, c, _ in obj["comps"])
        return counts[key]

    def emit(pt: _Part, oid: str, m: np.ndarray, stack: tuple) -> None:
        key = (pt.name, oid)
        if key in stack:
            raise LoadError(f"{name}: component cycle at object {oid} in {pt.name}.")
        obj = pt.objects.get(oid)
        if obj is None:
            raise LoadError(f"{name}: reference to missing object {oid} in {pt.name}.")
        if obj["t"] is not None and len(obj["t"]):
            v, t = obj["v"], obj["t"]
            if t.min() < 0 or t.max() >= len(v):
                raise LoadError(f"{name}: object {oid} in {pt.name} has triangle indices out of range.")
            tris = v[t] @ m[:3, :3] + m[3, :3]
            out.append(tris)
            cols.append(obj["c"])
        for cpath, cid, cm in obj["comps"]:
            emit(part(cpath, pt.name), cid, cm @ m, stack + (key,))

    rootpart = part(root, root)
    note = ""
    items = rootpart.items
    if not items:  # no <build>: show top-level objects rather than nothing
        used = {c[1] for o in rootpart.objects.values() for c in o["comps"] if not c[0]}
        items = [(None, oid, np.eye(4)) for oid in rootpart.objects if oid not in used]
        note = "no build items; showing all objects"
    total = sum(count(part(ipath, rootpart.name), oid, ()) for ipath, oid, _ in items)
    if total > MAX_TRIS:
        raise LoadError(f"{name}: too many triangles ({total:,}; partty opens up to {MAX_TRIS:,}).")
    for ipath, oid, m in items:
        emit(part(ipath, rootpart.name), oid, m, ())

    tris = np.concatenate(out) if out else np.empty((0, 3, 3))
    colors = None
    if any(c is not None for c in cols):      # colours from the file; uncoloured bodies get grey
        colors = np.concatenate([c if c is not None else np.full((len(o), 3), DEFAULT_RGB, np.uint8)
                                 for o, c in zip(out, cols)])
    elif len(out) > 1:                         # several bodies, no colours: one readable colour each
        colors = np.repeat(BODY_PALETTE[np.arange(len(out)) % len(BODY_PALETTE)], [len(o) for o in out], axis=0)
    ok = np.isfinite(tris).all(axis=(1, 2))
    tris = tris[ok]
    if colors is not None:
        colors = colors[ok]
    if len(tris) == 0:
        raise LoadError(f"{name}: contains no triangles.")
    return Model(path=path, tris=tris, note=note, colors=colors)


def _main_model(zf: zipfile.ZipFile, files: dict[str, str], name: str) -> str:
    rels = files.get("_rels/.rels")
    if rels:
        try:
            for el in ET.fromstring(zf.read(rels)).iter():
                target = el.get("Target")
                if el.get("Type", "").endswith("/3dmodel") and target:
                    t = posixpath.normpath(target.lstrip("/"))
                    for k in (t.lower(), unquote(t).lower()):
                        if k in files:
                            return files[k]
        except ET.ParseError:
            pass  # fall back below
    models = sorted((n for n in zf.namelist() if n.lower().endswith(".model")),
                    key=lambda n: (not n.lower().startswith("3d/"), n))
    if not models:
        raise LoadError(f"{name}: no 3D model found inside the 3MF file.")
    return models[0]


def _transform(s: str | None, scale: float) -> np.ndarray:
    m = np.eye(4)
    if s:
        vals = np.array(s.split(), dtype=np.float64)
        if len(vals) != 12:
            raise ValueError(f"transform needs 12 numbers, got {len(vals)}")
        m[:, :3] = vals.reshape(4, 3)
        m[3, :3] *= scale  # translation is in this part's unit
    return m


def _tri_colors(pt: _Part, obj: dict, n: int, tprops: list) -> np.ndarray | None:
    """Per-triangle colours from the object's default property and each triangle's pid/p1, or None."""
    def look(pid, index):
        group = pt.props.get(pid) if pid is not None else None
        try:
            return group[int(index)] if group and index is not None else None
        except IndexError:
            return None

    default = look(obj["pid"], obj["pindex"] if obj["pindex"] is not None else 0)
    if default is None and not tprops:
        return None
    colors = np.empty((n, 3), np.uint8)
    colors[:] = default if default is not None else DEFAULT_RGB
    found = default is not None
    for i, pid, p1 in tprops:                 # only triangles that carry a property
        c = look(pid or obj["pid"], p1 if p1 is not None else obj["pindex"])
        if c is not None:
            colors[i] = c
            found = True
    return colors if found else None


def _parse(zf: zipfile.ZipFile, member: str, name: str) -> _Part:
    pt = _Part(member, 1.0)
    state = {"obj": None, "build": False, "group": None}
    verts: list[str] = []
    tris: list[str] = []
    tprops: list[tuple] = []  # (triangle index, pid, p1) only for triangles that name a property

    def start(tag: str, a: dict) -> None:
        ns, _, local = tag.rpartition(" ")
        if ns == MATERIAL and local == "colorgroup":
            state["group"] = pt.props.setdefault(a["id"], [])
        elif ns == MATERIAL and local == "color" and state["group"] is not None:
            state["group"].append(_rgb(a["color"]))
        if ns not in (CORE, ""):
            return
        if local == "vertex":
            verts.extend((a["x"], a["y"], a["z"]))
        elif local == "triangle":
            if "p1" in a or "pid" in a:
                tprops.append((len(tris) // 3, a.get("pid"), a.get("p1")))
            tris.extend((a["v1"], a["v2"], a["v3"]))
        elif local == "basematerials":
            state["group"] = pt.props.setdefault(a["id"], [])
        elif local == "base" and state["group"] is not None:
            state["group"].append(_rgb(a.get("displaycolor", "#C8C8C8")))
        elif local == "object":
            state["obj"] = {"v": None, "t": None, "c": None, "comps": [], "pid": a.get("pid"), "pindex": a.get("pindex")}
            pt.objects[a["id"]] = state["obj"]
        elif local == "component" and state["obj"] is not None:
            state["obj"]["comps"].append(
                (a.get(PROD + " path"), a["objectid"], _transform(a.get("transform"), pt.scale)))
        elif local == "item" and state["build"]:
            pt.items.append((a.get(PROD + " path"), a["objectid"], _transform(a.get("transform"), pt.scale)))
        elif local == "build":
            state["build"] = True
        elif local == "model":
            unit = a.get("unit", "millimeter").lower()
            if unit not in UNITS:
                raise LoadError(f"{name}: unknown unit '{unit}' in {member}.")
            pt.scale = UNITS[unit]

    def end(tag: str) -> None:
        ns, _, local = tag.rpartition(" ")
        if (ns, local) in ((MATERIAL, "colorgroup"), (CORE, "basematerials"), ("", "basematerials")):
            state["group"] = None
        if ns not in (CORE, ""):
            return
        if local == "mesh" and state["obj"] is not None:
            obj = state["obj"]
            obj["v"] = np.array(verts, dtype=np.float64).reshape(-1, 3) * pt.scale
            obj["t"] = np.array(tris, dtype=np.int64).reshape(-1, 3)
            obj["c"] = _tri_colors(pt, obj, len(obj["t"]), tprops)
            verts.clear()
            tris.clear()
            tprops.clear()
        elif local == "object":
            state["obj"] = None
        elif local == "build":
            state["build"] = False

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        with zf.open(member) as f:
            parser.ParseFile(f)
    except expat.ExpatError as e:
        raise LoadError(f"{name}: {member} is damaged or truncated (XML error: {e}).") from None
    except KeyError as e:
        raise LoadError(f"{name}: {member} is missing required attribute {e}.") from None
    except ValueError as e:
        raise LoadError(f"{name}: {member} has a malformed number ({e}).") from None
    return pt
