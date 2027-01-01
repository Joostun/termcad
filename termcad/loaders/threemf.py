"""3MF loader: zip of XML, parsed with expat (no tree kept, so large meshes stay cheap).

Handles units, build-item and nested component transforms (row vectors, v' = [x y z 1] @ M,
child first) and production-extension p:path references to other .model parts in the zip.

Colours, one per triangle. Highest priority first:
  1. paint: Bambu Studio / OrcaSlicer `paint_color` (PrusaSlicer `slic3rpe:mmu_segmentation`) on a
     triangle, decoded to its main extruder (see _paint_state);
  2. a per-triangle material: pid / p1 into basematerials or colorgroup;
  3. the object's or part's extruder from Metadata/model_settings.config;
  4. the object's own pid / pindex material.
Bambu / OrcaSlicer parts whose model_settings.config subtype is a modifier, negative part, support
blocker or support enforcer are not drawn (they are slicer settings volumes, not printed shapes); the
number skipped is reported in Model.warnings.
Extruder k gets filament_colour[k - 1] from Metadata/project_settings.config, or BODY_PALETTE when the
file names no filament colours. Extruder colours (3) and paint (1) are only used when the file has
filament colours or uses at least two extruders, so a plain one-filament project isn't given a made-up
colour. A file with several bodies and no colours at all gets one BODY_PALETTE colour per body.
"""
from __future__ import annotations

import json
import posixpath
import xml.etree.ElementTree as ET
import zipfile
import zlib
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote
from xml.parsers import expat

import numpy as np

from termcad.types import LoadError, Model

MAX_TRIS = 10_000_000  # after expanding components; guards against tiny files that multiply out
MAX_COPIES = 100_000   # object placements after expanding components, empty objects included
SKIP_SUBTYPES = {"modifier_part": "modifier", "negative_part": "negative part",
                 "support_blocker": "support blocker", "support_enforcer": "support enforcer"}

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
MATERIAL = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
SLIC3R = "http://schemas.slic3r.org/3mf/2017/06"
MAX_CONFIG = 32 << 20     # bytes of a Metadata/*.config we are willing to read
MAX_PAINT = 1 << 16       # hex digits in one paint code; longer ones are ignored (unpainted)
MAX_PAINT_WORK = 500_000  # hex digits of distinct paint codes decoded per file (drawn parts only); past it:
                          # base colour
MAX_PAINT_STORE = 16 << 20  # characters of distinct paint codes kept from parsing until the drawn parts are known
MAX_EXTRUDER = 256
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
    paint = _PaintBudget()

    def part(p: str | None, current: str) -> _Part:
        key = current if not p else p.lstrip("/")
        real = files.get(key.lower()) or files.get(unquote(key).lower())
        if real is None:
            raise LoadError(f"{name}: missing model part '{key}'.")
        if real not in parts:
            parts[real] = _parse(zf, real, name, paint)
        return parts[real]

    out: list[np.ndarray] = []
    bodies: list[tuple[dict, int | None]] = []  # per emitted body: (its object, extruder or None)
    obj_ext, part_ext, part_skip = _extruders(zf, files)
    skipped: dict[str, int] = {}
    counts: dict = {}

    def count(pt: _Part, oid: str, stack: tuple) -> tuple[int, int]:
        """(triangles, object placements) an object expands to, memoised, so a tiny file that multiplies
        out is refused cheaply. Placements count empty objects too, which add no triangles but still cost
        a step each to expand."""
        key = (pt.name, oid)
        if key in stack:
            raise LoadError(f"{name}: component cycle at object {oid} in {pt.name}.")
        if key not in counts:
            obj = pt.objects.get(oid)
            if obj is None:
                raise LoadError(f"{name}: reference to missing object {oid} in {pt.name}.")
            tri = len(obj["t"]) if obj["t"] is not None else 0
            copies = 1
            for p, c, _ in obj["comps"]:
                ct, cc = count(part(p, pt.name), c, stack + (key,))
                tri, copies = tri + ct, copies + cc
            counts[key] = (tri, copies)
        return counts[key]

    def emit(pt: _Part, oid: str, m: np.ndarray, stack: tuple, top: str, comp: str | None) -> None:
        """top: the build item's object id; comp: the first-level component id (a slicer "part")."""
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
            if obj["praw"] is not None:                    # paint is decoded only for what is drawn
                obj["paint"], obj["praw"] = paint.decode(*obj["praw"], len(t)), None
            ext = part_ext.get((top, comp)) if comp is not None else None
            bodies.append((obj, ext if ext is not None else obj_ext.get(top)))
        for cpath, cid, cm in obj["comps"]:
            if not stack and (oid, cid) in part_skip:       # a slicer modifier / negative / support volume
                kind = part_skip[(oid, cid)]
                skipped[kind] = skipped.get(kind, 0) + 1
                continue
            emit(part(cpath, pt.name), cid, cm @ m, stack + (key,), top, comp if stack else cid)

    rootpart = part(root, root)
    note = ""
    items = rootpart.items
    if not items:  # no <build>: show top-level objects rather than nothing
        used = {c[1] for o in rootpart.objects.values() for c in o["comps"] if not c[0]}
        items = [(None, oid, np.eye(4)) for oid in rootpart.objects if oid not in used]
        note = "no build items; showing all objects"
    # Only what will be drawn counts towards the caps: a build item's own triangles plus its parts, less the
    # slicer volumes that are skipped. Skipped parts are still walked by count() (memoised, so the cost is
    # per distinct object, bounded by the file's size) to keep cycle and missing-object errors, but emit()
    # never expands them, so their copies cost nothing and are not counted.
    total = copies = 0
    for ipath, oid, _ in items:
        pt = part(ipath, rootpart.name)
        obj = pt.objects.get(oid)
        if obj is None:
            raise LoadError(f"{name}: reference to missing object {oid} in {pt.name}.")
        total += len(obj["t"]) if obj["t"] is not None else 0
        copies += 1
        for cpath, cid, _ in obj["comps"]:
            t, c = count(part(cpath, pt.name), cid, ((pt.name, oid),))
            if (oid, cid) not in part_skip:
                total, copies = total + t, copies + c
    if total > MAX_TRIS:
        raise LoadError(f"{name}: too many triangles ({total:,}; termcad opens up to {MAX_TRIS:,}).")
    if copies > MAX_COPIES:
        raise LoadError(f"{name}: too many component copies ({copies:,}; termcad opens up to {MAX_COPIES:,}).")
    for ipath, oid, m in items:
        emit(part(ipath, rootpart.name), oid, m, (), oid, None)

    tris = np.concatenate(out) if out else np.empty((0, 3, 3))
    cols = _body_colors(bodies, _filaments(zf, files))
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
    warnings = []
    if paint.over:
        warnings.append(f"{paint.over:,} painted triangle{'s' if paint.over > 1 else ''} drawn in their base "
                        "colour (paint too detailed to decode)")
    if skipped:
        n = sum(skipped.values())
        kinds = ", ".join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in sorted(skipped.items()))
        warnings.append(f"{n} slicer part{'s' if n > 1 else ''} not drawn ({kinds})")
    if len(tris) == 0:
        if skipped:
            raise LoadError(f"{name}: nothing to draw: every part is a slicer modifier, negative part or "
                            f"support volume ({warnings[0]}).")
        raise LoadError(f"{name}: contains no triangles.")
    return Model(path=path, tris=tris, note=note, colors=colors, warnings=warnings)


def _body_colors(bodies: list[tuple[dict, int | None]], filaments: list) -> list[np.ndarray | None]:
    """Per body (n, 3) uint8 colours or None, by the priority in the module docstring."""
    used = set()
    for obj, ext in bodies:
        if ext is not None or obj["paint"] is not None:
            used.add(ext or 1)
        if obj["paint"] is not None:
            used.update(np.unique(obj["paint"][obj["paint"] > 0]).tolist())
    slicer = bool(used) and (bool(filaments) or len(used) >= 2)
    top = max(used | {1})
    lut = np.array([DEFAULT_RGB] + [filaments[k - 1] if k <= len(filaments) else BODY_PALETTE[(k - 1) % len(BODY_PALETTE)]
                                    for k in range(1, top + 1)], np.uint8)
    result = []
    for obj, ext in bodies:
        n, c, mask, paint = len(obj["t"]), obj["c"], obj["cmask"], obj["paint"]
        if not slicer:
            result.append(c)
            continue
        col = np.empty((n, 3), np.uint8)
        col[:] = lut[ext or 1]                                  # 3. extruder (over 4. object material)
        if c is not None and mask is not None:
            col[mask] = c[mask]                                 # 2. per-triangle material
        if paint is not None:
            p = paint > 0
            col[p] = lut[paint[p]]                              # 1. paint
        result.append(col)
    return result


def _read_config(zf: zipfile.ZipFile, files: dict[str, str], name: str) -> bytes | None:
    real = files.get(name.lower())
    if real is None:
        return None
    try:
        if zf.getinfo(real).file_size > MAX_CONFIG:
            return None
        with zf.open(real) as f:
            return f.read(MAX_CONFIG + 1)[:MAX_CONFIG]
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, RuntimeError, NotImplementedError):
        return None


def _extruder(value) -> int | None:
    try:
        k = int(str(value).strip())
    except ValueError:
        return None
    return k if 1 <= k <= MAX_EXTRUDER else None     # 0 = "default": inherit


def _extruders(zf: zipfile.ZipFile, files: dict[str, str]) -> tuple[dict, dict, dict]:
    """Bambu / Orca Metadata/model_settings.config: ({object id: extruder}, {(object id, part id): extruder},
    {(object id, part id): kind of part not to draw}). A part id is the object's first-level component id
    in the model; its subtype is normal_part (drawn), modifier_part, negative_part, support_blocker or
    support_enforcer. Missing or broken: empty."""
    data = _read_config(zf, files, "Metadata/model_settings.config")
    objs, parts, skip = {}, {}, {}
    if not data:
        return objs, parts, skip
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return objs, parts, skip

    def ext_of(el):
        for md in el.findall("metadata"):
            if md.get("key") == "extruder":
                return _extruder(md.get("value"))
        return None

    for obj in root.findall("object"):
        oid = obj.get("id")
        if oid is None:
            continue
        e = ext_of(obj)
        if e is not None:
            objs[oid] = e
        for p in obj.findall("part"):
            pe = ext_of(p)
            if p.get("id") is None:
                continue
            if pe is not None:
                parts[(oid, p.get("id"))] = pe
            kind = SKIP_SUBTYPES.get((p.get("subtype") or "").strip().lower())
            if kind is not None:
                skip[(oid, p.get("id"))] = kind
    return objs, parts, skip


def _filaments(zf: zipfile.ZipFile, files: dict[str, str]) -> list[tuple[int, int, int]]:
    """Filament colours, extruder 1 first, from Metadata/project_settings.config (JSON). Missing: []."""
    data = _read_config(zf, files, "Metadata/project_settings.config")
    try:
        colours = json.loads(data).get("filament_colour") if data else None
    except (ValueError, AttributeError, RecursionError):
        return []
    if not isinstance(colours, list):
        return []
    out = []
    for c in colours[:MAX_EXTRUDER]:
        try:
            out.append(_rgb(c) if isinstance(c, str) else DEFAULT_RGB)
        except ValueError:
            out.append(DEFAULT_RGB)
    return out


class _PaintBudget:
    """Paint codes of one file. Parsing only interns each distinct code (up to MAX_PAINT_STORE characters in
    all); codes are decoded when their object is drawn, each distinct code once, up to MAX_PAINT_WORK hex
    digits in all, so a file of many long distinct codes can't use up the load timeout, and paint on
    modifiers, support volumes or objects outside the build costs no decoding. Past either limit a drawn
    triangle's paint is ignored (it keeps its base colour) and counted in `over`, once per object."""

    TOO_MUCH = -1                              # code id of a code that didn't fit in MAX_PAINT_STORE

    def __init__(self):
        self.left, self.store_left, self.over = MAX_PAINT_WORK, MAX_PAINT_STORE, 0
        self.ids: dict[str, int] = {}
        self.codes: list[str] = []
        self.states: dict[int, int] = {}       # code id -> main state, or -1 if over the decoding budget

    def intern(self, code: str) -> int | None:
        """Code id for a triangle's paint code; None for a code too long to be valid (unpainted)."""
        if len(code) > MAX_PAINT:
            return None
        i = self.ids.get(code)
        if i is None:
            if len(code) > self.store_left:
                return self.TOO_MUCH
            self.store_left -= len(code)
            i = self.ids[code] = len(self.codes)
            self.codes.append(code)
        return i

    def _state(self, i: int) -> int:
        st = self.states.get(i)
        if st is None:
            code = self.codes[i]
            if len(code) > self.left:
                st = -1
            else:
                self.left -= len(code)
                st = _paint_state(code)
            self.states[i] = st
        return st

    def decode(self, idx: np.ndarray, ids: np.ndarray, n: int) -> np.ndarray | None:
        """(n,) int16 paint states for an object from its painted triangles' indices and code ids."""
        uniq, inv = np.unique(ids, return_inverse=True)
        sts = np.array([self._state(int(u)) if u >= 0 else -1 for u in uniq], np.int16)[inv]
        over = sts < 0
        self.over += int(over.sum())
        paint = np.zeros(n, np.int16)
        paint[idx[~over]] = sts[~over]
        return paint if paint.any() else None


@lru_cache(maxsize=4096)
def _paint_state(code: str) -> int:
    """Main state (0 = unpainted, k = extruder k) of a slicer paint code, or 0 if it is malformed.

    The code is PrusaSlicer's TriangleSelector bitstream, which Bambu Studio and OrcaSlicer inherited: hex
    digits read from the LAST character to the first, each digit's bits least significant first. A
    triangle is 2 bits of split count; 0 means a leaf, followed by 2 bits of state, or "11" and 4 more
    bits holding state - 3. A split triangle (1-3 sides) has 2 bits of special side and then its split+1
    children, depth first. So a whole-triangle state is "4" (1), "8" (2), "0C" (3), "1C" (4) ... "DC" (16).
    For a subdivided triangle each child counts as an equal share of its parent and the state covering
    the largest share wins (unpainted included), which is the triangle's main colour."""
    if not code or len(code) > MAX_PAINT:
        return 0
    try:
        nib = [int(ch, 16) for ch in reversed(code)]
    except ValueError:
        return 0
    end, pos = 4 * len(nib), 0

    def read(k):
        nonlocal pos
        if pos + k > end:
            raise ValueError("paint code ends early")
        v = 0
        for i in range(k):
            b = pos + i
            v |= ((nib[b >> 2] >> (b & 3)) & 1) << i
        pos += k
        return v

    share: dict[int, float] = {}
    todo = [1.0]
    try:
        while todo:
            w = todo.pop()
            split = read(2)
            if split == 0:
                st = read(2)
                if st == 3:
                    st = read(4) + 3
                share[st] = share.get(st, 0.0) + w
            else:
                read(2)
                todo.extend([w / (split + 1)] * (split + 1))
    except ValueError:
        return 0
    return max(share, key=share.get) if share else 0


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


def _tri_colors(pt: _Part, obj: dict, n: int, tprops: list) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Per-triangle colours from the object's default property and each triangle's pid/p1, or None; and
    a mask of the triangles whose colour came from their own pid/p1 (None if none did)."""
    def look(pid, index):
        group = pt.props.get(pid) if pid is not None else None
        try:
            return group[int(index)] if group and index is not None else None
        except IndexError:
            return None

    default = look(obj["pid"], obj["pindex"] if obj["pindex"] is not None else 0)
    if default is None and not tprops:
        return None, None
    colors = np.empty((n, 3), np.uint8)
    colors[:] = default if default is not None else DEFAULT_RGB
    mask = np.zeros(n, bool)
    for i, pid, p1 in tprops:                 # only triangles that carry a property
        c = look(pid or obj["pid"], p1 if p1 is not None else obj["pindex"])
        if c is not None and 0 <= i < n:
            colors[i] = c
            mask[i] = True
    if default is None and not mask.any():
        return None, None
    return colors, (mask if mask.any() else None)


def _parse(zf: zipfile.ZipFile, member: str, name: str, budget: _PaintBudget | None = None) -> _Part:
    pt = _Part(member, 1.0)
    state = {"obj": None, "build": False, "group": None}
    verts: list[str] = []
    tris: list[str] = []
    tprops: list[tuple] = []  # (triangle index, pid, p1) only for triangles that name a property
    tpaint: list[tuple] = []  # (triangle index, paint code id) only for painted triangles
    budget = budget or _PaintBudget()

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
            paint = a.get("paint_color") or a.get(SLIC3R + " mmu_segmentation")
            if paint:                     # interned now; decoded only if the object is drawn
                cid = budget.intern(paint)
                if cid is not None:
                    tpaint.append((len(tris) // 3, cid))
            tris.extend((a["v1"], a["v2"], a["v3"]))
        elif local == "basematerials":
            state["group"] = pt.props.setdefault(a["id"], [])
        elif local == "base" and state["group"] is not None:
            state["group"].append(_rgb(a.get("displaycolor", "#C8C8C8")))
        elif local == "object":
            state["obj"] = {"v": None, "t": None, "c": None, "cmask": None, "paint": None, "praw": None,
                            "comps": [],
                            "pid": a.get("pid"), "pindex": a.get("pindex")}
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
            obj["c"], obj["cmask"] = _tri_colors(pt, obj, len(obj["t"]), tprops)
            if tpaint:
                idx, ids = np.array(tpaint, np.int64).reshape(-1, 2).T
                ok = idx < len(obj["t"])
                obj["praw"] = (idx[ok], ids[ok])
            verts.clear()
            tris.clear()
            tprops.clear()
            tpaint.clear()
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
