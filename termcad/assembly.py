"""Assembly geometry under a fixed triangle budget.

Input: assembly definitions (a component tree that refers to parts and sub-assemblies by key), output:
one Model with every visible copy drawn, the component tree as Nodes, and warnings.

Rules
- Each unique part (one SolidWorks model = file + configuration) is loaded and simplified once; every
  copy reuses it through its 4x4 transform. Copies are only expanded into the final triangle array,
  which never holds more than TOTAL_TRIS triangles.
- Geometry of a part: an .stl or .3mf with the same name beside the assembly (case-insensitive, the
  "^Assembly" suffix of virtual parts stripped, or the stem of the part's recorded file path), loaded
  through the normal loaders; else the display mesh saved in the part's own .SLDPRT beside the assembly
  (matched by the recorded file name; termcad.loaders.swtess, experimental); otherwise a 12-triangle box
  from its recorded bounding box (approx=True).
- Budget: every visible copy is first reserved a box (12 triangles). The rest of the budget is shared
  between parts that have a mesh file, in proportion to (number of copies x bounding-box surface area),
  i.e. roughly to how much of the screen they cover. Parts are processed smallest share first and any
  triangles a part doesn't need flow on to the bigger ones. A part is simplified right after it loads,
  before the next one is read. A part whose share is under MIN_MESH_TRIS triangles per copy is drawn as
  its box instead ("N small parts drawn as boxes"). If even one box per copy is over budget, the copies
  with the smallest boxes are not drawn at all.
- The budget is for drawing only. build(..., budget=None) keeps every part at full detail (for
  `termcad export` and the SolidWorks conversion cache); the budget is applied later, when the result
  is drawn (termcad_file.to_model).
- Suppressed and hidden components are listed in the tree but not drawn.
- Identical siblings (same part or sub-assembly, same suppressed/hidden state) are grouped into one Node
  with count > 1; its tris range covers all copies, and a grouped sub-assembly shows the children of its
  first copy.
- Caps: MAX_DEPTH levels of nesting, MAX_COMPONENTS component copies in total (the rest are skipped,
  with a warning), circular references raise LoadError("... circular reference: A → B → A").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from termcad.types import LoadError, Model, Node

TOTAL_TRIS = 150_000
BOX_TRIS = 12
MIN_MESH_TRIS = 32          # below this many triangles per copy a mesh is not worth it: draw the box
MAX_COMPONENTS = 100_000    # component copies expanded (parts and sub-assemblies, at every level)
MAX_DEPTH = 32              # sub-assembly nesting
MAX_DIR_ENTRIES = 20_000    # files looked at when searching for neighbour meshes
MESH_EXTS = (".stl", ".3mf")

_LOADING: list[Path] = []   # neighbour files being loaded right now (guards against recursion)


@dataclass
class PartDef:
    key: str
    name: str                         # e.g. "Arm_brace", "Part1^Rotations"
    bbox: np.ndarray | None = None    # (2, 3) mm, part coordinates; None = unknown
    file: str = ""                    # file path as recorded in the assembly
    config: str = ""


@dataclass
class Ref:
    name: str                         # instance name, e.g. "Arm_brace-2"
    target: str                       # key of a PartDef or AsmDef
    transform: np.ndarray | None      # 4x4, row-vector (p' = [p 1] @ M), mm; None = unreadable
    suppressed: bool = False
    hidden: bool = False


@dataclass
class AsmDef:
    key: str
    name: str
    refs: list[Ref] = field(default_factory=list)
    file: str = ""
    config: str = ""


# ---------------------------------------------------------------- expanded copies

@dataclass
class _Inst:
    ref: Ref
    world: np.ndarray | None
    off: str = ""                     # why it isn't drawn: "suppressed", "hidden", "bad transform", ...
    children: list | None = None      # list[_Group] for sub-assemblies
    part: PartDef | None = None
    span: tuple[int, int] | None = None


@dataclass
class _Group:
    insts: list[_Inst]


class _Ctx:
    def __init__(self, parts, asms):
        self.parts, self.asms = parts, asms
        self.count = 0
        self.truncated = 0
        self.missing: set[str] = set()


def _expand(asm: AsmDef, world: np.ndarray, off: str, ctx: _Ctx, stack: list[AsmDef]) -> list[_Group]:
    if len(stack) > MAX_DEPTH:
        raise LoadError(f"assembly is nested more than {MAX_DEPTH} levels deep.")
    groups: dict[tuple, _Group] = {}
    for ref in asm.refs:
        if ctx.count >= MAX_COMPONENTS:
            ctx.truncated += 1
            continue
        ctx.count += 1
        state = off or ("suppressed" if ref.suppressed else "hidden" if ref.hidden else "")
        w = None
        if ref.transform is not None and world is not None:
            w = ref.transform @ world
        elif not state:
            state = "position unreadable"
        inst = _Inst(ref, w, state)
        sub = ctx.asms.get(ref.target)
        if sub is not None:
            if any(a.key == sub.key for a in stack + [asm]):
                names = [a.name for a in stack + [asm]]
                names = names[next(i for i, a in enumerate(stack + [asm]) if a.key == sub.key):]
                raise LoadError(f"circular reference: {' → '.join(names + [sub.name])}")
            inst.children = _expand(sub, w, state, ctx, stack + [asm])
        else:
            inst.part = ctx.parts.get(ref.target)
            if inst.part is None:
                ctx.missing.add(ref.name)
                inst.off = inst.off or "model missing from the file"
        key = (ref.target, ref.suppressed, ref.hidden, ref.transform is None)
        groups.setdefault(key, _Group([])).insts.append(inst)
    return list(groups.values())


def _walk(groups):
    for g in groups:
        for inst in g.insts:
            yield inst
            if inst.children:
                yield from _walk(inst.children)


# ---------------------------------------------------------------- geometry helpers

_BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def box_tris(bbox: np.ndarray) -> np.ndarray:
    """12 triangles of the axis-aligned box bbox = [[x0, y0, z0], [x1, y1, z1]]."""
    lo, hi = bbox
    corners = np.array([[(lo, hi)[i >> 2 & 1][0], (lo, hi)[i >> 1 & 1][1], (lo, hi)[i & 1][2]]
                        for i in range(8)], dtype=np.float64)
    return corners[_BOX_FACES]


def transform(tris: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Row-vector transform: p' = p @ R + t, R = m[:3, :3], t = m[3, :3]."""
    return tris @ m[:3, :3] + m[3, :3]


def simplify(tris: np.ndarray, target: int) -> np.ndarray:
    """At most `target` triangles, by vertex clustering (render._decimate) in unit-sphere coordinates."""
    if len(tris) <= target:
        return tris
    v = tris.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    centre = (lo + hi) / 2
    radius = float(np.sqrt(((v - centre) ** 2).sum(1).max())) or 1.0
    unit = (tris - centre) / radius
    try:
        from termcad.render import _decimate
        out, _ = _decimate(unit, target)
    except Exception:          # fall back to dropping triangles evenly
        out = unit
    if len(out) > target:
        out = out[np.linspace(0, len(out) - 1, target).astype(np.int64)]
    return out * radius + centre


def _area(bbox) -> float:
    if bbox is None:
        return 1.0
    d = np.maximum(bbox[1] - bbox[0], 0)
    return float(2 * (d[0] * d[1] + d[1] * d[2] + d[0] * d[2])) or 1e-9


def _world_volume(bbox, world) -> float:
    if bbox is None or world is None:
        return 0.0
    c = transform(box_tris(bbox).reshape(-1, 3), world)
    d = c.max(0) - c.min(0)
    return float(d[0] * d[1] * d[2] + 1e-9 * (d[0] + d[1] + d[2]))


def _empty(bbox) -> bool:
    if bbox is None:
        return True
    d = bbox[1] - bbox[0]
    return int((d > 1e-9).sum()) < 2          # a point or a line has no area to draw


def base_name(name: str) -> str:
    """'Part1^Rotations' -> 'Part1'; 'C:\\a\\b\\Arm_base.SLDPRT' -> 'Arm_base'."""
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r"\.(sldprt|sldasm)$", "", name, flags=re.I)
    return name.split("^", 1)[0]


def find_mesh(part: PartDef, folder: Path | None, listing: dict | None) -> Path | None:
    """Neighbour STL/3MF (an exact export) by part or file name; else the part's own .SLDPRT beside the
    assembly (matched by the recorded file name only), whose saved display mesh is used."""
    if folder is None or listing is None:
        return None
    for cand in (part.name, base_name(part.name), base_name(part.file) if part.file else ""):
        if cand:
            hit = listing.get(cand.lower())
            if hit is not None:
                return hit
    if part.file and re.search(r"\.sldprt$", part.file, re.I):
        return listing.get("sldprt:" + base_name(part.file).lower())
    return None


def _listing(folder: Path | None) -> dict | None:
    if folder is None:
        return None
    out = {}
    try:
        for i, p in enumerate(folder.iterdir()):
            if i >= MAX_DIR_ENTRIES:
                break
            if p.suffix.lower() == ".sldprt" and p.is_file():
                out["sldprt:" + p.stem.lower()] = p
            elif p.suffix.lower() in MESH_EXTS and p.is_file():
                key = p.stem.lower()
                if key not in out or p.suffix.lower() == ".3mf":   # prefer 3MF (colours) over STL
                    out[key] = p
    except OSError:
        return None
    return out


def _load_mesh(path: Path) -> np.ndarray:
    path = path.resolve()
    if path in _LOADING:
        raise LoadError(f"circular reference: {' → '.join(p.name for p in _LOADING + [path])}")
    _LOADING.append(path)
    try:
        if path.suffix.lower() == ".sldprt":       # display mesh, in the part's own (Y-up) coordinates
            from termcad.loaders.solidworks import display_mesh
            tris = display_mesh(path)
        else:
            from termcad.loaders import load
            tris = load(path).tris
    finally:
        _LOADING.pop()
    if tris is None or len(tris) == 0:
        raise LoadError(f"{path.name}: no triangles")
    return np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)


# ---------------------------------------------------------------- build

def _fmt(v) -> str:
    return " ".join(f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) > 5e-4 else "0" for x in v)


def build(top: AsmDef, parts: dict[str, PartDef], asms: dict[str, AsmDef], path: Path,
          folder: Path | None = None, budget: int | None = TOTAL_TRIS, collect: dict | None = None,
          max_unique: int | None = None) -> Model:
    """Expand, plan the triangle budget, load + simplify each needed part once, emit.

    collect, if given, receives "geom" {part key: triangles in part coordinates, as drawn} and
    "instances" [(part key, 4x4 world transform, start, stop)] for every drawn copy, in output order
    (used by the .termcad export).

    budget=None is full detail, for export and the conversion cache: no drawing budget, every part
    with a mesh is kept as loaded, and the Model's tris are left empty (the geometry is only in collect,
    which is then required; placing every copy could be far bigger than any one mesh). max_unique, if
    given, caps the triangles of all unique parts together (a .termcad file holds at most
    MAX_MESH_TRIS): a part that would go over it is simplified, with a warning."""
    path = Path(path)
    if budget is None and collect is None:
        raise ValueError("full-detail build needs collect")
    ctx = _Ctx(parts, asms)
    groups = _expand(top, np.eye(4), "", ctx, [])
    insts = list(_walk(groups))
    visible = [i for i in insts if i.part is not None and not i.off]
    warnings: list[str] = []
    listing = _listing(folder)

    # --- plan
    mesh_file = {k: find_mesh(parts[k], folder, listing) for k in {i.part.key for i in visible}}
    boxable = lambda p: p.bbox is not None and not _empty(p.bbox)          # noqa: E731
    drawable = [i for i in visible if boxable(i.part) or mesh_file[i.part.key] is not None]
    no_geometry = sum(1 for i in visible if i.part.bbox is None and mesh_file[i.part.key] is None)
    empty = len(visible) - len(drawable) - no_geometry
    geom: dict[str, np.ndarray] = {}           # part key -> triangles in part coordinates
    how: dict[str, str] = {}                   # part key -> "box" | "mesh" | "budget box"
    dropped: set[int] = set()
    if budget is None:
        _full_detail(drawable, parts, mesh_file, geom, how, warnings, max_unique)
    elif BOX_TRIS * len(drawable) > budget:    # even boxes don't fit: drop the smallest copies
        drawable = [i for i in drawable if boxable(i.part)]
        order = sorted(drawable, key=lambda i: -_world_volume(i.part.bbox, i.world))
        keep = budget // BOX_TRIS
        dropped = {id(i) for i in order[keep:]}
        drawable = order[:keep]
        for i in drawable:
            how[i.part.key] = "box" if mesh_file[i.part.key] is None else "budget box"
        warnings.append(f"{len(order) - keep:,} smallest components not drawn "
                        f"(over {budget // 1000}k triangle budget)")
    else:
        free = budget - BOX_TRIS * len(drawable)
        counts: dict[str, int] = {}
        for i in drawable:
            counts[i.part.key] = counts.get(i.part.key, 0) + 1
        meshy = [k for k in counts if mesh_file[k] is not None]
        for k in counts:
            if mesh_file[k] is None:
                how[k] = "box"
        weight = {k: counts[k] * _area(parts[k].bbox) for k in meshy}
        remaining = sum(weight.values())
        simplified: list[str] = []
        for k in sorted(meshy, key=lambda k: weight[k]):
            share = free * weight[k] / remaining if remaining > 0 else 0
            remaining -= weight[k]
            per_copy = BOX_TRIS + int(share // counts[k])
            if per_copy < MIN_MESH_TRIS:
                if boxable(parts[k]):
                    how[k] = "budget box"
                    continue
                per_copy = BOX_TRIS          # no box to fall back on: a 12-triangle sketch of the mesh
            try:
                loaded = _load_mesh(mesh_file[k])
                tris = simplify(loaded, per_copy)                      # simplified before the next load
                if len(tris) < len(loaded):
                    simplified.append(k)
                del loaded
            except LoadError as e:
                warnings.append(f"Could not load {mesh_file[k].name}: {e}")
                how[k] = "box" if boxable(parts[k]) else "none"
                continue
            geom[k] = tris
            how[k] = "mesh"
            free -= (len(tris) - BOX_TRIS) * counts[k]
        if simplified:
            n = len(simplified)
            names = sorted(parts[k].name for k in simplified)
            warnings.append(f"{n:,} part{'s' * (n != 1)} simplified to fit the {budget // 1000}k triangle budget: "
                            + ", ".join(names[:5]) + (" …" if n > 5 else ""))
        small = [k for k in how if how[k] == "budget box"]
        if small:
            n = sum(counts[k] for k in small)
            extra = f" ({n:,} copies)" if n != len(small) else ""
            warnings.append(f"{len(small):,} small part{'s' * (len(small) != 1)}{extra} drawn as boxes "
                            f"(over {budget // 1000}k triangle budget)")
    for k, h in how.items():
        if h in ("box", "budget box") and k not in geom:
            geom[k] = box_tris(parts[k].bbox)
    if any(h == "box" for h in how.values()):
        warnings.insert(0, "Components are approximate boxes from their bounding boxes")
    if no_geometry:
        warnings.append(f"{no_geometry:,} component{'s' * (no_geometry != 1)} with no bounding box or mesh "
                        "not drawn")
    if empty:
        warnings.append(f"{empty:,} component{'s' * (empty != 1)} with an empty bounding box not drawn")
    if ctx.missing:
        warnings.append(f"{len(ctx.missing):,} component{'s' * (len(ctx.missing) != 1)} refer to a model "
                        "missing from the file")
    if ctx.truncated:
        warnings.append(f"Assembly has more than {MAX_COMPONENTS:,} components; "
                        f"{ctx.truncated:,} more are not listed or drawn")

    # --- emit (tree order, so every subtree's triangles are contiguous)
    drawn = {id(i) for i in drawable if i.part.key in geom}
    total = sum(len(geom[i.part.key]) for i in drawable if id(i) in drawn)
    out = np.empty((total if budget is not None else 0, 3, 3), dtype=np.float64)
    pos = 0

    def emit(groups):
        nonlocal pos
        for g in groups:
            for inst in g.insts:
                start = pos
                if inst.children:
                    emit(inst.children)
                elif id(inst) in drawn:
                    t = geom[inst.part.key]
                    if budget is not None:
                        out[pos:pos + len(t)] = transform(t, inst.world)
                    if collect is not None:
                        collect.setdefault("instances", []).append((inst.part.key, inst.world, pos, pos + len(t)))
                    pos += len(t)
                inst.span = (start, pos) if pos > start else None

    emit(groups)
    if collect is not None:
        collect.setdefault("instances", [])
        used = {i[0] for i in collect["instances"]}
        collect["geom"] = {k: g for k, g in geom.items() if k in used}
        collect["origin"] = {k: (mesh_file[k].name if how.get(k) == "mesh" else "box from bounding box")
                             for k in used}
    tree = _nodes(groups, how, mesh_file, dropped)
    approx = any(h != "mesh" for h in how.values())
    n_comp = len(insts)
    note = f"Assembly: {n_comp:,} component{'s' * (n_comp != 1)} from the file's component tree"
    if approx:
        note += "; boxes are approximate (export STL or 3MF for real geometry)"
    return Model(path, tris=out, note=note + ".", tree=tree, warnings=warnings)


def _full_detail(drawable, parts, mesh_file, geom, how, warnings, max_unique) -> None:
    """Plan for budget=None: every part with a mesh at full detail, boxes for the rest; the unique
    triangles kept under max_unique (smallest parts first; a part that would go over is simplified)."""
    keys = list(dict.fromkeys(i.part.key for i in drawable))
    used, simplified = 0, []
    boxable = lambda p: p.bbox is not None and not _empty(p.bbox)          # noqa: E731
    for k in sorted(keys, key=lambda k: _area(parts[k].bbox)):
        if mesh_file[k] is None:
            how[k] = "box"
            used += BOX_TRIS
            continue
        try:
            tris = _load_mesh(mesh_file[k])
        except LoadError as e:
            warnings.append(f"Could not load {mesh_file[k].name}: {e}")
            how[k] = "box" if boxable(parts[k]) else "none"
            used += BOX_TRIS * (how[k] == "box")
            continue
        if max_unique is not None and used + len(tris) > max_unique:
            tris = simplify(tris, max(BOX_TRIS, max_unique - used))
            simplified.append(k)
        geom[k] = tris
        how[k] = "mesh"
        used += len(tris)
    if simplified:
        n = len(simplified)
        warnings.append(f"{n:,} part{'s' * (n != 1)} simplified to keep all parts under {max_unique:,} triangles "
                        f"(the limit of a .termcad file): {', '.join(parts[k].name for k in simplified[:5])}"
                        + (" …" if n > 5 else ""))


def _nodes(groups, how, mesh_file, dropped) -> list[Node]:
    nodes = []
    for g in groups:
        first = g.insts[0]
        spans = [i.span for i in g.insts if i.span]
        node = Node(name=first.ref.name if len(g.insts) == 1 else _group_name(first),
                    kind="component", type="assembly" if first.children is not None else "part",
                    suppressed=first.ref.suppressed, hidden=first.ref.hidden, count=len(g.insts),
                    tris=(min(s[0] for s in spans), max(s[1] for s in spans)) if spans else None)
        d = node.details
        p = first.part
        if p is not None:
            k = p.key
            h = how.get(k, "")
            node.approx = h in ("box", "budget box")
            if p.file:
                d["file"] = re.split(r"[\\/]", p.file)[-1]
            if h == "mesh":
                src = mesh_file[k].name
                if mesh_file[k].suffix.lower() == ".sldprt":
                    src = f"display mesh saved in {src} (approximate)"
                d["geometry"] = f"{src} ({_n_tris(first)} triangles per copy)"
            elif h == "budget box":
                d["geometry"] = "box from bounding box (approximate; mesh skipped, over triangle budget)"
            elif h == "box":
                d["geometry"] = "box from bounding box (approximate)"
            if p.bbox is not None:
                d["bbox mm"] = f"{_fmt(p.bbox[0])} .. {_fmt(p.bbox[1])}"
            if p.config:
                d["configuration"] = p.config
        if first.world is not None:
            d["position mm"] = _fmt(first.world[3, :3])
            d["rotation"] = " / ".join(_fmt(r) for r in first.world[:3, :3])
        d["suppressed"] = "yes" if first.ref.suppressed else "no"
        d["hidden"] = "yes (listed, not drawn)" if first.ref.hidden else "no"
        off = {i.off for i in g.insts if i.off}
        if any(id(i) in dropped for i in g.insts):
            off.add("over triangle budget")
        if p is not None and _empty(p.bbox) and p.bbox is not None and how.get(p.key) != "mesh":
            off.add("empty bounding box")
        if off:
            d["not drawn"] = ", ".join(sorted(off))
        if len(g.insts) > 1:
            names = [i.ref.name for i in g.insts]
            d["copies"] = ", ".join(names[:50]) + (f", … ({len(names) - 50} more)" if len(names) > 50 else "")
        if first.children is not None:
            node.children = _nodes(first.children, how, mesh_file, dropped)
            node.approx = any(c.approx for c in node.children)
        nodes.append(node)
    return nodes


def _n_tris(inst) -> int:
    return (inst.span[1] - inst.span[0]) if inst.span else 0


def _group_name(inst) -> str:
    return re.sub(r"-\d+$", "", inst.ref.name)
