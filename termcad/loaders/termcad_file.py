"""The .termcad file: a SolidWorks model's meshes, placements and tree, readable on any computer.

A zip (written by `termcad export`, and used as the cache of SolidWorks conversions) holding

    termcad.json        format "termcad", version 1; units "mm", up "Z" (already turned from SolidWorks' Y-up)
    meshes/<n>.stl     binary STL, one per unique part, in that part's own coordinates (mm)
    preview.png        optional: the file's thumbnail (grey + alpha), when there is no 3D geometry

termcad.json:
    {"format": "termcad", "version": 1, "file": "Arm.SLDASM", "source": "solidworks" | "direct",
     "units": "mm", "up": "Z", "note": "...",
     "meshes": [{"file": "meshes/0.stl", "name": "Arm_base", "triangles": 12, "from": "Arm_base.stl"}],
     "instances": [{"mesh": 0, "transform": [16 numbers, row-vector 4x4: p' = [x y z 1] @ M], "tris": [0, 12]}],
     "tree": [{"name", "kind", "type", "suppressed", "hidden", "approx", "count", "tris": [start, stop] | null,
               "details": {...}, "children": [...]}],
     "warnings": [...], "preview": "preview.png" | null}

The combined mesh is every instance's mesh, transformed, in instance order; tree "tris" ranges refer to it.

Reading never extracts anything to disk and never runs anything from the file. Caps: entries, declared
sizes (one entry and in total), compression ratio, JSON size, tree depth and size, mesh / instance
counts; names with "..", backslashes, drive letters or a leading "/" make the whole file refused.
The 150k-triangle drawing budget still applies: over it, meshes are simplified (termcad.assembly.simplify)
and tree ranges remapped.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from termcad.types import LoadError, Model, Node

FORMAT, VERSION = "termcad", 1
JSON_NAME = "termcad.json"
MAX_ENTRIES = 10_000
MAX_JSON = 16 << 20
MAX_ENTRY = 512 << 20          # one mesh (~10M triangles of binary STL)
MAX_TOTAL = 1 << 30            # all entries together, declared
MAX_RATIO = 1100               # deflate can't do better than ~1032:1
MAX_MESHES = 10_000
MAX_INSTANCES = 100_000
MAX_MESH_TRIS = 10_000_000     # all unique meshes together
MAX_NODES = 200_000
MAX_DEPTH = 64
MAX_TEXT = 4096                # one name / detail value
MAX_COORD = 1e9                # mm
MAX_PREVIEW_PIXELS = 4096 * 4096
KINDS = ("component", "feature", "sketch", "folder")
SOURCES = ("solidworks", "direct")


@dataclass
class Bundle:
    file: str                                   # source file name, e.g. "Arm.SLDASM"
    source: str = "direct"                      # "solidworks" | "direct"
    note: str = ""
    tree: list[Node] | None = None
    warnings: list[str] = field(default_factory=list)
    meshes: list[tuple[str, np.ndarray]] = field(default_factory=list)   # (name, (n, 3, 3) part coords mm)
    instances: list[tuple[int, np.ndarray]] = field(default_factory=list)  # (mesh index, 4x4 Z-up mm)
    image: np.ndarray | None = None             # preview brightness (NaN = background), when no meshes
    origins: list[str] = field(default_factory=list)   # per mesh: where it came from, e.g. "bolt.stl"
    inputs: list[dict] = field(default_factory=list)   # cache only: files this was made from


# ---------------------------------------------------------------- Bundle -> Model

def to_model(b: Bundle, path, budget: int | None = None) -> Model:
    """Apply instance transforms (vectorised per mesh) into one triangle array, in instance order."""
    from termcad import assembly
    budget = assembly.TOTAL_TRIS if budget is None else budget
    path = Path(path)
    warnings = list(b.warnings)
    sizes = np.array([len(b.meshes[m][1]) for m, _ in b.instances], dtype=np.int64)
    orig_end = np.cumsum(sizes)
    orig_start = orig_end - sizes
    total = int(orig_end[-1]) if len(sizes) else 0
    meshes = [t for _, t in b.meshes]
    insts = list(b.instances)
    keep = len(insts)
    if total > budget:
        f = budget / total
        meshes = [assembly.simplify(np.asarray(t, np.float64), max(assembly.BOX_TRIS, int(len(t) * f)))
                  for t in meshes]
        new_sizes = np.array([len(meshes[m]) for m, _ in insts], dtype=np.int64)
        over = np.nonzero(np.cumsum(new_sizes) > budget)[0]
        if len(over):
            keep = int(over[0])
            warnings.append(f"{len(insts) - keep:,} components not drawn (over {budget // 1000}k triangle budget)")
        if any(len(a) != len(c) for (_, a), c in zip(b.meshes, meshes)):
            warnings.append(f"Meshes simplified to fit the {budget // 1000}k triangle budget")
    else:
        new_sizes = sizes
    new_sizes = new_sizes[:keep]
    new_end = np.cumsum(new_sizes)
    new_start = new_end - new_sizes
    out = np.empty((int(new_end[-1]) if keep else 0, 3, 3), dtype=np.float64)
    by_mesh: dict[int, list[int]] = {}
    for i in range(keep):
        by_mesh.setdefault(insts[i][0], []).append(i)
    for m, idx in by_mesh.items():
        t = np.asarray(meshes[m], dtype=np.float64)
        if not len(t):
            continue
        mats = np.stack([insts[i][1] for i in idx])                      # (k, 4, 4)
        placed = np.einsum("nvj,kji->knvi", t, mats[:, :3, :3]) + mats[:, None, None, 3, :3]
        for j, i in enumerate(idx):
            out[new_start[i]:new_end[i]] = placed[j]
    tree = b.tree
    if tree is not None:
        _remap(tree, orig_start[:keep], orig_end[:keep], new_start, new_end, total,
               int(orig_end[keep - 1]) if keep else 0)
        if not np.array_equal(new_sizes, sizes[:keep]):
            fix_per_copy(tree, new_start, new_sizes)
    note = b.note
    if not len(out):
        if b.image is not None:
            return Model(path, image=b.image, note=note, tree=tree, warnings=warnings)
        raise LoadError(f"{path.name}: nothing to draw (no meshes and no preview).")
    return Model(path, tris=out, note=note, tree=tree, warnings=warnings)


_PER_COPY = re.compile(r"\(\d[\d,]* triangles per copy\)")


def fix_per_copy(nodes, starts, sizes) -> None:
    """After meshes were simplified: each tree row's '(N triangles per copy)' detail becomes the size of the
    copy its (remapped) range starts with. starts / sizes: each drawn instance's range in the new mesh."""
    starts = np.asarray(starts)
    for n in nodes:
        g = n.details.get("geometry")
        if g and n.tris is not None and _PER_COPY.search(g):
            i = int(np.searchsorted(starts, n.tris[0]))
            while i + 1 < len(starts) and sizes[i] == 0 and starts[i + 1] == n.tris[0]:
                i += 1                                   # skip empty copies sharing the start
            if i < len(starts) and starts[i] == n.tris[0]:
                n.details["geometry"] = _PER_COPY.sub(f"({int(sizes[i])} triangles per copy)", g)
        fix_per_copy(n.children, starts, sizes)


def _remap(nodes, os_, oe, ns, ne, total, drawn_to: int | None = None):
    """Tree ranges index the original combined mesh; move them to the (maybe simplified) one.
    drawn_to: where, in the original mesh, the drawn copies end (the copies after it were dropped to
    fit the budget); a range past it is cut back, or removed, and its row says what was not drawn."""
    drawn_to = total if drawn_to is None else drawn_to
    same = len(os_) == len(ns) and np.array_equal(os_, ns) and np.array_equal(oe, ne)
    for n in nodes:
        if n.tris is not None:
            s, e = n.tris
            if not (0 <= s < e <= total):
                n.tris = None
            else:
                if e > drawn_to:
                    why = "over triangle budget" if s >= drawn_to else "some copies (over triangle budget)"
                    old = n.details.get("not drawn")
                    n.details["not drawn"] = f"{old}, {why}" if old else why
                if s >= drawn_to:
                    n.tris = None
                elif same:
                    n.tris = (s, min(e, drawn_to))
                else:
                    i0 = int(np.searchsorted(os_, s, "left"))
                    i1 = int(np.searchsorted(oe, e, "right")) - 1
                    n.tris = (int(ns[i0]), int(ne[i1])) if i0 <= i1 and i0 < len(ns) else None
        _remap(n.children, os_, oe, ns, ne, total, drawn_to)


# ---------------------------------------------------------------- writing

def node_dict(n: Node) -> dict:
    return {"name": n.name, "kind": n.kind, "type": n.type, "suppressed": n.suppressed, "hidden": n.hidden,
            "approx": n.approx, "count": n.count, "tris": list(n.tris) if n.tris is not None else None,
            "details": {str(k): str(v) for k, v in n.details.items()},
            "children": [node_dict(c) for c in n.children]}


def stl_bytes(tris: np.ndarray) -> bytes:
    t = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    rec = np.zeros(len(t), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    rec["normal"] = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 0)
    rec["v"] = t
    return b"termcad mesh".ljust(80, b"\0") + len(t).to_bytes(4, "little") + rec.tobytes()


def _png(image: np.ndarray) -> bytes:
    from PIL import Image
    nan = np.isnan(image)
    grey = np.clip(np.nan_to_num(image) * 255 + 0.5, 0, 255).astype(np.uint8)
    la = np.stack([grey, np.where(nan, 0, 255).astype(np.uint8)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(la, "LA").save(buf, "PNG")
    return buf.getvalue()


def manifest(b: Bundle) -> dict:
    meshes, instances, pos = [], [], 0
    for i, (name, t) in enumerate(b.meshes):
        meshes.append({"file": f"meshes/{i}.stl", "name": name, "triangles": int(len(t))})
        if i < len(b.origins) and b.origins[i]:
            meshes[-1]["from"] = b.origins[i]
    for m, mat in b.instances:
        n = len(b.meshes[m][1])
        instances.append({"mesh": int(m), "transform": [float(x) for x in np.asarray(mat).reshape(16)],
                          "tris": [pos, pos + n]})
        pos += n
    d = {"format": FORMAT, "version": VERSION, "file": b.file, "source": b.source, "units": "mm", "up": "Z",
         "note": b.note, "meshes": meshes, "instances": instances,
         "tree": [node_dict(n) for n in b.tree] if b.tree is not None else None,
         "warnings": list(b.warnings), "preview": "preview.png" if b.image is not None else None}
    if b.inputs:
        d["inputs"] = b.inputs
    return d


def write(b: Bundle, out, atomic: bool = True) -> Path:
    """Write the zip. atomic: to a temporary file in the same folder, then renamed over `out`."""
    out = Path(out)
    if atomic:
        fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
        os.close(fd)
    else:
        tmp = str(out)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr(JSON_NAME, json.dumps(manifest(b), ensure_ascii=False, separators=(",", ":")))
            for i, (_, t) in enumerate(b.meshes):
                zf.writestr(f"meshes/{i}.stl", stl_bytes(t))
            if b.image is not None:
                zf.writestr("preview.png", _png(b.image))
        if atomic:
            os.replace(tmp, out)
    except BaseException:
        if atomic:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    return out


# ---------------------------------------------------------------- reading

_BAD_NAME = re.compile(r"(^|/)\.\.(/|$)|^/|\\|^[A-Za-z]:|\x00")


def load(path) -> Model:
    path = Path(path)
    return to_model(read(path), path)


def read(path) -> Bundle:
    path = Path(path)
    name = path.name
    try:
        with zipfile.ZipFile(path) as zf:
            return _read(zf, name)
    except zipfile.BadZipFile as e:
        raise LoadError(f"{name}: not a valid .termcad file (damaged zip: {e}).") from None
    except RecursionError:
        raise LoadError(f"{name}: termcad.json is nested too deeply.") from None


def _bad(name: str, why: str):
    raise LoadError(f"{name}: not a valid .termcad file ({why}).")


def _read(zf: zipfile.ZipFile, name: str) -> Bundle:
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        _bad(name, f"{len(infos):,} entries, over {MAX_ENTRIES:,}")
    total = 0
    by_name = {}
    for i in infos:
        if _BAD_NAME.search(i.filename):
            _bad(name, f"unsafe entry name {i.filename[:80]!r}")
        if i.file_size > MAX_ENTRY:
            _bad(name, f"{i.filename} is {i.file_size:,} bytes, over the limit")
        if i.file_size and (i.compress_size == 0 or i.file_size / i.compress_size > MAX_RATIO):
            _bad(name, f"{i.filename} claims an impossible compression ratio")
        total += i.file_size
        by_name[i.filename] = i
    if total > MAX_TOTAL:
        _bad(name, f"contents are over {MAX_TOTAL >> 20:,} MB")

    def blob(entry: str, limit: int) -> bytes:
        info = by_name.get(entry)
        if info is None:
            _bad(name, f"missing {entry}")
        if info.file_size > limit:
            _bad(name, f"{entry} is too large")
        with zf.open(info) as f:
            data = f.read(limit + 1)
        if len(data) > limit or len(data) != info.file_size:
            _bad(name, f"{entry} is not the size it declares")
        return data

    try:
        d = json.loads(blob(JSON_NAME, MAX_JSON).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        _bad(name, f"termcad.json is not valid JSON: {e}")
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        _bad(name, "termcad.json is not a termcad manifest")
    ver = d.get("version")
    if not isinstance(ver, int) or ver < 1:
        _bad(name, "no format version")
    if ver > VERSION:
        raise LoadError(f"{name}: made by a newer termcad (format {ver}); this one reads format {VERSION}.")
    if d.get("units", "mm") != "mm" or d.get("up", "Z") != "Z":
        _bad(name, "units must be mm and up must be Z")

    meshes_d = _list(d.get("meshes"), name, "meshes", MAX_MESHES)
    meshes, mesh_tris, origins = [], 0, []
    for m in meshes_d:
        if not isinstance(m, dict) or not isinstance(m.get("file"), str):
            _bad(name, "a mesh has no file")
        data = blob(m["file"], MAX_ENTRY)
        t = _parse_stl(data, name, m["file"])
        mesh_tris += len(t)
        if mesh_tris > MAX_MESH_TRIS:
            _bad(name, f"meshes hold more than {MAX_MESH_TRIS:,} triangles")
        meshes.append((_text(m.get("name", "")), t))
        origins.append(_text(m.get("from", "")))

    instances = []
    for inst in _list(d.get("instances"), name, "instances", MAX_INSTANCES):
        if not isinstance(inst, dict):
            _bad(name, "bad instance")
        m = inst.get("mesh")
        if not isinstance(m, int) or isinstance(m, bool) or not 0 <= m < len(meshes):
            _bad(name, f"instance refers to mesh {m!r}, which is not in the file")
        try:
            mat = np.array(inst.get("transform"), dtype=np.float64).reshape(4, 4)
        except (TypeError, ValueError):
            _bad(name, "instance transform is not 16 numbers")
        if not np.isfinite(mat).all() or np.abs(mat).max() > MAX_COORD:
            _bad(name, "instance transform is not finite")
        mat[:3, 3], mat[3, 3] = 0.0, 1.0
        instances.append((m, mat))

    counter = [0]
    tree_d = d.get("tree")
    tree = None if tree_d is None else [_node(x, name, 1, counter) for x in _list(tree_d, name, "tree", MAX_NODES)]
    warnings = [_text(w) for w in _list(d.get("warnings", []), name, "warnings", 1000)]
    source = d.get("source") if d.get("source") in SOURCES else "direct"
    image = None
    prev = d.get("preview")
    if prev is not None:
        if not isinstance(prev, str):
            _bad(name, "bad preview name")
        image = _decode_png(blob(prev, 64 << 20), name)
    return Bundle(file=_text(d.get("file", "")), source=source, note=_text(d.get("note", "")), tree=tree,
                  warnings=warnings, meshes=meshes, instances=instances, image=image, origins=origins,
                  inputs=d.get("inputs") if isinstance(d.get("inputs"), list) else [])


def _list(v, name, what, cap) -> list:
    if v is None:
        return []
    if not isinstance(v, list):
        _bad(name, f"{what} is not a list")
    if len(v) > cap:
        _bad(name, f"more than {cap:,} {what}")
    return v


def _text(v) -> str:
    return (v if isinstance(v, str) else str(v))[:MAX_TEXT]


def _node(x, name: str, depth: int, counter: list) -> Node:
    if depth > MAX_DEPTH:
        _bad(name, f"tree is nested more than {MAX_DEPTH} levels deep")
    counter[0] += 1
    if counter[0] > MAX_NODES:
        _bad(name, f"tree has more than {MAX_NODES:,} rows")
    if not isinstance(x, dict):
        _bad(name, "tree row is not an object")
    tris = x.get("tris")
    rng = None
    if isinstance(tris, list) and len(tris) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in tris):
        rng = (tris[0], tris[1])
    count = x.get("count", 1)
    det = x.get("details") if isinstance(x.get("details"), dict) else {}
    kind = x.get("kind") if x.get("kind") in KINDS else "feature"
    return Node(name=_text(x.get("name", "")), kind=kind, type=_text(x.get("type", "")),
                suppressed=x.get("suppressed") is True, hidden=x.get("hidden") is True,
                approx=x.get("approx") is True,
                count=count if isinstance(count, int) and not isinstance(count, bool) and count >= 1 else 1,
                tris=rng, details={_text(k): _text(v) for k, v in list(det.items())[:200]},
                children=[_node(c, name, depth + 1, counter) for c in _list(x.get("children"), name, "children", MAX_NODES)])


def _parse_stl(data: bytes, name: str, entry: str) -> np.ndarray:
    n = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    if n < 0 or len(data) != 84 + 50 * n:
        _bad(name, f"{entry} is not a binary STL")
    rec = np.frombuffer(data, dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")], count=n, offset=84)
    t = rec["v"].astype(np.float64)
    if not np.isfinite(t).all() or (len(t) and np.abs(t).max() > MAX_COORD):
        _bad(name, f"{entry} has coordinates that are not finite")
    return t


def _decode_png(data: bytes, name: str) -> np.ndarray:
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as im:   # never guess (EPS runs gs)
            if im.format != "PNG" or im.width * im.height > MAX_PREVIEW_PIXELS:
                _bad(name, "preview is not a reasonable PNG")
            la = np.asarray(im.convert("LA"), dtype=np.float32)
    except LoadError:
        raise
    except Exception:
        _bad(name, "preview is not a readable PNG")
    out = la[..., 0] / 255
    out[la[..., 1] < 128] = math.nan
    return out
