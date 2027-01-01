"""SolidWorks .sldprt/.sldasm, read-only.

Route 1 (Windows): an installed SolidWorks, through COM (pywin32):
- parts: the feature tree (FirstFeature / GetNextFeature, sub-features such as sketches, suppression)
  and the part's mesh, exported as an STL *copy* into the cache folder;
- assemblies: the component tree (GetComponents / GetChildren, Name2, suppression, visibility,
  Transform2) and one STL per unique part, placed per copy by termcad.assembly, at full detail. An assembly of more than BIG_ASSEMBLY components raises ConfirmNeeded unless
  load(..., convert_big=True).
  Documents are opened silent + read-only; ones the user already had open are only read, never closed;
  ones we opened are closed without saving. Nothing ever calls Save on a document.
  A stop request (termcad.stopping) is checked between COM calls; on a stop or any error the STL
  preferences are restored, the documents we opened are closed and a SolidWorks we started is exited
  (each step runs even if an earlier one fails), and a stop raises LoadError("Load cancelled.") rather
  than falling back to route 2.
  Results are cached as .termcad files (termcad.loaders.termcad_file) keyed by the files they came from.
  Any COM failure falls back to route 2, with a warning saying what failed.
Route 2 (all platforms): read the file directly (termcad.loaders.swfile, with caps):
- assemblies: swXmlContents/COMPINSTANCETREE lists every component with its bounding box and transform;
  components become boxes, or the .stl/.3mf of the same name beside the assembly (termcad.assembly).
- parts: swXmlContents/KeyWords lists the features and sketches by name (no geometry), shown as the tree.
Route 3: the preview picture saved inside the file, as a flat image (parts, and assemblies whose
component tree can't be read or has nothing to draw).

Every route produces a termcad_file.Bundle (unique meshes + per-copy transforms + tree), which is what
`termcad export` writes and what load() turns into a Model. Exports and the conversion cache hold every
triangle (up to the .termcad limit of termcad_file.MAX_MESH_TRIS, with a warning if that forces
simplification); the 150k-triangle drawing budget is applied only when drawing (to_model, or the
direct route's own assembly planner when viewing). Feature nodes carry details["icon"], one of
ICONS, for the tree panel.

The SolidWorks file is only ever opened for reading; nothing is written next to it.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from termcad import assembly, stopping
from termcad.loaders import termcad_file as pf
from termcad.loaders import swfile
from termcad.types import LoadError, Model, Node

PNG_SIG = b"\x89PNG\r\n\x1a\n"
RECORD_SIG = swfile.RECORD_SIG             # tail of the scrambled zip-like local header
MAX_PREVIEW = 20 * 1024 * 1024
# Previews are PNG, or a DIB we give a BMP header. Never let Pillow guess: its EPS plugin runs Ghostscript.
PREVIEW_FORMATS = ("PNG", "BMP", "DIB")
MAX_COORD_M = 1e6                          # |coordinate| in metres above this is treated as damage
BIG_ASSEMBLY = 200                         # components; more than this asks before converting
MAX_FEATURES = 20_000                      # features walked through COM
MAX_FEATURE_ROWS = 20_000                  # rows made from the file's own feature list (KeyWords)
MAX_SUB_DEPTH = 8
CACHE_VERSION = 2                          # 2: assemblies cached at full detail

# SolidWorks API constants (swconst)
SW_DOC_PART, SW_DOC_ASSEMBLY = 1, 2
SW_OPEN_SILENT, SW_OPEN_READONLY = 1, 2
SW_SAVEAS_SILENT, SW_SAVEAS_COPY = 1, 2
SW_STL_BINARY, SW_STL_SHOW_INFO, SW_STL_DONT_TRANSLATE, SW_STL_ONE_FILE = 69, 70, 71, 72  # swUserPreferenceToggle_e
SW_STL_UNITS, SW_MM = 211, 0                                    # swUserPreferenceIntegerValue_e, swLengthUnit_e
SW_THIS_CONFIGURATION = 1                                       # swInConfigurationOpts_e
SW_COMPONENT_SUPPRESSED = 0                                     # swComponentSuppressionState_e
SW_COMPONENT_HIDDEN = 0                                         # swComponentVisibilityState_e

COMPONENT_TREE = "swXmlContents/COMPINSTANCETREE"
KEYWORDS = "swXmlContents/KeyWords"
NEEDS_SW_FEATURES = "Feature list needs SolidWorks"
NEEDS_SW_COMPONENTS = "Component tree needs SolidWorks"

# row-vector (p' = [p 1] @ M): SolidWorks Y-up (x, y, z) -> termcad Z-up (x, -z, y)
Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


class ConfirmNeeded(LoadError):
    """Raised (Windows + SolidWorks only) before converting an assembly of more than BIG_ASSEMBLY
    components. Ask the user; on yes, load again with convert_big=True."""

    def __init__(self, message: str, count: int):
        super().__init__(message)
        self.count = count

    def __reduce__(self):
        return type(self), (str(self), self.count)


# ---------------------------------------------------------------- entry points

def load(path, convert_big: bool = False) -> Model:
    """Model in termcad's Z-up millimetres (SolidWorks' front view is termcad's front)."""
    path = Path(path)
    return pf.to_model(bundle(path, convert_big), path)


def _load(path, convert_big: bool = False) -> Model:
    """As load(), but triangles in SolidWorks' own Y-up coordinates."""
    m = load(path, convert_big)
    if m.tris is not None and len(m.tris):
        m.tris = z_up_to_y_up(m.tris)
    return m


def y_up_to_z_up(tris: np.ndarray) -> np.ndarray:
    """(x, y, z) Y-up -> (x, -z, y) Z-up: SolidWorks' +Z (toward the viewer from Front) becomes -Y."""
    t = np.asarray(tris, dtype=np.float64)
    return np.stack([t[..., 0], -t[..., 2], t[..., 1]], axis=-1)


def z_up_to_y_up(tris: np.ndarray) -> np.ndarray:
    t = np.asarray(tris, dtype=np.float64)
    return np.stack([t[..., 0], t[..., 2], -t[..., 1]], axis=-1)


def bundle(path, convert_big: bool = False, full: bool = False) -> pf.Bundle:
    """Meshes, placements, tree and warnings of a SolidWorks file, by the best route available.
    full: every triangle (for export), not fitted to the drawing budget. The SolidWorks route is always
    full detail (it is cached, and drawing applies the budget); full only changes the direct route."""
    path = Path(path)
    swfile.check_file_size(path)
    stopping.check()
    reason = ""
    if sys.platform == "win32" and _solidworks_installed():
        try:
            return _com_bundle(path, convert_big)
        except ConfirmNeeded:
            raise
        except Exception as e:   # anything goes wrong with COM: fall back to reading the file
            if stopping.stop_requested():
                raise LoadError("Load cancelled.") from None
            reason = f"SolidWorks export failed: {_why(e)}"
    b = _direct_bundle(path, reason, full)
    if reason:
        b.warnings.insert(0, f"{reason}; showing what the file itself holds")
        b.note += f" ({reason})"
    return b


def _solidworks_installed() -> bool:
    """SolidWorks has registered its COM class (so pywin32 alone, on a machine without it, changes nothing)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "SldWorks.Application\\CLSID"):
            return True
    except (ImportError, OSError):
        return False


def _why(e: BaseException) -> str:
    text = str(e).strip()
    return f"{type(e).__name__}: {text}" if not text or not isinstance(e, (RuntimeError, LoadError)) else text


def _direct_bundle(path: Path, reason: str = "", full: bool = False) -> pf.Bundle:
    is_asm = path.suffix.lower() == ".sldasm"
    try:
        f = swfile.open_file(path)
    except OSError as e:
        raise LoadError(f"{path.name}: cannot read file ({e.strerror or e}).") from None
    try:
        warnings: list[str] = []
        if is_asm:
            defs = f.xml(COMPONENT_TREE, parse_component_tree)
            if defs is None:
                tree = [Node(NEEDS_SW_COMPONENTS, kind="folder")]
            else:
                collect: dict = {}
                model = assembly.build(*defs, path, folder=path.parent, collect=collect,
                                       **({"budget": None, "max_unique": pf.MAX_MESH_TRIS} if full else {}))
                model.warnings[:0] = f.warnings
                if collect["instances"]:
                    return from_build(path, model, collect, defs[1], "direct")
                tree, warnings = model.tree, model.warnings
        else:
            tree = f.xml(KEYWORDS, parse_keywords)
            if tree is None:
                tree = [Node(NEEDS_SW_FEATURES, kind="folder")]
            tris, mesh_warnings = _display_from(f)
            mesh_warnings[:0] = tree_warnings(tree)
            if tris is not None:
                return pf.Bundle(path.name, "direct", note=DISPLAY_NOTE, tree=tree,
                                 warnings=f.warnings + mesh_warnings, meshes=[(path.stem, tris)],
                                 instances=[(0, Y_UP_TO_Z_UP.copy())])
            warnings = mesh_warnings
        warnings = f.warnings + [w for w in warnings if w not in f.warnings]
        image = _preview(f)
    finally:
        f.close()
    if image is None:
        why = f" ({reason})" if reason else ""
        raise LoadError(f"{path.name}: no 3D data or preview found{why}. "
                        "Export STL or 3MF from SolidWorks to view it.")
    return pf.Bundle(path.name, "direct", tree=tree, warnings=warnings, image=image,
                     note="Flat preview from the SolidWorks thumbnail — can't rotate. Export STL or 3MF for full 3D.")


DISPLAY_NOTE = ("3D from the display mesh SolidWorks saved in the file (experimental; "
                "for exact geometry export STL/3MF).")
MAX_OPEN_EDGE_CHECK = 2_000_000      # triangles; bigger meshes skip the closed-mesh check


def _display_from(f: swfile.SwFile) -> tuple[np.ndarray | None, list[str]]:
    """The newest Contents/DisplayLists copy that decodes to triangles (part coordinates, Y-up mm), and
    warnings about it. Never raises: a decoder failure is a warning and None."""
    from termcad.loaders import swtess
    warnings: list[str] = []
    try:
        for blob in f.stream(swtess.RECORD):
            tris, skipped = swtess.decode(blob)
            if not len(tris):
                continue
            if skipped:
                warnings.append(f"{skipped} face{'s' * (skipped != 1)} of the display mesh could not be read")
            if len(tris) <= MAX_OPEN_EDGE_CHECK:
                k = swtess.open_edges(tris)
                if k:
                    warnings.append(f"Display mesh is not closed ({k:,} open edge{'s' * (k != 1)})")
            return np.asarray(tris, dtype=np.float64), warnings
    except Exception as e:      # undocumented format: never let it break the load
        warnings.append(f"Display mesh could not be read ({_why(e)})")
    return None, warnings


def display_mesh(path) -> np.ndarray:
    """A part file's saved display mesh, in its own Y-up millimetres (used for assembly components)."""
    path = Path(path)
    try:
        f = swfile.open_file(path)
    except OSError as e:
        raise LoadError(f"{path.name}: cannot read file ({e.strerror or e}).") from None
    try:
        tris, _ = _display_from(f)
    finally:
        f.close()
    if tris is None:
        raise LoadError(f"{path.name}: no display mesh saved in the file")
    return tris


def from_build(path: Path, model: Model, collect: dict, parts: dict, source: str, note: str | None = None) -> pf.Bundle:
    """assembly.build's result -> unique meshes (part coordinates) + per-copy transforms (Z-up)."""
    index: dict[str, int] = {}
    meshes, instances, origins = [], [], []
    for key, world, _, _ in collect["instances"]:
        if key not in index:
            index[key] = len(meshes)
            meshes.append((parts[key].name, collect["geom"][key]))
            origins.append(collect.get("origin", {}).get(key, ""))
        instances.append((index[key], world @ Y_UP_TO_Z_UP))
    return pf.Bundle(path.name, source, note=model.note if note is None else note, tree=model.tree,
                     warnings=list(model.warnings), meshes=meshes, instances=instances, origins=origins)


# ---------------------------------------------------------------- tree icons

ICONS = ("extrude", "cut", "fillet", "chamfer", "hole", "pattern", "sketch", "other")
_TYPE_ICONS = {
    "extrude": {"extrusion", "boss", "bossthin", "base", "basebody", "extrude", "boss-extrude", "revolution",
                "revolutionthin", "sweep", "sweepthin", "blend", "blendthin", "netblend", "thicken",
                "multiboss-extrude"},
    "cut": {"cut", "cutthin", "ice", "revcut", "sweepcut", "blendcut", "cut-extrude", "thickencut", "netblendcut"},
    "fillet": {"fillet", "varfillet", "facefillet", "fullroundfillet"},
    "chamfer": {"chamfer"},
    "hole": {"holewzd", "hole", "advholewzd", "simplehole", "cosmeticthread", "holeseries", "holewizard",
             "hole thread", "holethread", "thread"},
    "pattern": {"lpattern", "cirpattern", "mirrorpattern", "curvepattern", "tablepattern", "sketchpattern",
                "fillpattern", "mirrorsolid", "dimpattern", "locallpattern", "localcirpattern", "varpattern"},
    "sketch": {"profilefeature", "3dprofilefeature", "sketch"},
}
_ICON_OF_TYPE = {t: cat for cat, ts in _TYPE_ICONS.items() for t in ts}
_HINTS = (("cut", "cut"), ("hole", "hole"), ("fillet", "fillet"), ("chamfer", "chamfer"),
          ("pattern", "pattern"), ("mirror", "pattern"), ("sketch", "sketch"), ("extrude", "extrude"),
          ("boss", "extrude"), ("revolve", "extrude"), ("sweep", "extrude"), ("loft", "extrude"))


def icon_category(type_name: str, name: str = "", kind: str = "feature") -> str:
    """SolidWorks type name (GetTypeName2, or a KeyWords Type such as "Extrusion") -> one of ICONS.
    KeyWords calls both bosses and cuts "Extrusion", so generic types also look at the feature name
    ("Cut-Extrude1")."""
    if kind == "sketch":
        return "sketch"
    t = (type_name or "").strip().lower()
    hit = _ICON_OF_TYPE.get(t)
    if hit and hit != "extrude":
        return hit
    n = (name or "").lower()
    for word, cat in _HINTS:          # the type itself first ("SweepCut"), then the name
        if word in t:
            return cat
    for word, cat in _HINTS:
        if n.startswith(word) or (word in ("cut", "hole") and word in n):
            return cat
    return hit or "other"


# ---------------------------------------------------------------- route 2: the file's own XML

def _floats(text: str, n: int) -> np.ndarray | None:
    try:
        v = np.array(text.split(), dtype=np.float64)
    except ValueError:
        return None
    if v.shape != (n,) or not np.isfinite(v).all() or np.abs(v).max(initial=0) > MAX_COORD_M:
        return None
    return v


def _bbox(text: str) -> np.ndarray | None:
    v = _floats(text, 6)
    if v is None:
        return None
    b = v.reshape(2, 3) * 1000.0                      # metres -> mm
    return np.sort(b, axis=0)


def _transform(text: str) -> np.ndarray | None:
    """swTransform: 16 numbers, a row-vector 4x4 (p' = [p 1] @ M): rotation in items 1-3, 5-7, 9-11,
    translation in items 13-15 (metres). Verified on transform-translation.SLDASM (offset 75, -50,
    -100 mm reproduces the assembly bbox) and transform-rotation.SLDASM (p @ R, not R @ p, reproduces
    the assembly bbox)."""
    v = _floats(text, 16)
    if v is None:
        return None
    m = v.reshape(4, 4).copy()
    m[:3, 3], m[3, 3] = 0.0, 1.0
    m[3, :3] *= 1000.0                                # metres -> mm
    return m


def parse_component_tree(root):
    """COMPINSTANCETREE -> (top AsmDef, {key: PartDef}, {key: AsmDef}). Each swModel is one file in one
    configuration; one with swReference children is an assembly, any other is a part."""
    if root.tag != "swSolidWorks":
        raise ValueError("not a SolidWorks component tree")
    files = {e.get("id"): e for e in root.iter("swFile")}
    parts, asms, referenced = {}, {}, set()
    for e in root.iter("swModel"):
        mid = e.get("id")
        if not mid:
            continue
        fe = files.get(e.get("swFileRef"))
        fpath = fe.get("swPath") if fe is not None else ""
        name = e.get("swName") or assembly.base_name(fpath) or f"model {mid}"
        if re.search(r"[\\/]", name):              # parts sometimes name themselves by full path
            name = assembly.base_name(name)
        config = e.get("swConfigurationName")
        refs = [c for c in e.children if c.tag == "swReference"]
        if refs:
            out = []
            for r in refs:
                rn = r.get("swName") or "component"
                num = r.get("swReferenceNumber")
                referenced.add(r.get("swModelRef"))
                out.append(assembly.Ref(name=f"{rn}-{num}" if num else rn, target=r.get("swModelRef"),
                                        transform=_transform(r.get("swTransform")),
                                        suppressed=r.get("swSuppressed").upper() == "YES",
                                        hidden=r.get("swHidden").upper() == "YES"))
            asms[mid] = assembly.AsmDef(mid, name, out, fpath, config)
        else:
            parts[mid] = assembly.PartDef(mid, name, _bbox(e.get("swBoundingBox")), fpath, config)
    if not asms:
        raise ValueError("no assembly in the component tree")
    top = None
    for c in root.iter("swConfiguration"):
        if c.get("swMostRecentConfiguration").upper() == "YES" and c.get("swModelRef") in asms:
            top = asms[c.get("swModelRef")]
            break
    if top is None:
        roots = [a for k, a in asms.items() if k not in referenced] or list(asms.values())
        top = roots[0]
    return top, parts, asms


# KeyWords entries that every document has (folders, lights, bodies, ...), not modelling features.
SYSTEM_TYPES = {
    "annotations", "ambient", "directional", "spotlight", "pointlight", "lights, cameras and scene",
    "sensors", "equations", "notes", "favorites", "history", "selection sets", "markups",
    "design binder", "comments", "detail folder", "solid bodies", "surface bodies",
    "solidworks materials", "exploded views", "live section planes", "mates", "sheet-metal master",
    "configurationmanager", "lights and cameras",
}
_NOT_FEATURES = {"Configuration", "Reference", "Note", "Dimension", "Keywords"}


# SolidWorks dimension text tokens; KeyWords stores the number without a unit, shown as stored
_MOD_SYMBOLS = {"DIAM": "⌀", "DEG": "°", "PLMI": "±", "SQUARE": "□", "CL": "℄", "RAD": "R"}
_MOD_RE = re.compile(r"<MOD-([A-Za-z0-9_-]+)>")


def dim_text(text: str) -> str:
    """'<MOD-DIAM>0.74' -> '⌀0.74'; any other <MOD-...> token loses its brackets ('<MOD-XYZ>1' -> 'XYZ 1')."""
    def sub(m):
        sym = _MOD_SYMBOLS.get(m.group(1).upper())
        return sym if sym is not None else m.group(1) + " "
    return _MOD_RE.sub(sub, (text or "").strip()).strip()


class _Rows(list):
    """A tree list that may have been cut: cut_from is the number of rows the file listed (0 if not cut)."""
    cut_from = 0


def _cut_text(rows) -> str:
    return f"Feature list cut to {MAX_FEATURE_ROWS:,} of {rows.cut_from:,} rows"


def tree_warnings(tree) -> list[str]:
    """The warning for a feature list parse_keywords had to cut, if it did."""
    return [_cut_text(tree)] if getattr(tree, "cut_from", 0) else []


def parse_keywords(root) -> list[Node]:
    """KeyWords -> flat feature list (sketches nested under the feature that consumes them, when the
    file says so with DissectableChildren). KeyWords holds names, types, dimensions; it has no
    suppression state and no explicit order: entries are sorted by internal id, which roughly follows
    creation order. At most MAX_FEATURE_ROWS rows (the first by id) are made; then a last row, and
    tree_warnings(), say how many the file listed."""
    if root.tag != "Keywords":
        raise ValueError("not a KeyWords list")
    found = []
    for e in root.children:
        if e.tag in _NOT_FEATURES:
            continue
        name = e.get("Name").strip()
        try:
            fid = int(e.get("id"))
        except ValueError:
            continue
        typ = e.get("Type") or e.tag
        if not name or typ.lower() in SYSTEM_TYPES:
            continue
        found.append((fid, name, typ, e))
    found.sort(key=lambda t: t[0])
    items = []
    for fid, name, typ, e in found[:MAX_FEATURE_ROWS]:
        kind = "sketch" if e.tag == "Sketch" and typ != "Origin" else "feature"
        node = Node(name, kind=kind, type="" if typ == "Sketch" else typ,
                    details={"icon": icon_category(typ, name, kind), "id": str(fid),
                             "order": "approximate (by internal id)"})
        dims = [f"{d.get('Name')} = {dim_text(d.text)}" for d in e.children if d.tag == "Dimension"]
        if dims:
            node.details["dimensions"] = ", ".join(dims[:40])
        kids = [k for k in e.get("DissectableChildren").split(",") if k.strip().lstrip("-").isdigit()]
        items.append((fid, node, [int(k) for k in kids]))
    by_id = {fid: node for fid, node, _ in items}
    parents = {fid for fid, _, kids in items if kids}
    moved = set()
    for fid, node, kids in items:
        for k in kids:
            if k != fid and k in by_id and k not in moved and k not in parents:
                node.children.append(by_id[k])
                moved.add(k)
    out = _Rows(node for fid, node, _ in items if fid not in moved)
    if len(found) > MAX_FEATURE_ROWS:
        out.cut_from = len(found)
        out.append(Node(_cut_text(out), kind="folder"))
    return out


# ---------------------------------------------------------------- route 2: thumbnail

def _preview(f: swfile.SwFile) -> np.ndarray | None:
    blobs = _ole_previews(f.data) if f.kind == "ole" else _record_previews(f)
    for blob in blobs:
        image = _decode(blob)
        if image is not None:
            return image
    return None


def _record_previews(f: swfile.SwFile):
    """Yield PNGs found in records named like 'Preview' in newer files, in file order. Their sizes are
    often not filled in, so the body is inflated as a stream, at most MAX_PREVIEW bytes."""
    data = f.data
    recs = sorted((r for name, rs in f.records().items() if "preview" in name.lower() for r in rs),
                  key=lambda r: r.pos)
    for rec in recs:
        if rec.unp > MAX_PREVIEW:
            continue
        end = rec.start + rec.comp if 0 < rec.comp and rec.start + rec.comp <= len(data) else len(data)
        try:  # inflate a few bytes first, so non-image records cost almost nothing
            d = zlib.decompressobj(-15)
            with memoryview(data) as mv:
                body = mv[rec.start:end]
                head = d.decompress(body, 64)
                at = head.find(PNG_SIG)
                if at >= 0:
                    blob = head[at:] + d.decompress(d.unconsumed_tail, MAX_PREVIEW)
                    del body
                    yield blob
                else:
                    del body
        except zlib.error:
            pass


def _ole_previews(data: bytes):
    """Yield the streams named like 'preview' in older OLE compound files, PNG ones first.

    Real files hold 'PreviewPNG' (a PNG) and 'Preview' (uint32 length + 8-bit DIB, worse quality).
    """
    import olefile
    try:
        ole = olefile.OleFileIO(data)
    except Exception:   # olefile raises assorted errors on damaged files
        return
    with ole:
        names = [e for e in ole.listdir() if "preview" in "/".join(e).lower()]
        for entry in sorted(names, key=lambda e: "png" not in "/".join(e).lower()):
            try:
                blob = ole.openstream(entry).read()
            except Exception:
                continue
            yield blob
            if len(blob) > 4 and struct.unpack_from("<I", blob)[0] == len(blob) - 4:
                blob = blob[4:]
            yield _with_bmp_header(blob)


def _with_bmp_header(dib: bytes) -> bytes:
    """Prepend a BITMAPFILEHEADER to a bare DIB (BITMAPINFOHEADER + palette + pixels)."""
    if len(dib) < 40:
        return dib
    header_size, _, _, _, bits, compression, _, _, _, colors_used = struct.unpack_from("<IiiHHIIiiI", dib)
    if header_size not in (12, 40, 52, 56, 108, 124):
        return dib
    if header_size == 12:
        bits = struct.unpack_from("<H", dib, 10)[0]
    palette = colors_used or (1 << bits if bits <= 8 else 0)
    masks = 12 if header_size == 40 and compression == 3 else 0
    offset = 14 + header_size + masks + palette * (3 if header_size == 12 else 4)
    return b"BM" + struct.pack("<IHHI", 14 + len(dib), 0, 0, offset) + dib


def _decode(blob: bytes) -> np.ndarray | None:
    from PIL import Image
    try:
        with Image.open(io.BytesIO(blob), formats=PREVIEW_FORMATS) as im:
            if im.width * im.height > 64_000_000:   # a few bytes of PNG can claim a huge canvas
                return None
            im.draft("RGB", (1024, 1024))
            im = im.convert("RGBA")
            im.thumbnail((1024, 1024))
            rgba = np.asarray(im, dtype=np.float32) / 255
    except Exception:   # Pillow raises many types on bad data
        return None
    return _to_brightness(rgba)


def _to_brightness(rgba: np.ndarray, tol: float = 0.06) -> np.ndarray | None:
    """Greyscale, background (corner colour or transparent) to NaN, crop, stretch contrast."""
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    corners = rgb[[0, 0, -1, -1], [0, -1, 0, -1]]
    corner = np.median(corners, axis=0)
    background = (alpha < 0.5) | (np.abs(rgb - corner).max(axis=-1) <= tol)
    rows, cols = np.nonzero(~background)
    if rows.size == 0:
        return None
    sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    grey, background = grey[sl], background[sl]
    lo, hi = np.percentile(grey[~background], [2, 98])
    out = np.clip((grey - lo) / (hi - lo), 0, 1) if hi - lo > 1e-6 else np.full(grey.shape, 0.8)
    out[background] = np.nan
    return out


# ---------------------------------------------------------------- route 1: SolidWorks COM

def cache_dir() -> Path:
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "termcad" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "termcad"


def cache_key(path: Path, extra: str = "") -> str:
    st = path.stat()
    text = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{extra}"
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def merge_stls(folder: Path) -> np.ndarray:
    from termcad.loaders.stl import load as load_stl
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".stl")
    if not files:
        raise RuntimeError("no STL was written")
    return np.concatenate([load_stl(p).tris for p in files]).astype(np.float64)


def _stat(path) -> dict:
    p = Path(path)
    try:
        st = p.stat()
        return {"path": str(p.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {"path": str(p), "size": -1, "mtime_ns": -1}


def _cache_file(path: Path) -> Path:
    return cache_dir() / f"{cache_key(path, f'v{CACHE_VERSION}')}.termcad"


def _cached(path: Path) -> pf.Bundle | None:
    """A previous conversion, if every file it was made from is unchanged."""
    try:
        c = _cache_file(path)
        if not c.is_file():
            return None
        b = pf.read(c)
    except (OSError, LoadError):
        return None
    if not b.inputs or any(_stat(i.get("path", "")) != i for i in b.inputs if isinstance(i, dict)):
        return None
    b.inputs = []
    return b


def _store(path: Path, b: pf.Bundle) -> None:
    try:
        c = _cache_file(path)
        c.parent.mkdir(parents=True, exist_ok=True)
        pf.write(b, c)
    except OSError:
        pass   # caching is best-effort
    b.inputs = []


class _Com:
    """The two pywin32 modules, imported only on demand (tests replace them with fakes)."""

    def __init__(self):
        import pythoncom
        import win32com.client as wc
        self.pythoncom, self.wc = pythoncom, wc

    def byref_int(self):
        return self.wc.VARIANT(self.pythoncom.VT_BYREF | self.pythoncom.VT_I4, 0)

    def nothing(self):
        return self.wc.VARIANT(self.pythoncom.VT_DISPATCH, None)


def _quietly(fn, *args) -> None:
    """A clean-up call that must not stop the other clean-up steps or hide the error being raised."""
    try:
        fn(*args)
    except Exception:
        pass


@contextmanager
def _solidworks():
    """The running SolidWorks, or a new hidden one that is exited afterwards (also on a stop or error;
    one that was already running is never exited)."""
    com = _Com()
    com.pythoncom.CoInitialize()
    try:
        try:
            app, started = com.wc.GetActiveObject("SldWorks.Application"), False
        except Exception:
            stopping.check()
            app, started = com.wc.DispatchEx("SldWorks.Application"), True
        try:
            if started:
                app.Visible = False
            yield app, com
        finally:
            if started:
                _quietly(app.ExitApp)
    finally:
        _quietly(com.pythoncom.CoUninitialize)


@contextmanager
def _opened(app, com: _Com, path: Path):
    """The document, opened silent + read-only unless the user already has it open. Only a document
    opened here is closed afterwards (CloseDoc never saves); an open one is only read."""
    src = str(path.resolve())
    stopping.check()
    doc = app.GetOpenDocumentByName(src)
    opened = doc is None
    if opened:
        kind = SW_DOC_ASSEMBLY if path.suffix.lower() == ".sldasm" else SW_DOC_PART
        errors, warnings = com.byref_int(), com.byref_int()
        doc = app.OpenDoc6(src, kind, SW_OPEN_SILENT | SW_OPEN_READONLY, "", errors, warnings)
        if doc is None:
            raise RuntimeError(f"could not open {path.name} (error {getattr(errors, 'value', '?')})")
    try:
        yield doc
    finally:
        if opened:
            _quietly(lambda: app.CloseDoc(doc.GetTitle()))


@contextmanager
def _stl_prefs(app):
    """Binary, millimetres, one file, untranslated (part coordinates kept), no dialog; restored after."""
    toggles = {SW_STL_BINARY: True, SW_STL_SHOW_INFO: False, SW_STL_ONE_FILE: True, SW_STL_DONT_TRANSLATE: True}
    old_toggles = {k: app.GetUserPreferenceToggle(k) for k in toggles}
    old_units = app.GetUserPreferenceIntegerValue(SW_STL_UNITS)
    try:
        for k, v in toggles.items():
            app.SetUserPreferenceToggle(k, v)
        app.SetUserPreferenceIntegerValue(SW_STL_UNITS, SW_MM)
        yield
    finally:                                    # every one, even if another fails
        for k, v in old_toggles.items():
            _quietly(app.SetUserPreferenceToggle, k, v)
        _quietly(app.SetUserPreferenceIntegerValue, SW_STL_UNITS, old_units)


def _export_doc(com: _Com, doc, name: str) -> np.ndarray:
    """STL copy of a document (SaveAs with the Copy flag: the document itself is untouched and keeps
    its own file name), written into a fresh folder in the cache, read back, folder removed."""
    base = cache_dir() / "export"
    base.mkdir(parents=True, exist_ok=True)
    stopping.check()
    with tempfile.TemporaryDirectory(prefix="termcad-", dir=base) as tmp:
        out = Path(tmp) / ((re.sub(r"[^\w.-]+", "_", name) or "part") + ".stl")
        errors, warnings = com.byref_int(), com.byref_int()
        ok = doc.Extension.SaveAs(str(out), 0, SW_SAVEAS_SILENT | SW_SAVEAS_COPY, com.nothing(), errors, warnings)
        if not ok:
            raise RuntimeError(f"STL export failed (error {getattr(errors, 'value', '?')})")
        return merge_stls(Path(tmp))


def _com_bundle(path: Path, convert_big: bool) -> pf.Bundle:
    cached = _cached(path)
    if cached is not None:
        return cached
    is_asm = path.suffix.lower() == ".sldasm"
    with _solidworks() as (app, com):
        with _opened(app, com, path) as doc:
            stopping.check()
            if is_asm:
                n = component_count(doc)
                if n > BIG_ASSEMBLY and not convert_big:
                    raise ConfirmNeeded(f"{path.name} has {n:,} components. Convert it through SolidWorks? "
                                        "This can take a while.", n)
                b = _com_assembly(app, com, doc, path)
            else:
                b = _com_part(app, com, doc, path)
    fit_file_limit(b)
    _store(path, b)
    return b


def component_count(doc) -> int:
    try:
        return int(doc.GetComponentCount(False))
    except Exception:
        return len(_seq(doc.GetComponents(False)))


def _seq(v) -> list:
    if v is None:
        return []
    try:
        return list(v)
    except TypeError:
        return [v]


# ---- parts: the feature tree

# GetTypeName2 of the folders and items every document has (the direct reader skips the same ones)
SYSTEM_TYPENAMES = {
    "historyfolder", "sensorfolder", "docsfolder", "detailcabinet", "surfacebodyfolder", "solidbodyfolder",
    "envfolder", "inkmarkupfolder", "eqnfolder", "materialfolder", "commentsfolder", "favoritefolder",
    "selectionsetfolder", "matereferencegroupfolder", "explodelineprofilefolder", "blockfolder",
    "camerafolder", "ambientlight", "directionlight", "pointlight", "spotlight", "livesectionplanefolder",
    "displaystatefolder", "gridfeature", "annotationfolder", "notesfolder", "markupfolder",
    "attributefolder", "cutlistfolder", "subweldfolder", "subatomfolder", "sheetmetalfolder",
    "flatpatternfolder", "tabandslotfolder", "configbuilderfolder", "mategroup",
}
SKETCH_TYPENAMES = {"profilefeature", "3dprofilefeature"}


def _feat_suppressed(feat) -> bool:
    try:
        r = feat.IsSuppressed2(SW_THIS_CONFIGURATION, None)
        r = _seq(r) if not isinstance(r, bool) else [r]
        if r:
            return bool(r[0])
    except Exception:
        pass
    try:
        return bool(feat.IsSuppressed())
    except Exception:
        return False


def _feature_node(feat) -> Node | None:
    name = str(feat.Name or "").strip()
    typ = str(feat.GetTypeName2() or "")
    if not name or typ.lower() in SYSTEM_TYPENAMES or name.lower() in SYSTEM_TYPES:
        return None
    t = typ.lower()
    kind = "sketch" if t in SKETCH_TYPENAMES else "folder" if t == "ftrfolder" or t.endswith("folder") else "feature"
    sup = _feat_suppressed(feat)
    return Node(name, kind=kind, type=typ, suppressed=sup,
                details={"icon": icon_category(typ, name, kind), "suppressed": "yes" if sup else "no"})


def _sub_features(feat, depth: int, budget: list) -> list[Node]:
    out: list[Node] = []
    if depth > MAX_SUB_DEPTH:
        return out
    sub = feat.GetFirstSubFeature()
    while sub is not None and budget[0] > 0:
        stopping.check()
        budget[0] -= 1
        node = _feature_node(sub)
        if node is not None:
            node.children = _sub_features(sub, depth + 1, budget)
            out.append(node)
        sub = sub.GetNextSubFeature()
    return out


def feature_tree(doc) -> list[Node]:
    """FirstFeature / GetNextFeature in tree order; GetFirstSubFeature / GetNextSubFeature for what each
    one absorbs (a sketch under its extrude). The top-level walk also visits absorbed features, so any
    feature that is some other feature's sub-feature is shown only under it."""
    feats = []
    f = doc.FirstFeature()
    while f is not None and len(feats) < MAX_FEATURES:
        stopping.check()
        feats.append(f)
        f = f.GetNextFeature()
    budget = [MAX_FEATURES]
    items = []
    for f in feats:
        node = _feature_node(f)
        if node is None:
            continue
        node.children = _sub_features(f, 1, budget)
        items.append(node)
    nested: set[str] = set()

    def mark(nodes):
        for n in nodes:
            nested.add(n.name)
            mark(n.children)

    for n in items:
        mark(n.children)
    return [n for n in items if n.name not in nested]


def _com_part(app, com: _Com, doc, path: Path) -> pf.Bundle:
    warnings: list[str] = []
    try:
        tree = feature_tree(doc)
    except Exception as e:
        stopping.check()
        tree = None
        warnings.append(f"Could not read the feature tree through SolidWorks ({_why(e)}); "
                        "showing the file's own list")
    if tree is None:
        tree = _file_features(path)
        warnings += tree_warnings(tree)
    with _stl_prefs(app):
        tris = _export_doc(com, doc, path.stem)
    return pf.Bundle(path.name, "solidworks", note="3D exported through SolidWorks.", tree=tree,
                     warnings=warnings, meshes=[(path.stem, tris)], instances=[(0, Y_UP_TO_Z_UP.copy())],
                     inputs=[_stat(path)])


def _file_features(path: Path) -> list[Node]:
    try:
        f = swfile.open_file(path)
        try:
            tree = f.xml(KEYWORDS, parse_keywords)
        finally:
            f.close()
    except OSError:
        tree = None
    return tree if tree is not None else [Node(NEEDS_SW_FEATURES, kind="folder")]


# ---- assemblies: the component tree

def _com_transform(comp) -> np.ndarray | None:
    """Transform2.ArrayData: 9 rotation, 3 translation (metres), scale, 3 unused; row-vector, relative
    to the top-level assembly."""
    try:
        a = np.array(_seq(comp.Transform2.ArrayData)[:13], dtype=np.float64)
    except Exception:
        return None
    if a.shape != (13,) or not np.isfinite(a).all() or np.abs(a[9:12]).max() > MAX_COORD_M:
        return None
    m = np.eye(4)
    m[:3, :3] = a[:9].reshape(3, 3) * (a[12] if a[12] > 0 else 1.0)
    m[3, :3] = a[9:12] * 1000.0
    return m


def _comp_suppressed(comp) -> bool:
    try:
        return bool(comp.IsSuppressed())
    except Exception:
        pass
    try:
        return int(comp.GetSuppression()) == SW_COMPONENT_SUPPRESSED
    except Exception:
        return False


def _comp_hidden(comp) -> bool:
    try:
        return int(comp.Visible) == SW_COMPONENT_HIDDEN
    except Exception:
        return False


class _Walk:
    def __init__(self):
        self.parts: dict[str, assembly.PartDef] = {}
        self.asms: dict[str, assembly.AsmDef] = {}
        self.need: dict[str, object] = {}       # part key -> a component that holds it
        self.stems: set[str] = set()
        self.files: set[str] = set()
        self.count = 0
        self.skipped = 0

    def stem(self, file: str, name: str) -> str:
        base = re.sub(r"[^\w.-]+", "_", assembly.base_name(file) if file else name) or "part"
        s, i = base, 1
        while s.lower() in self.stems:
            i += 1
            s = f"{base}~{i}"
        self.stems.add(s.lower())
        return s

    def refs(self, comps, parent_world: np.ndarray | None, depth: int) -> list[assembly.Ref]:
        if depth > assembly.MAX_DEPTH:
            raise LoadError(f"assembly is nested more than {assembly.MAX_DEPTH} levels deep.")
        out = []
        for comp in comps:
            stopping.check()
            if self.count >= assembly.MAX_COMPONENTS:
                self.skipped += 1
                continue
            self.count += 1
            out.append(self.ref(comp, parent_world, depth))
        return out

    def ref(self, comp, parent_world, depth) -> assembly.Ref:
        name = str(comp.Name2 or "component").split("/")[-1]
        suppressed, hidden = _comp_suppressed(comp), _comp_hidden(comp)
        world = _com_transform(comp)
        local = None
        if world is not None and parent_world is not None:
            local = world @ np.linalg.inv(parent_world)
        try:
            file = str(comp.GetPathName() or "")
        except Exception:
            file = ""
        try:
            config = str(comp.ReferencedConfiguration or "")
        except Exception:
            config = ""
        if file:
            self.files.add(file)
        key = f"{file.lower()}|{config}" if file else f"?{name}"
        children = _seq(comp.GetChildren()) if not suppressed else []
        if file.lower().endswith(".sldasm") or children:
            a = self.asms.get(key)
            if a is None:
                a = self.asms[key] = assembly.AsmDef(key, assembly.base_name(file) or name, [], file, config)
            if not a.refs and children:
                a.refs = self.refs(children, world, depth + 1)
        else:
            if key not in self.parts:
                self.parts[key] = assembly.PartDef(key, self.stem(file, name), None, file, config)
            if not suppressed and key not in self.need:
                self.need[key] = comp
        return assembly.Ref(name=name, target=key, transform=local, suppressed=suppressed, hidden=hidden)


def _part_tris(app, com: _Com, comp, part: assembly.PartDef) -> np.ndarray:
    """A part's mesh in its own coordinates: from the cache, or exported (STL copy) from the component's
    document, or from the part file opened silent + read-only (lightweight / unloaded components)."""
    file = Path(part.file) if part.file else None
    cached = None
    if file is not None:
        try:
            cached = cache_dir() / "parts" / f"{cache_key(file, f'{part.config}|v{CACHE_VERSION}')}.stl"
            if cached.is_file():
                from termcad.loaders.stl import load as load_stl
                return load_stl(cached).tris
        except (OSError, LoadError):
            cached = None
    doc = None
    try:
        doc = comp.GetModelDoc2()
    except Exception:
        doc = None
    if doc is not None:
        tris = _export_doc(com, doc, part.name)
    elif file is not None:
        with _opened(app, com, file) as d:
            tris = _export_doc(com, d, part.name)
    else:
        raise RuntimeError("component has no model file")
    if cached is not None:
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=cached.parent, suffix=".tmp")
            with os.fdopen(fd, "wb") as fh:
                fh.write(pf.stl_bytes(tris))
            os.replace(tmp, cached)
        except OSError:
            pass
    return tris


def _com_assembly(app, com: _Com, doc, path: Path) -> pf.Bundle:
    w = _Walk()
    try:
        config = str(doc.ConfigurationManager.ActiveConfiguration.Name or "")
    except Exception:
        config = ""
    top = assembly.AsmDef("<top>", path.stem, [], str(path), config)
    top.refs = w.refs(_seq(doc.GetComponents(True)), np.eye(4), 1)
    warnings: list[str] = []
    failed: list[str] = []
    base = cache_dir() / "export"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="termcad-stage-", dir=base) as stage:
        with _stl_prefs(app):
            for key, comp in w.need.items():
                part = w.parts[key]
                stopping.check()
                try:
                    tris = _part_tris(app, com, comp, part)
                except Exception as e:
                    stopping.check()            # a stop is not a failed part
                    failed.append(f"{assembly.base_name(part.file) or part.name} ({_why(e)})")
                    continue
                if not len(tris):
                    failed.append(f"{part.name} (no triangles)")
                    continue
                v = tris.reshape(-1, 3)
                part.bbox = np.stack([v.min(0), v.max(0)])
                (Path(stage) / f"{part.name}.stl").write_bytes(pf.stl_bytes(tris))
        collect: dict = {}
        model = assembly.build(top, w.parts, w.asms, path, folder=Path(stage), collect=collect,
                               budget=None, max_unique=pf.MAX_MESH_TRIS)
    if failed:
        warnings.append(f"Could not export {len(failed)} part{'s' * (len(failed) != 1)} through SolidWorks: "
                        + "; ".join(failed[:10]) + (" …" if len(failed) > 10 else ""))
    if w.skipped:
        warnings.append(f"Assembly has more than {assembly.MAX_COMPONENTS:,} components; "
                        f"{w.skipped:,} more are not listed or drawn")
    model.warnings = [x for x in model.warnings if not x.startswith("Components are approximate boxes")] + warnings
    n = w.count
    note = f"Assembly: {n:,} component{'s' * (n != 1)}, 3D exported through SolidWorks."
    b = from_build(path, model, collect, w.parts, "solidworks", note)
    b.inputs = [_stat(path)] + [_stat(f) for f in sorted(w.files)]
    return b


# ---------------------------------------------------------------- termcad export (runs in the sandbox child)

def fit_file_limit(b: pf.Bundle, limit: int | None = None) -> None:
    """Simplify the bundle's meshes (in place, with a warning) if together they hold more triangles than
    a .termcad file may (termcad_file.MAX_MESH_TRIS); otherwise leave every triangle as it is."""
    limit = pf.MAX_MESH_TRIS if limit is None else limit
    total = sum(len(t) for _, t in b.meshes)
    if total <= limit:
        return
    f = limit / total

    def ranges():
        sizes = np.array([len(b.meshes[m][1]) for m, _ in b.instances], dtype=np.int64)
        end = np.cumsum(sizes)
        return end - sizes, end

    old_start, old_end = ranges()
    b.meshes = [(name, assembly.simplify(np.asarray(t, np.float64), max(assembly.BOX_TRIS, int(len(t) * f))))
                for name, t in b.meshes]
    if b.tree is not None:          # tree ranges index the combined mesh: move them to the smaller one
        new_start, new_end = ranges()
        pf._remap(b.tree, old_start, old_end, new_start, new_end, int(old_end[-1]) if len(old_end) else 0)
        pf.fix_per_copy(b.tree, new_start, new_end - new_start)
    b.warnings.append(f"Meshes simplified from {total:,} to {sum(len(t) for _, t in b.meshes):,} triangles "
                      f"(a .termcad file holds at most {limit:,})")


def export_target(path, out: str, convert_big: bool = False) -> Model:
    """Write the .termcad for `path` to `out` (the parent renames it into place). Returns a Model holding
    only a summary: note = JSON {"source", "meshes", "instances", "triangles"}, and the warnings."""
    path = Path(path)
    b = bundle(path, convert_big, full=True)
    fit_file_limit(b)
    pf.write(b, out, atomic=False)
    tris = sum(len(b.meshes[m][1]) for m, _ in b.instances)
    summary = {"source": b.source, "meshes": len(b.meshes), "instances": len(b.instances), "triangles": tris,
               "preview": b.image is not None}
    return Model(path, note=json.dumps(summary), warnings=list(b.warnings))
