"""SolidWorks .sldprt/.sldasm, read-only.

Route 1 (Windows): an installed SolidWorks (COM) exports STL, cached on disk.
Route 2 (all platforms): read the file directly (partty.loaders.swfile, with caps):
- assemblies: swXmlContents/COMPINSTANCETREE lists every component with its bounding box and transform;
  components become boxes, or the .stl/.3mf of the same name beside the assembly (partty.assembly).
- parts: swXmlContents/KeyWords lists the features and sketches by name (no geometry), shown as the tree.
Route 3: the preview picture saved inside the file, as a flat image (parts, and assemblies whose
component tree can't be read or has nothing to draw).

The file is only ever opened for reading; nothing is written next to it.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

from partty import assembly
from partty.loaders import swfile
from partty.types import LoadError, Model, Node

PNG_SIG = b"\x89PNG\r\n\x1a\n"
RECORD_SIG = swfile.RECORD_SIG             # tail of the scrambled zip-like local header
MAX_PREVIEW = 20 * 1024 * 1024
MAX_COORD_M = 1e6                          # |coordinate| in metres above this is treated as damage

# SolidWorks API constants (swconst)
SW_DOC_PART, SW_DOC_ASSEMBLY = 1, 2
SW_OPEN_SILENT, SW_OPEN_READONLY = 1, 2
SW_SAVEAS_SILENT, SW_SAVEAS_COPY = 1, 2
SW_STL_BINARY, SW_STL_SHOW_INFO, SW_STL_ONE_FILE = 69, 70, 72   # swUserPreferenceToggle_e
SW_STL_UNITS, SW_MM = 211, 0                                    # swUserPreferenceIntegerValue_e, swLengthUnit_e

COMPONENT_TREE = "swXmlContents/COMPINSTANCETREE"
KEYWORDS = "swXmlContents/KeyWords"
NEEDS_SW_FEATURES = "Feature list needs SolidWorks"
NEEDS_SW_COMPONENTS = "Component tree needs SolidWorks"


def load(path) -> Model:
    """SolidWorks is Y-up; partty is Z-up. Turn geometry so SolidWorks' front view is partty's front."""
    model = _load(path)
    if model.tris is not None and len(model.tris):
        model.tris = y_up_to_z_up(model.tris)
    return model


def y_up_to_z_up(tris: np.ndarray) -> np.ndarray:
    """(x, y, z) Y-up -> (x, -z, y) Z-up: SolidWorks' +Z (toward the viewer from Front) becomes -Y."""
    t = np.asarray(tris, dtype=np.float64)
    return np.stack([t[..., 0], -t[..., 2], t[..., 1]], axis=-1)


def _load(path) -> Model:
    path = Path(path)
    swfile.check_file_size(path)
    is_asm = path.suffix.lower() == ".sldasm"
    reason, tris = "", None
    if sys.platform == "win32":
        try:
            tris = _load_3d(path)
        except Exception as e:   # anything goes wrong with COM: fall back to reading the file
            reason = f" (SolidWorks export failed: {e})"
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
                model = assembly.build(*defs, path, folder=path.parent)
                model.warnings[:0] = f.warnings
                if tris is not None:
                    return Model(path, tris=tris, note="3D exported through SolidWorks.",
                                 tree=_strip_geometry(model.tree), warnings=f.warnings)
                if len(model.tris):
                    return model
                tree, warnings = model.tree, model.warnings
        else:
            tree = f.xml(KEYWORDS, parse_keywords)
            if tree is None:
                tree = [Node(NEEDS_SW_FEATURES, kind="folder")]
        if tris is not None:
            return Model(path, tris=tris, note="3D exported through SolidWorks.", tree=tree,
                         warnings=f.warnings)
        warnings = f.warnings + [w for w in warnings if w not in f.warnings]
        image = _preview(f)
    finally:
        f.close()
    if image is None:
        raise LoadError(f"{path.name}: no 3D data or preview found{reason}. "
                        "Export STL or 3MF from SolidWorks to view it.")
    return Model(path, image=image, tree=tree, warnings=warnings,
                 note="Flat preview from the SolidWorks thumbnail — can't rotate. "
                      f"Export STL or 3MF for full 3D.{reason}")


def _strip_geometry(nodes):
    for n in nodes or []:
        n.tris, n.approx = None, False
        n.details.pop("geometry", None)
        n.details.pop("not drawn", None)
        _strip_geometry(n.children)
    return nodes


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
    "configurationmanager",
}
_NOT_FEATURES = {"Configuration", "Reference", "Note", "Dimension", "Keywords"}


def parse_keywords(root) -> list[Node]:
    """KeyWords -> flat feature list (sketches nested under the feature that consumes them, when the
    file says so with DissectableChildren). KeyWords holds names, types, dimensions; it has no
    suppression state and no explicit order: entries are sorted by internal id, which roughly follows
    creation order."""
    if root.tag != "Keywords":
        raise ValueError("not a KeyWords list")
    items = []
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
        kind = "sketch" if e.tag == "Sketch" and typ != "Origin" else "feature"
        node = Node(name, kind=kind, type="" if typ == "Sketch" else typ,
                    details={"id": str(fid), "order": "approximate (by internal id)"})
        dims = [f"{d.get('Name')} = {d.text.strip()}" for d in e.children if d.tag == "Dimension"]
        if dims:
            node.details["dimensions"] = ", ".join(dims[:40])
        kids = [k for k in e.get("DissectableChildren").split(",") if k.strip().lstrip("-").isdigit()]
        items.append((fid, node, [int(k) for k in kids]))
    items.sort(key=lambda t: t[0])
    by_id = {fid: node for fid, node, _ in items}
    parents = {fid for fid, _, kids in items if kids}
    moved = set()
    for fid, node, kids in items:
        for k in kids:
            if k != fid and k in by_id and k not in moved and k not in parents:
                node.children.append(by_id[k])
                moved.add(k)
    return [node for fid, node, _ in items if fid not in moved]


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
        with Image.open(io.BytesIO(blob)) as im:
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
        return Path(os.environ["LOCALAPPDATA"]) / "partty" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "partty"


def cache_key(path: Path) -> str:
    st = path.stat()
    text = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def merge_stls(folder: Path) -> np.ndarray:
    from partty.loaders.stl import load as load_stl
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".stl")
    if not files:
        raise RuntimeError("no STL was written")
    return np.concatenate([load_stl(p).tris for p in files]).astype(np.float64)


def _load_3d(path: Path) -> np.ndarray:
    cached = cache_dir() / f"{cache_key(path)}.npy"
    if cached.is_file():
        return np.load(cached)
    with tempfile.TemporaryDirectory(prefix="partty-") as tmp:
        _export_stl(path.resolve(), Path(tmp) / (path.stem + ".stl"))
        tris = merge_stls(Path(tmp))
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.save(cached, tris)
    except OSError:
        pass   # caching is best-effort
    return tris


def _export_stl(src: Path, out: Path) -> None:
    import pythoncom
    import win32com.client as wc

    def byref_int():
        return wc.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)

    pythoncom.CoInitialize()
    try:
        try:
            sw, started = wc.GetActiveObject("SldWorks.Application"), False
        except Exception:
            sw, started = wc.DispatchEx("SldWorks.Application"), True
            sw.Visible = False
        try:
            doc = sw.GetOpenDocumentByName(str(src))
            opened = doc is None
            if opened:
                kind = SW_DOC_ASSEMBLY if src.suffix.lower() == ".sldasm" else SW_DOC_PART
                errors, warnings = byref_int(), byref_int()
                doc = sw.OpenDoc6(str(src), kind, SW_OPEN_SILENT | SW_OPEN_READONLY, "", errors, warnings)
                if doc is None:
                    raise RuntimeError(f"could not open the file (error {errors.value})")
            try:
                toggles = {SW_STL_BINARY: True, SW_STL_SHOW_INFO: False, SW_STL_ONE_FILE: True}
                old_toggles = {k: sw.GetUserPreferenceToggle(k) for k in toggles}
                old_units = sw.GetUserPreferenceIntegerValue(SW_STL_UNITS)
                try:
                    for k, v in toggles.items():
                        sw.SetUserPreferenceToggle(k, v)
                    sw.SetUserPreferenceIntegerValue(SW_STL_UNITS, SW_MM)
                    errors, warnings = byref_int(), byref_int()
                    ok = doc.Extension.SaveAs(str(out), 0, SW_SAVEAS_SILENT | SW_SAVEAS_COPY,
                                              wc.VARIANT(pythoncom.VT_DISPATCH, None), errors, warnings)
                    if not ok:
                        raise RuntimeError(f"STL export failed (error {errors.value})")
                finally:
                    for k, v in old_toggles.items():
                        sw.SetUserPreferenceToggle(k, v)
                    sw.SetUserPreferenceIntegerValue(SW_STL_UNITS, old_units)
            finally:
                if opened:
                    sw.CloseDoc(doc.GetTitle())
        finally:
            if started:
                sw.ExitApp()
    finally:
        pythoncom.CoUninitialize()
