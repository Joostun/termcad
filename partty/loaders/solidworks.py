"""SolidWorks .sldprt/.sldasm: real 3D through SolidWorks itself (Windows), else the embedded thumbnail.

The formats are closed. Route 1 asks an installed SolidWorks (COM) to export STL, cached on disk.
Route 2 pulls the preview picture saved inside the file and returns it as a flat image.
"""
from __future__ import annotations

import hashlib
import io
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

from partty.types import LoadError, Model

PNG_SIG = b"\x89PNG\r\n\x1a\n"
RECORD_SIG = b"\x14\x00\x06\x00\x08\x00"   # tail of the scrambled zip-like local header
MAX_PREVIEW = 20 * 1024 * 1024

# SolidWorks API constants (swconst)
SW_DOC_PART, SW_DOC_ASSEMBLY = 1, 2
SW_OPEN_SILENT, SW_OPEN_READONLY = 1, 2
SW_SAVEAS_SILENT, SW_SAVEAS_COPY = 1, 2
SW_STL_BINARY, SW_STL_SHOW_INFO, SW_STL_ONE_FILE = 69, 70, 72   # swUserPreferenceToggle_e
SW_STL_UNITS, SW_MM = 211, 0                                    # swUserPreferenceIntegerValue_e, swLengthUnit_e


def load(path) -> Model:
    path = Path(path)
    reason = ""
    if sys.platform == "win32":
        try:
            return Model(path, tris=_load_3d(path), note="3D exported through SolidWorks.")
        except Exception as e:   # anything goes wrong with COM: fall back to the preview
            reason = f" (SolidWorks export failed: {e})"
    try:
        data = path.read_bytes()
    except OSError as e:
        raise LoadError(f"{path.name}: cannot read file ({e.strerror or e}).") from None
    image = _preview(data)
    if image is None:
        raise LoadError(f"{path.name}: no 3D data or preview found{reason}. "
                        "Export STL or 3MF from SolidWorks to view it.")
    return Model(path, image=image,
                 note="Flat preview from the SolidWorks thumbnail — can't rotate. "
                      f"Export STL or 3MF for full 3D.{reason}")


# ---------------------------------------------------------------- route 2: thumbnail

def _preview(data: bytes) -> np.ndarray | None:
    blobs = _ole_previews(data) if data[:4] == b"\xd0\xcf\x11\xe0" else _record_previews(data)
    for blob in blobs:
        image = _decode(blob)
        if image is not None:
            return image
    return None


def _record_previews(data: bytes):
    """Yield PNGs found in the deflated zip-like records of newer files."""
    pos = data.find(RECORD_SIG)
    while pos >= 0:
        if pos + 26 <= len(data):
            name_len, extra_len = struct.unpack_from("<HH", data, pos + 22)
            start = pos + 26 + name_len + extra_len
            try:  # inflate a few bytes first, so false matches and non-image records cost almost nothing
                d = zlib.decompressobj(-15)
                head = d.decompress(memoryview(data)[start:], 64)
                at = head.find(PNG_SIG)
                if at >= 0:
                    yield head[at:] + d.decompress(d.unconsumed_tail, MAX_PREVIEW)
            except zlib.error:
                pass
        pos = data.find(RECORD_SIG, pos + 1)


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
