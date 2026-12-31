"""Build synthetic SolidWorks files (newer record container) for tests. Writes only where told to."""
from __future__ import annotations

import struct
import zlib

SIG = b"\x14\x00\x06\x00\x08\x00"
NS = "http://www.solidworks.com/sw2003/schema"


def rot(name: bytes, r: int = 4) -> bytes:
    """Scramble a name the way SolidWorks does (rotate each byte left by r bits; real files use 4)."""
    return bytes(((b << r) | (b >> (8 - r))) & 0xFF for b in name) if r else name


def deflate(payload: bytes) -> bytes:
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(payload) + c.flush()


def record(name: str, payload: bytes, *, comp: int | None = None, unp: int | None = None,
           body: bytes | None = None, r: int = 4, extra: bytes = b"") -> bytes:
    """One record: 4 bytes of lead-in, marker, 8 bytes, sizes, name/extra lengths, name, extra, body."""
    body = deflate(payload) if body is None else body
    comp = len(body) if comp is None else comp
    unp = len(payload) if unp is None else unp
    nm = rot(name.encode(), r)
    head = b"\x54\x99\xd7\xda" + SIG + b"\x00" * 8 + struct.pack("<IIHH", comp, unp, len(nm), len(extra))
    return head + nm + extra + body


def container(*records: bytes, junk: bytes = b"\x00\x01\x02\x03" * 16) -> bytes:
    return junk + b"".join(r + junk for r in records)


def component_tree(models: list[dict], top: str, files: list[dict] | None = None) -> bytes:
    """models: [{"id", "name", "bbox": "6 numbers" | None, "refs": [{"name", "num", "model",
    "transform", "suppressed", "hidden"}]}]."""
    out = [f'<?xml version="1.0" encoding="UTF-8"?>\n<swSolidWorks xmlns="{NS}" swVersion="10000"><swHeader>']
    for f in files or []:
        out.append(f'<swFile id="{f["id"]}" swDocType="{f["type"]}" swPath="{f["path"]}"/>')
    out.append("</swHeader><swModelList>")
    for m in models:
        attrs = f'id="{m["id"]}" swName="{m["name"]}" swConfigurationName="Default"'
        if m.get("file"):
            attrs += f' swFileRef="{m["file"]}"'
        if m.get("bbox") is not None:
            attrs += f' swBoundingBox="{m["bbox"]}"'
        refs = m.get("refs") or []
        if not refs:
            out.append(f"<swModel {attrs}/>")
            continue
        out.append(f"<swModel {attrs}>")
        for r in refs:
            out.append(f'<swReference swName="{r["name"]}" swReferenceNumber="{r.get("num", 1)}" '
                       f'swModelRef="{r["model"]}" swSuppressed="{"YES" if r.get("suppressed") else "NO"}" '
                       f'swHidden="{"YES" if r.get("hidden") else "NO"}" '
                       f'swTransform="{r.get("transform", IDENTITY)}"/>')
        out.append("</swModel>")
    out.append(f'</swModelList><swConfigurationList><swConfiguration id="1" swName="Default" '
               f'swMostRecentConfiguration="YES" swModelRef="{top}"/></swConfigurationList></swSolidWorks>')
    return "".join(out).encode()


IDENTITY = "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"


def translate(x, y, z) -> str:
    return f"1 0 0 0 0 1 0 0 0 0 1 0 {x} {y} {z} 1"


def keywords(entries: list[str], name="Part1") -> bytes:
    return (b"\x86" + f'<?xml version="1.0" encoding="UTF-8"?>\n<Keywords id="1" Name="{name}">'
            .encode() + "".join(entries).encode() + b"</Keywords>")


def write(path, *records: bytes):
    path.write_bytes(container(*records))
    return path
