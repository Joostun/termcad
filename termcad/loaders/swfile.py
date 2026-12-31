"""Read the parts of a SolidWorks file we can understand, without SolidWorks, with hard caps.

Two containers exist:
- newer files: zip-like records. Each starts with the marker 14 00 06 00 08 00; from the marker the
  compressed size is uint32 at +14, the unpacked size uint32 at +18, the name length uint16 at +22, the
  extra length uint16 at +24, the name at +26 (its bytes bit-rotated: real files use a nibble swap),
  then a raw-deflate body. Many marker hits are not records (or are stale copies that no longer
  inflate): those are skipped.
- older files: OLE compound files. Streams named "...__ZLB" hold a 16-byte GUID, uint32 unpacked size,
  uint32 compressed size, then a zlib stream.

Every size is checked before anything is inflated, and inflation never produces more than the record
declares (so a decompression bomb stops at its declared size, which itself is capped). The file is only
ever opened for reading.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path
from xml.parsers import expat

from termcad.types import LoadError

GB, MB = 1 << 30, 1 << 20

# ---- caps (all checked before the work they bound)
MAX_FILE_BYTES = 2 * GB          # bigger files are refused before reading
MAX_RECORD_BYTES = 256 * MB      # declared unpacked size of one record / stream
MAX_TOTAL_BYTES = 1 * GB         # everything inflated from one file
MAX_RATIO = 1100                 # deflate cannot exceed ~1032:1; a bigger claim is damage or a bomb
MAX_MARKERS = 1_000_000          # marker hits examined
MAX_RECORDS = 100_000            # records with a readable name
MAX_XML_BYTES = 64 * MB          # one XML document
MAX_XML_DEPTH = 64               # element nesting
MAX_XML_ELEMENTS = 2_000_000     # elements in one document

RECORD_SIG = b"\x14\x00\x06\x00\x08\x00"
OLE_MAGIC = b"\xd0\xcf\x11\xe0"
_NAME_RE = re.compile(rb"[A-Za-z0-9_][A-Za-z0-9_ ./\[\]~^()#&+,=@{}-]*")


class Refused(Exception):
    """A record or stream that is damaged; message is user-readable."""


class OverCap(Refused):
    """A record or stream that breaks a cap (refused before inflating, or stopped at its cap)."""


def size_mb(n: int) -> str:
    return f"{n / GB:.1f} GB" if n >= GB else f"{max(n, 0) / MB:.0f} MB"


def check_file_size(path: Path) -> int:
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise LoadError(f"{path.name}: file is {size_mb(size)}, over the {size_mb(MAX_FILE_BYTES)} limit.")
    return size


def _rotl(b: bytes, r: int) -> bytes:
    if r == 0:
        return b
    return bytes(((x << r) | (x >> (8 - r))) & 0xFF for x in b)


def decode_name(raw: bytes) -> str | None:
    """Try bit rotations 0-7 of every byte; return the first that reads as a record name."""
    if not raw:
        return None
    for r in range(8):
        s = _rotl(raw, r)
        if _NAME_RE.fullmatch(s):
            return s.decode("ascii")
    return None


class Record:
    __slots__ = ("pos", "name", "comp", "unp", "start")

    def __init__(self, pos, name, comp, unp, start):
        self.pos, self.name, self.comp, self.unp, self.start = pos, name, comp, unp, start


class SwFile:
    """Read-only view of a SolidWorks file's records or OLE streams."""

    def __init__(self, data: bytes, name: str = "file"):
        self.data = data
        self.name = name
        self.inflated = 0              # bytes produced so far (MAX_TOTAL_BYTES)
        self.warnings: list[str] = []
        self.kind = "ole" if data[:4] == OLE_MAGIC else "records"
        self._records: dict[str, list[Record]] | None = None
        self._ole = None

    # ------------------------------------------------------------ records (newer files)

    def records(self) -> dict[str, list[Record]]:
        if self._records is None:
            self._records = self._scan()
        return self._records

    def _scan(self) -> dict[str, list[Record]]:
        data, out, hits, count = self.data, {}, 0, 0
        pos = data.find(RECORD_SIG)
        while pos >= 0:
            hits += 1
            if hits > MAX_MARKERS:
                raise LoadError(f"{self.name}: more than {MAX_MARKERS:,} record markers; refusing to read it.")
            if pos + 26 <= len(data):
                comp, unp, nl, el = struct.unpack_from("<IIHH", data, pos + 14)
                if 0 < nl <= 512 and pos + 26 + nl <= len(data):
                    name = decode_name(data[pos + 26:pos + 26 + nl])
                    if name is not None:
                        count += 1
                        if count > MAX_RECORDS:
                            raise LoadError(f"{self.name}: more than {MAX_RECORDS:,} records; refusing to read it.")
                        out.setdefault(name, []).append(Record(pos, name, comp, unp, pos + 26 + nl + el))
            pos = data.find(RECORD_SIG, pos + 1)
        return out

    def _inflate_record(self, rec: Record, limit: int) -> bytes:
        if rec.unp > limit:
            raise OverCap(f"{rec.name} declares {size_mb(rec.unp)} unpacked (limit {size_mb(limit)})")
        if rec.comp == 0 or rec.start + rec.comp > len(self.data):
            raise Refused(f"{rec.name} is truncated")
        if rec.unp > MAX_RATIO * rec.comp + 64:
            raise OverCap(f"{rec.name} claims an impossible compression ratio")
        self._budget(rec.unp)
        d = zlib.decompressobj(-15)
        try:
            out = d.decompress(self.data[rec.start:rec.start + rec.comp], rec.unp + 1)
        except zlib.error as e:
            raise Refused(f"{rec.name} is damaged ({e})") from None
        self.inflated += len(out)
        if len(out) > rec.unp:
            raise OverCap(f"{rec.name} inflates past its declared size")
        if not d.eof or len(out) != rec.unp:
            raise Refused(f"{rec.name} is truncated")
        return out

    # ------------------------------------------------------------ OLE (older files)

    def ole(self):
        if self._ole is None:
            import olefile
            try:
                self._ole = olefile.OleFileIO(self.data)
            except Exception as e:   # olefile raises assorted errors on damaged files
                raise Refused(f"OLE container is damaged ({e})") from None
        return self._ole

    def _ole_stream(self, name: str, limit: int) -> bytes:
        ole = self.ole()
        stream = name + "__ZLB"
        try:
            size = ole.get_size(stream)
        except Refused:
            raise
        except Exception as e:
            raise Refused(f"{name} is damaged ({e})") from None
        if size > MAX_RECORD_BYTES:
            raise OverCap(f"{name} stream is {size_mb(size)} (limit {size_mb(MAX_RECORD_BYTES)})")
        try:
            blob = ole.openstream(stream).read()
        except Exception as e:
            raise Refused(f"{name} is damaged ({e})") from None
        if len(blob) < 24:
            raise Refused(f"{name} is truncated")
        unp, comp = struct.unpack_from("<II", blob, 16)
        if unp > limit:
            raise OverCap(f"{name} declares {size_mb(unp)} unpacked (limit {size_mb(limit)})")
        if unp > MAX_RATIO * max(len(blob) - 24, 1) + 64:
            raise OverCap(f"{name} claims an impossible compression ratio")
        self._budget(unp)
        d = zlib.decompressobj()
        try:
            out = d.decompress(blob[24:], unp + 1)
        except zlib.error as e:
            raise Refused(f"{name} is damaged ({e})") from None
        self.inflated += len(out)
        if len(out) > unp:
            raise OverCap(f"{name} inflates past its declared size")
        if not d.eof or len(out) != unp:
            raise Refused(f"{name} is truncated")
        return out

    # ------------------------------------------------------------ shared

    def _budget(self, n: int):
        if self.inflated + n > MAX_TOTAL_BYTES:
            raise OverCap(f"unpacking would pass {size_mb(MAX_TOTAL_BYTES)} in total")

    def stream(self, name: str, limit: int = MAX_RECORD_BYTES):
        """Yield the inflated contents of every copy of `name`, newest (last) first. Problems become
        Refused exceptions collected in self._problems instead of being raised."""
        self._problems = []
        if self.kind == "ole":
            try:
                if not self.ole().exists(name + "__ZLB"):
                    return
                yield self._ole_stream(name, limit)
            except Refused as e:
                self._problems.append(e)
            return
        for rec in reversed(self.records().get(name, [])):
            try:
                yield self._inflate_record(rec, limit)
            except Refused as e:
                self._problems.append(e)

    def xml(self, name: str, parse) -> object | None:
        """First copy of `name` (newest first) that inflates, parses as safe XML and that `parse` accepts
        (returns non-None, raises ValueError/KeyError/... otherwise). Warns only when no copy works and
        at least one existed."""
        problems = []
        for blob in self.stream(name, MAX_XML_BYTES):
            try:
                result = parse(parse_xml(blob))
            except LoadError:
                raise
            except (ValueError, KeyError, IndexError, TypeError, expat.ExpatError) as e:
                problems.append(Refused(f"{name} could not be read ({e})"))
                continue
            if result is not None:
                return result
        problems = self._problems + problems
        if problems:
            pick = next((p for p in problems if isinstance(p, OverCap)), problems[0])
            self.warnings.append(f"Skipped {pick}.")
        return None

    def close(self):
        if self._ole is not None:
            try:
                self._ole.close()
            except Exception:
                pass


# ---------------------------------------------------------------- safe XML

class Elem:
    __slots__ = ("tag", "attrs", "children", "text")

    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.children, self.text = tag, attrs, [], ""

    def get(self, key, default=""):
        return self.attrs.get(key, default)

    def iter(self, tag):
        stack = [self]
        while stack:
            e = stack.pop()
            if e.tag == tag:
                yield e
            stack.extend(reversed(e.children))

    def find(self, tag):
        return next(self.iter(tag), None)


class XmlRefused(ValueError):
    pass


def parse_xml(data: bytes) -> Elem:
    """Parse with expat, refusing DOCTYPE / entity declarations (no entity expansion, no external
    resources), with caps on size, depth and element count. Bytes before the first '<' are skipped
    (KeyWords starts with one stray byte)."""
    if len(data) > MAX_XML_BYTES:
        raise XmlRefused(f"XML is {size_mb(len(data))}, over {size_mb(MAX_XML_BYTES)}")
    i = data.find(b"<")
    if i < 0:
        raise XmlRefused("not XML")
    p = expat.ParserCreate()
    p.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    root: list[Elem] = []
    stack: list[Elem] = []
    count = [0]

    def refuse(*_):
        raise XmlRefused("XML declares a DOCTYPE or entities; refused")

    def start(tag, attrs):
        count[0] += 1
        if count[0] > MAX_XML_ELEMENTS:
            raise XmlRefused(f"XML has more than {MAX_XML_ELEMENTS:,} elements")
        if len(stack) >= MAX_XML_DEPTH:
            raise XmlRefused(f"XML is nested more than {MAX_XML_DEPTH} levels")
        e = Elem(tag.rsplit(":", 1)[-1], attrs)
        if stack:
            stack[-1].children.append(e)
        else:
            root.append(e)
        stack.append(e)

    def end(tag):
        stack.pop()

    def text(s):
        if stack and len(stack[-1].text) < 4096:
            stack[-1].text += s

    p.StartDoctypeDeclHandler = refuse
    p.EntityDeclHandler = refuse
    p.UnparsedEntityDeclHandler = refuse
    p.ExternalEntityRefHandler = refuse
    p.StartElementHandler = start
    p.EndElementHandler = end
    p.CharacterDataHandler = text
    p.Parse(data[i:] if i else data, True)
    if not root:
        raise XmlRefused("empty XML")
    return root[0]


def open_file(path: Path) -> SwFile:
    """Size-check, then read the whole file (read-only) into an SwFile."""
    check_file_size(path)
    with open(path, "rb") as f:
        data = f.read()          # size already checked (read(n) would reserve n bytes up front)
    return SwFile(data, path.name)


__all__ = ["SwFile", "Elem", "parse_xml", "open_file", "Refused", "decode_name", "check_file_size",
           "MAX_FILE_BYTES", "MAX_RECORD_BYTES", "MAX_TOTAL_BYTES", "MAX_RATIO", "MAX_MARKERS",
           "MAX_RECORDS", "MAX_XML_BYTES", "MAX_XML_DEPTH", "MAX_XML_ELEMENTS", "OverCap"]
