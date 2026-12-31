"""Write small STL and 3MF test models into samples/ (or --out DIR).

Everything here is generated from code, so it can be committed and run in CI. Every other file in
samples/ (third-party downloads) is git-ignored and must stay that way.

Standard library only:  python samples/make_samples.py [--out DIR]

Files written:
  cube.stl             binary STL, a 20 mm cube (12 triangles)
  torus_ascii.stl      ASCII STL, a torus (24 x 12 segments, 576 triangles)
  two_parts.3mf        3MF with two coloured objects (a cube and a pyramid), one moved by a transform
"""
from __future__ import annotations

import argparse
import math
import struct
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXED_TIME = (2024, 1, 1, 0, 0, 0)  # zip entry timestamp, so the output is byte-for-byte repeatable


def cube(size=20.0, origin=(0.0, 0.0, 0.0)):
    """12 outward-facing triangles of an axis-aligned cube."""
    ox, oy, oz = origin
    v = [(ox + size * x, oy + size * y, oz + size * z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    # vertex index = 4x + 2y + z
    quads = [(0, 1, 3, 2), (4, 6, 7, 5),   # x = 0, x = 1
             (0, 4, 5, 1), (2, 3, 7, 6),   # y = 0, y = 1
             (0, 2, 6, 4), (1, 5, 7, 3)]   # z = 0, z = 1
    tris = []
    for a, b, c, d in quads:
        tris += [(v[a], v[b], v[c]), (v[a], v[c], v[d])]
    return tris


def torus(major=20.0, minor=6.0, nu=24, nv=12):
    def p(i, j):
        u, w = 2 * math.pi * i / nu, 2 * math.pi * j / nv
        r = major + minor * math.cos(w)
        return (round(r * math.cos(u), 6), round(r * math.sin(u), 6), round(minor * math.sin(w), 6))
    tris = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    return tris


def normal(t):
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
    ux, uy, uz, vx, vy, vz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
    n = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
    length = math.sqrt(sum(c * c for c in n)) or 1.0
    return tuple(c / length for c in n)


def binary_stl(tris, name="generated"):
    out = bytearray(name.encode("ascii")[:80].ljust(80, b" "))
    out += struct.pack("<I", len(tris))
    for t in tris:
        out += struct.pack("<12fH", *normal(t), *t[0], *t[1], *t[2], 0)
    return bytes(out)


def ascii_stl(tris, name="generated"):
    lines = [f"solid {name}"]
    for t in tris:
        lines.append("  facet normal {:g} {:g} {:g}".format(*normal(t)))
        lines.append("    outer loop")
        lines += ["      vertex {:g} {:g} {:g}".format(*p) for p in t]
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    return ("\n".join(lines) + "\n").encode("ascii")


CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    '</Types>')
RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def mesh_xml(tris):
    """<mesh> with shared vertices (as slicers write it)."""
    index, verts, faces = {}, [], []
    for t in tris:
        ids = []
        for p in t:
            if p not in index:
                index[p] = len(verts)
                verts.append(p)
            ids.append(index[p])
        faces.append(ids)
    vs = "".join('<vertex x="{:g}" y="{:g}" z="{:g}"/>'.format(*p) for p in verts)
    ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)
    return f"<mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh>"


def pyramid(base=16.0, height=14.0):
    h = base / 2
    a, b, c, d, top = (-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0), (0.0, 0.0, height)
    return [(a, c, b), (a, d, c), (a, b, top), (b, c, top), (c, d, top), (d, a, top)]


def threemf(objects):
    """objects: list of (name, tris, material index, transform or None)."""
    res = ['<basematerials id="1">'
           '<base name="Red" displaycolor="#D03C32FF"/>'
           '<base name="Blue" displaycolor="#3C5AD2FF"/></basematerials>']
    items = []
    for i, (name, tris, mat, transform) in enumerate(objects, start=2):
        res.append(f'<object id="{i}" name="{name}" type="model" pid="1" pindex="{mat}">{mesh_xml(tris)}</object>')
        items.append(f'<item objectid="{i}"' + (f' transform="{transform}"' if transform else "") + "/>")
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(res)}</resources><build>{"".join(items)}</build></model>')
    return {"[Content_Types].xml": CONTENT_TYPES, "_rels/.rels": RELS, "3D/3dmodel.model": model}


def write_zip(path: Path, parts: dict):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in parts.items():
            info = zipfile.ZipInfo(name, FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, text)


def make(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def put(name, data):
        p = out / name
        p.write_bytes(data)
        written.append(p)

    put("cube.stl", binary_stl(cube(), "cube"))
    put("torus_ascii.stl", ascii_stl(torus(), "torus"))
    p = out / "two_parts.3mf"
    write_zip(p, threemf([("Cube", cube(), 0, None),
                          ("Pyramid", pyramid(), 1, "1 0 0 0 1 0 0 0 1 40 10 0")]))
    written.append(p)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE, help="output folder (default: this script's folder)")
    for p in make(ap.parse_args(argv).out):
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
