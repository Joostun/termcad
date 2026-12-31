"""Command line: `partty [file or folder]` opens the viewer; `--print` draws one frame to stdout."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from partty.types import Camera, LoadError


def ansi(frame, plain: bool) -> str:
    """Frame -> text. Truecolor escapes only when asked and colours exist; trailing spaces stripped."""
    out = []
    for r, row in enumerate(frame.chars):
        line = "".join(c or " " for c in row)
        end = len(line.rstrip())
        if plain or (frame.fg is None and frame.bg is None):
            out.append(line[:end])
            continue
        parts, last = [], None
        for c in range(end):
            code = ""
            if frame.fg is not None and line[c] != " ":    # a blank cell needs no colour
                code += "38;2;{};{};{}".format(*frame.fg[r, c].tolist())
            if frame.bg is not None and frame.bg[r, c].any():  # black = the terminal's own background
                code += (";" if code else "") + "48;2;{};{};{}".format(*frame.bg[r, c].tolist())
            if code != last and (code or line[c] != " "):
                parts.append(f"\x1b[0;{code}m" if code else "\x1b[0m")
                last = code
            parts.append(line[c])
        out.append("".join(parts) + ("\x1b[0m" if end else ""))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from partty.app import VIEWS, supported_files

    p = argparse.ArgumentParser(prog="partty", description="View CAD parts in the terminal: braille HD, ASCII art or colour blocks.")
    p.add_argument("path", nargs="?", help="file (.stl .3mf .sldprt .sldasm) or folder")
    p.add_argument("--print", action="store_true", help="draw one frame to stdout and exit")
    p.add_argument("--style", help="hd (default: braille, fine detail), ascii, code or blocks")
    p.add_argument("--colors", metavar="MODE",
                   help="color mode: off, file, direction, solid or a #rrggbb colour (default: file when the "
                        "file has colors, else off)")
    p.add_argument("--color", action="store_true", help="with --print: add truecolor escapes (plain text otherwise)")
    p.add_argument("--view", default="iso", choices=list(VIEWS))
    p.add_argument("--size", help="COLSxROWS (default: terminal size)")
    p.add_argument("--no-axes", action="store_true", help="with --print: leave out the X/Y/Z marker")
    a = p.parse_args(argv)

    from partty import render
    a.style = a.style or render.STYLES[0]
    if a.style not in render.STYLES:
        p.error(f"--style must be one of {', '.join(render.STYLES)}")
    solid = render.DEFAULT_SOLID
    if a.colors is not None:
        rgb = render.parse_hex(a.colors) if a.colors.startswith("#") else None
        if rgb is not None:
            solid, a.colors = rgb, "solid"
        elif a.colors not in render.COLOR_MODES:
            p.error(f"--colors must be one of {', '.join(render.COLOR_MODES)} or a #rrggbb colour")
    if not a.print:
        from partty.app import Partty
        Partty(a.path, a.style, a.view, color=render.hex_of(solid) if a.colors == "solid" else a.colors).run()
        return 0

    if not a.path:
        p.error("--print needs a file")
    try:
        from partty.loaders import load

        if a.size:
            try:
                cols, rows = (int(v) for v in a.size.lower().split("x"))
            except ValueError:
                cols = rows = 0
            if cols <= 0 or rows <= 0:
                p.error("--size must look like 100x40")
        else:
            ts = shutil.get_terminal_size((100, 42))
            cols, rows = ts.columns, max(1, ts.lines - 2)
        path = Path(a.path).expanduser()
        if path.is_dir():
            files = supported_files(path)
            if not files:
                raise LoadError(f"{path}: no supported files in this folder.")
            path = files[0]
        model = load(path)
        yaw, pitch = VIEWS[a.view]
        cam = Camera(yaw=yaw, pitch=pitch)
        source = render.Scene(model.tris, model.colors) if model.tris is not None else model.image
        if model.tris is not None and source.n == 0:
            raise LoadError(f"{path.name}: every triangle has zero area; nothing to draw.")
        if model.tris is not None:
            cam.zoom = render.fit_zoom(source, cam, cols, rows, a.style)  # the part fills the frame
        mode = a.colors or ("file" if model.colors is not None else "off")
        if mode == "file" and model.colors is None:
            print("partty: This file has no colors", file=sys.stderr)
            mode = "off"
        frame = render.draw(source, cam, cols, rows, a.style, axes=not a.no_axes, mode=mode, solid=solid)
    except LoadError as e:
        print(f"partty: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # never a traceback for a bad file
        print(f"partty: {a.path}: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if model.note:
        print(model.note, file=sys.stderr)
    try:
        print(ansi(frame, plain=not a.color))
        sys.stdout.flush()
    except BrokenPipeError:  # e.g. piped into `head`
        sys.stdout = open(os.devnull, "w")
    return 0


if __name__ == "__main__":
    sys.exit(main())
