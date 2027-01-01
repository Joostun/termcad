"""Command line: `termcad [file or folder]` opens the viewer; `--print` draws one frame to stdout;
`termcad export FILE.sldasm [-o OUT.termcad] [--force] [--yes]` writes a .termcad (a file named "export" opens
as ./export)."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from termcad.textsafe import clean
from termcad.types import Camera, LoadError


def say(text, file=None) -> None:
    """Print one message that may quote file names or file contents, without its control characters
    (a name or note holding ESC sequences must not drive the terminal)."""
    print(clean(text), file=sys.stderr if file is None else file)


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


def export_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="termcad export",
                                description="Save a SolidWorks part or assembly as a .termcad file (meshes, "
                                            "placements and tree in one zip) that opens on any computer.")
    p.add_argument("path", help=".sldprt or .sldasm file")
    p.add_argument("-o", "--output", help="output file (default: next to the source, with .termcad)")
    p.add_argument("--force", action="store_true", help="overwrite the output if it exists")
    p.add_argument("--yes", action="store_true", help="convert big assemblies without asking")
    a = p.parse_args(argv)
    src = Path(a.path).expanduser()
    if src.suffix.lower() not in (".sldprt", ".sldasm"):
        say(f"termcad: {src.name}: export reads .sldprt or .sldasm files.")
        return 1
    if not src.is_file():
        say(f"termcad: {src}: no such file.")
        return 1
    out = Path(a.output).expanduser() if a.output else src.with_suffix(".termcad")
    if out.suffix.lower() != ".termcad":
        out = out.with_name(out.name + ".termcad")
    if out.resolve() == src.resolve():
        say(f"termcad: refusing to overwrite the source file {src.name}.")
        return 1
    if out.exists() and not a.force:
        say(f"termcad: {out} already exists (use --force to overwrite).")
        return 1
    if out.is_dir():
        say(f"termcad: {out} is a folder.")
        return 1
    return _export(src, out, a.yes)


def _export(src: Path, out: Path, yes: bool) -> int:
    import json
    import tempfile
    import time

    from termcad import sandbox
    from termcad.loaders.solidworks import ConfirmNeeded

    timeout = sandbox.SW_TIMEOUT if sys.platform == "win32" else 120.0
    try:
        fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    except OSError as e:
        say(f"termcad: cannot write to {out.parent} ({e.strerror or e}).")
        return 1
    os.close(fd)
    start = time.monotonic()
    try:
        convert_big = yes
        while True:
            try:
                m = sandbox.load_isolated(src, timeout=timeout, _target="termcad.loaders.solidworks:export_target",
                                          opts={"out": tmp, "convert_big": convert_big})
                break
            except ConfirmNeeded as e:
                if convert_big or not sys.stdin.isatty():
                    say(f"termcad: {e} Run again with --yes to convert it.")
                    return 1
                if input(clean(f"{e} [y/N] ")).strip().lower() not in ("y", "yes"):
                    return 1
                convert_big = True
        os.replace(tmp, out)
    except LoadError as e:
        say(f"termcad: {e}")
        return 1
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    info = json.loads(m.note)
    if info["source"] == "solidworks":
        how = "meshes from SolidWorks"
    elif info["meshes"] and src.suffix.lower() == ".sldprt":
        how = "read from the file itself, no SolidWorks: the display mesh saved in it (experimental)"
    elif info["meshes"]:
        how = ("read from the file itself, no SolidWorks: components are boxes, neighbouring STL/3MF meshes "
               "or the display meshes saved in neighbouring .SLDPRT files")
    else:
        how = "read from the file itself, no SolidWorks: tree and flat preview only, no 3D geometry"
    size = out.stat().st_size
    say(f"Wrote {out} ({size / 1024:,.0f} KB: {info['meshes']} mesh{'es' * (info['meshes'] != 1)}, "
          f"{info['instances']} placed, {info['triangles']:,} triangles; {how}) "
          f"in {time.monotonic() - start:.1f} s", file=sys.stdout)
    for w in m.warnings:
        say(f"  warning: {w}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Exit code. Ctrl+C is a short message and 130, not a traceback (a loader child is killed, or on
    Windows a SolidWorks one asked to stop, by termcad.sandbox as it unwinds)."""
    try:
        return _main(sys.argv[1:] if argv is None else argv)
    except KeyboardInterrupt:
        say("termcad: interrupted")
        return 130


def _main(argv: list[str]) -> int:
    if argv and argv[0] == "export":
        return export_main(argv[1:])
    from termcad.app import VIEWS, supported_files

    p = argparse.ArgumentParser(prog="termcad", description="View CAD parts in the terminal: braille HD, ASCII art or colour blocks.")
    p.add_argument("path", nargs="?", help="file (.stl .3mf .sldprt .sldasm .termcad) or folder; `termcad export FILE` writes a .termcad")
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

    from termcad import render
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
        from termcad.app import Termcad
        Termcad(a.path, a.style, a.view, color=render.hex_of(solid) if a.colors == "solid" else a.colors).run()
        return 0

    if not a.path:
        p.error("--print needs a file")
    try:
        from termcad import sandbox   # parses in a watched child (memory and time limits), like the app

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
        model = sandbox.load(path)
        yaw, pitch = VIEWS[a.view]
        cam = Camera(yaw=yaw, pitch=pitch)
        source = render.Scene(model.tris, model.colors) if model.tris is not None else model.image
        if model.tris is not None and source.n == 0:
            raise LoadError(f"{path.name}: every triangle has zero area; nothing to draw.")
        if model.tris is not None:
            cam.zoom = render.fit_zoom(source, cam, cols, rows, a.style)  # the part fills the frame
        mode = a.colors or ("file" if model.colors is not None else "off")
        if mode == "file" and model.colors is None:
            say("termcad: This file has no colors")
            mode = "off"
        frame = render.draw(source, cam, cols, rows, a.style, axes=not a.no_axes, mode=mode, solid=solid,
                            detail="full")   # one still frame: full detail
    except LoadError as e:
        say(f"termcad: {e}")
        return 1
    except Exception as e:  # never a traceback for a bad file
        say(f"termcad: {a.path}: {type(e).__name__}: {e}")
        return 1
    if model.note:
        say(model.note)
    for w in model.warnings or ():
        say(f"termcad: warning: {w}")
    try:
        print(ansi(frame, plain=not a.color))
        sys.stdout.flush()
    except BrokenPipeError:  # e.g. piped into `head`
        sys.stdout = open(os.devnull, "w")
    return 0


if __name__ == "__main__":
    sys.exit(main())
