# partty

View CAD parts in your terminal, in high-definition braille or as ASCII art. Opens STL (binary and ASCII), 3MF (including Bambu Studio / OrcaSlicer multi-part files) and SolidWorks `.sldprt` / `.sldasm`. You turn the part with the arrow keys or the mouse; it never moves on its own.

## Install

Python 3.11 or newer.

```sh
pip install .
partty                     # empty viewer; type /open <path>
partty bracket.stl         # open a file
partty ~/parts/            # open the first part in a folder; [ and ] browse
partty bracket.stl --print --view iso --size 100x40                 # print one frame (hd) and exit
partty bracket.stl --print --style ascii                             # same, plain ASCII
partty part.3mf --print --style ascii --color                       # same, with truecolor escapes
partty 3DBenchy.stl --print --colors direction --color               # tinted by which way surfaces face
```

Works in Windows Terminal, macOS Terminal/iTerm2 and Linux terminals. Truecolor is needed for colour modes and the `code` and `blocks` styles to look right.

## Styles

`hd` (the default) draws with braille dots: each character cell holds a 2x4 grid of dots, so edges and curves come out about eight times finer than one character per cell. It needs a font with braille glyphs; Menlo, SF Mono and the default fonts of most modern terminals (Windows Terminal, iTerm2, GNOME Terminal) have them. If you see boxes or question marks, switch font or use `m` / `--style ascii`.

`ascii` is plain characters from a shading ramp, `code` fills the part with source code in syntax colours, and `blocks` draws solid shaded half-block cells (two pixels per cell). (The old `color` style is gone: it was `ascii` with colours, which is now `ascii` with any colour mode.)

## Scale

The part fills the view: partty fits it when a file opens, on `r`, on a preset view (`1`–`7`, `/view`), when the style changes and when the terminal is resized. Turning never refits, so a turn never changes the scale and the part doesn't pump in and out while you move it; turned to an angle where it is wider, it may run past the edge until the next fit. The status line shows zoom relative to the fit: `1.0x` is fitted, `+` / `-` and the wheel multiply it, and a refit keeps your zoom. Flat SolidWorks previews are not refitted.

## Colour

Colour is separate from the style and works with every style: the characters still show the shading, colour only tints them, and a tint never gets so dark that it is hard to read. Press `c` to cycle the modes or type `/color <mode>`; the status line shows the current one (`iso   1.0x   hd   direction`).

| Mode | |
|---|---|
| `off` | White, as without colour (`blocks` shades in grey, `code` keeps its syntax colours) |
| `file` | The file's own colours. The default when the file has them. If it has none, partty says "This file has no colors" and keeps the current mode |
| `direction` | Tint by which way each surface faces: X red, Y green, Z blue, matching the axis marker, blended smoothly on curves. The colours belong to the part, so they don't change as it turns |
| `solid` | One colour: `/color #ff8800` (or `#f80`) sets it and switches to it |

A mode you pick carries over to the next file; `file` falls back to `off` for a file without colours. `--colors MODE` (`off`, `file`, `direction`, `solid` or `#rrggbb`) picks the mode on the command line, for the viewer and for `--print`.

Where file colours come from, highest priority first:

1. **Paint** (Bambu Studio / OrcaSlicer `paint_color`, PrusaSlicer `mmu_segmentation`): a painted triangle takes its filament. A triangle painted in finer pieces takes the filament covering most of it.
2. **Per-triangle 3MF materials** (`basematerials` / `colorgroup` through a triangle's `pid` / `p1`).
3. **Each part's or object's extruder** from Bambu / Orca `Metadata/model_settings.config`, coloured by `filament_colour` in `Metadata/project_settings.config`. A project without filament colours gets one distinct colour per extruder instead, if it uses more than one.
4. **The object's 3MF material** (`pid` / `pindex`).

A multi-body 3MF with no colours at all gets one distinct colour per body. STL has no colours: the two spare bytes per triangle that some programs use for colour have no reliable standard and are ignored.

partty respects [`NO_COLOR`](https://no-color.org): the interactive viewer goes monochrome and stays in `off`. `--print` writes plain text unless you pass `--color`; an explicit `--color` wins over `NO_COLOR`.

## Keys

| Key | Action |
|---|---|
| Arrow keys | Turn 5° (Shift: 45°) |
| Ctrl + arrow keys | Fine turn 1° (also Option+←/→ on macOS Terminal and iTerm2) |
| Mouse drag | Turn: 1.5° per column, 3° per row (cells are twice as tall as wide, so the same hand movement turns the same amount either way). The angle follows the total drag distance, so dragging out and back returns exactly to where you started |
| Mouse wheel | Zoom around the view centre |
| `+` / `-` | Zoom |
| `w` `a` `s` `d` | Pan |
| `1`–`7` | Front, back, left, right, top, bottom, iso |
| `m` | Next style (`hd`, `ascii`, `code`, `blocks`) |
| `c` | Next colour mode (`off`, `file`, `direction`, `solid`; `file` only when the file has colours) |
| `x` | Show / hide the X/Y/Z axis marker |
| `r` | Reset view: iso, centred, fitted |
| `[` / `]` | Previous / next part in the folder |
| `?` | Show / hide the help panel |
| `/` | Go to the prompt (matching commands are listed as you type) |
| `Esc` | Back to the view, or close the help panel |
| `q` | Quit |

## Commands

`/open <path>`, `/view <front|back|left|right|top|bottom|iso>`, `/style <hd|ascii|code|blocks>`, `/color <off|file|direction|solid|#rrggbb>` (alone: lists the modes), `/info`, `/help`, `/quit`. Tab or Right arrow accepts a completion. You can also paste or drop a file path into the terminal: quotes, escaped spaces and `file://` URLs are handled.

## SolidWorks

SolidWorks files are a closed format and partty does not read their geometry itself.

- **Windows with SolidWorks installed:** partty asks SolidWorks (through COM) to open the file read-only and export STL to a temporary folder, then shows that in full 3D. A running SolidWorks is reused, the original file is never saved, and the result is cached in `%LOCALAPPDATA%\partty\cache` because conversion is slow. **This route has not been tested on a machine with SolidWorks.**
- **Everywhere else:** partty shows the preview thumbnail that SolidWorks stores inside the file. It's a flat picture: you can zoom and pan it but not rotate it. For full 3D, export STL or 3MF from SolidWorks.

If a file has neither, partty says so and suggests exporting STL or 3MF.

## Development

```sh
pip install -e '.[test]'
pytest
python bench.py            # frame-time benchmark: 4k, 100k, 1M triangles at 120x40
```
