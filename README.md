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
partty part.3mf --print --style color --color                       # same, with truecolor escapes
```

Works in Windows Terminal, macOS Terminal/iTerm2 and Linux terminals. Truecolor is needed for the `color`, `code` and `blocks` styles (and `hd` tints) to look right.

## Styles

`hd` (the default) draws with braille dots: each character cell holds a 2x4 grid of dots, so edges and curves come out about eight times finer than one character per cell. It needs a font with braille glyphs; Menlo, SF Mono and the default fonts of most modern terminals (Windows Terminal, iTerm2, GNOME Terminal) have them. If you see boxes or question marks, switch font or use `m` / `--style ascii`.

`ascii` is plain characters from a shading ramp, `color` the same characters tinted, `code` fills the part with source code in syntax colours, and `blocks` draws solid shaded half-block cells (two pixels per cell).

## Scale

The part fills the view: partty fits it when a file opens, on `r`, on a preset view (`1`–`7`, `/view`), when the style changes and when the terminal is resized. Turning never refits, so a turn never changes the scale and the part doesn't pump in and out while you move it; turned to an angle where it is wider, it may run past the edge until the next fit. The status line shows zoom relative to the fit: `1.0x` is fitted, `+` / `-` and the wheel multiply it, and a refit keeps your zoom. Flat SolidWorks previews are not refitted.

## Colour

`ascii` is plain white characters. `hd`, `color` and `blocks` tint with the part's colours: 3MF `basematerials` and `colorgroup` colours, or one distinct colour per body for a multi-body 3MF without colours. When a file has colours the status line says so. STL has no colours.

partty respects [`NO_COLOR`](https://no-color.org): the interactive viewer goes monochrome. `--print` writes plain text unless you pass `--color`; an explicit `--color` wins over `NO_COLOR`.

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
| `m` | Next style (`hd`, `ascii`, `color`, `code`, `blocks`) |
| `x` | Show / hide the X/Y/Z axis marker |
| `r` | Reset view: iso, centred, fitted |
| `[` / `]` | Previous / next part in the folder |
| `?` | Show / hide the help panel |
| `/` | Go to the prompt (matching commands are listed as you type) |
| `Esc` | Back to the view, or close the help panel |
| `q` | Quit |

## Commands

`/open <path>`, `/view <front|back|left|right|top|bottom|iso>`, `/style <hd|ascii|color|code|blocks>`, `/info`, `/help`, `/quit`. Tab or Right arrow accepts a completion. You can also paste or drop a file path into the terminal: quotes, escaped spaces and `file://` URLs are handled.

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
