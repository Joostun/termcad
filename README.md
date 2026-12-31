# partty

View CAD parts as ASCII art in your terminal. Opens STL (binary and ASCII), 3MF (including Bambu Studio / OrcaSlicer multi-part files) and SolidWorks `.sldprt` / `.sldasm`. You turn the part with the arrow keys; it never moves on its own.

## Install

Python 3.11 or newer.

```sh
pip install .
partty                     # empty viewer; type /open <path>
partty bracket.stl         # open a file
partty ~/parts/            # open the first part in a folder; [ and ] browse
partty bracket.stl --print --style ascii --view iso --size 100x40   # print one frame and exit
partty part.3mf --print --style color --color                       # same, with truecolor escapes
```

Works in Windows Terminal, macOS Terminal/iTerm2 and Linux terminals. Truecolor is needed for the `color`, `code` and `blocks` styles to look right.

## Colour

`ascii` (the default) is plain white characters. The `color` style uses the same characters tinted with the part's colours: 3MF `basematerials` and `colorgroup` colours, or one distinct colour per body for a multi-body 3MF without colours. `blocks` uses them too. When a file has colours the status line says so. STL has no colours.

partty respects [`NO_COLOR`](https://no-color.org): the interactive viewer goes monochrome. `--print` writes plain text unless you pass `--color`; an explicit `--color` wins over `NO_COLOR`.

## Keys

| Key | Action |
|---|---|
| Arrow keys | Turn 5° (Shift: 45°) |
| Mouse drag / wheel | Turn / zoom |
| `+` / `-` | Zoom |
| `w` `a` `s` `d` | Pan |
| `1`–`7` | Front, back, left, right, top, bottom, iso |
| `m` | Next style (`ascii`, `color`, `code`, `blocks`) |
| `x` | Show / hide the X/Y/Z axis marker |
| `r` | Reset view |
| `[` / `]` | Previous / next part in the folder |
| `?` | Show / hide the help panel |
| `/` | Go to the prompt (matching commands are listed as you type) |
| `Esc` | Back to the view, or close the help panel |
| `q` | Quit |

## Commands

`/open <path>`, `/view <front|back|left|right|top|bottom|iso>`, `/style <ascii|color|code|blocks>`, `/info`, `/help`, `/quit`. Tab or Right arrow accepts a completion. You can also paste or drop a file path into the terminal: quotes, escaped spaces and `file://` URLs are handled.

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
