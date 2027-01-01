# termcad

View CAD parts in your terminal, in high-definition braille or as ASCII art. Opens STL (binary and ASCII), 3MF (including Bambu Studio / OrcaSlicer multi-part files) and SolidWorks `.sldprt` / `.sldasm`. You turn the part with the arrow keys or the mouse; it never moves on its own.

## Install

Python 3.11 or newer (tested on 3.12; CI is set up to test 3.11 too) and Textual 1.0 or newer.

```sh
git clone https://github.com/Joostun/termcad.git && cd termcad
pip install .
termcad                     # empty viewer; type /open <path>
termcad bracket.stl         # open a file
termcad ~/parts/            # open the first part in a folder; [ and ] browse
termcad bracket.stl --print --view iso --size 100x40                 # print one frame (hd) and exit
termcad bracket.stl --print --style ascii                             # same, plain ASCII
termcad part.3mf --print --style ascii --color                       # same, with truecolor escapes
termcad 3DBenchy.stl --print --colors direction --color               # tinted by which way surfaces face
```

Works in Windows Terminal, macOS Terminal/iTerm2 and Linux terminals. Truecolor is needed for colour modes and the `code` and `blocks` styles to look right.

## Styles

`hd` (the default) draws with braille dots: each character cell holds a 2x4 grid of dots, so edges and curves come out about eight times finer than one character per cell. It needs a font with braille glyphs; Menlo, SF Mono and the default fonts of most modern terminals (Windows Terminal, iTerm2, GNOME Terminal) have them. If you see boxes or question marks, switch font or use `m` / `--style ascii`.

`ascii` is plain characters from a shading ramp, `code` fills the part with source code in syntax colours, and `blocks` draws solid shaded half-block cells (two pixels per cell). (The old `color` style is gone: it was `ascii` with colours, which is now `ascii` with any colour mode.)

## Scale

The part fills the view: termcad fits it when a file opens, on `r`, on a preset view (`1`–`7`, `/view`), when the style changes and when the terminal is resized. While you turn, zoom or pan, big parts are drawn from a simplified copy (about 400k triangles) so every frame stays fast; once you stop (1.1 s after a single key press, so a held key's repeat delay doesn't interrupt it; 0.3 s after the last repeat of a held key or the end of a drag), one full-detail frame replaces it, and then nothing more is drawn. Turning never refits, so a turn never changes the scale and the part doesn't pump in and out while you move it; turned to an angle where it is wider, it may run past the edge until the next fit. The status line shows zoom relative to the fit: `1.0x` is fitted, `+` / `-` and the wheel multiply it, and a refit keeps your zoom. Flat SolidWorks previews are not refitted.

## Colour

Colour is separate from the style and works with every style: the characters still show the shading, colour only tints them, and a tint never gets so dark that it is hard to read. Press `c` to cycle the modes or type `/color <mode>`; the status line shows the current one (`iso   1.0x   hd   direction`).

| Mode | |
|---|---|
| `off` | White, as without colour (`blocks` shades in grey, `code` keeps its syntax colours) |
| `file` | The file's own colours. The default when the file has them. If it has none, termcad says "This file has no colors" and keeps the current mode |
| `direction` | Tint by which way each surface faces: X red, Y green, Z blue, matching the axis marker, blended smoothly on curves. The colours belong to the part, so they don't change as it turns |
| `solid` | One colour: `/color #ff8800` (or `#f80`) sets it and switches to it |

A mode you pick carries over to the next file; `file` falls back to `off` for a file without colours. `--colors MODE` (`off`, `file`, `direction`, `solid` or `#rrggbb`) picks the mode on the command line, for the viewer and for `--print`.

Where file colours come from, highest priority first:

1. **Paint** (Bambu Studio / OrcaSlicer `paint_color`, PrusaSlicer `mmu_segmentation`): a painted triangle takes its filament. A triangle painted in finer pieces takes the filament covering most of it.
2. **Per-triangle 3MF materials** (`basematerials` / `colorgroup` through a triangle's `pid` / `p1`).
3. **Each part's or object's extruder** from Bambu / Orca `Metadata/model_settings.config`, coloured by `filament_colour` in `Metadata/project_settings.config`. A project without filament colours gets one distinct colour per extruder instead, if it uses more than one.
4. **The object's 3MF material** (`pid` / `pindex`).

A multi-body 3MF with no colours at all gets one distinct colour per body. STL has no colours: the two spare bytes per triangle that some programs use for colour have no reliable standard and are ignored.

termcad respects [`NO_COLOR`](https://no-color.org): the interactive viewer goes monochrome and stays in `off`. `--print` writes plain text unless you pass `--color`; an explicit `--color` wins over `NO_COLOR`.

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
| `t` | Show / hide the tree panel (SolidWorks files) |
| `Tab` | Move focus between the tree panel and the part |
| `?` | Show / hide the help panel |
| `/` | Go to the prompt (matching commands are listed as you type) |
| `Esc` | Back to the view, or close the help panel |
| `q` | Quit |

## Commands

`/open <path>`, `/view <front|back|left|right|top|bottom|iso>`, `/style <hd|ascii|code|blocks>`, `/color <off|file|direction|solid|#rrggbb>` (alone: lists the modes), `/info`, `/help`, `/quit`. Tab or Right arrow accepts a completion. You can also paste or drop a file path into the terminal: quotes, escaped spaces and `file://` URLs are handled.

## Tree panel

SolidWorks files come with their tree: the components of an assembly, or the features of a part. It opens on the left (about 30 columns) when the terminal is at least 100 columns wide, and stays closed in narrower ones; `t` opens or closes it, and termcad then keeps your choice when the terminal is resized. Files without a tree have no panel.

`Tab` moves focus between the tree and the part. In the tree:

| Key | Action |
|---|---|
| `↑` `↓`, PgUp / PgDn, Home / End | Select |
| `→` / `←` | Expand / collapse (or step to the first child / the parent) |
| `Enter` | Zoom to the selected component |
| `h` | Hide / show the selected component and everything in it |
| `Esc` | Back to the part (also cancels a load) |

The arrows never turn the part while the tree has focus. The other view keys (`1`–`7`, `m`, `c`, `x`, `+` `-`, `w` `a` `s` `d`, `r`, `[` `]`, `/`, `?`, `q`) work from the tree as well. A mouse click selects a row (a click on ▸ expands it) and the wheel scrolls.

Icons: `+` extrude, `-` cut, `(` fillet, `/` chamfer, `o` hole, `#` pattern or mirror, `.` sketch, `□` component, `▤` folder. Repeats are grouped (`M6 bolt x24`). Suppressed items are dim; hidden ones are dim and say `hidden`; `~` marks a component drawn as an approximate box.

The selected component is drawn in the accent colour, in every style and colour mode, once you have used the tree. A feature has no geometry of its own in termcad, so selecting one only shows its details (type, dimensions, state) under the tree; nothing is highlighted. `Enter` fits the view to the component and makes its centre the pivot: turning, zooming and resizing keep it in the middle until you press `r`, pan with `w` `a` `s` `d`, or open another file. Only the rows on screen are drawn, so trees with tens of thousands of items scroll smoothly.

## Safety

Part files come from anywhere, so termcad treats them as hostile:

- **Separate loader process.** 3MF and SolidWorks files, and STL files over 2 MB, are parsed in a separate Python process. It starts without the working folder on its import path, so a `json.py` planted next to a downloaded part is never run. It is stopped if it uses more than 25% of memory (at most 4 GB) or runs longer than 60 s (120 s for `termcad export`; 10 minutes for SolidWorks on Windows). `--print`, `export` and the viewer all load this way.
- **The memory limit does not cover SolidWorks itself.** On Windows the loader drives SolidWorks through COM; SolidWorks is a separate program that termcad starts or reuses, and its memory is neither counted nor limited. Only the loader process is.
- **Cancelling.** `Esc` cancels a load; `q`, `/quit` and `Ctrl+C` cancel it and exit at once (`Ctrl+C` in `--print` / `export` prints `termcad: interrupted` and exits with status 130). On Windows, a SolidWorks load is first asked to stop, so it can restore SolidWorks' STL settings, close the documents it opened and quit a SolidWorks it started; it is killed if it hasn't stopped after 10 s, and the loader process ends itself 30 s after a stop request or when termcad has exited, enforcing the memory limit on itself meanwhile. Other loads (and every load on macOS and Linux, where there is no SolidWorks to clean up) are killed at once.
- **Caps.** File size, declared and actual unpacked sizes, record counts, tree depth, component counts (3MF copies of empty objects included) and the work spent decoding SolidWorks display data are all capped, and circular references are refused.
- **Bounded memory in the viewer.** A loaded mesh reaches the viewer with at most 1.5M triangles: bigger ones (a tiny 3MF can expand to millions) are simplified in the loader process first, with a warning, and the viewer checks the size and type of everything the loader hands back before reading it.
- **One load at a time.** Pressing `[` / `]` repeatedly while files load builds only the last file asked for. For parts of 200k triangles or more the previous part is released while the new one is prepared: the last frame stays on screen but input isn't drawn until it's ready, and `Esc` can no longer cancel at that point (opening another file or quitting still can).
- **Capped loader results.** The loader hands back at most 50,000 tree rows (a SolidWorks part's own feature list is cut at 20,000), 100 warnings and 4,000 characters per text, each cut announced by a warning.
- **Bounded drawing.** Each frame rasterizes at most a fixed number of pixels, nearest triangles first; a part too dense to draw fully (thousands of stacked surfaces) shows `too dense to draw fully` instead of using gigabytes of memory.
- **Terminal text.** File names and every bit of text from a file (names, notes, features, errors quoting them) are cleaned of control characters and bidirectional formatting characters before they are shown or printed, so a file can't send terminal escape sequences or disguise a name; text that looks like markup is shown as written.
- **Images.** Preview images are decoded only as PNG/BMP, so a file can't get an image library to run Ghostscript or other helpers.
- **Slicer parts.** In Bambu Studio / OrcaSlicer 3MF files, modifier, negative, support-blocker and support-enforcer parts are not drawn; the status line says how many were skipped.

## SolidWorks

termcad never modifies or saves a SolidWorks file (see Safety for how files are loaded).

- **Parts, on any computer:** termcad shows the display mesh that SolidWorks saves inside the file (the triangles SolidWorks draws on screen), so the part opens in 3D and turns. This is **experimental**: the format is undocumented and was worked out from real files; it is checked to be a closed mesh and the status line says where the geometry came from. Curves are as coarse as SolidWorks' on-screen view. Files saved without display data fall back to the flat preview thumbnail.
- **Assemblies, on any computer:** termcad reads the component tree and places each component with its transform. A component uses, in order: an `.stl` / `.3mf` with the same name beside the assembly, the display mesh of its `.sldprt` beside the assembly, or a box from its bounding box (marked approximate). At most 150k triangles are drawn in total (exports keep every triangle); each unique part is stored once, and if there are too many parts the smallest are drawn as boxes, which the status line says.
- **Windows with SolidWorks installed:** termcad asks SolidWorks (through COM) to open the file silently and read-only and export STL copies to a cache folder (`%LOCALAPPDATA%\termcad\cache`), and reads the real feature tree. Assemblies with more than 200 components ask first (`y` / `n`). A running SolidWorks is reused and documents you already had open are left open. **This route has not been tested on a machine with SolidWorks.**
- **The tree** lists features from the file (`KeyWords`); their order is approximate (by internal id) and suppression is only known through SolidWorks. Parts with no readable list say "Feature list needs SolidWorks".

### Export

    termcad export part.sldasm [-o out.termcad] [--force] [--yes]

writes a `.termcad` file (a zip of one STL per unique part plus a JSON file with transforms, tree and warnings) that opens on any computer with termcad. With SolidWorks it holds the real meshes; without, what the file itself holds. Meshes are exported at full detail; the 150k drawing budget applies only when viewing. If a `.termcad` file's own limit (10M triangles) forces simplification, export says so. It never overwrites the source, and overwrites an existing output only with `--force`.

## Development

```sh
pip install -e '.[test]'
pytest
python samples/make_samples.py   # small generated STL/3MF test files (samples/ is otherwise ignored)
python bench.py            # frame-time benchmark: 4k, 100k, 1M triangles at 120x40, fast and full detail
```

CI (`.github/workflows/ci.yml`) runs the tests on macOS, Linux and Windows with Python 3.11 and 3.12. Files in `samples/` other than the generator are third-party downloads and are never committed.
