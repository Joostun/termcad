# Build `partty`: an interactive CAD viewer for the terminal

Build a Python terminal app that opens 3MF, STL and SolidWorks files and draws the part as ASCII art, like the classic spinning-donut program. It should feel like Claude Code: runs in the terminal, prompt at the bottom, slash commands. The user turns the part with the arrow keys.

**The part never moves on its own.** No auto-spin, no animation loop, no idle redraw. One input event produces at most one new frame.

## How to work: swarm it

You are the lead. Use parallel subagents.

1. **Lead, alone:** run `git init`, then write `pyproject.toml`, the package skeleton, and `partty/types.py` with the contract below. Commit. The contract is frozen from here; only the lead may change it.
2. **Four subagents, launched in one message so they run in parallel.** Give each one its section of this file plus the contract. Each edits only the files it owns.

| Agent | Owns |
|---|---|
| Mesh | `loaders/stl.py`, `loaders/threemf.py`, `tests/test_mesh.py` |
| SolidWorks | `loaders/solidworks.py`, `tests/test_solidworks.py` |
| Render | `render.py`, `tests/test_render.py`, `bench.py` |
| Interface | `app.py`, `cli.py`, `tests/test_app.py` (use a fake `draw` until merge) |

3. **Lead:** wire up `loaders/__init__.py`, run every test, and use the real app on real files.
4. **Two fresh review subagents in parallel, read-only:** one hunts for wrong output and crashes on bad files, the other for slow frames and needless code. Fix what they confirm.

Keep the code small. No plugin system, config file, or abstraction with a single use. Don't stop to ask about details; choose, and list your choices at the end.

## Stack

Python 3.11+, `numpy`, `textual`, `pillow`, `olefile`, plus `pywin32` on Windows only. No OpenGL and no mesh library. Must work on Windows Terminal, macOS and Linux.

## Contract: `partty/types.py`

```python
@dataclass
class Model:
    path: Path
    tris: np.ndarray | None = None    # (n, 3, 3) float64, millimetres
    image: np.ndarray | None = None   # (h, w) brightness 0..1, NaN = empty
    note: str = ""                    # shown in the status line

class LoadError(Exception): ...       # message is shown to the user as-is

@dataclass
class Camera:                         # degrees; Z is up; orthographic
    yaw: float = -35
    pitch: float = 30
    zoom: float = 1.0
    pan_x: float = 0.0                # fraction of the view
    pan_y: float = 0.0

@dataclass
class Frame:
    chars: np.ndarray                 # (rows, cols) of '<U1'
    fg: np.ndarray | None = None      # (rows, cols, 3) uint8, None = white
    bg: np.ndarray | None = None

# loaders:  load(path) -> Model            exactly one of tris / image is set
# render:   Scene(tris)                    centred, scaled, normals precomputed
#           draw(scene_or_image, camera, cols, rows, style) -> Frame
```

## Mesh agent

**STL**
- Binary files can also start with `solid`. Treat a file as binary when its size equals `84 + 50 * count`; otherwise check for ASCII.
- Read binary with one `np.frombuffer` and a structured dtype, no Python loop.
- STL has no units; assume millimetres.

**3MF** (a zip of XML; use the standard library)
- Find the main model through `_rels/.rels`, falling back to the first `.model` file.
- Apply `unit`, build-item transforms, and nested component transforms. 3MF uses row vectors: `v' = v @ M`, child transform first.
- Support `p:path` references to other `.model` parts. Bambu Studio and OrcaSlicer files depend on this.
- Skip objects that no build item uses.

Damaged, empty or truncated files raise `LoadError` with a plain message.

## SolidWorks agent

`.sldprt` and `.sldasm` are closed formats with no reliable open-source geometry reader. Do not try to write one. Use two routes, in this order:

**1. Windows with SolidWorks installed: real 3D.** Through COM (`SldWorks.Application`), open the file silently and read-only with `OpenDoc6`, export STL to a temporary folder, and load that.
- An assembly may export one STL per component, so merge every STL in the folder.
- Reuse a running SolidWorks. Only close documents and instances you opened. Never save the original.
- Cache the result in the user's cache folder, keyed by path, size and modified time, because conversion is slow.

**2. Everywhere else: the thumbnail saved inside the file.** It becomes `Model.image`, which can zoom and pan but not rotate. Set `note` to say it is a flat preview and that exporting STL or 3MF gives full 3D.
- Newer files hold zip-like records with a scrambled signature. Search for the bytes `14 00 06 00 08 00`. From the start of that match, the name length is a uint16 at +22 and the extra length a uint16 at +24. Raw-deflate data (`zlib.decompressobj(-15)`) begins at `+26 + name length + extra length`. The preview is the record whose output contains a PNG signature. False matches are normal: catch `zlib.error` and continue. Cap the output size.
- This recipe was tested on 8 real files (parts and assemblies) from `github.com/xarial/codestack`, and all 8 gave a preview. Clone that repo for test files, but do not commit them.
- Older files start with `D0 CF 11 E0`. Open them with `olefile` and look for a stream with "preview" in its name. This route is untested, so find a real sample or report it as unverified.
- Treat the thumbnail's corner colour as background, crop to the part, and stretch the contrast.

If neither route works, raise `LoadError` and tell the user to export STL or 3MF.

## Render agent

Drawing must be fast and fully vectorised: no Python loop over triangles or pixels.

**Method**
1. Rotate all triangles by the camera and project them orthographically. A character cell is about twice as tall as it is wide; correct for that.
2. Rasterize by scanline. Expand triangles into the rows they cross with `np.repeat`, find each row's left and right edge, then expand again into pixels. Do not test every pixel in each bounding box; long thin CAD triangles make that slow.
3. Interpolate depth from the triangle's plane. Keep the nearest with `np.maximum.at`.
4. Shade with flat normals and one light fixed to the camera, upper left. Flip normals to face the viewer, because many real files have bad winding.
5. Scale by the bounding sphere so the part never changes size or clips while turning at zoom 1.

**Speed**
- Above 150k triangles, snap vertices to a grid once at load and drop collapsed triangles. Pick the grid size so at most about 150k remain.
- A prototype of this method took 1.2 ms for 3,600 triangles and 20 ms for 102,000 on a 120x40 view. Its fixed 200-step grid left 667,000 of 1,000,000 triangles, which took 141 ms. That is why the grid must adapt.
- Budget: under 33 ms per frame at 120x40 for any model. `bench.py` checks 4k, 100k and 1M triangles.

**Styles**
- `ascii` (default): white on black, dark to bright `.,-~:;=!*#$@`.
- `code`: the part's silhouette filled with partty's own source code, whitespace removed, syntax-coloured, and dimmed by the shading. Text flows left to right through filled cells only, so holes stay empty.
- `blocks`: colour half-blocks (`▀` `▄`), giving twice the vertical detail.

## Interface agent

```
╭ partty ──────────────────────────────────────────────╮
│ bracket.stl    84.0 x 40.0 x 22.5 mm    12,480 tris  │
╰──────────────────────────────────────────────────────╯

                      (the part)

  yaw -35  pitch 30  zoom 1.0x  ascii
╭──────────────────────────────────────────────────────╮
│ > /open bracket.stl                                  │
╰──────────────────────────────────────────────────────╯
```

**Keys.** The view has focus at start.

| Key | Action |
|---|---|
| Arrow keys | Turn 5 degrees |
| Shift + arrows | Turn 45 degrees |
| `+` / `-` | Zoom |
| `w` `a` `s` `d` | Pan |
| `1` to `7` | Front, back, left, right, top, bottom, iso |
| `m` | Next style |
| `r` | Reset view |
| `[` / `]` | Previous / next supported file in the folder |
| `/` | Go to the prompt, with `/` typed |
| `Esc` | Back to the view |
| `q` | Quit |

Mouse drag turns the part and the wheel zooms. Clamp pitch to ±90.

**Commands:** `/open <path>`, `/view <name>`, `/style <name>`, `/info`, `/help`, `/quit`, with completion for commands and paths. Pasting or dropping a file path opens it; handle quotes and escaped spaces.

**Behaviour**
- Redraw only on input, resize or file load. If keys arrive faster than frames, apply them all to the camera and draw once. A held arrow key must never leave a backlog that keeps turning after release.
- Load files in a worker thread so the interface stays responsive. If a second file is opened meanwhile, discard the first result.
- A failed load shows its message and keeps the current part on screen.
- For a flat preview, arrow keys show the note instead of doing nothing.

**Command line:** `partty [file or folder]`, and `partty file.stl --print [--style ascii] [--view iso] [--size 100x40]`, which prints one frame and exits.

## Done when

- [ ] Real STL (binary and ASCII), 3MF (including `p:path`) and SolidWorks files all open.
- [ ] A cube shows three evenly shaded faces from iso; a torus shows its hole; neither has gaps.
- [ ] Right arrow brings the part's left side into view, and up arrow brings its top into view, at any starting angle.
- [ ] A test proves that no frame is drawn during two idle seconds.
- [ ] A test sends 50 quick arrow presses and confirms the final angle is exact and drawing stops straight away.
- [ ] `bench.py` meets the frame budget.
- [ ] Bad files give a clear message and never a traceback.
- [ ] `pip install .` then `partty` works in a clean virtual environment.
- [ ] A short README covers install, keys, commands and the SolidWorks limits.

Finish by showing me the `--print` output for one real file, the benchmark numbers, the choices you made, and anything you could not test. In particular, say plainly if the SolidWorks COM route was never run on a machine with SolidWorks.
