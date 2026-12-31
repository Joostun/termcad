"""Shared contract between loaders, renderer and interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Model:
    path: Path
    tris: np.ndarray | None = None    # (n, 3, 3) float64, millimetres
    image: np.ndarray | None = None   # (h, w) brightness 0..1, NaN = empty
    note: str = ""                    # shown in the status line
    colors: np.ndarray | None = None  # (n, 3) uint8, one per triangle, aligned with tris
    tree: list[Node] | None = None    # SolidWorks feature / component tree, top level
    warnings: list[str] = field(default_factory=list)   # e.g. "12 small parts drawn as boxes"


@dataclass
class Node:
    """One row of the SolidWorks tree: a component (assembly) or a feature (part)."""
    name: str
    kind: str = "feature"             # "component" | "feature" | "sketch" | "folder"
    type: str = ""                    # SolidWorks type name, e.g. "Extrusion", "Fillet", "ProfileFeature"
    suppressed: bool = False
    hidden: bool = False
    approx: bool = False              # drawn as a bounding box, not real geometry
    count: int = 1                    # repeats grouped into one row ("M6 bolt x24")
    tris: tuple[int, int] | None = None   # [start, stop) range of this node's triangles in Model.tris
    details: dict = field(default_factory=dict)  # shown when selected, e.g. {"file": ..., "bbox mm": ...}
    children: list[Node] = field(default_factory=list)


class LoadError(Exception):
    """Message is shown to the user as-is."""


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
    partial: bool = False             # True when the part was too dense to draw fully this frame


# loaders:  load(path) -> Model            exactly one of tris / image is set
# render:   Scene(tris)                    centred, scaled, normals precomputed
#           draw(scene_or_image, camera, cols, rows, style) -> Frame
#                                          detail="fast" (simplified, while moving) | "full" (still frames);
#                                          Frame.partial is True when the per-frame work budget was hit
#           fit_zoom(scene, camera, cols, rows, style) -> float
#                                          zoom that makes the part fill the view at this camera
# axes:     draw_axes(frame, camera, style) -> Frame   X/Y/Z marker, bottom-left
