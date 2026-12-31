"""Shared contract between loaders, renderer and interface."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Model:
    path: Path
    tris: np.ndarray | None = None    # (n, 3, 3) float64, millimetres
    image: np.ndarray | None = None   # (h, w) brightness 0..1, NaN = empty
    note: str = ""                    # shown in the status line
    colors: np.ndarray | None = None  # (n, 3) uint8, one per triangle, aligned with tris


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


# loaders:  load(path) -> Model            exactly one of tris / image is set
# render:   Scene(tris)                    centred, scaled, normals precomputed
#           draw(scene_or_image, camera, cols, rows, style) -> Frame
#           fit_zoom(scene, camera, cols, rows, style) -> float
#                                          zoom that makes the part fill the view at this camera
# axes:     draw_axes(frame, camera, style) -> Frame   X/Y/Z marker, bottom-left
