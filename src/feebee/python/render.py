"""Python inputs for Feebee's native renderer."""

from dataclasses import dataclass
from os import fsencode
from typing import Literal

import numpy as np

from feebee.cython import feebee as _native


@dataclass(frozen=True)
class Camera:
    """View camera with a vertical field of view in degrees."""

    resolution: tuple[int, int] = (320, 240)
    position: tuple[float, float, float] = (0.0, 0.0, 3.0)
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vertical_fov: float = 45.0
    background: tuple[float, float, float] = (0.0, 0.0, 0.0)
    samples: int = 1
    mode: Literal["ray_trace", "ray_cast"] = "ray_trace"


def _path_bytes(path):
    encoded = fsencode(path)
    if not encoded or b"\0" in encoded:
        raise ValueError("Expected a non-empty path without NUL characters")
    return encoded


def render_triangles(vertices, colors, output_dir, *, camera: Camera = Camera()):
    """Render unlit triangle geometry to BMP.

    Vertices have shape (triangles, 3, 3) and RGB colors have shape
    (triangles, 3). Ray casting uses the first background channel.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    colors = np.ascontiguousarray(colors, dtype=np.float64)
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 3):
        raise ValueError("Expected vertices with shape (triangles, 3, 3)")
    if not vertices.shape[0] or colors.shape != (vertices.shape[0], 3):
        raise ValueError("Expected one RGB color per triangle")
    if camera.mode not in ("ray_trace", "ray_cast"):
        raise ValueError(f"Invalid camera mode {camera.mode!r}")
    _native.render_triangles(
        vertices.reshape(-1), colors.reshape(-1), camera, _path_bytes(output_dir)
    )


def render_scene(
    scene_dir,
    output_dir,
    *,
    format: Literal["bmp", "tiff"] = "bmp",
    channels: Literal["mono", "rgb"] = "rgb",
    mode: Literal["ray_trace", "ray_cast"] = "ray_trace",
):
    """Render an exported Feebee scene directory containing scene.json."""
    if format not in ("bmp", "tiff"):
        raise ValueError(f"Invalid image format {format!r}")
    if channels not in ("mono", "rgb"):
        raise ValueError(f"Invalid channel format {channels!r}")
    if mode not in ("ray_trace", "ray_cast"):
        raise ValueError(f"Invalid camera mode {mode!r}")
    _native.render_scene(
        _path_bytes(scene_dir),
        _path_bytes(output_dir),
        channels == "mono",
        format == "tiff",
        mode == "ray_cast",
    )
