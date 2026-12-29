"""Cython bridge to the Feebee C ABI."""

import cython
from cython.cimports.feebee.cython import feebee as abi


def render_scene(scene_dir: bytes, output_dir: bytes, mono, tiff, ray_cast):
    status = abi.feebeeRenderScene(scene_dir, output_dir, mono, tiff, ray_cast)
    if status != abi.FEEBEE_OK:
        raise RuntimeError(abi.feebeeLastError().decode("ascii"))


def render_triangles(
    vertices: cython.const[cython.double][::1],
    colors: cython.const[cython.double][::1],
    camera,
    output_dir: bytes,
):
    if vertices.shape[0] == 0 or vertices.shape[0] != colors.shape[0] * 3:
        raise ValueError("Expected three 3D vertices and one RGB color per triangle")
    if colors.shape[0] % 3:
        raise ValueError("Expected RGB colors")

    native: abi.CCamera
    native.width, native.height = camera.resolution
    native.vertical_fov = camera.vertical_fov
    native.samples = camera.samples
    native.ray_cast = camera.mode == "ray_cast"
    axis: cython.int
    for axis in range(3):
        native.position[axis] = camera.position[axis]
        native.target[axis] = camera.target[axis]
        native.background[axis] = camera.background[axis]

    status = abi.feebeeRenderTriangles(
        cython.address(vertices[0]),
        cython.address(colors[0]),
        colors.shape[0] // 3,
        cython.address(native),
        output_dir,
    )
    if status != abi.FEEBEE_OK:
        raise RuntimeError(abi.feebeeLastError().decode("ascii"))
