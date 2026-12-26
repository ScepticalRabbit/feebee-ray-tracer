"""Render the quickstart triangle with the ray caster."""

from feebee import Camera, render_triangles

from ._common import main
from .demo00_quickstart import COLORS, VERTICES


def run(output_dir):
    camera = Camera(mode="ray_cast", background=(0.1, 0.1, 0.1))
    render_triangles(VERTICES, COLORS, output_dir, camera=camera)


if __name__ == "__main__":
    main(run, "demo08_ray_cast")
