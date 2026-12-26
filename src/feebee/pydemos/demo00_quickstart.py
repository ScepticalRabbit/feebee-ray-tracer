"""Render a single colored triangle with the ray tracer."""

from feebee import Camera, render_triangles

from ._common import main

VERTICES = [[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]]
COLORS = [[0.25, 0.42, 0.62]]


def run(output_dir):
    camera = Camera(samples=4, background=(0.1, 0.12, 0.15))
    render_triangles(VERTICES, COLORS, output_dir, camera=camera)


if __name__ == "__main__":
    main(run, "demo00_quickstart")
