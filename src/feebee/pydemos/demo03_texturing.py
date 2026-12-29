"""Speckle texturing and B-spline sampling."""

from pathlib import Path

from feebee import render_scene

from ._common import main

SCENE = "ex3c_texture_fast"


def run(output_dir, data_dir=Path("data/fast")):
    render_scene(data_dir / SCENE, output_dir, channels="mono", format="bmp")


if __name__ == "__main__":
    main(run, "demo03_texturing", needs_data=True)
