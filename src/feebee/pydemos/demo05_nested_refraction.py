"""Nested refractive volumes."""

from pathlib import Path

from feebee import render_scene

from ._common import main

SCENE = "ex3f_nested_fast"


def run(output_dir, data_dir=Path("data/fast")):
    render_scene(data_dir / SCENE, output_dir, channels="rgb", format="bmp")


if __name__ == "__main__":
    main(run, "demo05_nested_refraction", needs_data=True)
