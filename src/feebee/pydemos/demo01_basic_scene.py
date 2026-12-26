"""Plate with a hole."""

from pathlib import Path

from feebee import render_scene

from ._common import main

SCENE = "ex3a_basic_fast"


def run(output_dir, data_dir=Path("data/fast")):
    render_scene(data_dir / SCENE, output_dir, channels="rgb", format="bmp")


if __name__ == "__main__":
    main(run, "demo01_basic_scene", needs_data=True)
