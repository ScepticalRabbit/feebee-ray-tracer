"""Materials and shading."""

from pathlib import Path

from feebee import render_scene

from ._common import main

SCENE = "ex3e_materials_fast"


def run(output_dir, data_dir=Path("data/fast")):
    render_scene(data_dir / SCENE, output_dir, channels="rgb", format="bmp")


if __name__ == "__main__":
    main(run, "demo04_materials", needs_data=True)
