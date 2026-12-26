"""Stereo and thin-lens depth of field."""

from pathlib import Path

from feebee import render_scene

from ._common import main

SCENE = "ex3h_dof_stereo_fast"


def run(output_dir, data_dir=Path("data/fast")):
    render_scene(data_dir / SCENE, output_dir, channels="rgb", format="bmp")


if __name__ == "__main__":
    main(run, "demo07_dof_stereo", needs_data=True)
