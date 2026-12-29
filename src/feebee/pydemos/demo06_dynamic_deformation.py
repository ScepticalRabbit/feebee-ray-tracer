"""Multi-frame dynamic deformation."""

from pathlib import Path

from feebee import render_scene

from ._common import main

SCENE = "ex3g_dynamic_fast"


def run(output_dir, data_dir=Path("data/fast")):
    render_scene(data_dir / SCENE, output_dir, channels="mono", format="tiff")


if __name__ == "__main__":
    main(run, "demo06_dynamic_deformation", needs_data=True)
