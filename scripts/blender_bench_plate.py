#!/usr/bin/env python3
"""Blender Cycles CPU benchmark on the 400-element TRI3 plate (B1 & B2)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from blender_bench_common import (
    add_pinhole_camera,
    add_unlit_mesh,
    configure_cycles_scene,
    print_result_table,
    time_cycles_render,
)


DEFAULT_SCENE_DIR = Path("data/fast/ex3a_basic_fast")
PLATE_CASES = (
    ("B1_tri3_plate_256_16spp", 256, 256, 16),
    ("B2_tri3_plate_512_16spp", 512, 512, 16),
)


def load_plate_mesh(scene_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads((scene_dir / "scene.json").read_text())
    mesh_info = meta["meshes"][0]
    elem_count = int(mesh_info["element_count"])
    raw = np.fromfile(scene_dir / "mesh_0_coords.bin", dtype=np.float64)
    frame0 = raw[: elem_count * 3 * 3]
    coords = frame0.reshape(elem_count * 3, 3)
    conn = np.arange(elem_count * 3, dtype=np.int64).reshape(elem_count, 3)
    return coords, conn


def run_benchmark(
    threads: int = 1,
    repeats: int = 3,
    scene_dir: Path = DEFAULT_SCENE_DIR,
) -> list[dict[str, Any]]:
    coords, conn = load_plate_mesh(scene_dir)
    rows: list[dict[str, Any]] = []
    for case_name, width, height, spp in PLATE_CASES:
        scene = configure_cycles_scene(
            width,
            height,
            spp,
            threads,
            bg_rgb=(0.7, 0.7, 0.7),
        )
        add_unlit_mesh(
            scene,
            "PlateTri3",
            coords,
            conn,
            fg_rgb=(0.25, 0.42, 0.62),
        )
        add_pinhole_camera(
            scene,
            location=(0.0, 0.0, 0.0),
            vertical_fov_rad=math.radians(20.0),
        )
        stats = time_cycles_render(scene, width, height, spp, repeats)
        stats["case"] = case_name
        stats["elements"] = int(len(conn))
        rows.append(stats)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Blender Cycles CPU on B1/B2 TRI3 plate workloads."
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    rows = run_benchmark(
        threads=args.threads,
        repeats=args.runs,
        scene_dir=args.scene_dir,
    )
    print(f"Blender Cycles CPU — Plate Benchmark ({args.threads}T)")
    print_result_table(rows)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
