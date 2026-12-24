#!/usr/bin/env python3
"""Blender Cycles CPU benchmark on Riley-style large geometry meshes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from blender_bench_common import (
    add_pinhole_camera,
    add_unlit_mesh,
    configure_cycles_scene,
    fov_y_for_plate,
    print_result_table,
    time_cycles_render,
)


PLATE_W = 16.0
PLATE_H = 10.0
CAM_DIST = 20.0
DEFAULT_ELEMENTS = ("tri3", "quad4")


def run_benchmark(
    suffix: str = "geom_1e5",
    width: int = 512,
    height: int = 320,
    spp: int = 4,
    threads: int = 1,
    repeats: int = 3,
    elements: tuple[str, ...] = DEFAULT_ELEMENTS,
    data_root: Path = Path("data/bench"),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for elem in elements:
        mesh_dir = data_root / f"{elem}_{suffix}"
        if not (mesh_dir / "coords.csv").exists():
            raise FileNotFoundError(
                f"Missing {mesh_dir}. Generate it first with:\n"
                f"  .venv/bin/python data/bench/gen_bench_data.py "
                f"--sizes {suffix.replace('geom_', '')}"
            )
        coords = np.loadtxt(
            mesh_dir / "coords.csv",
            delimiter=",",
            dtype=np.float64,
        )
        conn = np.loadtxt(
            mesh_dir / "connect.csv",
            delimiter=",",
            dtype=np.int64,
        )
        scene = configure_cycles_scene(width, height, spp, threads)
        add_unlit_mesh(scene, f"Geom_{elem}", coords, conn)
        add_pinhole_camera(
            scene,
            location=(PLATE_W * 0.5, PLATE_H * 0.5, CAM_DIST),
            vertical_fov_rad=fov_y_for_plate(PLATE_H, CAM_DIST),
        )
        stats = time_cycles_render(scene, width, height, spp, repeats)
        stats["case"] = f"{elem}_{suffix}"
        stats["elements"] = int(len(conn))
        rows.append(stats)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Blender Cycles CPU on Riley-style geom meshes."
    )
    parser.add_argument("--suffix", default="geom_1e5")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--spp", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    rows = run_benchmark(
        suffix=args.suffix,
        width=args.width,
        height=args.height,
        spp=args.spp,
        threads=args.threads,
        repeats=args.runs,
    )
    print(
        f"Blender Cycles CPU — Geom Benchmark "
        f"({args.suffix}, {args.width}x{args.height}, "
        f"{args.spp} spp, {args.threads}T)"
    )
    print_result_table(rows)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
