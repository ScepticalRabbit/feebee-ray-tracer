#!/usr/bin/env python3
"""Run Feebee sphere benchmarks across 200, 2000, and 20000 elements."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SPHERE_SIZES = ("sphere200", "sphere2000", "sphere20000")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Feebee curved-sphere benchmarks (200, 2000, 20000) "
            "across all element types."
        )
    )
    parser.add_argument(
        "--bvh-backend",
        choices=("classic", "tinycurve", "tinybvh"),
        default="classic",
        help="BVH backend to benchmark (default: classic)",
    )
    parser.add_argument(
        "--aabb-strat",
        choices=("expand", "bezier"),
        default="expand",
        help="Higher-order element AABB strategy (default: expand)",
    )
    parser.add_argument(
        "--bezier-subdivs",
        type=int,
        default=0,
        help="De Casteljau subdivision depth for bezier AABBs (default: 0)",
    )
    parser.add_argument(
        "--elem",
        default=None,
        help="Optional single element type filter (e.g. tri6)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Image width in pixels (default: 512)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Image height in pixels (default: 512)",
    )
    parser.add_argument(
        "--spp",
        type=int,
        default=1,
        help="Samples per pixel (default: 1)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Timed repeats per case (default: 5)",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=1,
        help="Warmup runs per case (default: 1)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Worker threads (0 = auto, 1 = serial; default: 0)",
    )
    parser.add_argument(
        "--ray-mode",
        choices=("ray_trace", "ray_cast"),
        default="ray_cast",
        help="Ray mode: ray_cast or ray_trace (default: ray_cast)",
    )
    parser.add_argument(
        "--sample-mode",
        choices=("sobol", "rect"),
        default="rect",
        help="Pixel sample mode: rect or sobol (default: rect)",
    )
    parser.add_argument(
        "--subpx",
        type=int,
        default=1,
        help="Subpixel grid N for rect mode (N x N rays/px; default: 1)",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory to save rendered BMP images",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip building zig-out/bin/bench-geom",
    )
    parser.add_argument(
        "--optimize",
        default="ReleaseFast",
        help="Zig optimize mode when building (default: ReleaseFast)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    if not args.skip_build:
        build_cmd = [
            "./zigdev.sh",
            "install-bench-geom",
            f"-Doptimize={args.optimize}",
        ]
        subprocess.run(build_cmd, cwd=repo_root, check=True)

    bench_bin = repo_root / "zig-out" / "bin" / "bench-geom"
    for suffix in SPHERE_SIZES:
        print("=" * 72)
        print(
            f"Sphere benchmark: {suffix} | backend={args.bvh_backend} "
            f"aabb={args.aabb_strat} subdivs={args.bezier_subdivs}"
        )
        print("=" * 72)
        cmd = [
            str(bench_bin),
            "--suffix",
            suffix,
            "--bvh-backend",
            args.bvh_backend,
            "--aabb-strat",
            args.aabb_strat,
            "--bezier-subdivs",
            str(args.bezier_subdivs),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--spp",
            str(args.spp),
            "--runs",
            str(args.runs),
            "--warmups",
            str(args.warmups),
            "--threads",
            str(args.threads),
            "--ray-mode",
            args.ray_mode,
            "--sample-mode",
            args.sample_mode,
            "--subpx",
            str(args.subpx),
        ]
        if args.elem:
            cmd.extend(["--elem", args.elem])
        if args.save_dir:
            cmd.extend(["--save-dir", args.save_dir])
        subprocess.run(cmd, cwd=repo_root, check=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
