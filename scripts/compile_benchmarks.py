#!/usr/bin/env python3
# ------------------------------------------------------------------------------
# Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
#
# Copyright (c) 2025-2026 The Computer Aided Validation Team
# Licensed under the MIT License (see LICENSE file for details)
# ------------------------------------------------------------------------------
"""Compile Feebee benchmark binaries into ./bin/."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import pathlib
import shlex
import subprocess

from bench_common import repo_root
from benchmark_catalog import BENCHMARKS, build_command

ROOT = repo_root()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmarks",
        nargs="*",
        help="Benchmark names (default: all catalog benchmarks)",
    )
    parser.add_argument("--precision", choices=("f64", "f32"), default="f64")
    parser.add_argument("--simd", choices=("on", "off"), default="on")
    parser.add_argument("--lanes", type=int)
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Concurrent benchmark builds (default: 2)",
    )
    parser.add_argument(
        "--bin-dir",
        type=pathlib.Path,
        default=ROOT / "bin",
        help="Output directory for benchmark binaries",
    )
    parser.add_argument(
        "--optimize",
        choices=("Debug", "ReleaseSafe", "ReleaseFast", "ReleaseSmall"),
        default="ReleaseFast",
        help="Zig build mode",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    names = tuple(dict.fromkeys(args.benchmarks or BENCHMARKS))
    bin_dir = args.bin_dir.resolve()

    if args.lanes is not None and args.lanes < 1:
        parser.error("--lanes must be positive")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for name in names:
        if name not in BENCHMARKS:
            parser.error(f"Unknown benchmark: {name}")

    def compile_one(name: str) -> None:
        command = build_command(
            name,
            precision=args.precision,
            simd=args.simd,
            lanes=args.lanes,
            optimize=args.optimize,
        )
        if bin_dir != ROOT / "bin":
            command.extend(("--prefix-exe-dir", str(bin_dir)))
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compile_one, names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
