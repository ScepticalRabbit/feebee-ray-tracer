# ------------------------------------------------------------------------------
# Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
#
# Copyright (c) 2025-2026 The Computer Aided Validation Team
# Licensed under the MIT License (see LICENSE file for details)
# ------------------------------------------------------------------------------
"""Shared execution, metadata and smoke profiles for native benchmarks."""
from __future__ import annotations

import argparse
import datetime
import os
import shlex
import subprocess
import sys

from bench_common import native_exe, repo_root
from benchmark_catalog import BENCHMARKS, binary_name
from benchmark_runner import run_command

ROOT = repo_root()


def main(name: str | None = None, argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    delimiter = argv.index("--") if "--" in argv else len(argv)
    options, extra = argv[:delimiter], argv[delimiter + 1 :]
    parser = argparse.ArgumentParser(description=__doc__)
    if name is None:
        parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument(
        "--profile",
        choices=("default", "smoke"),
        default="default",
    )
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--precision", choices=("f64", "f32"), default="f64")
    parser.add_argument("--simd", choices=("on", "off"), default="on")
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--out-root", type=str, default="out/benchmarks")
    parser.add_argument("--binary", type=str)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(options)

    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be positive")
    if args.lanes is not None and args.lanes < 1:
        parser.error("--lanes must be positive")

    name = name or args.benchmark
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (ROOT / args.out_root / name / stamp).resolve()
    if args.binary:
        binary = ROOT / args.binary
    else:
        exe_name = binary_name(name, args.precision, args.simd, args.lanes)
        binary = native_exe(ROOT / "bin" / exe_name)

    runs = args.runs or (1 if args.profile == "smoke" else 5)
    command = [
        str(binary),
        "--out-dir",
        os.path.relpath(output, ROOT),
        "--runs",
        str(runs),
        "--total-threads",
        "1",
        "--image-out-dir",
        "",
        "--save-strategy",
        "memory",
        "--ray-mode",
        "ray_cast",
    ]
    if args.profile == "smoke":
        command += [
            "--pixels-x",
            "32",
            "--pixels-y",
            "32",
            "--sub-sample",
            "1",
            "--smoke",
            "true",
        ]
    command += extra

    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    try:
        run_command(
            command,
            output,
            {
                "benchmark": name,
                "profile": args.profile,
                "runs": runs,
                "precision": args.precision,
                "simd": args.simd,
                "lanes": args.lanes,
                "ray_mode": "ray_cast",
            },
        )
    except subprocess.CalledProcessError:
        print(
            f"Benchmark failed; see {output / 'stderr.txt'}",
            file=sys.stderr,
        )
        raise
    print(f"Results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
