# ------------------------------------------------------------------------------
# Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
#
# Copyright (c) 2025-2026 The Computer Aided Validation Team
# Licensed under the MIT License (see LICENSE file for details)
# ------------------------------------------------------------------------------
"""Canonical native benchmark targets, installed names and build commands."""
from __future__ import annotations

from bench_common import repo_root

BENCHMARKS = (
    "fullraster",
    "geom",
)


def binary_name(
    name: str,
    precision: str = "f64",
    simd: str = "on",
    lanes: int | None = None,
) -> str:
    suffix = "simd" if simd == "on" else "scalar"
    default_lanes = 8 if precision == "f64" else 16
    width = f"_v{lanes}" if lanes and lanes != default_lanes else ""
    return f"bench_{name}_{precision}_{suffix}{width}"


def _local_fork_flags() -> list[str]:
    root = repo_root()
    flags: list[str] = []
    dep_path = root.parent / "lagomath"
    if (dep_path / "build.zig.zon").is_file():
        flags.append("--fork=../lagomath")
    return flags


def build_command(
    name: str,
    precision: str = "f64",
    simd: str = "on",
    lanes: int | None = None,
    optimize: str = "ReleaseFast",
) -> list[str]:
    target_step = "install-bench-" + name.replace("_", "-")
    command = [
        "zig",
        "build",
        *_local_fork_flags(),
        target_step,
        "--prefix",
        ".",
        f"-Doptimize={optimize}",
        f"-Dprecision={precision}",
        f"-Dsimd={simd}",
    ]
    if lanes:
        command.append(f"-Dsimd-vector-width={lanes}")
    return command
