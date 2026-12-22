#!/usr/bin/env python3
"""Run all Blender Cycles CPU benchmarks and save a combined JSON summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import blender_bench_geom
import blender_bench_plate
from blender_bench_common import print_result_table


DEFAULT_OUT_JSON = Path("out/blender_bench/results.json")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run all Blender Cycles CPU benchmark suites."
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--geom-suffix", default="geom_1e5")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(
        blender_bench_plate.run_benchmark(
            threads=args.threads,
            repeats=args.runs,
        )
    )
    all_rows.extend(
        blender_bench_geom.run_benchmark(
            suffix=args.geom_suffix,
            threads=args.threads,
            repeats=args.runs,
        )
    )

    print(f"\nBlender Cycles CPU — All Benchmarks ({args.threads}T)")
    print_result_table(all_rows)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"\nSaved combined results to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
