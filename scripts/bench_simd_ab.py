#!/usr/bin/env python3
"""Build-time SIMD A/B benchmark harness (1T and 8T across B2/B8/G1-G5/B7/T1)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENES_DIR = REPO_ROOT / "out" / "perf_vs_cpp" / "scenes"
EX3C_DIR = REPO_ROOT / "data" / "full" / "ex3c_texture"
OUT_DIR = REPO_ROOT / "out" / "perf_simd"
ZIG_BENCH_PERF = REPO_ROOT / "zig-out" / "bin" / "bench-perf"
ZIG_BENCH_GEOM = REPO_ROOT / "zig-out" / "bin" / "bench-geom"


def ensure_t1_catmull_rom_scene() -> Path:
    """Create T1 (512x512, 16 spp, Catmull-Rom, speckle texture) from ex3c."""
    t1_dir = SCENES_DIR / "T1_catmull_rom_speckle_512_16spp"
    t1_json = t1_dir / "scene.json"
    if t1_json.is_file():
        return t1_dir

    t1_dir.mkdir(parents=True, exist_ok=True)
    src_meta = json.loads((EX3C_DIR / "scene.json").read_text(encoding="utf-8"))

    mesh0 = dict(src_meta["meshes"][0])
    mesh0["material"] = 4  # UNLIT to isolate primary rays + Catmull-Rom tex
    for key in ("coords_file", "normals_file", "uvs_file", "texture_file"):
        fname = mesh0[key]
        dst = t1_dir / fname
        if not dst.exists():
            os.symlink((EX3C_DIR / fname).resolve(), dst)

    # Rescale camera viewport from 640x360 to 512x512 preserving vertical FOV.
    cam0 = dict(src_meta["cameras"][0])
    old_h = float(src_meta["image_height"])
    new_h = 512.0
    new_w = 512.0
    sy = abs(cam0["pixel_spacing"][4]) * (old_h / new_h)
    sx = sy
    cam0["pixel_spacing"] = [sx, 0.0, 0.0, 0.0, -sy, 0.0]
    cam0["pixel_00_center"] = [
        -0.5 * (new_w - 1.0) * sx,
        0.5 * (new_h - 1.0) * sy,
        cam0["pixel_00_center"][2],
    ]

    t1_meta = {
        "image_width": 512,
        "image_height": 512,
        "frame_count": 1,
        "samples": 16,
        "min_samples": 16,
        "adaptive_error_threshold": 0.0,
        "shading": 0,
        "texture_sampler": 3,  # CATMULL_ROM
        "max_depth": 1,
        "min_refractive_depth": 1,
        "refractive_index": src_meta["refractive_index"],
        "background_color": src_meta["background_color"],
        "grayscale": True,
        "cameras": [cam0],
        "meshes": [mesh0],
    }
    t1_json.write_text(json.dumps(t1_meta, indent=2) + "\n", encoding="utf-8")
    return t1_dir


def build_zig_bins(build_flags: list[str]) -> None:
    cmd = [
        "zig",
        "build",
        "install-bench-perf",
        "install-bench-geom",
        "-Doptimize=ReleaseFast",
        "-Dcpu=native",
        *build_flags,
    ]
    print(f"Building: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def run_perf_case(
    case_dir: Path,
    threads: int,
    repeats: int,
    warmups: int,
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            str(ZIG_BENCH_PERF),
            str(case_dir),
            str(repeats),
            str(warmups),
            str(threads),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_geom_case(
    elem: str,
    threads: int,
    repeats: int,
    warmups: int,
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            str(ZIG_BENCH_GEOM),
            "--suffix",
            "geom_1e5",
            "--width",
            "512",
            "--height",
            "320",
            "--spp",
            "4",
            "--runs",
            str(repeats),
            "--warmups",
            str(warmups),
            "--threads",
            str(threads),
            "--elem",
            elem,
            "--json",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_suite(
    label: str,
    build_flags: list[str],
    threads_list: list[int],
    repeats: int,
    warmups: int,
) -> dict[str, Any]:
    t1_dir = ensure_t1_catmull_rom_scene()
    build_zig_bins(build_flags)

    perf_cases = [
        ("B2_tri3_plate_512_16spp", SCENES_DIR / "tri3_plate_512_16spp_1f"),
        ("B8_tri3_plate_512_64spp", SCENES_DIR / "tri3_plate_512_64spp_1f"),
        ("B7_quad8_diffuse_256_8spp", SCENES_DIR / "quad8_cube_diffuse_256_8spp"),
        ("T1_catmull_rom_speckle", t1_dir),
    ]
    geom_elems = [
        ("G1_tri3_geom_1e5", "tri3"),
        ("G2_quad4_geom_1e5", "quad4"),
        ("G3_tri6_geom_1e5", "tri6"),
        ("G4_quad8_geom_1e5", "quad8"),
        ("G5_quad9_geom_1e5", "quad9"),
    ]

    results: dict[str, Any] = {
        "label": label,
        "build_flags": build_flags,
        "cases": {},
    }
    for thr in threads_list:
        print(f"\n--- {label} ({thr}T) ---", flush=True)
        for name, cdir in perf_cases:
            res = run_perf_case(cdir, thr, repeats, warmups)
            results["cases"].setdefault(name, {})[str(thr)] = res
            print(
                f"  {name:<26} | bvh={res['median_bvh_s']*1e3:5.2f}ms "
                f"rend={res['median_render_s']:.4f}s "
                f"tot={res['median_total_s']:.4f}s "
                f"mean={res['image_mean']:.6f}",
                flush=True,
            )
        for name, elem in geom_elems:
            res = run_geom_case(elem, thr, repeats, warmups)
            results["cases"].setdefault(name, {})[str(thr)] = res
            print(
                f"  {name:<26} | bvh={res['median_bvh_s']*1e3:5.2f}ms "
                f"rend={res['median_render_s']:.4f}s "
                f"tot={res['median_total_s']:.4f}s "
                f"mean={res['image_mean']:.6f}",
                flush=True,
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{label}.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)
    return results


def print_comparison(
    base: dict[str, Any],
    variants: list[dict[str, Any]],
    threads_list: list[int],
) -> None:
    for thr in threads_list:
        print(f"\n=== Comparison at {thr}T (Render / Total) ===")
        hdr = f"{'Case':<26} | {'Scalar (s)':>13}"
        for var in variants:
            hdr += f" | {var['label']:>13} | {'Gain':>6}"
        print(hdr)
        print("-" * len(hdr))
        for cname, bmap in base["cases"].items():
            b_r = bmap[str(thr)]["median_render_s"]
            b_t = bmap[str(thr)]["median_total_s"]
            row = f"{cname:<26} | {b_r:6.4f}/{b_t:6.4f}"
            for var in variants:
                v_r = var["cases"][cname][str(thr)]["median_render_s"]
                v_t = var["cases"][cname][str(thr)]["median_total_s"]
                gain_r = b_r / v_r
                row += f" | {v_r:6.4f}/{v_t:6.4f} | {gain_r:5.2f}x"
            print(row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        required=True,
        help="Spec entries as 'label:flag1,flag2' (first entry is baseline)",
    )
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()

    runs: list[dict[str, Any]] = []
    for spec in args.variants:
        label, _, flags_str = spec.partition(":")
        flags = [f for f in flags_str.split(",") if f]
        runs.append(
            run_suite(label, flags, args.threads, args.repeats, args.warmups)
        )

    if len(runs) > 1:
        print_comparison(runs[0], runs[1:], args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
