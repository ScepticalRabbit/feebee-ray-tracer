#!/usr/bin/env python3
"""Multi-threaded scaling & Amdahl benchmark: Zig vs C++ Feebee vs Blender."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

import pyvale.data as dataset
from pyvale.data import EElemTest
from pyvale.feebee import RenderType, Scene, render_scene
from pyvale.feebee.rtcamera import Camera
from pyvale.feebee.rtmaincpp import cpp_render_scene
from pyvale.feebee.rtmesh import Anchor, Axis, simdata_to_rtmesh
from pyvale.feebee.rtoutputformat import (
    BitDepth,
    ChannelCount,
    ImageFormat,
    OutputFormat,
)
from pyvale.render import (
    EFeebeeMaterialType,
    EFeebeeShading,
    FeebeeConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import blender_bench_common as bbc  # noqa: E402
import blender_bench_plate as bbp  # noqa: E402
import export_feebee_fast as exporter  # noqa: E402

SCENES_DIR = REPO_ROOT / "out" / "perf_vs_cpp" / "scenes"
GOLD_DIR = REPO_ROOT / "out" / "perf_vs_cpp" / "gold"
OUT_DIR = REPO_ROOT / "out" / "perf_mt"
ZIG_BENCH_PERF = REPO_ROOT / "zig-out" / "bin" / "bench-perf"
ZIG_BENCH_GEOM = REPO_ROOT / "zig-out" / "bin" / "bench-geom"

DEFAULT_THREADS = [1, 2, 4, 6, 8]
PHYSICAL_CORES = 8
PLATE_W = 16.0
PLATE_H = 10.0
CAM_DIST = 20.0


def fit_amdahl_serial_fraction(
    threads: list[int],
    speedups: list[float],
) -> float:
    """Least-squares fit of Amdahl serial fraction f_s in [0, 1]."""
    grid = np.linspace(0.0, 1.0, 200_001)
    n_arr = np.asarray(threads, dtype=float)
    s_obs = np.asarray(speedups, dtype=float)
    preds = 1.0 / (grid[:, None] + (1.0 - grid[:, None]) / n_arr[None, :])
    err = np.sum((preds - s_obs[None, :]) ** 2, axis=1)
    return float(grid[int(np.argmin(err))])


def point_serial_fraction(threads: int, speedup: float) -> float | None:
    """Pointwise implied Amdahl serial fraction for N > 1."""
    if threads <= 1 or speedup <= 0.0:
        return None
    return (1.0 / speedup - 1.0 / float(threads)) / (
        1.0 - 1.0 / float(threads)
    )


def _make_plate_scene(width: int, height: int) -> Scene:
    plate = simdata_to_rtmesh(
        dataset.render_mechanical_3d_path(),
        target_size=0.4,
        size_axis="Y",
        world_position=np.array((0.0, 0.0, -1.5)),
        anchor="CENTER",
    )
    plate.set_colour(np.array((0.25, 0.42, 0.62)), material_type="UNLIT")
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.0)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=20.0,
    )
    scene = Scene()
    scene.add_rtmesh(plate)
    scene.add_camera(cam)
    return scene


def _make_cube_diffuse_scene(width: int, height: int) -> Scene:
    rot = Rotation.from_euler("xz", [35.0, 20.0], degrees=True)
    mesh = simdata_to_rtmesh(
        dataset.element_case_output_path(EElemTest.HEX20),
        target_size=0.45,
        size_axis=Axis.Y,
        world_position=np.array((0.0, 0.0, -1.5)),
        anchor=Anchor.CENTER,
        world_rotation=rot,
    )
    mesh.set_colour(
        np.array((0.35, 0.55, 0.85)),
        material_type=EFeebeeMaterialType.DIFFUSE,
    )
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.0)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=24.0,
    )
    scene = Scene()
    scene.add_rtmesh(mesh)
    scene.add_camera(cam)
    return scene


def _ensure_exported_scene(
    name: str,
    scene: Scene,
    cfg: FeebeeConfig,
    width: int,
    height: int,
) -> Path:
    case_dir = SCENES_DIR / name
    if (case_dir / "scene.json").is_file():
        return case_dir
    exporter.DATA_ROOT = SCENES_DIR
    exporter.GOLD_ROOT = GOLD_DIR
    exporter.export_native_scene(
        name,
        scene,
        cfg,
        width,
        height,
        grayscale=False,
        render_type=RenderType.STATIC,
        frames_to_render=0,
    )
    return case_dir


def bench_zig_perf(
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
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def bench_cpp_perf(
    scene: Scene,
    cfg: FeebeeConfig,
    width: int,
    height: int,
    threads: int,
    repeats: int,
    warmups: int,
) -> dict[str, Any]:
    image_format = ImageFormat(
        output_format=OutputFormat.IMG_BMP_24BIT,
        channel_count=ChannelCount.RGB,
        grayscale=False,
    )
    os.environ["OMP_NUM_THREADS"] = str(threads)
    for _ in range(warmups):
        _ = render_scene(
            height,
            width,
            scene,
            cfg,
            render_type=RenderType.STATIC,
            frames_to_render=0,
            image_format=image_format,
            omp_thread_count=threads,
            return_images=True,
        )

    times: list[float] = []
    last_img = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_img = render_scene(
            height,
            width,
            scene,
            cfg,
            render_type=RenderType.STATIC,
            frames_to_render=0,
            image_format=image_format,
            omp_thread_count=threads,
            return_images=True,
        )
        times.append(time.perf_counter() - t0)

    assert last_img is not None
    med_s = float(np.median(times))
    total_rays = width * height * cfg.antialiasing_samples
    return {
        "threads": threads,
        "median_total_s": med_s,
        "min_total_s": float(min(times)),
        "max_total_s": float(max(times)),
        "m_rays_per_s_total": (total_rays / med_s) / 1.0e6,
        "image_mean": float(np.asarray(last_img, dtype=np.float64).mean()),
    }


def bench_blender_plate(
    width: int,
    height: int,
    spp: int,
    threads: int,
    repeats: int,
) -> dict[str, Any]:
    coords, conn = bbp.load_plate_mesh(
        REPO_ROOT / "data" / "fast" / "ex3a_basic_fast"
    )
    scene = bbc.configure_cycles_scene(
        width,
        height,
        spp,
        threads,
        bg_rgb=(0.7, 0.7, 0.7),
    )
    bbc.add_unlit_mesh(
        scene,
        "PlateTri3",
        coords,
        conn,
        fg_rgb=(0.25, 0.42, 0.62),
    )
    bbc.add_pinhole_camera(
        scene,
        location=(0.0, 0.0, 0.0),
        vertical_fov_rad=math.radians(20.0),
    )
    return bbc.time_cycles_render(scene, width, height, spp, repeats)


def bench_zig_geom(
    elem_name: str,
    suffix: str,
    width: int,
    height: int,
    spp: int,
    threads: int,
    repeats: int,
    warmups: int,
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            str(ZIG_BENCH_GEOM),
            "--suffix",
            suffix,
            "--width",
            str(width),
            "--height",
            str(height),
            "--spp",
            str(spp),
            "--runs",
            str(repeats),
            "--warmups",
            str(warmups),
            "--threads",
            str(threads),
            "--elem",
            elem_name,
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def bench_cpp_geom(
    elem_name: str,
    suffix: str,
    width: int,
    height: int,
    spp: int,
    threads_list: list[int],
    repeats: int,
    warmups: int,
) -> dict[int, dict[str, Any]]:
    mesh_dir = REPO_ROOT / "data" / "bench" / f"{elem_name}_{suffix}"
    coords = np.loadtxt(mesh_dir / "coords.csv", delimiter=",", dtype=np.float64)
    conn = np.loadtxt(mesh_dir / "connect.csv", delimiter=",", dtype=np.int64)
    elem_count = conn.shape[0]

    elem_coords = np.ascontiguousarray(coords[conn], dtype=np.float64)
    coords_expanded = [elem_coords[None, :, :, :]]

    elem_normals = np.zeros_like(elem_coords)
    elem_normals[:, :, 2] = 1.0
    normals_expanded = [np.ascontiguousarray(elem_normals[None, :, :, :])]

    centroids = elem_coords.mean(axis=1)
    colors = np.empty((1, elem_count, 3), dtype=np.float64)
    colors[0, :, 0] = centroids[:, 0] / PLATE_W
    colors[0, :, 1] = centroids[:, 1] / PLATE_H
    colors[0, :, 2] = 0.5
    face_colors = [np.ascontiguousarray(colors)]

    px_dx = PLATE_W / float(width)
    px_dy = PLATE_H / float(height)
    cam_center = [
        np.array([PLATE_W * 0.5, PLATE_H * 0.5, CAM_DIST], dtype=np.float64)
    ]
    pixel_00 = [
        np.array([0.5 * px_dx, PLATE_H - 0.5 * px_dy, 0.0], dtype=np.float64)
    ]
    px_spacing = [
        np.array([[px_dx, 0.0, 0.0], [0.0, -px_dy, 0.0]], dtype=np.float64)
    ]
    defocus = [np.zeros((2, 3), dtype=np.float64)]
    uvs = [np.empty((0, 0, 2), dtype=np.float64)]
    textures = [np.empty((0, 0), dtype=np.float64)]
    bg_color = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    images = np.empty((1, 1, height, width, 1), dtype=np.float64)

    out: dict[int, dict[str, Any]] = {}
    total_rays = width * height * spp
    for threads in threads_list:
        os.environ["OMP_NUM_THREADS"] = str(threads)

        def invoke() -> None:
            cpp_render_scene(
                height,
                width,
                spp,
                spp,
                0.0,
                None,
                1,
                cam_center,
                pixel_00,
                px_spacing,
                defocus,
                coords_expanded,
                normals_expanded,
                face_colors,
                uvs,
                textures,
                [0],
                [4],
                [1.0, 1.0],
                [0],
                [1],
                [1.0],
                bg_color,
                0,
                0,
                1,
                1,
                True,
                OutputFormat.IMG_BMP_24BIT,
                BitDepth.BIT_8,
                ChannelCount.MONO,
                threads,
                0,
                images,
            )

        for _ in range(warmups):
            invoke()
        times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            invoke()
            times.append(time.perf_counter() - t0)
        med_s = float(np.median(times))
        out[threads] = {
            "threads": threads,
            "median_total_s": med_s,
            "min_total_s": float(min(times)),
            "max_total_s": float(max(times)),
            "m_rays_per_s_total": (total_rays / med_s) / 1.0e6,
            "image_mean": float(images.mean()),
        }
    return out


def bench_blender_geom(
    elem_name: str,
    suffix: str,
    width: int,
    height: int,
    spp: int,
    threads_list: list[int],
    repeats: int,
) -> dict[int, dict[str, Any]]:
    mesh_dir = REPO_ROOT / "data" / "bench" / f"{elem_name}_{suffix}"
    coords = np.loadtxt(mesh_dir / "coords.csv", delimiter=",", dtype=np.float64)
    conn = np.loadtxt(mesh_dir / "connect.csv", delimiter=",", dtype=np.int64)
    out: dict[int, dict[str, Any]] = {}
    for threads in threads_list:
        scene = bbc.configure_cycles_scene(width, height, spp, threads)
        bbc.add_unlit_mesh(scene, f"Geom_{elem_name}", coords, conn)
        bbc.add_pinhole_camera(
            scene,
            location=(PLATE_W * 0.5, PLATE_H * 0.5, CAM_DIST),
            vertical_fov_rad=bbc.fov_y_for_plate(PLATE_H, CAM_DIST),
        )
        out[threads] = bbc.time_cycles_render(
            scene, width, height, spp, repeats
        )
    return out


def compute_amdahl_series(
    workload: str,
    renderer: str,
    metric: str,
    primary_rays: int,
    points: list[tuple[int, float, float, float]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute Amdahl rows and summary for [(threads, med_s, min_s, max_s)]."""
    points_sorted = sorted(points, key=lambda item: item[0])
    base_threads, base_med, _, _ = points_sorted[0]
    assert base_threads == 1

    all_t = [pt[0] for pt in points_sorted]
    all_s = [base_med / pt[1] for pt in points_sorted]

    phys_pairs = [(t, s) for t, s in zip(all_t, all_s) if t <= PHYSICAL_CORES]
    phys_t = [p[0] for p in phys_pairs]
    phys_s = [p[1] for p in phys_pairs]

    fs_phys = fit_amdahl_serial_fraction(phys_t, phys_s)
    fp_phys = 1.0 - fs_phys
    s_inf_phys = math.inf if fs_phys == 0.0 else 1.0 / fs_phys

    fs_all = fit_amdahl_serial_fraction(all_t, all_s)
    fp_all = 1.0 - fs_all
    s_inf_all = math.inf if fs_all == 0.0 else 1.0 / fs_all

    rows: list[dict[str, Any]] = []
    for (threads, med_s, min_s, max_s), speedup in zip(points_sorted, all_s):
        eff = speedup / float(threads)
        pt_fs = point_serial_fraction(threads, speedup)
        pred_s = 1.0 / (fs_phys + (1.0 - fs_phys) / float(threads))
        abs_err = abs(pred_s - speedup)
        rel_err = abs_err / speedup if speedup > 0.0 else 0.0
        rows.append(
            {
                "workload": workload,
                "renderer": renderer,
                "metric": metric,
                "threads": threads,
                "median_s": med_s,
                "min_s": min_s,
                "max_s": max_s,
                "m_rays_per_s": (primary_rays / med_s) / 1.0e6,
                "speedup": speedup,
                "efficiency": eff,
                "point_serial_fraction": pt_fs,
                "fitted_fs_phys8": fs_phys,
                "fitted_fp_phys8": fp_phys,
                "fitted_s_inf_phys8": s_inf_phys,
                "fitted_fs_all": fs_all,
                "fitted_fp_all": fp_all,
                "predicted_speedup_phys8": pred_s,
                "abs_speedup_err_phys8": abs_err,
                "rel_speedup_err_phys8": rel_err,
            }
        )

    s_at = {row["threads"]: row["speedup"] for row in rows}
    t_at = {row["threads"]: row["median_s"] for row in rows}
    summary = {
        "workload": workload,
        "renderer": renderer,
        "metric": metric,
        "t1_s": t_at.get(1),
        "t4_s": t_at.get(4),
        "t8_s": t_at.get(8),
        "s4": s_at.get(4),
        "s8": s_at.get(8),
        "e8": (s_at[8] / 8.0) if 8 in s_at else None,
        "fs_phys8": fs_phys,
        "fp_phys8": fp_phys,
        "s_inf_phys8": s_inf_phys,
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            fmt_row = {}
            for key, val in row.items():
                if val is None:
                    fmt_row[key] = ""
                elif isinstance(val, float):
                    fmt_row[key] = (
                        "inf" if math.isinf(val) else f"{val:.6f}"
                    )
                else:
                    fmt_row[key] = val
            writer.writerow(fmt_row)


def write_report(
    path: Path,
    threads_list: list[int],
    summaries: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Multi-Threaded Scaling & Amdahl Analysis Report\n")
    lines.append("## 1. Environment & Build Configuration\n")
    lines.append(f"- **CPU:** {meta['cpu']} (8 physical cores, 16 threads)")
    lines.append(f"- **OS:** {meta['os']}")
    lines.append(
        f"- **Zig:** `{meta['zig_version']}` "
        f"(`ReleaseFast`, `f64`, native)"
    )
    lines.append(f"- **Blender:** `{meta['blender_version']}` (Cycles CPU)")
    lines.append(f"- **Threads swept:** `{threads_list}`")
    lines.append(
        f"- **Repeats:** {meta['repeats']} (plate/diffuse), "
        f"{meta['geom_repeats']} (geom_1e5), "
        f"{meta['blender_repeats']} (Blender)\n"
    )

    lines.append("## 2. Amdahl Summary (Physical Cores 1..8)\n")
    lines.append(
        "| Workload | Renderer | Metric | 1T (s) | 4T (s) | 8T (s) | "
        "S(4) | S(8) | E(8) | f_s | f_p | S_inf |"
    )
    lines.append(
        "| :--- | :--- | :--- | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for item in summaries:
        s_inf = (
            "inf"
            if math.isinf(item["s_inf_phys8"])
            else f"{item['s_inf_phys8']:.1f}x"
        )
        t1 = f"{item['t1_s']:.4f}" if item["t1_s"] is not None else "—"
        t4 = f"{item['t4_s']:.4f}" if item["t4_s"] is not None else "—"
        t8 = f"{item['t8_s']:.4f}" if item["t8_s"] is not None else "—"
        s4 = f"{item['s4']:.2f}x" if item["s4"] is not None else "—"
        s8 = f"{item['s8']:.2f}x" if item["s8"] is not None else "—"
        e8 = f"{item['e8']*100.0:.1f}%" if item["e8"] is not None else "—"
        lines.append(
            f"| `{item['workload']}` | {item['renderer']} | {item['metric']} | "
            f"{t1} | {t4} | {t8} | {s4} | {s8} | {e8} | "
            f"{item['fs_phys8']:.4f} | {item['fp_phys8']:.4f} | {s_inf} |"
        )

    lines.append("\n## 3. Per-Thread Scaling Breakdown\n")
    workloads_seen: list[str] = []
    for row in rows:
        if row["workload"] not in workloads_seen:
            workloads_seen.append(row["workload"])

    for wk in workloads_seen:
        lines.append(f"### `{wk}`\n")
        lines.append(
            "| Renderer | Metric | T | Median (s) | M rays/s | "
            "Speedup | Eff (%) | Point f_s | Amdahl Pred |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for row in rows:
            if row["workload"] != wk:
                continue
            pt_fs = (
                "—"
                if row["point_serial_fraction"] is None
                else f"{row['point_serial_fraction']:.4f}"
            )
            lines.append(
                f"| {row['renderer']} | {row['metric']} | {row['threads']} | "
                f"{row['median_s']:.4f} | {row['m_rays_per_s']:.2f} | "
                f"{row['speedup']:.2f}x | {row['efficiency']*100.0:.1f}% | "
                f"{pt_fs} | {row['predicted_speedup_phys8']:.2f}x |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=DEFAULT_THREADS,
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--geom-repeats", type=int, default=7)
    parser.add_argument("--blender-repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--skip-blender", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    threads_list = sorted(set(args.threads))
    if 1 not in threads_list:
        threads_list = [1] + threads_list

    zig_ver = subprocess.run(
        ["zig", "version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    blender_ver = "skipped"
    if not args.skip_blender:
        import bpy

        blender_ver = bpy.app.version_string

    all_rows: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    raw_results: dict[str, Any] = {}

    # 1. Plate workloads: B8 (512x512 64spp) & B2 (512x512 16spp)
    plate_specs = [
        ("B8_tri3_plate_512_64spp", 512, 512, 64),
        ("B2_tri3_plate_512_16spp", 512, 512, 16),
    ]
    for name, width, height, spp in plate_specs:
        print(f"\n=== {name} ({width}x{height}, {spp} spp) ===", flush=True)
        cfg = FeebeeConfig(
            background_colour=np.array((0.7, 0.7, 0.7)),
            antialiasing_samples=spp,
            min_samples=spp,
            adaptive_error_threshold=0.0,
            shading=EFeebeeShading.FLAT,
            max_depth=1,
            print_level=0,
        )
        scene = _make_plate_scene(width, height)
        export_name = (
            "tri3_plate_512_16spp_1f"
            if spp == 16
            else "tri3_plate_512_64spp_1f"
        )
        case_dir = _ensure_exported_scene(export_name, scene, cfg, width, height)
        primary_rays = width * height * spp

        zig_rend_pts: list[tuple[int, float, float, float]] = []
        zig_tot_pts: list[tuple[int, float, float, float]] = []
        cpp_tot_pts: list[tuple[int, float, float, float]] = []
        bl_rend_pts: list[tuple[int, float, float, float]] = []
        bl_tot_pts: list[tuple[int, float, float, float]] = []
        wk_raw: dict[str, Any] = {"zig": {}, "cpp": {}, "blender": {}}

        for thr in threads_list:
            zres = bench_zig_perf(case_dir, thr, args.repeats, args.warmups)
            cres = bench_cpp_perf(
                scene, cfg, width, height, thr, args.repeats, args.warmups
            )
            wk_raw["zig"][str(thr)] = zres
            wk_raw["cpp"][str(thr)] = cres
            zig_rend_pts.append(
                (
                    thr,
                    zres["median_render_s"],
                    zres["min_render_s"],
                    zres["max_render_s"],
                )
            )
            zig_tot_pts.append(
                (
                    thr,
                    zres["median_total_s"],
                    zres["min_total_s"],
                    zres["max_total_s"],
                )
            )
            cpp_tot_pts.append(
                (
                    thr,
                    cres["median_total_s"],
                    cres["min_total_s"],
                    cres["max_total_s"],
                )
            )
            msg = (
                f"  T={thr:2d} | Zig rend={zres['median_render_s']:.4f}s "
                f"tot={zres['median_total_s']:.4f}s | "
                f"C++ tot={cres['median_total_s']:.4f}s"
            )
            if not args.skip_blender:
                bres = bench_blender_plate(
                    width, height, spp, thr, args.blender_repeats
                )
                wk_raw["blender"][str(thr)] = bres
                bl_rend_pts.append(
                    (
                        thr,
                        bres["median_render_s"],
                        bres["median_render_s"],
                        bres["median_render_s"],
                    )
                )
                bl_tot_pts.append(
                    (
                        thr,
                        bres["median_total_s"],
                        bres["median_total_s"],
                        bres["median_total_s"],
                    )
                )
                msg += (
                    f" | Blender rend={bres['median_render_s']:.4f}s "
                    f"tot={bres['median_total_s']:.4f}s"
                )
            print(msg, flush=True)

        raw_results[name] = wk_raw
        for rname, mname, pts in [
            ("Zig Feebee", "render", zig_rend_pts),
            ("Zig Feebee", "total", zig_tot_pts),
            ("C++ Feebee", "total", cpp_tot_pts),
        ]:
            r_rows, r_sum = compute_amdahl_series(
                name, rname, mname, primary_rays, pts
            )
            all_rows.extend(r_rows)
            all_summaries.append(r_sum)
        if not args.skip_blender:
            for mname, pts in [("render", bl_rend_pts), ("total", bl_tot_pts)]:
                r_rows, r_sum = compute_amdahl_series(
                    name, "Blender Cycles", mname, primary_rays, pts
                )
                all_rows.extend(r_rows)
                all_summaries.append(r_sum)

    # 2. Large-mesh geometry workloads: G1 (tri3), G2 (quad4), G4 (quad8)
    geom_specs = [
        ("G1_tri3_geom_1e5", "tri3", True),
        ("G2_quad4_geom_1e5", "quad4", True),
        ("G4_quad8_geom_1e5", "quad8", False),
    ]
    g_w, g_h, g_spp = 512, 320, 4
    g_rays = g_w * g_h * g_spp
    for name, elem, has_blender in geom_specs:
        print(f"\n=== {name} ({g_w}x{g_h}, {g_spp} spp) ===", flush=True)
        cpp_map = bench_cpp_geom(
            elem, "geom_1e5", g_w, g_h, g_spp, threads_list,
            args.geom_repeats, args.warmups,
        )
        bl_map: dict[int, dict[str, Any]] = {}
        if has_blender and not args.skip_blender:
            bl_map = bench_blender_geom(
                elem, "geom_1e5", g_w, g_h, g_spp, threads_list,
                args.blender_repeats,
            )

        zig_rend_pts = []
        zig_tot_pts = []
        cpp_tot_pts = []
        bl_rend_pts = []
        bl_tot_pts = []
        wk_raw = {"zig": {}, "cpp": {}, "blender": {}}

        for thr in threads_list:
            zres = bench_zig_geom(
                elem, "geom_1e5", g_w, g_h, g_spp, thr,
                args.geom_repeats, args.warmups,
            )
            cres = cpp_map[thr]
            wk_raw["zig"][str(thr)] = zres
            wk_raw["cpp"][str(thr)] = cres
            zig_rend_pts.append(
                (
                    thr,
                    zres["median_render_s"],
                    zres["min_render_s"],
                    zres["max_render_s"],
                )
            )
            zig_tot_pts.append(
                (
                    thr,
                    zres["median_total_s"],
                    zres["min_total_s"],
                    zres["max_total_s"],
                )
            )
            cpp_tot_pts.append(
                (
                    thr,
                    cres["median_total_s"],
                    cres["min_total_s"],
                    cres["max_total_s"],
                )
            )
            msg = (
                f"  T={thr:2d} | Zig bvh={zres['median_bvh_s']*1e3:.1f}ms "
                f"rend={zres['median_render_s']:.4f}s "
                f"tot={zres['median_total_s']:.4f}s | "
                f"C++ tot={cres['median_total_s']:.4f}s"
            )
            if thr in bl_map:
                bres = bl_map[thr]
                wk_raw["blender"][str(thr)] = bres
                bl_rend_pts.append(
                    (
                        thr,
                        bres["median_render_s"],
                        bres["median_render_s"],
                        bres["median_render_s"],
                    )
                )
                bl_tot_pts.append(
                    (
                        thr,
                        bres["median_total_s"],
                        bres["median_total_s"],
                        bres["median_total_s"],
                    )
                )
                msg += (
                    f" | Blender rend={bres['median_render_s']:.4f}s "
                    f"tot={bres['median_total_s']:.4f}s"
                )
            print(msg, flush=True)

        raw_results[name] = wk_raw
        for rname, mname, pts in [
            ("Zig Feebee", "render", zig_rend_pts),
            ("Zig Feebee", "total", zig_tot_pts),
            ("C++ Feebee", "total", cpp_tot_pts),
        ]:
            r_rows, r_sum = compute_amdahl_series(
                name, rname, mname, g_rays, pts
            )
            all_rows.extend(r_rows)
            all_summaries.append(r_sum)
        if bl_rend_pts:
            for mname, pts in [("render", bl_rend_pts), ("total", bl_tot_pts)]:
                r_rows, r_sum = compute_amdahl_series(
                    name, "Blender Cycles", mname, g_rays, pts
                )
                all_rows.extend(r_rows)
                all_summaries.append(r_sum)

    # 3. Multi-bounce diffuse Newton workload: B7 (quad8_cube_diffuse_256_8spp)
    b7_name = "B7_quad8_cube_diffuse_256_8spp"
    print(f"\n=== {b7_name} (256x256, 8 spp, max_depth=15) ===", flush=True)
    b7_cfg = FeebeeConfig(
        background_colour=np.array((0.7, 0.7, 0.7)),
        antialiasing_samples=8,
        min_samples=8,
        adaptive_error_threshold=0.0,
        shading=EFeebeeShading.BLENDED,
        max_depth=15,
        print_level=0,
    )
    b7_scene = _make_cube_diffuse_scene(256, 256)
    b7_dir = _ensure_exported_scene(
        "quad8_cube_diffuse_256_8spp", b7_scene, b7_cfg, 256, 256
    )
    b7_rays = 256 * 256 * 8
    zig_rend_pts = []
    zig_tot_pts = []
    cpp_tot_pts = []
    wk_raw = {"zig": {}, "cpp": {}}
    for thr in threads_list:
        zres = bench_zig_perf(b7_dir, thr, args.repeats, args.warmups)
        cres = bench_cpp_perf(
            b7_scene, b7_cfg, 256, 256, thr, args.repeats, args.warmups
        )
        wk_raw["zig"][str(thr)] = zres
        wk_raw["cpp"][str(thr)] = cres
        zig_rend_pts.append(
            (
                thr,
                zres["median_render_s"],
                zres["min_render_s"],
                zres["max_render_s"],
            )
        )
        zig_tot_pts.append(
            (
                thr,
                zres["median_total_s"],
                zres["min_total_s"],
                zres["max_total_s"],
            )
        )
        cpp_tot_pts.append(
            (
                thr,
                cres["median_total_s"],
                cres["min_total_s"],
                cres["max_total_s"],
            )
        )
        print(
            f"  T={thr:2d} | Zig rend={zres['median_render_s']:.4f}s "
            f"tot={zres['median_total_s']:.4f}s | "
            f"C++ tot={cres['median_total_s']:.4f}s",
            flush=True,
        )
    raw_results[b7_name] = wk_raw
    for rname, mname, pts in [
        ("Zig Feebee", "render", zig_rend_pts),
        ("Zig Feebee", "total", zig_tot_pts),
        ("C++ Feebee", "total", cpp_tot_pts),
    ]:
        r_rows, r_sum = compute_amdahl_series(
            b7_name, rname, mname, b7_rays, pts
        )
        all_rows.extend(r_rows)
        all_summaries.append(r_sum)

    meta = {
        "cpu": "AMD Ryzen 7 8845HS",
        "os": platform.platform(),
        "zig_version": zig_ver,
        "blender_version": blender_ver,
        "repeats": args.repeats,
        "geom_repeats": args.geom_repeats,
        "blender_repeats": args.blender_repeats,
    }
    (OUT_DIR / "results.json").write_text(
        json.dumps(
            {"meta": meta, "summaries": all_summaries, "raw": raw_results},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(OUT_DIR / "amdahl_scaling.csv", all_rows)
    write_report(
        OUT_DIR / "report.md", threads_list, all_summaries, all_rows, meta
    )
    print(f"\nWrote {OUT_DIR / 'results.json'}")
    print(f"Wrote {OUT_DIR / 'amdahl_scaling.csv'}")
    print(f"Wrote {OUT_DIR / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
