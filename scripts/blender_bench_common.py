#!/usr/bin/env python3
"""Shared utilities for Blender Cycles CPU benchmark scripts."""
from __future__ import annotations

import math
import time
from typing import Any

import bpy
import numpy as np


def configure_cycles_scene(
    width: int,
    height: int,
    spp: int,
    threads: int,
    bg_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Scene:
    """Reset Blender to a clean Cycles CPU scene matching Feebee unlit."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spp
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 1.0

    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("BenchWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    bg_node.inputs[0].default_value = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0)
    bg_node.inputs[1].default_value = 1.0
    return scene


def add_unlit_mesh(
    scene: bpy.types.Scene,
    name: str,
    coords: np.ndarray,
    conn: np.ndarray,
    fg_rgb: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> bpy.types.Object:
    """Create a Blender mesh object with a constant Emission material."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords.tolist(), [], conn.tolist())
    mesh.update()
    obj = bpy.data.objects.new(f"{name}_obj", mesh)
    scene.collection.objects.link(obj)

    mat = bpy.data.materials.new(f"{name}_unlit")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out_node = nodes.new("ShaderNodeOutputMaterial")
    em_node = nodes.new("ShaderNodeEmission")
    em_node.inputs[0].default_value = (fg_rgb[0], fg_rgb[1], fg_rgb[2], 1.0)
    em_node.inputs[1].default_value = 1.0
    links.new(em_node.outputs[0], out_node.inputs[0])
    obj.data.materials.append(mat)
    return obj


def add_pinhole_camera(
    scene: bpy.types.Scene,
    location: tuple[float, float, float],
    vertical_fov_rad: float,
) -> bpy.types.Object:
    """Add a pinhole camera looking down -Z with +Y up."""
    cam_data = bpy.data.cameras.new("BenchCam")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.angle_y = vertical_fov_rad
    cam_data.clip_start = 1.0e-4
    cam_data.clip_end = 1000.0
    cam_data.dof.use_dof = False

    cam_obj = bpy.data.objects.new("BenchCam", cam_data)
    cam_obj.location = location
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def time_cycles_render(
    scene: bpy.types.Scene,
    width: int,
    height: int,
    spp: int,
    repeats: int,
) -> dict[str, Any]:
    """Measure median render-only (persistent) and total (non-persistent)."""
    total_rays = width * height * spp

    scene.render.use_persistent_data = False
    bpy.ops.render.render(write_still=False)
    total_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=False)
        total_times.append(time.perf_counter() - t0)

    scene.render.use_persistent_data = True
    bpy.ops.render.render(write_still=False)
    rend_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=False)
        rend_times.append(time.perf_counter() - t0)

    med_total = float(np.median(total_times))
    med_rend = float(np.median(rend_times))
    return {
        "blender_version": bpy.app.version_string,
        "threads": int(scene.render.threads),
        "width": width,
        "height": height,
        "spp": spp,
        "repeats": repeats,
        "median_render_s": med_rend,
        "median_total_s": med_total,
        "m_rays_per_s_render": (total_rays / med_rend) / 1.0e6,
        "m_rays_per_s_total": (total_rays / med_total) / 1.0e6,
    }


def fov_y_for_plate(plate_height: float, distance: float) -> float:
    return 2.0 * math.atan((plate_height * 0.5) / distance)


def print_result_table(rows: list[dict[str, Any]]) -> None:
    hdr = (
        f"{'Case':<26} | {'Elems':>7} | {'Rend (s)':>8} | "
        f"{'Total (s)':>9} | {'Rend M/s':>8} | {'Tot M/s':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        print(
            f"{row['case']:<26} | {row['elements']:>7} | "
            f"{row['median_render_s']:>8.4f} | "
            f"{row['median_total_s']:>9.4f} | "
            f"{row['m_rays_per_s_render']:>8.2f} | "
            f"{row['m_rays_per_s_total']:>7.2f}"
        )
