"""Export fast C++ Feebee benchmark scenes and gold float64 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

import pyvale.data as dataset
from pyvale.data import EElemTest
from pyvale.feebee import RenderType, Scene, render_scene
from pyvale.feebee.rtfeebee import (
    shading_to_int,
    texture_sampler_to_int,
)
from pyvale.feebee.rtmain import set_depths
from pyvale.feebee.rtblender import BlenderUnwrapper
from pyvale.feebee.rtcamera import Camera
from pyvale.feebee.rtmesh import (
    Anchor,
    Axis,
    ElementNodeCount,
    RTMesh,
    any_mesh_to_rtmesh,
    create_rigid_linear_translation,
    simdata_to_rtmesh,
    snap_to,
)
from pyvale.feebee.rtoutputformat import (
    ChannelCount,
    ImageFormat,
    OutputFormat,
)
from pyvale.feebee.rtpresets import MaterialPresets
from pyvale.render import (
    EFeebeeMaterialType,
    EFeebeeShading,
    EFeebeeTextureSampler,
    FeebeeConfig,
    FeebeeMaterial,
    image_grayscale,
    image_load,
)
from pyvale.verif.renderconformance import (
    conformance_cases,
    render_backend_case,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "fast"
GOLD_ROOT = REPO_ROOT / "gold" / "fast"


def write_fimg64(path: Path, arr: np.ndarray) -> None:
    """Write a [H, W, C] float64 array in FIMG64 format."""
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, channels = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(arr, dtype="<f8")
    with path.open("wb") as fh:
        fh.write(f"FIMG64\n{width} {height} {channels}\n".encode("ascii"))
        fh.write(data.tobytes())


def write_f64_bin(path: Path, arr: np.ndarray) -> None:
    """Write a contiguous little-endian float64 binary buffer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(arr, dtype="<f8")
    path.write_bytes(data.tobytes())


def export_native_scene(
    case_name: str,
    scene: Scene,
    config: FeebeeConfig,
    width: int,
    height: int,
    grayscale: bool = False,
    render_type: RenderType = RenderType.STATIC,
    frames_to_render: int | None = 0,
) -> None:
    """Render with C++ Feebee and export exact scene inputs + gold FIMG64."""
    case_dir = DATA_ROOT / case_name
    gold_dir = GOLD_ROOT / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)

    image_format = ImageFormat(
        output_format=(
            OutputFormat.IMG_TIFF_8BIT
            if grayscale
            else OutputFormat.IMG_BMP_24BIT
        ),
        channel_count=(
            ChannelCount.MONO if grayscale else ChannelCount.RGB
        ),
        grayscale=grayscale,
    )

    images = render_scene(
        height,
        width,
        scene,
        config,
        render_type=render_type,
        frames_to_render=frames_to_render,
        image_format=image_format,
        omp_thread_count=1,
        return_images=True,
    )
    assert images is not None

    frame_count = int(images.shape[0])
    cam_count = int(images.shape[1])

    for ff in range(frame_count):
        for cc in range(cam_count):
            write_fimg64(
                gold_dir / f"frame_{ff}_cam_{cc}.fimg",
                images[ff, cc],
            )

    if render_type == RenderType.STATIC:
        sel_idx = 0 if frames_to_render is None else int(frames_to_render)
        frame_slice = slice(sel_idx, sel_idx + 1)
    else:
        frame_slice = slice(0, frame_count)

    meshes_meta: list[dict[str, Any]] = []
    for mm in range(scene.mesh_count):
        coords_exp = np.ascontiguousarray(
            scene.coords_expanded[mm][frame_slice], dtype="<f8"
        )
        normals_exp = np.ascontiguousarray(
            scene.normals_expanded[mm][frame_slice], dtype="<f8"
        )
        write_f64_bin(case_dir / f"mesh_{mm}_coords.bin", coords_exp)
        write_f64_bin(case_dir / f"mesh_{mm}_normals.bin", normals_exp)

        surf_type = int(scene.surface_types[mm])
        is_texture = surf_type == 1
        meta: dict[str, Any] = {
            "element_count": int(scene.element_count[mm]),
            "nodes_per_element": int(scene.nodes_per_element[mm]),
            "surface_type": surf_type,
            "material": int(scene.materials[mm]),
            "object_type": int(scene.mesh_object_types[mm]),
            "priority": int(scene.mesh_priorities[mm]),
            "refractive_index": float(scene.refractive_indices[mm]),
            "thickness": float(scene.mesh_thickness[mm]),
            "coords_file": f"mesh_{mm}_coords.bin",
            "normals_file": f"mesh_{mm}_normals.bin",
        }
        if is_texture:
            uvs_exp = np.ascontiguousarray(scene.uvs[mm], dtype="<f8")
            tex = np.ascontiguousarray(scene.textures[mm], dtype="<f8")
            write_f64_bin(case_dir / f"mesh_{mm}_uvs.bin", uvs_exp)
            write_fimg64(case_dir / f"mesh_{mm}_texture.fimg", tex)
            meta["uvs_file"] = f"mesh_{mm}_uvs.bin"
            meta["texture_file"] = f"mesh_{mm}_texture.fimg"
            meta["texture_height"] = int(tex.shape[0])
            meta["texture_width"] = int(tex.shape[1])
        else:
            colors_arr = scene.face_colors[mm]
            if colors_arr.shape[0] == 1 and frame_count > 1:
                colors_exp = np.broadcast_to(
                    colors_arr,
                    (frame_count, colors_arr.shape[1], colors_arr.shape[2]),
                )
            else:
                colors_exp = colors_arr[frame_slice]
            colors_exp = np.ascontiguousarray(colors_exp, dtype="<f8")
            write_f64_bin(case_dir / f"mesh_{mm}_colors.bin", colors_exp)
            meta["colors_file"] = f"mesh_{mm}_colors.bin"

        meshes_meta.append(meta)

    cameras_meta = [
        {
            "center": [float(v) for v in scene.camera_center[cc]],
            "pixel_00_center": [float(v) for v in scene.pixel_00_center[cc]],
            "pixel_spacing": [
                float(v) for v in scene.matrix_pixel_spacing[cc].reshape(-1)
            ],
            "defocus_disc": [
                float(v) for v in scene.matrix_defocus_disc[cc].reshape(-1)
            ],
        }
        for cc in range(len(scene.camera_center))
    ]

    max_depth, min_ref_depth = set_depths(
        scene,
        config.max_depth,
        config.min_refractive_depth,
        0,
    )

    scene_meta = {
        "image_width": int(width),
        "image_height": int(height),
        "frame_count": frame_count,
        "samples": int(config.antialiasing_samples),
        "min_samples": int(
            config.min_samples
            if config.min_samples is not None
            else config.antialiasing_samples
        ),
        "adaptive_error_threshold": float(config.adaptive_error_threshold),
        "shading": int(shading_to_int(config.shading)),
        "texture_sampler": int(texture_sampler_to_int(config.texture_sampler)),
        "max_depth": int(max_depth),
        "min_refractive_depth": int(min_ref_depth),
        "refractive_index": float(config.scene_refractive_index),
        "background_color": [float(v) for v in config.background_colour],
        "grayscale": bool(grayscale),
        "cameras": cameras_meta,
        "meshes": meshes_meta,
    }
    (case_dir / "scene.json").write_text(
        json.dumps(scene_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported {case_name}: {width}x{height}, {frame_count}f, "
          f"{cam_count}c, {len(meshes_meta)}m")


def export_c_smoke() -> None:
    coords = np.array(
        ((-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0))
    )
    mesh = RTMesh(
        node_coords=coords,
        connectivity=np.array(((0, 1, 2),)),
        node_count=3,
        element_count=1,
    )
    mesh.add_temporal_displacement(np.zeros((1, 3, 3)))
    mesh.set_colour(np.array((0.8, 0.25, 0.125)), material_type="UNLIT")
    cam = Camera(
        image_width=9,
        image_height=9,
        camera_center=np.array((0.0, 0.0, 2.0)),
        point_camera_target=np.array((0.0, 0.0, 0.0)),
        angle_vertical_view=73.73979529168804,
    )
    scene = Scene()
    scene.add_rtmesh(mesh)
    scene.add_camera(cam)
    cfg = FeebeeConfig(
        antialiasing_samples=1,
        max_depth=1,
        background_colour=np.array((0.1, 0.2, 0.3)),
        shading=EFeebeeShading.FLAT,
        print_level=0,
    )
    export_native_scene("c_smoke_tri3", scene, cfg, 9, 9)


def export_ex3a_fast() -> None:
    width, height = 160, 90
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.0)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=20.0,
    )
    plate = simdata_to_rtmesh(
        dataset.render_mechanical_3d_path(),
        target_size=0.4,
        size_axis="Y",
        world_position=np.array((0.0, 0.0, -1.5)),
        anchor="CENTER",
    )
    plate.set_colour(np.array((0.25, 0.42, 0.62)), material_type="UNLIT")
    scene = Scene()
    scene.add_rtmesh(plate)
    scene.add_camera(cam)
    cfg = FeebeeConfig(
        antialiasing_samples=2,
        shading=EFeebeeShading.FLAT,
        print_level=0,
    )
    export_native_scene("ex3a_basic_fast", scene, cfg, width, height)


def export_ex3b_fast() -> None:
    width, height = 160, 90
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.0)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=24.0,
    )
    cube_rot = Rotation.from_euler("xz", [35.0, 20.0], degrees=True)
    specs = [
        (EElemTest.TET4, np.array((-0.42, 0.14, -1.6)), (0.85, 0.35, 0.35)),
        (EElemTest.HEX8, np.array((0.00, 0.14, -1.6)), (0.35, 0.75, 0.45)),
        (EElemTest.HEX20, np.array((0.42, 0.14, -1.6)), (0.35, 0.55, 0.85)),
        (EElemTest.HEX27, np.array((-0.22, -0.15, -1.6)), (0.85, 0.65, 0.25)),
        (EElemTest.TET10, np.array((0.22, -0.15, -1.6)), (0.65, 0.40, 0.80)),
    ]
    scene = Scene()
    scene.add_camera(cam)
    for elem_type, pos, col in specs:
        mesh = simdata_to_rtmesh(
            dataset.element_case_output_path(elem_type),
            target_size=0.18,
            size_axis=Axis.Y,
            world_position=pos,
            anchor=Anchor.CENTER,
            world_rotation=cube_rot,
        )
        mesh.set_colour(
            np.array(col), material_type=EFeebeeMaterialType.DIFFUSE
        )
        scene.add_rtmesh(mesh)

    sphere_grid = (
        pv.Sphere(radius=0.5, theta_resolution=16, phi_resolution=16)
        .triangulate()
        .cast_to_unstructured_grid()
    )
    sphere_grid.clear_data()
    sphere_path = DATA_ROOT / "_tmp_sphere.vtk"
    sphere_path.parent.mkdir(parents=True, exist_ok=True)
    sphere_grid.save(sphere_path)
    sphere = any_mesh_to_rtmesh(
        sphere_path,
        target_size=0.18,
        size_axis=Axis.Y,
        world_position=np.array((0.0, -0.15, -1.45)),
        anchor=Anchor.CENTER,
    )
    sphere.set_colour(
        np.array((0.25, 0.78, 0.78)),
        material_type=EFeebeeMaterialType.DIFFUSE,
    )
    scene.add_rtmesh(sphere)
    sphere_path.unlink(missing_ok=True)

    cfg = FeebeeConfig(
        antialiasing_samples=2,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    export_native_scene("ex3b_elements_fast", scene, cfg, width, height)


def export_ex3c_fast() -> None:
    width, height = 160, 90
    speckle = image_grayscale(image_load(dataset.dic_pattern_5mpx_path()))
    # Downsample speckle for fast fixture size (256x256)
    speckle_small = np.ascontiguousarray(speckle[::8, ::8][:256, :256])
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.0)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=20.0,
    )
    plate = simdata_to_rtmesh(
        dataset.render_mechanical_3d_path(),
        target_size=0.38,
        size_axis=Axis.Y,
        world_position=np.array((-0.22, 0.0, -1.5)),
        anchor=Anchor.CENTER,
    )
    cube = simdata_to_rtmesh(
        dataset.element_case_output_path(EElemTest.HEX20),
        target_size=0.28,
        size_axis=Axis.Y,
        world_position=np.array((0.24, 0.0, -1.6)),
        anchor=Anchor.CENTER,
        world_rotation=Rotation.from_euler("xy", [25.0, -30.0], degrees=True),
    )
    unwrapper = BlenderUnwrapper()
    for mesh in (plate, cube):
        unwrapper.add_rtmesh(mesh)
        unwrapper.smart_unwrap()
        mesh.set_texture(
            speckle_small, material_type=EFeebeeMaterialType.DIFFUSE
        )
    scene = Scene()
    scene.add_camera(cam)
    scene.add_rtmesh(plate)
    scene.add_rtmesh(cube)
    cfg = FeebeeConfig(
        antialiasing_samples=2,
        texture_sampler=EFeebeeTextureSampler.BSPLINE,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    export_native_scene(
        "ex3c_texture_fast", scene, cfg, width, height, grayscale=True
    )


def export_ex3e_fast() -> None:
    width, height = 160, 90
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.2)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=22.0,
    )
    hex8 = dataset.element_case_output_path(EElemTest.HEX8)
    hex20 = dataset.element_case_output_path(EElemTest.HEX20)
    sphere_grid = (
        pv.Sphere(radius=0.5, theta_resolution=16, phi_resolution=16)
        .triangulate()
        .cast_to_unstructured_grid()
    )
    sphere_grid.clear_data()
    sphere_path = DATA_ROOT / "_tmp_sphere_mat.vtk"
    sphere_grid.save(sphere_path)

    floor = simdata_to_rtmesh(
        hex8,
        target_size=1.2,
        size_axis=Axis.X,
        world_position=np.array((0.0, -0.14, -1.55)),
        anchor=Anchor.TOP,
    )
    floor.rotate(Rotation.from_euler("x", 10.0, degrees=True))
    floor.set_colour(
        np.array((0.75, 0.75, 0.75)),
        material_type=EFeebeeMaterialType.DIFFUSE,
    )

    copper = any_mesh_to_rtmesh(
        sphere_path,
        target_size=0.22,
        size_axis=Axis.X,
        world_position=np.array((-0.26, 0.0, -1.35)),
        anchor=Anchor.CENTER,
    )
    snap_to(
        copper, floor, axis=Axis.Y, align=(), gap=0.0,
        stack_above=True, rotate=True,
    )
    copper.set_material(MaterialPresets.COPPER)

    glass = any_mesh_to_rtmesh(
        sphere_path,
        target_size=0.22,
        size_axis=Axis.X,
        world_position=np.array((0.0, 0.0, -1.30)),
        anchor=Anchor.CENTER,
    )
    snap_to(
        glass, floor, axis=Axis.Y, align=(), gap=0.0,
        stack_above=True, rotate=True,
    )
    glass.set_material(
        MaterialPresets.GLASS_BOROSILICATE, reference_thickness=0.22
    )
    sphere_path.unlink(missing_ok=True)

    acrylic = FeebeeMaterial(
        material_type=EFeebeeMaterialType.REFRACTIVE,
        colour=np.array((0.65, 0.85, 0.98)),
        refractive_index=1.490,
        is_shell=True,
        thickness=0.015,
    )
    shell = simdata_to_rtmesh(
        hex20,
        target_size=0.18,
        size_axis=Axis.X,
        world_position=np.array((0.26, 0.0, -1.35)),
        anchor=Anchor.CENTER,
        world_rotation=Rotation.from_euler("y", -25.0, degrees=True),
    )
    snap_to(
        shell, floor, axis=Axis.Y, align=(), gap=0.0,
        stack_above=True, rotate=True,
    )
    shell.set_material(acrylic, reference_thickness=0.015)

    backdrop = simdata_to_rtmesh(
        hex8,
        target_size=0.14,
        size_axis=Axis.X,
        world_position=np.array((0.0, 0.0, -1.75)),
        anchor=Anchor.CENTER,
    )
    snap_to(
        backdrop, floor, axis=Axis.Y, align=(), gap=0.0,
        stack_above=True, rotate=True,
    )
    backdrop.set_colour(
        np.array((0.92, 0.52, 0.47)), material_type=EFeebeeMaterialType.UNLIT
    )

    scene = Scene()
    scene.add_camera(cam)
    for mesh in (floor, copper, glass, shell, backdrop):
        scene.add_rtmesh(mesh)
    cfg = FeebeeConfig(
        antialiasing_samples=4,
        scene_refractive_index=1.0003,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    export_native_scene("ex3e_materials_fast", scene, cfg, width, height)


def export_ex3f_fast() -> None:
    width, height = 96, 72
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.4)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=22.0,
    )
    hex8 = dataset.element_case_output_path(EElemTest.HEX8)
    rot = Rotation.from_euler("y", 18.0, degrees=True)
    centre = np.array((0.0, 0.0, -1.5))

    outer_glass = simdata_to_rtmesh(
        hex8,
        target_size=0.44,
        size_axis=Axis.X,
        world_position=centre,
        anchor=Anchor.CENTER,
        world_rotation=rot,
    )
    outer_glass.set_material(
        MaterialPresets.GLASS_SODA_LIME, priority=0, reference_thickness=0.05
    )

    inner_water = simdata_to_rtmesh(
        hex8,
        target_size=0.38,
        size_axis=Axis.X,
        world_position=centre,
        anchor=Anchor.CENTER,
        world_rotation=rot,
    )
    inner_water.set_material(
        MaterialPresets.WATER, priority=1, reference_thickness=0.38
    )

    speckle = image_grayscale(image_load(dataset.dic_pattern_5mpx_path()))
    plate = simdata_to_rtmesh(
        dataset.render_mechanical_3d_path(),
        target_size=0.28,
        size_axis=Axis.Y,
        world_position=centre,
        anchor=Anchor.CENTER,
    )
    unwrapper = BlenderUnwrapper()
    unwrapper.add_rtmesh(plate)
    unwrapper.smart_unwrap()
    plate.set_texture(speckle, material_type=EFeebeeMaterialType.DIFFUSE)

    scene = Scene()
    scene.add_camera(cam)
    scene.add_rtmesh(outer_glass)
    scene.add_rtmesh(inner_water)
    scene.add_rtmesh(plate)
    cfg = FeebeeConfig(
        antialiasing_samples=4,
        scene_refractive_index=MaterialPresets.AIR.refractive_index,
        texture_sampler=EFeebeeTextureSampler.BSPLINE,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    export_native_scene("ex3f_nested_fast", scene, cfg, width, height)


def export_ex3g_fast() -> None:
    width, height = 128, 96
    n_frames = 3
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 0.0)),
        point_camera_target=np.array((0.0, 0.0, -1.0)),
        angle_vertical_view=22.0,
    )
    plate = simdata_to_rtmesh(
        dataset.render_mechanical_3d_path(),
        target_size=0.45,
        size_axis=Axis.Y,
        world_position=np.array((-0.15, 0.0, -1.8)),
        anchor=Anchor.CENTER,
    )
    cube = simdata_to_rtmesh(
        dataset.element_case_output_path(EElemTest.HEX8),
        target_size=0.16,
        size_axis=Axis.Y,
    )
    snap_to(cube, plate, axis=Axis.X, stack_above=True, gap=0.06)
    cube.rotate(Rotation.from_euler("x", 20.0, degrees=True))
    disp = create_rigid_linear_translation(
        node_count=cube.node_count,
        target_timestep_count=n_frames,
        final_displacement=0.08,
        direction=Axis.X,
    )
    cube.add_temporal_displacement(disp)
    plate.set_colour(
        np.array((0.7, 0.7, 0.7)), material_type=EFeebeeMaterialType.DIFFUSE
    )
    cube.set_colour(
        np.array((0.3, 0.6, 0.9)), material_type=EFeebeeMaterialType.DIFFUSE
    )

    scene = Scene()
    scene.add_camera(cam)
    scene.add_rtmesh(plate)
    scene.add_rtmesh(cube)
    cfg = FeebeeConfig(
        antialiasing_samples=2,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    export_native_scene(
        "ex3g_dynamic_fast",
        scene,
        cfg,
        width,
        height,
        grayscale=True,
        render_type=RenderType.DYNAMIC,
        frames_to_render=n_frames,
    )


def export_ex3h_dof_fast() -> None:
    width, height = 128, 96
    cam_pinhole = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((-0.15, 0.0, -0.1)),
        point_camera_target=np.array((0.0, 0.0, -1.20)),
        angle_vertical_view=22.0,
    )
    cam_center = np.array((0.0, 0.0, -0.1))
    focus_dist = float(cam_center[2] - (-1.20))
    cam_dof = Camera(
        image_width=width,
        image_height=height,
        camera_center=cam_center,
        point_camera_target=np.array((0.0, 0.0, -1.20)),
        angle_vertical_view=22.0,
        focal_length=focus_dist,
        angle_cone=2.0,
    )
    hex8 = dataset.element_case_output_path(EElemTest.HEX8)
    rot = Rotation.from_euler("xy", [20.0, 30.0], degrees=True)
    near = simdata_to_rtmesh(
        hex8,
        target_size=0.18,
        size_axis=Axis.Y,
        world_position=np.array((-0.14, 0.0, -1.20)),
        anchor=Anchor.CENTER,
        world_rotation=rot,
    )
    near.set_colour(
        np.array((0.25, 0.65, 0.85)), material_type=EFeebeeMaterialType.DIFFUSE
    )
    far = simdata_to_rtmesh(
        hex8,
        target_size=0.26,
        size_axis=Axis.Y,
        world_position=np.array((0.22, 0.0, -2.20)),
        anchor=Anchor.CENTER,
        world_rotation=rot,
    )
    far.set_colour(
        np.array((0.85, 0.45, 0.25)), material_type=EFeebeeMaterialType.DIFFUSE
    )
    scene = Scene()
    scene.add_camera(cam_pinhole)
    scene.add_camera(cam_dof)
    scene.add_rtmesh(near)
    scene.add_rtmesh(far)
    cfg = FeebeeConfig(
        antialiasing_samples=4,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    export_native_scene("ex3h_dof_stereo_fast", scene, cfg, width, height)


def export_samplers_fast() -> None:
    width, height = 32, 32
    coords = np.array(
        ((-0.8, -0.8, 0.0), (0.8, -0.8, 0.0), (0.8, 0.8, 0.0), (-0.8, 0.8, 0.0))
    )
    uvs = np.array(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    rng = np.random.default_rng(42)
    tex = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(16, 16)))
    cam = Camera(
        image_width=width,
        image_height=height,
        camera_center=np.array((0.0, 0.0, 2.0)),
        point_camera_target=np.array((0.0, 0.0, 0.0)),
        angle_vertical_view=50.0,
    )
    for sampler in EFeebeeTextureSampler:
        mesh = RTMesh(
            node_coords=coords,
            connectivity=np.array(((0, 1, 2, 3),)),
            node_count=4,
            element_count=1,
            nodes_per_element=ElementNodeCount.QUAD4,
        )
        mesh.add_temporal_displacement(np.zeros((1, 4, 3)))
        mesh.set_texture(tex, uvs=uvs, material_type=EFeebeeMaterialType.UNLIT)
        scene = Scene()
        scene.add_camera(cam)
        scene.add_rtmesh(mesh)
        cfg = FeebeeConfig(
            antialiasing_samples=1,
            max_depth=1,
            texture_sampler=sampler,
            shading=EFeebeeShading.FLAT,
            print_level=0,
        )
        export_native_scene(
            f"sampler_{sampler.name.lower()}",
            scene,
            cfg,
            width,
            height,
            grayscale=True,
        )


def export_conformance_gold() -> None:
    """Export the 3 canonical deforming TRI3 conformance cases."""
    tmp_dir = DATA_ROOT / "_tmp_conf"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for case in conformance_cases():
        actual = render_backend_case("feebee", case, tmp_dir / case.name)
        gold_dir = GOLD_ROOT / f"conformance_{case.name}"
        gold_dir.mkdir(parents=True, exist_ok=True)
        for ff in range(actual.shape[0]):
            write_fimg64(gold_dir / f"frame_{ff}_cam_0.fimg", actual[ff, 0])
        print(f"Exported conformance_{case.name}: {actual.shape}")


def main() -> None:
    export_c_smoke()
    export_ex3a_fast()
    export_ex3b_fast()
    export_ex3c_fast()
    export_ex3e_fast()
    export_ex3f_fast()
    export_ex3g_fast()
    export_ex3h_dof_fast()
    export_samplers_fast()
    export_conformance_gold()


if __name__ == "__main__":
    main()
