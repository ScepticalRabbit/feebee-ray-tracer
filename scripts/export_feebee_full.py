"""Export full-resolution C++ Feebee demos and gold FIMG64 outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

import pyvale.data as dataset
from pyvale.data import EElemTest
from pyvale.feebee import RenderType, Scene
from pyvale.feebee.rtblender import BlenderUnwrapper
from pyvale.feebee.rtcamera import Camera
from pyvale.feebee.rtmesh import (
    Anchor,
    Axis,
    any_mesh_to_rtmesh,
    create_rigid_linear_translation,
    simdata_to_rtmesh,
    snap_to,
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_feebee_fast as fast  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_DATA_ROOT = REPO_ROOT / "data" / "full"
FULL_GOLD_ROOT = REPO_ROOT / "gold" / "full"


def _set_full_roots() -> None:
    fast.DATA_ROOT = FULL_DATA_ROOT
    fast.GOLD_ROOT = FULL_GOLD_ROOT


def export_ex3a_full() -> None:
    width, height = 640, 360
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
        antialiasing_samples=4,
        shading=EFeebeeShading.FLAT,
        print_level=0,
    )
    fast.export_native_scene("ex3a_basic", scene, cfg, width, height)


def export_ex3b_full() -> None:
    width, height = 640, 360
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
        pv.Sphere(radius=0.5, theta_resolution=24, phi_resolution=24)
        .triangulate()
        .cast_to_unstructured_grid()
    )
    sphere_grid.clear_data()
    sphere_path = FULL_DATA_ROOT / "_tmp_sphere.vtk"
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
        antialiasing_samples=8,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    fast.export_native_scene("ex3b_elements", scene, cfg, width, height)


def export_ex3c_full() -> None:
    width, height = 640, 360
    speckle = image_grayscale(image_load(dataset.dic_pattern_5mpx_path()))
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
        mesh.set_texture(speckle, material_type=EFeebeeMaterialType.DIFFUSE)

    scene = Scene()
    scene.add_camera(cam)
    scene.add_rtmesh(plate)
    scene.add_rtmesh(cube)
    cfg = FeebeeConfig(
        antialiasing_samples=8,
        texture_sampler=EFeebeeTextureSampler.BSPLINE,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    fast.export_native_scene(
        "ex3c_texture", scene, cfg, width, height, grayscale=True
    )


def export_ex3e_full() -> None:
    width, height = 640, 360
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
        pv.Sphere(radius=0.5, theta_resolution=32, phi_resolution=32)
        .triangulate()
        .cast_to_unstructured_grid()
    )
    sphere_grid.clear_data()
    sphere_path = FULL_DATA_ROOT / "_tmp_sphere_mat.vtk"
    sphere_path.parent.mkdir(parents=True, exist_ok=True)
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
        antialiasing_samples=16,
        scene_refractive_index=1.0003,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    fast.export_native_scene("ex3e_materials", scene, cfg, width, height)


def export_ex3f_full() -> None:
    width, height = 640, 480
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
        antialiasing_samples=16,
        scene_refractive_index=MaterialPresets.AIR.refractive_index,
        texture_sampler=EFeebeeTextureSampler.BSPLINE,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    fast.export_native_scene("ex3f_nested", scene, cfg, width, height)


def export_ex3g_full() -> None:
    width, height = 512, 384
    n_frames = 4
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
    speckle = image_grayscale(image_load(dataset.dic_pattern_5mpx_path()))
    unwrapper = BlenderUnwrapper()
    for mesh in (plate, cube):
        unwrapper.add_rtmesh(mesh)
        unwrapper.smart_unwrap()
        mesh.set_texture(speckle, material_type=EFeebeeMaterialType.DIFFUSE)

    scene = Scene()
    scene.add_camera(cam)
    scene.add_rtmesh(plate)
    scene.add_rtmesh(cube)
    cfg = FeebeeConfig(
        antialiasing_samples=4,
        texture_sampler=EFeebeeTextureSampler.BSPLINE,
        shading=EFeebeeShading.BLENDED,
        print_level=0,
    )
    fast.export_native_scene(
        "ex3g_dynamic",
        scene,
        cfg,
        width,
        height,
        grayscale=True,
        render_type=RenderType.DYNAMIC,
        frames_to_render=n_frames,
    )


EXPORTERS = {
    "ex3a": export_ex3a_full,
    "ex3b": export_ex3b_full,
    "ex3c": export_ex3c_full,
    "ex3e": export_ex3e_full,
    "ex3f": export_ex3f_full,
    "ex3g": export_ex3g_full,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export full-resolution C++ Feebee benchmarks."
    )
    parser.add_argument(
        "cases",
        nargs="*",
        default=list(EXPORTERS.keys()),
        help="Subset of cases to export (default: all).",
    )
    args = parser.parse_args()
    _set_full_roots()
    for name in args.cases:
        if name not in EXPORTERS:
            raise ValueError(f"Unknown case {name!r}")
        EXPORTERS[name]()


if __name__ == "__main__":
    main()
