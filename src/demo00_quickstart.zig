// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const F = feebee.F;
const lagomath = feebee.lagomath;

pub fn main(init: std.process.Init) !void {
    const outer_alloc = init.gpa;
    const io = init.io;

    const coords = [_]F{
        -1.0, -1.0, 0.0,
        1.0,  -1.0, 0.0,
        0.0,  1.0,  0.0,
    };
    const normals = [_]F{
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
    };
    const colors = [_]F{ 0.25, 0.42, 0.62 };

    const meshes = [_]feebee.MeshDescriptor{.{
        .element_count = 1,
        .element_type = .tri3,
        .surface_type = .solid_color,
        .material = .unlit,
        .object_type = .solid,
        .coordinates = &coords,
        .normals = &normals,
        .colors = &colors,
    }};

    const width: usize = 320;
    const height: usize = 240;
    const camera = try feebee.CameraDescriptor.fromView(
        width,
        height,
        lagomath.initVec3(F, 0.0, 0.0, 3.0),
        lagomath.initVec3(F, 0.0, 0.0, 0.0),
        45.0,
        0.0,
        0.0,
    );
    const cameras = [_]feebee.CameraDescriptor{camera};

    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0003,
    };
    const config = feebee.RenderConfig{
        .image_height = height,
        .image_width = width,
        .samples = 4,
        .min_samples = 4,
        .shading = .flat,
        .max_depth = 1,
        .background_color = lagomath.initVec3(F, 0.1, 0.12, 0.15),
    };

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, "out/demo00_quickstart");
    var out_dir = try cwd.openDir(io, "out/demo00_quickstart", .{});
    defer out_dir.close(io);

    try feebee.renderScene(
        outer_alloc,
        io,
        &scene,
        &config,
        .{
            .out_dir = out_dir,
            .format = .bmp_24bit,
            .bit_depth = .bit_8,
            .channel_count = .rgb,
        },
        null,
    );
}
