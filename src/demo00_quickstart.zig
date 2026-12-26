// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const F = feebee.F;

pub fn main(init: std.process.Init) !void {
    try run(init, false, "out/demo00_quickstart");
}

pub fn run(init: std.process.Init, ray_cast: bool, output_dir: []const u8) !void {
    const outer_alloc = init.gpa;
    const io = init.io;

    var coords = try feebee.Coords.initAlloc(outer_alloc, 3);
    defer coords.deinit(outer_alloc);
    coords.mat.set(0, 0, -1.0);
    coords.mat.set(0, 1, -1.0);
    coords.mat.set(0, 2, 0.0);
    coords.mat.set(1, 0, 1.0);
    coords.mat.set(1, 1, -1.0);
    coords.mat.set(1, 2, 0.0);
    coords.mat.set(2, 0, 0.0);
    coords.mat.set(2, 1, 1.0);
    coords.mat.set(2, 2, 0.0);

    var connect = try feebee.Connect.initAlloc(outer_alloc, 1, 3);
    defer connect.deinit(outer_alloc);
    connect.table.set(0, 0, 0);
    connect.table.set(0, 1, 1);
    connect.table.set(0, 2, 2);

    var color_field = try feebee.Field.initAlloc(outer_alloc, 1, 1, 3);
    defer color_field.deinit(outer_alloc);
    color_field.array.set(&[_]usize{ 0, 0, 0 }, 0.25);
    color_field.array.set(&[_]usize{ 0, 0, 1 }, 0.42);
    color_field.array.set(&[_]usize{ 0, 0, 2 }, 0.62);

    var stage_buf: [1]feebee.ShaderPipeStageInput = undefined;
    const meshes = [_]feebee.MeshInput{.{
        .mesh_type = .tri3,
        .normal_type = .none,
        .coords = coords,
        .connect = connect,
        .shaders = .{
            .rgb_pipe = feebee.identityRGB(
                .{ .elem = .{ .field = color_field } },
                &stage_buf,
            ),
        },
        .material = .unlit,
    }};

    var camera = try feebee.cameraFromView(
        320,
        240,
        feebee.initVec3(F, 0.0, 0.0, 3.0),
        feebee.initVec3(F, 0.0, 0.0, 0.0),
        45.0,
        0.0,
        0.0,
        .rgb,
        if (ray_cast) .{ .ray_cast = .{
            .background_value = 0.1,
        } } else .{
            .ray_trace = .{
                .samples = 4,
                .min_samples = 4,
                .max_depth = 1,
                .background_color = feebee.initVec3(F, 0.1, 0.12, 0.15),
            },
        },
    );
    camera.output_files = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .{ .fixed = .{ 0.0, 1.0 } } },
    };
    const cameras = [_]feebee.CameraInput{camera};

    const config = feebee.RenderConfig{
        .save_strategy = .disk,
        .ambient_refractive_index = 1.0003,
    };

    _ = try feebee.render(
        outer_alloc,
        io,
        &cameras,
        &meshes,
        config,
        output_dir,
    );
}
