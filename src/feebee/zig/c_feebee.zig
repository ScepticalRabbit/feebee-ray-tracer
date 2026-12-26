// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)

const std = @import("std");
const feebee = @import("feebee");
const benchio = @import("feebee_internal").benchio;

pub const FEEBEE_OK: c_int = 0;
pub const FEEBEE_ERROR: c_int = 1;

pub const CCamera = extern struct {
    width: u32,
    height: u32,
    position: [3]f64,
    target: [3]f64,
    vertical_fov: f64,
    background: [3]f64,
    samples: u32,
    ray_cast: bool,
};

comptime {
    if (feebee.F != f64) @compileError("Feebee's Python ABI requires f64");
}

const alloc = std.heap.smp_allocator;
threadlocal var last_error: [:0]const u8 = "";

pub export fn feebeeLastError() [*:0]const u8 {
    return last_error.ptr;
}

pub export fn feebeeRenderScene(
    scene_dir: [*:0]const u8,
    output_dir: [*:0]const u8,
    mono: bool,
    tiff: bool,
    ray_cast: bool,
) c_int {
    renderScene(std.mem.span(scene_dir), std.mem.span(output_dir), mono, tiff, ray_cast) catch |err| {
        last_error = @errorName(err);
        return FEEBEE_ERROR;
    };
    return FEEBEE_OK;
}

fn renderScene(scene_dir: []const u8, output_dir: []const u8, mono: bool, tiff: bool, ray_cast: bool) !void {
    var threaded_io = std.Io.Threaded.init(alloc, .{});
    defer threaded_io.deinit();
    const io = threaded_io.io();
    var scene = try benchio.loadBenchScene(alloc, io, scene_dir);
    defer scene.deinit();

    const save_opts = [_]feebee.ImageSaveOpts{.{
        .format = if (tiff) .tiff else .bmp,
        .file_bits = 8,
        .scaling = .{ .fixed = .{ 0.0, 1.0 } },
    }};
    for (scene.cameras) |*camera| {
        camera.output_files = &save_opts;
        camera.render_format = if (mono) .mono else .rgb;
        if (ray_cast) camera.mode = .{ .ray_cast = .{} };
    }
    scene.config.save_strategy = .disk;
    _ = try feebee.render(alloc, io, scene.cameras, scene.meshes, scene.config, output_dir);
}

pub export fn feebeeRenderTriangles(
    vertices: [*]const f64,
    colors: [*]const f64,
    triangle_count: usize,
    camera: *const CCamera,
    output_dir: [*:0]const u8,
) c_int {
    renderTriangles(vertices, colors, triangle_count, camera, std.mem.span(output_dir)) catch |err| {
        last_error = @errorName(err);
        return FEEBEE_ERROR;
    };
    return FEEBEE_OK;
}

fn renderTriangles(
    vertices: [*]const f64,
    colors: [*]const f64,
    triangle_count: usize,
    camera: *const CCamera,
    output_dir: []const u8,
) !void {
    if (triangle_count == 0 or camera.width == 0 or camera.height == 0 or camera.samples == 0)
        return error.InvalidDimensions;
    if (!(camera.vertical_fov > 0 and camera.vertical_fov < 180))
        return error.InvalidFieldOfView;
    for (camera.position ++ camera.target ++ camera.background) |value| {
        if (!std.math.isFinite(value)) return error.InvalidCamera;
    }
    if (camera.position[0] == camera.target[0] and camera.position[2] == camera.target[2])
        return error.InvalidViewDirection;

    const vertex_count = try std.math.mul(usize, triangle_count, 3);
    const coord_count = try std.math.mul(usize, vertex_count, 3);
    for (vertices[0..coord_count]) |value| {
        if (!std.math.isFinite(value)) return error.InvalidVertex;
    }
    for (colors[0..vertex_count]) |value| {
        if (!std.math.isFinite(value)) return error.InvalidColor;
    }

    var threaded_io = std.Io.Threaded.init(alloc, .{});
    defer threaded_io.deinit();
    var coords = try feebee.Coords.initAlloc(alloc, vertex_count);
    defer coords.deinit(alloc);
    @memcpy(coords.mem, vertices[0..coord_count]);
    var connect = try feebee.Connect.initAlloc(alloc, triangle_count, 3);
    defer connect.deinit(alloc);
    for (connect.table_mem, 0..) |*index, vertex| index.* = vertex;
    var field = try feebee.Field.initAlloc(alloc, 1, triangle_count, 3);
    defer field.deinit(alloc);
    for (0..triangle_count) |triangle| {
        for (0..3) |channel| {
            field.array.set(&.{ 0, triangle, channel }, colors[triangle * 3 + channel]);
        }
    }

    var stages: [1]feebee.ShaderPipeStageInput = undefined;
    const mesh = feebee.MeshInput{
        .mesh_type = .tri3,
        .normal_type = .none,
        .coords = coords,
        .connect = connect,
        .shaders = .{ .rgb_pipe = feebee.identityRGB(.{ .elem = .{ .field = field } }, &stages) },
        .material = .unlit,
    };
    const view = try feebee.cameraFromView(
        camera.width,
        camera.height,
        vec3(camera.position),
        vec3(camera.target),
        camera.vertical_fov,
        0,
        0,
        .rgb,
        if (camera.ray_cast) .{ .ray_cast = .{
            .sub_sample = camera.samples,
            .background_value = camera.background[0],
        } } else .{ .ray_trace = .{
            .samples = camera.samples,
            .min_samples = camera.samples,
            .max_depth = 1,
            .background_color = vec3(camera.background),
        } },
    );
    var output_camera = view;
    output_camera.output_files = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .{ .fixed = .{ 0.0, 1.0 } } },
    };
    _ = try feebee.render(
        alloc,
        threaded_io.io(),
        &.{output_camera},
        &.{mesh},
        .{ .save_strategy = .disk },
        output_dir,
    );
}

fn vec3(values: [3]f64) feebee.Vec3F {
    return feebee.initVec3(f64, values[0], values[1], values[2]);
}
