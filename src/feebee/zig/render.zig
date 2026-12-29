// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Top-level render orchestration (`render`, `renderInto`, `renderAdvanced`,
//! `renderAdvancedInto`, `calcAllFramesImageDims`). Dispatches each camera to
//! `raycast.zig` (`.ray_cast`) or `raytrace.zig` (`.ray_trace`).

const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const types = @import("types.zig");
const sceneprep = @import("sceneprep.zig");
const accel = @import("accel.zig");
const raycast = @import("raycast.zig");
const raytrace = @import("raytrace.zig");
const scalingpolicy = @import("scalingpolicy.zig");

const CameraPrepared = luca.cameraprojops.CameraPrepared;
const Timestamp = std.Io.Clock.Timestamp;

pub const max_ray_stack: usize = raytrace.max_ray_stack;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn calcAllFramesImageDims(
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
) ![5]usize {
    try sceneprep.validateInputs(cam_inps, meshes, config);
    const num_frames = sceneprep.countFrames(meshes, cam_inps);
    const max_ch = sceneprep.countMaxChannels(cam_inps);

    var stack_pixels: [64][2]u32 = undefined;
    if (cam_inps.len <= stack_pixels.len) {
        for (cam_inps, 0..) |cam, cc| {
            stack_pixels[cc] = cam.pixels_num;
        }
        return luca.imageops.calcImageBatchDims(
            stack_pixels[0..cam_inps.len],
            num_frames,
            max_ch,
        );
    }

    var max_cols: u32 = 0;
    var max_rows: u32 = 0;
    for (cam_inps) |cam| {
        max_cols = @max(max_cols, cam.pixels_num[0]);
        max_rows = @max(max_rows, cam.pixels_num[1]);
    }
    return .{
        cam_inps.len,
        num_frames,
        @as(usize, max_ch),
        @as(usize, max_rows),
        @as(usize, max_cols),
    };
}

pub fn render(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
) !?lm.NDArray(F) {
    return renderAdvanced(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        .{},
    );
}

pub fn renderInto(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    images_arr: *lm.NDArray(F),
) !void {
    try renderAdvancedInto(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        images_arr,
        .{},
    );
}

pub fn renderAdvanced(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    options: types.RenderAdvancedOptions,
) !?lm.NDArray(F) {
    const dims = try calcAllFramesImageDims(cam_inps, meshes, config);
    if (config.save_strategy == .disk) {
        try renderCore(
            outer_alloc,
            user_io,
            cam_inps,
            meshes,
            config,
            out_dir_path,
            null,
            dims,
            options,
        );
        return null;
    }

    var images_arr = try luca.imageops.initImageBatchArray(outer_alloc, dims);
    errdefer {
        outer_alloc.free(images_arr.slice);
        images_arr.deinit(outer_alloc);
    }

    try renderCore(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        &images_arr,
        dims,
        options,
    );
    return images_arr;
}

pub fn renderAdvancedInto(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    images_arr: *lm.NDArray(F),
    options: types.RenderAdvancedOptions,
) !void {
    const dims = try calcAllFramesImageDims(cam_inps, meshes, config);
    try luca.imageops.validateImageBatchArray(images_arr, dims);
    try renderCore(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        images_arr,
        dims,
        options,
    );
}

// --------------------------------------------------------------------------------------
// Core Render Orchestration
// --------------------------------------------------------------------------------------

fn elapsedNs(start: Timestamp, end: Timestamp) u64 {
    const dur = start.durationTo(end);
    const ns = dur.raw.nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

fn renderCore(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    images_arr_opt: ?*lm.NDArray(F),
    dims: [5]usize,
    options: types.RenderAdvancedOptions,
) !void {
    const total_start = Timestamp.now(user_io, .awake);
    const num_cams = dims[0];
    const num_frames = dims[1];
    const max_ch = dims[2];
    const max_rows = dims[3];
    const max_cols = dims[4];

    if (options.bench_capture) |caps| {
        if (caps.len < num_frames * num_cams) {
            return error.BenchCaptureTooSmall;
        }
    }

    const need_disk = config.save_strategy == .disk or config.save_strategy == .both;
    var out_dir_opt: ?std.Io.Dir = null;
    defer if (out_dir_opt) |*dir| {
        dir.close(user_io);
    };
    if (need_disk) {
        const dir_path = out_dir_path orelse return error.MissingOutputDirPath;
        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(user_io, dir_path);
        out_dir_opt = try cwd.openDir(user_io, dir_path, .{});
    }

    var static_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer static_arena.deinit();
    const static_alloc = static_arena.allocator();

    const active_roles = sceneprep.collectActiveRoles(cam_inps);
    const mf_channels = sceneprep.maxMultifieldChannels(cam_inps);
    const static_meshes = try static_alloc.alloc(sceneprep.MeshStatic, meshes.len);
    for (meshes, 0..) |*mesh_inp, mm| {
        static_meshes[mm] = try sceneprep.createMeshStaticFromInput(
            static_alloc,
            mesh_inp,
            active_roles,
            mf_channels,
        );
    }

    const prep_cameras = try static_alloc.alloc(CameraPrepared, num_cams);
    var built_cams: usize = 0;
    defer {
        for (0..built_cams) |cc| {
            prep_cameras[cc].deinit(outer_alloc);
        }
    }
    for (cam_inps, 0..) |cam_inp, cc| {
        prep_cameras[cc] = try CameraPrepared.init(outer_alloc, cam_inp.asLuca());
        built_cams += 1;
    }

    var scratch_frame_opt: ?lm.NDArray(F) = null;
    defer if (scratch_frame_opt) |*arr| {
        outer_alloc.free(arr.slice);
        arr.deinit(outer_alloc);
    };
    if (images_arr_opt == null) {
        scratch_frame_opt = try lm.NDArray(F).initFlat(
            outer_alloc,
            &.{ max_ch, max_rows, max_cols },
        );
    }

    const requested_workers = scalingpolicy.availableThreadBudget(config.parallel);
    var thread_pool: ?scalingpolicy.ManagedThreadPool = if (requested_workers > 1)
        scalingpolicy.ManagedThreadPool.init(outer_alloc, requested_workers)
    else
        null;
    defer if (thread_pool) |*pool| {
        pool.deinit();
    };
    var chunk_exec: ?luca.parachunkexec.ParaChunkExecutor = if (thread_pool) |*pool|
        pool.executor()
    else
        null;

    const prep_end = Timestamp.now(user_io, .awake);
    var e2e = types.EndToEndTimes{
        .scene_prep_ns = elapsedNs(total_start, prep_end),
    };

    var frame_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer frame_arena.deinit();

    for (0..num_frames) |ff| {
        _ = frame_arena.reset(.retain_capacity);
        const frame_alloc = frame_arena.allocator();

        const bvh_start = Timestamp.now(user_io, .awake);
        const exec_ptr: ?*luca.parachunkexec.ParaChunkExecutor = if (chunk_exec) |*exec|
            exec
        else
            null;
        var tlas = try accel.buildAccelerationStructuresWithExecutor(
            outer_alloc,
            frame_alloc,
            exec_ptr,
            static_meshes,
            ff,
        );
        defer tlas.deinit(outer_alloc);
        const bvh_end = Timestamp.now(user_io, .awake);
        const bvh_ns = elapsedNs(bvh_start, bvh_end);
        e2e.bvh_build_ns += bvh_ns;
        const bvh_nodes = tlas.totalNodes();

        for (cam_inps, 0..) |cam_inp, cc| {
            const cam_prep = &prep_cameras[cc];
            var frame_view = if (images_arr_opt) |batch|
                try luca.imageops.frameImageView(outer_alloc, batch, cc, ff)
            else
                scratch_frame_opt.?;
            defer if (images_arr_opt != null) {
                frame_view.deinit(outer_alloc);
            };

            const rend_start = Timestamp.now(user_io, .awake);
            const primary_rays = try renderCameraImage(
                outer_alloc,
                exec_ptr,
                &cam_inp,
                cam_prep,
                &tlas,
                config.ambient_refractive_index,
                &frame_view,
            );
            const rend_end = Timestamp.now(user_io, .awake);
            const rend_ns = elapsedNs(rend_start, rend_end);
            e2e.render_ns += rend_ns;

            var save_ns: u64 = 0;
            if (need_disk) {
                const save_start = Timestamp.now(user_io, .awake);
                const cam_ch = cam_inp.render_format.channels();
                const save_ch: usize = if (cam_inp.render_format == .rgb) 3 else 1;
                var save_view = try subImageView(
                    outer_alloc,
                    &frame_view,
                    @intCast(cam_ch),
                    @intCast(cam_inp.pixels_num[1]),
                    @intCast(cam_inp.pixels_num[0]),
                );
                defer save_view.deinit(outer_alloc);

                try luca.imageio.saveImages(
                    user_io,
                    out_dir_opt,
                    cc,
                    ff,
                    cam_ch,
                    &save_view,
                    save_ch,
                    cam_inp.output_files,
                    config.output_name_format,
                );
                const save_end = Timestamp.now(user_io, .awake);
                save_ns = elapsedNs(save_start, save_end);
                e2e.save_ns += save_ns;
            }

            if (options.bench_capture) |caps| {
                caps[ff * num_cams + cc] = .{
                    .bvh_build_ns = if (cc == 0) bvh_ns else 0,
                    .render_ns = rend_ns,
                    .save_ns = save_ns,
                    .primary_rays = primary_rays,
                    .bvh_nodes = bvh_nodes,
                };
            }
        }
    }

    const total_end = Timestamp.now(user_io, .awake);
    e2e.total_ns = elapsedNs(total_start, total_end);
    if (options.end_to_end_capture) |out_e2e| {
        out_e2e.* = e2e;
    }
}

fn subImageView(
    outer_alloc: std.mem.Allocator,
    frame_view: *const lm.NDArray(F),
    channels: usize,
    rows: usize,
    cols: usize,
) !lm.NDArray(F) {
    const view_dims = try outer_alloc.dupe(usize, &.{ channels, rows, cols });
    errdefer outer_alloc.free(view_dims);
    const view_strides = try outer_alloc.dupe(usize, frame_view.strides);
    return .{
        .slice = frame_view.slice,
        .dims = view_dims,
        .strides = view_strides,
    };
}

// --------------------------------------------------------------------------------------
// Per-Camera Rendering Dispatch
// --------------------------------------------------------------------------------------

pub fn renderCameraImage(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    cam_inp: *const types.CameraInput,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    frame_view: *lm.NDArray(F),
) !u64 {
    return switch (cam_inp.mode) {
        .ray_cast => |opts| try raycast.renderCamera(
            outer_alloc,
            chunk_exec,
            cam_inp.render_format,
            opts,
            cam_prep,
            scene_tlas,
            frame_view,
        ),
        .ray_trace => |opts| raytrace.renderCamera(
            chunk_exec,
            cam_inp.render_format,
            opts,
            cam_prep,
            scene_tlas,
            ambient_ri,
            frame_view,
        ),
    };
}
