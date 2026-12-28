// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const internals = @import("feebee_internal");
const luca = @import("luca");
const feebee = @import("feebee");
const benchargs = @import("benchargs.zig");

const F = feebee.F;
const lm = luca.lagomath;
const Timestamp = std.Io.Clock.Timestamp;

pub const ShaderType = enum {
    nodal_grey,
    nodal_rgb,
    tex8_grey,
    tex8_rgb,
    func,
    func_rgb,
};

pub const TexFuncCoordMode = enum {
    uv,
    param,
    world_reference,
};

pub const TexFuncCase = struct {
    builtin: feebee.FuncShaderBuiltin,
    coord_mode: TexFuncCoordMode,
};

pub const BenchRenderDefaults = struct {
    pixels_num: [2]u32,
    sub_sample: u32,
    focal_leng: F,
    pixels_size: [2]F,
    fov_scale: F,
    rot: luca.Rotation,
    distort: feebee.DistortParams = .none,
    subpixel_center_map: feebee.SubPixelCenterMap = .per_tile,
    ray_mode: benchargs.RayMode = .ray_cast,
    samples_per_px: usize = 1,
    bvh_backend: benchargs.BvhBackend = .auto,
    aabb_strat: feebee.HighOrdAabbStrat = .expand,
    bezier_subdivs: u8 = 1,
};

pub const CalculatedMetrics = struct {
    bvh_tp_melem_s: F,
    render_tp_mpx_s: F,
    frame_tp_mpx_s: F,
    e2e_tp_mpx_s: F,
};

pub const BenchResult = struct {
    total_elems: usize,
    total_px: u64,
    primary_rays: u64,
    bvh_nodes: usize,
    scene_prep_ms: F,
    bvh_build_ms: F,
    render_ms: F,
    save_ms: F,
    frame_ms: F,
    e2e_ms: F,
    metrics: CalculatedMetrics,
};

pub const MedianMAD = struct {
    median: F,
    mad: F,
    min: F,
    max: F,
};

pub const BenchStats = struct {
    name: []const u8,
    mesh_type: feebee.MeshType,
    shader_type: ShaderType,
    samp_cfg: ?feebee.TexSampConfig,
    tex_func_case: ?TexFuncCase,

    total_elems: MedianMAD,
    total_px: MedianMAD,
    primary_rays: MedianMAD,
    bvh_nodes: MedianMAD,
    scene_prep: MedianMAD,
    bvh_build: MedianMAD,
    render: MedianMAD,
    save: MedianMAD,
    frame: MedianMAD,
    e2e: MedianMAD,
    bvh_tp: MedianMAD,
    render_tp: MedianMAD,
    frame_tp: MedianMAD,
    e2e_tp: MedianMAD,
};

pub const BenchmarkCSVKind = enum {
    median,
    min,
    max,
    mad,
    cov,
};

pub const BenchmarkCSVValues = struct {
    total_elems: F,
    total_px: F,
    primary_rays: F,
    bvh_nodes: F,
    scene_prep: F,
    bvh_build: F,
    render: F,
    save: F,
    frame: F,
    e2e: F,
    bvh_tp: F,
    render_tp: F,
    frame_tp: F,
    e2e_tp: F,
};

pub fn calcOutputChannels(shader_type: ShaderType) u8 {
    return switch (shader_type) {
        .nodal_rgb, .tex8_rgb, .func_rgb => 3,
        else => 1,
    };
}

pub fn shouldRun(
    shader_type: ShaderType,
    samp_cfg: feebee.TexSampConfig,
) bool {
    const is_tex = (shader_type == .tex8_grey or shader_type == .tex8_rgb);
    if (!is_tex and (samp_cfg.sample != .linear or samp_cfg.mode != .direct)) {
        return false;
    }
    return true;
}

pub fn calcMetrics(
    total_elems: usize,
    pixel_num: [2]u32,
    bvh_build_ms: F,
    render_ms: F,
    frame_ms: F,
    e2e_ms: F,
) CalculatedMetrics {
    const total_px = @as(F, @floatFromInt(pixel_num[0])) *
        @as(F, @floatFromInt(pixel_num[1]));
    const total_elems_f = @as(F, @floatFromInt(total_elems));

    const bvh_sec = bvh_build_ms / 1.0e3;
    const render_sec = render_ms / 1.0e3;
    const frame_sec = frame_ms / 1.0e3;
    const e2e_sec = e2e_ms / 1.0e3;

    const bvh_tp_melem_s = if (bvh_sec > 0.0)
        total_elems_f / (bvh_sec * 1.0e6)
    else
        0.0;
    const render_tp_mpx_s = if (render_sec > 0.0)
        total_px / (render_sec * 1.0e6)
    else
        0.0;
    const frame_tp_mpx_s = if (frame_sec > 0.0)
        total_px / (frame_sec * 1.0e6)
    else
        0.0;
    const e2e_tp_mpx_s = if (e2e_sec > 0.0)
        total_px / (e2e_sec * 1.0e6)
    else
        0.0;

    return .{
        .bvh_tp_melem_s = bvh_tp_melem_s,
        .render_tp_mpx_s = render_tp_mpx_s,
        .frame_tp_mpx_s = frame_tp_mpx_s,
        .e2e_tp_mpx_s = e2e_tp_mpx_s,
    };
}

pub fn calcMedianMAD(outer_alloc: std.mem.Allocator, data: []const F) !MedianMAD {
    if (data.len == 0) {
        return .{
            .median = 0.0,
            .mad = 0.0,
            .min = 0.0,
            .max = 0.0,
        };
    }

    const data_copy = try outer_alloc.dupe(F, data);
    defer outer_alloc.free(data_copy);
    std.mem.sort(F, data_copy, {}, std.sort.asc(F));

    const mid = data_copy.len / 2;
    const median = if (data_copy.len % 2 == 0)
        (data_copy[mid - 1] + data_copy[mid]) / 2.0
    else
        data_copy[mid];

    var abs_devs = try outer_alloc.alloc(F, data_copy.len);
    defer outer_alloc.free(abs_devs);
    for (data_copy, 0..) |val, ii| {
        abs_devs[ii] = @abs(val - median);
    }
    std.mem.sort(F, abs_devs, {}, std.sort.asc(F));
    const mad = if (abs_devs.len % 2 == 0)
        (abs_devs[mid - 1] + abs_devs[mid]) / 2.0
    else
        abs_devs[mid];

    return .{
        .median = median,
        .mad = mad,
        .min = data_copy[0],
        .max = data_copy[data_copy.len - 1],
    };
}

pub fn calcCaseName(
    allocator: std.mem.Allocator,
    mesh_type: feebee.MeshType,
    shader_type: ShaderType,
    samp_cfg: ?feebee.TexSampConfig,
    tex_func_case: ?TexFuncCase,
    fov_scale: F,
) ![]const u8 {
    const name = if (shader_type == .tex8_grey or shader_type == .tex8_rgb)
        try std.fmt.allocPrint(
            allocator,
            "{s}_{s}_{s}_{s}",
            .{
                @tagName(mesh_type),
                @tagName(shader_type),
                @tagName(samp_cfg.?.sample),
                @tagName(samp_cfg.?.mode),
            },
        )
    else if (shader_type == .func or shader_type == .func_rgb)
        try std.fmt.allocPrint(
            allocator,
            "{s}_{s}_{s}_{s}",
            .{
                @tagName(mesh_type),
                @tagName(shader_type),
                @tagName(tex_func_case.?.coord_mode),
                @tagName(tex_func_case.?.builtin),
            },
        )
    else
        try std.fmt.allocPrint(
            allocator,
            "{s}_{s}",
            .{ @tagName(mesh_type), @tagName(shader_type) },
        );
    defer allocator.free(name);

    if (fov_scale < 0.99) {
        return std.fmt.allocPrint(allocator, "{s}_zoom", .{name});
    }
    return allocator.dupe(u8, name);
}

pub fn loadNDArrayFromCSV(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    requested_channels: usize,
    is_time_series: bool,
) !lm.NDArray(F) {
    if (is_time_series) {
        var base = try luca.csvio.loadScalarCsv2D(outer_alloc, io, path);
        defer {
            outer_alloc.free(base.slice);
            base.deinit(outer_alloc);
        }

        var arr = try lm.NDArray(F).initFlat(
            outer_alloc,
            &[_]usize{ 1, base.dims[0], requested_channels },
        );
        errdefer {
            outer_alloc.free(arr.slice);
            arr.deinit(outer_alloc);
        }

        for (0..base.dims[0]) |rr| {
            for (0..requested_channels) |cc| {
                arr.set(&[_]usize{ 0, rr, cc }, base.get(&[_]usize{ rr, cc }));
            }
        }
        return arr;
    }

    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const local_alloc = arena.allocator();
    const lines = try luca.csvio.readCsvToList(local_alloc, io, path);

    if (luca.csvio.hasPackedChannels(lines.items[0])) {
        return luca.csvio.loadPackedCsv2DFromLines(
            outer_alloc,
            lines.items,
            requested_channels,
        );
    }

    return luca.csvio.loadScalarCsv2DFromLines(outer_alloc, lines.items);
}

pub fn loadBenchmarkMeshInput(
    comptime T: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    mesh_type: feebee.MeshType,
    shader_type: ShaderType,
    samp_cfg: ?feebee.TexSampConfig,
    tex_func_case: ?TexFuncCase,
    data_dir: []const u8,
    texture_grey: feebee.TexDataFix(T, 1),
    texture_rgb: feebee.TexDataFix(T, 3),
    mesh_bvh: feebee.MeshBvh,
) !feebee.MeshInput {
    const coord_path = try std.fs.path.join(
        allocator,
        &[_][]const u8{ data_dir, "coords.csv" },
    );
    const conn_path = try std.fs.path.join(
        allocator,
        &[_][]const u8{ data_dir, "connect.csv" },
    );
    const field_path = try std.fs.path.join(
        allocator,
        &[_][]const u8{ data_dir, "field.csv" },
    );
    const uv_path = try std.fs.path.join(
        allocator,
        &[_][]const u8{ data_dir, "uvs.csv" },
    );

    const sim_data = try luca.meshio.loadSimData(
        allocator,
        io,
        coord_path,
        conn_path,
        null,
        null,
    );
    const is_rgb = (calcOutputChannels(shader_type) == 3);
    const shaders: feebee.MeshShaderSetInput = if (is_rgb) blk: {
        const pipe_source: feebee.PipeSourceInput = switch (shader_type) {
            .nodal_rgb => blk_n: {
                const field_raw = try loadNDArrayFromCSV(
                    allocator,
                    io,
                    field_path,
                    3,
                    true,
                );
                break :blk_n .{ .nodal = .{
                    .field = .{
                        .array = field_raw,
                        .array_mem = field_raw.slice,
                    },
                    .scaling = .none,
                } };
            },
            .tex8_rgb => blk_t: {
                const uvs_raw = try loadNDArrayFromCSV(
                    allocator,
                    io,
                    uv_path,
                    2,
                    false,
                );
                if (T == u8) {
                    break :blk_t .{ .tex_rgb_u8 = .{
                        .uvs = .{ .nodal = uvs_raw },
                        .tex = texture_rgb,
                        .samp_cfg = samp_cfg.?,
                    } };
                } else if (T == u16) {
                    break :blk_t .{ .tex_rgb_u16 = .{
                        .uvs = .{ .nodal = uvs_raw },
                        .tex = texture_rgb,
                        .samp_cfg = samp_cfg.?,
                    } };
                } else {
                    @compileError("Unsupported texture storage type.");
                }
            },
            .func_rgb => blk_f: {
                const tex_case = tex_func_case.?;
                const tex_func_uvs: ?feebee.UVInput = if (tex_case.coord_mode == .uv)
                    .{ .nodal = try loadNDArrayFromCSV(allocator, io, uv_path, 2, false) }
                else
                    null;
                break :blk_f .{ .func_rgb = .{
                    .uvs = tex_func_uvs,
                    .coord_mode = switch (tex_case.coord_mode) {
                        .uv => .uv,
                        .param => .para,
                        .world_reference => .world_reference,
                    },
                    .builtin = tex_case.builtin,
                    .params = calcTexFuncParams(tex_case),
                    .scaling = .none,
                } };
            },
            else => unreachable,
        };
        const stages = try allocator.alloc(feebee.ShaderPipeStageInput, 1);
        stages[0] = luca.shaderops.stageSource(pipe_source);
        break :blk .{
            .rgb_pipe = .{
                .stages = stages,
                .resolver = .{ .identity = luca.shaderpipe.identity_channels_3 },
            },
        };
    } else blk: {
        const mono_shader: feebee.ShaderMonoInput = switch (shader_type) {
            .nodal_grey => blk_n: {
                const field_raw = try loadNDArrayFromCSV(
                    allocator,
                    io,
                    field_path,
                    1,
                    true,
                );
                break :blk_n .{ .nodal = .{
                    .field = .{
                        .array = field_raw,
                        .array_mem = field_raw.slice,
                    },
                    .scaling = .none,
                } };
            },
            .tex8_grey => blk_t: {
                const uvs_raw = try loadNDArrayFromCSV(
                    allocator,
                    io,
                    uv_path,
                    2,
                    false,
                );
                if (T == u8) {
                    break :blk_t .{ .tex_u8 = .{
                        .uvs = .{ .nodal = uvs_raw },
                        .tex = texture_grey,
                        .samp_cfg = samp_cfg.?,
                    } };
                } else if (T == u16) {
                    break :blk_t .{ .tex_u16 = .{
                        .uvs = .{ .nodal = uvs_raw },
                        .tex = texture_grey,
                        .samp_cfg = samp_cfg.?,
                    } };
                } else {
                    @compileError("Unsupported texture storage type.");
                }
            },
            .func => blk_f: {
                const tex_case = tex_func_case.?;
                const tex_func_uvs: ?feebee.UVInput = if (tex_case.coord_mode == .uv)
                    .{ .nodal = try loadNDArrayFromCSV(allocator, io, uv_path, 2, false) }
                else
                    null;
                break :blk_f .{ .func = .{
                    .uvs = tex_func_uvs,
                    .coord_mode = switch (tex_case.coord_mode) {
                        .uv => .uv,
                        .param => .para,
                        .world_reference => .world_reference,
                    },
                    .builtin = tex_case.builtin,
                    .params = calcTexFuncParams(tex_case),
                    .scaling = .none,
                } };
            },
            else => unreachable,
        };
        break :blk .{
            .mono_direct = mono_shader,
        };
    };

    return .{
        .mesh_type = mesh_type,
        .normals = .none,
        .coords = sim_data.coords,
        .connect = sim_data.connect,
        .disp = null,
        .shaders = shaders,
        .material = .unlit,
        .bvh = mesh_bvh,
    };
}

pub fn runBenchmarkWithImageOut(
    comptime T: type,
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    mesh_type: feebee.MeshType,
    shader_type: ShaderType,
    samp_cfg: ?feebee.TexSampConfig,
    tex_func_case: ?TexFuncCase,
    data_dir: []const u8,
    render_defaults: BenchRenderDefaults,
    texture_grey: feebee.TexDataFix(T, 1),
    texture_rgb: feebee.TexDataFix(T, 3),
    config: feebee.RenderConfig,
    stats_out_dir_base: []const u8,
    image_out_dir_base: []const u8,
) !BenchResult {
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const mesh_bvh = benchargs.resolveMeshBvh(.{
        .out_dir = "",
        .image_out_dir = "",
        .bvh_backend = render_defaults.bvh_backend,
        .aabb_strat = render_defaults.aabb_strat,
        .bezier_subdivs = render_defaults.bezier_subdivs,
    }, mesh_type);

    const mesh_input = try loadBenchmarkMeshInput(
        T,
        local_alloc,
        io,
        mesh_type,
        shader_type,
        samp_cfg,
        tex_func_case,
        data_dir,
        texture_grey,
        texture_rgb,
        mesh_bvh,
    );

    const roi_pos = luca.sceneops.boundsCenter(&mesh_input.coords);
    const cam_pos = luca.cameraframeops.posFillFrameFromRot(
        &mesh_input.coords,
        render_defaults.pixels_num,
        render_defaults.pixels_size,
        render_defaults.focal_leng,
        render_defaults.rot,
        render_defaults.fov_scale,
    );

    const camera_mode: feebee.CameraMode = switch (render_defaults.ray_mode) {
        .ray_cast => .{
            .ray_cast = .{
                .sub_sample = render_defaults.sub_sample,
                .subpixel_center_map = render_defaults.subpixel_center_map,
            },
        },
        .ray_trace => .{
            .ray_trace = .{
                .samples = render_defaults.samples_per_px,
                .min_samples = render_defaults.samples_per_px,
                .max_depth = 1,
            },
        },
    };

    const camera_input = feebee.CameraInput{
        .pixels_num = render_defaults.pixels_num,
        .pixels_size = render_defaults.pixels_size,
        .pos_world = cam_pos,
        .rot_world = render_defaults.rot,
        .roi_cent_world = roi_pos,
        .focal_length = render_defaults.focal_leng,
        .distort = render_defaults.distort,
        .render_format = if (calcOutputChannels(shader_type) == 3) .rgb else .mono,
        .mode = camera_mode,
    };

    const cwd = std.Io.Dir.cwd();
    if (stats_out_dir_base.len > 0) {
        try cwd.createDirPath(io, stats_out_dir_base);
    }

    const case_name = try calcCaseName(
        local_alloc,
        mesh_type,
        shader_type,
        samp_cfg,
        tex_func_case,
        render_defaults.fov_scale,
    );

    const out_path = if (image_out_dir_base.len > 0)
        image_out_dir_base
    else if (stats_out_dir_base.len > 0)
        try std.fs.path.join(
            local_alloc,
            &[_][]const u8{ stats_out_dir_base, case_name },
        )
    else
        null;

    if (out_path) |case_out_path| {
        try cwd.createDirPath(io, case_out_path);
    }

    const cameras = [_]feebee.CameraInput{camera_input};
    const meshes = [_]feebee.MeshInput{mesh_input};

    var config_run = config;
    if (out_path != null) {
        config_run.output_name_format = case_name;
    }

    var caps = [_]internals.types.FrameBenchCapture{.{}};
    var e2e_times = internals.types.EndToEndTimes{};

    const needs_images_arr = config_run.save_strategy == .memory or
        config_run.save_strategy == .both;
    var image_arr_opt: ?lm.NDArray(F) = null;
    defer if (image_arr_opt) |*arr| {
        outer_alloc.free(arr.slice);
        arr.deinit(outer_alloc);
    };

    if (needs_images_arr) {
        const dims = try feebee.calcAllFramesImageDims(
            &cameras,
            &meshes,
            config_run,
        );
        image_arr_opt = try luca.imageops.initImageBatchArray(
            outer_alloc,
            dims,
        );
    }

    const e2e_start = Timestamp.now(io, .awake);
    if (image_arr_opt) |*arr| {
        try internals.render_mod.renderAdvancedInto(
            outer_alloc,
            io,
            &cameras,
            &meshes,
            config_run,
            out_path,
            arr,
            .{
                .bench_capture = &caps,
                .end_to_end_capture = &e2e_times,
            },
        );
    } else {
        _ = try internals.render_mod.renderAdvanced(
            outer_alloc,
            io,
            &cameras,
            &meshes,
            config_run,
            out_path,
            .{
                .bench_capture = &caps,
                .end_to_end_capture = &e2e_times,
            },
        );
    }
    const e2e_end = Timestamp.now(io, .awake);

    const e2e_ms = @as(F, @floatFromInt(
        e2e_start.durationTo(e2e_end).raw.nanoseconds,
    )) / 1.0e6;
    const scene_prep_ms = @as(F, @floatFromInt(e2e_times.scene_prep_ns)) / 1.0e6;
    const bvh_build_ms = @as(F, @floatFromInt(e2e_times.bvh_build_ns)) / 1.0e6;
    const render_ms = @as(F, @floatFromInt(e2e_times.render_ns)) / 1.0e6;
    const save_ms = @as(F, @floatFromInt(e2e_times.save_ns)) / 1.0e6;
    const frame_ms = @as(F, @floatFromInt(e2e_times.total_ns)) / 1.0e6;

    const total_elems = mesh_input.connect.getElemsNum();
    const total_px = @as(u64, render_defaults.pixels_num[0]) *
        @as(u64, render_defaults.pixels_num[1]);

    const metrics = calcMetrics(
        total_elems,
        render_defaults.pixels_num,
        bvh_build_ms,
        render_ms,
        frame_ms,
        e2e_ms,
    );

    return .{
        .total_elems = total_elems,
        .total_px = total_px,
        .primary_rays = caps[0].primary_rays,
        .bvh_nodes = caps[0].bvh_nodes,
        .scene_prep_ms = scene_prep_ms,
        .bvh_build_ms = bvh_build_ms,
        .render_ms = render_ms,
        .save_ms = save_ms,
        .frame_ms = frame_ms,
        .e2e_ms = e2e_ms,
        .metrics = metrics,
    };
}

pub fn writeBenchmarkConfig(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    benchmark_name: []const u8,
    argv: anytype,
    bench_args: benchargs.BenchArgs,
    fov_scale: F,
) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, bench_args.out_dir);

    const config_path = try std.fs.path.join(
        outer_alloc,
        &[_][]const u8{ bench_args.out_dir, "config.txt" },
    );
    defer outer_alloc.free(config_path);

    var file = try cwd.createFile(io, config_path, .{});
    defer file.close(io);

    var write_buf: [4096]u8 = undefined;
    var buffered_writer = file.writer(io, &write_buf);
    const writer = &buffered_writer.interface;

    try writer.print("benchmark={s}\n", .{benchmark_name});
    try writer.print("stats_out_dir={s}\n", .{bench_args.out_dir});
    try writer.print("image_out_dir={s}\n", .{bench_args.image_out_dir});
    try writer.print("total_threads={d}\n", .{bench_args.total_threads});
    try writer.print("ray_mode={s}\n", .{@tagName(bench_args.ray_mode)});
    try writer.print("samples_per_px={d}\n", .{bench_args.samples_per_px});
    try writer.print("bvh_backend={s}\n", .{@tagName(bench_args.bvh_backend)});
    try writer.print("aabb_strat={s}\n", .{@tagName(bench_args.aabb_strat)});
    try writer.print("bezier_subdivs={d}\n", .{bench_args.bezier_subdivs});
    try writer.print(
        "subpixel_center_map={s}\n",
        .{@tagName(bench_args.subpixel_center_map)},
    );
    try writer.print("save_strategy={s}\n", .{@tagName(bench_args.save_strategy)});
    try writer.print("pixels_x={d}\n", .{bench_args.pixels_num[0]});
    try writer.print("pixels_y={d}\n", .{bench_args.pixels_num[1]});
    try writer.print("sub_sample={d}\n", .{bench_args.sub_sample});
    try writer.print("runs={d}\n", .{bench_args.runs});
    try writer.print("fov_scale={d:.6}\n", .{fov_scale});
    try writer.print("build_simd={s}\n", .{
        @tagName(internals.buildconfig.default_simd),
    });
    try writer.print("build_simd_vector_width={d}\n", .{
        internals.buildconfig.S,
    });
    try writer.print("build_simd_leaf={s}\n", .{
        @tagName(internals.buildconfig.simd_leaf),
    });
    try writer.print("build_precision={s}\n", .{@typeName(F)});
    try writer.writeAll("argv_begin\n");
    for (argv, 0..) |arg, aa| {
        try writer.print("argv_{d}={s}\n", .{ aa, argToSlice(arg) });
    }
    try writer.writeAll("argv_end\n");
    try buffered_writer.flush();
}

pub fn benchmarkCSVHeader() []const u8 {
    return "Case,Element,Shader,Interpolator," ++
        "Total Elems,Total Px,Primary Rays,BVH Nodes," ++
        "Scene Prep [ms],BVH Build [ms],Render Time [ms]," ++
        "Save Time [ms],Frame Time [ms],E2E Time [ms]," ++
        "BVH TP [MElem/s],Render TP [MPx/s]," ++
        "Frame TP [MPx/s],E2E TP [MPx/s]\n";
}

pub fn calcBenchmarkCSVValuesFromStats(
    stats: BenchStats,
    kind: BenchmarkCSVKind,
) BenchmarkCSVValues {
    return .{
        .total_elems = selectStatValue(stats.total_elems, kind),
        .total_px = selectStatValue(stats.total_px, kind),
        .primary_rays = selectStatValue(stats.primary_rays, kind),
        .bvh_nodes = selectStatValue(stats.bvh_nodes, kind),
        .scene_prep = selectStatValue(stats.scene_prep, kind),
        .bvh_build = selectStatValue(stats.bvh_build, kind),
        .render = selectStatValue(stats.render, kind),
        .save = selectStatValue(stats.save, kind),
        .frame = selectStatValue(stats.frame, kind),
        .e2e = selectStatValue(stats.e2e, kind),
        .bvh_tp = selectStatValue(stats.bvh_tp, kind),
        .render_tp = selectStatValue(stats.render_tp, kind),
        .frame_tp = selectStatValue(stats.frame_tp, kind),
        .e2e_tp = selectStatValue(stats.e2e_tp, kind),
    };
}

pub fn calcBenchmarkCSVValuesFromResult(
    result: BenchResult,
) BenchmarkCSVValues {
    return .{
        .total_elems = @floatFromInt(result.total_elems),
        .total_px = @floatFromInt(result.total_px),
        .primary_rays = @floatFromInt(result.primary_rays),
        .bvh_nodes = @floatFromInt(result.bvh_nodes),
        .scene_prep = result.scene_prep_ms,
        .bvh_build = result.bvh_build_ms,
        .render = result.render_ms,
        .save = result.save_ms,
        .frame = result.frame_ms,
        .e2e = result.e2e_ms,
        .bvh_tp = result.metrics.bvh_tp_melem_s,
        .render_tp = result.metrics.render_tp_mpx_s,
        .frame_tp = result.metrics.frame_tp_mpx_s,
        .e2e_tp = result.metrics.e2e_tp_mpx_s,
    };
}

pub fn formatBenchmarkCSVRow(
    allocator: std.mem.Allocator,
    case_name: []const u8,
    mesh_type: feebee.MeshType,
    shader_type: ShaderType,
    samp_cfg: ?feebee.TexSampConfig,
    tex_func_case: ?TexFuncCase,
    values: BenchmarkCSVValues,
) ![]u8 {
    const variant_name = if (samp_cfg) |sc|
        @tagName(sc.sample)
    else if (tex_func_case) |tf|
        @tagName(tf.builtin)
    else
        "nodal";

    return std.fmt.allocPrint(
        allocator,
        "{s},{s},{s},{s}," ++
            "{d:.6},{d:.6},{d:.6},{d:.6}," ++
            "{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}," ++
            "{d:.6},{d:.6},{d:.6},{d:.6}\n",
        .{
            case_name,
            @tagName(mesh_type),
            @tagName(shader_type),
            variant_name,
            values.total_elems,
            values.total_px,
            values.primary_rays,
            values.bvh_nodes,
            values.scene_prep,
            values.bvh_build,
            values.render,
            values.save,
            values.frame,
            values.e2e,
            values.bvh_tp,
            values.render_tp,
            values.frame_tp,
            values.e2e_tp,
        },
    );
}

pub fn writeBenchmarkReport(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    out_dir_base: []const u8,
    stats_list: []const BenchStats,
) !void {
    try writeBenchmarkStatsCSV(
        outer_alloc,
        io,
        out_dir_base,
        stats_list,
        .median,
        "bench_stats_median.csv",
    );
    try writeBenchmarkStatsCSV(
        outer_alloc,
        io,
        out_dir_base,
        stats_list,
        .min,
        "bench_stats_min.csv",
    );
    try writeBenchmarkStatsCSV(
        outer_alloc,
        io,
        out_dir_base,
        stats_list,
        .max,
        "bench_stats_max.csv",
    );
    try writeBenchmarkStatsCSV(
        outer_alloc,
        io,
        out_dir_base,
        stats_list,
        .mad,
        "bench_stats_mad.csv",
    );
    try writeBenchmarkStatsCSV(
        outer_alloc,
        io,
        out_dir_base,
        stats_list,
        .cov,
        "bench_stats_cov.csv",
    );
}

fn writeBenchmarkStatsCSV(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    out_dir_base: []const u8,
    stats_list: []const BenchStats,
    kind: BenchmarkCSVKind,
    file_name: []const u8,
) !void {
    const csv_name = try std.fs.path.join(
        outer_alloc,
        &[_][]const u8{ out_dir_base, file_name },
    );
    defer outer_alloc.free(csv_name);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir_base);

    var file = try cwd.createFile(io, csv_name, .{});
    defer file.close(io);

    var write_buf: [4096]u8 = undefined;
    var buffered_writer = file.writer(io, &write_buf);
    const writer = &buffered_writer.interface;

    try writer.writeAll(benchmarkCSVHeader());

    for (stats_list) |stat_item| {
        const row = try formatBenchmarkCSVRow(
            outer_alloc,
            stat_item.name,
            stat_item.mesh_type,
            stat_item.shader_type,
            stat_item.samp_cfg,
            stat_item.tex_func_case,
            calcBenchmarkCSVValuesFromStats(stat_item, kind),
        );
        defer outer_alloc.free(row);
        try writer.writeAll(row);
    }

    try buffered_writer.flush();
}

fn calcTexFuncParams(tex_func_case: TexFuncCase) feebee.FuncShaderParams {
    const pi: F = std.math.pi;
    const oscillations: F = if (tex_func_case.coord_mode == .param)
        2.0
    else
        6.0;
    const wave_num = 2.0 * pi * oscillations;

    return switch (tex_func_case.builtin) {
        .checker => .{
            .coord_scale = if (tex_func_case.coord_mode == .world_reference)
                .{ 1000.0, 1000.0 }
            else
                .{ 8.0, 8.0 },
            .settings = .{ .checker = .{} },
        },
        .sinusoidal => .{
            .settings = .{
                .sinusoidal = .{
                    .wave_num_scalar = .{ wave_num, wave_num },
                    .wave_num_rgb = .{ wave_num, wave_num, wave_num },
                },
            },
        },
        .sinusoidal_approx => .{
            .settings = .{
                .sinusoidal_approx = .{
                    .wave_num_scalar = .{ wave_num, wave_num },
                    .wave_num_rgb = .{ wave_num, wave_num, wave_num },
                },
            },
        },
        else => luca.shaderfunc.normFuncShaderParams(
            tex_func_case.builtin,
            .{},
        ),
    };
}

fn calcCoVPercent(stats: MedianMAD) F {
    if (stats.median == 0.0) {
        return 0.0;
    }
    return stats.mad / stats.median * 100.0;
}

fn selectStatValue(stats: MedianMAD, kind: BenchmarkCSVKind) F {
    return switch (kind) {
        .median => stats.median,
        .min => stats.min,
        .max => stats.max,
        .mad => stats.mad,
        .cov => calcCoVPercent(stats),
    };
}

fn argToSlice(arg: anytype) []const u8 {
    return switch (@typeInfo(@TypeOf(arg))) {
        .pointer => |pointer_info| switch (pointer_info.size) {
            .slice => arg,
            else => std.mem.span(arg),
        },
        .array => arg[0..],
        else => @compileError("Unsupported command line argument type."),
    };
}
