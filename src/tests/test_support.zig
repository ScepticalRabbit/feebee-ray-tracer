// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Shared test suite runner, Riley-compatible gold comparison, `./fails/<case>/`
//! artifact dumping (render, reference, diff), and fixture loading helpers.

const std = @import("std");
const internals = @import("feebee_internal");
const luca = @import("luca");
const feebee = @import("feebee");
const lm = luca.lagomath;
const F = feebee.F;
const default_simd = internals.buildconfig.default_simd;

pub const default_fails_root = "fails";
pub var basic_gold_output: ?[]const u8 = null;

pub fn basicGoldRoot() []const u8 {
    return basic_gold_output orelse if (F == f64) "gold/basic_feebee" else "gold/basic_feebee_f32";
}

pub const rel_tol: F = if (F == f32) 1.0e-3 else 1.0e-6;
pub const abs_tol: F = if (F == f32) 1.0e-3 else 1.0e-6;
pub const test_case_verbose: bool = false;

pub const default_pixel_size = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
pub const default_focal_length: F = @floatCast(50.0e-3);

pub const VerifTol = struct {
    para_abs: F = 1.0e-7,
    reproj_abs_px: F = 1.0e-6,
    distort_abs_px: F = 1.0e-6,
};

pub const verif_tol = VerifTol{};

pub const DistortOracleTol = struct {
    ford_abs_norm: F = 5.0e-12,
    inv_abs_norm: F = 2.0e-5,
    jac_abs: F = 2.0e-8,
    jac_rel: F = 2.0e-8,
    backend_abs_norm: F = 2.0e-5,
    compatibility_abs_norm: F = 1.0e-14,
};

pub const distort_oracle_tol = DistortOracleTol{};
pub const distort_roundtrip_abs_px: F = 1.0e-6;

// --------------------------------------------------------------------------------------
// Suite Tracking & Status Reporting
// --------------------------------------------------------------------------------------

const SuiteCounts = struct {
    comparisons: usize,
    suites: usize,
};

const FailureCounts = struct {
    comparisons: std.atomic.Value(usize) = .init(0),
    suites: std.atomic.Value(usize) = .init(0),

    fn reset(self: *FailureCounts) void {
        self.comparisons.store(0, .monotonic);
        self.suites.store(0, .monotonic);
    }

    fn snapshot(self: *const FailureCounts) SuiteCounts {
        return .{
            .comparisons = self.comparisons.load(.monotonic),
            .suites = self.suites.load(.monotonic),
        };
    }

    fn recordGoldFailure(self: *FailureCounts, err: anyerror) !void {
        switch (err) {
            error.PixelMismatch, error.GoldRowsMismatch, error.GoldColsMismatch => {
                _ = self.comparisons.fetchAdd(1, .monotonic);
            },
            else => return err,
        }
    }
};

var failures = FailureCounts{};

pub fn beginSuiteRun() void {
    failures.reset();
}

pub fn recordGoldFailure(err: anyerror) !void {
    try failures.recordGoldFailure(err);
}

pub fn finishSuiteRun(io: std.Io) !void {
    const counts = failures.snapshot();
    try printStatus(
        io,
        "Suite result: {d} gold comparison failures, {d} other suite failures.\n",
        .{ counts.comparisons, counts.suites },
    );
    if (counts.comparisons != 0 or counts.suites != 0) {
        return error.TestSuiteFailures;
    }
}

pub fn printStatus(io: std.Io, comptime format: []const u8, args: anytype) !void {
    _ = io;
    std.debug.print(format, args);
}

pub fn durationToSeconds(
    start: std.Io.Clock.Timestamp,
    end: std.Io.Clock.Timestamp,
) f64 {
    const elapsed_ns = start.durationTo(end).raw.nanoseconds;
    return @as(f64, @floatFromInt(elapsed_ns)) / 1.0e9;
}

pub fn runSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    name: []const u8,
    run_fn: *const fn (std.mem.Allocator, std.Io) anyerror!void,
) !void {
    try printStatus(io, "Running {s} suite...\n", .{name});
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    run_fn(allocator, io) catch |err| {
        _ = failures.suites.fetchAdd(1, .monotonic);
        try printStatus(io, "{s} suite failed: {s}\n", .{ name, @errorName(err) });
    };
    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = durationToSeconds(start, end);
    try printStatus(io, "{s} suite took {d:.3} seconds.\n", .{ name, elapsed_s });
}

pub fn runCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    name: []const u8,
    run_fn: *const fn (std.mem.Allocator, std.Io) anyerror!void,
) !void {
    try printStatus(io, "Running verification case: {s}...\n", .{name});
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    run_fn(allocator, io) catch |err| {
        _ = failures.suites.fetchAdd(1, .monotonic);
        try printStatus(
            io,
            "Verification case {s} failed: {s}\n",
            .{ name, @errorName(err) },
        );
    };
    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = durationToSeconds(start, end);
    try printStatus(
        io,
        "Verification case {s} took {d:.3} seconds.\n",
        .{ name, elapsed_s },
    );
}

// --------------------------------------------------------------------------------------
// Gold Comparison & `./fails/<case>/` Artifact Dumping
// --------------------------------------------------------------------------------------

pub fn openDirEnsured(io: std.Io, dir_path: []const u8) !std.Io.Dir {
    return std.Io.Dir.cwd().createDirPathOpen(io, dir_path, .{});
}

pub fn isValidOneElemFrame(
    case_name: []const u8,
    mesh_type: feebee.MeshType,
    frame: usize,
) bool {
    if (std.mem.eql(u8, case_name, "distort_bulge")) {
        return switch (mesh_type) {
            .tri6 => frame <= 8,
            .quad8, .quad9 => frame >= 2 and frame <= 10,
            else => true,
        };
    }
    if (std.mem.eql(u8, case_name, "distort_tan")) {
        return frame >= 2 and frame <= 10;
    }
    return true;
}

pub fn isApproxEqual(v1: F, v2: F, r_tol: F, a_tol: F) bool {
    if (v1 == v2) {
        return true;
    }
    const diff = @abs(v1 - v2);
    if (diff <= a_tol) {
        return true;
    }
    const abs_v1 = @abs(v1);
    const abs_v2 = @abs(v2);
    const largest = if (abs_v1 > abs_v2) abs_v1 else abs_v2;
    return (diff / largest) <= r_tol;
}

pub fn prepareBasicGold(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    result: *const lm.NDArray(F),
    camera_idx: usize,
    frame: usize,
    field: usize,
) ![]const u8 {
    const name = try std.fmt.allocPrint(
        allocator,
        "cam{d}_frame{d}_field{d}",
        .{ camera_idx, frame, field },
    );
    defer allocator.free(name);
    const path = try std.fmt.allocPrint(allocator, "{s}/{s}.fimg", .{ dir, name });
    errdefer allocator.free(path);

    if (basic_gold_output != null) {
        // Repeated parallel configurations compare against the first render.
        std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                var out_dir = try openDirEnsured(io, dir);
                defer out_dir.close(io);
                const offset = result.subBase2(camera_idx, frame);
                const image = lm.NDArray(F){
                    .dims = result.dims[2..],
                    .strides = result.strides[2..],
                    .slice = result.slice[offset..][0..result.strides[1]],
                };
                try luca.imageio.saveImage(io, out_dir, name, &image, field, .{ .format = .fimg }, 1);
                // TIFF's single-channel writer reads plane zero of its view.
                var dims = [_]usize{ 1, image.dims[1], image.dims[2] };
                const tiff_image = lm.NDArray(F){
                    .dims = &dims,
                    .strides = image.strides,
                    .slice = image.slice[field * image.strides[0] ..][0..image.strides[0]],
                };
                try luca.imageio.saveImage(io, out_dir, name, &tiff_image, 0, .{
                    .format = .tiff,
                    .file_bits = 8,
                    .scaling = .auto,
                }, 1);
            },
            else => return err,
        };
    }
    return path;
}

fn getGoldValue(
    gold: *const lm.NDArray(F),
    path_is_fimg: bool,
    channels: usize,
    ch: usize,
    row: usize,
    col: usize,
) F {
    if (path_is_fimg) {
        return gold.get(&[_]usize{ ch, row, col });
    }
    if (channels == 1) {
        return gold.get(&[_]usize{ row, col });
    }
    return gold.get(&[_]usize{ row, col, ch });
}

fn getActualValue(
    array: *const lm.NDArray(F),
    camera_idx: usize,
    frame: usize,
    field_start: usize,
    ch: usize,
    row: usize,
    col: usize,
) F {
    return switch (array.dims.len) {
        5 => array.get(&[_]usize{ camera_idx, frame, field_start + ch, row, col }),
        4 => array.get(&[_]usize{ frame, field_start + ch, row, col }),
        else => array.get(&[_]usize{ field_start + ch, row, col }),
    };
}

pub fn compareNDArrayToGold(
    allocator: std.mem.Allocator,
    io: std.Io,
    array: *const lm.NDArray(F),
    camera_idx: usize,
    frame: usize,
    field_start: usize,
    channels: usize,
    path: []const u8,
    r_tol: F,
    a_tol: F,
) !void {
    const path_is_fimg = std.mem.endsWith(u8, path, ".fimg");
    var gold = if (path_is_fimg)
        try luca.imageio.loadFIMG(allocator, io, path)
    else if (channels == 1)
        try luca.csvio.loadScalarCsv2D(allocator, io, path)
    else
        try luca.csvio.loadPackedCsv2D(allocator, io, path, channels);
    defer {
        allocator.free(gold.slice);
        gold.deinit(allocator);
    }

    const gold_rows = if (gold.dims.len == 3 and path_is_fimg)
        gold.dims[1]
    else
        gold.dims[0];
    const gold_cols = if (gold.dims.len == 3 and path_is_fimg)
        gold.dims[2]
    else
        gold.dims[1];

    const rows = switch (array.dims.len) {
        5 => array.dims[3],
        4 => array.dims[2],
        else => array.dims[1],
    };
    const cols = switch (array.dims.len) {
        5 => array.dims[4],
        4 => array.dims[3],
        else => array.dims[2],
    };

    if (array.dims.len == 5) {
        if (gold_rows > rows or gold_cols > cols) {
            return error.GoldRowsMismatch;
        }
    } else {
        if (gold_rows != rows) {
            return error.GoldRowsMismatch;
        }
        if (gold_cols != cols) {
            return error.GoldColsMismatch;
        }
    }

    var mismatch_count: usize = 0;
    var max_abs_diff: F = 0.0;
    var first_rr: usize = 0;
    var first_cc: usize = 0;
    var first_gold: F = 0.0;
    var first_actual: F = 0.0;

    for (0..gold_rows) |rr| {
        for (0..gold_cols) |cc| {
            for (0..channels) |ch| {
                const gold_val = getGoldValue(&gold, path_is_fimg, channels, ch, rr, cc);
                const actual_val = getActualValue(
                    array,
                    camera_idx,
                    frame,
                    field_start,
                    ch,
                    rr,
                    cc,
                );
                const diff = @abs(gold_val - actual_val);
                if (diff > max_abs_diff) {
                    max_abs_diff = diff;
                }
                if (!isApproxEqual(gold_val, actual_val, r_tol, a_tol)) {
                    if (mismatch_count == 0) {
                        first_rr = rr;
                        first_cc = cc;
                        first_gold = gold_val;
                        first_actual = actual_val;
                    }
                    mismatch_count += 1;
                }
            }
        }
    }

    if (mismatch_count > 0) {
        std.debug.print(
            "MISMATCH {s} (cam {d} frame {d} field {d}): {d}/{d} px, max_diff={e:.3}, " ++
                "first ({d},{d}) gold={d:.6} actual={d:.6}\n",
            .{
                path,
                camera_idx,
                frame,
                field_start,
                mismatch_count,
                gold_rows * gold_cols * channels,
                max_abs_diff,
                first_rr,
                first_cc,
                first_gold,
                first_actual,
            },
        );
        return error.PixelMismatch;
    }
}

fn loadPackedGold(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    channels: usize,
) !lm.NDArray(F) {
    if (std.mem.endsWith(u8, path, ".fimg")) {
        var array = try luca.imageio.loadFIMG(allocator, io, path);
        defer {
            allocator.free(array.slice);
            array.deinit(allocator);
        }
        if (array.dims[0] != channels) {
            return error.ChannelMismatch;
        }
        const rows = array.dims[1];
        const cols = array.dims[2];
        var packed_img = try lm.NDArray(F).initFlat(
            allocator,
            &[_]usize{ rows, cols, channels },
        );
        for (0..rows) |rr| {
            for (0..cols) |cc| {
                for (0..channels) |ch| {
                    packed_img.set(
                        &[_]usize{ rr, cc, ch },
                        array.get(&[_]usize{ ch, rr, cc }),
                    );
                }
            }
        }
        return packed_img;
    }
    return luca.csvio.loadPackedCsv2D(allocator, io, path, channels);
}

fn extractFrameImageCropped(
    allocator: std.mem.Allocator,
    array: *const lm.NDArray(F),
    camera_idx: usize,
    frame: usize,
    field_start: usize,
    channels: usize,
    image_rows: usize,
    image_cols: usize,
) !lm.NDArray(F) {
    var image = try lm.NDArray(F).initFlat(
        allocator,
        &[_]usize{ image_rows, image_cols, channels },
    );
    for (0..image_rows) |rr| {
        for (0..image_cols) |cc| {
            for (0..channels) |ch| {
                const val = getActualValue(
                    array,
                    camera_idx,
                    frame,
                    field_start,
                    ch,
                    rr,
                    cc,
                );
                image.set(&[_]usize{ rr, cc, ch }, val);
            }
        }
    }
    return image;
}

fn saveImageArtifacts(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    base_name: []const u8,
    image: *const lm.NDArray(F),
) !void {
    const rows = image.dims[0];
    const cols = image.dims[1];
    const channels = image.dims[2];

    const csv_name = try std.fmt.allocPrint(allocator, "{s}.csv", .{base_name});
    defer allocator.free(csv_name);
    const SaveCtx = struct {
        fn getVal(ctx: *const lm.NDArray(F), row: usize, col: usize, ch: usize) F {
            return ctx.get(&[_]usize{ row, col, ch });
        }
    };
    try luca.csvio.savePackedGridCSV(
        io,
        dir,
        csv_name,
        rows,
        cols,
        channels,
        image,
        SaveCtx.getVal,
    );

    var bmp_image = try lm.NDArray(F).initFlat(
        allocator,
        &[_]usize{ channels, rows, cols },
    );
    defer {
        allocator.free(bmp_image.slice);
        bmp_image.deinit(allocator);
    }
    for (0..rows) |rr| {
        for (0..cols) |cc| {
            for (0..channels) |ch| {
                bmp_image.set(
                    &[_]usize{ ch, rr, cc },
                    image.get(&[_]usize{ rr, cc, ch }),
                );
            }
        }
    }
    try luca.imageio.saveImage(
        io,
        dir,
        base_name,
        &bmp_image,
        0,
        .{ .format = .bmp, .file_bits = 8, .scaling = .auto },
        bmp_image.dims[0],
    );
}

pub fn saveComparisonArtifactsFromResult(
    allocator: std.mem.Allocator,
    io: std.Io,
    fails_root: []const u8,
    dir_name: []const u8,
    result: *const lm.NDArray(F),
    camera_idx: usize,
    frame: usize,
    field_start: usize,
    gold_path: []const u8,
    channels: usize,
) !void {
    const prec_str = if (F == f32) "f32" else "f64";
    const simd_str = if (default_simd == .on) "simdon" else "simdoff";
    const full_path = try std.fmt.allocPrint(
        allocator,
        "{s}/{s}_{s}_{s}",
        .{ fails_root, prec_str, simd_str, dir_name },
    );
    defer allocator.free(full_path);

    var out_dir = try openDirEnsured(io, full_path);
    defer out_dir.close(io);

    var gold = try loadPackedGold(allocator, io, gold_path, channels);
    defer {
        allocator.free(gold.slice);
        gold.deinit(allocator);
    }

    var actual = try extractFrameImageCropped(
        allocator,
        result,
        camera_idx,
        frame,
        field_start,
        channels,
        gold.dims[0],
        gold.dims[1],
    );
    defer {
        allocator.free(actual.slice);
        actual.deinit(allocator);
    }

    const base_name = try std.fmt.allocPrint(
        allocator,
        "cam{d}_frame{d}_field{d}",
        .{ camera_idx, frame, field_start },
    );
    defer allocator.free(base_name);

    try saveImageArtifacts(allocator, io, out_dir, base_name, &actual);

    const ref_name = try std.fmt.allocPrint(allocator, "{s}_ref", .{base_name});
    defer allocator.free(ref_name);
    try saveImageArtifacts(allocator, io, out_dir, ref_name, &gold);

    var diff = try lm.NDArray(F).initFlat(allocator, actual.dims);
    defer {
        allocator.free(diff.slice);
        diff.deinit(allocator);
    }
    for (0..actual.slice.len) |ii| {
        diff.slice[ii] = @abs(actual.slice[ii] - gold.slice[ii]);
    }
    const diff_name = try std.fmt.allocPrint(allocator, "{s}_diff", .{base_name});
    defer allocator.free(diff_name);
    try saveImageArtifacts(allocator, io, out_dir, diff_name, &diff);
}

// --------------------------------------------------------------------------------------
// Fixture Loading & Camera Framing Helpers (matching Riley orchestration.zig)
// --------------------------------------------------------------------------------------

pub const SingleMeshPrepared = struct {
    sim_data: luca.SimData,
    uvs: feebee.UVMap,
    camera: luca.cameraprojops.CameraPrepared,
};

pub fn loadData(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !luca.SimData {
    const coords_path = try std.fmt.allocPrint(outer_alloc, "{s}/coords.csv", .{path});
    const connect_path = try std.fmt.allocPrint(
        outer_alloc,
        "{s}/connectivity.csv",
        .{path},
    );
    const field_paths = [_][]const u8{
        try std.fmt.allocPrint(outer_alloc, "{s}/field_disp_x.csv", .{path}),
        try std.fmt.allocPrint(outer_alloc, "{s}/field_disp_y.csv", .{path}),
        try std.fmt.allocPrint(outer_alloc, "{s}/field_disp_z.csv", .{path}),
    };
    return try luca.meshio.loadSimData(
        outer_alloc,
        io,
        coords_path,
        connect_path,
        field_paths[0..],
        null,
    );
}

pub fn initCameraForCoords(
    allocator: std.mem.Allocator,
    coords: *const luca.Coords,
    pixel_num: [2]u32,
    fov_scale: F,
) !luca.cameraprojops.CameraPrepared {
    const rot = luca.Rotation.init(0, 0, 0);
    const cam_pos = luca.cameraframeops.posFillFrameFromRot(
        coords,
        pixel_num,
        default_pixel_size,
        default_focal_length,
        rot,
        fov_scale,
    );
    return try luca.cameraprojops.CameraPrepared.init(allocator, .{
        .pixels_num = pixel_num,
        .pixels_size = default_pixel_size,
        .pos_world = cam_pos,
        .rot_world = rot,
        .roi_cent_world = luca.sceneops.boundsCenter(coords),
        .focal_length = default_focal_length,
        .sub_sample = 2,
    });
}

fn initCameraForSimDataAllFrames(
    allocator: std.mem.Allocator,
    sim_data: *const luca.SimData,
    mesh_type: feebee.MeshType,
    pixel_num: [2]u32,
    fov_scale: F,
) !luca.cameraprojops.CameraPrepared {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const time_steps = if (sim_data.field) |field| field.getTimeN() else 1;
    const mesh_inputs = try local_alloc.alloc(luca.meshtypes.MeshInput, time_steps);

    for (0..time_steps) |tt| {
        var frame_coords = try luca.Coords.initAlloc(
            local_alloc,
            sim_data.coords.mat.rows_num,
        );
        for (0..sim_data.coords.mat.rows_num) |nn| {
            var cx = sim_data.coords.x(nn);
            var cy = sim_data.coords.y(nn);
            var cz = sim_data.coords.z(nn);
            if (sim_data.field) |field| {
                cx += field.array.get(&[_]usize{ tt, nn, 0 });
                cy += field.array.get(&[_]usize{ tt, nn, 1 });
                cz += field.array.get(&[_]usize{ tt, nn, 2 });
            }
            frame_coords.mat.set(nn, 0, cx);
            frame_coords.mat.set(nn, 1, cy);
            frame_coords.mat.set(nn, 2, cz);
        }
        mesh_inputs[tt] = .{
            .mesh_type = mesh_type,
            .coords = frame_coords,
            .connect = sim_data.connect,
            .disp = null,
            .shaders = .{ .mono_direct = .{ .func = .{
                .uvs = null,
                .coord_mode = .para,
                .builtin = .constant,
            } } },
        };
    }

    const rot = luca.Rotation.init(0, 0, 0);
    const roi_pos = luca.sceneops.boundsCenterOverMeshes(mesh_inputs);
    const cam_pos = luca.cameraframeops.posFillFrameFromRotOverMeshes(
        mesh_inputs,
        pixel_num,
        default_pixel_size,
        default_focal_length,
        rot,
        fov_scale,
    );
    return try luca.cameraprojops.CameraPrepared.init(allocator, .{
        .pixels_num = pixel_num,
        .pixels_size = default_pixel_size,
        .pos_world = cam_pos,
        .rot_world = rot,
        .roi_cent_world = roi_pos,
        .focal_length = default_focal_length,
        .sub_sample = 2,
    });
}

pub fn prepareSingleMeshCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    test_type: []const u8,
    mesh_type: feebee.MeshType,
    pixel_num: [2]u32,
    fov_scale: F,
    data_dir_root: []const u8,
) !SingleMeshPrepared {
    const data_name = if (mesh_type == .tri3opt) "tri3" else @tagName(mesh_type);
    const case_name = try std.fmt.allocPrint(allocator, "{s}_{s}", .{ data_name, test_type });
    const data_path = try std.fmt.allocPrint(
        allocator,
        "{s}/{s}",
        .{ data_dir_root, case_name },
    );

    const sim_data = try loadData(allocator, io, data_path);
    const uv_path = try std.fmt.allocPrint(allocator, "{s}/uvs.csv", .{data_path});
    const uvs = try luca.uvio.loadUVMap(allocator, io, uv_path);
    const camera = if (std.mem.startsWith(u8, test_type, "distort_"))
        try initCameraForSimDataAllFrames(
            allocator,
            &sim_data,
            mesh_type,
            pixel_num,
            fov_scale,
        )
    else
        try initCameraForCoords(allocator, &sim_data.coords, pixel_num, fov_scale);

    return .{
        .sim_data = sim_data,
        .uvs = uvs,
        .camera = camera,
    };
}
