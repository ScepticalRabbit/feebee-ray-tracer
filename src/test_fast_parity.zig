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
const F = feebee.F;
const lm = luca.lagomath;

const default_fails_root = "fails";

fn savePlanarTiff(
    alloc: std.mem.Allocator,
    io: std.Io,
    out_dir: std.Io.Dir,
    base_name: []const u8,
    interleaved: []const F,
    height: usize,
    width: usize,
    channels: usize,
) !void {
    var planar = try lm.NDArray(F).initFlat(alloc, &.{ channels, height, width });
    defer {
        alloc.free(planar.slice);
        planar.deinit(alloc);
    }
    for (0..height) |rr| {
        for (0..width) |cc| {
            const src = (rr * width + cc) * channels;
            for (0..channels) |ch| {
                planar.set(&[_]usize{ ch, rr, cc }, interleaved[src + ch]);
            }
        }
    }
    if (channels == 1) {
        try luca.imageio.saveImage(
            io,
            out_dir,
            base_name,
            &planar,
            0,
            .{ .format = .tiff, .file_bits = 8, .scaling = .auto },
            1,
        );
    } else {
        for (0..channels) |ch| {
            var ch_name_buf: [128]u8 = undefined;
            const ch_name = try std.fmt.bufPrint(
                &ch_name_buf,
                "{s}_ch{d}",
                .{ base_name, ch },
            );
            try luca.imageio.saveImage(
                io,
                out_dir,
                ch_name,
                &planar,
                ch,
                .{ .format = .tiff, .file_bits = 8, .scaling = .auto },
                1,
            );
        }
    }
}

fn saveFailureComparison(
    alloc: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    cam_idx: usize,
    frame_idx: usize,
    actual: []const F,
    gold: []const F,
    height: usize,
    width: usize,
    channels: usize,
) !void {
    const prec_str = if (F == f32) "f32" else "f64";
    const simd_str = if (internals.buildconfig.default_simd == .on) "simdon" else "simdoff";
    const dir_path = try std.fmt.allocPrint(
        alloc,
        "{s}/{s}_{s}_{s}",
        .{ default_fails_root, prec_str, simd_str, case_name },
    );
    defer alloc.free(dir_path);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir_path);
    var out_dir = try cwd.openDir(io, dir_path, .{});
    defer out_dir.close(io);

    const diff = try alloc.alloc(F, actual.len);
    defer alloc.free(diff);
    for (0..actual.len) |ii| {
        diff[ii] = @abs(actual[ii] - gold[ii]);
    }

    var base_buf: [64]u8 = undefined;
    const base_name = try std.fmt.bufPrint(
        &base_buf,
        "cam{d}_frame{d}",
        .{ cam_idx, frame_idx },
    );
    var ref_buf: [80]u8 = undefined;
    const ref_name = try std.fmt.bufPrint(&ref_buf, "{s}_ref", .{base_name});
    var diff_buf: [80]u8 = undefined;
    const diff_name = try std.fmt.bufPrint(&diff_buf, "{s}_diff", .{base_name});

    try savePlanarTiff(alloc, io, out_dir, base_name, actual, height, width, channels);
    try savePlanarTiff(alloc, io, out_dir, ref_name, gold, height, width, channels);
    try savePlanarTiff(alloc, io, out_dir, diff_name, diff, height, width, channels);
}

const ParityTolerance = struct {
    pixel_atol: F,
    max_mae: f64,
    max_outlier_fraction: f64,
};

const strict_1e12 = ParityTolerance{
    .pixel_atol = 1.0e-12,
    .max_mae = 1.0e-12,
    .max_outlier_fraction = 0.0,
};

const strict_1e9 = ParityTolerance{
    .pixel_atol = 1.0e-9,
    .max_mae = 1.0e-9,
    .max_outlier_fraction = 0.0,
};

/// On flat diffuse faces with exact `n_z == 0`, +/-1e-18 rounding flips the sign
/// bit of `n_z` in `copysign(1.0, n_z)` (Duff ONB), rotating a single diffuse
/// bounce azimuth by 180 deg. >99% of pixels still match to 1e-9.
const diffuse_nz_zero_tol = ParityTolerance{
    .pixel_atol = 1.0e-9,
    .max_mae = 1.0e-3,
    .max_outlier_fraction = 0.01,
};

fn checkCaseParity(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    tol: ParityTolerance,
) !void {
    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const data_dir = try std.fmt.allocPrint(local_alloc, "data/fast/{s}", .{case_name});
    var loaded = try internals.benchio.loadBenchScene(outer_alloc, io, data_dir);
    defer loaded.deinit();

    var batch = (try feebee.render(
        outer_alloc,
        io,
        loaded.cameras,
        loaded.meshes,
        loaded.config,
        null,
    )).?;
    defer {
        outer_alloc.free(batch.slice);
        batch.deinit(outer_alloc);
    }

    for (0..loaded.frame_count) |ff| {
        for (0..loaded.cameras.len) |cc| {
            const cam = loaded.cameras[cc];
            const channels: usize = @intCast(cam.render_format.channels());
            const height: usize = @intCast(cam.pixels_num[1]);
            const width: usize = @intCast(cam.pixels_num[0]);

            const gold_path = try std.fmt.allocPrint(
                local_alloc,
                "gold/fast/{s}/frame_{d}_cam_{d}.fimg",
                .{ case_name, ff, cc },
            );
            var gold = try internals.benchio.loadLegacyFIMG(outer_alloc, io, gold_path);
            defer gold.deinit(outer_alloc);

            const actual = try internals.benchio.extractInterleavedFrame(
                outer_alloc,
                &batch,
                cc,
                ff,
                height,
                width,
                channels,
            );
            defer outer_alloc.free(actual);
            try std.testing.expectEqual(gold.data.len, actual.len);

            var max_diff: F = 0.0;
            var diff_count: usize = 0;
            var mae_sum: f64 = 0.0;
            for (0..actual.len) |ii| {
                const diff = @abs(actual[ii] - gold.data[ii]);
                mae_sum += @as(f64, @floatCast(diff));
                if (diff > max_diff) {
                    max_diff = diff;
                }
                if (diff > tol.pixel_atol) {
                    diff_count += 1;
                }
            }
            const mae = mae_sum / @as(f64, @floatFromInt(actual.len));
            const outlier_frac = @as(f64, @floatFromInt(diff_count)) /
                @as(f64, @floatFromInt(actual.len));

            if (mae > tol.max_mae or outlier_frac > tol.max_outlier_fraction) {
                std.debug.print(
                    "MISMATCH {s} [f{d} c{d}]: max_diff={e}, mae={e}, outliers={d}/{d}\n",
                    .{ case_name, ff, cc, max_diff, mae, diff_count, actual.len },
                );
                try saveFailureComparison(
                    outer_alloc,
                    io,
                    case_name,
                    cc,
                    ff,
                    actual,
                    gold.data,
                    height,
                    width,
                    channels,
                );
            }
            try std.testing.expect(mae <= tol.max_mae);
            try std.testing.expect(outlier_frac <= tol.max_outlier_fraction);
        }
    }
}

test "fast parity: c_smoke_tri3" {
    try checkCaseParity(std.testing.allocator, std.testing.io, "c_smoke_tri3", strict_1e12);
}

test "fast parity: ex3a_basic_fast" {
    try checkCaseParity(std.testing.allocator, std.testing.io, "ex3a_basic_fast", strict_1e12);
}

test "fast parity: ex3b_elements_fast" {
    try checkCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3b_elements_fast",
        diffuse_nz_zero_tol,
    );
}

test "fast parity: ex3c_texture_fast" {
    try checkCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3c_texture_fast",
        strict_1e9,
    );
}

test "fast parity: ex3e_materials_fast" {
    try checkCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3e_materials_fast",
        strict_1e9,
    );
}

test "fast parity: ex3f_nested_fast" {
    try checkCaseParity(std.testing.allocator, std.testing.io, "ex3f_nested_fast", strict_1e9);
}

test "fast parity: ex3g_dynamic_fast" {
    try checkCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3g_dynamic_fast",
        diffuse_nz_zero_tol,
    );
}

test "fast parity: ex3h_dof_stereo_fast" {
    try checkCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3h_dof_stereo_fast",
        strict_1e9,
    );
}

test "fast parity: all 7 texture samplers" {
    const samplers = [_][]const u8{
        "sampler_nearest_neighbour",
        "sampler_lanczos_2",
        "sampler_lanczos_3",
        "sampler_catmull_rom",
        "sampler_mitchell_netravali",
        "sampler_bspline",
        "sampler_quintic_spline",
    };
    var any_failed = false;
    for (samplers) |name| {
        checkCaseParity(std.testing.allocator, std.testing.io, name, strict_1e12) catch {
            any_failed = true;
        };
    }
    try std.testing.expect(!any_failed);
}
