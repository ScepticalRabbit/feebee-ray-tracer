// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const F = feebee.F;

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

const diffuse_nz_zero_tol = ParityTolerance{
    .pixel_atol = 1.0e-9,
    .max_mae = 1.0e-3,
    .max_outlier_fraction = 0.03,
};

fn checkFullCaseParity(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    tol: ParityTolerance,
) !void {
    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const data_dir = try std.fmt.allocPrint(local_alloc, "data/full/{s}", .{case_name});
    var loaded = try feebee.benchio.loadBenchScene(outer_alloc, io, data_dir);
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
                "gold/full/{s}/frame_{d}_cam_{d}.fimg",
                .{ case_name, ff, cc },
            );
            var gold = try feebee.benchio.loadLegacyFIMG(outer_alloc, io, gold_path);
            defer gold.deinit(outer_alloc);

            const actual = try feebee.benchio.extractInterleavedFrame(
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

            std.debug.print(
                "FULL {s} [f{d} c{d}]: max_diff={e:.3}, mae={e:.3}, outliers={d}/{d}\n",
                .{ case_name, ff, cc, max_diff, mae, diff_count, actual.len },
            );
            try std.testing.expect(mae <= tol.max_mae);
            try std.testing.expect(outlier_frac <= tol.max_outlier_fraction);
        }
    }
}

test "full parity: ex3a_basic" {
    try checkFullCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3a_basic",
        strict_1e12,
    );
}

test "full parity: ex3b_elements" {
    try checkFullCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3b_elements",
        diffuse_nz_zero_tol,
    );
}

test "full parity: ex3c_texture" {
    try checkFullCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3c_texture",
        strict_1e9,
    );
}

test "full parity: ex3e_materials" {
    try checkFullCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3e_materials",
        strict_1e9,
    );
}

test "full parity: ex3f_nested" {
    try checkFullCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3f_nested",
        strict_1e9,
    );
}

test "full parity: ex3g_dynamic" {
    try checkFullCaseParity(
        std.testing.allocator,
        std.testing.io,
        "ex3g_dynamic",
        diffuse_nz_zero_tol,
    );
}
