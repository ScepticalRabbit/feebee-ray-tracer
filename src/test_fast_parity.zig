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
    var loaded = try feebee.benchio.loadBenchScene(outer_alloc, io, data_dir);
    defer loaded.deinit();

    const channels: usize = if (loaded.config.grayscale) 1 else 3;
    const img_size = loaded.config.image_height * loaded.config.image_width * channels;
    const total_size = loaded.scene.frame_count * loaded.scene.cameras.len * img_size;
    const pixels = try outer_alloc.alloc(F, total_size);
    defer outer_alloc.free(pixels);

    try feebee.renderScene(outer_alloc, io, &loaded.scene, &loaded.config, null, pixels);

    for (0..loaded.scene.frame_count) |ff| {
        for (0..loaded.scene.cameras.len) |cc| {
            const gold_path = try std.fmt.allocPrint(
                local_alloc,
                "gold/fast/{s}/frame_{d}_cam_{d}.fimg",
                .{ case_name, ff, cc },
            );
            var gold = try feebee.imageio.loadFIMG(outer_alloc, io, gold_path);
            defer gold.deinit(outer_alloc);

            const base = (ff * loaded.scene.cameras.len + cc) * img_size;
            const actual = pixels[base .. base + img_size];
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
    for (samplers) |name| {
        try checkCaseParity(std.testing.allocator, std.testing.io, name, strict_1e12);
    }
}
