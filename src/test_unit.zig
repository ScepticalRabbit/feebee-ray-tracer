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

fn expectGoldParity(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    atol: F,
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
            for (0..actual.len) |ii| {
                const diff = @abs(actual[ii] - gold.data[ii]);
                if (diff > max_diff) {
                    max_diff = diff;
                }
            }
            if (max_diff > atol) {
                std.debug.print(
                    "Parity mismatch for {s} (frame {d}, cam {d}): max_diff={e} > atol={e}\n",
                    .{ case_name, ff, cc, max_diff, atol },
                );
            }
            try std.testing.expect(max_diff <= atol);
        }
    }
}

test "buildconfig and lagomath scalar linkage" {
    const vec_a = lagomath.initVec3(F, 1.0, 2.0, 3.0);
    const vec_b = lagomath.initVec3(F, 4.0, 5.0, 6.0);
    const dot_val = vec_a.dot(vec_b);
    try std.testing.expectApproxEqAbs(@as(F, 32.0), dot_val, 1.0e-6);
}

test "shape functions partition of unity and derivative sum zero" {
    inline for (.{ 3, 4, 6, 8, 9 }) |N| {
        const xi: F = if (N == 3 or N == 6) 0.25 else 0.3;
        const eta: F = if (N == 3 or N == 6) 0.35 else -0.4;
        var shape_vals: [N]F = undefined;
        var d_xi: [N]F = undefined;
        var d_eta: [N]F = undefined;

        feebee.shapefun.shapeFunc(N, xi, eta, &shape_vals, &d_xi, &d_eta);

        var sum_n: F = 0.0;
        var sum_d_xi: F = 0.0;
        var sum_d_eta: F = 0.0;
        for (0..N) |ii| {
            sum_n += shape_vals[ii];
            sum_d_xi += d_xi[ii];
            sum_d_eta += d_eta[ii];
        }

        try std.testing.expectApproxEqAbs(@as(F, 1.0), sum_n, 1.0e-6);
        try std.testing.expectApproxEqAbs(@as(F, 0.0), sum_d_xi, 1.0e-6);
        try std.testing.expectApproxEqAbs(@as(F, 0.0), sum_d_eta, 1.0e-6);
    }
}

test "c smoke tri3 inline and undersized buffer rejection" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const coords = [_]F{ -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0 };
    const normals = [_]F{ 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 };
    const colors = [_]F{ 0.8, 0.25, 0.125 };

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
    const cameras = [_]feebee.CameraDescriptor{.{
        .center = lagomath.initVec3(F, 0.0, 0.0, 2.0),
        .pixel_00_center = lagomath.initVec3(F, -1.5, 1.5, 0.0),
        .pixel_spacing_x = lagomath.initVec3(F, 0.375, 0.0, 0.0),
        .pixel_spacing_y = lagomath.initVec3(F, 0.0, -0.375, 0.0),
    }};
    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0,
    };
    const config = feebee.RenderConfig{
        .image_height = 9,
        .image_width = 9,
        .samples = 1,
        .min_samples = 1,
        .max_depth = 1,
        .background_color = lagomath.initVec3(F, 0.1, 0.2, 0.3),
    };

    var small_buf: [3]F = undefined;
    try std.testing.expectError(
        error.OutputBufferTooSmall,
        feebee.renderScene(alloc, io, &scene, &config, null, &small_buf),
    );

    var pixels: [9 * 9 * 3]F = undefined;
    try feebee.renderScene(alloc, io, &scene, &config, null, &pixels);

    const center = (4 * 9 + 4) * 3;
    const tol: F = if (F == f64) 1.0e-12 else 1.0e-5;
    for (0..3) |ii| {
        try std.testing.expectApproxEqAbs(colors[ii], pixels[center + ii], tol);
        try std.testing.expectApproxEqAbs(
            config.background_color.vec[ii],
            pixels[ii],
            tol,
        );
    }
}

test "stage 1a gold parity: c_smoke_tri3 and ex3a_basic_fast" {
    const tol: F = if (F == f64) 1.0e-12 else 1.0e-5;
    try expectGoldParity(std.testing.allocator, std.testing.io, "c_smoke_tri3", tol);
    try expectGoldParity(std.testing.allocator, std.testing.io, "ex3a_basic_fast", tol);
}

test "stage 1b all five element intersection kernels hit and miss" {
    const ray_hit = feebee.ray.Ray{
        .origin = lagomath.initVec3(F, 0.0, 0.0, 0.0),
        .direction = lagomath.initVec3(F, 0.0, 0.0, 1.0),
    };
    const ray_miss = feebee.ray.Ray{
        .origin = lagomath.initVec3(F, 10.0, 10.0, 0.0),
        .direction = lagomath.initVec3(F, 0.0, 0.0, 1.0),
    };
    const basis_hit = feebee.intersect.buildRayProjectionBasis(ray_hit);
    const basis_miss = feebee.intersect.buildRayProjectionBasis(ray_miss);
    const tol: F = if (F == f64) 1.0e-9 else 1.0e-4;

    const tri3 = [_]F{ -1, -1, 1, 1, -1, 1, 0, 1, 1 };
    const quad4 = [_]F{ -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1 };
    const tri6 = [_]F{
        -1, -1, 1, 1,   -1, 1, 0,    1, 1,
        0,  -1, 1, 0.5, 0,  1, -0.5, 0, 1,
    };
    const quad8 = [_]F{
        -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
        0,  -1, 1, 1, 0,  1, 0, 1, 1, -1, 0, 1,
    };
    const quad9 = [_]F{
        -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
        0,  -1, 1, 1, 0,  1, 0, 1, 1, -1, 0, 1,
        0,  0,  1,
    };

    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        feebee.intersect.intersectTri3(ray_hit, &tri3).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(feebee.intersect.intersectTri3(ray_miss, &tri3).t),
    );

    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        feebee.intersect.intersectQuad4(ray_hit, &quad4).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(feebee.intersect.intersectQuad4(ray_miss, &quad4).t),
    );

    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        feebee.intersect.intersectCurvedElem(6, ray_hit, basis_hit, &tri6).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(
            feebee.intersect.intersectCurvedElem(6, ray_miss, basis_miss, &tri6).t,
        ),
    );

    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        feebee.intersect.intersectCurvedElem(8, ray_hit, basis_hit, &quad8).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(
            feebee.intersect.intersectCurvedElem(8, ray_miss, basis_miss, &quad8).t,
        ),
    );

    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        feebee.intersect.intersectCurvedElem(9, ray_hit, basis_hit, &quad9).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(
            feebee.intersect.intersectCurvedElem(9, ray_miss, basis_miss, &quad9).t,
        ),
    );
}
