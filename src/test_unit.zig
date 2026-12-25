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

test "parachunkexec static, dynamic, and error propagation" {
    const alloc = std.testing.allocator;
    var pool = feebee.scalingpolicy.ManagedThreadPool.init(alloc, 4);
    defer pool.deinit();
    var exec = pool.executor();

    const dom_len: usize = 257;
    const static_out = try alloc.alloc(usize, dom_len);
    defer alloc.free(static_out);
    @memset(static_out, 0);

    const FillCtx = struct {
        out: []usize,
    };
    const FillAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = chunk_idx;
            const ctx: *FillCtx = @ptrCast(@alignCast(ctx_ptr));
            for (range_start..range_end) |ii| {
                ctx.out[ii] = ii + 1;
            }
        }
    };

    var static_ctx = FillCtx{ .out = static_out };
    feebee.parachunkexec.runStaticRange(&exec, @ptrCast(&static_ctx), FillAdapter.run, dom_len, 16);
    for (0..dom_len) |ii| {
        try std.testing.expectEqual(ii + 1, static_out[ii]);
    }

    const dyn_out = try alloc.alloc(usize, dom_len);
    defer alloc.free(dyn_out);
    @memset(dyn_out, 0);
    var dyn_ctx = FillCtx{ .out = dyn_out };
    feebee.parachunkexec.runDynRange(&exec, @ptrCast(&dyn_ctx), FillAdapter.run, dom_len, 3);
    for (0..dom_len) |ii| {
        try std.testing.expectEqual(ii + 1, dyn_out[ii]);
    }

    const FailAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            range_start: usize,
            range_end: usize,
        ) anyerror!void {
            _ = ctx_ptr;
            _ = worker_idx;
            if (range_start <= 42 and 42 < range_end) {
                return error.TestWorkerFailure;
            }
        }
    };
    var dummy: u8 = 0;
    try std.testing.expectError(
        error.TestWorkerFailure,
        feebee.parachunkexec.runDynRangeWithWorkerErr(
            &exec,
            @ptrCast(&dummy),
            FailAdapter.run,
            dom_len,
            4,
        ),
    );
}

test "scalingpolicy budget and scanline grain size" {
    try std.testing.expectEqual(
        @as(u16, 1),
        feebee.scalingpolicy.availableThreadBudget(.serial),
    );
    try std.testing.expectEqual(
        @as(u16, 1),
        feebee.scalingpolicy.availableThreadBudget(.{ .threads = 0 }),
    );
    try std.testing.expectEqual(
        @as(u16, 8),
        feebee.scalingpolicy.availableThreadBudget(.{ .threads = 8 }),
    );
    try std.testing.expect(feebee.scalingpolicy.availableThreadBudget(.auto) >= 1);
    try std.testing.expectEqual(
        @as(usize, 4),
        feebee.scalingpolicy.renderWorkers(8, 4),
    );
    try std.testing.expectEqual(
        @as(usize, 4),
        feebee.scalingpolicy.scanlineGrainSize(512, 8),
    );
    try std.testing.expectEqual(
        @as(usize, 1),
        feebee.scalingpolicy.scanlineGrainSize(16, 8),
    );
}

test "multi-thread rendering matches single-thread bit-for-bit" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cases = [_][]const u8{
        "ex3a_basic_fast",
        "ex3e_materials_fast",
        "ex3f_nested_fast",
        "ex3h_dof_stereo_fast",
    };

    for (cases) |case_name| {
        var path_buf: [128]u8 = undefined;
        const data_dir = try std.fmt.bufPrint(&path_buf, "data/fast/{s}", .{case_name});
        var loaded = try feebee.benchio.loadBenchScene(alloc, io, data_dir);
        defer loaded.deinit();

        const channels: usize = if (loaded.config.grayscale) 1 else 3;
        const img_size = loaded.config.image_height * loaded.config.image_width * channels;
        const total_size = loaded.scene.frame_count * loaded.scene.cameras.len * img_size;

        const ref_pixels = try alloc.alloc(F, total_size);
        defer alloc.free(ref_pixels);
        const mt_pixels = try alloc.alloc(F, total_size);
        defer alloc.free(mt_pixels);

        var serial_cfg = loaded.config;
        serial_cfg.parallel = .serial;
        try feebee.renderScene(alloc, io, &loaded.scene, &serial_cfg, null, ref_pixels);

        for ([_]u16{ 2, 4, 8 }) |thread_count| {
            var mt_cfg = loaded.config;
            mt_cfg.parallel = .{ .threads = thread_count };
            try feebee.renderScene(alloc, io, &loaded.scene, &mt_cfg, null, mt_pixels);
            try std.testing.expectEqualSlices(F, ref_pixels, mt_pixels);
        }
    }
}

test "parallel BVH build matches serial BVH bit-for-bit on large mesh" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(
        @as(usize, 1),
        feebee.scalingpolicy.bvhWorkers(
            8,
            feebee.scalingpolicy.bvh_parallel_elem_threshold - 1,
        ),
    );
    try std.testing.expectEqual(
        @as(usize, 8),
        feebee.scalingpolicy.bvhWorkers(
            8,
            feebee.scalingpolicy.bvh_parallel_elem_threshold,
        ),
    );

    // 48 x 48 grid of quads = 4,608 tri3 elements (> threshold).
    const grid_n: usize = 48;
    const elem_count: usize = grid_n * grid_n * 2;
    const coords = try alloc.alloc(F, elem_count * 3 * 3);
    defer alloc.free(coords);
    const normals = try alloc.alloc(F, elem_count * 3 * 3);
    defer alloc.free(normals);
    const colors = try alloc.alloc(F, elem_count * 3);
    defer alloc.free(colors);

    const step: F = 2.0 / @as(F, @floatFromInt(grid_n));
    var ee: usize = 0;
    for (0..grid_n) |jj| {
        for (0..grid_n) |ii| {
            const x0: F = -1.0 + @as(F, @floatFromInt(ii)) * step;
            const y0: F = -1.0 + @as(F, @floatFromInt(jj)) * step;
            const x1 = x0 + step;
            const y1 = y0 + step;

            const tris = [2][9]F{
                .{ x0, y0, 0.0, x1, y0, 0.0, x1, y1, 0.0 },
                .{ x0, y0, 0.0, x1, y1, 0.0, x0, y1, 0.0 },
            };
            for (tris) |tri| {
                const cbase = ee * 9;
                @memcpy(coords[cbase .. cbase + 9], &tri);
                for (0..3) |nn| {
                    normals[cbase + nn * 3 + 0] = 0.0;
                    normals[cbase + nn * 3 + 1] = 0.0;
                    normals[cbase + nn * 3 + 2] = 1.0;
                }
                colors[ee * 3 + 0] = 0.5 * (x0 + 1.0);
                colors[ee * 3 + 1] = 0.5 * (y0 + 1.0);
                colors[ee * 3 + 2] = 0.25;
                ee += 1;
            }
        }
    }

    const meshes = [_]feebee.MeshDescriptor{.{
        .element_count = elem_count,
        .element_type = .tri3,
        .surface_type = .solid_color,
        .material = .unlit,
        .object_type = .shell,
        .coordinates = coords,
        .normals = normals,
        .colors = colors,
    }};
    const cameras = [_]feebee.CameraDescriptor{.{
        .center = lagomath.initVec3(F, 0.0, 0.0, 4.0),
        .pixel_00_center = lagomath.initVec3(F, -0.95, 0.95, 0.0),
        .pixel_spacing_x = lagomath.initVec3(F, 1.9 / 31.0, 0.0, 0.0),
        .pixel_spacing_y = lagomath.initVec3(F, 0.0, -1.9 / 31.0, 0.0),
    }};
    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0,
    };

    const img_len: usize = 32 * 32 * 3;
    const ref_pixels = try alloc.alloc(F, img_len);
    defer alloc.free(ref_pixels);
    const par_pixels = try alloc.alloc(F, img_len);
    defer alloc.free(par_pixels);

    const cfg_serial = feebee.RenderConfig{
        .image_height = 32,
        .image_width = 32,
        .samples = 2,
        .min_samples = 2,
        .max_depth = 1,
        .parallel = .serial,
    };
    try feebee.renderScene(alloc, io, &scene, &cfg_serial, null, ref_pixels);

    for ([_]u16{ 2, 4, 8 }) |thread_count| {
        var cfg_par = cfg_serial;
        cfg_par.parallel = .{ .threads = thread_count };
        try feebee.renderScene(alloc, io, &scene, &cfg_par, null, par_pixels);
        try std.testing.expectEqualSlices(F, ref_pixels, par_pixels);
    }
}

test "bezier AABB bounds enclose curved tri6, quad8, and quad9 elements" {
    const tol = feebee.buildconfig.tol.aabb_min_buffer;

    // Strongly curved tri6: mid-edge nodes pushed in +z and outward in x/y.
    const tri6_coords = [_]F{
        0.0,  0.0,   0.0,
        1.0,  0.0,   0.0,
        0.0,  1.0,   0.0,
        0.5,  -0.35, 0.45,
        0.75, 0.75,  -0.4,
        -0.3, 0.5,   0.35,
    };
    var tri6_box = feebee.bvh.AABB.initEmpty();
    feebee.bvh.AABB.buildForElementBezier(.tri6, &tri6_box, &tri6_coords);
    tri6_box.expand(0.0, tol);
    for (0..21) |ii| {
        const xi = @as(F, @floatFromInt(ii)) / 20.0;
        for (0..21) |jj| {
            const eta = @as(F, @floatFromInt(jj)) / 20.0;
            if (xi + eta > 1.0 + 1.0e-9) {
                continue;
            }
            const w = feebee.shapefun.shapeWeights(6, xi, eta);
            for (0..3) |ax| {
                var val: F = 0.0;
                for (0..6) |nn| {
                    val += w[nn] * tri6_coords[nn * 3 + ax];
                }
                try std.testing.expect(val >= tri6_box.corner_min[ax]);
                try std.testing.expect(val <= tri6_box.corner_max[ax]);
            }
        }
    }

    // Strongly curved quad8.
    const quad8_coords = [_]F{
        -1.0,  -1.0, 0.0,
        1.0,   -1.0, 0.0,
        1.0,   1.0,  0.0,
        -1.0,  1.0,  0.0,
        0.0,   -1.4, 0.5,
        1.35,  0.0,  -0.45,
        0.0,   1.4,  0.5,
        -1.35, 0.0,  -0.45,
    };
    var quad8_box = feebee.bvh.AABB.initEmpty();
    feebee.bvh.AABB.buildForElementBezier(.quad8, &quad8_box, &quad8_coords);
    quad8_box.expand(0.0, tol);
    for (0..21) |ii| {
        const xi = -1.0 + 2.0 * @as(F, @floatFromInt(ii)) / 20.0;
        for (0..21) |jj| {
            const eta = -1.0 + 2.0 * @as(F, @floatFromInt(jj)) / 20.0;
            const w = feebee.shapefun.shapeWeights(8, xi, eta);
            for (0..3) |ax| {
                var val: F = 0.0;
                for (0..8) |nn| {
                    val += w[nn] * quad8_coords[nn * 3 + ax];
                }
                try std.testing.expect(val >= quad8_box.corner_min[ax]);
                try std.testing.expect(val <= quad8_box.corner_max[ax]);
            }
        }
    }

    // Strongly curved quad9 with strong center bulge.
    const quad9_coords = [_]F{
        -1.0, -1.0, 0.0,
        1.0,  -1.0, 0.0,
        1.0,  1.0,  0.0,
        -1.0, 1.0,  0.0,
        0.0,  -1.2, 0.2,
        1.2,  0.0,  -0.2,
        0.0,  1.2,  0.2,
        -1.2, 0.0,  -0.2,
        0.0,  0.0,  0.85,
    };
    var quad9_box = feebee.bvh.AABB.initEmpty();
    feebee.bvh.AABB.buildForElementBezier(.quad9, &quad9_box, &quad9_coords);
    quad9_box.expand(0.0, tol);
    for (0..21) |ii| {
        const xi = -1.0 + 2.0 * @as(F, @floatFromInt(ii)) / 20.0;
        for (0..21) |jj| {
            const eta = -1.0 + 2.0 * @as(F, @floatFromInt(jj)) / 20.0;
            const w = feebee.shapefun.shapeWeights(9, xi, eta);
            for (0..3) |ax| {
                var val: F = 0.0;
                for (0..9) |nn| {
                    val += w[nn] * quad9_coords[nn * 3 + ax];
                }
                try std.testing.expect(val >= quad9_box.corner_min[ax]);
                try std.testing.expect(val <= quad9_box.corner_max[ax]);
            }
        }
    }

    // De Casteljau subdivision monotonically tightens bounds while still enclosing surface.
    var tri6_sub1 = feebee.bvh.AABB.initEmpty();
    feebee.bvh.AABB.buildForElementBezierSubdiv(.tri6, &tri6_sub1, &tri6_coords, 1);
    tri6_sub1.expand(0.0, tol);
    try std.testing.expect(tri6_sub1.surfaceArea() <= tri6_box.surfaceArea() + 1.0e-9);

    var quad9_sub1 = feebee.bvh.AABB.initEmpty();
    feebee.bvh.AABB.buildForElementBezierSubdiv(.quad9, &quad9_sub1, &quad9_coords, 1);
    quad9_sub1.expand(0.0, tol);
    try std.testing.expect(quad9_sub1.surfaceArea() <= quad9_box.surfaceArea() + 1.0e-9);
    for (0..21) |ii| {
        const xi = -1.0 + 2.0 * @as(F, @floatFromInt(ii)) / 20.0;
        for (0..21) |jj| {
            const eta = -1.0 + 2.0 * @as(F, @floatFromInt(jj)) / 20.0;
            const w = feebee.shapefun.shapeWeights(9, xi, eta);
            for (0..3) |ax| {
                var val: F = 0.0;
                for (0..9) |nn| {
                    val += w[nn] * quad9_coords[nn * 3 + ax];
                }
                try std.testing.expect(val >= quad9_sub1.corner_min[ax]);
                try std.testing.expect(val <= quad9_sub1.corner_max[ax]);
            }
        }
    }
}

test "tinybvh C backend matches classic BVH on tri3 scene" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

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
    const colors = [_]F{ 0.25, 0.5, 0.75 };
    var meshes = [_]feebee.MeshDescriptor{.{
        .element_count = 1,
        .element_type = .tri3,
        .surface_type = .solid_color,
        .material = .unlit,
        .object_type = .shell,
        .coordinates = &coords,
        .normals = &normals,
        .colors = &colors,
        .bvh = .classic,
    }};
    const cameras = [_]feebee.CameraDescriptor{.{
        .center = lagomath.initVec3(F, 0.0, 0.0, 4.0),
        .pixel_00_center = lagomath.initVec3(F, -0.95, 0.95, 0.0),
        .pixel_spacing_x = lagomath.initVec3(F, 1.9 / 15.0, 0.0, 0.0),
        .pixel_spacing_y = lagomath.initVec3(F, 0.0, -1.9 / 15.0, 0.0),
    }};
    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0,
    };

    const img_len: usize = 16 * 16 * 3;
    const classic_px = try alloc.alloc(F, img_len);
    defer alloc.free(classic_px);
    const tinybvh_px = try alloc.alloc(F, img_len);
    defer alloc.free(tinybvh_px);

    const cfg = feebee.RenderConfig{
        .image_height = 16,
        .image_width = 16,
        .samples = 1,
        .min_samples = 1,
        .max_depth = 1,
        .parallel = .serial,
    };
    try feebee.renderScene(alloc, io, &scene, &cfg, null, classic_px);

    meshes[0].bvh = .tinybvh;
    try feebee.renderScene(alloc, io, &scene, &cfg, null, tinybvh_px);

    try std.testing.expectEqualSlices(F, classic_px, tinybvh_px);
}

test "resolveMeshBvh defaults and linear bezier rejection" {
    const lin_auto = try feebee.resolveMeshBvh(.auto, false);
    try std.testing.expectEqual(feebee.ResolvedMeshBvh.tinycurve, lin_auto);

    const cur_auto = try feebee.resolveMeshBvh(.auto, true);
    try std.testing.expectEqual(
        feebee.ResolvedMeshBvh{ .tinycurve_bezier = .{ .subdivs = 1 } },
        cur_auto,
    );

    try std.testing.expectError(
        error.InvalidBvhForElementType,
        feebee.resolveMeshBvh(.{ .tinycurve_bezier = .{ .subdivs = 1 } }, false),
    );
}

test "per-mesh heterogeneous BVH scene matches classic render" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const coords_a = [_]F{
        -1.0, -1.0, 0.0,
        0.0,  -1.0, 0.0,
        -0.5, 1.0,  0.0,
    };
    const coords_b = [_]F{
        0.0, -1.0, 0.0,
        1.0, -1.0, 0.0,
        0.5, 1.0,  0.0,
    };
    const normals = [_]F{
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
    };
    const colors_a = [_]F{ 0.8, 0.2, 0.2 };
    const colors_b = [_]F{ 0.2, 0.8, 0.2 };

    var meshes = [_]feebee.MeshDescriptor{
        .{
            .element_count = 1,
            .element_type = .tri3,
            .surface_type = .solid_color,
            .material = .unlit,
            .object_type = .shell,
            .coordinates = &coords_a,
            .normals = &normals,
            .colors = &colors_a,
            .bvh = .classic,
        },
        .{
            .element_count = 1,
            .element_type = .tri3,
            .surface_type = .solid_color,
            .material = .unlit,
            .object_type = .shell,
            .coordinates = &coords_b,
            .normals = &normals,
            .colors = &colors_b,
            .bvh = .classic,
        },
    };
    const cameras = [_]feebee.CameraDescriptor{.{
        .center = lagomath.initVec3(F, 0.0, 0.0, 4.0),
        .pixel_00_center = lagomath.initVec3(F, -0.95, 0.95, 0.0),
        .pixel_spacing_x = lagomath.initVec3(F, 1.9 / 15.0, 0.0, 0.0),
        .pixel_spacing_y = lagomath.initVec3(F, 0.0, -1.9 / 15.0, 0.0),
    }};
    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0,
    };
    const cfg = feebee.RenderConfig{
        .image_height = 16,
        .image_width = 16,
        .samples = 1,
        .min_samples = 1,
        .max_depth = 1,
        .parallel = .serial,
    };

    const img_len: usize = 16 * 16 * 3;
    const ref_px = try alloc.alloc(F, img_len);
    defer alloc.free(ref_px);
    const mixed_px = try alloc.alloc(F, img_len);
    defer alloc.free(mixed_px);

    try feebee.renderScene(alloc, io, &scene, &cfg, null, ref_px);

    meshes[0].bvh = .tinybvh;
    meshes[1].bvh = .auto;
    try feebee.renderScene(alloc, io, &scene, &cfg, null, mixed_px);

    try std.testing.expectEqualSlices(F, ref_px, mixed_px);

    meshes[0].bvh = .{ .tinycurve_bezier = .{ .subdivs = 1 } };
    try std.testing.expectError(
        error.InvalidBvhForElementType,
        feebee.renderScene(alloc, io, &scene, &cfg, null, mixed_px),
    );
}

test "ray_cast with rect subpixel grid produces deterministic hits" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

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
    const colors = [_]F{ 0.5, 0.5, 0.5 };
    const meshes = [_]feebee.MeshDescriptor{.{
        .element_count = 1,
        .element_type = .tri3,
        .surface_type = .solid_color,
        .material = .unlit,
        .object_type = .shell,
        .coordinates = &coords,
        .normals = &normals,
        .colors = &colors,
    }};
    const cameras = [_]feebee.CameraDescriptor{.{
        .center = lagomath.initVec3(F, 0.0, 0.0, 4.0),
        .pixel_00_center = lagomath.initVec3(F, -0.95, 0.95, 0.0),
        .pixel_spacing_x = lagomath.initVec3(F, 1.9 / 15.0, 0.0, 0.0),
        .pixel_spacing_y = lagomath.initVec3(F, 0.0, -1.9 / 15.0, 0.0),
    }};
    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0,
    };

    const img_len: usize = 16 * 16;
    const cast_1x1 = try alloc.alloc(F, img_len);
    defer alloc.free(cast_1x1);
    const cast_2x2 = try alloc.alloc(F, img_len);
    defer alloc.free(cast_2x2);

    var cfg = feebee.RenderConfig{
        .image_height = 16,
        .image_width = 16,
        .grayscale = true,
        .ray_mode = .ray_cast,
        .sample_mode = .rect,
        .subpx_n = 1,
        .parallel = .serial,
    };
    try feebee.renderScene(alloc, io, &scene, &cfg, null, cast_1x1);

    cfg.subpx_n = 2;
    try feebee.renderScene(alloc, io, &scene, &cfg, null, cast_2x2);

    // Center pixel (8, 8) must hit the triangle in both 1x1 and 2x2.
    try std.testing.expectApproxEqAbs(@as(F, 0.5), cast_1x1[8 * 16 + 8], 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(F, 0.5), cast_2x2[8 * 16 + 8], 1.0e-6);
    // Corner pixel (0, 0) must miss (background = 0.0).
    try std.testing.expectApproxEqAbs(@as(F, 0.0), cast_1x1[0], 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(F, 0.0), cast_2x2[0], 1.0e-6);
}

test "tinycurvebvh matches tinybvh C node count on tri3 grid" {
    const alloc = std.testing.allocator;
    const grid_n: usize = 16;
    const elem_count: usize = grid_n * grid_n * 2;
    const coords = try alloc.alloc(F, elem_count * 9);
    defer alloc.free(coords);
    const normals = try alloc.alloc(F, elem_count * 9);
    defer alloc.free(normals);
    const colors = try alloc.alloc(F, elem_count * 3);
    defer alloc.free(colors);

    var ee: usize = 0;
    for (0..grid_n) |yy| {
        for (0..grid_n) |xx| {
            const x0: F = @floatFromInt(xx);
            const y0: F = @floatFromInt(yy);
            const x1: F = x0 + 1.0;
            const y1: F = y0 + 1.0;
            const z0: F = @sin(x0 * 0.3) * @cos(y0 * 0.3);

            // Triangle 1
            const b1 = ee * 9;
            coords[b1 + 0] = x0;
            coords[b1 + 1] = y0;
            coords[b1 + 2] = z0;
            coords[b1 + 3] = x1;
            coords[b1 + 4] = y0;
            coords[b1 + 5] = z0;
            coords[b1 + 6] = x1;
            coords[b1 + 7] = y1;
            coords[b1 + 8] = z0;
            for (0..3) |kk| {
                normals[b1 + kk * 3 + 0] = 0.0;
                normals[b1 + kk * 3 + 1] = 0.0;
                normals[b1 + kk * 3 + 2] = 1.0;
            }
            colors[ee * 3 + 0] = 0.5;
            colors[ee * 3 + 1] = 0.5;
            colors[ee * 3 + 2] = 0.5;
            ee += 1;

            // Triangle 2
            const b2 = ee * 9;
            coords[b2 + 0] = x0;
            coords[b2 + 1] = y0;
            coords[b2 + 2] = z0;
            coords[b2 + 3] = x1;
            coords[b2 + 4] = y1;
            coords[b2 + 5] = z0;
            coords[b2 + 6] = x0;
            coords[b2 + 7] = y1;
            coords[b2 + 8] = z0;
            for (0..3) |kk| {
                normals[b2 + kk * 3 + 0] = 0.0;
                normals[b2 + kk * 3 + 1] = 0.0;
                normals[b2 + kk * 3 + 2] = 1.0;
            }
            colors[ee * 3 + 0] = 0.5;
            colors[ee * 3 + 1] = 0.5;
            colors[ee * 3 + 2] = 0.5;
            ee += 1;
        }
    }

    const mesh = feebee.MeshDescriptor{
        .element_count = elem_count,
        .element_type = .tri3,
        .surface_type = .solid_color,
        .material = .unlit,
        .object_type = .shell,
        .coordinates = coords,
        .normals = normals,
        .colors = colors,
    };

    var local_arena = std.heap.ArenaAllocator.init(alloc);
    defer local_arena.deinit();

    var tc_blas = try feebee.tinycurvebvh.buildSingleBlas(
        alloc,
        local_arena.allocator(),
        null,
        std.math.maxInt(usize),
        &mesh,
        0,
        0,
        .{},
    );
    defer tc_blas.deinit(alloc);

    var tb_blas = try feebee.tinybvh.buildSingleBlas(alloc, &mesh, 0, 0, false);
    defer tb_blas.deinit(alloc);

    // Deep structural + floating-point parity check against tinybvh(c)'s raw BVH4_CPU buffer
    // in f64 (in f32, SAH tie-breaking can legitimately differ by a few splits).
    if (comptime F != f64) {
        for (0..3) |axis| {
            try std.testing.expectApproxEqAbs(
                tb_blas.bounding_box.corner_min[axis],
                tc_blas.bounding_box.corner_min[axis],
                1.0e-5,
            );
            try std.testing.expectApproxEqAbs(
                tb_blas.bounding_box.corner_max[axis],
                tc_blas.bounding_box.corner_max[axis],
                1.0e-5,
            );
        }
        try std.testing.expect(tc_blas.bvh4_flat.len > 0);
        return;
    }

    const tb_raw = try tb_blas.rawNodeBuffer();
    const tc_raw = std.mem.sliceAsBytes(tc_blas.bvh4_flat);
    try std.testing.expectEqual(tb_raw.len, tc_raw.len);

    const TbBvh4Node = extern struct {
        xmin: [4]F,
        xmax: [4]F,
        ymin: [4]F,
        ymax: [4]F,
        zmin: [4]F,
        zmax: [4]F,
        child: [4]u32,
        perm: [4]u32,
        _pad: [if (F == f64) 8 else 0]u32,
    };
    const TbPrimIdx = if (F == f64) u64 else u32;
    const TbTri4Leaf = extern struct {
        v0x: [4]F,
        v0y: [4]F,
        v0z: [4]F,
        e1x: [4]F,
        e1y: [4]F,
        e1z: [4]F,
        e2x: [4]F,
        e2y: [4]F,
        e2z: [4]F,
        prim_idx: [4]TbPrimIdx,
        _pad: [if (F == f64) 0 else 8]u32,
    };
    const tb_leaf_bit: u32 = 1 << 30;
    const tb_empty_bit: u32 = 1 << 31;
    const tb_idx_mask: u32 = 0x1FFF_FFFF;
    const tol: F = if (F == f64) 1.0e-12 else 1.0e-5;

    const Pair = struct { tc_blk: u32, tb_blk: u32 };
    var stack: [512]Pair = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .tc_blk = 0, .tb_blk = 0 };
    sp += 1;

    var checked_nodes: usize = 0;
    var checked_leaves: usize = 0;
    while (sp > 0) {
        sp -= 1;
        const pair = stack[sp];
        const tc_node: *const feebee.tinycurvebvh.Bvh4Node = @ptrCast(
            @alignCast(&tc_blas.bvh4_flat[pair.tc_blk]),
        );
        const tb_node: *const TbBvh4Node = @ptrCast(
            @alignCast(&tb_raw[@as(usize, pair.tb_blk) * 64]),
        );
        checked_nodes += 1;

        const tc_xmin: [4]F = tc_node.xmin;
        const tc_xmax: [4]F = tc_node.xmax;
        const tc_ymin: [4]F = tc_node.ymin;
        const tc_ymax: [4]F = tc_node.ymax;
        const tc_zmin: [4]F = tc_node.zmin;
        const tc_zmax: [4]F = tc_node.zmax;

        for (0..4) |ll| {
            const tc_ch = tc_node.child[ll];
            const tb_ch = tb_node.child[ll];
            const tc_empty = (tc_ch == feebee.tinycurvebvh.invalid_child);
            const tb_empty = (tb_ch & tb_empty_bit) != 0;
            try std.testing.expectEqual(tb_empty, tc_empty);
            if (tc_empty) {
                continue;
            }
            try std.testing.expectApproxEqAbs(tb_node.xmin[ll], tc_xmin[ll], tol);
            try std.testing.expectApproxEqAbs(tb_node.xmax[ll], tc_xmax[ll], tol);
            try std.testing.expectApproxEqAbs(tb_node.ymin[ll], tc_ymin[ll], tol);
            try std.testing.expectApproxEqAbs(tb_node.ymax[ll], tc_ymax[ll], tol);
            try std.testing.expectApproxEqAbs(tb_node.zmin[ll], tc_zmin[ll], tol);
            try std.testing.expectApproxEqAbs(tb_node.zmax[ll], tc_zmax[ll], tol);

            const tc_is_leaf = (tc_ch & feebee.tinycurvebvh.leaf_bit) != 0;
            const tb_is_leaf = (tb_ch & tb_leaf_bit) != 0;
            try std.testing.expectEqual(tb_is_leaf, tc_is_leaf);

            if (tc_is_leaf) {
                const tc_l_blk = tc_ch & ~feebee.tinycurvebvh.leaf_bit;
                const tb_l_blk = tb_ch & tb_idx_mask;
                const tc_lf: *const feebee.tinycurvebvh.Tri4Leaf = @ptrCast(
                    @alignCast(&tc_blas.bvh4_flat[tc_l_blk]),
                );
                const tb_lf: *const TbTri4Leaf = @ptrCast(
                    @alignCast(&tb_raw[@as(usize, tb_l_blk) * 64]),
                );
                checked_leaves += 1;

                const tc_v0x: [4]F = tc_lf.v0x;
                const tc_v0y: [4]F = tc_lf.v0y;
                const tc_v0z: [4]F = tc_lf.v0z;
                const tc_e1x: [4]F = tc_lf.e1x;
                const tc_e1y: [4]F = tc_lf.e1y;
                const tc_e1z: [4]F = tc_lf.e1z;
                const tc_e2x: [4]F = tc_lf.e2x;
                const tc_e2y: [4]F = tc_lf.e2y;
                const tc_e2z: [4]F = tc_lf.e2z;
                for (0..4) |kk| {
                    const is_valid = (tc_lf.valid_mask & (@as(u32, 1) << @intCast(kk))) != 0;
                    if (is_valid) {
                        try std.testing.expectApproxEqAbs(tb_lf.v0x[kk], tc_v0x[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.v0y[kk], tc_v0y[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.v0z[kk], tc_v0z[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.e1x[kk], tc_e1x[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.e1y[kk], tc_e1y[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.e1z[kk], tc_e1z[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.e2x[kk], tc_e2x[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.e2y[kk], tc_e2y[kk], tol);
                        try std.testing.expectApproxEqAbs(tb_lf.e2z[kk], tc_e2z[kk], tol);
                        try std.testing.expectEqual(
                            @as(u32, @intCast(tb_lf.prim_idx[kk])),
                            tc_lf.elem_idx[kk],
                        );
                    } else {
                        const last_valid: usize = @intCast(@popCount(tc_lf.valid_mask) - 1);
                        try std.testing.expectEqual(@as(F, 0.0), tc_e1x[kk]);
                        try std.testing.expectEqual(@as(F, 0.0), tc_e2x[kk]);
                        try std.testing.expectEqual(
                            tb_lf.prim_idx[last_valid],
                            tb_lf.prim_idx[kk],
                        );
                    }
                }
            } else {
                stack[sp] = .{ .tc_blk = tc_ch, .tb_blk = tb_ch & tb_idx_mask };
                sp += 1;
            }
        }
    }
    try std.testing.expectEqual(tc_blas.bvh4_node_count, checked_nodes);
    try std.testing.expectEqual(tb_blas.node_count, checked_nodes + checked_leaves);
}
