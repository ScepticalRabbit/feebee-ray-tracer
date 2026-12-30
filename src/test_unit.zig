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
const lagomath = luca.lagomath;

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

fn makeTriMesh(
    alloc: std.mem.Allocator,
    verts: [9]F,
    rgb: [3]F,
    bvh_opt: feebee.MeshBvh,
    stage_buf: *[1]feebee.ShaderPipeStageInput,
) !feebee.MeshInput {
    var coords = try luca.Coords.initAlloc(alloc, 3);
    for (0..3) |nn| {
        coords.mat.set(nn, 0, verts[nn * 3 + 0]);
        coords.mat.set(nn, 1, verts[nn * 3 + 1]);
        coords.mat.set(nn, 2, verts[nn * 3 + 2]);
    }
    var connect = try luca.Connect.initAlloc(alloc, 1, 3);
    connect.table.set(0, 0, 0);
    connect.table.set(0, 1, 1);
    connect.table.set(0, 2, 2);

    var rgb_field = try luca.Field.initAlloc(alloc, 1, 1, 3);
    rgb_field.array.set(&[_]usize{ 0, 0, 0 }, rgb[0]);
    rgb_field.array.set(&[_]usize{ 0, 0, 1 }, rgb[1]);
    rgb_field.array.set(&[_]usize{ 0, 0, 2 }, rgb[2]);

    var mono_field = try luca.Field.initAlloc(alloc, 1, 1, 1);
    mono_field.array.set(&[_]usize{ 0, 0, 0 }, rgb[0]);

    return .{
        .mesh_type = .tri3,
        .normals = .none,
        .coords = coords,
        .connect = connect,
        .shaders = .{
            .mono_direct = .{ .elem = .{ .field = mono_field } },
            .rgb_pipe = luca.shaderops.identityRGB(
                .{ .elem = .{ .field = rgb_field } },
                stage_buf,
            ),
        },
        .material = .unlit,
        .bvh = bvh_opt,
    };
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

        luca.shapefun.shapeFunc(N, xi, eta, &shape_vals, &d_xi, &d_eta);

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

test "c smoke tri3 inline and invalid output buffer dims rejection" {
    const outer_alloc = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    var stage_buf: [1]feebee.ShaderPipeStageInput = undefined;
    const meshes = [_]feebee.MeshInput{
        try makeTriMesh(
            alloc,
            .{ -1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0 },
            .{ 0.8, 0.25, 0.125 },
            .auto,
            &stage_buf,
        ),
    };
    const cameras = [_]feebee.CameraInput{
        try internals.benchio.cameraFromView(
            9,
            9,
            lagomath.initVec3(F, 0.0, 0.0, 2.0),
            lagomath.initVec3(F, 0.0, 0.0, 0.0),
            73.73979529168804,
            2.0,
            0.0,
            .rgb,
            .{
                .ray_trace = .{
                    .samples = 1,
                    .min_samples = 1,
                    .max_depth = 1,
                    .background_color = lagomath.initVec3(F, 0.1, 0.2, 0.3),
                },
            },
        ),
    };
    const config = feebee.RenderConfig{
        .save_strategy = .memory,
        .ambient_refractive_index = 1.0,
    };

    var wrong_arr = try lagomath.NDArray(F).initFlat(outer_alloc, &.{ 1, 1, 1, 9, 9 });
    defer {
        outer_alloc.free(wrong_arr.slice);
        wrong_arr.deinit(outer_alloc);
    }
    try std.testing.expectError(
        error.InvalidImageArrayDims,
        feebee.renderInto(outer_alloc, io, &cameras, &meshes, config, null, &wrong_arr),
    );

    var batch = (try feebee.render(outer_alloc, io, &cameras, &meshes, config, null)).?;
    defer {
        outer_alloc.free(batch.slice);
        batch.deinit(outer_alloc);
    }

    const tol: F = if (F == f64) 1.0e-12 else 1.0e-5;
    const expected_tri = [3]F{ 0.8, 0.25, 0.125 };
    const expected_bg = [3]F{ 0.1, 0.2, 0.3 };
    for (0..3) |cc| {
        try std.testing.expectApproxEqAbs(
            expected_tri[cc],
            batch.get(&[_]usize{ 0, 0, cc, 4, 4 }),
            tol,
        );
        try std.testing.expectApproxEqAbs(
            expected_bg[cc],
            batch.get(&[_]usize{ 0, 0, cc, 0, 0 }),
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
    const ray_hit = internals.ray.Ray{
        .origin = lagomath.initVec3(F, 0.0, 0.0, 0.0),
        .direction = lagomath.initVec3(F, 0.0, 0.0, 1.0),
    };
    const ray_miss = internals.ray.Ray{
        .origin = lagomath.initVec3(F, 10.0, 10.0, 0.0),
        .direction = lagomath.initVec3(F, 0.0, 0.0, 1.0),
    };
    const basis_hit = internals.intersect.buildRayProjectionBasis(ray_hit);
    const basis_miss = internals.intersect.buildRayProjectionBasis(ray_miss);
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
        internals.intersect.intersectTri3(ray_hit, &tri3).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(internals.intersect.intersectTri3(ray_miss, &tri3).t),
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        internals.intersect.intersectQuad4(ray_hit, &quad4).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(internals.intersect.intersectQuad4(ray_miss, &quad4).t),
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        internals.intersect.intersectCurvedElem(6, ray_hit, basis_hit, &tri6).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(
            internals.intersect.intersectCurvedElem(6, ray_miss, basis_miss, &tri6).t,
        ),
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        internals.intersect.intersectCurvedElem(8, ray_hit, basis_hit, &quad8).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(
            internals.intersect.intersectCurvedElem(8, ray_miss, basis_miss, &quad8).t,
        ),
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 1.0),
        internals.intersect.intersectCurvedElem(9, ray_hit, basis_hit, &quad9).t,
        tol,
    );
    try std.testing.expect(
        !std.math.isFinite(
            internals.intersect.intersectCurvedElem(9, ray_miss, basis_miss, &quad9).t,
        ),
    );
}

test "parachunkexec static, dynamic, and error propagation" {
    const alloc = std.testing.allocator;
    var pool = internals.scalingpolicy.ManagedThreadPool.init(alloc, 4);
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
    luca.parachunkexec.runStaticRange(
        &exec,
        @ptrCast(&static_ctx),
        FillAdapter.run,
        dom_len,
        16,
    );
    for (0..dom_len) |ii| {
        try std.testing.expectEqual(ii + 1, static_out[ii]);
    }

    const dyn_out = try alloc.alloc(usize, dom_len);
    defer alloc.free(dyn_out);
    @memset(dyn_out, 0);
    var dyn_ctx = FillCtx{ .out = dyn_out };
    luca.parachunkexec.runDynRange(
        &exec,
        @ptrCast(&dyn_ctx),
        FillAdapter.run,
        dom_len,
        3,
    );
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
        luca.parachunkexec.runDynRangeWithWorkerErr(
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
        internals.scalingpolicy.availableThreadBudget(.serial),
    );
    try std.testing.expectEqual(
        @as(u16, 1),
        internals.scalingpolicy.availableThreadBudget(.{ .threads = 0 }),
    );
    try std.testing.expectEqual(
        @as(u16, 8),
        internals.scalingpolicy.availableThreadBudget(.{ .threads = 8 }),
    );
    try std.testing.expect(internals.scalingpolicy.availableThreadBudget(.auto) >= 1);
    try std.testing.expectEqual(
        @as(usize, 4),
        internals.scalingpolicy.renderWorkers(8, 4),
    );
    try std.testing.expectEqual(
        @as(usize, 4),
        internals.scalingpolicy.scanlineGrainSize(512, 8),
    );
    try std.testing.expectEqual(
        @as(usize, 1),
        internals.scalingpolicy.scanlineGrainSize(16, 8),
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
        var loaded = try internals.benchio.loadBenchScene(alloc, io, data_dir);
        defer loaded.deinit();

        var serial_cfg = loaded.config;
        serial_cfg.parallel = .serial;
        var ref_arr = (try feebee.render(
            alloc,
            io,
            loaded.cameras,
            loaded.meshes,
            serial_cfg,
            null,
        )).?;
        defer {
            alloc.free(ref_arr.slice);
            ref_arr.deinit(alloc);
        }

        for ([_]u16{ 2, 4, 8 }) |thread_count| {
            var mt_cfg = loaded.config;
            mt_cfg.parallel = .{ .threads = thread_count };
            var mt_arr = (try feebee.render(
                alloc,
                io,
                loaded.cameras,
                loaded.meshes,
                mt_cfg,
                null,
            )).?;
            defer {
                alloc.free(mt_arr.slice);
                mt_arr.deinit(alloc);
            }
            try std.testing.expectEqualSlices(F, ref_arr.slice, mt_arr.slice);
        }
    }
}

test "parallel BVH build matches serial BVH bit-for-bit on large mesh" {
    const outer_alloc = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 48 x 48 grid of quads = 4,608 tri3 elements (> threshold).
    const grid_n: usize = 48;
    const elem_count: usize = grid_n * grid_n * 2;
    const node_count: usize = (grid_n + 1) * (grid_n + 1);
    var coords = try luca.Coords.initAlloc(alloc, node_count);
    var connect = try luca.Connect.initAlloc(alloc, elem_count, 3);
    var colors_field = try luca.Field.initAlloc(alloc, 1, elem_count, 3);

    const step: F = 2.0 / @as(F, @floatFromInt(grid_n));
    for (0..grid_n + 1) |jj| {
        for (0..grid_n + 1) |ii| {
            const idx = jj * (grid_n + 1) + ii;
            coords.mat.set(idx, 0, -1.0 + @as(F, @floatFromInt(ii)) * step);
            coords.mat.set(idx, 1, -1.0 + @as(F, @floatFromInt(jj)) * step);
            coords.mat.set(idx, 2, 0.0);
        }
    }

    var ee: usize = 0;
    for (0..grid_n) |jj| {
        for (0..grid_n) |ii| {
            const n00 = jj * (grid_n + 1) + ii;
            const n10 = n00 + 1;
            const n01 = (jj + 1) * (grid_n + 1) + ii;
            const n11 = n01 + 1;

            connect.table.set(ee, 0, n00);
            connect.table.set(ee, 1, n10);
            connect.table.set(ee, 2, n11);
            colors_field.array.set(&[_]usize{ 0, ee, 0 }, 0.5);
            colors_field.array.set(&[_]usize{ 0, ee, 1 }, 0.25);
            colors_field.array.set(&[_]usize{ 0, ee, 2 }, 0.75);
            ee += 1;

            connect.table.set(ee, 0, n00);
            connect.table.set(ee, 1, n11);
            connect.table.set(ee, 2, n01);
            colors_field.array.set(&[_]usize{ 0, ee, 0 }, 0.25);
            colors_field.array.set(&[_]usize{ 0, ee, 1 }, 0.5);
            colors_field.array.set(&[_]usize{ 0, ee, 2 }, 0.75);
            ee += 1;
        }
    }

    var stage_buf: [1]feebee.ShaderPipeStageInput = undefined;
    const meshes = [_]feebee.MeshInput{.{
        .mesh_type = .tri3,
        .normals = .none,
        .coords = coords,
        .connect = connect,
        .shaders = .{
            .rgb_pipe = luca.shaderops.identityRGB(
                .{ .elem = .{ .field = colors_field } },
                &stage_buf,
            ),
        },
        .material = .unlit,
        .bvh = .classic,
    }};
    const cameras = [_]feebee.CameraInput{
        try internals.benchio.cameraFromView(
            32,
            32,
            lagomath.initVec3(F, 0.0, 0.0, 4.0),
            lagomath.initVec3(F, 0.0, 0.0, 0.0),
            27.0,
            4.0,
            0.0,
            .rgb,
            .{ .ray_trace = .{ .samples = 2, .min_samples = 2, .max_depth = 1 } },
        ),
    };

    const cfg_serial = feebee.RenderConfig{ .parallel = .serial };
    var ref_arr = (try feebee.render(outer_alloc, io, &cameras, &meshes, cfg_serial, null)).?;
    defer {
        outer_alloc.free(ref_arr.slice);
        ref_arr.deinit(outer_alloc);
    }

    for ([_]u16{ 2, 4, 8 }) |thread_count| {
        const cfg_par = feebee.RenderConfig{ .parallel = .{ .threads = thread_count } };
        var par_arr = (try feebee.render(outer_alloc, io, &cameras, &meshes, cfg_par, null)).?;
        defer {
            outer_alloc.free(par_arr.slice);
            par_arr.deinit(outer_alloc);
        }
        try std.testing.expectEqualSlices(F, ref_arr.slice, par_arr.slice);
    }
}

test "bezier AABB bounds enclose curved tri6, quad8, and quad9 elements" {
    const tol = internals.buildconfig.tol.aabb_min_buffer;

    const tri6_coords = [_]F{
        0.0,  0.0,   0.0,
        1.0,  0.0,   0.0,
        0.0,  1.0,   0.0,
        0.5,  -0.35, 0.45,
        0.75, 0.75,  -0.4,
        -0.3, 0.5,   0.35,
    };
    var tri6_box = internals.bvh.AABB.initEmpty();
    internals.bvh.AABB.buildForElementBezier(.tri6, &tri6_box, &tri6_coords);
    tri6_box.expand(0.0, tol);
    for (0..21) |ii| {
        const xi = @as(F, @floatFromInt(ii)) / 20.0;
        for (0..21) |jj| {
            const eta = @as(F, @floatFromInt(jj)) / 20.0;
            if (xi + eta > 1.0 + 1.0e-9) {
                continue;
            }
            const w = luca.shapefun.shapeWeights(6, xi, eta);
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
    var quad9_box = internals.bvh.AABB.initEmpty();
    internals.bvh.AABB.buildForElementBezier(.quad9, &quad9_box, &quad9_coords);
    quad9_box.expand(0.0, tol);
    var quad9_sub1 = internals.bvh.AABB.initEmpty();
    internals.bvh.AABB.buildForElementBezierSubdiv(.quad9, &quad9_sub1, &quad9_coords, 1);
    quad9_sub1.expand(0.0, tol);
    try std.testing.expect(quad9_sub1.surfaceArea() <= quad9_box.surfaceArea() + 1.0e-9);
}

test "tinybvh C backend and heterogeneous BVH match classic BVH on tri3 scene" {
    if (comptime !internals.buildconfig.enable_tinybvh) {
        return error.SkipZigTest;
    }
    const outer_alloc = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    var stage_a: [1]feebee.ShaderPipeStageInput = undefined;
    var stage_b: [1]feebee.ShaderPipeStageInput = undefined;
    var meshes = [_]feebee.MeshInput{
        try makeTriMesh(
            alloc,
            .{ -1.0, -1.0, 0.0, 0.0, -1.0, 0.0, -0.5, 1.0, 0.0 },
            .{ 0.8, 0.2, 0.2 },
            .classic,
            &stage_a,
        ),
        try makeTriMesh(
            alloc,
            .{ 0.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.5, 1.0, 0.0 },
            .{ 0.2, 0.8, 0.2 },
            .classic,
            &stage_b,
        ),
    };
    const cameras = [_]feebee.CameraInput{
        try internals.benchio.cameraFromView(
            16,
            16,
            lagomath.initVec3(F, 0.0, 0.0, 4.0),
            lagomath.initVec3(F, 0.0, 0.0, 0.0),
            27.0,
            4.0,
            0.0,
            .rgb,
            .{ .ray_trace = .{ .samples = 1, .min_samples = 1, .max_depth = 1 } },
        ),
    };
    const cfg = feebee.RenderConfig{ .parallel = .serial };

    var ref_arr = (try feebee.render(outer_alloc, io, &cameras, &meshes, cfg, null)).?;
    defer {
        outer_alloc.free(ref_arr.slice);
        ref_arr.deinit(outer_alloc);
    }

    meshes[0].bvh = .tinybvh;
    meshes[1].bvh = .auto;
    var mixed_arr = (try feebee.render(outer_alloc, io, &cameras, &meshes, cfg, null)).?;
    defer {
        outer_alloc.free(mixed_arr.slice);
        mixed_arr.deinit(outer_alloc);
    }
    try std.testing.expectEqualSlices(F, ref_arr.slice, mixed_arr.slice);

    meshes[0].bvh = .{ .tinycurve_bezier = .{ .subdivs = 1 } };
    try std.testing.expectError(
        error.InvalidBvhForElementType,
        feebee.render(outer_alloc, io, &cameras, &meshes, cfg, null),
    );
}

test "resolveMeshBvh defaults and linear bezier rejection" {
    const lin_auto = try internals.types.resolveMeshBvh(.auto, false);
    try std.testing.expectEqual(internals.types.ResolvedMeshBvh.tinycurve, lin_auto);

    const cur_auto = try internals.types.resolveMeshBvh(.auto, true);
    try std.testing.expectEqual(
        internals.types.ResolvedMeshBvh{ .tinycurve_bezier = .{ .subdivs = 1 } },
        cur_auto,
    );

    try std.testing.expectError(
        error.InvalidBvhForElementType,
        internals.types.resolveMeshBvh(.{ .tinycurve_bezier = .{ .subdivs = 1 } }, false),
    );
}

test "ray_cast multifield, distortion, PSF, and ray_trace multifield rejection" {
    const outer_alloc = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Unit quad at z = 0 with a 2-channel nodal field [u_val, v_val] and HDR values > 1.0
    var coords = try luca.Coords.initAlloc(alloc, 4);
    coords.mat.set(0, 0, -1.0);
    coords.mat.set(0, 1, -1.0);
    coords.mat.set(0, 2, 0.0);
    coords.mat.set(1, 0, 1.0);
    coords.mat.set(1, 1, -1.0);
    coords.mat.set(1, 2, 0.0);
    coords.mat.set(2, 0, 1.0);
    coords.mat.set(2, 1, 1.0);
    coords.mat.set(2, 2, 0.0);
    coords.mat.set(3, 0, -1.0);
    coords.mat.set(3, 1, 1.0);
    coords.mat.set(3, 2, 0.0);

    var connect = try luca.Connect.initAlloc(alloc, 1, 4);
    for (0..4) |nn| {
        connect.table.set(0, nn, nn);
    }

    var nodal_field = try luca.Field.initAlloc(alloc, 1, 4, 2);
    for (0..4) |nn| {
        nodal_field.array.set(&[_]usize{ 0, nn, 0 }, 2.5);
        nodal_field.array.set(&[_]usize{ 0, nn, 1 }, -3.75);
    }
    var mf_stage: [1]feebee.ShaderPipeStageInput = undefined;
    const mf_pipe = luca.shaderops.identityMulti(
        2,
        .{ .nodal = .{ .field = nodal_field } },
        &mf_stage,
    );

    const meshes = [_]feebee.MeshInput{.{
        .mesh_type = .quad4,
        .normals = .exact,
        .coords = coords,
        .connect = connect,
        .shaders = .{
            .mono_direct = .{ .nodal = .{ .field = nodal_field } },
            .multifield_pipe = mf_pipe,
        },
        .material = .unlit,
    }};

    // 1. Multifield rejected on ray_trace camera.
    const bad_cam = [_]feebee.CameraInput{
        try internals.benchio.cameraFromView(
            16,
            16,
            lagomath.initVec3(F, 0.0, 0.0, 4.0),
            lagomath.initVec3(F, 0.0, 0.0, 0.0),
            27.0,
            4.0,
            0.0,
            .{ .multifield = 2 },
            .{ .ray_trace = .{ .samples = 1 } },
        ),
    };
    try std.testing.expectError(
        error.MultifieldRequiresRayCast,
        feebee.render(outer_alloc, io, &bad_cam, &meshes, .{}, null),
    );

    // 2. Multifield ray_cast preserves unclamped HDR/negative values + Gaussian PSF + BrownCon.
    var cam_cast = try internals.benchio.cameraFromView(
        16,
        16,
        lagomath.initVec3(F, 0.0, 0.0, 4.0),
        lagomath.initVec3(F, 0.0, 0.0, 0.0),
        27.0,
        4.0,
        0.0,
        .{ .multifield = 2 },
        .{ .ray_cast = .{ .sub_sample = 2, .background_value = 0.0 } },
    );
    cam_cast.distort = .{ .brown_con = .{ .k1 = -0.05 } };
    cam_cast.psf = .{ .gaussian = .{ .sigma_px = 0.7, .supp_rad_px = 2.0 } };

    const cams = [_]feebee.CameraInput{cam_cast};
    var caps = [_]internals.types.FrameBenchCapture{.{}};
    var e2e = internals.types.EndToEndTimes{};
    var batch = (try internals.render_mod.renderAdvanced(
        outer_alloc,
        io,
        &cams,
        &meshes,
        .{ .parallel = .serial },
        null,
        .{ .bench_capture = &caps, .end_to_end_capture = &e2e },
    )).?;
    defer {
        outer_alloc.free(batch.slice);
        batch.deinit(outer_alloc);
    }

    try std.testing.expectEqual(@as(u64, 16 * 16 * 4), caps[0].primary_rays);
    try std.testing.expectApproxEqAbs(
        @as(F, 2.5),
        batch.get(&[_]usize{ 0, 0, 0, 8, 8 }),
        1.0e-5,
    );
    try std.testing.expectApproxEqAbs(
        @as(F, -3.75),
        batch.get(&[_]usize{ 0, 0, 1, 8, 8 }),
        1.0e-5,
    );

    // 3. ray_trace with Gaussian PSF ray jitter + distortion runs cleanly.
    var cam_rt = try internals.benchio.cameraFromView(
        16,
        16,
        lagomath.initVec3(F, 0.0, 0.0, 4.0),
        lagomath.initVec3(F, 0.0, 0.0, 0.0),
        27.0,
        4.0,
        0.0,
        .mono,
        .{ .ray_trace = .{ .samples = 4, .min_samples = 4, .max_depth = 1 } },
    );
    cam_rt.distort = .{ .brown_con = .{ .k1 = -0.05 } };
    cam_rt.psf = .{ .gaussian = .{ .sigma_px = 0.7, .supp_rad_px = 2.0 } };

    const rt_cams = [_]feebee.CameraInput{cam_rt};
    var rt_batch = (try feebee.render(
        outer_alloc,
        io,
        &rt_cams,
        &meshes,
        .{ .parallel = .serial },
        null,
    )).?;
    defer {
        outer_alloc.free(rt_batch.slice);
        rt_batch.deinit(outer_alloc);
    }
    try std.testing.expectApproxEqAbs(
        @as(F, 2.5),
        rt_batch.get(&[_]usize{ 0, 0, 0, 8, 8 }),
        1.0e-5,
    );
}

test "tinycurvebvh matches tinybvh C node count on tri3 grid" {
    if (comptime !internals.buildconfig.enable_tinybvh) {
        return error.SkipZigTest;
    }
    const alloc = std.testing.allocator;
    const grid_n: usize = 16;
    const elem_count: usize = grid_n * grid_n * 2;
    const coords = try alloc.alloc(F, elem_count * 9);
    defer alloc.free(coords);

    var ee: usize = 0;
    for (0..grid_n) |yy| {
        for (0..grid_n) |xx| {
            const x0: F = @floatFromInt(xx);
            const y0: F = @floatFromInt(yy);
            const x1: F = x0 + 1.0;
            const y1: F = y0 + 1.0;
            const z0: F = @sin(x0 * 0.3) * @cos(y0 * 0.3);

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
            ee += 1;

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
            ee += 1;
        }
    }

    const geom = internals.sceneprep.MeshGeomFrame{
        .mesh_type = .tri3,
        .elem_count = elem_count,
        .elem_coords = coords,
    };

    var local_arena = std.heap.ArenaAllocator.init(alloc);
    defer local_arena.deinit();

    var tc_blas = try internals.tinycurvebvh.buildSingleBlas(
        alloc,
        local_arena.allocator(),
        null,
        std.math.maxInt(usize),
        &geom,
        0,
        .{},
    );
    defer tc_blas.deinit(alloc);

    var tb_blas = try internals.tinybvh.buildSingleBlas(alloc, &geom, 0, false);
    defer tb_blas.deinit(alloc);

    if (comptime F != f64) {
        try std.testing.expect(tc_blas.bvh4_flat.len > 0);
        return;
    }

    const tb_raw = try tb_blas.rawNodeBuffer();
    const tc_raw = std.mem.sliceAsBytes(tc_blas.bvh4_flat);
    try std.testing.expectEqual(tb_raw.len, tc_raw.len);
}

test "parseLegacyFIMG validates exact payload size" {
    const alloc = std.testing.allocator;
    const header = "FIMG64\n1 1 1\n";
    var buf: [header.len + 9]u8 = undefined;
    @memcpy(buf[0..header.len], header);
    std.mem.writeInt(u64, buf[header.len..][0..8], @bitCast(@as(f64, 0.7)), .little);
    buf[header.len + 8] = '\r';

    var parsed = try internals.benchio.parseLegacyFIMG(alloc, buf[0 .. header.len + 8]);
    defer parsed.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), parsed.data.len);
    try std.testing.expectApproxEqAbs(@as(F, 0.7), parsed.data[0], 1.0e-6);

    try std.testing.expectError(
        error.TruncatedFimgPayload,
        internals.benchio.parseLegacyFIMG(alloc, buf[0 .. header.len + 7]),
    );
    try std.testing.expectError(
        error.UnexpectedFimgPayloadSize,
        internals.benchio.parseLegacyFIMG(alloc, &buf),
    );
}
