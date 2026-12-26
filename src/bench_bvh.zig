// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Riley-style large-mesh geometry benchmark for BVH build & traversal stress testing.
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const internals = @import("feebee_internal");
const luca = @import("luca");
const feebee = @import("feebee");
const F = feebee.F;
const Timestamp = std.Io.Clock.Timestamp;

const plate_width: F = 16.0;
const plate_height: F = 10.0;

const ElemSpec = struct {
    name: []const u8,
    elem_type: feebee.MeshType,
};

const all_elem_specs = [_]ElemSpec{
    .{ .name = "tri3", .elem_type = .tri3 },
    .{ .name = "quad4", .elem_type = .quad4 },
    .{ .name = "tri6", .elem_type = .tri6 },
    .{ .name = "quad8", .elem_type = .quad8 },
    .{ .name = "quad9", .elem_type = .quad9 },
};

const BenchRayMode = enum { ray_trace, ray_cast };

const BenchArgs = struct {
    suffix: []const u8 = "geom_1e5",
    width: u32 = 512,
    height: u32 = 320,
    samples: usize = 4,
    repeats: usize = 20,
    warmups: usize = 1,
    threads: u16 = 1,
    json_out: bool = false,
    crossover: bool = false,
    elem_filter: ?[]const u8 = null,
    save_dir: ?[]const u8 = null,
    ray_mode: BenchRayMode = .ray_trace,
    subpx_n: u32 = 1,
    bvh_backend: []const u8 = "auto",
    aabb_strat: feebee.HighOrdAabbStrat = .expand,
    bezier_subdivs: u8 = 1,
};

fn resolveBenchMeshBvh(
    bench_args: BenchArgs,
    elem_type: feebee.MeshType,
) !feebee.MeshBvh {
    if (std.mem.eql(u8, bench_args.bvh_backend, "auto")) {
        return .auto;
    }
    if (std.mem.eql(u8, bench_args.bvh_backend, "classic")) {
        return .classic;
    }
    if (std.mem.eql(u8, bench_args.bvh_backend, "tinybvh")) {
        return .tinybvh;
    }
    if (std.mem.eql(u8, bench_args.bvh_backend, "tinycurve")) {
        if (bench_args.aabb_strat == .bezier and elem_type.isCurved()) {
            return .{ .tinycurve_bezier = .{ .subdivs = bench_args.bezier_subdivs } };
        }
        return .tinycurve;
    }
    return error.InvalidBvhBackend;
}

fn durationSeconds(start: Timestamp, end: Timestamp) f64 {
    const dur = start.durationTo(end);
    const ns: f64 = @floatFromInt(dur.raw.nanoseconds);
    return ns * 1.0e-9;
}

fn medianF64(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    const mid = vals.len / 2;
    if ((vals.len % 2) == 1) {
        return vals[mid];
    }
    return 0.5 * (vals[mid - 1] + vals[mid]);
}

fn parseBenchArgs(
    outer_alloc: std.mem.Allocator,
    raw_args: std.process.Args,
) !BenchArgs {
    var iter = try std.process.Args.Iterator.initAllocator(raw_args, outer_alloc);
    defer iter.deinit();
    _ = iter.next();

    var out = BenchArgs{};
    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--suffix")) {
            out.suffix = iter.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--width")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.width = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--height")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.height = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--spp")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.samples = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--runs")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.repeats = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--warmups")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.warmups = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.threads = try std.fmt.parseInt(u16, val, 10);
        } else if (std.mem.eql(u8, arg, "--json")) {
            out.json_out = true;
        } else if (std.mem.eql(u8, arg, "--crossover")) {
            out.crossover = true;
        } else if (std.mem.eql(u8, arg, "--elem")) {
            out.elem_filter = iter.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--bvh-backend")) {
            const val = iter.next() orelse return error.MissingArgValue;
            if (std.mem.eql(u8, val, "auto") or
                std.mem.eql(u8, val, "classic") or
                std.mem.eql(u8, val, "tinycurve") or
                std.mem.eql(u8, val, "tinybvh"))
            {
                out.bvh_backend = val;
            } else {
                return error.InvalidBvhBackend;
            }
        } else if (std.mem.eql(u8, arg, "--aabb-strat")) {
            const val = iter.next() orelse return error.MissingArgValue;
            if (std.mem.eql(u8, val, "expand")) {
                out.aabb_strat = .expand;
            } else if (std.mem.eql(u8, val, "bezier")) {
                out.aabb_strat = .bezier;
            } else {
                return error.InvalidAabbStrat;
            }
        } else if (std.mem.eql(u8, arg, "--bezier-subdivs")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.bezier_subdivs = try std.fmt.parseInt(u8, val, 10);
        } else if (std.mem.eql(u8, arg, "--save-dir")) {
            out.save_dir = iter.next() orelse return error.MissingArgValue;
        } else if (std.mem.eql(u8, arg, "--ray-mode")) {
            const val = iter.next() orelse return error.MissingArgValue;
            if (std.mem.eql(u8, val, "ray_trace")) {
                out.ray_mode = .ray_trace;
            } else if (std.mem.eql(u8, val, "ray_cast")) {
                out.ray_mode = .ray_cast;
            } else {
                return error.InvalidRayMode;
            }
        } else if (std.mem.eql(u8, arg, "--subpx")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.subpx_n = try std.fmt.parseInt(u32, val, 10);
        }
    }
    return out;
}

fn buildPlateCamera(bench_args: BenchArgs) !feebee.CameraInput {
    const mode: feebee.CameraMode = switch (bench_args.ray_mode) {
        .ray_cast => .{ .ray_cast = .{ .sub_sample = bench_args.subpx_n } },
        .ray_trace => .{
            .ray_trace = .{
                .samples = bench_args.samples,
                .min_samples = bench_args.samples,
                .max_depth = 1,
            },
        },
    };
    const px_dx = plate_width / @as(F, @floatFromInt(bench_args.width));
    const px_dy = plate_height / @as(F, @floatFromInt(bench_args.height));
    return .{
        .pixels_num = .{ bench_args.width, bench_args.height },
        .pixels_size = .{ px_dx, px_dy },
        .pos_world = luca.lagomath.initVec3(F, plate_width * 0.5, plate_height * 0.5, 20.0),
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .roi_cent_world = luca.lagomath.initVec3(
            F,
            plate_width * 0.5,
            plate_height * 0.5,
            0.0,
        ),
        .focal_length = 20.0,
        .render_format = .mono,
        .mode = mode,
    };
}

fn buildSphereCamera(bench_args: BenchArgs) !feebee.CameraInput {
    const mode: feebee.CameraMode = switch (bench_args.ray_mode) {
        .ray_cast => .{ .ray_cast = .{ .sub_sample = bench_args.subpx_n } },
        .ray_trace => .{
            .ray_trace = .{
                .samples = bench_args.samples,
                .min_samples = bench_args.samples,
                .max_depth = 1,
            },
        },
    };
    return internals.benchio.cameraFromView(
        bench_args.width,
        bench_args.height,
        luca.lagomath.initVec3(F, 0.0, 0.0, 0.0),
        luca.lagomath.initVec3(F, 0.0, 0.0, 5.0),
        30.0,
        0.0,
        0.0,
        .mono,
        mode,
    );
}

fn runGeomCase(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    spec: ElemSpec,
    bench_args: BenchArgs,
) !void {
    var coords_path_buf: [256]u8 = undefined;
    const coords_path = try std.fmt.bufPrint(
        &coords_path_buf,
        "data/bench/{s}_{s}/coords.csv",
        .{ spec.name, bench_args.suffix },
    );
    var connect_path_buf: [256]u8 = undefined;
    const connect_path = try std.fmt.bufPrint(
        &connect_path_buf,
        "data/bench/{s}_{s}/connect.csv",
        .{ spec.name, bench_args.suffix },
    );

    var sim = try luca.meshio.loadSimData(
        outer_alloc,
        io,
        coords_path,
        connect_path,
        null,
        null,
    );
    defer sim.deinit(outer_alloc);

    const elem_count = sim.connect.getElemsNum();
    const nodes_per_elem = spec.elem_type.getNodesNum();
    std.debug.assert(sim.connect.getNodesPerElem() == nodes_per_elem);

    var elem_field = try luca.Field.initAlloc(outer_alloc, 1, elem_count, 1);
    defer elem_field.deinit(outer_alloc);

    const is_sphere = std.mem.startsWith(u8, bench_args.suffix, "sphere");
    for (0..elem_count) |ee| {
        const elem_nodes = sim.connect.getElem(ee);
        var cx: F = 0.0;
        var cy: F = 0.0;
        for (0..nodes_per_elem) |nn| {
            cx += sim.coords.x(elem_nodes[nn]);
            cy += sim.coords.y(elem_nodes[nn]);
        }
        const inv_n: F = 1.0 / @as(F, @floatFromInt(nodes_per_elem));
        const val: F = if (is_sphere)
            0.5 + 0.5 * @sin(cx * inv_n * 3.0) * @cos(cy * inv_n * 3.0)
        else
            0.5 * (cx * inv_n / plate_width + cy * inv_n / plate_height);
        elem_field.array.set(&[_]usize{ 0, ee, 0 }, val);
    }

    const meshes = [_]feebee.MeshInput{.{
        .mesh_type = spec.elem_type,
        .normal_type = .none,
        .coords = sim.coords,
        .connect = sim.connect,
        .shaders = .{
            .mono_direct = .{ .elem = .{ .field = elem_field } },
        },
        .material = .unlit,
        .bvh = try resolveBenchMeshBvh(bench_args, spec.elem_type),
    }};

    var camera = if (is_sphere)
        try buildSphereCamera(bench_args)
    else
        try buildPlateCamera(bench_args);
    camera.output_files = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .{ .fixed = .{ 0.0, 1.0 } } },
    };
    const cameras = [_]feebee.CameraInput{camera};

    const workers = internals.scalingpolicy.availableThreadBudget(.{
        .threads = bench_args.threads,
    });
    const config = feebee.RenderConfig{
        .save_strategy = .memory,
        .parallel = .{ .threads = bench_args.threads },
    };

    const dims = try feebee.calcAllFramesImageDims(&cameras, &meshes, config);
    var batch = try luca.imageops.initImageBatchArray(outer_alloc, dims);
    defer {
        outer_alloc.free(batch.slice);
        batch.deinit(outer_alloc);
    }

    for (0..bench_args.warmups) |_| {
        try feebee.renderInto(outer_alloc, io, &cameras, &meshes, config, null, &batch);
    }

    const bvh_times = try outer_alloc.alloc(f64, bench_args.repeats);
    defer outer_alloc.free(bvh_times);
    const rend_times = try outer_alloc.alloc(f64, bench_args.repeats);
    defer outer_alloc.free(rend_times);
    const total_times = try outer_alloc.alloc(f64, bench_args.repeats);
    defer outer_alloc.free(total_times);

    var bvh_nodes: usize = 0;
    var total_rays_u64: u64 = 0;
    var caps = [_]internals.types.FrameBenchCapture{.{}};
    for (0..bench_args.repeats) |rr| {
        var e2e = internals.types.EndToEndTimes{};
        try internals.render_mod.renderAdvancedInto(
            outer_alloc,
            io,
            &cameras,
            &meshes,
            config,
            null,
            &batch,
            .{ .bench_capture = &caps, .end_to_end_capture = &e2e },
        );
        const bvh_sec = @as(f64, @floatFromInt(e2e.bvh_build_ns)) * 1.0e-9;
        const rend_sec = @as(f64, @floatFromInt(e2e.render_ns)) * 1.0e-9;
        bvh_times[rr] = bvh_sec;
        rend_times[rr] = rend_sec;
        total_times[rr] = bvh_sec + rend_sec;
        bvh_nodes = caps[0].bvh_nodes;
        total_rays_u64 = caps[0].primary_rays;
    }

    var sum_px: f64 = 0.0;
    for (batch.slice) |val| {
        sum_px += @as(f64, @floatCast(val));
    }
    const mean_px = sum_px / @as(f64, @floatFromInt(batch.slice.len));

    if (bench_args.save_dir) |save_dir_path| {
        var save_cfg = config;
        save_cfg.save_strategy = .disk;
        var name_buf: [128]u8 = undefined;
        save_cfg.output_name_format = try std.fmt.bufPrint(
            &name_buf,
            "{s}_{s}",
            .{ spec.name, bench_args.suffix },
        );
        _ = try feebee.render(outer_alloc, io, &cameras, &meshes, save_cfg, save_dir_path);
    }

    const med_bvh_s = medianF64(bvh_times);
    const med_bvh_ms = med_bvh_s * 1000.0;
    const med_rend = medianF64(rend_times);
    const min_rend = rend_times[0];
    const max_rend = rend_times[bench_args.repeats - 1];
    const med_total = medianF64(total_times);
    const min_total = total_times[0];
    const max_total = total_times[bench_args.repeats - 1];
    const total_rays: f64 = @floatFromInt(total_rays_u64);
    const m_rays_per_sec = (total_rays / med_rend) / 1.0e6;

    if (bench_args.json_out) {
        var stdout_buf: [4096]u8 = undefined;
        var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buf);
        const out = &stdout_writer.interface;
        try out.print(
            "{{\"elem\":\"{s}\",\"suffix\":\"{s}\",\"threads\":{d}," ++
                "\"elements\":{d},\"bvh_nodes\":{d},\"width\":{d},\"height\":{d}," ++
                "\"samples\":{d},\"repeats\":{d}," ++
                "\"median_bvh_s\":{d:.9},\"median_render_s\":{d:.9}," ++
                "\"min_render_s\":{d:.9},\"max_render_s\":{d:.9}," ++
                "\"median_total_s\":{d:.9},\"min_total_s\":{d:.9}," ++
                "\"max_total_s\":{d:.9},\"m_rays_per_s_render\":{d:.4}," ++
                "\"image_mean\":{d:.12}}}\n",
            .{
                spec.name,
                bench_args.suffix,
                workers,
                elem_count,
                bvh_nodes,
                bench_args.width,
                bench_args.height,
                bench_args.samples,
                bench_args.repeats,
                med_bvh_s,
                med_rend,
                min_rend,
                max_rend,
                med_total,
                min_total,
                max_total,
                m_rays_per_sec,
                mean_px,
            },
        );
        try stdout_writer.flush();
    } else {
        std.debug.print(
            "{s:<6} | {d:>7} | {d:>7} | {d:>8.2} | {d:>8.4} | {d:>8.4} | " ++
                "{d:>6.2} | {d:.6}\n",
            .{
                spec.name,
                elem_count,
                bvh_nodes,
                med_bvh_ms,
                med_rend,
                med_total,
                m_rays_per_sec,
                mean_px,
            },
        );
    }
}

fn runBvhCrossover(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    threads: u16,
    repeats: usize,
) !void {
    const workers = internals.scalingpolicy.availableThreadBudget(.{
        .threads = threads,
    });
    var pool = internals.scalingpolicy.ManagedThreadPool.init(outer_alloc, workers);
    defer pool.deinit();
    var exec = pool.executor();

    const grid_dims = [_]usize{ 12, 16, 23, 32, 46, 64, 91, 128, 224 };
    std.debug.print(
        "BVH Crossover Sweep (tri3, 1T serial vs {d}T parallel, {d} runs)\n",
        .{ workers, repeats },
    );
    std.debug.print("  Elems | Serial(ms) | Para(ms) | Speedup\n", .{});
    std.debug.print("-----------------------------------------\n", .{});

    const serial_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(serial_times);
    const para_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(para_times);

    for (grid_dims) |grid_n| {
        const elem_count = grid_n * grid_n * 2;
        const node_count = (grid_n + 1) * (grid_n + 1);
        var coords = try luca.Coords.initAlloc(outer_alloc, node_count);
        defer coords.deinit(outer_alloc);
        var connect = try luca.Connect.initAlloc(outer_alloc, elem_count, 3);
        defer connect.deinit(outer_alloc);

        const step_x: F = plate_width / @as(F, @floatFromInt(grid_n));
        const step_y: F = plate_height / @as(F, @floatFromInt(grid_n));
        for (0..grid_n + 1) |jj| {
            for (0..grid_n + 1) |ii| {
                const idx = jj * (grid_n + 1) + ii;
                coords.mat.set(idx, 0, @as(F, @floatFromInt(ii)) * step_x);
                coords.mat.set(idx, 1, @as(F, @floatFromInt(jj)) * step_y);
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
                ee += 1;
                connect.table.set(ee, 0, n00);
                connect.table.set(ee, 1, n11);
                connect.table.set(ee, 2, n01);
                ee += 1;
            }
        }

        const static_meshes = [_]internals.sceneprep.MeshStatic{.{
            .mesh_type = .tri3,
            .normal_type = .none,
            .material = .unlit,
            .bvh = .classic,
            .coords_orig = coords,
            .connect = connect,
            .disp = null,
            .shaders = .{},
        }};

        var frame_arena = std.heap.ArenaAllocator.init(outer_alloc);
        defer frame_arena.deinit();

        var warm = try internals.accel.buildAccelerationStructuresWithThreshold(
            outer_alloc,
            frame_arena.allocator(),
            &exec,
            1,
            &static_meshes,
            0,
        );
        warm.deinit(outer_alloc);

        for (0..repeats) |rr| {
            _ = frame_arena.reset(.retain_capacity);
            const t0 = Timestamp.now(io, .awake);
            var tlas_s = try internals.accel.buildAccelerationStructures(
                outer_alloc,
                frame_arena.allocator(),
                &static_meshes,
                0,
            );
            const t1 = Timestamp.now(io, .awake);
            tlas_s.deinit(outer_alloc);
            serial_times[rr] = durationSeconds(t0, t1);

            _ = frame_arena.reset(.retain_capacity);
            const t2 = Timestamp.now(io, .awake);
            var tlas_p = try internals.accel.buildAccelerationStructuresWithThreshold(
                outer_alloc,
                frame_arena.allocator(),
                &exec,
                1,
                &static_meshes,
                0,
            );
            const t3 = Timestamp.now(io, .awake);
            tlas_p.deinit(outer_alloc);
            para_times[rr] = durationSeconds(t2, t3);
        }

        const med_s_ms = medianF64(serial_times) * 1000.0;
        const med_p_ms = medianF64(para_times) * 1000.0;
        const speedup = med_s_ms / med_p_ms;
        std.debug.print(
            "{d:>7} | {d:>10.4} | {d:>8.4} | {d:>6.2}x\n",
            .{ elem_count, med_s_ms, med_p_ms, speedup },
        );
    }
}

pub fn main(init: std.process.Init) !void {
    const outer_alloc = init.gpa;
    const io = init.io;
    const bench_args = try parseBenchArgs(outer_alloc, init.minimal.args);

    if (bench_args.crossover) {
        try runBvhCrossover(outer_alloc, io, bench_args.threads, bench_args.repeats);
        return;
    }

    if (!bench_args.json_out) {
        std.debug.print(
            "Feebee Geom Benchmark ({s}, {d}T, {d}x{d}, {d} spp, {d} runs)\n",
            .{
                bench_args.suffix,
                bench_args.threads,
                bench_args.width,
                bench_args.height,
                bench_args.samples,
                bench_args.repeats,
            },
        );
        std.debug.print(
            "Elem   |   Elems |   Nodes |  BVH(ms) |  Rend(s) | Total(s) |  MRay/s | Mean\n",
            .{},
        );
        std.debug.print(
            "--------------------------------------------------------------------------------\n",
            .{},
        );
    }

    for (all_elem_specs) |spec| {
        if (bench_args.elem_filter) |filt| {
            if (!std.mem.eql(u8, spec.name, filt)) {
                continue;
            }
        }
        try runGeomCase(outer_alloc, io, spec, bench_args);
    }
}
