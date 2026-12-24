// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Riley-style large-mesh geometry benchmark for BVH build & traversal stress testing.
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const F = feebee.F;
const Vec3F = feebee.Vec3F;
const Timestamp = std.Io.Clock.Timestamp;

const plate_width: F = 16.0;
const plate_height: F = 10.0;

const ElemSpec = struct {
    name: []const u8,
    elem_type: feebee.ElementType,
};

const all_elem_specs = [_]ElemSpec{
    .{ .name = "tri3", .elem_type = .tri3 },
    .{ .name = "quad4", .elem_type = .quad4 },
    .{ .name = "tri6", .elem_type = .tri6 },
    .{ .name = "quad8", .elem_type = .quad8 },
    .{ .name = "quad9", .elem_type = .quad9 },
};

const BenchArgs = struct {
    suffix: []const u8 = "geom_1e5",
    width: usize = 512,
    height: usize = 320,
    samples: usize = 4,
    repeats: usize = 20,
    warmups: usize = 1,
    threads: u16 = 1,
    json_out: bool = false,
    crossover: bool = false,
    elem_filter: ?[]const u8 = null,
    save_dir: ?[]const u8 = null,
    ray_mode: feebee.RayMode = .ray_trace,
    sample_mode: feebee.SampleMode = .sobol,
    subpx_n: u8 = 1,
    bvh_cfg: feebee.BvhConfig = .{},
};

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
            out.width = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--height")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.height = try std.fmt.parseInt(usize, val, 10);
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
            if (std.mem.eql(u8, val, "classic")) {
                out.bvh_cfg.backend = .classic;
            } else if (std.mem.eql(u8, val, "tinycurve")) {
                out.bvh_cfg.backend = .tinycurve;
            } else if (std.mem.eql(u8, val, "tinybvh")) {
                out.bvh_cfg.backend = .tinybvh;
            } else {
                return error.InvalidBvhBackend;
            }
        } else if (std.mem.eql(u8, arg, "--aabb-strat")) {
            const val = iter.next() orelse return error.MissingArgValue;
            if (std.mem.eql(u8, val, "expand")) {
                out.bvh_cfg.highord_aabb_strat = .expand;
            } else if (std.mem.eql(u8, val, "bezier")) {
                out.bvh_cfg.highord_aabb_strat = .bezier;
            } else {
                return error.InvalidAabbStrat;
            }
        } else if (std.mem.eql(u8, arg, "--bezier-subdivs")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.bvh_cfg.bezier_subdivs = try std.fmt.parseInt(u8, val, 10);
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
        } else if (std.mem.eql(u8, arg, "--sample-mode")) {
            const val = iter.next() orelse return error.MissingArgValue;
            if (std.mem.eql(u8, val, "sobol")) {
                out.sample_mode = .sobol;
            } else if (std.mem.eql(u8, val, "rect")) {
                out.sample_mode = .rect;
            } else {
                return error.InvalidSampleMode;
            }
        } else if (std.mem.eql(u8, arg, "--subpx")) {
            const val = iter.next() orelse return error.MissingArgValue;
            out.subpx_n = try std.fmt.parseInt(u8, val, 10);
        }
    }
    return out;
}

fn buildPlateCamera(width: usize, height: usize) feebee.CameraDescriptor {
    // Place pinhole camera facing the 16 x 10 plate at z = 0 so the plate fills the FOV.
    const cam_center = feebee.lagomath.initVec3(F, plate_width * 0.5, plate_height * 0.5, 20.0);
    const px_dx = plate_width / @as(F, @floatFromInt(width));
    const px_dy = plate_height / @as(F, @floatFromInt(height));
    const pixel_00 = feebee.lagomath.initVec3(
        F,
        0.5 * px_dx,
        plate_height - 0.5 * px_dy,
        0.0,
    );
    return .{
        .center = cam_center,
        .pixel_00_center = pixel_00,
        .pixel_spacing_x = feebee.lagomath.initVec3(F, px_dx, 0.0, 0.0),
        .pixel_spacing_y = feebee.lagomath.initVec3(F, 0.0, -px_dy, 0.0),
        .defocus_disc_x = Vec3F.initZeros(),
        .defocus_disc_y = Vec3F.initZeros(),
    };
}

fn buildSphereCamera(width: usize, height: usize) !feebee.CameraDescriptor {
    return feebee.CameraDescriptor.fromView(
        width,
        height,
        feebee.lagomath.initVec3(F, 0.0, 0.0, 0.0),
        feebee.lagomath.initVec3(F, 0.0, 0.0, 5.0),
        30.0,
        0.0,
        0.0,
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

    var sim = try feebee.meshio.loadSimData(
        outer_alloc,
        io,
        coords_path,
        connect_path,
        null,
        null,
    );
    defer sim.deinit(outer_alloc);

    const elem_count = sim.connect.getElemsNum();
    const nodes_per_elem = spec.elem_type.nodesPerElem();
    std.debug.assert(sim.connect.getNodesPerElem() == nodes_per_elem);

    const flat_coords = try outer_alloc.alloc(F, elem_count * nodes_per_elem * 3);
    defer outer_alloc.free(flat_coords);
    const flat_normals = try outer_alloc.alloc(F, elem_count * nodes_per_elem * 3);
    defer outer_alloc.free(flat_normals);
    const flat_colors = try outer_alloc.alloc(F, elem_count * 3);
    defer outer_alloc.free(flat_colors);

    const is_sphere = std.mem.startsWith(u8, bench_args.suffix, "sphere");
    for (0..elem_count) |ee| {
        const elem_nodes = sim.connect.getElem(ee);
        var cx: F = 0.0;
        var cy: F = 0.0;
        for (0..nodes_per_elem) |nn| {
            const node_id = elem_nodes[nn];
            const dst = (ee * nodes_per_elem + nn) * 3;
            const px = sim.coords.x(node_id);
            const py = sim.coords.y(node_id);
            const pz = sim.coords.z(node_id);
            flat_coords[dst + 0] = px;
            flat_coords[dst + 1] = py;
            flat_coords[dst + 2] = pz;
            flat_normals[dst + 0] = 0.0;
            flat_normals[dst + 1] = 0.0;
            flat_normals[dst + 2] = 1.0;
            cx += px;
            cy += py;
        }
        const inv_n: F = 1.0 / @as(F, @floatFromInt(nodes_per_elem));
        const col_base = ee * 3;
        if (is_sphere) {
            flat_colors[col_base + 0] = 0.5;
            flat_colors[col_base + 1] = 0.5;
            flat_colors[col_base + 2] = 0.5;
        } else {
            flat_colors[col_base + 0] = (cx * inv_n) / plate_width;
            flat_colors[col_base + 1] = (cy * inv_n) / plate_height;
            flat_colors[col_base + 2] = 0.5;
        }
    }

    const meshes = [_]feebee.MeshDescriptor{.{
        .coordinates = flat_coords,
        .normals = flat_normals,
        .colors = flat_colors,
        .element_count = elem_count,
        .element_type = spec.elem_type,
        .surface_type = .solid_color,
        .material = .unlit,
        .object_type = .shell,
    }};
    const cameras = [_]feebee.CameraDescriptor{
        if (is_sphere)
            try buildSphereCamera(bench_args.width, bench_args.height)
        else
            buildPlateCamera(bench_args.width, bench_args.height),
    };
    const scene = feebee.SceneDescriptor{
        .meshes = &meshes,
        .cameras = &cameras,
        .frame_count = 1,
        .refractive_index = 1.0,
    };
    const render_cfg = feebee.RenderConfig{
        .image_width = bench_args.width,
        .image_height = bench_args.height,
        .samples = bench_args.samples,
        .min_samples = bench_args.samples,
        .adaptive_error_threshold = 0.0,
        .max_depth = 1,
        .shading = .flat,
        .grayscale = true,
        .ray_mode = bench_args.ray_mode,
        .sample_mode = bench_args.sample_mode,
        .subpx_n = bench_args.subpx_n,
        .bvh = bench_args.bvh_cfg,
    };

    const img_size = bench_args.width * bench_args.height;
    const pixels = try outer_alloc.alloc(F, img_size);
    defer outer_alloc.free(pixels);

    const workers = feebee.scalingpolicy.availableThreadBudget(.{
        .threads = bench_args.threads,
    });
    var thread_pool: ?feebee.scalingpolicy.ManagedThreadPool = if (workers > 1)
        feebee.scalingpolicy.ManagedThreadPool.init(outer_alloc, workers)
    else
        null;
    defer if (thread_pool) |*pool| {
        pool.deinit();
    };
    var chunk_exec: ?feebee.parachunkexec.ParaChunkExecutor = if (thread_pool) |*pool|
        pool.executor()
    else
        null;

    const exec_ptr: ?*feebee.parachunkexec.ParaChunkExecutor = if (chunk_exec) |*exec|
        exec
    else
        null;

    for (0..bench_args.warmups) |_| {
        switch (bench_args.bvh_cfg.backend) {
            .classic => {
                var tlas = try feebee.bvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    &scene,
                    0,
                    bench_args.bvh_cfg,
                );
                defer tlas.deinit(outer_alloc);
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                }
            },
            .tinycurve => {
                var tlas = try feebee.tinycurvebvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    &scene,
                    0,
                    bench_args.bvh_cfg,
                );
                defer tlas.deinit(outer_alloc);
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                }
            },
            .tinybvh => {
                var tlas = try feebee.tinybvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    &scene,
                    0,
                    bench_args.bvh_cfg,
                );
                defer tlas.deinit(outer_alloc);
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                }
            },
        }
    }

    const bvh_times = try outer_alloc.alloc(f64, bench_args.repeats);
    defer outer_alloc.free(bvh_times);
    const rend_times = try outer_alloc.alloc(f64, bench_args.repeats);
    defer outer_alloc.free(rend_times);
    const total_times = try outer_alloc.alloc(f64, bench_args.repeats);
    defer outer_alloc.free(total_times);

    var bvh_nodes: usize = 0;
    for (0..bench_args.repeats) |rr| {
        var bvh_sec: f64 = 0.0;
        var rend_sec: f64 = 0.0;
        switch (bench_args.bvh_cfg.backend) {
            .classic => {
                const t_bvh_0 = Timestamp.now(io, .awake);
                var tlas = try feebee.bvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    &scene,
                    0,
                    bench_args.bvh_cfg,
                );
                const t_bvh_1 = Timestamp.now(io, .awake);
                defer tlas.deinit(outer_alloc);
                bvh_nodes = tlas.blases[0].tree_nodes.len;

                const t_rend_0 = Timestamp.now(io, .awake);
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                }
                const t_rend_1 = Timestamp.now(io, .awake);
                bvh_sec = durationSeconds(t_bvh_0, t_bvh_1);
                rend_sec = durationSeconds(t_rend_0, t_rend_1);
            },
            .tinycurve => {
                const t_bvh_0 = Timestamp.now(io, .awake);
                var tlas = try feebee.tinycurvebvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    &scene,
                    0,
                    bench_args.bvh_cfg,
                );
                const t_bvh_1 = Timestamp.now(io, .awake);
                defer tlas.deinit(outer_alloc);
                bvh_nodes = tlas.blases[0].bvh4_nodes.len;

                const t_rend_0 = Timestamp.now(io, .awake);
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                }
                const t_rend_1 = Timestamp.now(io, .awake);
                bvh_sec = durationSeconds(t_bvh_0, t_bvh_1);
                rend_sec = durationSeconds(t_rend_0, t_rend_1);
            },
            .tinybvh => {
                const t_bvh_0 = Timestamp.now(io, .awake);
                var tlas = try feebee.tinybvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    &scene,
                    0,
                    bench_args.bvh_cfg,
                );
                const t_bvh_1 = Timestamp.now(io, .awake);
                defer tlas.deinit(outer_alloc);
                bvh_nodes = tlas.blases[0].node_count;

                const t_rend_0 = Timestamp.now(io, .awake);
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &cameras[0],
                        &tlas,
                        scene.refractive_index,
                        &render_cfg,
                        pixels,
                    );
                }
                const t_rend_1 = Timestamp.now(io, .awake);
                bvh_sec = durationSeconds(t_bvh_0, t_bvh_1);
                rend_sec = durationSeconds(t_rend_0, t_rend_1);
            },
        }
        bvh_times[rr] = bvh_sec;
        rend_times[rr] = rend_sec;
        total_times[rr] = bvh_sec + rend_sec;
    }

    var sum_px: f64 = 0.0;
    for (pixels) |val| {
        sum_px += @as(f64, @floatCast(val));
    }
    const mean_px = sum_px / @as(f64, @floatFromInt(pixels.len));

    if (bench_args.save_dir) |save_dir_path| {
        try std.Io.Dir.cwd().createDirPath(io, save_dir_path);
        var out_dir = try std.Io.Dir.cwd().openDir(io, save_dir_path, .{});
        defer out_dir.close(io);
        var name_buf: [128]u8 = undefined;
        const base_name = try std.fmt.bufPrint(
            &name_buf,
            "{s}_{s}",
            .{ spec.name, bench_args.suffix },
        );
        try feebee.imageio.saveFeebeeImage(
            io,
            out_dir,
            base_name,
            pixels,
            bench_args.height,
            bench_args.width,
            1,
            .bmp_8bit,
            .bit_8,
            .mono,
        );
    }

    const med_bvh_s = medianF64(bvh_times);
    const med_bvh_ms = med_bvh_s * 1000.0;
    const med_rend = medianF64(rend_times);
    const min_rend = rend_times[0];
    const max_rend = rend_times[bench_args.repeats - 1];
    const med_total = medianF64(total_times);
    const min_total = total_times[0];
    const max_total = total_times[bench_args.repeats - 1];
    const rays_per_px: usize = if (bench_args.sample_mode == .rect) blk: {
        const sn: usize = @max(@as(usize, bench_args.subpx_n), 1);
        break :blk sn * sn;
    } else bench_args.samples;
    const total_rays: f64 = @floatFromInt(
        bench_args.width * bench_args.height * rays_per_px,
    );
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
    const workers = feebee.scalingpolicy.availableThreadBudget(.{
        .threads = threads,
    });
    var pool = feebee.scalingpolicy.ManagedThreadPool.init(outer_alloc, workers);
    defer pool.deinit();
    var exec = pool.executor();

    const grid_dims = [_]usize{ 12, 16, 23, 32, 46, 64, 91, 128, 224 };
    std.debug.print(
        "BVH Crossover Sweep (tri3, 1T serial vs {d}T parallel, {d} runs)\n",
        .{ workers, repeats },
    );
    std.debug.print(
        "  Elems | Serial(ms) | Para(ms) | Speedup\n",
        .{},
    );
    std.debug.print("-----------------------------------------\n", .{});

    const serial_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(serial_times);
    const para_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(para_times);

    for (grid_dims) |grid_n| {
        const elem_count = grid_n * grid_n * 2;
        const coords = try outer_alloc.alloc(F, elem_count * 9);
        defer outer_alloc.free(coords);
        const normals = try outer_alloc.alloc(F, elem_count * 9);
        defer outer_alloc.free(normals);
        const colors = try outer_alloc.alloc(F, elem_count * 3);
        defer outer_alloc.free(colors);

        const step_x: F = plate_width / @as(F, @floatFromInt(grid_n));
        const step_y: F = plate_height / @as(F, @floatFromInt(grid_n));
        var ee: usize = 0;
        for (0..grid_n) |jj| {
            for (0..grid_n) |ii| {
                const x0 = @as(F, @floatFromInt(ii)) * step_x;
                const y0 = @as(F, @floatFromInt(jj)) * step_y;
                const x1 = x0 + step_x;
                const y1 = y0 + step_y;
                const tris = [2][9]F{
                    .{ x0, y0, 0.0, x1, y0, 0.0, x1, y1, 0.0 },
                    .{ x0, y0, 0.0, x1, y1, 0.0, x0, y1, 0.0 },
                };
                for (tris) |tri| {
                    @memcpy(coords[ee * 9 .. ee * 9 + 9], &tri);
                    for (0..3) |nn| {
                        normals[ee * 9 + nn * 3 + 0] = 0.0;
                        normals[ee * 9 + nn * 3 + 1] = 0.0;
                        normals[ee * 9 + nn * 3 + 2] = 1.0;
                    }
                    colors[ee * 3 + 0] = 0.5;
                    colors[ee * 3 + 1] = 0.5;
                    colors[ee * 3 + 2] = 0.5;
                    ee += 1;
                }
            }
        }

        const meshes = [_]feebee.MeshDescriptor{.{
            .coordinates = coords,
            .normals = normals,
            .colors = colors,
            .element_count = elem_count,
            .element_type = .tri3,
            .surface_type = .solid_color,
            .material = .unlit,
            .object_type = .shell,
        }};
        const cameras = [_]feebee.CameraDescriptor{buildPlateCamera(64, 40)};
        const scene = feebee.SceneDescriptor{
            .meshes = &meshes,
            .cameras = &cameras,
            .frame_count = 1,
            .refractive_index = 1.0,
        };

        var warm = try feebee.bvh.buildAccelerationStructuresWithThreshold(
            outer_alloc,
            &exec,
            1,
            &scene,
            0,
            .{},
        );
        warm.deinit(outer_alloc);

        for (0..repeats) |rr| {
            const t0 = Timestamp.now(io, .awake);
            var tlas_s = try feebee.bvh.buildAccelerationStructures(
                outer_alloc,
                &scene,
                0,
            );
            const t1 = Timestamp.now(io, .awake);
            tlas_s.deinit(outer_alloc);
            serial_times[rr] = durationSeconds(t0, t1);

            const t2 = Timestamp.now(io, .awake);
            var tlas_p = try feebee.bvh.buildAccelerationStructuresWithThreshold(
                outer_alloc,
                &exec,
                1,
                &scene,
                0,
                .{},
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
            "Elem   |   Elems |   Nodes |  BVH(ms) |  Rend(s) | Total(s) |   M/s  | mean_px\n",
            .{},
        );
        std.debug.print(
            "--------------------------------------------------------------------------------\n",
            .{},
        );
    }

    for (all_elem_specs) |spec| {
        if (bench_args.elem_filter) |flt| {
            if (!std.mem.eql(u8, flt, spec.name)) {
                continue;
            }
        }
        try runGeomCase(outer_alloc, io, spec, bench_args);
    }
}
