// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const F = feebee.F;
const Timestamp = std.Io.Clock.Timestamp;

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

pub fn main(init: std.process.Init) !void {
    const outer_alloc = init.gpa;
    const io = init.io;

    var args_iter = try std.process.Args.Iterator.initAllocator(init.minimal.args, outer_alloc);
    defer args_iter.deinit();
    _ = args_iter.next();

    const case_dir = args_iter.next() orelse return error.MissingCaseDir;
    const repeats_str = args_iter.next() orelse "5";
    const warmup_str = args_iter.next() orelse "1";
    const threads_str = args_iter.next() orelse "1";
    const repeats = try std.fmt.parseInt(usize, repeats_str, 10);
    const warmups = try std.fmt.parseInt(usize, warmup_str, 10);
    const threads = try std.fmt.parseInt(u16, threads_str, 10);
    const workers = feebee.scalingpolicy.availableThreadBudget(.{ .threads = threads });

    var loaded = try feebee.benchio.loadBenchScene(outer_alloc, io, case_dir);
    defer loaded.deinit();

    const channels: usize = if (loaded.config.grayscale) 1 else 3;
    const img_size = loaded.config.image_height * loaded.config.image_width * channels;
    const total_size = loaded.scene.frame_count * loaded.scene.cameras.len * img_size;
    const pixels = try outer_alloc.alloc(F, total_size);
    defer outer_alloc.free(pixels);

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

    for (0..warmups) |_| {
        for (0..loaded.scene.frame_count) |ff| {
            var tlas = try feebee.bvh.buildAccelerationStructuresWithExecutor(
                outer_alloc,
                exec_ptr,
                &loaded.scene,
                ff,
                loaded.config.bvh,
            );
            defer tlas.deinit(outer_alloc);
            for (loaded.scene.cameras, 0..) |camera, cc| {
                const base = (ff * loaded.scene.cameras.len + cc) * img_size;
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &camera,
                        &tlas,
                        loaded.scene.refractive_index,
                        &loaded.config,
                        pixels[base .. base + img_size],
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &camera,
                        &tlas,
                        loaded.scene.refractive_index,
                        &loaded.config,
                        pixels[base .. base + img_size],
                    );
                }
            }
        }
    }

    const bvh_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(bvh_times);
    const render_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(render_times);
    const total_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(total_times);

    for (0..repeats) |rr| {
        var bvh_sec: f64 = 0.0;
        var rend_sec: f64 = 0.0;

        for (0..loaded.scene.frame_count) |ff| {
            const t_bvh_0 = Timestamp.now(io, .awake);
            var tlas = try feebee.bvh.buildAccelerationStructuresWithExecutor(
                outer_alloc,
                exec_ptr,
                &loaded.scene,
                ff,
                loaded.config.bvh,
            );
            const t_bvh_1 = Timestamp.now(io, .awake);
            defer tlas.deinit(outer_alloc);
            bvh_sec += durationSeconds(t_bvh_0, t_bvh_1);

            const t_rend_0 = Timestamp.now(io, .awake);
            for (loaded.scene.cameras, 0..) |camera, cc| {
                const base = (ff * loaded.scene.cameras.len + cc) * img_size;
                if (chunk_exec) |*exec| {
                    feebee.render.renderImage(
                        exec,
                        &camera,
                        &tlas,
                        loaded.scene.refractive_index,
                        &loaded.config,
                        pixels[base .. base + img_size],
                    );
                } else {
                    feebee.render.renderImageSingleThread(
                        &camera,
                        &tlas,
                        loaded.scene.refractive_index,
                        &loaded.config,
                        pixels[base .. base + img_size],
                    );
                }
            }
            const t_rend_1 = Timestamp.now(io, .awake);
            rend_sec += durationSeconds(t_rend_0, t_rend_1);
        }

        bvh_times[rr] = bvh_sec;
        render_times[rr] = rend_sec;
        total_times[rr] = bvh_sec + rend_sec;
    }

    var sum_px: f64 = 0.0;
    for (pixels) |val| {
        sum_px += @as(f64, @floatCast(val));
    }
    const mean_px = sum_px / @as(f64, @floatFromInt(pixels.len));

    const med_bvh = medianF64(bvh_times);
    const med_rend = medianF64(render_times);
    const min_rend = render_times[0];
    const max_rend = render_times[repeats - 1];
    const med_tot = medianF64(total_times);
    const min_tot = total_times[0];
    const max_tot = total_times[repeats - 1];

    const primary_rays = loaded.scene.frame_count * loaded.scene.cameras.len *
        loaded.config.image_width * loaded.config.image_height * loaded.config.samples;
    const rays_per_s = @as(f64, @floatFromInt(primary_rays)) / med_tot;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout_writer.interface;
    try out.print(
        "{{\"case_dir\":\"{s}\",\"threads\":{d},\"width\":{d},\"height\":{d}," ++
            "\"frames\":{d},\"cameras\":{d},\"samples\":{d},\"repeats\":{d}," ++
            "\"median_bvh_s\":{d:.9},\"median_render_s\":{d:.9}," ++
            "\"min_render_s\":{d:.9},\"max_render_s\":{d:.9}," ++
            "\"median_total_s\":{d:.9},\"min_total_s\":{d:.9}," ++
            "\"max_total_s\":{d:.9},\"primary_rays\":{d}," ++
            "\"primary_rays_per_s\":{d:.2},\"image_mean\":{d:.12}}}\n",
        .{
            case_dir,
            workers,
            loaded.config.image_width,
            loaded.config.image_height,
            loaded.scene.frame_count,
            loaded.scene.cameras.len,
            loaded.config.samples,
            repeats,
            med_bvh,
            med_rend,
            min_rend,
            max_rend,
            med_tot,
            min_tot,
            max_tot,
            primary_rays,
            rays_per_s,
            mean_px,
        },
    );
    try stdout_writer.flush();
}
