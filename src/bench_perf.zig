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

    var args_iter = try std.process.Args.Iterator.initAllocator(
        init.minimal.args,
        outer_alloc,
    );
    defer args_iter.deinit();
    _ = args_iter.next();

    const case_dir = args_iter.next() orelse return error.MissingCaseDir;
    const repeats_str = args_iter.next() orelse "5";
    const warmup_str = args_iter.next() orelse "1";
    const threads_str = args_iter.next() orelse "1";
    const repeats = try std.fmt.parseInt(usize, repeats_str, 10);
    const warmups = try std.fmt.parseInt(usize, warmup_str, 10);
    const threads = try std.fmt.parseInt(u16, threads_str, 10);
    const workers = internals.scalingpolicy.availableThreadBudget(.{ .threads = threads });

    var loaded = try internals.benchio.loadBenchScene(outer_alloc, io, case_dir);
    defer loaded.deinit();

    var config = loaded.config;
    config.parallel = .{ .threads = threads };
    config.save_strategy = .memory;

    const dims = try feebee.calcAllFramesImageDims(
        loaded.cameras,
        loaded.meshes,
        config,
    );
    var batch = try luca.imageops.initImageBatchArray(outer_alloc, dims);
    defer {
        outer_alloc.free(batch.slice);
        batch.deinit(outer_alloc);
    }

    const total_pairs = loaded.frame_count * loaded.cameras.len;
    const caps = try outer_alloc.alloc(internals.types.FrameBenchCapture, total_pairs);
    defer outer_alloc.free(caps);

    for (0..warmups) |_| {
        try feebee.renderInto(
            outer_alloc,
            io,
            loaded.cameras,
            loaded.meshes,
            config,
            null,
            &batch,
        );
    }

    const bvh_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(bvh_times);
    const render_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(render_times);
    const total_times = try outer_alloc.alloc(f64, repeats);
    defer outer_alloc.free(total_times);

    var primary_rays: u64 = 0;
    for (0..repeats) |rr| {
        var e2e = internals.types.EndToEndTimes{};
        try internals.render_mod.renderAdvancedInto(
            outer_alloc,
            io,
            loaded.cameras,
            loaded.meshes,
            config,
            null,
            &batch,
            .{
                .bench_capture = caps,
                .end_to_end_capture = &e2e,
            },
        );
        const bvh_sec = @as(f64, @floatFromInt(e2e.bvh_build_ns)) * 1.0e-9;
        const rend_sec = @as(f64, @floatFromInt(e2e.render_ns)) * 1.0e-9;
        bvh_times[rr] = bvh_sec;
        render_times[rr] = rend_sec;
        total_times[rr] = bvh_sec + rend_sec;
        primary_rays = 0;
        for (caps) |cap| {
            primary_rays += cap.primary_rays;
        }
    }

    var sum_px: f64 = 0.0;
    for (batch.slice) |val| {
        sum_px += @as(f64, @floatCast(val));
    }
    const mean_px = sum_px / @as(f64, @floatFromInt(batch.slice.len));

    const med_bvh = medianF64(bvh_times);
    const med_rend = medianF64(render_times);
    const min_rend = render_times[0];
    const max_rend = render_times[repeats - 1];
    const med_tot = medianF64(total_times);
    const min_tot = total_times[0];
    const max_tot = total_times[repeats - 1];
    const rays_per_s = @as(f64, @floatFromInt(primary_rays)) / med_tot;

    const cam0 = loaded.cameras[0];
    const samples: usize = switch (cam0.mode) {
        .ray_trace => |rt| rt.samples,
        .ray_cast => |rc| @as(usize, rc.sub_sample) * @as(usize, rc.sub_sample),
    };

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
            cam0.pixels_num[0],
            cam0.pixels_num[1],
            loaded.frame_count,
            loaded.cameras.len,
            samples,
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
