// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Shared primary-ray helpers and scanline parallel dispatch used by both
//! `raycast.zig` and `raytrace.zig`.

const std = @import("std");
const luca = @import("luca");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const ray_mod = @import("ray.zig");
const scalingpolicy = @import("scalingpolicy.zig");

const CameraPrepared = luca.cameraprojops.CameraPrepared;

pub const RowRangeFn = *const fn (
    ctx_ptr: *anyopaque,
    worker_idx: usize,
    row_start: usize,
    row_end: usize,
) void;

pub inline fn makeObservedRay(
    cam_prep: *const CameraPrepared,
    obs_x_px: F,
    obs_y_px: F,
) ?ray_mod.Ray {
    const cam_ray = cam_prep.rayFromObservedRasterPoint(obs_x_px, obs_y_px) catch
        return null;
    return .{
        .origin = cam_ray.origin,
        .direction = cam_ray.dir,
    };
}

pub fn dispatchRowRanges(
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    height: usize,
    ctx_ptr: *anyopaque,
    run_fn: RowRangeFn,
) void {
    if (chunk_exec == null or chunk_exec.?.workers_num <= 1 or height <= 1) {
        run_fn(ctx_ptr, 0, 0, height);
        return;
    }

    const exec = chunk_exec.?;
    const eff_workers = scalingpolicy.renderWorkers(
        @intCast(@min(exec.workers_num, std.math.maxInt(u16))),
        height,
    );
    const grain_size = scalingpolicy.scanlineGrainSize(height, eff_workers);
    luca.parachunkexec.runDynRange(
        exec,
        ctx_ptr,
        run_fn,
        height,
        grain_size,
    );
}
