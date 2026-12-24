// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley scalingpolicy.zig and rendergroups.zig (MIT License)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis (Riley)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const parachunkexec = @import("parachunkexec.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const scanline_chunks_per_worker: usize = 8;
pub const max_scanline_grain: usize = 4;
pub const bvh_parallel_elem_threshold: usize = 1024;
pub const bvh_subtrees_per_worker: usize = 4;
pub const bvh_min_elems_per_subtree: usize = 64;

/// Render thread budget: infer from available CPUs, run serially, or use an explicit
/// thread count (clamped to >= 1).
pub const ParallelConfig = union(enum) {
    auto,
    serial,
    threads: u16,
};

/// Owns a `std.Io.Threaded` worker pool sized to `workers - 1` helper threads so the
/// calling thread participates as the final worker with zero oversubscription.
/// Do not move or copy while an executor derived from it is in use.
pub const ManagedThreadPool = struct {
    threaded: std.Io.Threaded,
    workers: u16,

    pub fn init(
        outer_alloc: std.mem.Allocator,
        thread_budget: u16,
    ) ManagedThreadPool {
        const clamped_workers = @max(@as(u16, 1), thread_budget);
        const limit: std.Io.Limit = if (clamped_workers == 1)
            .nothing
        else
            .limited(clamped_workers - 1);
        return .{
            .threaded = std.Io.Threaded.init(outer_alloc, .{
                .argv0 = .empty,
                .environ = .empty,
                .async_limit = limit,
                .concurrent_limit = limit,
            }),
            .workers = clamped_workers,
        };
    }

    pub fn deinit(self: *ManagedThreadPool) void {
        self.threaded.deinit();
        self.* = undefined;
    }

    pub fn executor(self: *ManagedThreadPool) parachunkexec.ParaChunkExecutor {
        return parachunkexec.ParaChunkExecutor.init(
            self.threaded.io(),
            self.workers,
        );
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn availableThreadBudget(config: ParallelConfig) u16 {
    return switch (config) {
        .auto => blk: {
            const cpu_count = std.Thread.getCpuCount() catch 1;
            const clamped = @min(cpu_count, std.math.maxInt(u16));
            break :blk @as(u16, @intCast(@max(1, clamped)));
        },
        .serial => 1,
        .threads => |thread_count| @max(@as(u16, 1), thread_count),
    };
}

pub fn renderWorkers(
    requested_workers: u16,
    row_count: usize,
) usize {
    if (row_count == 0) {
        return 1;
    }
    const req = @max(@as(u16, 1), requested_workers);
    const row_cap = @as(u16, @intCast(@min(row_count, std.math.maxInt(u16))));
    return @as(usize, @min(req, row_cap));
}

pub fn scanlineGrainSize(
    row_count: usize,
    workers_num: usize,
) usize {
    if (row_count == 0) {
        return 1;
    }
    const actual_workers = @max(@as(usize, 1), workers_num);
    const target_chunks = @max(
        @as(usize, 1),
        actual_workers * scanline_chunks_per_worker,
    );
    const raw_grain = @divCeil(row_count, target_chunks);
    return std.math.clamp(raw_grain, @as(usize, 1), max_scanline_grain);
}

pub fn bvhWorkers(
    requested_workers: u16,
    elem_count: usize,
) usize {
    if (requested_workers <= 1 or elem_count < bvh_parallel_elem_threshold) {
        return 1;
    }
    return @as(usize, requested_workers);
}

pub fn bvhFrontierTarget(
    workers_num: usize,
    elem_count: usize,
) usize {
    const actual_workers = @max(@as(usize, 1), workers_num);
    const max_by_elems = @max(
        @as(usize, 1),
        elem_count / bvh_min_elems_per_subtree,
    );
    return @min(actual_workers * bvh_subtrees_per_worker, max_by_elems);
}

pub fn bvhChunkSize(
    dom_len: usize,
    workers_num: usize,
) usize {
    if (dom_len == 0) {
        return 1;
    }
    const actual_workers = @max(@as(usize, 1), workers_num);
    return @divCeil(dom_len, actual_workers);
}
