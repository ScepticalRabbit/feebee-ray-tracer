// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley (Copyright (c) 2025-2026 scepticalrabbit, MIT)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

/// Nodal values indexed `[frame][node][component]`.
pub const Field = struct {
    array: lagomath.NDArray(F),
    array_mem: []F,

    const Self: type = @This();

    pub fn initAlloc(
        outer_alloc: std.mem.Allocator,
        time_num: usize,
        coord_num: usize,
        fields_num: u8,
    ) !Self {
        const mem_array = try outer_alloc.alloc(F, time_num * coord_num * fields_num);
        errdefer outer_alloc.free(mem_array);
        @memset(mem_array, 0.0);

        const mem_dims = [3]usize{ time_num, coord_num, @as(usize, fields_num) };
        const arr = try lagomath.NDArray(F).init(outer_alloc, mem_array, mem_dims[0..]);

        return .{
            .array = arr,
            .array_mem = mem_array,
        };
    }

    pub inline fn getTimeN(self: *const Self) usize {
        return self.array.dims[0];
    }

    pub inline fn getCoordN(self: *const Self) usize {
        return self.array.dims[1];
    }

    pub inline fn getFieldsN(self: *const Self) u8 {
        std.debug.assert(self.array.dims[2] <= std.math.maxInt(u8));
        return @intCast(self.array.dims[2]);
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.array_mem);
        self.array.deinit(outer_alloc);
    }
};
