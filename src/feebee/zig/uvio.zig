// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley (Copyright (c) 2025-2026 scepticalrabbit & James Panayis, MIT)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const csvio = @import("csvio.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

/// Owned per-node texture coordinates with shape `[node][2]`.
pub const UVMap = struct {
    array: lagomath.NDArray(F),
    buff: []F,

    const Self: type = @This();

    pub fn init(outer_alloc: std.mem.Allocator, nodes_num: usize) !Self {
        const buff = try outer_alloc.alloc(F, nodes_num * 2);
        errdefer outer_alloc.free(buff);
        @memset(buff, 0.0);

        const dims = [_]usize{ nodes_num, 2 };
        const array = try lagomath.NDArray(F).init(outer_alloc, buff, dims[0..]);

        return .{
            .array = array,
            .buff = buff,
        };
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        self.array.deinit(outer_alloc);
        outer_alloc.free(self.buff);
    }

    pub fn getU(self: *const Self, node_idx: usize) F {
        std.debug.assert(node_idx < self.array.dims[0]);
        return self.array.get(&[_]usize{ node_idx, 0 });
    }

    pub fn getV(self: *const Self, node_idx: usize) F {
        std.debug.assert(node_idx < self.array.dims[0]);
        return self.array.get(&[_]usize{ node_idx, 1 });
    }

    pub fn getUV(self: *const Self, node_idx: usize) []F {
        std.debug.assert(node_idx < self.array.dims[0]);
        const start = node_idx * 2;
        return self.buff[start .. start + 2];
    }

    pub fn setUV(self: *Self, node_idx: usize, u_val: F, v_val: F) void {
        std.debug.assert(node_idx < self.array.dims[0]);
        self.array.set(&[_]usize{ node_idx, 0 }, u_val);
        self.array.set(&[_]usize{ node_idx, 1 }, v_val);
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn loadUVs(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !lagomath.NDArray(F) {
    const uv_arr = try csvio.loadScalarCsv2D(outer_alloc, io, path);

    if (uv_arr.dims.len != 2 or uv_arr.dims[1] != 2) {
        outer_alloc.free(uv_arr.slice);
        var tmp = uv_arr;
        tmp.deinit(outer_alloc);
        return error.InvalidCsvFormat;
    }

    return uv_arr;
}

pub fn loadUVMap(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !UVMap {
    const uv_arr = try loadUVs(outer_alloc, io, path);
    return UVMap{
        .array = uv_arr,
        .buff = uv_arr.slice,
    };
}
