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
const Vec3F = buildconfig.Vec3F;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const ElementType = enum(u8) {
    tri3 = 3,
    quad4 = 4,
    tri6 = 6,
    quad8 = 8,
    quad9 = 9,

    pub fn nodesPerElem(self: ElementType) usize {
        return @backingInt(self);
    }

    pub fn isCurved(self: ElementType) bool {
        return self == .tri6 or self == .quad8 or self == .quad9;
    }

    pub fn fromNodesPerElem(nodes_per_elem: usize) !ElementType {
        return switch (nodes_per_elem) {
            3 => .tri3,
            4 => .quad4,
            6 => .tri6,
            8 => .quad8,
            9 => .quad9,
            else => error.UnsupportedElementType,
        };
    }
};

/// Row-major node positions of shape `[node][3]`, with `x`, `y`, then `z`.
pub const Coords = struct {
    mat: lagomath.MatView(F),
    mem: []F,

    const Self: type = @This();

    pub fn init(mem: []F, coords_num: usize) Self {
        std.debug.assert(mem.len == coords_num * 3);
        const mat_coords = lagomath.MatView(F).init(mem, coords_num, 3);
        return .{
            .mat = mat_coords,
            .mem = mem,
        };
    }

    pub fn initAlloc(outer_alloc: std.mem.Allocator, coords_num: usize) !Self {
        const mat_mem = try outer_alloc.alloc(F, coords_num * 3);
        return init(mat_mem, coords_num);
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.mem);
    }

    pub fn getNodesNum(self: *const Self) usize {
        return self.mat.rows_num;
    }

    pub inline fn x(self: *const Self, idx: usize) F {
        return self.mat.get(idx, 0);
    }

    pub inline fn y(self: *const Self, idx: usize) F {
        return self.mat.get(idx, 1);
    }

    pub inline fn z(self: *const Self, idx: usize) F {
        return self.mat.get(idx, 2);
    }

    pub fn getVec3(self: *const Self, idx: usize) Vec3F {
        const base = idx * 3;
        return Vec3F.initSlice(self.mem[base .. base + 3]);
    }
};

/// Row-major connectivity of shape `[element][local_node]`.
pub const Connect = struct {
    table: lagomath.MatView(usize),
    table_mem: []usize,

    const Self: type = @This();

    pub fn init(mem: []usize, elems_num: usize, nodes_per_elem: usize) Self {
        std.debug.assert(mem.len == elems_num * nodes_per_elem);
        const mat_table = lagomath.MatView(usize).init(mem, elems_num, nodes_per_elem);
        return .{
            .table = mat_table,
            .table_mem = mem,
        };
    }

    pub fn initAlloc(
        outer_alloc: std.mem.Allocator,
        elems_num: usize,
        nodes_per_elem: usize,
    ) !Self {
        const mat_mem = try outer_alloc.alloc(usize, elems_num * nodes_per_elem);
        return init(mat_mem, elems_num, nodes_per_elem);
    }

    pub inline fn getElemsNum(self: Self) usize {
        return self.table.rows_num;
    }

    pub inline fn getNodesPerElem(self: Self) usize {
        return self.table.cols_num;
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.table_mem);
    }

    pub fn getElem(self: *const Self, elem_idx: usize) []usize {
        const idx_start = elem_idx * self.getNodesPerElem();
        const idx_end = idx_start + self.getNodesPerElem();
        return self.table_mem[idx_start..idx_end];
    }
};
