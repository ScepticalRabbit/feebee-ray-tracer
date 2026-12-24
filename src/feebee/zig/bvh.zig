// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Ported from C++ Feebee rtbvh.h / rtbvh.cpp
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const meshtypes = @import("meshtypes.zig");
const types = @import("types.zig");
const parachunkexec = @import("parachunkexec.zig");
const scalingpolicy = @import("scalingpolicy.zig");
const bvh_simd = @import("bvh_simd.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const num_sah_bins: usize = 16;
pub const max_tlas_leaf_blases: usize = 2;
pub const max_bvh_primitives: usize = std.math.maxInt(u32) / 2;
const bvh_node_align: usize = if (F == f64) 64 else 32;

pub const AABB = struct {
    corner_min: [3]F = .{ std.math.inf(F), std.math.inf(F), std.math.inf(F) },
    corner_max: [3]F = .{ -std.math.inf(F), -std.math.inf(F), -std.math.inf(F) },

    pub fn initEmpty() AABB {
        return .{};
    }

    pub fn buildForElement(
        self: *AABB,
        element_node_coords: []const F,
        nodes_per_elem: usize,
    ) void {
        for (0..nodes_per_elem) |nn| {
            const base = nn * types.node_coords_dim;
            for (0..3) |ii| {
                const val = element_node_coords[base + ii];
                self.corner_min[ii] = @min(self.corner_min[ii], val);
                self.corner_max[ii] = @max(self.corner_max[ii], val);
            }
        }
    }

    pub fn buildForElementBezier(
        comptime elem_type: meshtypes.ElementType,
        self: *AABB,
        element_node_coords: []const F,
    ) void {
        switch (elem_type) {
            .tri3 => self.buildForElement(element_node_coords, 3),
            .quad4 => self.buildForElement(element_node_coords, 4),
            .tri6 => {
                for (0..3) |ii| {
                    const p0 = element_node_coords[0 * 3 + ii];
                    const p1 = element_node_coords[1 * 3 + ii];
                    const p2 = element_node_coords[2 * 3 + ii];
                    const m01 = element_node_coords[3 * 3 + ii];
                    const m12 = element_node_coords[4 * 3 + ii];
                    const m20 = element_node_coords[5 * 3 + ii];

                    const c01 = 2.0 * m01 - 0.5 * (p0 + p1);
                    const c12 = 2.0 * m12 - 0.5 * (p1 + p2);
                    const c20 = 2.0 * m20 - 0.5 * (p2 + p0);

                    const min_c = @min(@min(p0, p1), p2);
                    const max_c = @max(@max(p0, p1), p2);
                    const min_e = @min(@min(c01, c12), c20);
                    const max_e = @max(@max(c01, c12), c20);

                    self.corner_min[ii] = @min(self.corner_min[ii], @min(min_c, min_e));
                    self.corner_max[ii] = @max(self.corner_max[ii], @max(max_c, max_e));
                }
            },
            .quad8, .quad9 => {
                for (0..3) |ii| {
                    const p0 = element_node_coords[0 * 3 + ii];
                    const p1 = element_node_coords[1 * 3 + ii];
                    const p2 = element_node_coords[2 * 3 + ii];
                    const p3 = element_node_coords[3 * 3 + ii];
                    const m01 = element_node_coords[4 * 3 + ii];
                    const m12 = element_node_coords[5 * 3 + ii];
                    const m23 = element_node_coords[6 * 3 + ii];
                    const m30 = element_node_coords[7 * 3 + ii];

                    const c01 = 2.0 * m01 - 0.5 * (p0 + p1);
                    const c12 = 2.0 * m12 - 0.5 * (p1 + p2);
                    const c23 = 2.0 * m23 - 0.5 * (p2 + p3);
                    const c30 = 2.0 * m30 - 0.5 * (p3 + p0);

                    const sum_p = p0 + p1 + p2 + p3;
                    const sum_m = m01 + m12 + m23 + m30;
                    const b11 = if (elem_type == .quad9)
                        4.0 * element_node_coords[8 * 3 + ii] - sum_m + 0.25 * sum_p
                    else
                        sum_m - 0.75 * sum_p;

                    const min_c = @min(@min(p0, p1), @min(p2, p3));
                    const max_c = @max(@max(p0, p1), @max(p2, p3));
                    const min_e = @min(@min(c01, c12), @min(c23, c30));
                    const max_e = @max(@max(c01, c12), @max(c23, c30));

                    const lo = @min(@min(min_c, min_e), b11);
                    const hi = @max(@max(max_c, max_e), b11);
                    self.corner_min[ii] = @min(self.corner_min[ii], lo);
                    self.corner_max[ii] = @max(self.corner_max[ii], hi);
                }
            },
        }
    }

    pub fn buildForElementBezierSubdiv(
        comptime elem_type: meshtypes.ElementType,
        self: *AABB,
        element_node_coords: []const F,
        subdivs: u8,
    ) void {
        if (subdivs == 0 or elem_type == .tri3 or elem_type == .quad4) {
            buildForElementBezier(elem_type, self, element_node_coords);
            return;
        }
        switch (elem_type) {
            .tri6 => {
                for (0..3) |ii| {
                    const p0 = element_node_coords[0 * 3 + ii];
                    const p1 = element_node_coords[1 * 3 + ii];
                    const p2 = element_node_coords[2 * 3 + ii];
                    const m01 = element_node_coords[3 * 3 + ii];
                    const m12 = element_node_coords[4 * 3 + ii];
                    const m20 = element_node_coords[5 * 3 + ii];
                    const net = [6]F{
                        p0,
                        p1,
                        p2,
                        2.0 * m01 - 0.5 * (p0 + p1),
                        2.0 * m12 - 0.5 * (p1 + p2),
                        2.0 * m20 - 0.5 * (p2 + p0),
                    };
                    var lo: F = std.math.inf(F);
                    var hi: F = -std.math.inf(F);
                    subdivTri6Axis(net, subdivs, &lo, &hi);
                    self.corner_min[ii] = @min(self.corner_min[ii], lo);
                    self.corner_max[ii] = @max(self.corner_max[ii], hi);
                }
            },
            .quad8, .quad9 => {
                for (0..3) |ii| {
                    const p0 = element_node_coords[0 * 3 + ii];
                    const p1 = element_node_coords[1 * 3 + ii];
                    const p2 = element_node_coords[2 * 3 + ii];
                    const p3 = element_node_coords[3 * 3 + ii];
                    const m01 = element_node_coords[4 * 3 + ii];
                    const m12 = element_node_coords[5 * 3 + ii];
                    const m23 = element_node_coords[6 * 3 + ii];
                    const m30 = element_node_coords[7 * 3 + ii];

                    const c01 = 2.0 * m01 - 0.5 * (p0 + p1);
                    const c12 = 2.0 * m12 - 0.5 * (p1 + p2);
                    const c23 = 2.0 * m23 - 0.5 * (p2 + p3);
                    const c30 = 2.0 * m30 - 0.5 * (p3 + p0);
                    const sum_p = p0 + p1 + p2 + p3;
                    const sum_m = m01 + m12 + m23 + m30;
                    const b11 = if (elem_type == .quad9)
                        4.0 * element_node_coords[8 * 3 + ii] - sum_m + 0.25 * sum_p
                    else
                        sum_m - 0.75 * sum_p;

                    const patch = [3][3]F{
                        .{ p0, c01, p1 },
                        .{ c30, b11, c12 },
                        .{ p3, c23, p2 },
                    };
                    var lo: F = std.math.inf(F);
                    var hi: F = -std.math.inf(F);
                    subdivQuadAxis(patch, subdivs, &lo, &hi);
                    self.corner_min[ii] = @min(self.corner_min[ii], lo);
                    self.corner_max[ii] = @max(self.corner_max[ii], hi);
                }
            },
            else => unreachable,
        }
    }

    fn subdivTri6Axis(net: [6]F, depth: u8, lo: *F, hi: *F) void {
        if (depth == 0) {
            for (net) |val| {
                lo.* = @min(lo.*, val);
                hi.* = @max(hi.*, val);
            }
            return;
        }
        const b200 = net[0];
        const b020 = net[1];
        const b002 = net[2];
        const b110 = net[3];
        const b011 = net[4];
        const b101 = net[5];

        const m01 = 0.5 * (b200 + b110);
        const m10 = 0.5 * (b110 + b020);
        const e01 = 0.5 * (m01 + m10);

        const m12 = 0.5 * (b020 + b011);
        const m21 = 0.5 * (b011 + b002);
        const e12 = 0.5 * (m12 + m21);

        const m20 = 0.5 * (b002 + b101);
        const m02 = 0.5 * (b101 + b200);
        const e20 = 0.5 * (m20 + m02);

        const q0 = 0.5 * (b110 + b101);
        const q1 = 0.5 * (b110 + b011);
        const q2 = 0.5 * (b011 + b101);

        const next = depth - 1;
        subdivTri6Axis(.{ b200, e01, e20, m01, q0, m02 }, next, lo, hi);
        subdivTri6Axis(.{ e01, b020, e12, m10, m12, q1 }, next, lo, hi);
        subdivTri6Axis(.{ e20, e12, b002, q2, m21, m20 }, next, lo, hi);
        subdivTri6Axis(.{ e01, e12, e20, q1, q2, q0 }, next, lo, hi);
    }

    fn splitQuad1D(p0: F, p1: F, p2: F) struct { left: [3]F, right: [3]F } {
        const a = 0.5 * (p0 + p1);
        const b = 0.5 * (p1 + p2);
        const mid = 0.5 * (a + b);
        return .{
            .left = .{ p0, a, mid },
            .right = .{ mid, b, p2 },
        };
    }

    fn subdivQuadAxis(patch: [3][3]F, depth: u8, lo: *F, hi: *F) void {
        if (depth == 0) {
            for (0..3) |rr| {
                for (0..3) |cc| {
                    lo.* = @min(lo.*, patch[rr][cc]);
                    hi.* = @max(hi.*, patch[rr][cc]);
                }
            }
            return;
        }
        var left_h: [3][3]F = undefined;
        var right_h: [3][3]F = undefined;
        for (0..3) |rr| {
            const sp = splitQuad1D(patch[rr][0], patch[rr][1], patch[rr][2]);
            left_h[rr] = sp.left;
            right_h[rr] = sp.right;
        }

        var q00: [3][3]F = undefined;
        var q01: [3][3]F = undefined;
        var q10: [3][3]F = undefined;
        var q11: [3][3]F = undefined;
        for (0..3) |cc| {
            const sp_l = splitQuad1D(left_h[0][cc], left_h[1][cc], left_h[2][cc]);
            const sp_r = splitQuad1D(right_h[0][cc], right_h[1][cc], right_h[2][cc]);
            for (0..3) |rr| {
                q00[rr][cc] = sp_l.left[rr];
                q01[rr][cc] = sp_l.right[rr];
                q10[rr][cc] = sp_r.left[rr];
                q11[rr][cc] = sp_r.right[rr];
            }
        }

        const next = depth - 1;
        subdivQuadAxis(q00, next, lo, hi);
        subdivQuadAxis(q01, next, lo, hi);
        subdivQuadAxis(q10, next, lo, hi);
        subdivQuadAxis(q11, next, lo, hi);
    }

    pub fn expandToIncludePoint(self: *AABB, point: [3]F) void {
        for (0..3) |ii| {
            self.corner_min[ii] = @min(self.corner_min[ii], point[ii]);
            self.corner_max[ii] = @max(self.corner_max[ii], point[ii]);
        }
    }

    pub fn expandToIncludeAABB(self: *AABB, other: AABB) void {
        for (0..3) |ii| {
            self.corner_min[ii] = @min(self.corner_min[ii], other.corner_min[ii]);
            self.corner_max[ii] = @max(self.corner_max[ii], other.corner_max[ii]);
        }
    }

    pub inline fn axisExtent(self: AABB, axis: usize) F {
        const diff = self.corner_max[axis] - self.corner_min[axis];
        return if (diff < 0.0) 0.0 else diff;
    }

    pub inline fn surfaceArea(self: AABB) F {
        const dx = self.axisExtent(0);
        const dy = self.axisExtent(1);
        const dz = self.axisExtent(2);
        return 2.0 * (dz * dy + dy * dx + dz * dx);
    }

    pub fn expand(self: *AABB, relative_buffer: F, minimum_buffer: F) void {
        const dx = self.corner_max[0] - self.corner_min[0];
        const dy = self.corner_max[1] - self.corner_min[1];
        const dz = self.corner_max[2] - self.corner_min[2];
        const max_extent = @max(dx, @max(dy, dz));
        const buffer = @max(relative_buffer * max_extent, minimum_buffer);
        for (0..3) |ii| {
            self.corner_min[ii] -= buffer;
            self.corner_max[ii] += buffer;
        }
    }
};

pub const BlasNode = struct {
    bounding_box: AABB align(bvh_node_align) = .{},
    /// Leaf (`element_count > 0`): offset (in elements) into `Blas.leaf_*`.
    /// Internal (`element_count == 0`): left child index (`right = left + 1`).
    first_child_or_elem: u32 = 0,
    /// `0` => internal node; `> 0` => leaf element count.
    element_count: u32 = 0,

    pub inline fn isLeaf(self: BlasNode) bool {
        return self.element_count > 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(BlasNode) == bvh_node_align);
}

pub const Blas = struct {
    tree_nodes: []BlasNode,
    /// Reordered leaf-contiguous nodal coordinates `[total_elems * nodes_per_elem * 3]`.
    leaf_coords: []F,
    /// Reordered leaf-contiguous nodal normals `[total_elems * nodes_per_elem * 3]`.
    leaf_normals: []F,
    /// Reordered leaf-contiguous solid colors `[total_elems * 3]` or UVs
    /// `[total_elems * nodes_per_elem * 2]`.
    leaf_attrs: []F,
    /// SIMD SoA packed TRI3 leaves (empty when `simd_leaf == .off` or non-TRI3).
    leaf_tri3_packs: []bvh_simd.Tri3LeafPack = &.{},
    /// SIMD SoA packed QUAD4 leaves (empty when `simd_leaf == .off` or non-QUAD4).
    leaf_quad4_packs: []bvh_simd.Quad4LeafPack = &.{},
    bounding_box: AABB,
    element_type: meshtypes.ElementType,
    surface_type: types.SurfaceType,
    material: types.MaterialType,
    object_type: types.ObjectType,
    texture: types.Texture,
    refractive_index: F,
    thickness: F,
    priority: i32,
    blas_idx: i32,

    pub fn deinit(self: *Blas, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.tree_nodes);
        if (self.leaf_coords.len > 0) {
            outer_alloc.free(self.leaf_coords);
        }
        outer_alloc.free(self.leaf_normals);
        outer_alloc.free(self.leaf_attrs);
        if (self.leaf_tri3_packs.len > 0) {
            outer_alloc.free(self.leaf_tri3_packs);
        }
        if (self.leaf_quad4_packs.len > 0) {
            outer_alloc.free(self.leaf_quad4_packs);
        }
    }
};

pub const TlasNode = struct {
    bounding_box: AABB align(bvh_node_align) = .{},
    /// Leaf (`blas_count > 0`): first BLAS index in `Tlas.blases`.
    /// Internal (`blas_count == 0`): left child index (`right = left + 1`).
    first_child_or_blas: u32 = 0,
    /// `0` => internal node; `> 0` => leaf BLAS count.
    blas_count: u32 = 0,

    pub inline fn isLeaf(self: TlasNode) bool {
        return self.blas_count > 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(TlasNode) == bvh_node_align);
}

pub const Tlas = struct {
    blases: []Blas,
    tlas_nodes: []TlasNode,

    pub fn deinit(self: *Tlas, outer_alloc: std.mem.Allocator) void {
        for (self.blases) |*blas| {
            blas.deinit(outer_alloc);
        }
        outer_alloc.free(self.blases);
        outer_alloc.free(self.tlas_nodes);
    }
};

const Bin = struct {
    bounding_box: AABB = .{},
    element_count: usize = 0,
};

const BuildTask = struct {
    element_count: usize,
    node_idx: usize,
    min_element_idx: usize,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn buildAccelerationStructures(
    outer_alloc: std.mem.Allocator,
    scene: *const types.SceneDescriptor,
    frame_idx: usize,
) !Tlas {
    return buildAccelerationStructuresWithExecutor(
        outer_alloc,
        null,
        scene,
        frame_idx,
        .{},
    );
}

pub fn buildAccelerationStructuresWithExecutor(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*parachunkexec.ParaChunkExecutor,
    scene: *const types.SceneDescriptor,
    frame_idx: usize,
    bvh_cfg: types.BvhConfig,
) !Tlas {
    return buildAccelerationStructuresWithThreshold(
        outer_alloc,
        chunk_exec,
        scalingpolicy.bvh_parallel_elem_threshold,
        scene,
        frame_idx,
        bvh_cfg,
    );
}

pub fn buildAccelerationStructuresWithThreshold(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*parachunkexec.ParaChunkExecutor,
    min_parallel_elems: usize,
    scene: *const types.SceneDescriptor,
    frame_idx: usize,
    bvh_cfg: types.BvhConfig,
) !Tlas {
    if (scene.meshes.len > max_bvh_primitives) {
        return error.TooManyMeshes;
    }
    for (scene.meshes) |mesh| {
        if (mesh.element_count > max_bvh_primitives) {
            return error.TooManyElements;
        }
    }

    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const mesh_count = scene.meshes.len;
    var temp_blases = try local_alloc.alloc(Blas, mesh_count);
    var built_count: usize = 0;
    errdefer {
        for (0..built_count) |ii| {
            temp_blases[ii].deinit(outer_alloc);
        }
    }

    var blas_aabbs = try local_alloc.alloc(AABB, mesh_count);
    var blas_centroids = try local_alloc.alloc([3]F, mesh_count);
    var blas_indices = try local_alloc.alloc(usize, mesh_count);

    for (scene.meshes, 0..) |mesh, mm| {
        temp_blases[mm] = try buildSingleBlas(
            outer_alloc,
            local_alloc,
            chunk_exec,
            min_parallel_elems,
            &mesh,
            frame_idx,
            @intCast(mm),
            bvh_cfg,
        );
        built_count += 1;
        blas_aabbs[mm] = temp_blases[mm].bounding_box;
        blas_centroids[mm] = computeBoxCentroid(blas_aabbs[mm]);
        blas_indices[mm] = mm;
    }

    var tlas_nodes_list: std.ArrayList(TlasNode) = .empty;
    defer tlas_nodes_list.deinit(local_alloc);

    try buildTlasNodes(
        local_alloc,
        blas_centroids,
        blas_aabbs,
        blas_indices,
        &tlas_nodes_list,
    );

    const blases_out = try outer_alloc.alloc(Blas, mesh_count);
    errdefer outer_alloc.free(blases_out);

    for (0..mesh_count) |ii| {
        const orig_idx = blas_indices[ii];
        blases_out[ii] = temp_blases[orig_idx];
        blases_out[ii].blas_idx = @intCast(ii);
    }

    const tlas_nodes_out = try outer_alloc.dupe(TlasNode, tlas_nodes_list.items);
    return .{
        .blases = blases_out,
        .tlas_nodes = tlas_nodes_out,
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

fn computeElementCentroid(
    element_coords: []const F,
    nodes_per_elem: usize,
) [3]F {
    var sum = [3]F{ 0.0, 0.0, 0.0 };
    for (0..nodes_per_elem) |nn| {
        const base = nn * types.node_coords_dim;
        sum[0] += element_coords[base + 0];
        sum[1] += element_coords[base + 1];
        sum[2] += element_coords[base + 2];
    }
    const inv_n: F = 1.0 / @as(F, @floatFromInt(nodes_per_elem));
    return .{ sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n };
}

fn computeBoxCentroid(box: AABB) [3]F {
    return .{
        0.5 * (box.corner_min[0] + box.corner_max[0]),
        0.5 * (box.corner_min[1] + box.corner_max[1]),
        0.5 * (box.corner_min[2] + box.corner_max[2]),
    };
}

fn createNodeAABB(
    aabbs: []const AABB,
    indices: []const usize,
    min_idx: usize,
    count: usize,
) AABB {
    var box = AABB.initEmpty();
    for (min_idx..(min_idx + count)) |ii| {
        box.expandToIncludeAABB(aabbs[indices[ii]]);
    }
    return box;
}

fn sahCostFull(
    left_count: usize,
    right_count: usize,
    left_bounds: AABB,
    right_bounds: AABB,
    parent_bounds: AABB,
) F {
    const cost_traversal: F = 1.0;
    const cost_intersection: F = 2.0;
    const area_parent = parent_bounds.surfaceArea();
    const area_left = left_bounds.surfaceArea();
    const area_right = right_bounds.surfaceArea();
    const left_f: F = @floatFromInt(left_count);
    const right_f: F = @floatFromInt(right_count);
    return cost_traversal + cost_intersection *
        ((area_left / area_parent) * left_f + (area_right / area_parent) * right_f);
}

fn binnedSahSplit(
    task: BuildTask,
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []const usize,
    out_split_axis: *usize,
    out_split_pos: *F,
) bool {
    if (task.element_count <= 2) {
        return false;
    }

    const end_idx = task.min_element_idx + task.element_count;
    var centroid_bounds = AABB.initEmpty();
    for (task.min_element_idx..end_idx) |ii| {
        centroid_bounds.expandToIncludePoint(centroids[indices[ii]]);
    }

    var best_axis: usize = 0;
    var axis_extent = centroid_bounds.axisExtent(0);
    for (1..3) |ax| {
        const ext = centroid_bounds.axisExtent(ax);
        if (ext > axis_extent) {
            best_axis = ax;
            axis_extent = ext;
        }
    }
    out_split_axis.* = best_axis;

    if (axis_extent == 0.0) {
        out_split_pos.* = centroid_bounds.corner_min[best_axis];
        return true;
    }

    var bins: [num_sah_bins]Bin = @splat(.{});
    const inv_extent: F = 1.0 / axis_extent;
    const bins_f: F = @floatFromInt(num_sah_bins);

    for (task.min_element_idx..end_idx) |ii| {
        const elem_idx = indices[ii];
        const t_val = (centroids[elem_idx][best_axis] -
            centroid_bounds.corner_min[best_axis]) * inv_extent;
        var bin_id: usize = @intFromFloat(@max(@as(F, 0.0), t_val * bins_f));
        if (bin_id >= num_sah_bins) {
            bin_id = num_sah_bins - 1;
        }
        bins[bin_id].element_count += 1;
        bins[bin_id].bounding_box.expandToIncludeAABB(aabbs[elem_idx]);
    }

    var left_count: [num_sah_bins]usize = undefined;
    var right_count: [num_sah_bins]usize = undefined;
    var left_bounds: [num_sah_bins]AABB = undefined;
    var right_bounds: [num_sah_bins]AABB = undefined;

    var acc_left_box = AABB.initEmpty();
    var acc_left_count: usize = 0;
    for (0..num_sah_bins) |ii| {
        if (bins[ii].element_count > 0) {
            acc_left_box.expandToIncludeAABB(bins[ii].bounding_box);
        }
        acc_left_count += bins[ii].element_count;
        left_bounds[ii] = acc_left_box;
        left_count[ii] = acc_left_count;
    }

    var acc_right_box = AABB.initEmpty();
    var acc_right_count: usize = 0;
    var rev: usize = num_sah_bins;
    while (rev > 0) {
        rev -= 1;
        if (bins[rev].element_count > 0) {
            acc_right_box.expandToIncludeAABB(bins[rev].bounding_box);
        }
        acc_right_count += bins[rev].element_count;
        right_bounds[rev] = acc_right_box;
        right_count[rev] = acc_right_count;
    }

    var best_cost = std.math.inf(F);
    var best_split_bin: ?usize = null;
    const parent_aabb = createNodeAABB(
        aabbs,
        indices,
        task.min_element_idx,
        task.element_count,
    );

    for (0..(num_sah_bins - 1)) |ii| {
        const l_size = left_count[ii];
        const r_size = right_count[ii + 1];
        if (l_size == 0 or r_size == 0) continue;
        const cost = sahCostFull(
            l_size,
            r_size,
            left_bounds[ii],
            right_bounds[ii + 1],
            parent_aabb,
        );
        if (cost < best_cost) {
            best_cost = cost;
            best_split_bin = ii;
        }
    }

    if (best_split_bin) |split_bin| {
        const bin_width = axis_extent / bins_f;
        const split_idx_f: F = @floatFromInt(split_bin + 1);
        out_split_pos.* = centroid_bounds.corner_min[best_axis] + bin_width * split_idx_f;
        return true;
    }

    out_split_pos.* = centroid_bounds.corner_min[best_axis] + axis_extent * 0.5;
    return true;
}

fn splitBvhNode(
    task: BuildTask,
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []usize,
    out_left_count: *usize,
) bool {
    var split_axis: usize = 0;
    var split_pos: F = 0.0;
    if (!binnedSahSplit(task, centroids, aabbs, indices, &split_axis, &split_pos)) {
        return false;
    }

    const begin = task.min_element_idx;
    var end = begin + task.element_count;
    var mid = begin;

    while (mid < end) {
        const elem_idx = indices[mid];
        if (centroids[elem_idx][split_axis] < split_pos) {
            mid += 1;
        } else {
            end -= 1;
            std.mem.swap(usize, &indices[mid], &indices[end]);
        }
    }

    const left_count = mid - begin;
    const right_count = task.element_count - left_count;
    out_left_count.* = left_count;
    if (left_count == 0 or right_count == 0) {
        return false;
    }
    return true;
}

fn initElementRangeComptime(
    comptime elem_type: meshtypes.ElementType,
    comptime strat: types.HighOrdAabbStrat,
    bezier_subdivs: u8,
    coords: []const F,
    frame_coord_base: usize,
    range_start: usize,
    range_end: usize,
    elem_aabbs: []AABB,
    elem_centroids: [][3]F,
    elem_indices: []usize,
) AABB {
    const nodes_per_elem = comptime elem_type.nodesPerElem();
    const coords_per_elem = nodes_per_elem * types.node_coords_dim;
    const is_high_order = comptime switch (elem_type) {
        .tri3, .quad4 => false,
        .tri6, .quad8, .quad9 => true,
    };
    const rel_buffer: F = if (is_high_order and strat == .expand) 0.1 else 0.0;

    var local_box = AABB.initEmpty();
    for (range_start..range_end) |ee| {
        const start = frame_coord_base + ee * coords_per_elem;
        const elem_slice = coords[start .. start + coords_per_elem];
        var box = AABB.initEmpty();
        if (comptime is_high_order and strat == .bezier) {
            AABB.buildForElementBezierSubdiv(elem_type, &box, elem_slice, bezier_subdivs);
            box.expand(0.0, buildconfig.tol.aabb_min_buffer);
        } else {
            box.buildForElement(elem_slice, nodes_per_elem);
            box.expand(rel_buffer, buildconfig.tol.aabb_min_buffer);
        }
        elem_aabbs[ee] = box;
        elem_centroids[ee] = computeElementCentroid(elem_slice, nodes_per_elem);
        elem_indices[ee] = ee;
        local_box.expandToIncludeAABB(box);
    }
    return local_box;
}

fn initElementRange(
    elem_type: meshtypes.ElementType,
    bvh_cfg: types.BvhConfig,
    coords: []const F,
    frame_coord_base: usize,
    range_start: usize,
    range_end: usize,
    elem_aabbs: []AABB,
    elem_centroids: [][3]F,
    elem_indices: []usize,
) AABB {
    return switch (elem_type) {
        inline else => |et| switch (bvh_cfg.highord_aabb_strat) {
            inline else => |st| initElementRangeComptime(
                et,
                st,
                bvh_cfg.bezier_subdivs,
                coords,
                frame_coord_base,
                range_start,
                range_end,
                elem_aabbs,
                elem_centroids,
                elem_indices,
            ),
        },
    };
}

pub fn buildSingleBlas(
    outer_alloc: std.mem.Allocator,
    local_alloc: std.mem.Allocator,
    chunk_exec: ?*parachunkexec.ParaChunkExecutor,
    min_parallel_elems: usize,
    mesh: *const types.MeshDescriptor,
    frame_idx: usize,
    blas_idx: i32,
    bvh_cfg: types.BvhConfig,
) !Blas {
    const elem_count = mesh.element_count;
    const req_workers: u16 = if (chunk_exec) |exec|
        @intCast(@min(exec.workers_num, std.math.maxInt(u16)))
    else
        1;
    const bvh_workers: usize = if (req_workers <= 1 or elem_count < min_parallel_elems)
        1
    else
        @as(usize, req_workers);
    if (bvh_workers > 1) {
        return buildSingleBlasParallel(
            outer_alloc,
            local_alloc,
            chunk_exec.?,
            bvh_workers,
            mesh,
            frame_idx,
            blas_idx,
            bvh_cfg,
        );
    }

    return buildSingleBlasSerial(
        outer_alloc,
        local_alloc,
        mesh,
        frame_idx,
        blas_idx,
        bvh_cfg,
    );
}

fn buildSingleBlasSerial(
    outer_alloc: std.mem.Allocator,
    local_alloc: std.mem.Allocator,
    mesh: *const types.MeshDescriptor,
    frame_idx: usize,
    blas_idx: i32,
    bvh_cfg: types.BvhConfig,
) !Blas {
    const elem_count = mesh.element_count;
    const nodes_per_elem = mesh.element_type.nodesPerElem();
    const coords_per_elem = nodes_per_elem * types.node_coords_dim;
    const frame_coord_stride = elem_count * coords_per_elem;
    const frame_coord_base = frame_idx * frame_coord_stride;

    const elem_aabbs = try local_alloc.alloc(AABB, elem_count);
    const elem_centroids = try local_alloc.alloc([3]F, elem_count);
    const elem_indices = try local_alloc.alloc(usize, elem_count);
    const mesh_aabb = initElementRange(
        mesh.element_type,
        bvh_cfg,
        mesh.coordinates,
        frame_coord_base,
        0,
        elem_count,
        elem_aabbs,
        elem_centroids,
        elem_indices,
    );

    var nodes_list: std.ArrayList(BlasNode) = .empty;
    var node_min_idx: std.ArrayList(usize) = .empty;
    var stack: std.ArrayList(BuildTask) = .empty;

    try nodes_list.ensureTotalCapacity(local_alloc, elem_count * 2);
    try node_min_idx.ensureTotalCapacity(local_alloc, elem_count * 2);

    try nodes_list.append(local_alloc, .{
        .bounding_box = createNodeAABB(elem_aabbs, elem_indices, 0, elem_count),
        .first_child_or_elem = 0,
        .element_count = @intCast(elem_count),
    });
    try node_min_idx.append(local_alloc, 0);
    try stack.append(local_alloc, .{
        .element_count = elem_count,
        .node_idx = 0,
        .min_element_idx = 0,
    });

    const max_leaf_elems = bvh_simd.leafMaxElements(mesh.element_type);
    while (stack.items.len > 0) {
        const task = stack.pop().?;
        const node_idx = task.node_idx;
        const min_elem = task.min_element_idx;
        const count = task.element_count;

        if (count <= max_leaf_elems) {
            nodes_list.items[node_idx].element_count = @intCast(count);
            nodes_list.items[node_idx].bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                min_elem,
                count,
            );
            continue;
        }

        var left_count: usize = 0;
        if (!splitBvhNode(task, elem_centroids, elem_aabbs, elem_indices, &left_count)) {
            nodes_list.items[node_idx].element_count = @intCast(count);
            nodes_list.items[node_idx].bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                min_elem,
                count,
            );
            continue;
        }

        const left_child_idx = nodes_list.items.len;
        const right_child_idx = left_child_idx + 1;
        const right_count = count - left_count;
        const right_min_elem = min_elem + left_count;

        try node_min_idx.append(local_alloc, min_elem);
        try node_min_idx.append(local_alloc, right_min_elem);

        try nodes_list.append(local_alloc, .{
            .bounding_box = createNodeAABB(elem_aabbs, elem_indices, min_elem, left_count),
            .first_child_or_elem = 0,
            .element_count = @intCast(left_count),
        });
        try nodes_list.append(local_alloc, .{
            .bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                right_min_elem,
                right_count,
            ),
            .first_child_or_elem = 0,
            .element_count = @intCast(right_count),
        });

        nodes_list.items[node_idx].first_child_or_elem = @intCast(left_child_idx);
        nodes_list.items[node_idx].element_count = 0;

        try stack.append(local_alloc, .{
            .element_count = right_count,
            .node_idx = right_child_idx,
            .min_element_idx = right_min_elem,
        });
        try stack.append(local_alloc, .{
            .element_count = left_count,
            .node_idx = left_child_idx,
            .min_element_idx = min_elem,
        });
    }

    const attrs_per_elem: usize = switch (mesh.surface_type) {
        .solid_color => types.node_coords_dim,
        .texture => nodes_per_elem * types.uv_coords_dim,
    };

    const tree_nodes = try outer_alloc.dupe(BlasNode, nodes_list.items);
    errdefer outer_alloc.free(tree_nodes);

    const use_simd_leaf = bvh_simd.usesSimdLeaf(mesh.element_type);
    const need_leaf_coords = !use_simd_leaf or mesh.element_type != .tri3;
    const leaf_coords: []F = if (need_leaf_coords)
        try outer_alloc.alloc(F, elem_count * coords_per_elem)
    else
        &.{};
    errdefer if (leaf_coords.len > 0) outer_alloc.free(leaf_coords);

    const leaf_normals = try outer_alloc.alloc(F, elem_count * coords_per_elem);
    errdefer outer_alloc.free(leaf_normals);

    const leaf_attrs = try outer_alloc.alloc(F, elem_count * attrs_per_elem);
    errdefer outer_alloc.free(leaf_attrs);

    var total_packs: usize = 0;
    if (use_simd_leaf) {
        for (tree_nodes) |node| {
            if (node.isLeaf()) {
                total_packs += bvh_simd.packsForLeaf(node.element_count);
            }
        }
    }

    const leaf_tri3_packs: []bvh_simd.Tri3LeafPack = if (use_simd_leaf and
        mesh.element_type == .tri3)
        try outer_alloc.alloc(bvh_simd.Tri3LeafPack, total_packs)
    else
        &.{};
    errdefer if (leaf_tri3_packs.len > 0) outer_alloc.free(leaf_tri3_packs);

    const leaf_quad4_packs: []bvh_simd.Quad4LeafPack = if (use_simd_leaf and
        mesh.element_type == .quad4)
        try outer_alloc.alloc(bvh_simd.Quad4LeafPack, total_packs)
    else
        &.{};
    errdefer if (leaf_quad4_packs.len > 0) outer_alloc.free(leaf_quad4_packs);

    const frame_color_base = frame_idx * elem_count * types.node_coords_dim;
    var cursor_elem: usize = 0;
    var cursor_pack: usize = 0;
    for (tree_nodes, 0..) |*node, ni| {
        if (!node.isLeaf()) continue;
        const min_elem = node_min_idx.items[ni];
        const leaf_count: usize = node.element_count;
        if (use_simd_leaf) {
            const pack_cnt = bvh_simd.packsForLeaf(leaf_count);
            node.first_child_or_elem = @intCast(cursor_pack);
            if (mesh.element_type == .tri3) {
                bvh_simd.packTri3Leaf(
                    mesh.coordinates,
                    elem_indices,
                    frame_coord_base,
                    min_elem,
                    leaf_count,
                    cursor_elem,
                    leaf_tri3_packs[cursor_pack .. cursor_pack + pack_cnt],
                );
            } else {
                bvh_simd.packQuad4Leaf(
                    mesh.coordinates,
                    elem_indices,
                    frame_coord_base,
                    min_elem,
                    leaf_count,
                    cursor_elem,
                    leaf_quad4_packs[cursor_pack .. cursor_pack + pack_cnt],
                );
            }
            cursor_pack += pack_cnt;
        } else {
            node.first_child_or_elem = @intCast(cursor_elem);
        }

        for (0..leaf_count) |ll| {
            const orig_elem = elem_indices[min_elem + ll];
            const dst_coord = (cursor_elem + ll) * coords_per_elem;
            const src_coord = frame_coord_base + orig_elem * coords_per_elem;
            if (need_leaf_coords) {
                @memcpy(
                    leaf_coords[dst_coord .. dst_coord + coords_per_elem],
                    mesh.coordinates[src_coord .. src_coord + coords_per_elem],
                );
            }
            @memcpy(
                leaf_normals[dst_coord .. dst_coord + coords_per_elem],
                mesh.normals[src_coord .. src_coord + coords_per_elem],
            );

            const dst_attr = (cursor_elem + ll) * attrs_per_elem;
            switch (mesh.surface_type) {
                .solid_color => {
                    const src_col = frame_color_base + orig_elem * types.node_coords_dim;
                    @memcpy(
                        leaf_attrs[dst_attr .. dst_attr + types.node_coords_dim],
                        mesh.colors[src_col .. src_col + types.node_coords_dim],
                    );
                },
                .texture => {
                    const src_uv = orig_elem * attrs_per_elem;
                    @memcpy(
                        leaf_attrs[dst_attr .. dst_attr + attrs_per_elem],
                        mesh.uvs[src_uv .. src_uv + attrs_per_elem],
                    );
                },
            }
        }
        cursor_elem += leaf_count;
    }

    return .{
        .tree_nodes = tree_nodes,
        .leaf_coords = leaf_coords,
        .leaf_normals = leaf_normals,
        .leaf_attrs = leaf_attrs,
        .leaf_tri3_packs = leaf_tri3_packs,
        .leaf_quad4_packs = leaf_quad4_packs,
        .bounding_box = mesh_aabb,
        .element_type = mesh.element_type,
        .surface_type = mesh.surface_type,
        .material = mesh.material,
        .object_type = mesh.object_type,
        .texture = mesh.texture,
        .refractive_index = mesh.refractive_index,
        .thickness = mesh.thickness,
        .priority = mesh.priority,
        .blas_idx = blas_idx,
    };
}

fn buildSubtreeIntoSlice(
    root_task: BuildTask,
    max_leaf_elems: usize,
    elem_centroids: []const [3]F,
    elem_aabbs: []const AABB,
    elem_indices: []usize,
    out_nodes: []BlasNode,
    out_min_idx: []usize,
) usize {
    out_nodes[0] = .{
        .bounding_box = createNodeAABB(
            elem_aabbs,
            elem_indices,
            root_task.min_element_idx,
            root_task.element_count,
        ),
        .first_child_or_elem = 0,
        .element_count = @intCast(root_task.element_count),
    };
    out_min_idx[0] = root_task.min_element_idx;
    var node_len: usize = 1;

    var stack: [256]BuildTask = undefined;
    var stack_len: usize = 1;
    stack[0] = .{
        .element_count = root_task.element_count,
        .node_idx = 0,
        .min_element_idx = root_task.min_element_idx,
    };

    while (stack_len > 0) {
        stack_len -= 1;
        const task = stack[stack_len];
        const node_idx = task.node_idx;
        const min_elem = task.min_element_idx;
        const count = task.element_count;

        if (count <= max_leaf_elems or stack_len + 2 > stack.len) {
            out_nodes[node_idx].element_count = @intCast(count);
            out_nodes[node_idx].bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                min_elem,
                count,
            );
            continue;
        }

        var left_count: usize = 0;
        if (!splitBvhNode(task, elem_centroids, elem_aabbs, elem_indices, &left_count)) {
            out_nodes[node_idx].element_count = @intCast(count);
            out_nodes[node_idx].bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                min_elem,
                count,
            );
            continue;
        }

        const left_child_idx = node_len;
        const right_child_idx = left_child_idx + 1;
        node_len += 2;
        const right_count = count - left_count;
        const right_min_elem = min_elem + left_count;

        out_min_idx[left_child_idx] = min_elem;
        out_min_idx[right_child_idx] = right_min_elem;

        out_nodes[left_child_idx] = .{
            .bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                min_elem,
                left_count,
            ),
            .first_child_or_elem = 0,
            .element_count = @intCast(left_count),
        };
        out_nodes[right_child_idx] = .{
            .bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                right_min_elem,
                right_count,
            ),
            .first_child_or_elem = 0,
            .element_count = @intCast(right_count),
        };

        out_nodes[node_idx].first_child_or_elem = @intCast(left_child_idx);
        out_nodes[node_idx].element_count = 0;

        stack[stack_len] = .{
            .element_count = right_count,
            .node_idx = right_child_idx,
            .min_element_idx = right_min_elem,
        };
        stack_len += 1;
        stack[stack_len] = .{
            .element_count = left_count,
            .node_idx = left_child_idx,
            .min_element_idx = min_elem,
        };
        stack_len += 1;
    }

    return node_len;
}

fn buildSingleBlasParallel(
    outer_alloc: std.mem.Allocator,
    local_alloc: std.mem.Allocator,
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    bvh_workers: usize,
    mesh: *const types.MeshDescriptor,
    frame_idx: usize,
    blas_idx: i32,
    bvh_cfg: types.BvhConfig,
) !Blas {
    const elem_count = mesh.element_count;
    const nodes_per_elem = mesh.element_type.nodesPerElem();
    const coords_per_elem = nodes_per_elem * types.node_coords_dim;
    const frame_coord_stride = elem_count * coords_per_elem;
    const frame_coord_base = frame_idx * frame_coord_stride;

    const elem_aabbs = try local_alloc.alloc(AABB, elem_count);
    const elem_centroids = try local_alloc.alloc([3]F, elem_count);
    const elem_indices = try local_alloc.alloc(usize, elem_count);
    const worker_aabbs = try local_alloc.alloc(AABB, bvh_workers);
    for (worker_aabbs) |*box| {
        box.* = AABB.initEmpty();
    }

    const InitElemsCtx = struct {
        coords: []const F,
        frame_coord_base: usize,
        elem_type: meshtypes.ElementType,
        bvh_cfg: types.BvhConfig,
        elem_aabbs: []AABB,
        elem_centroids: [][3]F,
        elem_indices: []usize,
        worker_aabbs: []AABB,
    };
    const InitElemsAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            const ctx: *const InitElemsCtx = @ptrCast(@alignCast(ctx_ptr));
            ctx.worker_aabbs[chunk_idx] = initElementRange(
                ctx.elem_type,
                ctx.bvh_cfg,
                ctx.coords,
                ctx.frame_coord_base,
                range_start,
                range_end,
                ctx.elem_aabbs,
                ctx.elem_centroids,
                ctx.elem_indices,
            );
        }
    };

    var init_ctx = InitElemsCtx{
        .coords = mesh.coordinates,
        .frame_coord_base = frame_coord_base,
        .elem_type = mesh.element_type,
        .bvh_cfg = bvh_cfg,
        .elem_aabbs = elem_aabbs,
        .elem_centroids = elem_centroids,
        .elem_indices = elem_indices,
        .worker_aabbs = worker_aabbs,
    };
    parachunkexec.runStaticRange(
        chunk_exec,
        @ptrCast(&init_ctx),
        InitElemsAdapter.run,
        elem_count,
        scalingpolicy.bvhChunkSize(elem_count, bvh_workers),
    );

    var mesh_aabb = AABB.initEmpty();
    for (worker_aabbs) |box| {
        mesh_aabb.expandToIncludeAABB(box);
    }

    // Stage 2A: Serial shallow top-of-tree frontier split (largest-first for balance).
    const target_subtrees = scalingpolicy.bvhFrontierTarget(bvh_workers, elem_count);
    var top_nodes: std.ArrayList(BlasNode) = .empty;
    var top_min_idx: std.ArrayList(usize) = .empty;
    var frontier: std.ArrayList(BuildTask) = .empty;

    try top_nodes.ensureTotalCapacity(local_alloc, target_subtrees * 2);
    try top_min_idx.ensureTotalCapacity(local_alloc, target_subtrees * 2);
    try frontier.ensureTotalCapacity(local_alloc, target_subtrees + 2);

    try top_nodes.append(local_alloc, .{
        .bounding_box = mesh_aabb,
        .first_child_or_elem = 0,
        .element_count = @intCast(elem_count),
    });
    try top_min_idx.append(local_alloc, 0);
    try frontier.append(local_alloc, .{
        .element_count = elem_count,
        .node_idx = 0,
        .min_element_idx = 0,
    });

    const max_leaf_elems = bvh_simd.leafMaxElements(mesh.element_type);
    while (frontier.items.len < target_subtrees) {
        var best_idx: ?usize = null;
        var best_count: usize = max_leaf_elems;
        for (frontier.items, 0..) |item, ii| {
            if (item.element_count > best_count) {
                best_count = item.element_count;
                best_idx = ii;
            }
        }
        const pick_idx = best_idx orelse break;
        const task = frontier.swapRemove(pick_idx);

        var left_count: usize = 0;
        if (!splitBvhNode(task, elem_centroids, elem_aabbs, elem_indices, &left_count)) {
            top_nodes.items[task.node_idx].element_count = @intCast(task.element_count);
            top_nodes.items[task.node_idx].bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                task.min_element_idx,
                task.element_count,
            );
            continue;
        }

        const left_child_idx = top_nodes.items.len;
        const right_child_idx = left_child_idx + 1;
        const right_count = task.element_count - left_count;
        const right_min_elem = task.min_element_idx + left_count;

        try top_min_idx.append(local_alloc, task.min_element_idx);
        try top_min_idx.append(local_alloc, right_min_elem);

        try top_nodes.append(local_alloc, .{
            .bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                task.min_element_idx,
                left_count,
            ),
            .first_child_or_elem = 0,
            .element_count = @intCast(left_count),
        });
        try top_nodes.append(local_alloc, .{
            .bounding_box = createNodeAABB(
                elem_aabbs,
                elem_indices,
                right_min_elem,
                right_count,
            ),
            .first_child_or_elem = 0,
            .element_count = @intCast(right_count),
        });

        top_nodes.items[task.node_idx].first_child_or_elem = @intCast(left_child_idx);
        top_nodes.items[task.node_idx].element_count = 0;

        try frontier.append(local_alloc, .{
            .element_count = left_count,
            .node_idx = left_child_idx,
            .min_element_idx = task.min_element_idx,
        });
        try frontier.append(local_alloc, .{
            .element_count = right_count,
            .node_idx = right_child_idx,
            .min_element_idx = right_min_elem,
        });
    }

    // Stage 2B: Parallel lock-free subtree builds into disjoint pre-sized slices.
    const frontier_len = frontier.items.len;
    const sub_cap_offsets = try local_alloc.alloc(usize, frontier_len);
    const sub_node_counts = try local_alloc.alloc(usize, frontier_len);
    var total_cap: usize = 0;
    for (frontier.items, 0..) |item, ff| {
        sub_cap_offsets[ff] = total_cap;
        total_cap += item.element_count * 2;
    }

    const sub_nodes_buf = try local_alloc.alloc(BlasNode, total_cap);
    const sub_min_idx_buf = try local_alloc.alloc(usize, total_cap);

    const SubtreeCtx = struct {
        frontier: []const BuildTask,
        sub_cap_offsets: []const usize,
        max_leaf_elems: usize,
        elem_centroids: []const [3]F,
        elem_aabbs: []const AABB,
        elem_indices: []usize,
        sub_nodes_buf: []BlasNode,
        sub_min_idx_buf: []usize,
        sub_node_counts: []usize,
    };
    const SubtreeAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = worker_idx;
            const ctx: *const SubtreeCtx = @ptrCast(@alignCast(ctx_ptr));
            for (range_start..range_end) |ff| {
                const task = ctx.frontier[ff];
                const cap_off = ctx.sub_cap_offsets[ff];
                const cap_len = task.element_count * 2;
                ctx.sub_node_counts[ff] = buildSubtreeIntoSlice(
                    task,
                    ctx.max_leaf_elems,
                    ctx.elem_centroids,
                    ctx.elem_aabbs,
                    ctx.elem_indices,
                    ctx.sub_nodes_buf[cap_off .. cap_off + cap_len],
                    ctx.sub_min_idx_buf[cap_off .. cap_off + cap_len],
                );
            }
        }
    };

    if (frontier_len > 0) {
        var sub_ctx = SubtreeCtx{
            .frontier = frontier.items,
            .sub_cap_offsets = sub_cap_offsets,
            .max_leaf_elems = max_leaf_elems,
            .elem_centroids = elem_centroids,
            .elem_aabbs = elem_aabbs,
            .elem_indices = elem_indices,
            .sub_nodes_buf = sub_nodes_buf,
            .sub_min_idx_buf = sub_min_idx_buf,
            .sub_node_counts = sub_node_counts,
        };
        parachunkexec.runDynRange(
            chunk_exec,
            @ptrCast(&sub_ctx),
            SubtreeAdapter.run,
            frontier_len,
            1,
        );
    }

    // Stage 2C: Pack subtrees into contiguous `tree_nodes` with shifted child indices.
    const top_len = top_nodes.items.len;
    const sub_dest_offsets = try local_alloc.alloc(usize, frontier_len);
    var total_nodes: usize = top_len;
    for (0..frontier_len) |ff| {
        sub_dest_offsets[ff] = total_nodes;
        total_nodes += sub_node_counts[ff] - 1;
    }

    const tree_nodes = try outer_alloc.alloc(BlasNode, total_nodes);
    errdefer outer_alloc.free(tree_nodes);
    const node_min_idx = try local_alloc.alloc(usize, total_nodes);

    @memcpy(tree_nodes[0..top_len], top_nodes.items);
    @memcpy(node_min_idx[0..top_len], top_min_idx.items);

    const MergeCtx = struct {
        frontier: []const BuildTask,
        sub_cap_offsets: []const usize,
        sub_node_counts: []const usize,
        sub_dest_offsets: []const usize,
        sub_nodes_buf: []const BlasNode,
        sub_min_idx_buf: []const usize,
        tree_nodes: []BlasNode,
        node_min_idx: []usize,
    };
    const MergeAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = worker_idx;
            const ctx: *const MergeCtx = @ptrCast(@alignCast(ctx_ptr));
            for (range_start..range_end) |ff| {
                const cap_off = ctx.sub_cap_offsets[ff];
                const local_len = ctx.sub_node_counts[ff];
                const dst_root = ctx.frontier[ff].node_idx;
                if (local_len == 1) {
                    ctx.tree_nodes[dst_root] = ctx.sub_nodes_buf[cap_off];
                    ctx.node_min_idx[dst_root] = ctx.sub_min_idx_buf[cap_off];
                    continue;
                }
                const dest_base = ctx.sub_dest_offsets[ff];
                var root_node = ctx.sub_nodes_buf[cap_off];
                root_node.first_child_or_elem = @intCast(dest_base);
                ctx.tree_nodes[dst_root] = root_node;
                ctx.node_min_idx[dst_root] = ctx.sub_min_idx_buf[cap_off];

                const shift: u32 = @intCast(dest_base - 1);
                for (1..local_len) |kk| {
                    var node = ctx.sub_nodes_buf[cap_off + kk];
                    if (!node.isLeaf()) {
                        node.first_child_or_elem += shift;
                    }
                    ctx.tree_nodes[dest_base + kk - 1] = node;
                    ctx.node_min_idx[dest_base + kk - 1] = ctx.sub_min_idx_buf[cap_off + kk];
                }
            }
        }
    };

    if (frontier_len > 0) {
        var merge_ctx = MergeCtx{
            .frontier = frontier.items,
            .sub_cap_offsets = sub_cap_offsets,
            .sub_node_counts = sub_node_counts,
            .sub_dest_offsets = sub_dest_offsets,
            .sub_nodes_buf = sub_nodes_buf,
            .sub_min_idx_buf = sub_min_idx_buf,
            .tree_nodes = tree_nodes,
            .node_min_idx = node_min_idx,
        };
        parachunkexec.runDynRange(
            chunk_exec,
            @ptrCast(&merge_ctx),
            MergeAdapter.run,
            frontier_len,
            1,
        );
    }

    // Stage 3: Assign leaf element offsets serially, then scatter leaf geometry in parallel.
    const attrs_per_elem: usize = switch (mesh.surface_type) {
        .solid_color => types.node_coords_dim,
        .texture => nodes_per_elem * types.uv_coords_dim,
    };

    const use_simd_leaf = bvh_simd.usesSimdLeaf(mesh.element_type);
    const need_leaf_coords = !use_simd_leaf or mesh.element_type != .tri3;
    const leaf_coords: []F = if (need_leaf_coords)
        try outer_alloc.alloc(F, elem_count * coords_per_elem)
    else
        &.{};
    errdefer if (leaf_coords.len > 0) outer_alloc.free(leaf_coords);

    const leaf_normals = try outer_alloc.alloc(F, elem_count * coords_per_elem);
    errdefer outer_alloc.free(leaf_normals);

    const leaf_attrs = try outer_alloc.alloc(F, elem_count * attrs_per_elem);
    errdefer outer_alloc.free(leaf_attrs);

    const node_elem_base = try local_alloc.alloc(usize, total_nodes);
    var cursor_elem: usize = 0;
    var cursor_pack: usize = 0;
    for (tree_nodes, 0..) |*node, ni| {
        if (!node.isLeaf()) {
            node_elem_base[ni] = 0;
            continue;
        }
        node_elem_base[ni] = cursor_elem;
        if (use_simd_leaf) {
            node.first_child_or_elem = @intCast(cursor_pack);
            cursor_pack += bvh_simd.packsForLeaf(node.element_count);
        } else {
            node.first_child_or_elem = @intCast(cursor_elem);
        }
        cursor_elem += node.element_count;
    }

    const leaf_tri3_packs: []bvh_simd.Tri3LeafPack = if (use_simd_leaf and
        mesh.element_type == .tri3)
        try outer_alloc.alloc(bvh_simd.Tri3LeafPack, cursor_pack)
    else
        &.{};
    errdefer if (leaf_tri3_packs.len > 0) outer_alloc.free(leaf_tri3_packs);

    const leaf_quad4_packs: []bvh_simd.Quad4LeafPack = if (use_simd_leaf and
        mesh.element_type == .quad4)
        try outer_alloc.alloc(bvh_simd.Quad4LeafPack, cursor_pack)
    else
        &.{};
    errdefer if (leaf_quad4_packs.len > 0) outer_alloc.free(leaf_quad4_packs);

    const frame_color_base = frame_idx * elem_count * types.node_coords_dim;
    const PackLeavesCtx = struct {
        tree_nodes: []const BlasNode,
        node_min_idx: []const usize,
        node_elem_base: []const usize,
        elem_indices: []const usize,
        mesh: *const types.MeshDescriptor,
        frame_coord_base: usize,
        frame_color_base: usize,
        coords_per_elem: usize,
        attrs_per_elem: usize,
        use_simd_leaf: bool,
        need_leaf_coords: bool,
        leaf_coords: []F,
        leaf_normals: []F,
        leaf_attrs: []F,
        leaf_tri3_packs: []bvh_simd.Tri3LeafPack,
        leaf_quad4_packs: []bvh_simd.Quad4LeafPack,
    };
    const PackLeavesAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = chunk_idx;
            const ctx: *const PackLeavesCtx = @ptrCast(@alignCast(ctx_ptr));
            for (range_start..range_end) |ni| {
                const node = ctx.tree_nodes[ni];
                if (!node.isLeaf()) {
                    continue;
                }
                const dst_elem_base = ctx.node_elem_base[ni];
                const min_elem = ctx.node_min_idx[ni];
                const leaf_count: usize = node.element_count;

                if (ctx.use_simd_leaf) {
                    const pack_base: usize = node.first_child_or_elem;
                    const pack_cnt = bvh_simd.packsForLeaf(leaf_count);
                    if (ctx.mesh.element_type == .tri3) {
                        bvh_simd.packTri3Leaf(
                            ctx.mesh.coordinates,
                            ctx.elem_indices,
                            ctx.frame_coord_base,
                            min_elem,
                            leaf_count,
                            dst_elem_base,
                            ctx.leaf_tri3_packs[pack_base .. pack_base + pack_cnt],
                        );
                    } else {
                        bvh_simd.packQuad4Leaf(
                            ctx.mesh.coordinates,
                            ctx.elem_indices,
                            ctx.frame_coord_base,
                            min_elem,
                            leaf_count,
                            dst_elem_base,
                            ctx.leaf_quad4_packs[pack_base .. pack_base + pack_cnt],
                        );
                    }
                }

                for (0..leaf_count) |ll| {
                    const orig_elem = ctx.elem_indices[min_elem + ll];
                    const dst_coord = (dst_elem_base + ll) * ctx.coords_per_elem;
                    const src_coord = ctx.frame_coord_base + orig_elem * ctx.coords_per_elem;
                    if (ctx.need_leaf_coords) {
                        @memcpy(
                            ctx.leaf_coords[dst_coord .. dst_coord + ctx.coords_per_elem],
                            ctx.mesh.coordinates[src_coord .. src_coord + ctx.coords_per_elem],
                        );
                    }
                    @memcpy(
                        ctx.leaf_normals[dst_coord .. dst_coord + ctx.coords_per_elem],
                        ctx.mesh.normals[src_coord .. src_coord + ctx.coords_per_elem],
                    );

                    const dst_attr = (dst_elem_base + ll) * ctx.attrs_per_elem;
                    switch (ctx.mesh.surface_type) {
                        .solid_color => {
                            const src_col = ctx.frame_color_base +
                                orig_elem * types.node_coords_dim;
                            @memcpy(
                                ctx.leaf_attrs[dst_attr .. dst_attr + types.node_coords_dim],
                                ctx.mesh.colors[src_col .. src_col + types.node_coords_dim],
                            );
                        },
                        .texture => {
                            const src_uv = orig_elem * ctx.attrs_per_elem;
                            @memcpy(
                                ctx.leaf_attrs[dst_attr .. dst_attr + ctx.attrs_per_elem],
                                ctx.mesh.uvs[src_uv .. src_uv + ctx.attrs_per_elem],
                            );
                        },
                    }
                }
            }
        }
    };

    var pack_ctx = PackLeavesCtx{
        .tree_nodes = tree_nodes,
        .node_min_idx = node_min_idx,
        .node_elem_base = node_elem_base,
        .elem_indices = elem_indices,
        .mesh = mesh,
        .frame_coord_base = frame_coord_base,
        .frame_color_base = frame_color_base,
        .coords_per_elem = coords_per_elem,
        .attrs_per_elem = attrs_per_elem,
        .use_simd_leaf = use_simd_leaf,
        .need_leaf_coords = need_leaf_coords,
        .leaf_coords = leaf_coords,
        .leaf_normals = leaf_normals,
        .leaf_attrs = leaf_attrs,
        .leaf_tri3_packs = leaf_tri3_packs,
        .leaf_quad4_packs = leaf_quad4_packs,
    };
    parachunkexec.runStaticRange(
        chunk_exec,
        @ptrCast(&pack_ctx),
        PackLeavesAdapter.run,
        total_nodes,
        scalingpolicy.bvhChunkSize(total_nodes, bvh_workers),
    );

    return .{
        .tree_nodes = tree_nodes,
        .leaf_coords = leaf_coords,
        .leaf_normals = leaf_normals,
        .leaf_attrs = leaf_attrs,
        .leaf_tri3_packs = leaf_tri3_packs,
        .leaf_quad4_packs = leaf_quad4_packs,
        .bounding_box = mesh_aabb,
        .element_type = mesh.element_type,
        .surface_type = mesh.surface_type,
        .material = mesh.material,
        .object_type = mesh.object_type,
        .texture = mesh.texture,
        .refractive_index = mesh.refractive_index,
        .thickness = mesh.thickness,
        .priority = mesh.priority,
        .blas_idx = blas_idx,
    };
}

pub fn buildTlasNodes(
    local_alloc: std.mem.Allocator,
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []usize,
    tlas_nodes: *std.ArrayList(TlasNode),
) !void {
    const mesh_count = indices.len;
    try tlas_nodes.append(local_alloc, .{
        .bounding_box = createNodeAABB(aabbs, indices, 0, mesh_count),
        .first_child_or_blas = 0,
        .blas_count = @intCast(mesh_count),
    });

    var stack: std.ArrayList(BuildTask) = .empty;
    try stack.append(local_alloc, .{
        .element_count = mesh_count,
        .node_idx = 0,
        .min_element_idx = 0,
    });

    while (stack.items.len > 0) {
        const task = stack.pop().?;
        const node_idx = task.node_idx;
        const min_blas = task.min_element_idx;
        const count = task.element_count;

        if (count <= max_tlas_leaf_blases) {
            tlas_nodes.items[node_idx].first_child_or_blas = @intCast(min_blas);
            tlas_nodes.items[node_idx].blas_count = @intCast(count);
            tlas_nodes.items[node_idx].bounding_box = createNodeAABB(
                aabbs,
                indices,
                min_blas,
                count,
            );
            continue;
        }

        var left_count: usize = 0;
        if (!splitBvhNode(task, centroids, aabbs, indices, &left_count)) {
            tlas_nodes.items[node_idx].first_child_or_blas = @intCast(min_blas);
            tlas_nodes.items[node_idx].blas_count = @intCast(count);
            tlas_nodes.items[node_idx].bounding_box = createNodeAABB(
                aabbs,
                indices,
                min_blas,
                count,
            );
            continue;
        }

        const left_child_idx = tlas_nodes.items.len;
        const right_child_idx = left_child_idx + 1;
        const right_count = count - left_count;
        const right_min_blas = min_blas + left_count;

        try tlas_nodes.append(local_alloc, .{
            .bounding_box = createNodeAABB(aabbs, indices, min_blas, left_count),
            .first_child_or_blas = @intCast(min_blas),
            .blas_count = @intCast(left_count),
        });
        try tlas_nodes.append(local_alloc, .{
            .bounding_box = createNodeAABB(aabbs, indices, right_min_blas, right_count),
            .first_child_or_blas = @intCast(right_min_blas),
            .blas_count = @intCast(right_count),
        });

        tlas_nodes.items[node_idx].first_child_or_blas = @intCast(left_child_idx);
        tlas_nodes.items[node_idx].blas_count = 0;

        try stack.append(local_alloc, .{
            .element_count = right_count,
            .node_idx = right_child_idx,
            .min_element_idx = right_min_blas,
        });
        try stack.append(local_alloc, .{
            .element_count = left_count,
            .node_idx = left_child_idx,
            .min_element_idx = min_blas,
        });
    }
}
