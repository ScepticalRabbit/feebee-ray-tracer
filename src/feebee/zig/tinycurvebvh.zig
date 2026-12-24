// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Native Zig BVH inspired by TinyBVH (Copyright (c) 2024-2026 Jacco Bikker, MIT):
//   - SIMD binned SAH + Bonsai grid-partitioned parallel construction
//   - Bottom-up in-place refit for deforming meshes
//   - SAH reinsertion optimizer
//   - 4-wide SoA WiVe BVH4 layout with 8-octant comptime @Vector(4, F) traversal
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const meshtypes = @import("meshtypes.zig");
const types = @import("types.zig");
const bvh = @import("bvh.zig");
const bvh_simd = @import("bvh_simd.zig");
const parachunkexec = @import("parachunkexec.zig");
const scalingpolicy = @import("scalingpolicy.zig");

const AABB = bvh.AABB;
const Vec4F = @Vector(4, F);

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const num_sah_bins: usize = 8;
pub const leaf_bit: u32 = 0x8000_0000;
pub const invalid_child: u32 = 0xFFFF_FFFF;
pub const max_bvh4_stack: usize = types.max_bvh_stack * 2;

const bonsai_grid_dim: usize = 4;
const bonsai_cell_count: usize = bonsai_grid_dim * bonsai_grid_dim * bonsai_grid_dim;

pub const BinNode = struct {
    bounding_box: AABB = .{},
    left_or_first: u32 = 0,
    right_child: u32 = 0,
    elem_count: u32 = 0,
    parent: u32 = invalid_child,

    pub inline fn isLeaf(self: BinNode) bool {
        return self.elem_count > 0;
    }
};

pub const LeafRange = struct {
    first_elem: u32,
    elem_count: u32,
    pack_first: u32 = 0,
};

pub const Bvh4Node = struct {
    xmin: Vec4F = @splat(std.math.inf(F)),
    xmax: Vec4F = @splat(-std.math.inf(F)),
    ymin: Vec4F = @splat(std.math.inf(F)),
    ymax: Vec4F = @splat(-std.math.inf(F)),
    zmin: Vec4F = @splat(std.math.inf(F)),
    zmax: Vec4F = @splat(-std.math.inf(F)),
    child: [4]u32 = .{ invalid_child, invalid_child, invalid_child, invalid_child },
    /// 8-octant front-to-back lane permutation: slot `s` for octant `o` is
    /// `(perm[s] >> (o * 2)) & 3`, with `s = 3` nearest and `s = 0` farthest.
    perm: [4]u32 = .{ 0, 0, 0, 0 },
    /// Binary node index corresponding to each valid child (used by `refit`).
    bin_child: [4]u32 = .{ invalid_child, invalid_child, invalid_child, invalid_child },
};

pub const Blas = struct {
    bin_nodes: []BinNode,
    bvh4_nodes: []Bvh4Node,
    leaf_ranges: []LeafRange,
    /// Maps leaf-contiguous element position back to original mesh element index.
    elem_order: []u32,
    leaf_coords: []F,
    leaf_normals: []F,
    leaf_attrs: []F,
    leaf_tri3_packs: []bvh_simd.Tri3LeafPack = &.{},
    leaf_quad4_packs: []bvh_simd.Quad4LeafPack = &.{},
    bounding_box: AABB,
    element_type: meshtypes.ElementType,
    surface_type: types.SurfaceType,
    material: types.MaterialType,
    object_type: types.ObjectType,
    priority: i32,
    refractive_index: F,
    thickness: F,
    texture: types.Texture,
    blas_idx: i32,
    root_is_leaf: bool = false,

    pub fn deinit(self: *Blas, alloc: std.mem.Allocator) void {
        alloc.free(self.bin_nodes);
        alloc.free(self.bvh4_nodes);
        alloc.free(self.leaf_ranges);
        alloc.free(self.elem_order);
        alloc.free(self.leaf_coords);
        alloc.free(self.leaf_normals);
        alloc.free(self.leaf_attrs);
        if (self.leaf_tri3_packs.len > 0) {
            alloc.free(self.leaf_tri3_packs);
        }
        if (self.leaf_quad4_packs.len > 0) {
            alloc.free(self.leaf_quad4_packs);
        }
    }
};

pub const Tlas = struct {
    tlas_nodes: []bvh.TlasNode,
    blases: []Blas,

    pub fn deinit(self: *Tlas, alloc: std.mem.Allocator) void {
        for (self.blases) |*blas| {
            blas.deinit(alloc);
        }
        alloc.free(self.blases);
        alloc.free(self.tlas_nodes);
    }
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
    if (scene.meshes.len > bvh.max_bvh_primitives) {
        return error.TooManyMeshes;
    }
    for (scene.meshes) |mesh| {
        if (mesh.element_count > bvh.max_bvh_primitives) {
            return error.TooManyElements;
        }
    }

    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const mesh_count = scene.meshes.len;
    const temp_blases = try local_alloc.alloc(Blas, mesh_count);
    var built_count: usize = 0;
    errdefer {
        for (0..built_count) |ii| {
            temp_blases[ii].deinit(outer_alloc);
        }
    }

    const blas_aabbs = try local_alloc.alloc(AABB, mesh_count);
    const blas_centroids = try local_alloc.alloc([3]F, mesh_count);
    const blas_indices = try local_alloc.alloc(usize, mesh_count);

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

    var tlas_nodes_list: std.ArrayList(bvh.TlasNode) = .empty;
    defer tlas_nodes_list.deinit(local_alloc);

    try buildTlasNodes(
        local_alloc,
        blas_centroids,
        blas_aabbs,
        blas_indices,
        &tlas_nodes_list,
    );

    const blases = try outer_alloc.alloc(Blas, mesh_count);
    errdefer outer_alloc.free(blases);
    for (0..mesh_count) |ii| {
        blases[ii] = temp_blases[blas_indices[ii]];
    }

    const tlas_nodes = try outer_alloc.dupe(bvh.TlasNode, tlas_nodes_list.items);
    return .{
        .tlas_nodes = tlas_nodes,
        .blases = blases,
    };
}

/// Refits an existing BLAS in-place for a deformed frame without reallocating tree nodes.
pub fn refitBlas(
    blas: *Blas,
    mesh: *const types.MeshDescriptor,
    frame_idx: usize,
    bvh_cfg: types.BvhConfig,
) void {
    const elem_count = mesh.element_count;
    const nodes_per_elem = mesh.element_type.nodesPerElem();
    const coords_per_elem = nodes_per_elem * types.node_coords_dim;
    const frame_coord_base = frame_idx * elem_count * coords_per_elem;

    // Update leaf-contiguous coordinates and normals for the new frame.
    for (0..elem_count) |pos| {
        const orig_ee = blas.elem_order[pos];
        const src_c = frame_coord_base + orig_ee * coords_per_elem;
        const dst_c = pos * coords_per_elem;
        @memcpy(
            blas.leaf_coords[dst_c .. dst_c + coords_per_elem],
            mesh.coordinates[src_c .. src_c + coords_per_elem],
        );
        @memcpy(
            blas.leaf_normals[dst_c .. dst_c + coords_per_elem],
            mesh.normals[src_c .. src_c + coords_per_elem],
        );
    }

    // Bottom-up refit of binary nodes (children always have index > parent).
    var idx = blas.bin_nodes.len;
    while (idx > 0) {
        idx -= 1;
        var node = &blas.bin_nodes[idx];
        if (node.isLeaf()) {
            var box = AABB.initEmpty();
            const first = node.left_or_first;
            for (0..node.elem_count) |kk| {
                const pos = first + kk;
                const elem_slice = blas.leaf_coords[pos * coords_per_elem ..][0..coords_per_elem];
                const elem_box = computeElementAabb(mesh.element_type, elem_slice, bvh_cfg);
                box.expandToIncludeAABB(elem_box);
            }
            node.bounding_box = box;
        } else {
            var box = blas.bin_nodes[node.left_or_first].bounding_box;
            box.expandToIncludeAABB(blas.bin_nodes[node.right_child].bounding_box);
            node.bounding_box = box;
        }
    }

    if (blas.bin_nodes.len > 0) {
        blas.bounding_box = blas.bin_nodes[0].bounding_box;
    }

    // Refresh 4-wide BVH4 node AABBs in-place from their corresponding binary children.
    for (blas.bvh4_nodes) |*node4| {
        var xmin: [4]F = .{ std.math.inf(F), std.math.inf(F), std.math.inf(F), std.math.inf(F) };
        var xmax: [4]F = .{
            -std.math.inf(F),
            -std.math.inf(F),
            -std.math.inf(F),
            -std.math.inf(F),
        };
        var ymin: [4]F = xmin;
        var ymax: [4]F = xmax;
        var zmin: [4]F = xmin;
        var zmax: [4]F = xmax;

        for (0..4) |lane| {
            const b_idx = node4.bin_child[lane];
            if (b_idx != invalid_child) {
                const bb = blas.bin_nodes[b_idx].bounding_box;
                xmin[lane] = bb.corner_min[0];
                xmax[lane] = bb.corner_max[0];
                ymin[lane] = bb.corner_min[1];
                ymax[lane] = bb.corner_max[1];
                zmin[lane] = bb.corner_min[2];
                zmax[lane] = bb.corner_max[2];
            }
        }

        node4.xmin = xmin;
        node4.xmax = xmax;
        node4.ymin = ymin;
        node4.ymax = ymax;
        node4.zmin = zmin;
        node4.zmax = zmax;
    }
}

/// WiVe octant-specialised 4-wide @Vector(4, F) traversal.
/// Dispatches to the matching comptime octant kernel and invokes `leaf_fn` for each hit leaf.
pub fn traverseBvh4(
    comptime LeafCtx: type,
    comptime leaf_fn: fn (LeafCtx, LeafRange, *F) void,
    blas: *const Blas,
    origin: [3]F,
    inv_dir: [3]F,
    t_max_init: F,
    leaf_ctx: LeafCtx,
) void {
    if (blas.root_is_leaf) {
        var t_cur = t_max_init;
        leaf_fn(leaf_ctx, blas.leaf_ranges[0], &t_cur);
        return;
    }

    const octant: u3 =
        (@as(u3, @intFromBool(inv_dir[0] >= 0.0)) << 0) |
        (@as(u3, @intFromBool(inv_dir[1] >= 0.0)) << 1) |
        (@as(u3, @intFromBool(inv_dir[2] >= 0.0)) << 2);

    switch (octant) {
        inline 0...7 => |oct| traverseBvh4Octant(
            oct,
            LeafCtx,
            leaf_fn,
            blas,
            origin,
            inv_dir,
            t_max_init,
            leaf_ctx,
        ),
    }
}

// --------------------------------------------------------------------------------------
// Private WiVe Traversal Kernel
// --------------------------------------------------------------------------------------

fn traverseBvh4Octant(
    comptime octant: u3,
    comptime LeafCtx: type,
    comptime leaf_fn: fn (LeafCtx, LeafRange, *F) void,
    blas: *const Blas,
    origin: [3]F,
    inv_dir: [3]F,
    t_max_init: F,
    leaf_ctx: LeafCtx,
) void {
    const pos_x = (octant & 1) != 0;
    const pos_y = (octant & 2) != 0;
    const pos_z = (octant & 4) != 0;
    const sign_shift: u5 = @as(u5, octant) * 2;

    const nodes = blas.bvh4_nodes.ptr;
    const leaf_ranges = blas.leaf_ranges.ptr;

    const zero4: Vec4F = @splat(0.0);
    const rdx4: Vec4F = @splat(inv_dir[0]);
    const rdy4: Vec4F = @splat(inv_dir[1]);
    const rdz4: Vec4F = @splat(inv_dir[2]);
    const ox_rdx4: Vec4F = @splat(origin[0] * inv_dir[0]);
    const oy_rdy4: Vec4F = @splat(origin[1] * inv_dir[1]);
    const oz_rdz4: Vec4F = @splat(origin[2] * inv_dir[2]);

    var node_stack: [max_bvh4_stack]u32 = undefined;
    var dist_stack: [max_bvh4_stack]F = undefined;
    var stack_ptr: usize = 0;

    var node_idx: u32 = 0;
    var t_cur: F = t_max_init;
    var t4: Vec4F = @splat(t_cur);

    while (true) {
        while ((node_idx & leaf_bit) == 0) {
            const node = &nodes[node_idx];
            const bx_lo = if (pos_x) node.xmin else node.xmax;
            const bx_hi = if (pos_x) node.xmax else node.xmin;
            const by_lo = if (pos_y) node.ymin else node.ymax;
            const by_hi = if (pos_y) node.ymax else node.ymin;
            const bz_lo = if (pos_z) node.zmin else node.zmax;
            const bz_hi = if (pos_z) node.zmax else node.zmin;

            const tx1 = bx_lo * rdx4 - ox_rdx4;
            const ty1 = by_lo * rdy4 - oy_rdy4;
            const tz1 = bz_lo * rdz4 - oz_rdz4;
            const tx2 = bx_hi * rdx4 - ox_rdx4;
            const ty2 = by_hi * rdy4 - oy_rdy4;
            const tz2 = bz_hi * rdz4 - oz_rdz4;

            const tmin = @max(@max(zero4, tx1), @max(ty1, tz1));
            const tmax = @min(@min(tx2, t4), @min(ty2, tz2));
            const hit_mask: u4 = @bitCast(tmin <= tmax);
            const tmin_arr: [4]F = tmin;

            const l3: u2 = @truncate(node.perm[3] >> sign_shift);
            const l2: u2 = @truncate(node.perm[2] >> sign_shift);
            const l1: u2 = @truncate(node.perm[1] >> sign_shift);
            const l0: u2 = @truncate(node.perm[0] >> sign_shift);

            const c3 = node.child[l3];
            const c2 = node.child[l2];
            const c1 = node.child[l1];
            const c0 = node.child[l0];

            const h3 = ((hit_mask >> l3) & 1) != 0 and c3 != invalid_child;
            const h2 = ((hit_mask >> l2) & 1) != 0 and c2 != invalid_child;
            const h1 = ((hit_mask >> l1) & 1) != 0 and c1 != invalid_child;
            const h0 = ((hit_mask >> l0) & 1) != 0 and c0 != invalid_child;

            if (h3) {
                if (h0) {
                    node_stack[stack_ptr] = c0;
                    dist_stack[stack_ptr] = tmin_arr[l0];
                    stack_ptr += 1;
                }
                if (h1) {
                    node_stack[stack_ptr] = c1;
                    dist_stack[stack_ptr] = tmin_arr[l1];
                    stack_ptr += 1;
                }
                if (h2) {
                    node_stack[stack_ptr] = c2;
                    dist_stack[stack_ptr] = tmin_arr[l2];
                    stack_ptr += 1;
                }
                node_idx = c3;
            } else if (h2) {
                if (h0) {
                    node_stack[stack_ptr] = c0;
                    dist_stack[stack_ptr] = tmin_arr[l0];
                    stack_ptr += 1;
                }
                if (h1) {
                    node_stack[stack_ptr] = c1;
                    dist_stack[stack_ptr] = tmin_arr[l1];
                    stack_ptr += 1;
                }
                node_idx = c2;
            } else if (h1) {
                if (h0) {
                    node_stack[stack_ptr] = c0;
                    dist_stack[stack_ptr] = tmin_arr[l0];
                    stack_ptr += 1;
                }
                node_idx = c1;
            } else if (h0) {
                node_idx = c0;
            } else {
                while (true) {
                    if (stack_ptr == 0) {
                        return;
                    }
                    stack_ptr -= 1;
                    if (dist_stack[stack_ptr] <= t_cur) {
                        node_idx = node_stack[stack_ptr];
                        break;
                    }
                }
            }
        }

        const leaf_idx = node_idx & ~leaf_bit;
        leaf_fn(leaf_ctx, leaf_ranges[leaf_idx], &t_cur);
        t4 = @splat(t_cur);

        while (true) {
            if (stack_ptr == 0) {
                return;
            }
            stack_ptr -= 1;
            if (dist_stack[stack_ptr] <= t_cur) {
                node_idx = node_stack[stack_ptr];
                break;
            }
        }
    }
}

// --------------------------------------------------------------------------------------
// Private SIMD Binning, Bonsai Build, Reinsertion Optimizer & BVH4 Collapse
// --------------------------------------------------------------------------------------

const BinBox4 = struct {
    bmin: Vec4F = @splat(std.math.inf(F)),
    bmax: Vec4F = @splat(-std.math.inf(F)),
    count: usize = 0,

    inline fn addAabb(self: *BinBox4, box: AABB) void {
        const mn: Vec4F = .{ box.corner_min[0], box.corner_min[1], box.corner_min[2], 0.0 };
        const mx: Vec4F = .{ box.corner_max[0], box.corner_max[1], box.corner_max[2], 0.0 };
        self.bmin = @min(self.bmin, mn);
        self.bmax = @max(self.bmax, mx);
        self.count += 1;
    }

    inline fn merge(self: *BinBox4, other: BinBox4) void {
        self.bmin = @min(self.bmin, other.bmin);
        self.bmax = @max(self.bmax, other.bmax);
        self.count += other.count;
    }

    inline fn surfaceArea(self: BinBox4) F {
        if (self.count == 0) {
            return 0.0;
        }
        const ext = @max(self.bmax - self.bmin, @as(Vec4F, @splat(0.0)));
        return 2.0 * (ext[0] * ext[1] + ext[1] * ext[2] + ext[2] * ext[0]);
    }
};

inline fn computeBoxCentroid(box: AABB) [3]F {
    return .{
        0.5 * (box.corner_min[0] + box.corner_max[0]),
        0.5 * (box.corner_min[1] + box.corner_max[1]),
        0.5 * (box.corner_min[2] + box.corner_max[2]),
    };
}

inline fn computeElementAabb(
    elem_type: meshtypes.ElementType,
    elem_slice: []const F,
    bvh_cfg: types.BvhConfig,
) AABB {
    var box = AABB.initEmpty();
    switch (elem_type) {
        .tri3 => {
            box.buildForElement(elem_slice, 3);
            box.expand(0.0, buildconfig.tol.aabb_min_buffer);
        },
        .quad4 => {
            box.buildForElement(elem_slice, 4);
            box.expand(0.0, buildconfig.tol.aabb_min_buffer);
        },
        inline .tri6, .quad8, .quad9 => |et| {
            if (bvh_cfg.highord_aabb_strat == .bezier) {
                AABB.buildForElementBezierSubdiv(et, &box, elem_slice, bvh_cfg.bezier_subdivs);
                box.expand(0.0, buildconfig.tol.aabb_min_buffer);
            } else {
                box.buildForElement(elem_slice, comptime et.nodesPerElem());
                box.expand(0.1, buildconfig.tol.aabb_min_buffer);
            }
        },
    }
    return box;
}

fn computeElementCentroid(
    comptime nodes_per_elem: usize,
    elem_slice: []const F,
) [3]F {
    var sum = [3]F{ 0.0, 0.0, 0.0 };
    for (0..nodes_per_elem) |nn| {
        const base = nn * types.node_coords_dim;
        sum[0] += elem_slice[base + 0];
        sum[1] += elem_slice[base + 1];
        sum[2] += elem_slice[base + 2];
    }
    const inv_n: F = 1.0 / @as(F, @floatFromInt(nodes_per_elem));
    return .{ sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n };
}

fn initElementsComptime(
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
        elem_centroids[ee] = computeElementCentroid(nodes_per_elem, elem_slice);
        elem_indices[ee] = ee;
        local_box.expandToIncludeAABB(box);
    }
    return local_box;
}

fn initElementsRange(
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
            inline else => |st| initElementsComptime(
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

fn createRangeAabb(
    aabbs: []const AABB,
    indices: []const usize,
    start: usize,
    count: usize,
) AABB {
    var box = AABB.initEmpty();
    for (start..start + count) |ii| {
        box.expandToIncludeAABB(aabbs[indices[ii]]);
    }
    return box;
}

fn findBestSahSplit(
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []const usize,
    start: usize,
    count: usize,
    out_axis: *usize,
    out_split_pos: *F,
) bool {
    var c_bounds = AABB.initEmpty();
    for (start..start + count) |ii| {
        c_bounds.expandToIncludePoint(centroids[indices[ii]]);
    }

    var best_cost: F = std.math.inf(F);
    var best_axis: usize = 0;
    var best_pos: F = 0.0;

    for (0..3) |axis| {
        const extent = c_bounds.axisExtent(axis);
        if (extent <= 1.0e-12) {
            continue;
        }
        const inv_extent = @as(F, @floatFromInt(num_sah_bins)) / extent;
        var bins: [num_sah_bins]BinBox4 = @splat(.{});

        for (start..start + count) |ii| {
            const elem_idx = indices[ii];
            const raw = (centroids[elem_idx][axis] - c_bounds.corner_min[axis]) * inv_extent;
            const bin_id: usize = @min(
                num_sah_bins - 1,
                @as(usize, @intFromFloat(@max(0.0, raw))),
            );
            bins[bin_id].addAabb(aabbs[elem_idx]);
        }

        var left_area: [num_sah_bins - 1]F = undefined;
        var left_cnt: [num_sah_bins - 1]usize = undefined;
        var acc_left = BinBox4{};
        for (0..num_sah_bins - 1) |bb| {
            acc_left.merge(bins[bb]);
            left_area[bb] = acc_left.surfaceArea();
            left_cnt[bb] = acc_left.count;
        }

        var acc_right = BinBox4{};
        var bb: usize = num_sah_bins - 1;
        while (bb > 0) {
            bb -= 1;
            acc_right.merge(bins[bb + 1]);
            if (left_cnt[bb] == 0 or acc_right.count == 0) {
                continue;
            }
            const cost = @as(F, @floatFromInt(left_cnt[bb])) * left_area[bb] +
                @as(F, @floatFromInt(acc_right.count)) * acc_right.surfaceArea();
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_pos = c_bounds.corner_min[axis] +
                    extent * (@as(F, @floatFromInt(bb + 1)) / @as(F, @floatFromInt(num_sah_bins)));
            }
        }
    }

    if (!std.math.isFinite(best_cost)) {
        return false;
    }
    out_axis.* = best_axis;
    out_split_pos.* = best_pos;
    return true;
}

fn partitionIndices(
    centroids: []const [3]F,
    indices: []usize,
    start: usize,
    count: usize,
    axis: usize,
    split_pos: F,
) usize {
    var left_pos = start;
    var right_pos = start + count;
    while (left_pos < right_pos) {
        if (centroids[indices[left_pos]][axis] < split_pos) {
            left_pos += 1;
        } else {
            right_pos -= 1;
            std.mem.swap(usize, &indices[left_pos], &indices[right_pos]);
        }
    }
    const left_count = left_pos - start;
    if (left_count == 0 or left_count == count) {
        return count / 2;
    }
    return left_count;
}

fn buildSubtreeBinnedSah(
    local_alloc: std.mem.Allocator,
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []usize,
    range_start: usize,
    range_count: usize,
    nodes_out: *std.ArrayList(BinNode),
) !u32 {
    const Task = struct {
        node_idx: u32,
        start: usize,
        count: usize,
    };

    const root_idx: u32 = @intCast(nodes_out.items.len);
    try nodes_out.append(local_alloc, .{
        .bounding_box = createRangeAabb(aabbs, indices, range_start, range_count),
        .left_or_first = @intCast(range_start),
        .elem_count = @intCast(range_count),
    });

    var stack: [max_bvh4_stack]Task = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node_idx = root_idx, .start = range_start, .count = range_count };
    sp += 1;

    while (sp > 0) {
        sp -= 1;
        const task = stack[sp];
        if (task.count <= types.max_elements_per_leaf) {
            continue;
        }

        var axis: usize = 0;
        var split_pos: F = 0.0;
        const left_count = if (findBestSahSplit(
            centroids,
            aabbs,
            indices,
            task.start,
            task.count,
            &axis,
            &split_pos,
        ))
            partitionIndices(centroids, indices, task.start, task.count, axis, split_pos)
        else
            task.count / 2;

        const right_count = task.count - left_count;
        const left_idx: u32 = @intCast(nodes_out.items.len);
        const right_idx: u32 = left_idx + 1;

        try nodes_out.append(local_alloc, .{
            .bounding_box = createRangeAabb(aabbs, indices, task.start, left_count),
            .left_or_first = @intCast(task.start),
            .elem_count = @intCast(left_count),
            .parent = task.node_idx,
        });
        try nodes_out.append(local_alloc, .{
            .bounding_box = createRangeAabb(
                aabbs,
                indices,
                task.start + left_count,
                right_count,
            ),
            .left_or_first = @intCast(task.start + left_count),
            .elem_count = @intCast(right_count),
            .parent = task.node_idx,
        });

        nodes_out.items[task.node_idx].left_or_first = left_idx;
        nodes_out.items[task.node_idx].right_child = right_idx;
        nodes_out.items[task.node_idx].elem_count = 0;

        stack[sp] = .{
            .node_idx = right_idx,
            .start = task.start + left_count,
            .count = right_count,
        };
        sp += 1;
        stack[sp] = .{
            .node_idx = left_idx,
            .start = task.start,
            .count = left_count,
        };
        sp += 1;
    }

    return root_idx;
}

/// Bonsai-style parallel builder: partitions primitives into a 4x4x4 spatial grid,
/// builds mini-trees in parallel, then merges mini-tree roots under a top SAH tree.
fn buildBonsaiParallel(
    local_alloc: std.mem.Allocator,
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []usize,
    mesh_aabb: AABB,
    nodes_out: *std.ArrayList(BinNode),
) !void {
    const elem_count = indices.len;
    var cell_counts: [bonsai_cell_count]usize = @splat(0);
    const elem_cells = try local_alloc.alloc(u8, elem_count);

    const ext_x = @max(mesh_aabb.axisExtent(0), 1.0e-12);
    const ext_y = @max(mesh_aabb.axisExtent(1), 1.0e-12);
    const ext_z = @max(mesh_aabb.axisExtent(2), 1.0e-12);
    const grid_f: F = @floatFromInt(bonsai_grid_dim);

    for (0..elem_count) |ee| {
        const c = centroids[ee];
        const gx: usize = @min(
            bonsai_grid_dim - 1,
            @as(usize, @intFromFloat(@max(0.0, (c[0] - mesh_aabb.corner_min[0]) / ext_x * grid_f))),
        );
        const gy: usize = @min(
            bonsai_grid_dim - 1,
            @as(usize, @intFromFloat(@max(0.0, (c[1] - mesh_aabb.corner_min[1]) / ext_y * grid_f))),
        );
        const gz: usize = @min(
            bonsai_grid_dim - 1,
            @as(usize, @intFromFloat(@max(0.0, (c[2] - mesh_aabb.corner_min[2]) / ext_z * grid_f))),
        );
        const cell: u8 = @intCast((gz * bonsai_grid_dim + gy) * bonsai_grid_dim + gx);
        elem_cells[ee] = cell;
        cell_counts[cell] += 1;
    }

    var cell_offsets: [bonsai_cell_count]usize = undefined;
    var cell_write: [bonsai_cell_count]usize = undefined;
    var running: usize = 0;
    for (0..bonsai_cell_count) |cc| {
        cell_offsets[cc] = running;
        cell_write[cc] = running;
        running += cell_counts[cc];
    }

    for (0..elem_count) |ee| {
        const cell = elem_cells[ee];
        indices[cell_write[cell]] = ee;
        cell_write[cell] += 1;
    }

    const MiniTree = struct {
        nodes: []BinNode = &.{},
        len: usize = 0,
    };
    const mini_trees = try local_alloc.alloc(MiniTree, bonsai_cell_count);
    var active_cells: [bonsai_cell_count]usize = undefined;
    var active_count: usize = 0;
    for (0..bonsai_cell_count) |cc| {
        mini_trees[cc] = .{};
        if (cell_counts[cc] > 0) {
            mini_trees[cc].nodes = try local_alloc.alloc(BinNode, cell_counts[cc] * 2 + 1);
            active_cells[active_count] = cc;
            active_count += 1;
        }
    }

    if (active_count <= 1) {
        _ = try buildSubtreeBinnedSah(
            local_alloc,
            centroids,
            aabbs,
            indices,
            0,
            elem_count,
            nodes_out,
        );
        return;
    }

    const MiniBuildCtx = struct {
        centroids: []const [3]F,
        aabbs: []const AABB,
        indices: []usize,
        cell_offsets: *const [bonsai_cell_count]usize,
        cell_counts: *const [bonsai_cell_count]usize,
        active_cells: *const [bonsai_cell_count]usize,
        mini_trees: []MiniTree,
    };
    const MiniBuildAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = worker_idx;
            const ctx: *const MiniBuildCtx = @ptrCast(@alignCast(ctx_ptr));
            for (range_start..range_end) |aa| {
                const cc = ctx.active_cells[aa];
                const start = ctx.cell_offsets[cc];
                const count = ctx.cell_counts[cc];
                const buf = ctx.mini_trees[cc].nodes;
                ctx.mini_trees[cc].len = buildSubtreeIntoSlice(
                    ctx.centroids,
                    ctx.aabbs,
                    ctx.indices,
                    start,
                    count,
                    buf,
                );
            }
        }
    };

    var mini_ctx = MiniBuildCtx{
        .centroids = centroids,
        .aabbs = aabbs,
        .indices = indices,
        .cell_offsets = &cell_offsets,
        .cell_counts = &cell_counts,
        .active_cells = &active_cells,
        .mini_trees = mini_trees,
    };
    parachunkexec.runDynRange(
        chunk_exec,
        @ptrCast(&mini_ctx),
        MiniBuildAdapter.run,
        active_count,
        1,
    );

    // Build top tree over mini-tree roots.
    const top_aabbs = try local_alloc.alloc(AABB, active_count);
    const top_centroids = try local_alloc.alloc([3]F, active_count);
    const top_indices = try local_alloc.alloc(usize, active_count);
    for (0..active_count) |aa| {
        const cc = active_cells[aa];
        top_aabbs[aa] = mini_trees[cc].nodes[0].bounding_box;
        top_centroids[aa] = computeBoxCentroid(top_aabbs[aa]);
        top_indices[aa] = aa;
    }

    try buildTopTreeAndMerge(
        local_alloc,
        top_centroids,
        top_aabbs,
        top_indices,
        &active_cells,
        mini_trees,
        nodes_out,
    );
}

fn buildSubtreeIntoSlice(
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []usize,
    range_start: usize,
    range_count: usize,
    nodes_buf: []BinNode,
) usize {
    const Task = struct {
        node_idx: u32,
        start: usize,
        count: usize,
    };

    nodes_buf[0] = .{
        .bounding_box = createRangeAabb(aabbs, indices, range_start, range_count),
        .left_or_first = @intCast(range_start),
        .elem_count = @intCast(range_count),
    };
    var node_len: usize = 1;

    var stack: [max_bvh4_stack]Task = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node_idx = 0, .start = range_start, .count = range_count };
    sp += 1;

    while (sp > 0) {
        sp -= 1;
        const task = stack[sp];
        if (task.count <= types.max_elements_per_leaf) {
            continue;
        }

        var axis: usize = 0;
        var split_pos: F = 0.0;
        const left_count = if (findBestSahSplit(
            centroids,
            aabbs,
            indices,
            task.start,
            task.count,
            &axis,
            &split_pos,
        ))
            partitionIndices(centroids, indices, task.start, task.count, axis, split_pos)
        else
            task.count / 2;

        const right_count = task.count - left_count;
        const left_idx: u32 = @intCast(node_len);
        const right_idx: u32 = left_idx + 1;
        node_len += 2;

        nodes_buf[left_idx] = .{
            .bounding_box = createRangeAabb(aabbs, indices, task.start, left_count),
            .left_or_first = @intCast(task.start),
            .elem_count = @intCast(left_count),
            .parent = task.node_idx,
        };
        nodes_buf[right_idx] = .{
            .bounding_box = createRangeAabb(
                aabbs,
                indices,
                task.start + left_count,
                right_count,
            ),
            .left_or_first = @intCast(task.start + left_count),
            .elem_count = @intCast(right_count),
            .parent = task.node_idx,
        };

        nodes_buf[task.node_idx].left_or_first = left_idx;
        nodes_buf[task.node_idx].right_child = right_idx;
        nodes_buf[task.node_idx].elem_count = 0;

        stack[sp] = .{
            .node_idx = right_idx,
            .start = task.start + left_count,
            .count = right_count,
        };
        sp += 1;
        stack[sp] = .{
            .node_idx = left_idx,
            .start = task.start,
            .count = left_count,
        };
        sp += 1;
    }

    return node_len;
}

fn buildTopTreeAndMerge(
    local_alloc: std.mem.Allocator,
    top_centroids: []const [3]F,
    top_aabbs: []const AABB,
    top_indices: []usize,
    active_cells: *const [bonsai_cell_count]usize,
    mini_trees: anytype,
    nodes_out: *std.ArrayList(BinNode),
) !void {
    const TopTask = struct {
        node_idx: u32,
        start: usize,
        count: usize,
    };

    try nodes_out.append(local_alloc, .{
        .bounding_box = createRangeAabb(top_aabbs, top_indices, 0, top_indices.len),
    });

    var stack: [bonsai_cell_count * 2]TopTask = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node_idx = 0, .start = 0, .count = top_indices.len };
    sp += 1;

    // Reserve top-tree internal nodes and record leaf slots pointing to mini-trees.
    const LeafSlot = struct {
        node_idx: u32,
        mini_idx: usize,
    };
    var leaf_slots: [bonsai_cell_count]LeafSlot = undefined;
    var leaf_slot_count: usize = 0;

    while (sp > 0) {
        sp -= 1;
        const task = stack[sp];
        if (task.count == 1) {
            leaf_slots[leaf_slot_count] = .{
                .node_idx = task.node_idx,
                .mini_idx = top_indices[task.start],
            };
            leaf_slot_count += 1;
            continue;
        }

        var axis: usize = 0;
        var split_pos: F = 0.0;
        const left_count = if (findBestSahSplit(
            top_centroids,
            top_aabbs,
            top_indices,
            task.start,
            task.count,
            &axis,
            &split_pos,
        ))
            partitionIndices(top_centroids, top_indices, task.start, task.count, axis, split_pos)
        else
            task.count / 2;

        const right_count = task.count - left_count;
        const left_idx: u32 = @intCast(nodes_out.items.len);
        const right_idx: u32 = left_idx + 1;

        try nodes_out.append(local_alloc, .{
            .bounding_box = createRangeAabb(top_aabbs, top_indices, task.start, left_count),
            .parent = task.node_idx,
        });
        try nodes_out.append(local_alloc, .{
            .bounding_box = createRangeAabb(
                top_aabbs,
                top_indices,
                task.start + left_count,
                right_count,
            ),
            .parent = task.node_idx,
        });

        nodes_out.items[task.node_idx].left_or_first = left_idx;
        nodes_out.items[task.node_idx].right_child = right_idx;
        nodes_out.items[task.node_idx].elem_count = 0;

        stack[sp] = .{
            .node_idx = right_idx,
            .start = task.start + left_count,
            .count = right_count,
        };
        sp += 1;
        stack[sp] = .{
            .node_idx = left_idx,
            .start = task.start,
            .count = left_count,
        };
        sp += 1;
    }

    // Splice each mini-tree into its top-tree leaf slot.
    for (0..leaf_slot_count) |ss| {
        const slot = leaf_slots[ss];
        const cc = active_cells[slot.mini_idx];
        const mini = mini_trees[cc];
        const mini_root = mini.nodes[0];

        if (mini.len == 1) {
            nodes_out.items[slot.node_idx].bounding_box = mini_root.bounding_box;
            nodes_out.items[slot.node_idx].left_or_first = mini_root.left_or_first;
            nodes_out.items[slot.node_idx].elem_count = mini_root.elem_count;
            continue;
        }

        const base_offset: u32 = @intCast(nodes_out.items.len - 1);
        nodes_out.items[slot.node_idx].bounding_box = mini_root.bounding_box;
        nodes_out.items[slot.node_idx].left_or_first = mini_root.left_or_first + base_offset;
        nodes_out.items[slot.node_idx].right_child = mini_root.right_child + base_offset;
        nodes_out.items[slot.node_idx].elem_count = 0;

        for (1..mini.len) |kk| {
            var n = mini.nodes[kk];
            if (!n.isLeaf()) {
                n.left_or_first += base_offset;
                n.right_child += base_offset;
            }
            n.parent = if (n.parent == 0) slot.node_idx else n.parent + base_offset;
            try nodes_out.append(local_alloc, n);
        }
    }
}

/// Phase 2: SAH reinsertion optimizer (Meister & Bittner / TinyBVH style).
/// Evaluates local treelet rotations at internal nodes to reduce total surface area.
fn optimizeBinaryTree(nodes: []BinNode, iterations: usize) void {
    if (nodes.len < 5) {
        return;
    }
    for (0..iterations) |_| {
        var improved = false;
        for (0..nodes.len) |idx| {
            const p = &nodes[idx];
            if (p.isLeaf()) {
                continue;
            }
            const l_idx = p.left_or_first;
            const r_idx = p.right_child;

            // Try rotating children of left with right (and vice versa).
            if (!nodes[l_idx].isLeaf()) {
                const ll = nodes[l_idx].left_or_first;
                const lr = nodes[l_idx].right_child;
                const cur_area = nodes[l_idx].bounding_box.surfaceArea();

                var box_ll_r = nodes[ll].bounding_box;
                box_ll_r.expandToIncludeAABB(nodes[r_idx].bounding_box);
                var box_lr_r = nodes[lr].bounding_box;
                box_lr_r.expandToIncludeAABB(nodes[r_idx].bounding_box);

                const a_ll_r = box_ll_r.surfaceArea();
                const a_lr_r = box_lr_r.surfaceArea();

                if (a_ll_r < cur_area and a_ll_r <= a_lr_r) {
                    // Swap lr and r.
                    nodes[l_idx].right_child = r_idx;
                    nodes[r_idx].parent = l_idx;
                    nodes[idx].right_child = lr;
                    nodes[lr].parent = @intCast(idx);
                    nodes[l_idx].bounding_box = box_ll_r;
                    improved = true;
                } else if (a_lr_r < cur_area) {
                    // Swap ll and r.
                    nodes[l_idx].left_or_first = r_idx;
                    nodes[r_idx].parent = l_idx;
                    nodes[idx].right_child = ll;
                    nodes[ll].parent = @intCast(idx);
                    nodes[l_idx].bounding_box = box_lr_r;
                    improved = true;
                }
            }

            if (!nodes[r_idx].isLeaf()) {
                const rl = nodes[r_idx].left_or_first;
                const rr = nodes[r_idx].right_child;
                const cur_area = nodes[r_idx].bounding_box.surfaceArea();

                var box_rl_l = nodes[rl].bounding_box;
                box_rl_l.expandToIncludeAABB(nodes[l_idx].bounding_box);
                var box_rr_l = nodes[rr].bounding_box;
                box_rr_l.expandToIncludeAABB(nodes[l_idx].bounding_box);

                const a_rl_l = box_rl_l.surfaceArea();
                const a_rr_l = box_rr_l.surfaceArea();

                if (a_rl_l < cur_area and a_rl_l <= a_rr_l) {
                    nodes[r_idx].right_child = l_idx;
                    nodes[l_idx].parent = r_idx;
                    nodes[idx].left_or_first = rr;
                    nodes[rr].parent = @intCast(idx);
                    nodes[r_idx].bounding_box = box_rl_l;
                    improved = true;
                } else if (a_rr_l < cur_area) {
                    nodes[r_idx].left_or_first = l_idx;
                    nodes[l_idx].parent = r_idx;
                    nodes[idx].left_or_first = rl;
                    nodes[rl].parent = @intCast(idx);
                    nodes[r_idx].bounding_box = box_rr_l;
                    improved = true;
                }
            }
        }
        if (!improved) {
            break;
        }
    }
}

fn computeOctantPerm(child_aabbs: [4]AABB, valid_count: usize) [4]u32 {
    var centroids: [4][3]F = undefined;
    for (0..4) |ll| {
        if (ll < valid_count) {
            centroids[ll] = computeBoxCentroid(child_aabbs[ll]);
        } else {
            centroids[ll] = .{ 0.0, 0.0, 0.0 };
        }
    }

    var perm: [4]u32 = .{ 0, 0, 0, 0 };
    for (0..8) |oct| {
        const dx: F = if ((oct & 1) != 0) 1.0 else -1.0;
        const dy: F = if ((oct & 2) != 0) 1.0 else -1.0;
        const dz: F = if ((oct & 4) != 0) 1.0 else -1.0;

        var order: [4]u2 = .{ 0, 1, 2, 3 };
        var keys: [4]F = undefined;
        for (0..4) |ll| {
            keys[ll] = if (ll < valid_count)
                centroids[ll][0] * dx + centroids[ll][1] * dy + centroids[ll][2] * dz
            else
                std.math.inf(F);
        }

        // Sort descending so slot 3 is nearest (smallest key) and slot 0 is farthest.
        for (0..4) |ii| {
            for (ii + 1..4) |jj| {
                if (keys[order[ii]] < keys[order[jj]]) {
                    std.mem.swap(u2, &order[ii], &order[jj]);
                }
            }
        }

        const shift: u5 = @intCast(oct * 2);
        for (0..4) |slot| {
            perm[slot] |= @as(u32, order[slot]) << shift;
        }
    }
    return perm;
}

fn collapseToBvh4(
    local_alloc: std.mem.Allocator,
    bin_nodes: []const BinNode,
    bvh4_out: *std.ArrayList(Bvh4Node),
    leaf_ranges_out: *std.ArrayList(LeafRange),
) !bool {
    if (bin_nodes.len == 0) {
        return false;
    }
    if (bin_nodes[0].isLeaf()) {
        try leaf_ranges_out.append(local_alloc, .{
            .first_elem = bin_nodes[0].left_or_first,
            .elem_count = bin_nodes[0].elem_count,
        });
        return true;
    }

    const CollapseTask = struct {
        bvh4_idx: u32,
        bin_idx: u32,
    };

    try bvh4_out.append(local_alloc, .{});
    var stack: [max_bvh4_stack]CollapseTask = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .bvh4_idx = 0, .bin_idx = 0 };
    sp += 1;

    while (sp > 0) {
        sp -= 1;
        const task = stack[sp];
        const root = bin_nodes[task.bin_idx];

        var children: [4]u32 = .{ root.left_or_first, root.right_child, invalid_child, invalid_child };
        var count: usize = 2;

        // Greedily expand largest-surface-area internal child up to 4 children.
        while (count < 4) {
            var best_slot: ?usize = null;
            var best_area: F = -1.0;
            for (0..count) |cc| {
                const bn = bin_nodes[children[cc]];
                if (!bn.isLeaf()) {
                    const area = bn.bounding_box.surfaceArea();
                    if (area > best_area) {
                        best_area = area;
                        best_slot = cc;
                    }
                }
            }
            const slot = best_slot orelse break;
            const expanded = bin_nodes[children[slot]];
            children[slot] = expanded.left_or_first;
            children[count] = expanded.right_child;
            count += 1;
        }

        var node4 = Bvh4Node{};
        var child_aabbs: [4]AABB = .{ AABB.initEmpty(), AABB.initEmpty(), AABB.initEmpty(), AABB.initEmpty() };
        var xmin: [4]F = .{ std.math.inf(F), std.math.inf(F), std.math.inf(F), std.math.inf(F) };
        var xmax: [4]F = .{
            -std.math.inf(F),
            -std.math.inf(F),
            -std.math.inf(F),
            -std.math.inf(F),
        };
        var ymin: [4]F = xmin;
        var ymax: [4]F = xmax;
        var zmin: [4]F = xmin;
        var zmax: [4]F = xmax;

        for (0..count) |lane| {
            const b_idx = children[lane];
            const bn = bin_nodes[b_idx];
            child_aabbs[lane] = bn.bounding_box;
            node4.bin_child[lane] = b_idx;

            xmin[lane] = bn.bounding_box.corner_min[0];
            xmax[lane] = bn.bounding_box.corner_max[0];
            ymin[lane] = bn.bounding_box.corner_min[1];
            ymax[lane] = bn.bounding_box.corner_max[1];
            zmin[lane] = bn.bounding_box.corner_min[2];
            zmax[lane] = bn.bounding_box.corner_max[2];

            if (bn.isLeaf()) {
                const leaf_id: u32 = @intCast(leaf_ranges_out.items.len);
                try leaf_ranges_out.append(local_alloc, .{
                    .first_elem = bn.left_or_first,
                    .elem_count = bn.elem_count,
                });
                node4.child[lane] = leaf_bit | leaf_id;
            } else {
                const next_bvh4: u32 = @intCast(bvh4_out.items.len);
                try bvh4_out.append(local_alloc, .{});
                node4.child[lane] = next_bvh4;
                stack[sp] = .{ .bvh4_idx = next_bvh4, .bin_idx = b_idx };
                sp += 1;
            }
        }

        node4.xmin = xmin;
        node4.xmax = xmax;
        node4.ymin = ymin;
        node4.ymax = ymax;
        node4.zmin = zmin;
        node4.zmax = zmax;
        node4.perm = computeOctantPerm(child_aabbs, count);
        bvh4_out.items[task.bvh4_idx] = node4;
    }

    return false;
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
    const nodes_per_elem = mesh.element_type.nodesPerElem();
    const coords_per_elem = nodes_per_elem * types.node_coords_dim;
    const frame_coord_base = frame_idx * elem_count * coords_per_elem;

    const elem_aabbs = try local_alloc.alloc(AABB, elem_count);
    const elem_centroids = try local_alloc.alloc([3]F, elem_count);
    const elem_indices = try local_alloc.alloc(usize, elem_count);

    const mesh_aabb = initElementsRange(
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

    var bin_nodes_list: std.ArrayList(BinNode) = .empty;
    try bin_nodes_list.ensureTotalCapacity(local_alloc, elem_count * 2 + 1);

    const use_bonsai = chunk_exec != null and
        chunk_exec.?.workers_num > 1 and
        elem_count >= min_parallel_elems;

    if (use_bonsai) {
        try buildBonsaiParallel(
            local_alloc,
            chunk_exec.?,
            elem_centroids,
            elem_aabbs,
            elem_indices,
            mesh_aabb,
            &bin_nodes_list,
        );
    } else {
        _ = try buildSubtreeBinnedSah(
            local_alloc,
            elem_centroids,
            elem_aabbs,
            elem_indices,
            0,
            elem_count,
            &bin_nodes_list,
        );
    }

    // Phase 2: SAH treelet optimization before collapsing to 4-wide WiVe BVH4.
    optimizeBinaryTree(bin_nodes_list.items, 2);

    var bvh4_list: std.ArrayList(Bvh4Node) = .empty;
    var leaf_ranges_list: std.ArrayList(LeafRange) = .empty;
    const root_is_leaf = try collapseToBvh4(
        local_alloc,
        bin_nodes_list.items,
        &bvh4_list,
        &leaf_ranges_list,
    );

    const bin_nodes = try outer_alloc.dupe(BinNode, bin_nodes_list.items);
    errdefer outer_alloc.free(bin_nodes);
    const bvh4_nodes = try outer_alloc.dupe(Bvh4Node, bvh4_list.items);
    errdefer outer_alloc.free(bvh4_nodes);
    const leaf_ranges = try outer_alloc.dupe(LeafRange, leaf_ranges_list.items);
    errdefer outer_alloc.free(leaf_ranges);

    const elem_order = try outer_alloc.alloc(u32, elem_count);
    errdefer outer_alloc.free(elem_order);
    const leaf_coords = try outer_alloc.alloc(F, elem_count * coords_per_elem);
    errdefer outer_alloc.free(leaf_coords);
    const leaf_normals = try outer_alloc.alloc(F, elem_count * coords_per_elem);
    errdefer outer_alloc.free(leaf_normals);

    const attr_stride: usize = switch (mesh.surface_type) {
        .solid_color => 3,
        .texture => nodes_per_elem * types.uv_coords_dim,
    };
    const frame_attr_base: usize = switch (mesh.surface_type) {
        .solid_color => frame_idx * elem_count * 3,
        .texture => 0,
    };
    const src_attrs: []const F = switch (mesh.surface_type) {
        .solid_color => mesh.colors,
        .texture => mesh.uvs,
    };
    const leaf_attrs = try outer_alloc.alloc(F, elem_count * attr_stride);
    errdefer outer_alloc.free(leaf_attrs);

    for (0..elem_count) |pos| {
        const orig_ee = elem_indices[pos];
        elem_order[pos] = @intCast(orig_ee);
        const src_c = frame_coord_base + orig_ee * coords_per_elem;
        const dst_c = pos * coords_per_elem;
        @memcpy(
            leaf_coords[dst_c .. dst_c + coords_per_elem],
            mesh.coordinates[src_c .. src_c + coords_per_elem],
        );
        @memcpy(
            leaf_normals[dst_c .. dst_c + coords_per_elem],
            mesh.normals[src_c .. src_c + coords_per_elem],
        );
        const src_a = frame_attr_base + orig_ee * attr_stride;
        const dst_a = pos * attr_stride;
        @memcpy(
            leaf_attrs[dst_a .. dst_a + attr_stride],
            src_attrs[src_a .. src_a + attr_stride],
        );
    }

    var leaf_tri3_packs: []bvh_simd.Tri3LeafPack = &.{};
    var leaf_quad4_packs: []bvh_simd.Quad4LeafPack = &.{};
    if (buildconfig.simd_leaf != .off and mesh.element_type == .tri3) {
        var total_packs: usize = 0;
        for (leaf_ranges) |*range| {
            range.pack_first = @intCast(total_packs);
            total_packs += bvh_simd.packsForLeaf(range.elem_count);
        }
        leaf_tri3_packs = try outer_alloc.alloc(bvh_simd.Tri3LeafPack, total_packs);
        for (leaf_ranges) |range| {
            const p_cnt = bvh_simd.packsForLeaf(range.elem_count);
            bvh_simd.packTri3Leaf(
                mesh.coordinates,
                elem_indices,
                frame_coord_base,
                range.first_elem,
                range.elem_count,
                range.first_elem,
                leaf_tri3_packs[range.pack_first .. range.pack_first + p_cnt],
            );
        }
    } else if (buildconfig.simd_leaf != .off and mesh.element_type == .quad4) {
        var total_packs: usize = 0;
        for (leaf_ranges) |*range| {
            range.pack_first = @intCast(total_packs);
            total_packs += bvh_simd.packsForLeaf(range.elem_count);
        }
        leaf_quad4_packs = try outer_alloc.alloc(bvh_simd.Quad4LeafPack, total_packs);
        for (leaf_ranges) |range| {
            const p_cnt = bvh_simd.packsForLeaf(range.elem_count);
            bvh_simd.packQuad4Leaf(
                mesh.coordinates,
                elem_indices,
                frame_coord_base,
                range.first_elem,
                range.elem_count,
                range.first_elem,
                leaf_quad4_packs[range.pack_first .. range.pack_first + p_cnt],
            );
        }
    }

    return .{
        .bin_nodes = bin_nodes,
        .bvh4_nodes = bvh4_nodes,
        .leaf_ranges = leaf_ranges,
        .elem_order = elem_order,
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
        .priority = mesh.priority,
        .refractive_index = mesh.refractive_index,
        .thickness = mesh.thickness,
        .texture = mesh.texture,
        .blas_idx = blas_idx,
        .root_is_leaf = root_is_leaf,
    };
}

fn buildTlasNodes(
    local_alloc: std.mem.Allocator,
    centroids: []const [3]F,
    aabbs: []const AABB,
    indices: []usize,
    tlas_nodes: *std.ArrayList(bvh.TlasNode),
) !void {
    const Task = struct {
        node_idx: usize,
        start: usize,
        count: usize,
    };
    try tlas_nodes.append(local_alloc, .{
        .bounding_box = createRangeAabb(aabbs, indices, 0, indices.len),
        .first_child_or_blas = 0,
        .blas_count = @intCast(indices.len),
    });

    var stack: [types.max_bvh_stack]Task = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node_idx = 0, .start = 0, .count = indices.len };
    sp += 1;

    while (sp > 0) {
        sp -= 1;
        const task = stack[sp];
        if (task.count <= 1) {
            continue;
        }
        var axis: usize = 0;
        var split_pos: F = 0.0;
        const left_count = if (findBestSahSplit(
            centroids,
            aabbs,
            indices,
            task.start,
            task.count,
            &axis,
            &split_pos,
        ))
            partitionIndices(centroids, indices, task.start, task.count, axis, split_pos)
        else
            task.count / 2;

        const right_count = task.count - left_count;
        const left_idx = tlas_nodes.items.len;
        try tlas_nodes.append(local_alloc, .{
            .bounding_box = createRangeAabb(aabbs, indices, task.start, left_count),
            .first_child_or_blas = @intCast(task.start),
            .blas_count = @intCast(left_count),
        });
        try tlas_nodes.append(local_alloc, .{
            .bounding_box = createRangeAabb(
                aabbs,
                indices,
                task.start + left_count,
                right_count,
            ),
            .first_child_or_blas = @intCast(task.start + left_count),
            .blas_count = @intCast(right_count),
        });

        tlas_nodes.items[task.node_idx].first_child_or_blas = @intCast(left_idx);
        tlas_nodes.items[task.node_idx].blas_count = 0;

        stack[sp] = .{
            .node_idx = left_idx + 1,
            .start = task.start + left_count,
            .count = right_count,
        };
        sp += 1;
        stack[sp] = .{
            .node_idx = left_idx,
            .start = task.start,
            .count = left_count,
        };
        sp += 1;
    }
}
