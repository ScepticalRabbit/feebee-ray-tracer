// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Unified TLAS over heterogeneous per-mesh BLAS backends.
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const types = @import("types.zig");
const bvh = @import("bvh.zig");
const tinycurvebvh = @import("tinycurvebvh.zig");
const tinybvh = @import("tinybvh.zig");
const parachunkexec = @import("parachunkexec.zig");
const scalingpolicy = @import("scalingpolicy.zig");

const AABB = bvh.AABB;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const Blas = union(enum) {
    classic: bvh.Blas,
    tinycurve: tinycurvebvh.Blas,
    tinybvh: tinybvh.Blas,

    pub fn deinit(self: *Blas, alloc: std.mem.Allocator) void {
        switch (self.*) {
            .classic => |*sub| sub.deinit(alloc),
            .tinycurve => |*sub| sub.deinit(alloc),
            .tinybvh => |*sub| sub.deinit(alloc),
        }
    }

    pub fn boundingBox(self: *const Blas) AABB {
        return switch (self.*) {
            .classic => |*sub| sub.bounding_box,
            .tinycurve => |*sub| sub.bounding_box,
            .tinybvh => |*sub| sub.bounding_box,
        };
    }

    pub fn nodeCount(self: *const Blas) usize {
        return switch (self.*) {
            .classic => |*sub| sub.tree_nodes.len,
            .tinycurve => |*sub| sub.bvh4_node_count,
            .tinybvh => |*sub| sub.node_count,
        };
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
    );
}

pub fn buildAccelerationStructuresWithExecutor(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*parachunkexec.ParaChunkExecutor,
    scene: *const types.SceneDescriptor,
    frame_idx: usize,
) !Tlas {
    return buildAccelerationStructuresWithThreshold(
        outer_alloc,
        chunk_exec,
        scalingpolicy.bvh_parallel_elem_threshold,
        scene,
        frame_idx,
    );
}

pub fn buildAccelerationStructuresWithThreshold(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*parachunkexec.ParaChunkExecutor,
    min_parallel_elems: usize,
    scene: *const types.SceneDescriptor,
    frame_idx: usize,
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
    const raw_blases = try outer_alloc.alloc(Blas, mesh_count);
    var built_count: usize = 0;
    errdefer {
        for (0..built_count) |ii| {
            raw_blases[ii].deinit(outer_alloc);
        }
        outer_alloc.free(raw_blases);
    }

    const blas_aabbs = try local_alloc.alloc(AABB, mesh_count);
    const blas_centroids = try local_alloc.alloc([3]F, mesh_count);
    const blas_indices = try local_alloc.alloc(usize, mesh_count);
    const enable_tinybvh_threading = chunk_exec != null and chunk_exec.?.workers_num > 1;

    for (scene.meshes, 0..) |mesh, mm| {
        const resolved = try types.resolveMeshBvh(
            mesh.bvh,
            mesh.element_type.isCurved(),
        );
        const blas_idx: i32 = @intCast(mm);
        raw_blases[mm] = switch (resolved) {
            .classic => .{
                .classic = try bvh.buildSingleBlas(
                    outer_alloc,
                    local_alloc,
                    chunk_exec,
                    min_parallel_elems,
                    &mesh,
                    frame_idx,
                    blas_idx,
                    .{},
                ),
            },
            .tinycurve => .{
                .tinycurve = try tinycurvebvh.buildSingleBlas(
                    outer_alloc,
                    local_alloc,
                    chunk_exec,
                    min_parallel_elems,
                    &mesh,
                    frame_idx,
                    blas_idx,
                    .{ .highord_aabb_strat = .expand, .bezier_subdivs = 0 },
                ),
            },
            .tinycurve_bezier => |cfg| .{
                .tinycurve = try tinycurvebvh.buildSingleBlas(
                    outer_alloc,
                    local_alloc,
                    chunk_exec,
                    min_parallel_elems,
                    &mesh,
                    frame_idx,
                    blas_idx,
                    .{ .highord_aabb_strat = .bezier, .bezier_subdivs = cfg.subdivs },
                ),
            },
            .tinybvh => .{
                .tinybvh = try tinybvh.buildSingleBlas(
                    outer_alloc,
                    &mesh,
                    frame_idx,
                    blas_idx,
                    enable_tinybvh_threading,
                ),
            },
        };
        built_count += 1;

        const box = raw_blases[mm].boundingBox();
        blas_aabbs[mm] = box;
        blas_centroids[mm] = .{
            0.5 * (box.corner_min[0] + box.corner_max[0]),
            0.5 * (box.corner_min[1] + box.corner_max[1]),
            0.5 * (box.corner_min[2] + box.corner_max[2]),
        };
        blas_indices[mm] = mm;
    }

    var tlas_list: std.ArrayList(bvh.TlasNode) = .empty;
    try bvh.buildTlasNodes(
        local_alloc,
        blas_centroids,
        blas_aabbs,
        blas_indices,
        &tlas_list,
    );

    const ordered_blases = try outer_alloc.alloc(Blas, mesh_count);
    errdefer outer_alloc.free(ordered_blases);
    for (0..mesh_count) |ii| {
        ordered_blases[ii] = raw_blases[blas_indices[ii]];
    }
    outer_alloc.free(raw_blases);

    const tlas_nodes = try outer_alloc.dupe(bvh.TlasNode, tlas_list.items);

    return .{
        .tlas_nodes = tlas_nodes,
        .blases = ordered_blases,
    };
}
