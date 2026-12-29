// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Unified TLAS over heterogeneous per-mesh BLAS backends.
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const types = @import("types.zig");
const sceneprep = @import("sceneprep.zig");
const bvh = @import("bvh.zig");
const tinycurvebvh = @import("tinycurvebvh.zig");
const tinybvh = @import("tinybvh.zig");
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

    pub fn elemOrder(self: *const Blas) []const u32 {
        return switch (self.*) {
            .classic => |*sub| sub.elem_order,
            .tinycurve => |*sub| sub.elem_order,
            .tinybvh => &.{},
        };
    }

    pub fn attachFrameData(
        self: *Blas,
        leaf_normals: []F,
        shaders: luca.shadertypes.MeshShaderSetPrepared,
        normal_type: luca.NormalType,
        material: types.Material,
    ) void {
        switch (self.*) {
            .classic => |*sub| {
                sub.leaf_normals = leaf_normals;
                sub.shaders = shaders;
                sub.normal_type = normal_type;
                sub.material = material;
            },
            .tinycurve => |*sub| {
                sub.leaf_normals = leaf_normals;
                sub.shaders = shaders;
                sub.normal_type = normal_type;
                sub.material = material;
            },
            .tinybvh => |*sub| {
                sub.leaf_normals = leaf_normals;
                sub.shaders = shaders;
                sub.normal_type = normal_type;
                sub.material = material;
            },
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

    pub fn totalNodes(self: *const Tlas) usize {
        var total = self.tlas_nodes.len;
        for (self.blases) |*blas| {
            total += blas.nodeCount();
        }
        return total;
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn buildAccelerationStructures(
    outer_alloc: std.mem.Allocator,
    frame_alloc: std.mem.Allocator,
    meshes: []const sceneprep.MeshStatic,
    frame_idx: usize,
) !Tlas {
    return buildAccelerationStructuresWithExecutor(
        outer_alloc,
        frame_alloc,
        null,
        meshes,
        frame_idx,
    );
}

pub fn buildAccelerationStructuresWithExecutor(
    outer_alloc: std.mem.Allocator,
    frame_alloc: std.mem.Allocator,
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    meshes: []const sceneprep.MeshStatic,
    frame_idx: usize,
) !Tlas {
    return buildAccelerationStructuresWithThreshold(
        outer_alloc,
        frame_alloc,
        chunk_exec,
        scalingpolicy.bvh_parallel_elem_threshold,
        meshes,
        frame_idx,
    );
}

pub fn buildAccelerationStructuresWithThreshold(
    outer_alloc: std.mem.Allocator,
    frame_alloc: std.mem.Allocator,
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    min_parallel_elems: usize,
    meshes: []const sceneprep.MeshStatic,
    frame_idx: usize,
) !Tlas {
    if (meshes.len > bvh.max_bvh_primitives) {
        return error.TooManyMeshes;
    }
    for (meshes) |mesh| {
        if (mesh.connect.getElemsNum() > bvh.max_bvh_primitives) {
            return error.TooManyElements;
        }
    }

    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const mesh_count = meshes.len;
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

    for (meshes, 0..) |*mesh, mm| {
        const coords_frame = try sceneprep.calcFrameCoords(frame_alloc, mesh, frame_idx);
        const elem_coords = try sceneprep.gatherFrameElemCoords(
            local_alloc,
            &coords_frame,
            &mesh.connect,
        );
        const geom = sceneprep.MeshGeomFrame{
            .mesh_type = mesh.mesh_type,
            .elem_count = mesh.connect.getElemsNum(),
            .elem_coords = elem_coords,
        };
        const resolved = try types.resolveMeshBvh(
            mesh.bvh,
            mesh.mesh_type.isCurved(),
        );
        const blas_idx: i32 = @intCast(mm);
        raw_blases[mm] = switch (resolved) {
            .classic => .{
                .classic = try bvh.buildSingleBlas(
                    outer_alloc,
                    local_alloc,
                    chunk_exec,
                    min_parallel_elems,
                    &geom,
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
                    &geom,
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
                    &geom,
                    blas_idx,
                    .{ .highord_aabb_strat = .bezier, .bezier_subdivs = cfg.subdivs },
                ),
            },
            .tinybvh => .{
                .tinybvh = try tinybvh.buildSingleBlas(
                    outer_alloc,
                    &geom,
                    blas_idx,
                    enable_tinybvh_threading,
                ),
            },
        };
        built_count += 1;

        const elem_order = raw_blases[mm].elemOrder();
        const leaf_normals = try sceneprep.prepareNormalsForElemOrder(
            frame_alloc,
            mesh.mesh_type,
            mesh.normals,
            &coords_frame,
            &mesh.connect,
            elem_order,
        );
        const shaders = try sceneprep.prepareShadersForElemOrder(
            frame_alloc,
            mesh,
            elem_order,
            frame_idx,
        );
        raw_blases[mm].attachFrameData(
            leaf_normals,
            shaders,
            std.meta.activeTag(mesh.normals),
            mesh.material,
        );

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
