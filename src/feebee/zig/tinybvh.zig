// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Thin Zig wrapper around the vendored TinyBVH C API (`vendor/tinybvh/tiny_bvh_c.h`).
// Supports `tri3` meshes for direct A/B benchmarking against Feebee's native Zig BVHs.
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec3F = buildconfig.Vec3F;
const meshtypes = @import("meshtypes.zig");
const types = @import("types.zig");
const ray_mod = @import("ray.zig");
const bvh = @import("bvh.zig");
const parachunkexec = @import("parachunkexec.zig");

const c = @import("tinybvh_c");

const AABB = bvh.AABB;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const Blas = struct {
    handle: *c.tbvh_bvh,
    /// Padded 4-float vertex buffer used only when `F == f32`.
    verts_f32: []align(16) f32 = &.{},
    leaf_coords: []F,
    leaf_normals: []F,
    leaf_attrs: []F,
    bounding_box: AABB,
    node_count: usize = 0,
    element_type: meshtypes.ElementType,
    surface_type: types.SurfaceType,
    material: types.MaterialType,
    object_type: types.ObjectType,
    priority: i32,
    refractive_index: F,
    thickness: F,
    texture: types.Texture,
    blas_idx: i32,

    pub fn deinit(self: *Blas, alloc: std.mem.Allocator) void {
        c.tbvh_destroy(self.handle);
        if (self.verts_f32.len > 0) {
            alloc.free(self.verts_f32);
        }
        alloc.free(self.leaf_coords);
        alloc.free(self.leaf_normals);
        alloc.free(self.leaf_attrs);
    }

    pub fn rawNodeBuffer(self: *const Blas) ![]const u8 {
        var ptr: ?*const anyopaque = null;
        var byte_len: usize = 0;
        if (c.tbvh_get_buffer(
            self.handle,
            c.TBVH_BUFFER_NODES,
            &ptr,
            &byte_len,
        ) != c.TBVH_SUCCESS) {
            return error.TinyBvhBufferUnavailable;
        }
        const raw: [*]const u8 = @ptrCast(ptr orelse return error.TinyBvhBufferUnavailable);
        return raw[0..byte_len];
    }

    pub fn sahCost(self: *const Blas) !f64 {
        var cost: f64 = 0.0;
        if (c.tbvh_get_sah_cost(self.handle, &cost) != c.TBVH_SUCCESS) {
            return error.TinyBvhSahUnavailable;
        }
        return cost;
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

pub fn buildAccelerationStructuresWithExecutor(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*parachunkexec.ParaChunkExecutor,
    scene: *const types.SceneDescriptor,
    frame_idx: usize,
    bvh_cfg: types.BvhConfig,
) !Tlas {
    _ = bvh_cfg;
    const enable_threading = chunk_exec != null and chunk_exec.?.workers_num > 1;

    const mesh_count = scene.meshes.len;
    const blases = try outer_alloc.alloc(Blas, mesh_count);
    var built_count: usize = 0;
    errdefer {
        for (0..built_count) |ii| {
            blases[ii].deinit(outer_alloc);
        }
        outer_alloc.free(blases);
    }

    var scene_box = AABB.initEmpty();
    for (scene.meshes, 0..) |mesh, mm| {
        blases[mm] = try buildSingleBlas(
            outer_alloc,
            &mesh,
            frame_idx,
            @intCast(mm),
            enable_threading,
        );
        built_count += 1;
        scene_box.expandToIncludeAABB(blases[mm].bounding_box);
    }

    // Simple single-leaf TLAS over all BLASes (scenes typically have 1..few meshes).
    const tlas_nodes = try outer_alloc.alloc(bvh.TlasNode, 1);
    tlas_nodes[0] = .{
        .bounding_box = scene_box,
        .first_child_or_blas = 0,
        .blas_count = @intCast(mesh_count),
    };

    return .{
        .tlas_nodes = tlas_nodes,
        .blases = blases,
    };
}

pub fn intersectBlasClosest(
    comptime HitT: type,
    ray: ray_mod.Ray,
    mesh_blas: *const Blas,
    best_hit: *HitT,
) void {
    const t_limit = best_hit.t;
    if (comptime F == f64) {
        var r_c: c.tbvh_rayd = undefined;
        c.tbvh_rayd_init(
            &r_c,
            ray.origin.vec[0],
            ray.origin.vec[1],
            ray.origin.vec[2],
            ray.direction.vec[0],
            ray.direction.vec[1],
            ray.direction.vec[2],
            t_limit,
        );
        _ = c.tbvh_intersectd(mesh_blas.handle, &r_c);
        if (r_c.hit.t < best_hit.t) {
            const prim: usize = @intCast(r_c.hit.prim);
            const u: F = r_c.hit.u;
            const v: F = r_c.hit.v;
            best_hit.t = r_c.hit.t;
            best_hit.interp_coords = lagomath.initVec3(F, 1.0 - u - v, u, v);
            best_hit.geometric_normal = tri3GeometricNormal(mesh_blas.leaf_coords, prim);
            best_hit.mesh_blas = mesh_blas;
            best_hit.elem_idx = prim;
        }
    } else {
        var r_c: c.tbvh_ray = undefined;
        c.tbvh_ray_init(
            &r_c,
            ray.origin.vec[0],
            ray.origin.vec[1],
            ray.origin.vec[2],
            ray.direction.vec[0],
            ray.direction.vec[1],
            ray.direction.vec[2],
            t_limit,
        );
        _ = c.tbvh_intersect(mesh_blas.handle, &r_c);
        if (r_c.hit.t < best_hit.t) {
            const prim: usize = @intCast(r_c.hit.prim);
            const u: F = r_c.hit.u;
            const v: F = r_c.hit.v;
            best_hit.t = r_c.hit.t;
            best_hit.interp_coords = lagomath.initVec3(F, 1.0 - u - v, u, v);
            best_hit.geometric_normal = tri3GeometricNormal(mesh_blas.leaf_coords, prim);
            best_hit.mesh_blas = mesh_blas;
            best_hit.elem_idx = prim;
        }
    }
}

// --------------------------------------------------------------------------------------
// Private Helpers
// --------------------------------------------------------------------------------------

fn tri3GeometricNormal(coords: []const F, elem_idx: usize) Vec3F {
    const base = elem_idx * 9;
    const p0 = lagomath.initVec3(F, coords[base + 0], coords[base + 1], coords[base + 2]);
    const p1 = lagomath.initVec3(F, coords[base + 3], coords[base + 4], coords[base + 5]);
    const p2 = lagomath.initVec3(F, coords[base + 6], coords[base + 7], coords[base + 8]);
    return ray_mod.vec3Cross(p1.sub(p0), p2.sub(p0));
}

pub fn buildSingleBlas(
    outer_alloc: std.mem.Allocator,
    mesh: *const types.MeshDescriptor,
    frame_idx: usize,
    blas_idx: i32,
    enable_threading: bool,
) !Blas {
    if (mesh.element_type != .tri3) {
        return error.TinyBvhOnlySupportsTri3;
    }

    const elem_count = mesh.element_count;
    const coords_per_elem = 3 * types.node_coords_dim;
    const frame_coord_base = frame_idx * elem_count * coords_per_elem;
    const coord_len = elem_count * coords_per_elem;

    const leaf_coords = try outer_alloc.dupe(
        F,
        mesh.coordinates[frame_coord_base .. frame_coord_base + coord_len],
    );
    errdefer outer_alloc.free(leaf_coords);

    const leaf_normals = try outer_alloc.dupe(
        F,
        mesh.normals[frame_coord_base .. frame_coord_base + coord_len],
    );
    errdefer outer_alloc.free(leaf_normals);

    const attr_stride: usize = switch (mesh.surface_type) {
        .solid_color => 3,
        .texture => 3 * types.uv_coords_dim,
    };
    const frame_attr_base: usize = switch (mesh.surface_type) {
        .solid_color => frame_idx * elem_count * 3,
        .texture => 0,
    };
    const src_attrs: []const F = switch (mesh.surface_type) {
        .solid_color => mesh.colors,
        .texture => mesh.uvs,
    };
    const attr_len = elem_count * attr_stride;
    const leaf_attrs = try outer_alloc.dupe(
        F,
        src_attrs[frame_attr_base .. frame_attr_base + attr_len],
    );
    errdefer outer_alloc.free(leaf_attrs);

    const layout: c.tbvh_layout = if (comptime F == f64)
        c.TBVH_LAYOUT_BVH4_CPU_DOUBLE
    else
        c.TBVH_LAYOUT_BVH4_CPU;

    var handle_opt: ?*c.tbvh_bvh = null;
    if (c.tbvh_create(layout, null, &handle_opt) != c.TBVH_SUCCESS) {
        return error.TinyBvhCreateFailed;
    }
    const handle = handle_opt orelse return error.TinyBvhCreateFailed;
    errdefer c.tbvh_destroy(handle);

    var settings: c.tbvh_build_settings = undefined;
    c.tbvh_build_settings_default(&settings);
    settings.flags = if (enable_threading)
        settings.flags | c.TBVH_BUILD_THREADED
    else
        settings.flags & ~c.TBVH_BUILD_THREADED;
    _ = c.tbvh_set_build_settings(handle, &settings);

    var verts_f32: []align(16) f32 = &.{};
    errdefer if (verts_f32.len > 0) outer_alloc.free(verts_f32);

    if (comptime F == f64) {
        const geom = c.tbvh_geometryd{
            .vertices = leaf_coords.ptr,
            .vertex_count = @intCast(elem_count * 3),
            .vertex_stride = 24,
            .indices = null,
            .prim_count = @intCast(elem_count),
        };
        if (c.tbvh_buildd(handle, &geom, c.TBVH_QUALITY_DEFAULT) != c.TBVH_SUCCESS) {
            return error.TinyBvhBuildFailed;
        }
    } else {
        verts_f32 = try outer_alloc.alignedAlloc(
            f32,
            std.mem.Alignment.fromByteUnits(16),
            elem_count * 3 * 4,
        );
        for (0..elem_count * 3) |vv| {
            verts_f32[vv * 4 + 0] = leaf_coords[vv * 3 + 0];
            verts_f32[vv * 4 + 1] = leaf_coords[vv * 3 + 1];
            verts_f32[vv * 4 + 2] = leaf_coords[vv * 3 + 2];
            verts_f32[vv * 4 + 3] = 0.0;
        }
        const geom = c.tbvh_geometry{
            .vertices = verts_f32.ptr,
            .vertex_count = @intCast(elem_count * 3),
            .vertex_stride = 16,
            .indices = null,
            .prim_count = @intCast(elem_count),
        };
        if (c.tbvh_build(handle, &geom, c.TBVH_QUALITY_DEFAULT) != c.TBVH_SUCCESS) {
            return error.TinyBvhBuildFailed;
        }
    }

    var info: c.tbvh_info = undefined;
    _ = c.tbvh_get_info(handle, &info);
    const box = AABB{
        .corner_min = .{
            @floatCast(info.aabb_min[0]),
            @floatCast(info.aabb_min[1]),
            @floatCast(info.aabb_min[2]),
        },
        .corner_max = .{
            @floatCast(info.aabb_max[0]),
            @floatCast(info.aabb_max[1]),
            @floatCast(info.aabb_max[2]),
        },
    };

    return .{
        .handle = handle,
        .verts_f32 = verts_f32,
        .leaf_coords = leaf_coords,
        .leaf_normals = leaf_normals,
        .leaf_attrs = leaf_attrs,
        .bounding_box = box,
        .node_count = @intCast(info.node_count),
        .element_type = mesh.element_type,
        .surface_type = mesh.surface_type,
        .material = mesh.material,
        .object_type = mesh.object_type,
        .priority = mesh.priority,
        .refractive_index = mesh.refractive_index,
        .thickness = mesh.thickness,
        .texture = mesh.texture,
        .blas_idx = blas_idx,
    };
}
