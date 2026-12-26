// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Shared `.ray_cast` verification helpers mirroring Riley's `test_verif_render.zig`.

const std = @import("std");
const internals = @import("feebee_internal");
const luca = @import("luca");
const feebee = @import("feebee");
const lm = luca.lagomath;

pub const material_channels = [_]feebee.FuncChannel{
    .{
        .builtin = .linear,
        .params = .{ .settings = .{ .linear = .{ .coeffs = .{ 0.0, 1.0, 0.0 } } } },
    },
    .{
        .builtin = .linear,
        .params = .{ .settings = .{ .linear = .{ .coeffs = .{ 0.0, 0.0, 1.0 } } } },
    },
    .{
        .builtin = .constant,
        .params = .{ .settings = .{ .constant = .{ .value = 1.0 } } },
    },
};

pub fn camera(size: [2]u32, focal_px: f64, principal: [2]f64) feebee.CameraInput {
    return .{
        .pixels_num = size,
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = focal_px,
        .principal_point_px = principal,
        .mode = .{ .ray_cast = .{
            .sub_sample = 1,
            .background_value = 0.0,
        } },
    };
}

pub fn parentNodes(comptime element: feebee.MeshType) [element.getNodesNum()][2]f64 {
    return if (element == .tri3)
        .{ .{ 0.0, 0.0 }, .{ 1.0, 0.0 }, .{ 0.0, 1.0 } }
    else
        luca.shapefun.parentNodeCoords(element.getNodesNum());
}

pub fn render(
    alloc: std.mem.Allocator,
    io: std.Io,
    cameras: []const feebee.CameraInput,
    meshes: []const feebee.MeshInput,
) !lm.NDArray(f64) {
    return (try feebee.render(
        alloc,
        io,
        cameras,
        meshes,
        .{
            .save_strategy = .memory,
            .parallel = .serial,
        },
        null,
    )) orelse error.NoVerificationImage;
}

pub fn solveRayOnElem(
    comptime element: feebee.MeshType,
    cam_prep: *const luca.cameraprojops.CameraPrepared,
    elem_coords: []const f64,
    ideal_x_px: f64,
    ideal_y_px: f64,
) ?[2]f64 {
    const cam_ray = cam_prep.rayFromIdealRasterPoint(ideal_x_px, ideal_y_px);
    const prim_ray = internals.ray.Ray{
        .origin = cam_ray.origin,
        .direction = cam_ray.dir,
    };
    const hit = switch (element) {
        .tri3, .tri3opt => internals.intersect.intersectTri3(prim_ray, elem_coords),
        .quad4 => internals.intersect.intersectQuad4(prim_ray, elem_coords),
        .tri6 => internals.intersect.intersectCurvedElem(
            6,
            prim_ray,
            internals.intersect.buildRayProjectionBasis(prim_ray),
            elem_coords,
        ),
        .quad8 => internals.intersect.intersectCurvedElem(
            8,
            prim_ray,
            internals.intersect.buildRayProjectionBasis(prim_ray),
            elem_coords,
        ),
        .quad9 => internals.intersect.intersectCurvedElem(
            9,
            prim_ray,
            internals.intersect.buildRayProjectionBasis(prim_ray),
            elem_coords,
        ),
    };
    if (!std.math.isFinite(hit.t)) {
        return null;
    }
    if (element == .tri3 or element == .tri3opt) {
        return .{ hit.interp_coords.vec[1], hit.interp_coords.vec[2] };
    }
    return .{ hit.interp_coords.vec[0], hit.interp_coords.vec[1] };
}
