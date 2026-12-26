// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_verif_solver.zig` (Case A1): verifies Feebee's ray-element
//! intersection kernels on `distort_shear` and `distort_bulge` across all 5 element
//! types (`tri3`, `tri6`, `quad4`, `quad8`, `quad9`).

const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const support = @import("test_support.zig");
const fixture = @import("test_verif_render.zig");

const F = feebee.F;

const SamplePoint = struct {
    xi_true: F,
    eta_true: F,
};

const tri_points = [_]SamplePoint{
    .{ .xi_true = 1.0 / 3.0, .eta_true = 1.0 / 3.0 },
    .{ .xi_true = 0.05, .eta_true = 0.05 },
    .{ .xi_true = 0.90, .eta_true = 0.05 },
    .{ .xi_true = 0.05, .eta_true = 0.90 },
    .{ .xi_true = 0.20, .eta_true = 0.35 },
    .{ .xi_true = 0.65, .eta_true = 0.20 },
};

const quad_points = [_]SamplePoint{
    .{ .xi_true = 0.0, .eta_true = 0.0 },
    .{ .xi_true = -0.90, .eta_true = -0.90 },
    .{ .xi_true = 0.90, .eta_true = -0.90 },
    .{ .xi_true = 0.90, .eta_true = 0.90 },
    .{ .xi_true = -0.90, .eta_true = 0.90 },
    .{ .xi_true = -0.35, .eta_true = 0.55 },
};

fn projectWorldToIdealRaster(
    cam_prep: *const luca.cameraprojops.CameraPrepared,
    world_pt: [3]F,
) [2]F {
    const rel = luca.lagomath.initVec3(
        F,
        world_pt[0] - cam_prep.pos_world.vec[0],
        world_pt[1] - cam_prep.pos_world.vec[1],
        world_pt[2] - cam_prep.pos_world.vec[2],
    );
    const rot = cam_prep.rot_world.matrix;
    const cx = rot.get(0, 0) * rel.vec[0] +
        rot.get(1, 0) * rel.vec[1] +
        rot.get(2, 0) * rel.vec[2];
    const cy = rot.get(0, 1) * rel.vec[0] +
        rot.get(1, 1) * rel.vec[1] +
        rot.get(2, 1) * rel.vec[2];
    const cz = rot.get(0, 2) * rel.vec[0] +
        rot.get(1, 2) * rel.vec[1] +
        rot.get(2, 2) * rel.vec[2];
    const focal_px = cam_prep.calcFocalPx();
    const offsets = cam_prep.calcRasterOffsets();
    const inv_neg_z = 1.0 / (-cz);
    return .{
        offsets.x_off + focal_px.fx * (cx * inv_neg_z),
        offsets.y_off - focal_px.fy * (cy * inv_neg_z),
    };
}

fn checkCase(
    comptime mesh_type: feebee.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    points: []const SamplePoint,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const data_dir = try std.fmt.allocPrint(
        local_alloc,
        "data/edge/{s}_distort_{s}",
        .{ @tagName(mesh_type), case_name },
    );
    const sim_data = try support.loadData(local_alloc, io, data_dir);
    const frame_idx = if (sim_data.field) |field|
        @min(@as(usize, 6), field.getTimeN() - 1)
    else
        0;

    const nodes_num = mesh_type.getNodesNum();
    var elem_coords: [nodes_num * 3]F = undefined;
    const elem_nodes = sim_data.connect.getElem(0);
    for (0..nodes_num) |nn| {
        const node_id = elem_nodes[nn];
        var cx = sim_data.coords.x(node_id);
        var cy = sim_data.coords.y(node_id);
        var cz = sim_data.coords.z(node_id);
        if (sim_data.field) |field| {
            cx += field.array.get(&[_]usize{ frame_idx, node_id, 0 });
            cy += field.array.get(&[_]usize{ frame_idx, node_id, 1 });
            cz += field.array.get(&[_]usize{ frame_idx, node_id, 2 });
        }
        elem_coords[nn * 3 + 0] = cx;
        elem_coords[nn * 3 + 1] = cy;
        elem_coords[nn * 3 + 2] = cz;
    }

    const cam_prep = try support.initCameraForCoords(
        local_alloc,
        &sim_data.coords,
        .{ 800, 500 },
        1.15,
    );

    for (points) |pt| {
        const weights = luca.shapefun.shapeWeights(nodes_num, pt.xi_true, pt.eta_true);
        var world_pt = [3]F{ 0.0, 0.0, 0.0 };
        for (0..nodes_num) |nn| {
            world_pt[0] += weights[nn] * elem_coords[nn * 3 + 0];
            world_pt[1] += weights[nn] * elem_coords[nn * 3 + 1];
            world_pt[2] += weights[nn] * elem_coords[nn * 3 + 2];
        }
        const ideal_px = projectWorldToIdealRaster(&cam_prep, world_pt);
        const solved = fixture.solveRayOnElem(
            mesh_type,
            &cam_prep,
            &elem_coords,
            ideal_px[0],
            ideal_px[1],
        ) orelse return error.SolverMissed;

        try std.testing.expectApproxEqAbs(
            pt.xi_true,
            solved[0],
            support.verif_tol.para_abs,
        );
        try std.testing.expectApproxEqAbs(
            pt.eta_true,
            solved[1],
            support.verif_tol.para_abs,
        );

        const rec_weights = luca.shapefun.shapeWeights(nodes_num, solved[0], solved[1]);
        var rec_world = [3]F{ 0.0, 0.0, 0.0 };
        for (0..nodes_num) |nn| {
            rec_world[0] += rec_weights[nn] * elem_coords[nn * 3 + 0];
            rec_world[1] += rec_weights[nn] * elem_coords[nn * 3 + 1];
            rec_world[2] += rec_weights[nn] * elem_coords[nn * 3 + 2];
        }
        const rec_px = projectWorldToIdealRaster(&cam_prep, rec_world);
        const reproj_err = std.math.hypot(rec_px[0] - ideal_px[0], rec_px[1] - ideal_px[1]);
        try std.testing.expect(reproj_err <= support.verif_tol.reproj_abs_px);
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    try checkCase(.tri3, allocator, io, "shear", &tri_points);
    try checkCase(.tri6, allocator, io, "shear", &tri_points);
    try checkCase(.quad4, allocator, io, "shear", &quad_points);
    try checkCase(.quad8, allocator, io, "shear", &quad_points);
    try checkCase(.quad9, allocator, io, "shear", &quad_points);

    try checkCase(.tri6, allocator, io, "bulge", &tri_points);
    try checkCase(.quad8, allocator, io, "bulge", &quad_points);
    try checkCase(.quad9, allocator, io, "bulge", &quad_points);
}
