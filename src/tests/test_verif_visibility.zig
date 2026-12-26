// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_verif_visibility.zig` (Case E): depth ordering between
//! overlapping meshes (`tri3` and `tri6` rabbits) and seam / winding invariance.

const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const fixture = @import("test_verif_render.zig");

fn makeMesh(
    element: feebee.MeshType,
    coords: []f64,
    connectivity: []usize,
    value: f64,
) feebee.MeshInput {
    const count = element.getNodesNum();
    return .{
        .mesh_type = element,
        .coords = luca.Coords.init(coords, coords.len / 3),
        .connect = luca.Connect.init(connectivity, connectivity.len / count, count),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = value } } },
        } } },
        .material = .unlit,
    };
}

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    try checkRabbitPair(.tri3, allocator, io);
    try checkRabbitPair(.tri6, allocator, io);
    try checkSeamAndWinding(allocator, io);
}

fn loadRabbit(
    comptime element: feebee.MeshType,
    comptime model: []const u8,
    alloc: std.mem.Allocator,
    io: std.Io,
    value: f64,
) !feebee.MeshInput {
    const directory = "data/rabbits/" ++ model ++ "_" ++ @tagName(element) ++ "/";
    const data = try luca.meshio.loadSimData(
        alloc,
        io,
        directory ++ "coords.csv",
        directory ++ "connectivity.csv",
        null,
        null,
    );
    return .{
        .mesh_type = element,
        .coords = data.coords,
        .connect = data.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = value } } },
        } } },
        .material = .unlit,
    };
}

fn checkRabbitPair(
    comptime other: feebee.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const mesh_a = try loadRabbit(.tri3, "riley", alloc, io, 1.0);
    const mesh_b = try loadRabbit(other, "feebs", alloc, io, 0.5);
    const bounds = luca.sceneops.boundsForCoords(&mesh_a.coords);
    const extent = @max(bounds.extent[0], bounds.extent[1]);
    for ([_]feebee.MeshInput{ mesh_a, mesh_b }, [_]f64{ 1.0, -1.0 }) |rabbit, side| {
        for (0..rabbit.coords.mat.rows_num) |ii| {
            const xx = rabbit.coords.mat.get(ii, 0);
            const yy = rabbit.coords.mat.get(ii, 1);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), rabbit.coords.mat.get(ii, 2), 1.0e-14);
            rabbit.coords.getVecSlice(ii)[0] =
                (xx - bounds.center[0] + side * 0.075 * bounds.extent[0]) / extent;
            rabbit.coords.getVecSlice(ii)[1] =
                (yy - bounds.center[1] - side * 0.10 * bounds.extent[1]) / extent;
            rabbit.coords.getVecSlice(ii)[2] = -1.0;
        }
    }

    const depth_tol: f64 = 1.0e-9;
    const cam = fixture.camera(.{ 120, 60 }, 54.0, .{ 60.0, 30.0 });
    const mask_a = try fixture.render(alloc, io, &.{cam}, &.{mesh_a});
    for ([_]f64{ 1.0e-3, 2.0 * depth_tol }) |gap| {
        for ([_]f64{ -1.0, 1.0 }) |sign| {
            var scratch = std.heap.ArenaAllocator.init(allocator);
            defer scratch.deinit();
            const local = scratch.allocator();
            const depth = 1.0 / (1.0 + sign * gap);
            for (0..mesh_b.coords.mat.rows_num) |ii| {
                mesh_b.coords.getVecSlice(ii)[2] = -depth;
            }
            const mask_b = try fixture.render(local, io, &.{cam}, &.{mesh_b});
            const forward = try fixture.render(local, io, &.{cam}, &.{ mesh_a, mesh_b });
            const reverse = try fixture.render(local, io, &.{cam}, &.{ mesh_b, mesh_a });
            var overlap: usize = 0;
            for (mask_a.slice, mask_b.slice, forward.slice, reverse.slice) |ma, mb, fwd, rev| {
                overlap += @intFromBool(ma != 0.0 and mb != 0.0);
                const expected = if (ma != 0.0 and (mb == 0.0 or sign < 0.0)) ma else mb;
                try std.testing.expectEqual(expected, fwd);
                try std.testing.expectEqual(expected, rev);
            }
            try std.testing.expect(overlap > 10);
        }
    }
}

fn checkSeamAndWinding(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const cam = fixture.camera(.{ 40, 32 }, 40.0, .{ 20.0, 16.0 });
    var coords = [_]f64{
        -0.28, -0.27, -1.0,
        0.23,  -0.27, -1.0,
        0.23,  0.23,  -1.0,
        -0.28, 0.23,  -1.0,
    };
    var connect_ccw = [_]usize{ 0, 1, 2, 0, 2, 3 };
    var connect_cw = [_]usize{ 0, 2, 1, 0, 3, 2 };
    const mesh_ccw = makeMesh(.tri3, &coords, &connect_ccw, 1.0);
    const mesh_cw = makeMesh(.tri3, &coords, &connect_cw, 1.0);
    const img_ccw = try fixture.render(alloc, io, &.{cam}, &.{mesh_ccw});
    const img_cw = try fixture.render(alloc, io, &.{cam}, &.{mesh_cw});

    var covered: usize = 0;
    for (img_ccw.slice, img_cw.slice) |ccw_v, cw_v| {
        try std.testing.expectEqual(ccw_v, cw_v);
        if (ccw_v == 1.0) {
            covered += 1;
        }
    }
    try std.testing.expect(covered > 100);
}
