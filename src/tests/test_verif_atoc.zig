// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_verif_atoc.zig` (Cases A2 lens reprojection, B silhouette and
//! edge crossings, and A1/C material reprojection) using Feebee's `.ray_cast` mode.

const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const lm = luca.lagomath;
const fixture = @import("test_verif_render.zig");

const Point = @Vector(2, f64);
const focal_px: f64 = 0.05 / 5.3e-6;
const size = [2]u32{ 144, 120 };
const center: Point = .{ 72.0, 60.0 };
const probe_size = [2]u32{ 32, 32 };
const probe_pixel = 16;
const probe_center: Point = @splat(@as(f64, probe_pixel) + 0.5);

const View = struct {
    level: f64 = 0.25,
    span_px: f64,
    angle: f64 = 0.0,
    aspect: f64 = 1.0,
    offset: Point = .{ 0.049, -0.046 },

    fn rotate(self: View, xy: Point) Point {
        const cos_a = @cos(self.angle);
        const sin_a = @sin(self.angle);
        return .{ cos_a * xy[0] - sin_a * xy[1], sin_a * xy[0] + cos_a * xy[1] };
    }

    fn unproject(self: View, pixel: Point) Point {
        const xy = (View{ .span_px = self.span_px, .angle = -self.angle }).rotate(
            (pixel - center) * Point{ 1.0, -1.0 } / @as(Point, @splat(self.span_px)),
        );
        return xy / Point{ self.aspect, 1.0 };
    }
};

const views = [_]View{
    .{ .span_px = 12.26415 },
    .{ .span_px = 6.0, .angle = 0.02, .offset = .{ 0.0, 0.0 } },
    .{ .span_px = 20.0, .level = -0.18, .angle = 0.27, .offset = .{ -0.048, 0.047 } },
    .{ .span_px = 24.0, .level = 0.36, .angle = 0.72, .aspect = 1.45 },
    .{ .span_px = 32.0, .level = -0.28, .angle = 1.43, .offset = .{ 0.048, 0.0 } },
    .{ .span_px = 33.0, .level = 0.30, .angle = 2.10, .offset = .{ -0.040, -0.047 } },
    .{ .span_px = 45.0, .level = 0.10, .angle = 0.34, .aspect = 0.50 },
    .{ .span_px = 52.0, .level = -0.19, .angle = 0.13, .offset = .{ 0.0, 0.0 } },
    .{
        .span_px = 54.0,
        .level = 0.34,
        .angle = 1.51,
        .aspect = 0.76,
        .offset = .{ 0.041, 0.045 },
    },
    .{
        .span_px = 63.0,
        .level = 0.18,
        .angle = 0.46,
        .aspect = 0.83,
        .offset = .{ 0.0, -0.050 },
    },
};

const Lens = enum {
    none,
    mild_barrel,
    pincushion,
    barrel,
    hook,
    mixed,
    extended,
    poly,
    combined,
    extended_combined,
};

const render_lenses = [_]Lens{
    .barrel,
    .mixed,
    .extended,
    .poly,
    .combined,
    .extended_combined,
};

const poly_coeffs = [_]f64{
    0.0,  0.0,  0.0,   0.0,  0.0,  0.0,
    0.42, 0.08, -0.20, 0.26, 0.12, -0.36,
};

const Family = enum {
    t3_a,
    t3_b,
    q4_a,
    q4_b,
    t6_a,
    t6_b,
    t6_c,
    q8_a,
    q8_b,
    q8_c,
    q9_a,
    q9_b,
    q9_c,

    fn element(comptime self: Family) feebee.MeshType {
        return switch (self) {
            .t3_a, .t3_b => .tri3,
            .q4_a, .q4_b => .quad4,
            .t6_a, .t6_b, .t6_c => .tri6,
            .q8_a, .q8_b, .q8_c => .quad8,
            .q9_a, .q9_b, .q9_c => .quad9,
        };
    }
};

fn brown(lens: Lens) feebee.BrownConParams {
    return switch (lens) {
        .mild_barrel => .{ .k1 = -0.75 },
        .pincushion => .{ .k1 = 0.75 },
        .barrel, .combined => .{ .k1 = -10.0 },
        .hook => .{ .k1 = -5.0, .k2 = -100.0, .k3 = -30000.0 },
        .mixed, .extended, .extended_combined => .{
            .k1 = -10.0,
            .k2 = 80.0,
            .p1 = 0.003,
            .p2 = -0.004,
        },
        .none, .poly => .{},
    };
}

fn lensInput(lens: Lens) !feebee.DistortParams {
    return switch (lens) {
        .none => .none,
        .mild_barrel, .pincushion, .barrel, .hook, .mixed => .{
            .brown_con = brown(lens),
        },
        .poly => .{ .poly = try luca.PolyMap.init(2, .displacement, &poly_coeffs) },
        .combined => .{ .brown_con_poly = .{
            .brown_con = brown(lens),
            .poly = try luca.PolyMap.init(2, .displacement, &poly_coeffs),
        } },
        .extended, .extended_combined => extended: {
            const base = brown(lens);
            const model: feebee.BrownConExtParams = .{
                .k1 = base.k1,
                .k2 = base.k2,
                .p1 = base.p1,
                .p2 = base.p2,
                .k4 = 0.35,
                .s1 = 0.02,
                .s3 = -0.015,
            };
            if (lens == .extended) {
                break :extended .{ .brown_con_ext = model };
            }
            break :extended .{ .brown_con_ext_poly = .{
                .brown_con_ext = model,
                .poly = try luca.PolyMap.init(2, .displacement, &poly_coeffs),
            } };
        },
    };
}

fn distort(lens: Lens, q_pt: Point) Point {
    const xx = q_pt[0];
    const yy = q_pt[1];
    const rr = xx * xx + yy * yy;
    const bp = brown(lens);
    const extended = lens == .extended or lens == .extended_combined;
    const radial = (1.0 + rr * (bp.k1 + rr * (bp.k2 + rr * bp.k3))) /
        (if (extended) 1.0 + 0.35 * rr else 1.0);
    const uu = xx * radial + 2.0 * bp.p1 * xx * yy + bp.p2 * (rr + 2.0 * xx * xx) +
        if (extended) 0.02 * rr else 0.0;
    const vv = yy * radial + bp.p1 * (rr + 2.0 * yy * yy) + 2.0 * bp.p2 * xx * yy -
        if (extended) 0.015 * rr else 0.0;
    return switch (lens) {
        .poly, .combined, .extended_combined => .{
            uu + 0.42 * uu * uu - 0.20 * uu * vv + 0.12 * vv * vv,
            vv + 0.08 * uu * uu + 0.26 * uu * vv - 0.36 * vv * vv,
        },
        else => .{ uu, vv },
    };
}

fn qualifyLens(lens: Lens) !void {
    const hh = 1.0e-6;
    for (0..25) |ii| {
        for (0..25) |jj| {
            const q_pt: Point = .{
                0.006 * @as(f64, @floatFromInt(ii)) - 0.072,
                0.006 * @as(f64, @floatFromInt(jj)) - 0.072,
            };
            const dx = (distort(lens, q_pt + Point{ hh, 0.0 }) -
                distort(lens, q_pt - Point{ hh, 0.0 })) / @as(Point, @splat(2.0 * hh));
            const dy = (distort(lens, q_pt + Point{ 0.0, hh }) -
                distort(lens, q_pt - Point{ 0.0, hh })) / @as(Point, @splat(2.0 * hh));
            const offdiag = 0.5 * (dy[0] + dx[1]);
            try std.testing.expect(@min(dx[0], dy[1]) - @abs(offdiag) > 0.5);
        }
    }
}

pub fn runLens(allocator: std.mem.Allocator, io: std.Io) !void {
    _ = io;
    for (std.enums.values(Lens)) |lens| {
        errdefer std.debug.print("A2 lens {s}\n", .{@tagName(lens)});
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        try qualifyLens(lens);
        var cam = fixture.camera(.{ 1024, 1024 }, focal_px, .{ 512.0, 512.0 });
        cam.distort = try lensInput(lens);
        const prepared = try luca.cameraprojops.CameraPrepared.init(
            arena.allocator(),
            cam.asLuca(),
        );
        const probes = [_]Point{
            .{ 0.0, 0.0 },
            .{ 0.053, 0.0 },
            .{ 0.053, 0.053 },
            .{ -0.052, 0.051 },
            .{ 0.032, -0.047 },
        };
        for (probes) |pt| {
            const expected = @as(Point, @splat(512.0)) + @as(Point, @splat(focal_px)) * pt;
            const observed = @as(Point, @splat(512.0)) +
                @as(Point, @splat(focal_px)) * distort(lens, pt);
            const actual = try prepared.calcPinholeRasterPoint(observed[0], observed[1]);
            try std.testing.expectApproxEqAbs(expected[0], actual[0], 1.0e-5);
            try std.testing.expectApproxEqAbs(expected[1], actual[1], 1.0e-5);
        }
    }
}

fn surface(family: Family, pt: Point, dd: f64) [3]f64 {
    const uu = pt[0];
    const vv = pt[1];
    const u_sq = uu * uu;
    const v_sq = vv * vv;
    return switch (family) {
        .t3_a => .{ (1.0 + dd / 2.0) * uu + dd * vv / 2.0, vv, 1.0 },
        .t3_b => .{ uu, vv, 1.0 + dd * uu / 2.0 + dd * vv / 4.0 },
        .q4_a => .{ uu, vv * (1.0 + dd * uu / 2.0), 1.0 },
        .q4_b => .{ uu, vv, 1.0 + dd * uu * vv / 4.0 },
        .t6_a => .{ uu + dd * u_sq / 2.0, vv, 1.0 },
        .t6_b => .{ uu + dd * uu * (1.0 - uu - vv), vv, 1.0 },
        .t6_c => .{ uu, vv, 1.0 + dd * u_sq },
        .q8_a => .{ uu, vv * (1.0 + dd * u_sq / 4.0), 1.0 },
        .q8_b => .{ uu + dd / 6.0 * (1.0 - u_sq) * (1.0 + vv / 2.0), vv, 1.0 },
        .q8_c => .{ uu, vv * (1.0 + dd * u_sq / 4.0), 1.0 + dd * u_sq / 8.0 },
        .q9_a => .{ uu, vv + dd * u_sq * v_sq / 4.0, 1.0 },
        .q9_b => .{ uu + dd * (1.0 - u_sq) * (1.0 - v_sq) / 4.0, vv, 1.0 },
        .q9_c => .{ uu, vv + dd * u_sq * v_sq / 4.0, 1.0 + dd * u_sq / 4.0 },
    };
}

fn inverseQuadratic(value: f64, linear: f64, quadratic: f64) f64 {
    return 2.0 * value / (linear + @sqrt(linear * linear + 4.0 * quadratic * value));
}

fn inverseParabolic(value: f64, quadratic: f64) f64 {
    return 2.0 * value / (1.0 + @sqrt(1.0 - 4.0 * quadratic * value * value));
}

fn inverseSurface(family: Family, projected: Point, dd: f64) Point {
    const xx = projected[0];
    const yy = projected[1];
    return switch (family) {
        .t3_a => .{ (xx - dd * yy / 2.0) / (1.0 + dd / 2.0), yy },
        .t3_b => projected / @as(Point, @splat(1.0 - dd * xx / 2.0 - dd * yy / 4.0)),
        .q4_a => .{ xx, yy / (1.0 + dd * xx / 2.0) },
        .q4_b => projected * @as(Point, @splat(2.0 / (1.0 + @sqrt(1.0 - dd * xx * yy)))),
        .t6_a => .{ inverseQuadratic(xx, 1.0, dd / 2.0), yy },
        .t6_b => .{ inverseQuadratic(xx, 1.0 + dd * (1.0 - yy), -dd), yy },
        .t6_c => blk: {
            const uu = inverseParabolic(xx, dd);
            break :blk .{ uu, yy * (1.0 + dd * uu * uu) };
        },
        .q8_a => .{ xx, yy / (1.0 + dd * xx * xx / 4.0) },
        .q8_b => .{
            inverseQuadratic(xx - dd / 6.0 * (1.0 + yy / 2.0), 1.0, -dd / 6.0 * (1.0 + yy / 2.0)),
            yy,
        },
        .q8_c, .q9_c => curved: {
            const uu = inverseParabolic(xx, dd / (if (family == .q8_c) @as(f64, 8.0) else 4.0));
            const qq = dd * uu * uu / 4.0;
            const vv = if (family == .q8_c)
                yy * (1.0 + qq / 2.0) / (1.0 + qq)
            else
                inverseQuadratic(yy * (1.0 + qq), 1.0, qq);
            break :curved .{ uu, vv };
        },
        .q9_a => .{ xx, inverseQuadratic(yy, 1.0, dd * xx * xx / 4.0) },
        .q9_b => .{
            inverseQuadratic(
                xx - dd * (1.0 - yy * yy) / 4.0,
                1.0,
                -dd * (1.0 - yy * yy) / 4.0,
            ),
            yy,
        },
    };
}

fn world(family: Family, pt: Point, view: View) [3]f64 {
    const xyz = surface(family, pt, view.level);
    const xy = view.rotate(.{ xyz[0] * view.aspect, xyz[1] });
    const scale = view.span_px / focal_px;
    return .{
        xy[0] * scale + view.offset[0] * xyz[2],
        xy[1] * scale - view.offset[1] * xyz[2],
        -xyz[2],
    };
}

fn project(xyz: [3]f64) Point {
    return .{ -xyz[0] / xyz[2], xyz[1] / xyz[2] };
}

fn bracket(comptime element: feebee.MeshType, pt: Point) f64 {
    if (!std.math.isFinite(pt[0]) or !std.math.isFinite(pt[1])) {
        return -std.math.inf(f64);
    }
    return if (element == .tri3 or element == .tri6)
        @min(pt[0], pt[1], 1.0 - pt[0] - pt[1])
    else
        1.0 - @max(@abs(pt[0]), @abs(pt[1]));
}

fn checkMaterial(actual: [2]f64, expected: Point) !void {
    try std.testing.expectApproxEqAbs(expected[0], actual[0], 5.0e-7);
    try std.testing.expectApproxEqAbs(expected[1], actual[1], 5.0e-7);
}

fn prepareMesh(
    comptime element: feebee.MeshType,
    coords: []f64,
    connect: []usize,
    stages: *[1]feebee.ShaderPipeStageInput,
) feebee.MeshInput {
    for (connect, 0..) |*node, ii| {
        node.* = ii;
    }
    return .{
        .mesh_type = element,
        .coords = luca.Coords.init(coords, connect.len),
        .connect = luca.Connect.init(connect, 1, connect.len),
        .disp = null,
        .shaders = .{ .multifield_pipe = luca.shaderops.identityMulti(
            3,
            .{ .func_multi = .{ .channels = &fixture.material_channels } },
            stages,
        ) },
        .material = .unlit,
    };
}

fn makeCamera(lens: Lens, dimensions: [2]u32, principal: Point) !feebee.CameraInput {
    var result = fixture.camera(dimensions, focal_px, principal);
    result.render_format = .{ .multifield = 3 };
    result.distort = try lensInput(lens);
    return result;
}

pub fn runMaterial(allocator: std.mem.Allocator, io: std.Io) !void {
    inline for (std.enums.values(Family)) |family| {
        for (views) |view| {
            try checkMaterialFamily(family, allocator, io, view);
        }
    }
}

fn checkMaterialFamily(
    comptime family: Family,
    allocator: std.mem.Allocator,
    io: std.Io,
    view: View,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const element = comptime family.element();
    const node_count = element.getNodesNum();
    var coords: [node_count][3]f64 = undefined;
    for (fixture.parentNodes(element), &coords) |pt, *node| {
        node.* = world(family, pt, view);
    }
    const flat_coords: *[node_count * 3]f64 = @ptrCast(&coords);
    var connect: [node_count]usize = undefined;
    var stages: [1]feebee.ShaderPipeStageInput = undefined;
    const mesh = prepareMesh(element, flat_coords, &connect, &stages);
    const focal: Point = @splat(focal_px);
    const principal = center - focal * view.offset;
    const cam = try makeCamera(.none, size, principal);
    const prepared = try luca.cameraprojops.CameraPrepared.init(alloc, cam.asLuca());
    const triangle = element == .tri3 or element == .tri6;
    const points: [8]Point = if (triangle)
        .{
            .{ 0.2, 0.3 },
            .{ 0.02, 0.6 },
            .{ 0.78, 0.18 },
            .{ 0.1, 0.85 },
            .{ 0.7, 0.016 },
            .{ 0.04, 0.04 },
            .{ 0.45, 0.24 },
            .{ 0.33, 0.33 },
        }
    else
        .{
            .{ 0.18, -0.28 },
            .{ -0.94, 0.67 },
            .{ 0.86, 0.91 },
            .{ 0.91, -0.88 },
            .{ -0.84, -0.87 },
            .{ 0.61, 0.61 },
            .{ 0.0, 0.0 },
            .{ 0.0, 0.91 },
        };

    errdefer std.debug.print("A1/C family {s}, view {any}\n", .{ @tagName(family), view });
    for (points) |pt| {
        errdefer std.debug.print("A1 probe {any}\n", .{pt});
        const target = principal + focal * project(world(family, pt, view));
        const solved = fixture.solveRayOnElem(
            element,
            &prepared,
            flat_coords,
            target[0],
            target[1],
        ) orelse return error.SolverMissed;
        try checkMaterial(solved, pt);
    }

    const image = try fixture.render(alloc, io, &.{cam}, &.{mesh});
    var hits: usize = 0;
    for (0..size[1]) |yy| {
        for (0..size[0]) |xx| {
            const pixel: Point = .{
                @as(f64, @floatFromInt(xx)) + 0.5,
                @as(f64, @floatFromInt(yy)) + 0.5,
            };
            const expected = inverseSurface(family, view.unproject(pixel), view.level);
            const margin = bracket(element, expected);
            if (@abs(margin) < 1.0e-5) {
                continue;
            }
            const covered = image.get(&.{ 0, 0, 2, yy, xx }) == 1.0;
            errdefer std.debug.print(
                "C1 ({d},{d}) expected {any}, margin={d}\n",
                .{ xx, yy, expected, margin },
            );
            try std.testing.expectEqual(margin > 0.0, covered);
            if (!covered) {
                continue;
            }
            hits += 1;
            try checkMaterial(
                .{ image.get(&.{ 0, 0, 0, yy, xx }), image.get(&.{ 0, 0, 1, yy, xx }) },
                expected,
            );
        }
    }
    try std.testing.expect(hits > 6);

    for (render_lenses) |lens| {
        var cameras: [points.len]feebee.CameraInput = undefined;
        for (&cameras, points) |*out_cam, pt| {
            const observed = focal * distort(lens, project(world(family, pt, view)));
            out_cam.* = try makeCamera(lens, probe_size, probe_center - observed);
        }
        const dist_img = try fixture.render(alloc, io, &cameras, &.{mesh});
        for (points, 0..) |pt, ii| {
            errdefer std.debug.print("C2 lens {s} probe {d}\n", .{ @tagName(lens), ii });
            try std.testing.expectEqual(
                @as(f64, 1.0),
                dist_img.get(&.{ ii, 0, 2, probe_pixel, probe_pixel }),
            );
            try checkMaterial(
                .{
                    dist_img.get(&.{ ii, 0, 0, probe_pixel, probe_pixel }),
                    dist_img.get(&.{ ii, 0, 1, probe_pixel, probe_pixel }),
                },
                pt,
            );
        }
    }
}

const BoundarySegment = struct {
    start: Point,
    end: Point,
};
const boundary_margin = 0.001;

fn maskAt(segments: []const BoundarySegment, pixel: Point) ?bool {
    var inside = false;
    for (segments) |seg| {
        const edge = seg.end - seg.start;
        const offset = pixel - seg.start;
        const along = @reduce(.Add, offset * edge);
        const cross = edge[0] * offset[1] - edge[1] * offset[0];
        const len_sq = @reduce(.Add, edge * edge);
        if (along >= 0.0 and along <= len_sq and
            cross * cross < boundary_margin * boundary_margin * len_sq)
        {
            return null;
        }
        if ((seg.start[1] > pixel[1]) != (seg.end[1] > pixel[1])) {
            const crossing = seg.start[0] + offset[1] * edge[0] / edge[1];
            if (pixel[0] < crossing) {
                inside = !inside;
            }
        }
    }
    return inside;
}

pub fn runBoundary(allocator: std.mem.Allocator, io: std.Io) !void {
    inline for (.{
        Family.t3_a,
        Family.q4_a,
        Family.q4_b,
        Family.t6_b,
        Family.t6_c,
        Family.q8_b,
        Family.q8_c,
        Family.q9_b,
        Family.q9_c,
    }) |family| {
        for (views) |view| {
            try checkBoundaryFamily(family, allocator, io, view);
        }
    }
}

fn checkBoundaryFamily(
    comptime family: Family,
    allocator: std.mem.Allocator,
    io: std.Io,
    view: View,
) !void {
    const element = comptime family.element();
    const count = element.getNodesNum();
    const triangle = element == .tri3 or element == .tri6;
    const corners = if (triangle) 3 else 4;
    const nodes = fixture.parentNodes(element);
    const focal: Point = @splat(focal_px);
    const lenses = [_]Lens{.none} ++ render_lenses;
    var coords: [count][3]f64 = undefined;
    var connect: [count]usize = undefined;
    var stages: [1]feebee.ShaderPipeStageInput = undefined;
    for (nodes, &coords) |pt, *coord| {
        coord.* = world(family, pt, view);
    }
    const mesh = prepareMesh(
        element,
        @as(*[count * 3]f64, @ptrCast(&coords)),
        &connect,
        &stages,
    );

    for (lenses) |lens| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        errdefer std.debug.print(
            "B fixture {s}, lens {s}, view {any}\n",
            .{ @tagName(family), @tagName(lens), view },
        );
        const principal = center - focal * distort(lens, view.offset);
        const cam = try makeCamera(lens, size, principal);
        const mask = try fixture.render(alloc, io, &.{cam}, &.{mesh});

        const segment_count = 128;
        var polygon: [corners * segment_count]Point = undefined;
        for (0..corners) |ii| {
            const start: Point = nodes[ii];
            const end: Point = nodes[(ii + 1) % corners];
            for (0..segment_count) |jj| {
                const tt: f64 = @as(f64, @floatFromInt(jj)) / segment_count;
                const pt = start + (end - start) * @as(Point, @splat(tt));
                polygon[ii * segment_count + jj] = principal +
                    focal * distort(lens, project(world(family, pt, view)));
            }
        }

        const matching_mask: ?lm.NDArray(f64) = if (element == .quad9) blk: {
            var b_coords: [8][3]f64 = coords[0..8].*;
            var b_connect: [8]usize = undefined;
            var b_stages: [1]feebee.ShaderPipeStageInput = undefined;
            const b_mesh = prepareMesh(
                .quad8,
                @as(*[24]f64, @ptrCast(&b_coords)),
                &b_connect,
                &b_stages,
            );
            break :blk try fixture.render(alloc, io, &.{cam}, &.{b_mesh});
        } else null;

        var hits: usize = 0;
        var segments: [polygon.len]BoundarySegment = undefined;
        for (0..size[1]) |yy| {
            const py = @as(f64, @floatFromInt(yy)) + 0.5;
            var count_on_row: usize = 0;
            var prev = polygon[polygon.len - 1];
            for (polygon) |curr| {
                if (@min(prev[1], curr[1]) <= py + boundary_margin and
                    @max(prev[1], curr[1]) >= py - boundary_margin)
                {
                    segments[count_on_row] = .{ .start = prev, .end = curr };
                    count_on_row += 1;
                }
                prev = curr;
            }
            for (0..size[0]) |xx| {
                const pixel: Point = .{ @as(f64, @floatFromInt(xx)) + 0.5, py };
                const actual = mask.get(&.{ 0, 0, 2, yy, xx }) == 1.0;
                if (matching_mask) |other| {
                    try std.testing.expectEqual(
                        actual,
                        other.get(&.{ 0, 0, 2, yy, xx }) == 1.0,
                    );
                }
                const expected = maskAt(segments[0..count_on_row], pixel) orelse continue;
                errdefer std.debug.print("B1 pixel ({d},{d})\n", .{ xx, yy });
                try std.testing.expectEqual(expected, actual);
                hits += @intFromBool(expected);
            }
        }
        try std.testing.expect(hits > 6);

        const edge_fractions = [_]f64{ 0.025, 0.19, 0.50, 0.81, 0.975 };
        const interior: Point = if (triangle) .{ 1.0 / 3.0, 1.0 / 3.0 } else .{ 0.0, 0.0 };
        var cameras: [corners * edge_fractions.len * 2]feebee.CameraInput = undefined;
        for (0..corners) |edge| {
            const start: Point = nodes[edge];
            const end: Point = nodes[(edge + 1) % corners];
            for (edge_fractions, 0..) |tt, sample| {
                const b_pt = start + (end - start) * @as(Point, @splat(tt));
                for ([_]f64{ -0.001, 0.001 }, 0..) |delta, side| {
                    const pt = b_pt + (interior - b_pt) * @as(Point, @splat(delta));
                    const observed = focal * distort(lens, project(world(family, pt, view)));
                    const idx = 2 * (edge * edge_fractions.len + sample) + side;
                    cameras[idx] = try makeCamera(lens, probe_size, probe_center - observed);
                }
            }
        }
        const edge_hits = try fixture.render(alloc, io, &cameras, &.{mesh});
        for (0..cameras.len) |ii| {
            errdefer std.debug.print("B2 edge probe {d}\n", .{ii});
            try std.testing.expectEqual(
                ii % 2 == 1,
                edge_hits.get(&.{ ii, 0, 2, probe_pixel, probe_pixel }) == 1.0,
            );
        }
    }
}
