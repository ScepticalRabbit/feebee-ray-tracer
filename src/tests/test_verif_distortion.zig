// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_verif_distortion_roundtrip.zig` and
//! `test_verif_distortion_oracle.zig` against `gold/verif/distortion_oracle_*.csv`.

const std = @import("std");
const feebee = @import("feebee");
const support = @import("test_support.zig");

const F = feebee.F;
const cases_path = "gold/verif/distortion_oracle_cases.csv";
const points_path = "gold/verif/distortion_oracle_points.csv";
const case_cols_num: usize = 90;
const points_cols_num: usize = 8;
const brown_start: usize = 4;
const coeffs_start: usize = 18;

fn buildPoly(row: []const F) !feebee.PolyMap {
    const degree: u8 = @intFromFloat(row[2]);
    const mode: feebee.PolyMode = switch (@as(u8, @intFromFloat(row[3]))) {
        0 => .coordinate,
        1 => .displacement,
        else => return error.InvalidPolyMode,
    };
    if (degree < 1 or degree > feebee.cameramodels.POLY_MAX_DEGREE) {
        return error.InvalidPolyDegree;
    }
    const term_count = feebee.cameramodels.polyTermCount(degree);
    return feebee.PolyMap.init(degree, mode, row[coeffs_start..][0 .. 2 * term_count]);
}

fn buildBrown(row: []const F) feebee.BrownConParams {
    return .{
        .k1 = row[brown_start + 0],
        .k2 = row[brown_start + 1],
        .k3 = row[brown_start + 4],
        .p1 = row[brown_start + 2],
        .p2 = row[brown_start + 3],
    };
}

fn buildBrownExt(row: []const F) feebee.BrownConExtParams {
    return .{
        .k1 = row[brown_start + 0],
        .k2 = row[brown_start + 1],
        .k3 = row[brown_start + 4],
        .k4 = row[brown_start + 5],
        .k5 = row[brown_start + 6],
        .k6 = row[brown_start + 7],
        .p1 = row[brown_start + 2],
        .p2 = row[brown_start + 3],
        .s1 = row[brown_start + 8],
        .s2 = row[brown_start + 9],
        .s3 = row[brown_start + 10],
        .s4 = row[brown_start + 11],
        .tau_x = row[brown_start + 12],
        .tau_y = row[brown_start + 13],
    };
}

fn buildModel(row: []const F) !feebee.DistortModel {
    const model_tag: u8 = @intFromFloat(row[1]);
    const params: feebee.DistortParams = switch (model_tag) {
        0 => .none,
        1 => .{ .brown_con = buildBrown(row) },
        2 => .{ .brown_con_ext = buildBrownExt(row) },
        3 => .{ .poly = try buildPoly(row) },
        4 => .{ .brown_con_poly = .{
            .brown_con = buildBrown(row),
            .poly = try buildPoly(row),
        } },
        5 => .{ .brown_con_ext_poly = .{
            .brown_con_ext = buildBrownExt(row),
            .poly = try buildPoly(row),
        } },
        else => return error.InvalidOracleModel,
    };
    return feebee.DistortModel.init(params);
}

pub fn runRoundtrip(allocator: std.mem.Allocator, io: std.Io) !void {
    _ = io;
    const width: f64 = 800.0;
    const height: f64 = 500.0;
    const points = [_][2]f64{
        .{ 0.5 * width, 0.5 * height },
        .{ 0.05 * width, 0.05 * height },
        .{ 0.95 * width, 0.05 * height },
        .{ 0.95 * width, 0.95 * height },
        .{ 0.05 * width, 0.95 * height },
        .{ 0.23 * width, 0.67 * height },
        .{ 0.78 * width, 0.31 * height },
    };

    const poly_c = [_]f64{
        0.0,   0.0,  0.0,   0.0,  0.0,   0.0,
        0.015, 0.01, -0.01, 0.02, 0.005, -0.015,
    };
    const models = [_]feebee.DistortParams{
        .none,
        .{ .brown_con = .{ .k1 = -0.15, .k2 = 0.04, .p1 = 0.001, .p2 = -0.001 } },
        .{ .brown_con_ext = .{
            .k1 = -0.15,
            .k2 = 0.04,
            .k4 = 0.08,
            .p1 = 0.001,
            .p2 = -0.001,
            .s1 = 0.005,
            .s3 = -0.004,
        } },
        .{ .poly = try feebee.PolyMap.init(2, .displacement, &poly_c) },
        .{ .brown_con_poly = .{
            .brown_con = .{ .k1 = -0.15, .k2 = 0.04, .p1 = 0.001, .p2 = -0.001 },
            .poly = try feebee.PolyMap.init(2, .displacement, &poly_c),
        } },
    };

    for (models) |distort_params| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const cam_prep = try feebee.cameraprojops.CameraPrepared.init(
            arena.allocator(),
            .{
                .pixels_num = .{ 800, 500 },
                .pixels_size = .{ 5.3e-6, 5.3e-6 },
                .pos_world = .{ .vec = .{ 0.0, 0.0, 0.2 } },
                .rot_world = feebee.Rotation.init(0.0, 0.0, 0.0),
                .roi_cent_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
                .focal_length = 5.0e-2,
                .sub_sample = 1,
                .distort = distort_params,
            },
        );
        const focal_px = cam_prep.calcFocalPx();
        const offsets = cam_prep.calcRasterOffsets();

        for (points) |pt| {
            const xn = (pt[0] - offsets.x_off) / focal_px.fx;
            const yn = (pt[1] - offsets.y_off) / focal_px.fy;
            const dist_n = feebee.cameramodels.fordDistortModelScal(
                cam_prep.distort,
                xn,
                yn,
            );
            const obs_x = offsets.x_off + focal_px.fx * dist_n.x;
            const obs_y = offsets.y_off + focal_px.fy * dist_n.y;
            const rec = try cam_prep.calcPinholeRasterPoint(obs_x, obs_y);
            const err_px = std.math.hypot(rec[0] - pt[0], rec[1] - pt[1]);
            try std.testing.expect(err_px <= support.distort_roundtrip_abs_px);
        }
    }
}

pub fn runOracle(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const cases = try feebee.csvio.loadScalarCsv2D(local_alloc, io, cases_path);
    const points = try feebee.csvio.loadScalarCsv2D(local_alloc, io, points_path);
    const tol = support.distort_oracle_tol;

    for (0..points.dims[0]) |rr| {
        const pt_row = points.slice[rr * points_cols_num ..][0..points_cols_num];
        const case_id: usize = @intFromFloat(pt_row[0]);
        const case_row = cases.slice[case_id * case_cols_num ..][0..case_cols_num];
        const model = try buildModel(case_row);

        const actual_obs = feebee.cameramodels.fordDistortModelScal(
            model,
            pt_row[2],
            pt_row[3],
        );
        try std.testing.expectApproxEqAbs(pt_row[4], actual_obs.x, tol.ford_abs_norm);
        try std.testing.expectApproxEqAbs(pt_row[5], actual_obs.y, tol.ford_abs_norm);

        const rec = try feebee.cameramodels.invDistortModelScal(
            model,
            pt_row[4],
            pt_row[5],
        );
        try std.testing.expectApproxEqAbs(pt_row[6], rec.x, tol.inv_abs_norm);
        try std.testing.expectApproxEqAbs(pt_row[7], rec.y, tol.inv_abs_norm);
    }
}
