// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley (Copyright (c) 2025-2026 scepticalrabbit & James Panayis, MIT)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec3F = buildconfig.Vec3F;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const FaceJacobian = struct {
    d_xi: Vec3F,
    d_eta: Vec3F,
};

pub const SurfaceEval = struct {
    point: Vec3F,
    d_xi: Vec3F,
    d_eta: Vec3F,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn shapeFunc(
    comptime N: usize,
    xi: F,
    eta: F,
    shape_vals: *[N]F,
    d_n_d_xi: *[N]F,
    d_n_d_eta: *[N]F,
) void {
    switch (N) {
        3 => shapeFunc3(xi, eta, shape_vals, d_n_d_xi, d_n_d_eta),
        4 => shapeFunc4(xi, eta, shape_vals, d_n_d_xi, d_n_d_eta),
        6 => shapeFunc6(xi, eta, shape_vals, d_n_d_xi, d_n_d_eta),
        8 => shapeFunc8(xi, eta, shape_vals, d_n_d_xi, d_n_d_eta),
        9 => shapeFunc9(xi, eta, shape_vals, d_n_d_xi, d_n_d_eta),
        else => @compileError("Unsupported number of element nodes"),
    }
}

pub fn shapeWeights(comptime N: usize, xi: F, eta: F) [N]F {
    var shape_vals: [N]F = undefined;
    var d_n_d_xi: [N]F = undefined;
    var d_n_d_eta: [N]F = undefined;
    shapeFunc(N, xi, eta, &shape_vals, &d_n_d_xi, &d_n_d_eta);
    return shape_vals;
}

pub inline fn evalSurfAndJacobian(
    comptime N: usize,
    xi: F,
    eta: F,
    node_coords: *const [N]Vec3F,
) SurfaceEval {
    var shape_vals: [N]F = undefined;
    var d_n_d_xi: [N]F = undefined;
    var d_n_d_eta: [N]F = undefined;
    shapeFunc(N, xi, eta, &shape_vals, &d_n_d_xi, &d_n_d_eta);

    var surf_pt = Vec3F.initZeros();
    var d_xi = Vec3F.initZeros();
    var d_eta = Vec3F.initZeros();
    for (0..N) |ii| {
        const node_pt = node_coords[ii];
        surf_pt = surf_pt.add(node_pt.mulScal(shape_vals[ii]));
        d_xi = d_xi.add(node_pt.mulScal(d_n_d_xi[ii]));
        d_eta = d_eta.add(node_pt.mulScal(d_n_d_eta[ii]));
    }

    return .{
        .point = surf_pt,
        .d_xi = d_xi,
        .d_eta = d_eta,
    };
}

pub fn faceJacobian(
    comptime N: usize,
    xi: F,
    eta: F,
    node_coords: *const [N]Vec3F,
) FaceJacobian {
    var shape_vals: [N]F = undefined;
    var d_n_d_xi: [N]F = undefined;
    var d_n_d_eta: [N]F = undefined;
    shapeFunc(N, xi, eta, &shape_vals, &d_n_d_xi, &d_n_d_eta);

    var d_xi = Vec3F.initZeros();
    var d_eta = Vec3F.initZeros();
    for (0..N) |ii| {
        d_xi = d_xi.add(node_coords[ii].mulScal(d_n_d_xi[ii]));
        d_eta = d_eta.add(node_coords[ii].mulScal(d_n_d_eta[ii]));
    }

    return .{
        .d_xi = d_xi,
        .d_eta = d_eta,
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

fn shapeFunc3(
    xi: F,
    eta: F,
    shape_vals: *[3]F,
    d_n_d_xi: *[3]F,
    d_n_d_eta: *[3]F,
) void {
    const l1 = 1.0 - xi - eta;
    const l2 = xi;
    const l3 = eta;

    shape_vals[0] = l1;
    shape_vals[1] = l2;
    shape_vals[2] = l3;

    d_n_d_xi[0] = -1.0;
    d_n_d_xi[1] = 1.0;
    d_n_d_xi[2] = 0.0;

    d_n_d_eta[0] = -1.0;
    d_n_d_eta[1] = 0.0;
    d_n_d_eta[2] = 1.0;
}

fn shapeFunc4(
    xi: F,
    eta: F,
    shape_vals: *[4]F,
    d_n_d_xi: *[4]F,
    d_n_d_eta: *[4]F,
) void {
    shape_vals[0] = 0.25 * (1.0 - xi) * (1.0 - eta);
    shape_vals[1] = 0.25 * (1.0 + xi) * (1.0 - eta);
    shape_vals[2] = 0.25 * (1.0 + xi) * (1.0 + eta);
    shape_vals[3] = 0.25 * (1.0 - xi) * (1.0 + eta);

    d_n_d_xi[0] = -0.25 * (1.0 - eta);
    d_n_d_xi[1] = 0.25 * (1.0 - eta);
    d_n_d_xi[2] = 0.25 * (1.0 + eta);
    d_n_d_xi[3] = -0.25 * (1.0 + eta);

    d_n_d_eta[0] = -0.25 * (1.0 - xi);
    d_n_d_eta[1] = -0.25 * (1.0 + xi);
    d_n_d_eta[2] = 0.25 * (1.0 + xi);
    d_n_d_eta[3] = 0.25 * (1.0 - xi);
}

fn shapeFunc6(
    xi: F,
    eta: F,
    shape_vals: *[6]F,
    d_n_d_xi: *[6]F,
    d_n_d_eta: *[6]F,
) void {
    const l1 = 1.0 - xi - eta;
    const l2 = xi;
    const l3 = eta;

    shape_vals[0] = l1 * (2.0 * l1 - 1.0);
    d_n_d_xi[0] = -(4.0 * l1 - 1.0);
    d_n_d_eta[0] = -(4.0 * l1 - 1.0);

    shape_vals[1] = l2 * (2.0 * l2 - 1.0);
    d_n_d_xi[1] = 4.0 * l2 - 1.0;
    d_n_d_eta[1] = 0.0;

    shape_vals[2] = l3 * (2.0 * l3 - 1.0);
    d_n_d_xi[2] = 0.0;
    d_n_d_eta[2] = 4.0 * l3 - 1.0;

    shape_vals[3] = 4.0 * l1 * l2;
    d_n_d_xi[3] = 4.0 * (l1 - l2);
    d_n_d_eta[3] = -4.0 * l2;

    shape_vals[4] = 4.0 * l2 * l3;
    d_n_d_xi[4] = 4.0 * l3;
    d_n_d_eta[4] = 4.0 * l2;

    shape_vals[5] = 4.0 * l3 * l1;
    d_n_d_xi[5] = -4.0 * l3;
    d_n_d_eta[5] = 4.0 * (l1 - l3);
}

fn shapeFunc8(
    xi: F,
    eta: F,
    shape_vals: *[8]F,
    d_n_d_xi: *[8]F,
    d_n_d_eta: *[8]F,
) void {
    const xi_sq = xi * xi;
    const eta_sq = eta * eta;

    shape_vals[0] = -0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta);
    shape_vals[1] = -0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - xi + eta);
    shape_vals[2] = -0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - xi - eta);
    shape_vals[3] = -0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 + xi - eta);
    shape_vals[4] = 0.5 * (1.0 - xi_sq) * (1.0 - eta);
    shape_vals[5] = 0.5 * (1.0 + xi) * (1.0 - eta_sq);
    shape_vals[6] = 0.5 * (1.0 - xi_sq) * (1.0 + eta);
    shape_vals[7] = 0.5 * (1.0 - xi) * (1.0 - eta_sq);

    d_n_d_xi[0] = 0.25 * (1.0 - eta) * (2.0 * xi + eta);
    d_n_d_xi[1] = 0.25 * (1.0 - eta) * (2.0 * xi - eta);
    d_n_d_xi[2] = 0.25 * (1.0 + eta) * (2.0 * xi + eta);
    d_n_d_xi[3] = 0.25 * (1.0 + eta) * (2.0 * xi - eta);
    d_n_d_xi[4] = -xi * (1.0 - eta);
    d_n_d_xi[5] = 0.5 * (1.0 - eta_sq);
    d_n_d_xi[6] = -xi * (1.0 + eta);
    d_n_d_xi[7] = -0.5 * (1.0 - eta_sq);

    d_n_d_eta[0] = 0.25 * (1.0 - xi) * (xi + 2.0 * eta);
    d_n_d_eta[1] = 0.25 * (1.0 + xi) * (2.0 * eta - xi);
    d_n_d_eta[2] = 0.25 * (1.0 + xi) * (xi + 2.0 * eta);
    d_n_d_eta[3] = 0.25 * (1.0 - xi) * (2.0 * eta - xi);
    d_n_d_eta[4] = -0.5 * (1.0 - xi_sq);
    d_n_d_eta[5] = -eta * (1.0 + xi);
    d_n_d_eta[6] = 0.5 * (1.0 - xi_sq);
    d_n_d_eta[7] = -eta * (1.0 - xi);
}

fn shapeFunc9(
    xi: F,
    eta: F,
    shape_vals: *[9]F,
    d_n_d_xi: *[9]F,
    d_n_d_eta: *[9]F,
) void {
    const phi = [3]F{
        0.5 * xi * (xi - 1.0),
        1.0 - xi * xi,
        0.5 * xi * (xi + 1.0),
    };
    const psi = [3]F{
        0.5 * eta * (eta - 1.0),
        1.0 - eta * eta,
        0.5 * eta * (eta + 1.0),
    };
    const d_phi = [3]F{
        xi - 0.5,
        -2.0 * xi,
        xi + 0.5,
    };
    const d_psi = [3]F{
        eta - 0.5,
        -2.0 * eta,
        eta + 0.5,
    };

    shape_vals[0] = phi[0] * psi[0];
    shape_vals[1] = phi[2] * psi[0];
    shape_vals[2] = phi[2] * psi[2];
    shape_vals[3] = phi[0] * psi[2];
    shape_vals[4] = phi[1] * psi[0];
    shape_vals[5] = phi[2] * psi[1];
    shape_vals[6] = phi[1] * psi[2];
    shape_vals[7] = phi[0] * psi[1];
    shape_vals[8] = phi[1] * psi[1];

    d_n_d_xi[0] = d_phi[0] * psi[0];
    d_n_d_xi[1] = d_phi[2] * psi[0];
    d_n_d_xi[2] = d_phi[2] * psi[2];
    d_n_d_xi[3] = d_phi[0] * psi[2];
    d_n_d_xi[4] = d_phi[1] * psi[0];
    d_n_d_xi[5] = d_phi[2] * psi[1];
    d_n_d_xi[6] = d_phi[1] * psi[2];
    d_n_d_xi[7] = d_phi[0] * psi[1];
    d_n_d_xi[8] = d_phi[1] * psi[1];

    d_n_d_eta[0] = phi[0] * d_psi[0];
    d_n_d_eta[1] = phi[2] * d_psi[0];
    d_n_d_eta[2] = phi[2] * d_psi[2];
    d_n_d_eta[3] = phi[0] * d_psi[2];
    d_n_d_eta[4] = phi[1] * d_psi[0];
    d_n_d_eta[5] = phi[2] * d_psi[1];
    d_n_d_eta[6] = phi[1] * d_psi[2];
    d_n_d_eta[7] = phi[0] * d_psi[1];
    d_n_d_eta[8] = phi[1] * d_psi[1];
}
