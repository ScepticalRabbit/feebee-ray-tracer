// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec3F = buildconfig.Vec3F;
const ray_mod = @import("ray.zig");
const bvh_simd = @import("bvh_simd.zig");

const W = bvh_simd.leaf_simd_width;
const LeafVecF = bvh_simd.LeafVecF;
const LeafVecB = @Vector(W, bool);
const MaskInt = if (W == 8) u8 else u4;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub inline fn intersectTri3Pack(
    comptime ClosestHitT: type,
    ray: ray_mod.Ray,
    mesh_blas: anytype,
    pack: *const bvh_simd.Tri3LeafPack,
    best_hit: *ClosestHitT,
) void {
    const eps_v: LeafVecF = @splat(1.0e-12);
    const zero_v: LeafVecF = @splat(0.0);
    const one_v: LeafVecF = @splat(1.0);

    const ox: LeafVecF = @splat(ray.origin.vec[0]);
    const oy: LeafVecF = @splat(ray.origin.vec[1]);
    const oz: LeafVecF = @splat(ray.origin.vec[2]);
    const dx: LeafVecF = @splat(ray.direction.vec[0]);
    const dy: LeafVecF = @splat(ray.direction.vec[1]);
    const dz: LeafVecF = @splat(ray.direction.vec[2]);

    const px = @mulAdd(LeafVecF, dy, pack.e2z, -(dz * pack.e2y));
    const py = @mulAdd(LeafVecF, dz, pack.e2x, -(dx * pack.e2z));
    const pz = @mulAdd(LeafVecF, dx, pack.e2y, -(dy * pack.e2x));

    const det = @mulAdd(LeafVecF, pack.e0x, px, @mulAdd(LeafVecF, pack.e0y, py, pack.e0z * pz));
    const det_ok: LeafVecB = @abs(det) > eps_v;
    if (@as(MaskInt, @bitCast(det_ok)) == 0) {
        return;
    }

    const safe_det = @select(F, det_ok, det, one_v);
    const inv_det = one_v / safe_det;

    const tx = ox - pack.v0x;
    const ty = oy - pack.v0y;
    const tz = oz - pack.v0z;

    const bary_u = @mulAdd(LeafVecF, tx, px, @mulAdd(LeafVecF, ty, py, tz * pz)) * inv_det;
    const u_ok: LeafVecB = det_ok & (bary_u >= zero_v) & (bary_u <= one_v);
    if (@as(MaskInt, @bitCast(u_ok)) == 0) {
        return;
    }

    const qx = @mulAdd(LeafVecF, ty, pack.e0z, -(tz * pack.e0y));
    const qy = @mulAdd(LeafVecF, tz, pack.e0x, -(tx * pack.e0z));
    const qz = @mulAdd(LeafVecF, tx, pack.e0y, -(ty * pack.e0x));

    const bary_v = @mulAdd(LeafVecF, dx, qx, @mulAdd(LeafVecF, dy, qy, dz * qz)) * inv_det;
    const uv_ok: LeafVecB = u_ok & (bary_v >= zero_v) & ((bary_u + bary_v) <= one_v);
    if (@as(MaskInt, @bitCast(uv_ok)) == 0) {
        return;
    }

    const t_val = @mulAdd(
        LeafVecF,
        pack.e2x,
        qx,
        @mulAdd(LeafVecF, pack.e2y, qy, pack.e2z * qz),
    ) * inv_det;
    const t_min_v: LeafVecF = @splat(ray.t_min);
    const t_max_v: LeafVecF = @splat(ray.t_max);
    const best_t_v: LeafVecF = @splat(best_hit.t);

    const hit_mask: LeafVecB = uv_ok &
        (t_val >= t_min_v) &
        (t_val <= t_max_v) &
        (t_val < best_t_v);
    var bits: MaskInt = @bitCast(hit_mask);
    if (bits == 0) {
        return;
    }

    const t_arr: [W]F = t_val;
    var win_lane: usize = 0;
    var win_t: F = best_hit.t;
    while (bits != 0) {
        const lane: usize = @intCast(@ctz(bits));
        bits &= bits - 1;
        const cand_t = t_arr[lane];
        if (cand_t < win_t) {
            win_t = cand_t;
            win_lane = lane;
        }
    }

    const u_arr: [W]F = bary_u;
    const v_arr: [W]F = bary_v;
    const e0x_arr: [W]F = pack.e0x;
    const e0y_arr: [W]F = pack.e0y;
    const e0z_arr: [W]F = pack.e0z;
    const e2x_arr: [W]F = pack.e2x;
    const e2y_arr: [W]F = pack.e2y;
    const e2z_arr: [W]F = pack.e2z;

    const u_win = u_arr[win_lane];
    const v_win = v_arr[win_lane];
    const w_win = 1.0 - u_win - v_win;
    const e0_win = lagomath.initVec3(
        F,
        e0x_arr[win_lane],
        e0y_arr[win_lane],
        e0z_arr[win_lane],
    );
    const e2_win = lagomath.initVec3(
        F,
        e2x_arr[win_lane],
        e2y_arr[win_lane],
        e2z_arr[win_lane],
    );
    best_hit.* = .{
        .t = win_t,
        .interp_coords = lagomath.initVec3(F, w_win, u_win, v_win),
        .geometric_normal = ray_mod.vec3Cross(e0_win, e2_win),
        .mesh_blas = mesh_blas,
        .elem_idx = @as(usize, pack.base_elem_idx) + win_lane,
    };
}

pub inline fn intersectQuad4Pack(
    comptime ClosestHitT: type,
    ray: ray_mod.Ray,
    mesh_blas: anytype,
    pack: *const bvh_simd.Quad4LeafPack,
    best_hit: *ClosestHitT,
) void {
    const eps_v: LeafVecF = @splat(1.0e-11);
    const zero_v: LeafVecF = @splat(0.0);
    const one_v: LeafVecF = @splat(1.0);
    const half_v: LeafVecF = @splat(0.5);
    const four_v: LeafVecF = @splat(4.0);
    const neg_one_v: LeafVecF = @splat(-1.0);

    const ox: LeafVecF = @splat(ray.origin.vec[0]);
    const oy: LeafVecF = @splat(ray.origin.vec[1]);
    const oz: LeafVecF = @splat(ray.origin.vec[2]);
    const dx: LeafVecF = @splat(ray.direction.vec[0]);
    const dy: LeafVecF = @splat(ray.direction.vec[1]);
    const dz: LeafVecF = @splat(ray.direction.vec[2]);

    const rblx = pack.blx - ox;
    const rbly = pack.bly - oy;
    const rblz = pack.blz - oz;
    const rbrx = pack.brx - ox;
    const rbry = pack.bry - oy;
    const rbrz = pack.brz - oz;

    const cblx = rbly * dz - rblz * dy;
    const cbly = rblz * dx - rblx * dz;
    const cblz = rblx * dy - rbly * dx;
    const a_coef = cblx * pack.elx + cbly * pack.ely + cblz * pack.elz;

    const c_coef = pack.qnx * dx + pack.qny * dy + pack.qnz * dz;

    const cbrx = rbry * dz - rbrz * dy;
    const cbry = rbrz * dx - rbrx * dz;
    const cbrz = rbrx * dy - rbry * dx;
    const b_coef = (cbrx * pack.erx + cbry * pack.ery + cbrz * pack.erz) -
        (a_coef + c_coef);

    const disc_sq = b_coef * b_coef - four_v * a_coef * c_coef;
    const disc_ok: LeafVecB = disc_sq > eps_v;
    if (@as(MaskInt, @bitCast(disc_ok)) == 0) {
        return;
    }

    const safe_disc_sq = @select(F, disc_ok, disc_sq, zero_v);
    const disc = @sqrt(safe_disc_sq);

    const c_small: LeafVecB = @abs(c_coef) < eps_v;
    const b_ok: LeafVecB = @abs(b_coef) >= eps_v;
    const safe_b = @select(F, b_ok, b_coef, one_v);
    const lin_u1 = @select(F, b_ok, -a_coef / safe_b, neg_one_v);

    const signed_disc = @select(F, b_coef >= zero_v, disc, -disc);
    const tmp_root = (-b_coef - signed_disc) * half_v;
    const safe_c = @select(F, c_small, one_v, c_coef);
    const quad_u1 = tmp_root / safe_c;
    const tmp_ok: LeafVecB = @abs(tmp_root) >= eps_v;
    const safe_tmp = @select(F, tmp_ok, tmp_root, one_v);
    const quad_u2 = @select(F, tmp_ok, a_coef / safe_tmp, neg_one_v);

    const root_u1 = @select(F, c_small, lin_u1, quad_u1);
    const root_u2 = @select(F, c_small, neg_one_v, quad_u2);

    const u1_ok: LeafVecB = disc_ok & (root_u1 >= zero_v) & (root_u1 <= one_v);
    const u2_ok: LeafVecB = disc_ok & (root_u2 >= zero_v) & (root_u2 <= one_v);
    const any_u: LeafVecB = u1_ok | u2_ok;
    var bits: MaskInt = @bitCast(any_u);
    if (bits == 0) {
        return;
    }

    const rblx_arr: [W]F = rblx;
    const rbly_arr: [W]F = rbly;
    const rblz_arr: [W]F = rblz;
    const rbrx_arr: [W]F = rbrx;
    const rbry_arr: [W]F = rbry;
    const rbrz_arr: [W]F = rbrz;
    const elx_arr: [W]F = pack.elx;
    const ely_arr: [W]F = pack.ely;
    const elz_arr: [W]F = pack.elz;
    const erx_arr: [W]F = pack.erx;
    const ery_arr: [W]F = pack.ery;
    const erz_arr: [W]F = pack.erz;
    const etx_arr: [W]F = pack.etx;
    const ety_arr: [W]F = pack.ety;
    const etz_arr: [W]F = pack.etz;
    const u1_ok_arr: [W]bool = u1_ok;
    const u2_ok_arr: [W]bool = u2_ok;
    const u1_arr: [W]F = root_u1;
    const u2_arr: [W]F = root_u2;

    var local_best_t: F = best_hit.t;
    var win_lane: usize = 0;
    var win_u: F = 0.0;
    var win_v: F = 0.0;
    var found = false;

    const eps_s: F = 1.0e-11;
    while (bits != 0) {
        const lane: usize = @intCast(@ctz(bits));
        bits &= bits - 1;

        const rel_bl = lagomath.initVec3(
            F,
            rblx_arr[lane],
            rbly_arr[lane],
            rblz_arr[lane],
        );
        const rel_br = lagomath.initVec3(
            F,
            rbrx_arr[lane],
            rbry_arr[lane],
            rbrz_arr[lane],
        );
        const edge_left = lagomath.initVec3(
            F,
            elx_arr[lane],
            ely_arr[lane],
            elz_arr[lane],
        );
        const edge_right = lagomath.initVec3(
            F,
            erx_arr[lane],
            ery_arr[lane],
            erz_arr[lane],
        );

        const candidates = [2]struct { ok: bool, u: F }{
            .{ .ok = u1_ok_arr[lane], .u = u1_arr[lane] },
            .{ .ok = u2_ok_arr[lane], .u = u2_arr[lane] },
        };
        for (candidates) |cand| {
            if (!cand.ok) {
                continue;
            }
            const u_val = cand.u;
            const pa = vec3Lerp(rel_bl, rel_br, u_val);
            const pb = vec3Lerp(edge_left, edge_right, u_val);
            const n_vec = ray_mod.vec3Cross(ray.direction, pb);
            const det = ray_mod.vec3NormSq(n_vec);
            if (det > eps_s) {
                const n_cross = ray_mod.vec3Cross(n_vec, pa);
                const t_cand = ray_mod.vec3Dot(n_cross, pb) / det;
                const v_num = ray_mod.vec3Dot(n_cross, ray.direction);
                if (t_cand > eps_s and t_cand < local_best_t and
                    v_num >= 0.0 and det >= v_num)
                {
                    local_best_t = t_cand;
                    win_lane = lane;
                    win_u = u_val;
                    win_v = v_num / det;
                    found = true;
                }
            }
        }
    }

    if (!found or local_best_t < ray.t_min or local_best_t > ray.t_max) {
        return;
    }

    const el_win = lagomath.initVec3(
        F,
        elx_arr[win_lane],
        ely_arr[win_lane],
        elz_arr[win_lane],
    );
    const er_win = lagomath.initVec3(
        F,
        erx_arr[win_lane],
        ery_arr[win_lane],
        erz_arr[win_lane],
    );
    const et_win = lagomath.initVec3(
        F,
        etx_arr[win_lane],
        ety_arr[win_lane],
        etz_arr[win_lane],
    );
    const du = vec3Lerp(el_win, et_win, win_v);
    const dv = vec3Lerp(el_win, er_win, win_u);
    best_hit.* = .{
        .t = local_best_t,
        .interp_coords = lagomath.initVec3(
            F,
            2.0 * win_u - 1.0,
            2.0 * win_v - 1.0,
            0.0,
        ),
        .geometric_normal = ray_mod.vec3Cross(du, dv),
        .mesh_blas = mesh_blas,
        .elem_idx = @as(usize, pack.base_elem_idx) + win_lane,
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

inline fn vec3Lerp(a: Vec3F, b: Vec3F, t: F) Vec3F {
    return a.add(b.sub(a).mulScal(t));
}
