// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Ported from C++ Feebee rtrayintersection.h / rtrayintersection.cpp
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec2F = buildconfig.Vec2F;
const Vec3F = buildconfig.Vec3F;
const ray_mod = @import("ray.zig");
const types = @import("types.zig");
const bvh = @import("bvh.zig");
const tinycurvebvh = @import("tinycurvebvh.zig");
const tinybvh = @import("tinybvh.zig");
const accel = @import("accel.zig");
const bvh_simd = @import("bvh_simd.zig");
const intersect_simd = @import("intersect_simd.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const ElemHit = struct {
    t: F = std.math.inf(F),
    interp_coords: Vec3F = Vec3F.initZeros(),
    geometric_normal: Vec3F = Vec3F.initZeros(),
};

pub const RayProjectionBasis = struct {
    ex: Vec3F,
    ey: Vec3F,
};

pub const RaySlabData = struct {
    inv_dir: Vec3F,
    neg_orig_inv_dir: Vec3F,
    t_lo: F,
    t_hi: F,
};

pub fn ElemKernel(comptime elem_type: luca.MeshType, comptime BlasT: type) type {
    const HitT = ClosestHit(BlasT);
    return struct {
        pub const element_type: luca.MeshType = elem_type;
        pub const nodes_num: usize = elem_type.getNodesNum();
        pub const coords_per_elem: usize = nodes_num * types.node_coords_dim;
        pub const is_curved: bool = (elem_type == .tri6 or
            elem_type == .quad8 or
            elem_type == .quad9);
        pub const ProjBasis: type = if (is_curved) RayProjectionBasis else void;

        pub inline fn initBasis(ray: ray_mod.Ray) ProjBasis {
            return if (is_curved) buildRayProjectionBasis(ray) else {};
        }

        pub inline fn intersectClosest(
            ray: ray_mod.Ray,
            proj_basis: ProjBasis,
            mesh_blas: *const BlasT,
            elem_idx: usize,
            elem_coords: []const F,
            best_hit: *HitT,
        ) void {
            switch (elem_type) {
                .tri3, .tri3opt => intersectTri3Closest(
                    BlasT,
                    ray,
                    mesh_blas,
                    elem_idx,
                    elem_coords,
                    best_hit,
                ),
                .quad4 => intersectQuad4Closest(
                    BlasT,
                    ray,
                    mesh_blas,
                    elem_idx,
                    elem_coords,
                    best_hit,
                ),
                .tri6 => {
                    const elem_hit = intersectCurvedElem(6, ray, proj_basis, elem_coords);
                    if (elem_hit.t < best_hit.t) {
                        best_hit.* = .{
                            .t = elem_hit.t,
                            .interp_coords = elem_hit.interp_coords,
                            .geometric_normal = elem_hit.geometric_normal,
                            .mesh_blas = mesh_blas,
                            .elem_idx = elem_idx,
                        };
                    }
                },
                .quad8 => {
                    const elem_hit = intersectCurvedElem(8, ray, proj_basis, elem_coords);
                    if (elem_hit.t < best_hit.t) {
                        best_hit.* = .{
                            .t = elem_hit.t,
                            .interp_coords = elem_hit.interp_coords,
                            .geometric_normal = elem_hit.geometric_normal,
                            .mesh_blas = mesh_blas,
                            .elem_idx = elem_idx,
                        };
                    }
                },
                .quad9 => {
                    const elem_hit = intersectCurvedElem(9, ray, proj_basis, elem_coords);
                    if (elem_hit.t < best_hit.t) {
                        best_hit.* = .{
                            .t = elem_hit.t,
                            .interp_coords = elem_hit.interp_coords,
                            .geometric_normal = elem_hit.geometric_normal,
                            .mesh_blas = mesh_blas,
                            .elem_idx = elem_idx,
                        };
                    }
                },
            }
        }
    };
}

const TraversalEntry = struct {
    node_idx: u32,
    t_near: F,
};

fn ClosestHit(comptime BlasT: type) type {
    return struct {
        t: F = std.math.inf(F),
        interp_coords: Vec3F = Vec3F.initZeros(),
        geometric_normal: Vec3F = Vec3F.initZeros(),
        mesh_blas: ?*const BlasT = null,
        elem_idx: usize = 0,
    };
}

const max_hull_points: usize = 12;
const eps_sub_det: F = 1.0e-12;
const eps_t_min: F = 1.0e-7;
const eps_res_rel: F = 1.0e-10;
const eps_res_abs: F = 1.0e-12;
const eps_param_accept: F = 1.0e-6;
const newton_iter_max: usize = 30;
const guess_damping_alpha: F = 0.90;

const uv_nodes_quad8 = [8]Vec2F{
    lm.initVec2(F, -1.0, -1.0),
    lm.initVec2(F, 1.0, -1.0),
    lm.initVec2(F, 1.0, 1.0),
    lm.initVec2(F, -1.0, 1.0),
    lm.initVec2(F, 0.0, -1.0),
    lm.initVec2(F, 1.0, 0.0),
    lm.initVec2(F, 0.0, 1.0),
    lm.initVec2(F, -1.0, 0.0),
};

const uv_nodes_quad9 = [9]Vec2F{
    lm.initVec2(F, -1.0, -1.0),
    lm.initVec2(F, 1.0, -1.0),
    lm.initVec2(F, 1.0, 1.0),
    lm.initVec2(F, -1.0, 1.0),
    lm.initVec2(F, 0.0, -1.0),
    lm.initVec2(F, 1.0, 0.0),
    lm.initVec2(F, 0.0, 1.0),
    lm.initVec2(F, -1.0, 0.0),
    lm.initVec2(F, 0.0, 0.0),
};

const uv_nodes_tri6 = [6]Vec2F{
    lm.initVec2(F, 0.0, 0.0),
    lm.initVec2(F, 1.0, 0.0),
    lm.initVec2(F, 0.0, 1.0),
    lm.initVec2(F, 0.5, 0.0),
    lm.initVec2(F, 0.5, 0.5),
    lm.initVec2(F, 0.0, 0.5),
};

const edge_nodes_quad = [4][3]usize{
    .{ 0, 4, 1 },
    .{ 1, 5, 2 },
    .{ 2, 6, 3 },
    .{ 3, 7, 0 },
};

const edge_nodes_tri = [3][3]usize{
    .{ 0, 3, 1 },
    .{ 1, 4, 2 },
    .{ 2, 5, 0 },
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub inline fn initRaySlabData(ray: ray_mod.Ray) RaySlabData {
    const inv_x = safeInvDir(ray.direction.vec[0]);
    const inv_y = safeInvDir(ray.direction.vec[1]);
    const inv_z = safeInvDir(ray.direction.vec[2]);
    return .{
        .inv_dir = lm.initVec3(F, inv_x, inv_y, inv_z),
        .neg_orig_inv_dir = lm.initVec3(
            F,
            -ray.origin.vec[0] * inv_x,
            -ray.origin.vec[1] * inv_y,
            -ray.origin.vec[2] * inv_z,
        ),
        .t_lo = fastMax(ray.t_min, @as(F, 0.0)),
        .t_hi = ray.t_max,
    };
}

pub inline fn intersectAABB(
    box: bvh.AABB,
    slab: RaySlabData,
    t_max_limit: F,
    t_near_out: *F,
) bool {
    var t_min: F = slab.t_lo;
    var t_max: F = fastMin(slab.t_hi, t_max_limit);

    inline for (0..3) |ii| {
        const t0 = @mulAdd(
            F,
            box.corner_min[ii],
            slab.inv_dir.vec[ii],
            slab.neg_orig_inv_dir.vec[ii],
        );
        const t1 = @mulAdd(
            F,
            box.corner_max[ii],
            slab.inv_dir.vec[ii],
            slab.neg_orig_inv_dir.vec[ii],
        );
        const axis_min = fastMin(t0, t1);
        const axis_max = fastMax(t0, t1);
        t_min = fastMax(t_min, axis_min);
        t_max = fastMin(t_max, axis_max);
    }

    t_near_out.* = t_min;
    return t_min <= t_max;
}

pub inline fn buildRayProjectionBasis(ray: ray_mod.Ray) RayProjectionBasis {
    const ez = ray.direction;
    std.debug.assert(@abs(ray_mod.vec3NormSq(ez) - 1.0) < 1.0e-5);
    const ez_x = ez.vec[0];
    const ez_y = ez.vec[1];
    const ez_z = ez.vec[2];
    if (@abs(ez_x) < 0.9) {
        const inv_len: F = 1.0 / @sqrt(ez_y * ez_y + ez_z * ez_z);
        const ex = lm.initVec3(F, 0.0, ez_z * inv_len, -ez_y * inv_len);
        return .{
            .ex = ex,
            .ey = ray_mod.vec3Cross(ez, ex),
        };
    } else {
        const inv_len: F = 1.0 / @sqrt(ez_x * ez_x + ez_z * ez_z);
        const ex = lm.initVec3(F, -ez_z * inv_len, 0.0, ez_x * inv_len);
        return .{
            .ex = ex,
            .ey = ray_mod.vec3Cross(ez, ex),
        };
    }
}

inline fn intersectTri3Closest(
    comptime BlasT: type,
    ray: ray_mod.Ray,
    mesh_blas: *const BlasT,
    elem_idx: usize,
    elem_coords: []const F,
    best_hit: *ClosestHit(BlasT),
) void {
    const eps: F = 1.0e-12;
    const node0 = Vec3F.initSlice(elem_coords[0..3]);
    const node1 = Vec3F.initSlice(elem_coords[3..6]);
    const node2 = Vec3F.initSlice(elem_coords[6..9]);

    const edge0 = node1.sub(node0);
    const edge2 = node2.sub(node0);
    const p_vec = ray_mod.vec3Cross(ray.direction, edge2);
    const det = ray_mod.vec3Dot(edge0, p_vec);
    if (@abs(det) <= eps) {
        return;
    }

    const inv_det: F = 1.0 / det;
    const t_vec = ray.origin.sub(node0);
    const bary_u = ray_mod.vec3Dot(t_vec, p_vec) * inv_det;
    if (bary_u < 0.0 or bary_u > 1.0) {
        return;
    }

    const q_vec = ray_mod.vec3Cross(t_vec, edge0);
    const bary_v = ray_mod.vec3Dot(ray.direction, q_vec) * inv_det;
    if (bary_v < 0.0 or (bary_u + bary_v) > 1.0) {
        return;
    }

    const t_val = ray_mod.vec3Dot(edge2, q_vec) * inv_det;
    if (t_val < ray.t_min or t_val > ray.t_max or t_val >= best_hit.t) {
        return;
    }

    const bary_w = 1.0 - bary_u - bary_v;
    best_hit.* = .{
        .t = t_val,
        .interp_coords = lm.initVec3(F, bary_w, bary_u, bary_v),
        .geometric_normal = ray_mod.vec3Cross(edge0, edge2),
        .mesh_blas = mesh_blas,
        .elem_idx = elem_idx,
    };
}

pub fn intersectTri3(
    ray: ray_mod.Ray,
    elem_coords: []const F,
) ElemHit {
    var best_hit = ClosestHit(bvh.Blas){};
    intersectTri3Closest(bvh.Blas, ray, undefined, 0, elem_coords, &best_hit);
    return .{
        .t = best_hit.t,
        .interp_coords = best_hit.interp_coords,
        .geometric_normal = best_hit.geometric_normal,
    };
}

inline fn intersectQuad4Closest(
    comptime BlasT: type,
    ray: ray_mod.Ray,
    mesh_blas: *const BlasT,
    elem_idx: usize,
    elem_coords: []const F,
    best_hit: *ClosestHit(BlasT),
) void {
    const eps: F = 1.0e-11;
    const corner_bl = Vec3F.initSlice(elem_coords[0..3]);
    const corner_br = Vec3F.initSlice(elem_coords[3..6]);
    const corner_tr = Vec3F.initSlice(elem_coords[6..9]);
    const corner_tl = Vec3F.initSlice(elem_coords[9..12]);

    const edge_left = corner_tl.sub(corner_bl);
    const edge_right = corner_tr.sub(corner_br);
    const edge_bottom = corner_br.sub(corner_bl);
    const edge_top = corner_tr.sub(corner_tl);

    const quad_normal = ray_mod.vec3Cross(
        edge_bottom,
        corner_tl.sub(corner_tr),
    );
    const rel_bl = corner_bl.sub(ray.origin);
    const rel_br = corner_br.sub(ray.origin);

    const a_coef = ray_mod.vec3Dot(ray_mod.vec3Cross(rel_bl, ray.direction), edge_left);
    const c_coef = ray_mod.vec3Dot(quad_normal, ray.direction);
    const b_coef = ray_mod.vec3Dot(ray_mod.vec3Cross(rel_br, ray.direction), edge_right) -
        (a_coef + c_coef);
    const disc_sq = b_coef * b_coef - 4.0 * a_coef * c_coef;
    if (disc_sq < 0.0) {
        return;
    }
    const disc = @sqrt(disc_sq);

    var root_u1: F = -1.0;
    var root_u2: F = -1.0;
    const coef_scale = @max(@abs(a_coef), @abs(b_coef));
    if (coef_scale == 0.0 and c_coef == 0.0) {
        return;
    }
    if (@abs(c_coef) <= eps * coef_scale) {
        if (@abs(b_coef) > 0.0) {
            root_u1 = -a_coef / b_coef;
        }
    } else {
        const signed_disc: F = if (b_coef >= 0.0) disc else -disc;
        const tmp_root = (-b_coef - signed_disc) * 0.5;
        root_u1 = tmp_root / c_coef;
        if (@abs(tmp_root) > 0.0) {
            root_u2 = a_coef / tmp_root;
        }
    }

    var local_best_t = best_hit.t;
    var best_u: F = -1.0;
    var best_v: F = -1.0;
    var found = false;

    if (root_u1 >= 0.0 and root_u1 <= 1.0) {
        const pa = vec3Lerp(rel_bl, rel_br, root_u1);
        const pb = vec3Lerp(edge_left, edge_right, root_u1);
        const n_vec = ray_mod.vec3Cross(ray.direction, pb);
        const det = ray_mod.vec3NormSq(n_vec);
        const pb_sq = ray_mod.vec3NormSq(pb);
        if (det > 1.0e-18 * pb_sq) {
            const n_cross = ray_mod.vec3Cross(n_vec, pa);
            const t1 = ray_mod.vec3Dot(n_cross, pb) / det;
            const v_num = ray_mod.vec3Dot(n_cross, ray.direction);
            if (t1 > 0.0 and t1 < local_best_t and v_num >= 0.0 and det >= v_num) {
                local_best_t = t1;
                best_u = root_u1;
                best_v = v_num / det;
                found = true;
            }
        }
    }

    if (root_u2 >= 0.0 and root_u2 <= 1.0) {
        const pa = vec3Lerp(rel_bl, rel_br, root_u2);
        const pb = vec3Lerp(edge_left, edge_right, root_u2);
        const n_vec = ray_mod.vec3Cross(ray.direction, pb);
        const det = ray_mod.vec3NormSq(n_vec);
        const pb_sq = ray_mod.vec3NormSq(pb);
        if (det > 1.0e-18 * pb_sq) {
            const n_cross = ray_mod.vec3Cross(n_vec, pa);
            const t2 = ray_mod.vec3Dot(n_cross, pb) / det;
            const v_num = ray_mod.vec3Dot(n_cross, ray.direction);
            if (t2 > 0.0 and t2 < local_best_t and v_num >= 0.0 and det >= v_num) {
                local_best_t = t2;
                best_u = root_u2;
                best_v = v_num / det;
                found = true;
            }
        }
    }

    if (!found or local_best_t < ray.t_min or local_best_t > ray.t_max) {
        return;
    }

    const du = vec3Lerp(edge_bottom, edge_top, best_v);
    const dv = vec3Lerp(edge_left, edge_right, best_u);
    best_hit.* = .{
        .t = local_best_t,
        .interp_coords = lm.initVec3(
            F,
            2.0 * best_u - 1.0,
            2.0 * best_v - 1.0,
            0.0,
        ),
        .geometric_normal = ray_mod.vec3Cross(du, dv),
        .mesh_blas = mesh_blas,
        .elem_idx = elem_idx,
    };
}

pub fn intersectQuad4(
    ray: ray_mod.Ray,
    elem_coords: []const F,
) ElemHit {
    var best_hit = ClosestHit(bvh.Blas){};
    intersectQuad4Closest(bvh.Blas, ray, undefined, 0, elem_coords, &best_hit);
    return .{
        .t = best_hit.t,
        .interp_coords = best_hit.interp_coords,
        .geometric_normal = best_hit.geometric_normal,
    };
}

pub fn intersectCurvedElem(
    comptime N: usize,
    ray: ray_mod.Ray,
    basis: RayProjectionBasis,
    elem_coords: []const F,
) ElemHit {
    var nodes: [N]Vec3F = undefined;
    for (0..N) |nn| {
        const base = nn * 3;
        nodes[nn] = Vec3F.initSlice(elem_coords[base .. base + 3]);
    }

    const diagonal = findElementDiagonal(N, &nodes);
    const res_tol = @max(eps_res_rel * diagonal, eps_res_abs);
    const res_tol_sq = res_tol * res_tol;

    const guess = computeInitialGuess(N, ray, basis, &nodes, diagonal);
    if (!guess.valid) {
        return .{};
    }

    var gh = guess.gh;
    var t_val = guess.t;
    var min_t = std.math.inf(F);
    var out_normal = Vec3F.initZeros();
    var out_gh = Vec2F.initZeros();
    var converged = false;

    for (0..newton_iter_max) |_| {
        const eval = luca.shapefun.evalSurfAndJacobian(N, gh.vec[0], gh.vec[1], &nodes);
        const resid = ray.origin.add(ray.direction.mulScal(t_val)).sub(eval.point);

        if (ray_mod.vec3NormSq(resid) < res_tol_sq) {
            if (boundaryCheck(N, gh)) {
                if (t_val < min_t and t_val > eps_t_min and
                    t_val >= ray.t_min and t_val <= ray.t_max)
                {
                    min_t = t_val;
                    out_normal = ray_mod.vec3Cross(eval.d_xi, eval.d_eta);
                    out_gh = gh;
                    converged = true;
                }
            }
            break;
        }

        const col0 = ray.direction;
        const col1 = ray_mod.vec3Negate(eval.d_xi);
        const col2 = ray_mod.vec3Negate(eval.d_eta);
        const neg_resid = ray_mod.vec3Negate(resid);

        const delta = solveLinear3x3Cols(col0, col1, col2, neg_resid) orelse break;
        t_val += delta.vec[0];
        gh.vec[0] += delta.vec[1];
        gh.vec[1] += delta.vec[2];
        boundaryLimit(N, &gh);
    }

    if (!converged or min_t <= 0.0 or min_t < ray.t_min or min_t > ray.t_max) {
        return .{};
    }

    const interp = switch (N) {
        6 => lm.initVec3(
            F,
            out_gh.vec[0],
            out_gh.vec[1],
            1.0 - out_gh.vec[0] - out_gh.vec[1],
        ),
        8, 9 => lm.initVec3(F, out_gh.vec[0], out_gh.vec[1], 0.0),
        else => @compileError("Unsupported curved element node count"),
    };

    return .{
        .t = min_t,
        .interp_coords = interp,
        .geometric_normal = out_normal,
    };
}

pub fn intersectTlas(
    ray: ray_mod.Ray,
    scene_tlas: anytype,
    render_format: luca.RenderFormat,
    hit_out: *types.HitRecord,
) bool {
    const BlasT = std.meta.Child(@TypeOf(scene_tlas.blases));
    const slab = initRaySlabData(ray);
    const tlas_nodes = scene_tlas.tlas_nodes.ptr;
    const blases = scene_tlas.blases.ptr;
    var best_hit = ClosestHit(BlasT){ .t = hit_out.t };
    var root_t_near: F = undefined;
    if (!intersectAABB(
        tlas_nodes[0].bounding_box,
        slab,
        best_hit.t,
        &root_t_near,
    )) {
        return false;
    }

    var stack: [types.max_bvh_stack]TraversalEntry = undefined;
    var stack_len: usize = 0;
    var node_idx: u32 = 0;

    while (true) {
        const node = &tlas_nodes[node_idx];
        if (!node.isLeaf()) {
            const left_idx = node.first_child_or_blas;
            const right_idx = left_idx + 1;
            var t_near_left: F = undefined;
            var t_near_right: F = undefined;
            const hit_left = intersectAABB(
                tlas_nodes[left_idx].bounding_box,
                slab,
                best_hit.t,
                &t_near_left,
            );
            const hit_right = intersectAABB(
                tlas_nodes[right_idx].bounding_box,
                slab,
                best_hit.t,
                &t_near_right,
            );

            if (hit_left and hit_right) {
                std.debug.assert(stack_len < types.max_bvh_stack);
                if (t_near_left <= t_near_right) {
                    stack[stack_len] = .{
                        .node_idx = right_idx,
                        .t_near = t_near_right,
                    };
                    stack_len += 1;
                    node_idx = left_idx;
                } else {
                    stack[stack_len] = .{
                        .node_idx = left_idx,
                        .t_near = t_near_left,
                    };
                    stack_len += 1;
                    node_idx = right_idx;
                }
                continue;
            }
            if (hit_left) {
                node_idx = left_idx;
                continue;
            }
            if (hit_right) {
                node_idx = right_idx;
                continue;
            }
        } else {
            const start_blas: usize = node.first_child_or_blas;
            const end_blas: usize = start_blas + @as(usize, node.blas_count);
            for (start_blas..end_blas) |bb| {
                intersectBlas(
                    BlasT,
                    ray,
                    &blases[bb],
                    slab,
                    &best_hit,
                );
            }
        }

        while (true) {
            if (stack_len == 0) {
                return finalizeClosestHit(
                    ray,
                    best_hit,
                    render_format,
                    hit_out,
                );
            }
            stack_len -= 1;
            const next_entry = stack[stack_len];
            if (next_entry.t_near <= best_hit.t) {
                node_idx = next_entry.node_idx;
                break;
            }
        }
    }
}

noinline fn finalizeClosestHit(
    ray: ray_mod.Ray,
    best_hit: anytype,
    render_format: luca.RenderFormat,
    hit_out: *types.HitRecord,
) bool {
    const win_blas = best_hit.mesh_blas orelse return false;
    if (comptime @TypeOf(win_blas.*) == accel.Blas) {
        switch (win_blas.*) {
            inline else => |*sub_blas| {
                return finalizeClosestHitConcrete(
                    ray,
                    sub_blas,
                    best_hit,
                    render_format,
                    hit_out,
                );
            },
        }
    }
    return finalizeClosestHitConcrete(
        ray,
        win_blas,
        best_hit,
        render_format,
        hit_out,
    );
}

fn finalizeClosestHitConcrete(
    ray: ray_mod.Ray,
    win_blas: anytype,
    best_hit: anytype,
    render_format: luca.RenderFormat,
    hit_out: *types.HitRecord,
) bool {
    hit_out.t = best_hit.t;
    hit_out.elem_interp_coords = best_hit.interp_coords;
    hit_out.point_intersection = ray_mod.rayAtT(best_hit.t, ray);
    hit_out.normal_surface = best_hit.geometric_normal;
    hit_out.emission = Vec3F.initZeros();
    hit_out.material = win_blas.material;
    hit_out.hit_blas_idx = win_blas.blas_idx;
    switch (win_blas.element_type) {
        inline else => |elem_type| overwriteHitElem(
            elem_type.getNodesNum(),
            @TypeOf(win_blas.*),
            win_blas,
            best_hit.elem_idx,
            render_format,
            hit_out,
        ),
    }
    return true;
}

pub fn intersectBlas(
    comptime BlasT: type,
    ray: ray_mod.Ray,
    mesh_blas: *const BlasT,
    slab: RaySlabData,
    best_hit: *ClosestHit(BlasT),
) void {
    if (comptime BlasT == accel.Blas) {
        switch (mesh_blas.*) {
            inline else => |*sub_blas| {
                const SubT = @TypeOf(sub_blas.*);
                var sub_hit = ClosestHit(SubT){ .t = best_hit.t };
                intersectBlas(SubT, ray, sub_blas, slab, &sub_hit);
                if (sub_hit.mesh_blas != null) {
                    best_hit.* = .{
                        .t = sub_hit.t,
                        .interp_coords = sub_hit.interp_coords,
                        .geometric_normal = sub_hit.geometric_normal,
                        .mesh_blas = mesh_blas,
                        .elem_idx = sub_hit.elem_idx,
                    };
                }
            },
        }
        return;
    }
    if (comptime BlasT == tinybvh.Blas) {
        tinybvh.intersectBlasClosest(ClosestHit(BlasT), ray, mesh_blas, best_hit);
        return;
    }
    switch (mesh_blas.element_type) {
        inline else => |elem_type| intersectBlasKernel(
            BlasT,
            ElemKernel(elem_type, BlasT),
            ray,
            mesh_blas,
            slab,
            best_hit,
        ),
    }
}

noinline fn intersectBlasKernel(
    comptime BlasT: type,
    comptime GK: type,
    ray: ray_mod.Ray,
    mesh_blas: *const BlasT,
    slab: RaySlabData,
    best_hit: *ClosestHit(BlasT),
) void {
    const HitT = ClosestHit(BlasT);
    if (comptime BlasT == tinycurvebvh.Blas) {
        if (comptime (buildconfig.simd_leaf != .off and GK.element_type == .tri3)) {
            if (mesh_blas.bvh4_flat.len > 0) {
                tinycurvebvh.traverseBvh4Tri3(
                    HitT,
                    ray,
                    mesh_blas,
                    slab.inv_dir.vec,
                    best_hit,
                );
                return;
            }
        }
        const proj_basis = GK.initBasis(ray);
        const LeafCtx = struct {
            ray: ray_mod.Ray,
            proj_basis: @TypeOf(proj_basis),
            mesh_blas: *const tinycurvebvh.Blas,
            best_hit: *HitT,
        };
        const leaf_fn = struct {
            fn run(ctx: LeafCtx, range: tinycurvebvh.LeafRange, t_cur: *F) void {
                if (comptime (buildconfig.simd_leaf != .off and GK.element_type == .tri3)) {
                    const pack_offset: usize = range.pack_first;
                    const pack_count = bvh_simd.packsForLeaf(range.elem_count);
                    const packs = ctx.mesh_blas.leaf_tri3_packs.ptr;
                    for (pack_offset..pack_offset + pack_count) |pp| {
                        intersect_simd.intersectTri3Pack(
                            HitT,
                            ctx.ray,
                            ctx.mesh_blas,
                            &packs[pp],
                            ctx.best_hit,
                        );
                    }
                } else {
                    const leaf_coords = ctx.mesh_blas.leaf_coords.ptr;
                    const elem_offset: usize = range.first_elem;
                    for (0..range.elem_count) |ll| {
                        const elem_idx: usize = elem_offset + ll;
                        const base = elem_idx * GK.coords_per_elem;
                        const elem_coords = leaf_coords[base .. base + GK.coords_per_elem];
                        GK.intersectClosest(
                            ctx.ray,
                            ctx.proj_basis,
                            ctx.mesh_blas,
                            elem_idx,
                            elem_coords,
                            ctx.best_hit,
                        );
                    }
                }
                t_cur.* = ctx.best_hit.t;
            }
        }.run;

        tinycurvebvh.traverseBvh4(
            LeafCtx,
            leaf_fn,
            mesh_blas,
            ray.origin.vec,
            slab.inv_dir.vec,
            best_hit.t,
            .{
                .ray = ray,
                .proj_basis = proj_basis,
                .mesh_blas = mesh_blas,
                .best_hit = best_hit,
            },
        );
        return;
    }

    const tree_nodes = mesh_blas.tree_nodes.ptr;
    const leaf_coords = mesh_blas.leaf_coords.ptr;
    var root_t_near: F = undefined;
    if (!intersectAABB(
        tree_nodes[0].bounding_box,
        slab,
        best_hit.t,
        &root_t_near,
    )) {
        return;
    }

    var stack: [types.max_bvh_stack]TraversalEntry = undefined;
    var stack_len: usize = 0;
    var node_idx: u32 = 0;
    const proj_basis = GK.initBasis(ray);

    while (true) {
        const node = &tree_nodes[node_idx];
        if (!node.isLeaf()) {
            const left_idx = node.first_child_or_elem;
            const right_idx = left_idx + 1;
            var t_near_left: F = undefined;
            var t_near_right: F = undefined;
            const hit_left = intersectAABB(
                tree_nodes[left_idx].bounding_box,
                slab,
                best_hit.t,
                &t_near_left,
            );
            const hit_right = intersectAABB(
                tree_nodes[right_idx].bounding_box,
                slab,
                best_hit.t,
                &t_near_right,
            );

            if (hit_left and hit_right) {
                std.debug.assert(stack_len < types.max_bvh_stack);
                if (t_near_left <= t_near_right) {
                    stack[stack_len] = .{
                        .node_idx = right_idx,
                        .t_near = t_near_right,
                    };
                    stack_len += 1;
                    node_idx = left_idx;
                } else {
                    stack[stack_len] = .{
                        .node_idx = left_idx,
                        .t_near = t_near_left,
                    };
                    stack_len += 1;
                    node_idx = right_idx;
                }
                continue;
            }
            if (hit_left) {
                node_idx = left_idx;
                continue;
            }
            if (hit_right) {
                node_idx = right_idx;
                continue;
            }
        } else {
            if (comptime (buildconfig.simd_leaf != .off and GK.element_type == .tri3)) {
                const pack_offset: usize = node.first_child_or_elem;
                const pack_count = bvh_simd.packsForLeaf(node.element_count);
                const packs = mesh_blas.leaf_tri3_packs.ptr;
                for (pack_offset..(pack_offset + pack_count)) |pp| {
                    intersect_simd.intersectTri3Pack(
                        HitT,
                        ray,
                        mesh_blas,
                        &packs[pp],
                        best_hit,
                    );
                }
            } else {
                const elem_offset: usize = node.first_child_or_elem;
                const elem_count: usize = node.element_count;
                for (0..elem_count) |ll| {
                    const elem_idx: usize = elem_offset + ll;
                    const base = elem_idx * GK.coords_per_elem;
                    const elem_coords = leaf_coords[base .. base + GK.coords_per_elem];
                    GK.intersectClosest(
                        ray,
                        proj_basis,
                        mesh_blas,
                        elem_idx,
                        elem_coords,
                        best_hit,
                    );
                }
            }
        }

        while (true) {
            if (stack_len == 0) {
                return;
            }
            stack_len -= 1;
            const next_entry = stack[stack_len];
            if (next_entry.t_near <= best_hit.t) {
                node_idx = next_entry.node_idx;
                break;
            }
        }
    }
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

const InitialGuess = struct {
    valid: bool = false,
    gh: Vec2F = Vec2F.initZeros(),
    t: F = 0.0,
};

inline fn fastMin(val_a: F, val_b: F) F {
    return if (val_a < val_b) val_a else val_b;
}

inline fn fastMax(val_a: F, val_b: F) F {
    return if (val_a > val_b) val_a else val_b;
}

inline fn safeInvDir(dir_comp: F) F {
    const eps_dir: F = if (F == f64) 1.0e-150 else 1.0e-18;
    if (@abs(dir_comp) < eps_dir) {
        return if (dir_comp < 0.0) -(1.0 / eps_dir) else (1.0 / eps_dir);
    }
    return 1.0 / dir_comp;
}

inline fn vec3Lerp(vec_a: Vec3F, vec_b: Vec3F, t_val: F) Vec3F {
    return vec_a.add(vec_b.sub(vec_a).mulScal(t_val));
}

inline fn edgeFunction2D(pt_a: Vec2F, pt_b: Vec2F, pt_p: Vec2F) F {
    return (pt_p.vec[0] - pt_a.vec[0]) * (pt_b.vec[1] - pt_a.vec[1]) -
        (pt_p.vec[1] - pt_a.vec[1]) * (pt_b.vec[0] - pt_a.vec[0]);
}

fn barycentricTest2D(
    pt_p: Vec2F,
    pt_a: Vec2F,
    pt_b: Vec2F,
    pt_c: Vec2F,
    bary_out: *Vec3F,
) bool {
    const v0 = pt_b.sub(pt_a);
    const v1 = pt_c.sub(pt_a);
    const v2 = pt_p.sub(pt_a);

    const d00 = v0.dot(v0);
    const d01 = v0.dot(v1);
    const d11 = v1.dot(v1);
    const d20 = v2.dot(v0);
    const d21 = v2.dot(v1);

    const denom = d00 * d11 - d01 * d01;
    const scale = d00 * d11;
    if (scale == 0.0 or @abs(denom) <= 1.0e-12 * scale) {
        return false;
    }

    const bv = (d11 * d20 - d01 * d21) / denom;
    const bw = (d00 * d21 - d01 * d20) / denom;
    const bu = 1.0 - bv - bw;
    bary_out.* = lm.initVec3(F, bu, bv, bw);
    const bary_eps: F = -1.0e-12;
    return (bu >= bary_eps) and (bv >= bary_eps) and (bw >= bary_eps);
}

fn findElementDiagonal(comptime N: usize, nodes: *const [N]Vec3F) F {
    var low = nodes[0];
    var high = nodes[0];
    for (1..N) |ii| {
        for (0..3) |cc| {
            low.vec[cc] = @min(low.vec[cc], nodes[ii].vec[cc]);
            high.vec[cc] = @max(high.vec[cc], nodes[ii].vec[cc]);
        }
    }
    const diag = ray_mod.vec3Norm(high.sub(low));
    return if (diag > 0.0) diag else 1.0;
}

fn evaluateSurface(
    comptime N: usize,
    xi: F,
    eta: F,
    nodes: *const [N]Vec3F,
) Vec3F {
    const weights = luca.shapefun.shapeWeights(N, xi, eta);
    var pt = Vec3F.initZeros();
    for (0..N) |ii| {
        pt = pt.add(nodes[ii].mulScal(weights[ii]));
    }
    return pt;
}

fn boundaryLimit(comptime N: usize, gh: *Vec2F) void {
    if (N == 6) {
        gh.vec[0] = std.math.clamp(gh.vec[0], @as(F, 0.0), @as(F, 1.0));
        gh.vec[1] = std.math.clamp(gh.vec[1], @as(F, 0.0), @as(F, 1.0));
        const sum = gh.vec[0] + gh.vec[1];
        if (sum > 1.0) {
            gh.vec[0] /= sum;
            gh.vec[1] /= sum;
        }
    } else {
        gh.vec[0] = std.math.clamp(gh.vec[0], @as(F, -1.0), @as(F, 1.0));
        gh.vec[1] = std.math.clamp(gh.vec[1], @as(F, -1.0), @as(F, 1.0));
    }
}

fn boundaryCheck(comptime N: usize, gh: Vec2F) bool {
    if (N == 6) {
        return gh.vec[0] >= -eps_param_accept and
            gh.vec[1] >= -eps_param_accept and
            (gh.vec[0] + gh.vec[1]) <= 1.0 + eps_param_accept;
    }
    return @abs(gh.vec[0]) <= 1.0 + eps_param_accept and
        @abs(gh.vec[1]) <= 1.0 + eps_param_accept;
}

fn computeWinding(comptime N: usize, proj: *const [N]Vec2F) F {
    if (N == 6) {
        return edgeFunction2D(proj[0], proj[1], proj[2]);
    }
    var winding: F = 0.0;
    for (0..4) |ii| {
        const jj = (ii + 1) & 3;
        winding -= proj[ii].vec[0] * proj[jj].vec[1] -
            proj[jj].vec[0] * proj[ii].vec[1];
    }
    return winding;
}

fn removeDuplicateHullPoints(
    hull: *[max_hull_points]Vec2F,
    hull_uv: *[max_hull_points]Vec2F,
    hull_count: *usize,
    tol: F,
) void {
    if (hull_count.* < 2) return;
    const tol_sq = tol * tol;
    var write_idx: usize = 1;
    for (1..hull_count.*) |ii| {
        const diff = hull[ii].sub(hull[write_idx - 1]);
        if (diff.dot(diff) > tol_sq) {
            hull[write_idx] = hull[ii];
            hull_uv[write_idx] = hull_uv[ii];
            write_idx += 1;
        }
    }
    if (write_idx > 1) {
        const wrap_diff = hull[0].sub(hull[write_idx - 1]);
        if (wrap_diff.dot(wrap_diff) <= tol_sq) {
            write_idx -= 1;
        }
    }
    hull_count.* = write_idx;
}

fn computeInitialGuess(
    comptime N: usize,
    ray: ray_mod.Ray,
    basis: RayProjectionBasis,
    nodes: *const [N]Vec3F,
    diagonal: F,
) InitialGuess {
    var proj: [N]Vec2F = undefined;
    for (0..N) |ii| {
        const rel = nodes[ii].sub(ray.origin);
        proj[ii] = lm.initVec2(F, rel.dot(basis.ex), rel.dot(basis.ey));
    }

    const winding = computeWinding(N, &proj);
    const edge_count: usize = if (N == 6) 3 else 4;
    const uv_nodes = switch (N) {
        6 => uv_nodes_tri6,
        8 => uv_nodes_quad8,
        9 => uv_nodes_quad9,
        else => @compileError("Unsupported curved element"),
    };

    var hull: [max_hull_points]Vec2F = undefined;
    var hull_uv: [max_hull_points]Vec2F = undefined;
    var hull_count: usize = 0;

    for (0..edge_count) |ee| {
        const edge_ids = if (N == 6) edge_nodes_tri[ee] else edge_nodes_quad[ee];
        const pt_a = proj[edge_ids[0]];
        const pt_m = proj[edge_ids[1]];
        const pt_b = proj[edge_ids[2]];
        const uv_a = uv_nodes[edge_ids[0]];
        const uv_m = uv_nodes[edge_ids[1]];
        const uv_b = uv_nodes[edge_ids[2]];

        var ef = edgeFunction2D(pt_a, pt_b, pt_m);
        if (winding < 0.0) {
            ef = -ef;
        }

        const support: Vec2F = if (ef >= 0.0)
            pt_m
        else
            pt_m.mulScal(2.0).sub(pt_a.add(pt_b).mulScal(0.5));

        hull[hull_count] = pt_a;
        hull_uv[hull_count] = uv_a;
        hull_count += 1;

        hull[hull_count] = support;
        hull_uv[hull_count] = uv_m;
        hull_count += 1;

        hull[hull_count] = pt_b;
        hull_uv[hull_count] = uv_b;
        hull_count += 1;
    }

    removeDuplicateHullPoints(
        &hull,
        &hull_uv,
        &hull_count,
        1.0e-10 * diagonal,
    );

    if (hull_count < 3) {
        return .{};
    }

    var center = Vec2F.initZeros();
    var center_uv = Vec2F.initZeros();
    for (0..hull_count) |ii| {
        center = center.add(hull[ii]);
        center_uv = center_uv.add(hull_uv[ii]);
    }
    const inv_cnt: F = 1.0 / @as(F, @floatFromInt(hull_count));
    center = center.mulScal(inv_cnt);
    center_uv = center_uv.mulScal(inv_cnt);

    const origin_2d = Vec2F.initZeros();
    for (0..hull_count) |ii| {
        const jj = (ii + 1) % hull_count;
        var bary = Vec3F.initZeros();
        if (!barycentricTest2D(origin_2d, center, hull[ii], hull[jj], &bary)) {
            continue;
        }

        const gh_bary = center_uv.mulScal(bary.vec[0])
            .add(hull_uv[ii].mulScal(bary.vec[1]))
            .add(hull_uv[jj].mulScal(bary.vec[2]));
        var gh = center_uv.add(gh_bary.sub(center_uv).mulScal(guess_damping_alpha));
        boundaryLimit(N, &gh);

        const surf_pt = evaluateSurface(N, gh.vec[0], gh.vec[1], nodes);
        const t_guess = surf_pt.sub(ray.origin).dot(ray.direction);
        return .{
            .valid = true,
            .gh = gh,
            .t = t_guess,
        };
    }

    return .{};
}

fn solveLinear3x3Cols(col0: Vec3F, col1: Vec3F, col2: Vec3F, rhs: Vec3F) ?Vec3F {
    const c1_x_c2 = ray_mod.vec3Cross(col1, col2);
    const det = col0.dot(c1_x_c2);
    const c1_x_c2_norm = ray_mod.vec3Norm(c1_x_c2);
    if (c1_x_c2_norm == 0.0 or @abs(det) < eps_sub_det * c1_x_c2_norm) {
        return null;
    }
    const inv_det: F = 1.0 / det;
    const x0 = rhs.dot(c1_x_c2) * inv_det;
    const x1 = rhs.dot(ray_mod.vec3Cross(col2, col0)) * inv_det;
    const x2 = rhs.dot(ray_mod.vec3Cross(col0, col1)) * inv_det;
    return lm.initVec3(F, x0, x1, x2);
}

fn overwriteHitElem(
    comptime N: usize,
    comptime BlasT: type,
    mesh_blas: *const BlasT,
    elem_idx: usize,
    render_format: luca.RenderFormat,
    hit_out: *types.HitRecord,
) void {
    const xi: F = if (N == 3)
        hit_out.elem_interp_coords.vec[1]
    else
        hit_out.elem_interp_coords.vec[0];
    const eta: F = if (N == 3)
        hit_out.elem_interp_coords.vec[2]
    else
        hit_out.elem_interp_coords.vec[1];
    const weights: [N]F = if (N == 3)
        .{
            hit_out.elem_interp_coords.vec[0],
            hit_out.elem_interp_coords.vec[1],
            hit_out.elem_interp_coords.vec[2],
        }
    else
        luca.shapefun.shapeWeights(N, xi, eta);

    switch (mesh_blas.normal_type) {
        .none => {
            hit_out.normal_shading = hit_out.normal_surface;
        },
        .exact => {
            if (N == 4) {
                const coord_base = elem_idx * N * types.node_coords_dim;
                var node_coords: [N]Vec3F = undefined;
                for (0..N) |nn| {
                    node_coords[nn] = Vec3F.initSlice(
                        mesh_blas.leaf_coords[coord_base + nn * 3 .. coord_base + nn * 3 + 3],
                    );
                }
                const jac = luca.shapefun.faceJacobian(N, xi, eta, &node_coords);
                hit_out.normal_shading = ray_mod.vec3Cross(jac.d_xi, jac.d_eta);
            } else {
                hit_out.normal_shading = hit_out.normal_surface;
            }
        },
        .avg, .angle_avg => {
            const norm_base = elem_idx * 3 * N;
            var nx: F = 0.0;
            var ny: F = 0.0;
            var nz: F = 0.0;
            inline for (0..N) |nn| {
                const w_val = weights[nn];
                nx += w_val * mesh_blas.leaf_normals[norm_base + 0 * N + nn];
                ny += w_val * mesh_blas.leaf_normals[norm_base + 1 * N + nn];
                nz += w_val * mesh_blas.leaf_normals[norm_base + 2 * N + nn];
            }
            hit_out.normal_shading = lm.initVec3(F, nx, ny, nz);
        },
    }

    const role = std.meta.activeTag(render_format);
    const num_ch: usize = @intCast(render_format.channels());
    const hit_pt = luca.shadereval.HitEvalPoint(N){
        .elem_idx = elem_idx,
        .weights = weights,
        .xi = xi,
        .eta = eta,
        .world_pos = hit_out.point_intersection.vec,
        .normal = ray_mod.vec3StableNormalized(hit_out.normal_shading).vec,
    };

    if (luca.shaderops.selectShader(
        luca.shadertypes.ShaderMonoPrepared,
        luca.shadertypes.ShaderPipePrepared,
        &mesh_blas.shaders,
        role,
    )) |selected| {
        switch (selected) {
            .direct => |mono| {
                hit_out.channels[0] = luca.shadereval.evalMonoHit(N, mono, hit_pt);
            },
            .pipe => |pipe| {
                luca.shadereval.evalPipeHit(
                    N,
                    pipe,
                    hit_pt,
                    hit_out.channels[0..num_ch],
                );
            },
        }
    } else {
        for (0..num_ch) |cc| {
            hit_out.channels[cc] = 0.0;
        }
    }

    hit_out.face_color = if (render_format == .rgb)
        lm.initVec3(F, hit_out.channels[0], hit_out.channels[1], hit_out.channels[2])
    else
        lm.initVec3(F, hit_out.channels[0], hit_out.channels[0], hit_out.channels[0]);
}
