// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Ported from C++ Feebee rtmaterials.h / rtmaterials.cpp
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
const types = @import("types.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const max_ray_stack: usize = 256;

pub const RayStack = struct {
    items: [max_ray_stack]types.RayState = undefined,
    len: usize = 0,

    pub inline fn push(self: *RayStack, state: types.RayState) void {
        std.debug.assert(self.len < max_ray_stack);
        self.items[self.len] = state;
        self.len += 1;
    }

    pub inline fn pop(self: *RayStack) types.RayState {
        std.debug.assert(self.len > 0);
        self.len -= 1;
        return self.items[self.len];
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub inline fn interiorFind(
    list: *const [types.interior_list_max]types.InteriorEntry,
    count: u8,
    blas_idx: i32,
) ?usize {
    for (0..count) |ii| {
        if (list[ii].blas_idx == blas_idx) {
            return ii;
        }
    }
    return null;
}

pub inline fn interiorHighestPriorityIdx(
    list: *const [types.interior_list_max]types.InteriorEntry,
    count: u8,
) ?usize {
    var best_idx: ?usize = null;
    var best_priority: i32 = std.math.minInt(i32);
    for (0..count) |ii| {
        if (list[ii].priority > best_priority) {
            best_priority = list[ii].priority;
            best_idx = ii;
        }
    }
    return best_idx;
}

pub inline fn interiorTopRi(
    list: *const [types.interior_list_max]types.InteriorEntry,
    count: u8,
    fallback_ri: F,
) F {
    if (interiorHighestPriorityIdx(list, count)) |idx| {
        return list[idx].refractive_index;
    }
    return fallback_ri;
}

pub inline fn interiorTopAbsorption(
    list: *const [types.interior_list_max]types.InteriorEntry,
    count: u8,
) Vec3F {
    if (interiorHighestPriorityIdx(list, count)) |idx| {
        return list[idx].absorption;
    }
    return Vec3F.initZeros();
}

pub inline fn interiorToggle(
    list: *[types.interior_list_max]types.InteriorEntry,
    count: *u8,
    blas_idx: i32,
    priority: i32,
    refractive_index: F,
    absorption: Vec3F,
) bool {
    if (interiorFind(list, count.*, blas_idx)) |idx| {
        count.* -= 1;
        list[idx] = list[count.*];
        return false;
    }
    std.debug.assert(count.* < types.interior_list_max);
    list[count.*] = .{
        .absorption = absorption,
        .refractive_index = refractive_index,
        .priority = priority,
        .blas_idx = blas_idx,
    };
    count.* += 1;
    return true;
}

pub inline fn applyAbsorption(
    accumulated_color: *Vec3F,
    absorption: Vec3F,
    path_length: F,
) void {
    const trans = lagomath.initVec3(
        F,
        @exp(-absorption.vec[0] * path_length),
        @exp(-absorption.vec[1] * path_length),
        @exp(-absorption.vec[2] * path_length),
    );
    accumulated_color.* = ray_mod.vec3Hadamard(accumulated_color.*, trans);
}

pub inline fn reflectanceFresnel(
    ri_from: F,
    ri_to: F,
    cos_theta_i: F,
    cos_theta_t: F,
) F {
    const n1_cti = ri_from * cos_theta_i;
    const n2_ctt = ri_to * cos_theta_t;
    const n1_ctt = ri_from * cos_theta_t;
    const n2_cti = ri_to * cos_theta_i;

    const rs = (n1_cti - n2_ctt) / (n1_cti + n2_ctt);
    const rp = (n1_ctt - n2_cti) / (n1_ctt + n2_cti);
    return 0.5 * (rs * rs + rp * rp);
}

pub fn shadeUnlit(
    current_state: *const types.RayState,
    hit: *const types.HitRecord,
    total_color: *Vec3F,
) void {
    total_color.* = total_color.add(
        ray_mod.vec3Hadamard(current_state.accumulated_color, hit.face_color),
    );
}

pub fn shadeDiffuse(
    current_state: *const types.RayState,
    hit: *types.HitRecord,
    albedo: Vec3F,
    offset: F,
    stack: *RayStack,
    total_color: *Vec3F,
) void {
    total_color.* = total_color.add(
        ray_mod.vec3Hadamard(current_state.accumulated_color, hit.emission),
    );
    const next_color = ray_mod.vec3Hadamard(current_state.accumulated_color, albedo);

    hit.normalizeAndFlipNormals(current_state.ray);
    hit.alignNormals();
    const normal_shade = hit.normal_shading;
    const normal_geo = hit.normal_surface;

    // Duff et al. (Pixar) orthonormal basis
    const sign: F = std.math.copysign(@as(F, 1.0), normal_shade.vec[2]);
    const a_val: F = -1.0 / (sign + normal_shade.vec[2]);
    const b_val: F = normal_shade.vec[0] * normal_shade.vec[1] * a_val;
    const basis_1 = lagomath.initVec3(
        F,
        1.0 + sign * normal_shade.vec[0] * normal_shade.vec[0] * a_val,
        sign * b_val,
        -sign * normal_shade.vec[0],
    );
    const basis_2 = lagomath.initVec3(
        F,
        b_val,
        sign + normal_shade.vec[1] * normal_shade.vec[1] * a_val,
        -normal_shade.vec[1],
    );

    const scatter_uv = current_state.sampler.bounceScatter(current_state.depth);
    const r1: F = 2.0 * std.math.pi * scatter_uv[0];
    const r2: F = scatter_uv[1];
    const r2_sqrt: F = @sqrt(r2);

    const dir_raw = basis_1.mulScal(@cos(r1) * r2_sqrt)
        .add(basis_2.mulScal(@sin(r1) * r2_sqrt))
        .add(normal_shade.mulScal(@sqrt(1.0 - r2)));
    var new_dir = ray_mod.vec3StableNormalized(dir_raw);
    if (ray_mod.vec3NormSq(new_dir) < 0.5) {
        new_dir = normal_shade;
    }

    const pt_norm = ray_mod.vec3Norm(hit.point_intersection);
    const ray_new = ray_mod.Ray{
        .origin = hit.point_intersection.add(normal_geo.mulScal(offset)),
        .direction = new_dir,
        .t_min = buildconfig.tol.spawned_t_min_base * @max(@as(F, 1.0), pt_norm),
    };

    stack.push(.{
        .ray = ray_new,
        .accumulated_color = next_color,
        .interior_list = current_state.interior_list,
        .sampler = current_state.sampler,
        .depth = current_state.depth + 1,
        .interior_count = current_state.interior_count,
    });
}

pub fn shadeSpecular(
    current_state: *const types.RayState,
    hit: *types.HitRecord,
    albedo: Vec3F,
    offset: F,
    stack: *RayStack,
    total_color: *Vec3F,
) void {
    total_color.* = total_color.add(
        ray_mod.vec3Hadamard(current_state.accumulated_color, hit.emission),
    );

    hit.normalizeAndFlipNormals(current_state.ray);
    hit.alignNormals();
    const normal_geo = hit.normal_surface;
    const normal_shade = hit.normal_shading;

    const next_color = ray_mod.vec3Hadamard(current_state.accumulated_color, albedo);
    const ray_dir = current_state.ray.direction;

    var reflected = ray_dir.sub(
        normal_shade.mulScal(2.0 * ray_dir.dot(normal_shade)),
    );
    if (reflected.dot(normal_geo) < 0.0) {
        reflected = ray_dir.sub(
            normal_geo.mulScal(2.0 * ray_dir.dot(normal_geo)),
        );
    }

    const pt_norm = ray_mod.vec3Norm(hit.point_intersection);
    const ray_new = ray_mod.Ray{
        .origin = hit.point_intersection.add(normal_geo.mulScal(offset)),
        .direction = ray_mod.vec3StableNormalized(reflected),
        .t_min = buildconfig.tol.spawned_t_min_base * @max(@as(F, 1.0), pt_norm),
    };

    stack.push(.{
        .ray = ray_new,
        .accumulated_color = next_color,
        .interior_list = current_state.interior_list,
        .sampler = current_state.sampler,
        .depth = current_state.depth + 1,
        .interior_count = current_state.interior_count,
    });
}

pub fn shadeRefractive(
    comptime object_type: types.ObjectType,
    current_state: *const types.RayState,
    hit: *types.HitRecord,
    scene_ri: F,
    min_refractive_depth: u32,
    offset: F,
    stack: *RayStack,
    total_color: *Vec3F,
) void {
    total_color.* = total_color.add(
        ray_mod.vec3Hadamard(current_state.accumulated_color, hit.emission),
    );

    const next_color_refl = current_state.accumulated_color;
    var next_color_refr = current_state.accumulated_color;
    const p_intersect = hit.point_intersection;
    const spawned_t_min = buildconfig.tol.spawned_t_min_base *
        @max(@as(F, 1.0), ray_mod.vec3Norm(p_intersect));
    const ray_dir = current_state.ray.direction;
    const interior_count = current_state.interior_count;
    const interior_list = current_state.interior_list;

    hit.normalizeAndFlipNormals(current_state.ray);
    hit.alignNormals();
    const normal_geo = hit.normal_surface;
    const normal_shade = hit.normal_shading;

    var refracted_list = interior_list;
    var refracted_count = interior_count;

    const ri_from = interiorTopRi(&interior_list, interior_count, scene_ri);
    var ri_to: F = scene_ri;
    if (object_type == .shell) {
        ri_to = hit.refractive_index;
    } else {
        _ = interiorToggle(
            &refracted_list,
            &refracted_count,
            hit.hit_blas_idx,
            hit.hit_blas_priority,
            hit.refractive_index,
            hit.face_color,
        );
        ri_to = interiorTopRi(&refracted_list, refracted_count, scene_ri);
    }

    const cos_theta_i = std.math.clamp(
        -ray_dir.dot(normal_shade),
        @as(F, 0.0),
        @as(F, 1.0),
    );
    var reflected_dir = ray_mod.vec3StableNormalized(
        ray_dir.add(normal_shade.mulScal(2.0 * cos_theta_i)),
    );
    if (reflected_dir.dot(normal_geo) < 0.0) {
        const cos_theta_geo = @max(@as(F, 0.0), -ray_dir.dot(normal_geo));
        reflected_dir = ray_mod.vec3StableNormalized(
            ray_dir.add(normal_geo.mulScal(2.0 * cos_theta_geo)),
        );
    }

    const ri_ratio = ri_from / ri_to;
    const sin2_theta_t = ri_ratio * ri_ratio * (1.0 - cos_theta_i * cos_theta_i);

    if (object_type == .solid and sin2_theta_t > 1.0) {
        const tir_ray = ray_mod.Ray{
            .origin = p_intersect.add(normal_geo.mulScal(offset)),
            .direction = reflected_dir,
            .t_min = spawned_t_min,
        };
        stack.push(.{
            .ray = tir_ray,
            .accumulated_color = next_color_refl,
            .interior_list = interior_list,
            .sampler = current_state.sampler,
            .depth = current_state.depth + 1,
            .interior_count = interior_count,
        });
        return;
    }

    const cos_theta_t: F = if (object_type == .shell)
        @sqrt(@max(@as(F, 0.0), 1.0 - sin2_theta_t))
    else
        @sqrt(1.0 - sin2_theta_t);

    var reflectance = reflectanceFresnel(ri_from, ri_to, cos_theta_i, cos_theta_t);
    if (object_type == .shell) {
        reflectance = (2.0 * reflectance) / (1.0 + reflectance);
    }
    const transmittance: F = 1.0 - reflectance;

    const reflected_ray = ray_mod.Ray{
        .origin = p_intersect.add(normal_geo.mulScal(offset)),
        .direction = reflected_dir,
        .t_min = spawned_t_min,
    };

    const refr_dir_raw = ray_dir.mulScal(ri_ratio).add(
        normal_shade.mulScal(ri_ratio * cos_theta_i - cos_theta_t),
    );
    var refracted_ray = ray_mod.Ray{
        .origin = Vec3F.initZeros(),
        .direction = ray_mod.vec3StableNormalized(refr_dir_raw),
        .t_min = spawned_t_min,
    };

    if (object_type == .shell) {
        const in_slab_dir = refracted_ray.direction;
        const cos_t_abs = @abs(in_slab_dir.dot(ray_mod.vec3Negate(normal_shade)));
        const cos_shell_min: F = 0.01;
        if (cos_t_abs < cos_shell_min) {
            refracted_ray.origin = p_intersect.sub(normal_geo.mulScal(offset));
            const path_in_slab = hit.thickness / cos_shell_min;
            applyAbsorption(&next_color_refr, hit.face_color, path_in_slab);
        } else {
            const path_in_slab = hit.thickness / cos_t_abs;
            applyAbsorption(&next_color_refr, hit.face_color, path_in_slab);
            const exit_pt = p_intersect.add(in_slab_dir.mulScal(path_in_slab));
            refracted_ray.origin = exit_pt.sub(normal_geo.mulScal(offset));
        }
        refracted_ray.direction = ray_dir;
    } else {
        refracted_ray.origin = p_intersect.sub(normal_geo.mulScal(offset));
    }

    const out_refr_list = if (object_type == .shell) interior_list else refracted_list;
    const out_refr_count = if (object_type == .shell) interior_count else refracted_count;

    if (current_state.depth >= min_refractive_depth) {
        const prob_refl = std.math.clamp(reflectance, @as(F, 0.1), @as(F, 0.9));
        if (current_state.sampler.bounceDecision(current_state.depth) < prob_refl) {
            const scale_refl = reflectance / prob_refl;
            stack.push(.{
                .ray = reflected_ray,
                .accumulated_color = next_color_refl.mulScal(scale_refl),
                .interior_list = interior_list,
                .sampler = current_state.sampler,
                .depth = current_state.depth + 1,
                .interior_count = interior_count,
            });
        } else {
            const scale_trans = transmittance / (1.0 - prob_refl);
            stack.push(.{
                .ray = refracted_ray,
                .accumulated_color = next_color_refr.mulScal(scale_trans),
                .interior_list = out_refr_list,
                .sampler = current_state.sampler,
                .depth = current_state.depth + 1,
                .interior_count = out_refr_count,
            });
        }
        return;
    }

    stack.push(.{
        .ray = reflected_ray,
        .accumulated_color = next_color_refl.mulScal(reflectance),
        .interior_list = interior_list,
        .sampler = current_state.sampler,
        .depth = current_state.depth + 1,
        .interior_count = interior_count,
    });
    stack.push(.{
        .ray = refracted_ray,
        .accumulated_color = next_color_refr.mulScal(transmittance),
        .interior_list = out_refr_list,
        .sampler = current_state.sampler,
        .depth = current_state.depth + 1,
        .interior_count = out_refr_count,
    });
}
