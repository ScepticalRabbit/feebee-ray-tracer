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
const sobol = @import("sobol.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const Ray = struct {
    origin: Vec3F = Vec3F.initZeros(),
    direction: Vec3F = Vec3F.initZeros(),
    t_min: F = -std.math.inf(F),
    t_max: F = std.math.inf(F),
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub inline fn rayAtT(t_val: F, ray: Ray) Vec3F {
    return ray.origin.add(ray.direction.mulScal(t_val));
}

pub inline fn vec3Cross(vec_a: Vec3F, vec_b: Vec3F) Vec3F {
    return lagomath.initVec3(
        F,
        vec_a.vec[1] * vec_b.vec[2] - vec_a.vec[2] * vec_b.vec[1],
        vec_a.vec[2] * vec_b.vec[0] - vec_a.vec[0] * vec_b.vec[2],
        vec_a.vec[0] * vec_b.vec[1] - vec_a.vec[1] * vec_b.vec[0],
    );
}

pub inline fn vec3Dot(vec_a: Vec3F, vec_b: Vec3F) F {
    return vec_a.vec[0] * vec_b.vec[0] +
        vec_a.vec[1] * vec_b.vec[1] +
        vec_a.vec[2] * vec_b.vec[2];
}

pub inline fn vec3Hadamard(vec_a: Vec3F, vec_b: Vec3F) Vec3F {
    return lagomath.initVec3(
        F,
        vec_a.vec[0] * vec_b.vec[0],
        vec_a.vec[1] * vec_b.vec[1],
        vec_a.vec[2] * vec_b.vec[2],
    );
}

pub inline fn vec3NormSq(vec_in: Vec3F) F {
    return vec3Dot(vec_in, vec_in);
}

pub inline fn vec3Norm(vec_in: Vec3F) F {
    return @sqrt(vec3NormSq(vec_in));
}

/// Stable normalization matching Eigen's `stableNormalized()` (avoids overflow/underflow
/// and returns zero vector if norm is zero).
pub inline fn vec3StableNormalized(vec_in: Vec3F) Vec3F {
    const len_sq = vec3NormSq(vec_in);
    const min_normal_sq: F = if (F == f64) 1.0e-100 else 1.0e-18;
    const max_normal_sq: F = if (F == f64) 1.0e100 else 1.0e18;
    if (len_sq > min_normal_sq and len_sq < max_normal_sq) {
        return vec_in.mulScal(1.0 / @sqrt(len_sq));
    }
    const abs_max = @max(
        @abs(vec_in.vec[0]),
        @max(@abs(vec_in.vec[1]), @abs(vec_in.vec[2])),
    );
    if (abs_max == 0.0) {
        return Vec3F.initZeros();
    }
    const scaled = vec_in.mulScal(1.0 / abs_max);
    const len = vec3Norm(scaled);
    if (len == 0.0) {
        return Vec3F.initZeros();
    }
    return scaled.mulScal(1.0 / len);
}

pub inline fn vec3Negate(vec_in: Vec3F) Vec3F {
    return lagomath.initVec3(F, -vec_in.vec[0], -vec_in.vec[1], -vec_in.vec[2]);
}

pub inline fn concentricDiskSample(a_val: F, b_val: F) [2]F {
    if (a_val == 0.0 and b_val == 0.0) {
        return .{ 0.0, 0.0 };
    }
    const pi_val: F = std.math.pi;
    var rad: F = undefined;
    var theta: F = undefined;
    if (@abs(a_val) > @abs(b_val)) {
        rad = a_val;
        theta = (pi_val / 4.0) * (b_val / a_val);
    } else {
        rad = b_val;
        theta = (pi_val / 2.0) - (pi_val / 4.0) * (a_val / b_val);
    }
    return .{ rad * @cos(theta), rad * @sin(theta) };
}

pub inline fn primaryRayPinhole(camera_center: Vec3F, pixel_sample: Vec3F) Ray {
    const ray_dir = vec3StableNormalized(pixel_sample.sub(camera_center));
    return .{
        .origin = camera_center,
        .direction = ray_dir,
    };
}

pub inline fn primaryRayThinLens(
    camera_center: Vec3F,
    pixel_sample: Vec3F,
    defocus_row_0: Vec3F,
    defocus_row_1: Vec3F,
    sampler: sobol.SobolSampler,
) Ray {
    const lens_uv = sampler.lensSample();
    const disk = concentricDiskSample(2.0 * lens_uv[0] - 1.0, 2.0 * lens_uv[1] - 1.0);
    const defocus_offset = defocus_row_0.mulScal(disk[0]).add(
        defocus_row_1.mulScal(disk[1]),
    );
    const ray_origin = camera_center.add(defocus_offset);
    const ray_dir = vec3StableNormalized(pixel_sample.sub(ray_origin));
    return .{
        .origin = ray_origin,
        .direction = ray_dir,
    };
}
