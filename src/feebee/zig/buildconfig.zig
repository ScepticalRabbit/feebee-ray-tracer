// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const build_options_mod = @import("build_options");
const lagomath = @import("lagomath");
const buildoptions = @import("buildoptions.zig");

const build_options = build_options_mod.values;

pub const default_precision = switch (build_options.precision) {
    .f32 => f32,
    .f64 => f64,
};

pub const F = default_precision;
pub const Scal = F;
pub const Scalar = F;

pub const Vec2F = lagomath.Vec2T(F);
pub const Vec3F = lagomath.Vec3T(F);
pub const Mat22F = lagomath.Mat22T(F);
pub const Mat33F = lagomath.Mat33T(F);
pub const Mat44F = lagomath.Mat44T(F);

pub const Tol = struct {
    eps: F,
    ray_offset_mag: F,
    spawned_t_min_base: F,
    aabb_rel_buffer: F,
    aabb_min_buffer: F,
};

pub fn defaultTolForPrecision(comptime T: type) Tol {
    return switch (T) {
        f64 => .{
            .eps = std.math.floatEps(f64),
            .ray_offset_mag = 1.0e7,
            .spawned_t_min_base = 1.0e-7,
            .aabb_rel_buffer = 1.0e-4,
            .aabb_min_buffer = 1.0e-9,
        },
        f32 => .{
            .eps = std.math.floatEps(f32),
            .ray_offset_mag = 1.0e3,
            .spawned_t_min_base = 1.0e-4,
            .aabb_rel_buffer = 1.0e-4,
            .aabb_min_buffer = 1.0e-6,
        },
        else => @compileError("Feebee precision must be f32 or f64"),
    };
}

pub const tol = defaultTolForPrecision(F);
