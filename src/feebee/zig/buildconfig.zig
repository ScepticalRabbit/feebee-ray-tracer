// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const build_options_mod = @import("build_options");
const buildoptions = @import("buildoptions.zig");

const build_options = build_options_mod.values;

pub const default_precision = luca.F;

pub const F = luca.F;
pub const Scal = F;
pub const Scalar = F;

pub const SimdMode = buildoptions.SimdMode;
pub const SimdLeafMode = buildoptions.SimdLeafMode;
pub const SimdNewtonMode = buildoptions.SimdNewtonMode;
pub const SimdPacketMode = buildoptions.SimdPacketMode;
pub const SimdTexMode = buildoptions.SimdTexMode;
pub const SimdBvhBuildMode = buildoptions.SimdBvhBuildMode;

pub const default_simd: SimdMode = @field(SimdMode, @tagName(build_options.simd));

pub const simd_leaf: SimdLeafMode = if (default_simd == .off)
    .off
else
    @field(SimdLeafMode, @tagName(build_options.simd_leaf));

pub const simd_newton: SimdNewtonMode = if (default_simd == .off)
    .off
else
    @field(SimdNewtonMode, @tagName(build_options.simd_newton));

pub const simd_packet: SimdPacketMode = if (default_simd == .off)
    .off
else
    @field(SimdPacketMode, @tagName(build_options.simd_packet));

pub const simd_tex: SimdTexMode = if (default_simd == .off)
    .off
else
    @field(SimdTexMode, @tagName(build_options.simd_tex));

pub const simd_bvh_build: SimdBvhBuildMode = if (default_simd == .off)
    .off
else
    @field(SimdBvhBuildMode, @tagName(build_options.simd_bvh_build));

pub const enable_tinybvh: bool = build_options.enable_tinybvh;

pub fn defaultSimdVecWidthForPrecision(comptime precision: type) comptime_int {
    if (build_options.simd_vector_width > 0) {
        return build_options.simd_vector_width;
    }
    const option_precision: buildoptions.Precision = switch (precision) {
        f32 => .f32,
        f64 => .f64,
        else => @compileError("Feebee precision must be f32 or f64"),
    };
    return comptime option_precision.defaultSimdVectorWidth();
}

pub const S: comptime_int = defaultSimdVecWidthForPrecision(F);
pub const SimdWidth: comptime_int = S;

pub const VecSF = @Vector(S, F);
pub const VecSU = @Vector(S, usize);
pub const VecSI = @Vector(S, isize);
pub const VecSB = @Vector(S, bool);
pub const VecSU8 = @Vector(S, u8);
pub const VecSU32 = @Vector(S, u32);
pub const VecSI32 = @Vector(S, i32);

pub const Vec2F = luca.Vec2F;
pub const Vec3F = luca.Vec3F;
pub const Mat22F = luca.Mat22F;
pub const Mat33F = luca.Mat33F;
pub const Mat44F = luca.Mat44F;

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
