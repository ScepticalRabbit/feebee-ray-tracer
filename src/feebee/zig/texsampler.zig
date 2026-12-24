// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Ported from C++ Feebee rtcolorsampling.h / rtcolorsampling.cpp
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec2F = buildconfig.Vec2F;
const Vec3F = buildconfig.Vec3F;
const types = @import("types.zig");

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn sampleTexture(
    sampler_type: types.TextureSampler,
    texture: types.Texture,
    uv: Vec2F,
) Vec3F {
    return switch (sampler_type) {
        .nearest => sampleNearest(texture, uv),
        .lanczos_2 => sampleKernel(kernelLanczos2, -1, 2, texture, uv),
        .lanczos_3 => sampleKernel(kernelLanczos3, -2, 3, texture, uv),
        .catmull_rom => sampleKernel(kernelCatmullRom, -1, 2, texture, uv),
        .mitchell_netravali => sampleKernel(kernelMitchellNetravali, -1, 2, texture, uv),
        .bspline => sampleKernel(kernelBspline, -1, 2, texture, uv),
        .quintic_spline => sampleKernel(kernelQuinticSpline, -2, 3, texture, uv),
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

fn sampleNearest(texture: types.Texture, uv: Vec2F) Vec3F {
    const height_f: F = @floatFromInt(texture.height - 1);
    const width_f: F = @floatFromInt(texture.width - 1);
    const u_clamped = std.math.clamp(uv.vec[0], @as(F, 0.0), @as(F, 1.0));
    const v_clamped = std.math.clamp(uv.vec[1], @as(F, 0.0), @as(F, 1.0));

    const ix: usize = @intFromFloat(u_clamped * width_f);
    const iy: usize = @intFromFloat((1.0 - v_clamped) * height_f);
    const gray = texture.data[iy * texture.width + ix];
    return lagomath.initVec3(F, gray, gray, gray);
}

fn sampleKernel(
    comptime kernelFn: fn (F) F,
    comptime loop_start: isize,
    comptime loop_end: isize,
    texture: types.Texture,
    uv: Vec2F,
) Vec3F {
    const height_i: isize = @intCast(texture.height);
    const width_i: isize = @intCast(texture.width);
    const width_f: F = @floatFromInt(texture.width);
    const height_f: F = @floatFromInt(texture.height);

    const texel_x = uv.vec[0] * width_f - 0.5;
    const texel_y = uv.vec[1] * height_f - 0.5;
    const center_x: isize = @intFromFloat(@round(texel_x));
    const center_y: isize = @intFromFloat(@round(texel_y));

    const span: usize = @intCast(loop_end - loop_start + 1);
    var weights_x: [span]F = undefined;
    var indices_x: [span]usize = undefined;
    var sum_weight_x: F = 0.0;

    for (0..span) |ii| {
        const offset_x: isize = loop_start + @as(isize, @intCast(ii));
        const coord_x = center_x + offset_x;
        const clamped_x = std.math.clamp(coord_x, @as(isize, 0), width_i - 1);
        indices_x[ii] = @intCast(clamped_x);
        const dist_x = texel_x - @as(F, @floatFromInt(coord_x));
        weights_x[ii] = kernelFn(dist_x);
        sum_weight_x += weights_x[ii];
    }

    var color: F = 0.0;
    var sum_weight_y: F = 0.0;

    for (0..span) |jj| {
        const offset_y: isize = loop_start + @as(isize, @intCast(jj));
        const coord_y = center_y + offset_y;
        const clamped_y: usize = @intCast(
            std.math.clamp(coord_y, @as(isize, 0), height_i - 1),
        );
        const dist_y = texel_y - @as(F, @floatFromInt(coord_y));
        const weight_y = kernelFn(dist_y);
        sum_weight_y += weight_y;

        var row_color: F = 0.0;
        const row_offset = clamped_y * texture.width;
        for (0..span) |ii| {
            row_color += weights_x[ii] * texture.data[row_offset + indices_x[ii]];
        }
        color += weight_y * row_color;
    }

    const total_weight = sum_weight_x * sum_weight_y;
    const norm_color: F = if (@abs(total_weight) > 1.0e-12)
        color / total_weight
    else
        0.0;
    return lagomath.initVec3(F, norm_color, norm_color, norm_color);
}

fn kernelLanczos2(x_val: F) F {
    const tol_snap: F = 1.0e-5;
    const window: F = 2.0;
    const abs_x = @abs(x_val);
    if (abs_x < tol_snap) return 1.0;
    if (abs_x >= window) return 0.0;
    const pi_x = std.math.pi * x_val;
    const pi_x_win = pi_x / window;
    return (@sin(pi_x) / pi_x) * (@sin(pi_x_win) / pi_x_win);
}

fn kernelLanczos3(x_val: F) F {
    const tol_snap: F = 1.0e-5;
    const window: F = 3.0;
    const abs_x = @abs(x_val);
    if (abs_x < tol_snap) return 1.0;
    if (abs_x >= window) return 0.0;
    const pi_x = std.math.pi * x_val;
    const pi_x_win = pi_x / window;
    return (@sin(pi_x) / pi_x) * (@sin(pi_x_win) / pi_x_win);
}

fn kernelCatmullRom(x_val: F) F {
    const abs_x = @abs(x_val);
    if (abs_x <= 1.0) {
        return ((1.5 * abs_x - 2.5) * abs_x + 0.0) * abs_x + 1.0;
    }
    if (abs_x < 2.0) {
        return ((-0.5 * abs_x + 2.5) * abs_x - 4.0) * abs_x + 2.0;
    }
    return 0.0;
}

fn kernelMitchellNetravali(x_val: F) F {
    const abs_x = @abs(x_val);
    const param_b: F = 1.0 / 3.0;
    const param_c: F = 1.0 / 3.0;
    const x2 = abs_x * abs_x;
    const x3 = x2 * abs_x;
    if (abs_x < 1.0) {
        return ((12.0 - 9.0 * param_b - 6.0 * param_c) * x3 +
            (-18.0 + 12.0 * param_b + 6.0 * param_c) * x2 +
            (6.0 - 2.0 * param_b)) / 6.0;
    }
    if (abs_x < 2.0) {
        return ((-param_b - 6.0 * param_c) * x3 +
            (6.0 * param_b + 30.0 * param_c) * x2 +
            (-12.0 * param_b - 48.0 * param_c) * abs_x +
            (8.0 * param_b + 24.0 * param_c)) / 6.0;
    }
    return 0.0;
}

fn kernelBspline(x_val: F) F {
    const abs_x = @abs(x_val);
    if (abs_x < 1.0) {
        return (3.0 * abs_x * abs_x * abs_x - 6.0 * abs_x * abs_x + 4.0) / 6.0;
    }
    if (abs_x < 2.0) {
        const t_val = 2.0 - abs_x;
        return (t_val * t_val * t_val) / 6.0;
    }
    return 0.0;
}

fn kernelQuinticSpline(x_val: F) F {
    const abs_x = @abs(x_val);
    if (abs_x >= 3.0) return 0.0;
    if (abs_x <= 1.0) {
        return ((((-(1.0 / 12.0) * abs_x + (1.0 / 4.0)) * abs_x + 0.0) * abs_x -
            (1.0 / 2.0)) * abs_x + (11.0 / 20.0));
    }
    if (abs_x <= 2.0) {
        const t_val = abs_x - 1.0;
        return (((((1.0 / 24.0) * t_val - (1.0 / 6.0)) * t_val + (1.0 / 6.0)) * t_val -
            (5.0 / 12.0)) * t_val + (13.0 / 60.0));
    }
    const u_val = abs_x - 2.0;
    return (((((-(1.0 / 120.0) * u_val + (1.0 / 24.0)) * u_val - (1.0 / 12.0)) * u_val +
        (1.0 / 12.0)) * u_val - (1.0 / 24.0)) * u_val + (1.0 / 120.0));
}
