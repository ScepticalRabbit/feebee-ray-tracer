// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Path-tracing kernel (`.ray_trace` camera mode): Sobol quasi-Monte Carlo pixel
//! sampling, stochastic PSF ray jitter, Luca lens distortion, thin-lens DOF, adaptive
//! sampling, and multi-bounce material/refraction transport.

const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec3F = buildconfig.Vec3F;
const ray_mod = @import("ray.zig");
const raycommon = @import("raycommon.zig");
const types = @import("types.zig");
const accel = @import("accel.zig");
const intersect = @import("intersect.zig");
const materials = @import("materials.zig");

const CameraPrepared = luca.cameraprojops.CameraPrepared;

pub const max_ray_stack: usize = 128;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn renderCamera(
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    render_format: luca.RenderFormat,
    opts: types.RayTraceOpts,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    frame_view: *lm.NDArray(F),
) u64 {
    const width: usize = @intCast(cam_prep.pixels_num[0]);
    const height: usize = @intCast(cam_prep.pixels_num[1]);

    const RowCtx = struct {
        render_format: luca.RenderFormat,
        opts: types.RayTraceOpts,
        cam_prep: *const CameraPrepared,
        scene_tlas: *const accel.Tlas,
        ambient_ri: F,
        frame_view: *lm.NDArray(F),
    };
    const RowAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            row_start: usize,
            row_end: usize,
        ) void {
            _ = worker_idx;
            const ctx: *const RowCtx = @ptrCast(@alignCast(ctx_ptr));
            renderRowRange(
                ctx.render_format,
                ctx.opts,
                ctx.cam_prep,
                ctx.scene_tlas,
                ctx.ambient_ri,
                row_start,
                row_end,
                ctx.frame_view,
            );
        }
    };

    var row_ctx = RowCtx{
        .render_format = render_format,
        .opts = opts,
        .cam_prep = cam_prep,
        .scene_tlas = scene_tlas,
        .ambient_ri = ambient_ri,
        .frame_view = frame_view,
    };
    raycommon.dispatchRowRanges(
        chunk_exec,
        height,
        @ptrCast(&row_ctx),
        RowAdapter.run,
    );

    return @as(u64, @intCast(width)) *
        @as(u64, @intCast(height)) *
        @as(u64, @intCast(opts.samples));
}

// --------------------------------------------------------------------------------------
// Private Ray-Trace Kernels
// --------------------------------------------------------------------------------------

inline fn samplePSFOffsetPx(
    psf: luca.PointSpreadFunc,
    u_pair: [2]F,
) [2]F {
    switch (psf) {
        .pixel_box => |box| {
            const rad = box.supp_rad_px;
            return .{
                (u_pair[0] - 0.5) * (2.0 * rad),
                (u_pair[1] - 0.5) * (2.0 * rad),
            };
        },
        .gaussian => |gauss| {
            const sigma = gauss.sigma_px;
            if (sigma <= 0.0) {
                return .{ 0.0, 0.0 };
            }
            const ratio = gauss.supp_rad_px / sigma;
            const max_cdf = 1.0 - @exp(-0.5 * ratio * ratio);
            const u_rad = std.math.clamp(
                u_pair[0] * max_cdf,
                @as(F, 0.0),
                @as(F, 1.0 - 1.0e-12),
            );
            const rad = sigma * @sqrt(-2.0 * @log(1.0 - u_rad));
            const theta = 2.0 * std.math.pi * u_pair[1];
            return .{ rad * @cos(theta), rad * @sin(theta) };
        },
        .anisotropic_gaussian => |gauss| {
            const sigma_x = gauss.sigma_x_px;
            const sigma_y = gauss.sigma_y_px;
            if (sigma_x <= 0.0 and sigma_y <= 0.0) {
                return .{ 0.0, 0.0 };
            }
            const max_s = @max(sigma_x, sigma_y);
            const ratio = gauss.supp_rad_px / max_s;
            const max_cdf = 1.0 - @exp(-0.5 * ratio * ratio);
            const u_rad = std.math.clamp(
                u_pair[0] * max_cdf,
                @as(F, 0.0),
                @as(F, 1.0 - 1.0e-12),
            );
            const rad = @sqrt(-2.0 * @log(1.0 - u_rad));
            const theta = 2.0 * std.math.pi * u_pair[1];
            const local_x = sigma_x * rad * @cos(theta);
            const local_y = sigma_y * rad * @sin(theta);
            const cos_t = @cos(gauss.theta_rad);
            const sin_t = @sin(gauss.theta_rad);
            return .{
                local_x * cos_t - local_y * sin_t,
                local_x * sin_t + local_y * cos_t,
            };
        },
    }
}

inline fn applyThinLens(
    base_ray: ray_mod.Ray,
    cam_prep: *const CameraPrepared,
    lens: types.ThinLensOpts,
    sampler: luca.SobolSampler,
) ray_mod.Ray {
    if (lens.aperture_radius <= 0.0) {
        return base_ray;
    }
    const rot = cam_prep.rot_world.matrix;
    const cam_right = lm.initVec3(F, rot.get(0, 0), rot.get(1, 0), rot.get(2, 0));
    const cam_up = lm.initVec3(F, rot.get(0, 1), rot.get(1, 1), rot.get(2, 1));
    const cam_fwd = lm.initVec3(F, -rot.get(0, 2), -rot.get(1, 2), -rot.get(2, 2));

    const cos_axis = @max(ray_mod.vec3Dot(base_ray.direction, cam_fwd), @as(F, 1.0e-9));
    const focus_pt = ray_mod.rayAtT(lens.focus_dist / cos_axis, base_ray);

    const lens_uv = sampler.lensSample();
    const disk = ray_mod.concentricDiskSample(
        2.0 * lens_uv[0] - 1.0,
        2.0 * lens_uv[1] - 1.0,
    );
    const offset = cam_right.mulScal(disk[0] * lens.aperture_radius).add(
        cam_up.mulScal(disk[1] * lens.aperture_radius),
    );
    const new_origin = base_ray.origin.add(offset);
    return .{
        .origin = new_origin,
        .direction = ray_mod.vec3StableNormalized(focus_pt.sub(new_origin)),
    };
}

fn renderRowRange(
    render_format: luca.RenderFormat,
    opts: types.RayTraceOpts,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    row_start: usize,
    row_end: usize,
    frame_view: *lm.NDArray(F),
) void {
    const width: usize = @intCast(cam_prep.pixels_num[0]);
    const is_rgb = render_format == .rgb;
    const samples = opts.samples;
    const min_samples = std.math.clamp(opts.min_samples, 1, samples);
    const use_adaptive = (opts.adaptive_error_threshold > 0.0) and
        (min_samples < samples);

    var ray_stack: materials.RayStack = undefined;

    for (row_start..row_end) |jj| {
        const jj_center: F = @as(F, @floatFromInt(jj)) + 0.5;
        for (0..width) |ii| {
            const ii_center: F = @as(F, @floatFromInt(ii)) + 0.5;
            var pixel_color = Vec3F.initZeros();
            const px_scramble = luca.sobol.pixelScramble(@intCast(ii), @intCast(jj));
            var samples_taken: usize = 0;
            var lum_mean: F = 0.0;
            var lum_m2: F = 0.0;

            for (0..samples) |kk| {
                const sampler = luca.SobolSampler{
                    .index = @intCast(kk),
                    .scramble = px_scramble,
                };
                const jitter = samplePSFOffsetPx(cam_prep.psf, sampler.pixelJitter());
                const obs_x = ii_center + jitter[0];
                const obs_y = jj_center + jitter[1];

                const sample_color = if (raycommon.makeObservedRay(
                    cam_prep,
                    obs_x,
                    obs_y,
                )) |base_ray| blk: {
                    const primary_ray = if (opts.thin_lens) |lens|
                        applyThinLens(base_ray, cam_prep, lens, sampler)
                    else
                        base_ray;
                    break :blk traceRayStack(
                        primary_ray,
                        scene_tlas,
                        ambient_ri,
                        render_format,
                        opts,
                        sampler,
                        &ray_stack,
                    );
                } else opts.background_color;

                pixel_color = pixel_color.add(sample_color);
                samples_taken += 1;

                if (use_adaptive) {
                    const lum: F = 0.2126 * sample_color.vec[0] +
                        0.7152 * sample_color.vec[1] +
                        0.0722 * sample_color.vec[2];
                    const count_f: F = @floatFromInt(samples_taken);
                    const delta = lum - lum_mean;
                    lum_mean += delta / count_f;
                    const delta2 = lum - lum_mean;
                    lum_m2 += delta * delta2;

                    if (samples_taken >= min_samples and samples_taken > 1) {
                        const denom_f: F = @floatFromInt(samples_taken - 1);
                        const variance = lum_m2 / denom_f;
                        const std_err = @sqrt(variance / count_f);
                        if (std_err <= opts.adaptive_error_threshold) {
                            break;
                        }
                    }
                }
            }

            const safe_samples: usize = @max(samples_taken, 1);
            const inv_samples: F = 1.0 / @as(F, @floatFromInt(safe_samples));
            const final_col = pixel_color.mulScal(inv_samples);

            if (is_rgb) {
                inline for (0..3) |cc| {
                    const base = frame_view.subBase2(cc, jj);
                    frame_view.slice[base + ii] = final_col.vec[cc];
                }
            } else {
                const base = frame_view.subBase2(0, jj);
                frame_view.slice[base + ii] = final_col.vec[0];
            }
        }
    }
}

fn traceRayStack(
    primary_ray: ray_mod.Ray,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    render_format: luca.RenderFormat,
    opts: types.RayTraceOpts,
    sampler: luca.SobolSampler,
    stack: *materials.RayStack,
) Vec3F {
    var hit: types.HitRecord = undefined;
    hit.t = std.math.inf(F);
    var hit_anything = intersect.intersectTlas(
        primary_ray,
        scene_tlas,
        render_format,
        &hit,
    );
    if (!hit_anything) {
        return opts.background_color;
    }
    if (hit.material == .unlit) {
        return hit.face_color;
    }

    stack.len = 0;
    var current_state = types.RayState{
        .ray = primary_ray,
        .sampler = sampler,
    };
    var total_color = Vec3F.initZeros();
    var have_hit = true;

    while (true) {
        if (!have_hit) {
            hit.t = std.math.inf(F);
            hit_anything = intersect.intersectTlas(
                current_state.ray,
                scene_tlas,
                render_format,
                &hit,
            );
        }
        have_hit = false;

        if (current_state.interior_count > 0) {
            const absorption = materials.interiorTopAbsorption(
                &current_state.interior_list,
                current_state.interior_count,
            );
            if (absorption.vec[0] > 0.0 or
                absorption.vec[1] > 0.0 or
                absorption.vec[2] > 0.0)
            {
                const dist: F = if (hit_anything) hit.t else 1.0e30;
                materials.applyAbsorption(
                    &current_state.accumulated_color,
                    absorption,
                    dist,
                );
            }
        }

        if (!hit_anything) {
            total_color = total_color.add(
                ray_mod.vec3Hadamard(
                    current_state.accumulated_color,
                    opts.background_color,
                ),
            );
            if (stack.len == 0) {
                return total_color;
            }
            current_state = stack.pop();
            continue;
        }

        const abs_max_pt = @max(
            @as(F, 1.0),
            @max(
                @abs(hit.point_intersection.vec[0]),
                @max(
                    @abs(hit.point_intersection.vec[1]),
                    @abs(hit.point_intersection.vec[2]),
                ),
            ),
        );
        const adaptive_offset = buildconfig.tol.eps *
            buildconfig.tol.ray_offset_mag * abs_max_pt;

        // Schmidt nested dielectrics false-hit check (SOLID refractive only).
        if (hit.material == .refractive and
            hit.material.refractive.object_type == .solid and
            current_state.interior_count > 0)
        {
            const refr_opts = hit.material.refractive;
            const top_idx = materials.interiorHighestPriorityIdx(
                &current_state.interior_list,
                current_state.interior_count,
            );
            const top_priority: i32 = if (top_idx) |idx|
                current_state.interior_list[idx].priority
            else
                std.math.minInt(i32);

            if (refr_opts.priority < top_priority) {
                _ = materials.interiorToggle(
                    &current_state.interior_list,
                    &current_state.interior_count,
                    hit.hit_blas_idx,
                    refr_opts.priority,
                    refr_opts.refractive_index,
                    hit.face_color,
                );
                const pt_norm = ray_mod.vec3Norm(hit.point_intersection);
                current_state.ray.origin = hit.point_intersection.add(
                    current_state.ray.direction.mulScal(adaptive_offset),
                );
                current_state.ray.t_min = buildconfig.tol.spawned_t_min_base *
                    @max(@as(F, 1.0), pt_norm);
                current_state.ray.t_max = std.math.inf(F);
                continue;
            }
        }

        if (current_state.depth >= opts.max_depth) {
            const fallback = hit.emission.add(opts.background_color);
            total_color = total_color.add(
                ray_mod.vec3Hadamard(current_state.accumulated_color, fallback),
            );
            if (stack.len == 0) {
                return total_color;
            }
            current_state = stack.pop();
            continue;
        }

        const albedo = hit.face_color;
        if (current_state.depth > opts.max_depth / 2) {
            const max_coeff: F = if (hit.material == .refractive)
                1.0
            else
                @max(albedo.vec[0], @max(albedo.vec[1], albedo.vec[2]));
            const surv_prob = std.math.clamp(max_coeff, @as(F, 0.1), @as(F, 0.95));
            if (current_state.sampler.bounceDecision(current_state.depth) > surv_prob) {
                total_color = total_color.add(
                    ray_mod.vec3Hadamard(current_state.accumulated_color, hit.emission),
                );
                if (stack.len == 0) {
                    return total_color;
                }
                current_state = stack.pop();
                continue;
            }
        }

        switch (hit.material) {
            .unlit => {
                materials.shadeUnlit(&current_state, &hit, &total_color);
            },
            .diffuse => {
                materials.shadeDiffuse(
                    albedo,
                    adaptive_offset,
                    &hit,
                    &current_state,
                    &total_color,
                );
                continue;
            },
            .specular => {
                materials.shadeSpecular(
                    albedo,
                    adaptive_offset,
                    &hit,
                    &current_state,
                    &total_color,
                );
                continue;
            },
            .refractive => |refr_opts| switch (refr_opts.object_type) {
                .solid => materials.shadeRefractive(
                    .solid,
                    &current_state,
                    &hit,
                    ambient_ri,
                    opts.min_refractive_depth,
                    adaptive_offset,
                    stack,
                    &total_color,
                ),
                .shell => materials.shadeRefractive(
                    .shell,
                    &current_state,
                    &hit,
                    ambient_ri,
                    opts.min_refractive_depth,
                    adaptive_offset,
                    stack,
                    &total_color,
                ),
            },
        }

        if (stack.len == 0) {
            return total_color;
        }
        current_state = stack.pop();
    }
}
