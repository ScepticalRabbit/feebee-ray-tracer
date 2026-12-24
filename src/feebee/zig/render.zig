// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Ported from C++ Feebee rtrender.h / rtrender.cpp / rtmain.cpp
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
const sobol = @import("sobol.zig");
const types = @import("types.zig");
const bvh = @import("bvh.zig");
const tinycurvebvh = @import("tinycurvebvh.zig");
const tinybvh = @import("tinybvh.zig");
const intersect = @import("intersect.zig");
const materials = @import("materials.zig");
const imageio = @import("imageio.zig");
const parachunkexec = @import("parachunkexec.zig");
const scalingpolicy = @import("scalingpolicy.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const max_ray_stack: usize = 128;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn validateSceneAndConfig(
    scene: *const types.SceneDescriptor,
    config: *const types.RenderConfig,
) !void {
    if (scene.meshes.len == 0 or scene.cameras.len == 0 or scene.frame_count == 0) {
        return error.InvalidScene;
    }
    if (!std.math.isFinite(scene.refractive_index) or scene.refractive_index <= 0.0) {
        return error.InvalidScene;
    }
    if (config.image_height == 0 or config.image_width == 0 or config.samples == 0) {
        return error.InvalidConfig;
    }
    if (config.min_samples == 0 or config.min_samples > config.samples) {
        return error.InvalidConfig;
    }
    if (!std.math.isFinite(config.adaptive_error_threshold) or
        config.adaptive_error_threshold < 0.0)
    {
        return error.InvalidConfig;
    }
    if (config.max_depth == 0) {
        return error.InvalidConfig;
    }

    for (scene.meshes) |mesh| {
        if (mesh.element_count == 0) {
            return error.InvalidMesh;
        }
        const nodes = mesh.element_type.nodesPerElem();
        const req_coords = scene.frame_count * mesh.element_count * nodes * 3;
        if (mesh.coordinates.len < req_coords or mesh.normals.len < req_coords) {
            return error.InvalidMesh;
        }
        if (mesh.priority < 0) {
            return error.InvalidMesh;
        }
        if (mesh.material == .refractive and
            (!std.math.isFinite(mesh.refractive_index) or mesh.refractive_index <= 0.0))
        {
            return error.InvalidMesh;
        }
        switch (mesh.surface_type) {
            .solid_color => {
                const req_cols = scene.frame_count * mesh.element_count * 3;
                if (mesh.colors.len < req_cols) {
                    return error.InvalidMesh;
                }
            },
            .texture => {
                const req_uvs = mesh.element_count * nodes * 2;
                const req_tex = mesh.texture.height * mesh.texture.width;
                if (mesh.texture.height == 0 or mesh.texture.width == 0 or
                    mesh.uvs.len < req_uvs or mesh.texture.data.len < req_tex)
                {
                    return error.InvalidMesh;
                }
            },
        }
    }
}

/// Render all frames and cameras into `out_pixels` (optional) and/or `file_output`.
/// `out_pixels`, if non-null, must have length
/// `frame_count * camera_count * image_height * image_width * (grayscale ? 1 : 3)`.
pub fn renderScene(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    scene: *const types.SceneDescriptor,
    config: *const types.RenderConfig,
    file_output: ?types.FileOutputConfig,
    out_pixels: ?[]F,
) !void {
    try validateSceneAndConfig(scene, config);
    if (out_pixels == null and file_output == null) {
        return error.InvalidOutput;
    }

    const channels: usize = if (config.grayscale) 1 else 3;
    const image_size = config.image_height * config.image_width * channels;
    const total_size = scene.frame_count * scene.cameras.len * image_size;
    if (out_pixels) |buf| {
        if (buf.len < total_size) {
            return error.OutputBufferTooSmall;
        }
    }

    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const scratch_img: ?[]F = if (out_pixels == null)
        try local_alloc.alloc(F, image_size)
    else
        null;

    const requested_workers = scalingpolicy.availableThreadBudget(config.parallel);
    var thread_pool: ?scalingpolicy.ManagedThreadPool = if (requested_workers > 1)
        scalingpolicy.ManagedThreadPool.init(outer_alloc, requested_workers)
    else
        null;
    defer if (thread_pool) |*pool| {
        pool.deinit();
    };
    var chunk_exec: ?parachunkexec.ParaChunkExecutor = if (thread_pool) |*pool|
        pool.executor()
    else
        null;

    for (0..scene.frame_count) |ff| {
        const exec_ptr: ?*parachunkexec.ParaChunkExecutor = if (chunk_exec) |*exec|
            exec
        else
            null;
        switch (config.bvh.backend) {
            .classic => {
                var tlas = try bvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    scene,
                    ff,
                    config.bvh,
                );
                defer tlas.deinit(outer_alloc);
                try renderFrameCameras(
                    io,
                    &chunk_exec,
                    scene,
                    &tlas,
                    config,
                    file_output,
                    out_pixels,
                    scratch_img,
                    image_size,
                    channels,
                    ff,
                );
            },
            .tinycurve => {
                var tlas = try tinycurvebvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    scene,
                    ff,
                    config.bvh,
                );
                defer tlas.deinit(outer_alloc);
                try renderFrameCameras(
                    io,
                    &chunk_exec,
                    scene,
                    &tlas,
                    config,
                    file_output,
                    out_pixels,
                    scratch_img,
                    image_size,
                    channels,
                    ff,
                );
            },
            .tinybvh => {
                var tlas = try tinybvh.buildAccelerationStructuresWithExecutor(
                    outer_alloc,
                    exec_ptr,
                    scene,
                    ff,
                    config.bvh,
                );
                defer tlas.deinit(outer_alloc);
                try renderFrameCameras(
                    io,
                    &chunk_exec,
                    scene,
                    &tlas,
                    config,
                    file_output,
                    out_pixels,
                    scratch_img,
                    image_size,
                    channels,
                    ff,
                );
            },
        }
    }
}

fn renderFrameCameras(
    io: std.Io,
    chunk_exec: *?parachunkexec.ParaChunkExecutor,
    scene: *const types.SceneDescriptor,
    tlas: anytype,
    config: *const types.RenderConfig,
    file_output: ?types.FileOutputConfig,
    out_pixels: ?[]F,
    scratch_img: ?[]F,
    image_size: usize,
    channels: usize,
    ff: usize,
) !void {
    for (scene.cameras, 0..) |camera, cc| {
        const img_slice: []F = if (out_pixels) |buf| blk: {
            const base = (ff * scene.cameras.len + cc) * image_size;
            break :blk buf[base .. base + image_size];
        } else scratch_img.?;

        if (chunk_exec.*) |*exec| {
            renderImage(
                exec,
                &camera,
                tlas,
                scene.refractive_index,
                config,
                img_slice,
            );
        } else {
            renderImageSingleThread(
                &camera,
                tlas,
                scene.refractive_index,
                config,
                img_slice,
            );
        }

        if (file_output) |fout| {
            var name_buf: [128]u8 = undefined;
            const base_name = try std.fmt.bufPrint(
                &name_buf,
                "rtimage_{d}_cam{d}",
                .{ ff, cc },
            );
            try imageio.saveFeebeeImage(
                io,
                fout.out_dir,
                base_name,
                img_slice,
                config.image_height,
                config.image_width,
                channels,
                fout.format,
                fout.bit_depth,
                fout.channel_count,
            );
        }
    }
}

pub fn renderImage(
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    camera: *const types.CameraDescriptor,
    scene_tlas: anytype,
    scene_ri: F,
    config: *const types.RenderConfig,
    out_image: []F,
) void {
    const TlasPtr = @TypeOf(scene_tlas);
    const height = config.image_height;
    if (chunk_exec.workers_num <= 1 or height <= 1) {
        renderRowRange(
            camera,
            scene_tlas,
            scene_ri,
            config,
            0,
            height,
            out_image,
        );
        return;
    }

    const RenderRowCtx = struct {
        camera: *const types.CameraDescriptor,
        scene_tlas: TlasPtr,
        scene_ri: F,
        config: *const types.RenderConfig,
        out_image: []F,
    };

    const RenderRowAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            row_start: usize,
            row_end: usize,
        ) void {
            _ = worker_idx;
            const ctx: *const RenderRowCtx = @ptrCast(@alignCast(ctx_ptr));
            renderRowRange(
                ctx.camera,
                ctx.scene_tlas,
                ctx.scene_ri,
                ctx.config,
                row_start,
                row_end,
                ctx.out_image,
            );
        }
    };

    var row_ctx = RenderRowCtx{
        .camera = camera,
        .scene_tlas = scene_tlas,
        .scene_ri = scene_ri,
        .config = config,
        .out_image = out_image,
    };

    const eff_workers = scalingpolicy.renderWorkers(
        @intCast(@min(chunk_exec.workers_num, std.math.maxInt(u16))),
        height,
    );
    const grain_size = scalingpolicy.scanlineGrainSize(height, eff_workers);
    parachunkexec.runDynRange(
        chunk_exec,
        @ptrCast(&row_ctx),
        RenderRowAdapter.run,
        height,
        grain_size,
    );
}

pub fn renderImageSingleThread(
    camera: *const types.CameraDescriptor,
    scene_tlas: anytype,
    scene_ri: F,
    config: *const types.RenderConfig,
    out_image: []F,
) void {
    renderRowRange(
        camera,
        scene_tlas,
        scene_ri,
        config,
        0,
        config.image_height,
        out_image,
    );
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

fn castPrimaryRay(
    primary_ray: ray_mod.Ray,
    scene_tlas: anytype,
    config: *const types.RenderConfig,
) Vec3F {
    var hit = types.HitRecord{};
    if (intersect.intersectTlas(
        primary_ray,
        scene_tlas,
        config.shading,
        config.texture_sampler,
        &hit,
    )) {
        return hit.face_color;
    }
    return config.background_color;
}

fn writePixelColor(
    pixel_color_in: Vec3F,
    pixel_idx: usize,
    grayscale: bool,
    out_image: []F,
) void {
    var pixel_color = pixel_color_in;
    for (0..3) |ch| {
        pixel_color.vec[ch] = std.math.clamp(
            pixel_color.vec[ch],
            @as(F, 0.0),
            @as(F, 1.0),
        );
    }
    if (grayscale) {
        const gray: F = 0.2126 * pixel_color.vec[0] +
            0.7152 * pixel_color.vec[1] +
            0.0722 * pixel_color.vec[2];
        out_image[pixel_idx] = gray;
    } else {
        const base = pixel_idx * 3;
        out_image[base + 0] = pixel_color.vec[0];
        out_image[base + 1] = pixel_color.vec[1];
        out_image[base + 2] = pixel_color.vec[2];
    }
}

fn renderRowRange(
    camera: *const types.CameraDescriptor,
    scene_tlas: anytype,
    scene_ri: F,
    config: *const types.RenderConfig,
    row_start: usize,
    row_end: usize,
    out_image: []F,
) void {
    switch (config.ray_mode) {
        inline else => |rm| switch (config.sample_mode) {
            inline else => |sm| renderRowRangeMode(
                rm,
                sm,
                camera,
                scene_tlas,
                scene_ri,
                config,
                row_start,
                row_end,
                out_image,
            ),
        },
    }
}

fn renderRowRangeMode(
    comptime ray_mode: types.RayMode,
    comptime sample_mode: types.SampleMode,
    camera: *const types.CameraDescriptor,
    scene_tlas: anytype,
    scene_ri: F,
    config: *const types.RenderConfig,
    row_start: usize,
    row_end: usize,
    out_image: []F,
) void {
    const width = config.image_width;
    const is_thin_lens = camera.isThinLens();
    var ray_stack: materials.RayStack = undefined;

    if (comptime sample_mode == .rect) {
        const sub_n: usize = @max(@as(usize, config.subpx_n), 1);
        const inv_sub: F = 1.0 / @as(F, @floatFromInt(sub_n));
        const inv_total: F = inv_sub * inv_sub;

        for (row_start..row_end) |jj| {
            const row_y: F = @as(F, @floatFromInt(jj)) - 0.5;
            const row_origin = camera.pixel_00_center.add(
                camera.pixel_spacing_y.mulScal(row_y),
            );
            for (0..width) |ii| {
                const col_x: F = @as(F, @floatFromInt(ii)) - 0.5;
                const px_origin = row_origin.add(
                    camera.pixel_spacing_x.mulScal(col_x),
                );
                var pixel_color = Vec3F.initZeros();
                const px_scramble = if (comptime ray_mode == .ray_trace)
                    sobol.pixelScramble(@intCast(ii), @intCast(jj))
                else
                    0;
                var sample_idx: u32 = 0;

                for (0..sub_n) |sy| {
                    const fy: F = (@as(F, @floatFromInt(sy)) + 0.5) * inv_sub;
                    const row_pt = px_origin.add(camera.pixel_spacing_y.mulScal(fy));
                    for (0..sub_n) |sx| {
                        const fx: F = (@as(F, @floatFromInt(sx)) + 0.5) * inv_sub;
                        const pixel_sample = row_pt.add(
                            camera.pixel_spacing_x.mulScal(fx),
                        );
                        const primary_ray = ray_mod.primaryRayPinhole(
                            camera.center,
                            pixel_sample,
                        );
                        const sample_color = if (comptime ray_mode == .ray_cast)
                            castPrimaryRay(primary_ray, scene_tlas, config)
                        else blk: {
                            const sampler = sobol.SobolSampler{
                                .index = sample_idx,
                                .scramble = px_scramble,
                            };
                            sample_idx += 1;
                            break :blk traceRayStack(
                                primary_ray,
                                scene_tlas,
                                scene_ri,
                                config,
                                sampler,
                                &ray_stack,
                            );
                        };
                        pixel_color = pixel_color.add(sample_color);
                    }
                }

                writePixelColor(
                    pixel_color.mulScal(inv_total),
                    jj * width + ii,
                    config.grayscale,
                    out_image,
                );
            }
        }
        return;
    }

    const samples = config.samples;
    const min_samples = std.math.clamp(config.min_samples, 1, samples);
    const use_adaptive = (config.adaptive_error_threshold > 0.0) and
        (min_samples < samples);

    for (row_start..row_end) |jj| {
        const row_y: F = @as(F, @floatFromInt(jj)) - 0.5;
        const row_origin = camera.pixel_00_center.add(
            camera.pixel_spacing_y.mulScal(row_y),
        );
        for (0..width) |ii| {
            const col_x: F = @as(F, @floatFromInt(ii)) - 0.5;
            const px_origin = row_origin.add(
                camera.pixel_spacing_x.mulScal(col_x),
            );
            var pixel_color = Vec3F.initZeros();
            const px_scramble = sobol.pixelScramble(@intCast(ii), @intCast(jj));
            var samples_taken: usize = 0;
            var lum_mean: F = 0.0;
            var lum_m2: F = 0.0;

            for (0..samples) |kk| {
                const sampler = sobol.SobolSampler{
                    .index = @intCast(kk),
                    .scramble = px_scramble,
                };
                const jitter = sampler.pixelJitter();
                const pixel_sample = px_origin
                    .add(camera.pixel_spacing_x.mulScal(jitter[0]))
                    .add(camera.pixel_spacing_y.mulScal(jitter[1]));

                const primary_ray = if (is_thin_lens)
                    ray_mod.primaryRayThinLens(
                        camera.center,
                        pixel_sample,
                        camera.defocus_disc_x,
                        camera.defocus_disc_y,
                        sampler,
                    )
                else
                    ray_mod.primaryRayPinhole(camera.center, pixel_sample);

                const sample_color = if (comptime ray_mode == .ray_cast)
                    castPrimaryRay(primary_ray, scene_tlas, config)
                else
                    traceRayStack(
                        primary_ray,
                        scene_tlas,
                        scene_ri,
                        config,
                        sampler,
                        &ray_stack,
                    );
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
                        if (std_err <= config.adaptive_error_threshold) {
                            break;
                        }
                    }
                }
            }

            const safe_samples: usize = @max(samples_taken, 1);
            const inv_samples: F = 1.0 / @as(F, @floatFromInt(safe_samples));
            writePixelColor(
                pixel_color.mulScal(inv_samples),
                jj * width + ii,
                config.grayscale,
                out_image,
            );
        }
    }
}

fn traceRayStack(
    primary_ray: ray_mod.Ray,
    scene_tlas: anytype,
    scene_ri: F,
    config: *const types.RenderConfig,
    sampler: sobol.SobolSampler,
    stack: *materials.RayStack,
) Vec3F {
    var hit: types.HitRecord = undefined;
    hit.t = std.math.inf(F);
    var hit_anything = intersect.intersectTlas(
        primary_ray,
        scene_tlas,
        config.shading,
        config.texture_sampler,
        &hit,
    );
    if (!hit_anything) {
        return config.background_color;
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
                config.shading,
                config.texture_sampler,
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
                materials.applyAbsorption(&current_state.accumulated_color, absorption, dist);
            }
        }

        if (!hit_anything) {
            total_color = total_color.add(
                ray_mod.vec3Hadamard(current_state.accumulated_color, config.background_color),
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
        if (hit.material == .refractive and hit.object_type == .solid and
            current_state.interior_count > 0)
        {
            const top_idx = materials.interiorHighestPriorityIdx(
                &current_state.interior_list,
                current_state.interior_count,
            );
            const top_priority: i32 = if (top_idx) |idx|
                current_state.interior_list[idx].priority
            else
                std.math.minInt(i32);

            if (hit.hit_blas_priority < top_priority) {
                _ = materials.interiorToggle(
                    &current_state.interior_list,
                    &current_state.interior_count,
                    hit.hit_blas_idx,
                    hit.hit_blas_priority,
                    hit.refractive_index,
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

        if (current_state.depth >= config.max_depth) {
            const fallback = hit.emission.add(config.background_color);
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
        if (current_state.depth > config.max_depth / 2) {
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
            .refractive => switch (hit.object_type) {
                .solid => materials.shadeRefractive(
                    .solid,
                    &current_state,
                    &hit,
                    scene_ri,
                    config.min_refractive_depth,
                    adaptive_offset,
                    stack,
                    &total_color,
                ),
                .shell => materials.shadeRefractive(
                    .shell,
                    &current_state,
                    &hit,
                    scene_ri,
                    config.min_refractive_depth,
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
