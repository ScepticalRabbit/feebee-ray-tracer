// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec3F = buildconfig.Vec3F;
const ray_mod = @import("ray.zig");
const types = @import("types.zig");
const sceneprep = @import("sceneprep.zig");
const accel = @import("accel.zig");
const intersect = @import("intersect.zig");
const materials = @import("materials.zig");
const scalingpolicy = @import("scalingpolicy.zig");

const CameraPrepared = luca.cameraprojops.CameraPrepared;
const Timestamp = std.Io.Clock.Timestamp;

// --------------------------------------------------------------------------------------
// Public Constants
// --------------------------------------------------------------------------------------

pub const max_ray_stack: usize = 128;
const psf_tile_px: usize = 32;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn calcAllFramesImageDims(
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
) ![5]usize {
    try sceneprep.validateInputs(cam_inps, meshes, config);
    const num_frames = sceneprep.countFrames(meshes, cam_inps);
    const max_ch = sceneprep.countMaxChannels(cam_inps);

    var stack_pixels: [64][2]u32 = undefined;
    if (cam_inps.len <= stack_pixels.len) {
        for (cam_inps, 0..) |cam, cc| {
            stack_pixels[cc] = cam.pixels_num;
        }
        return luca.imageops.calcImageBatchDims(
            stack_pixels[0..cam_inps.len],
            num_frames,
            max_ch,
        );
    }

    var max_cols: u32 = 0;
    var max_rows: u32 = 0;
    for (cam_inps) |cam| {
        max_cols = @max(max_cols, cam.pixels_num[0]);
        max_rows = @max(max_rows, cam.pixels_num[1]);
    }
    return .{
        cam_inps.len,
        num_frames,
        @as(usize, max_ch),
        @as(usize, max_rows),
        @as(usize, max_cols),
    };
}

pub fn render(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
) !?lm.NDArray(F) {
    return renderAdvanced(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        .{},
    );
}

pub fn renderInto(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    images_arr: *lm.NDArray(F),
) !void {
    try renderAdvancedInto(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        images_arr,
        .{},
    );
}

pub fn renderAdvanced(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    options: types.RenderAdvancedOptions,
) !?lm.NDArray(F) {
    const dims = try calcAllFramesImageDims(cam_inps, meshes, config);
    if (config.save_strategy == .disk) {
        try renderCore(
            outer_alloc,
            user_io,
            cam_inps,
            meshes,
            config,
            out_dir_path,
            null,
            dims,
            options,
        );
        return null;
    }

    var images_arr = try luca.imageops.initImageBatchArray(outer_alloc, dims);
    errdefer {
        outer_alloc.free(images_arr.slice);
        images_arr.deinit(outer_alloc);
    }

    try renderCore(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        &images_arr,
        dims,
        options,
    );
    return images_arr;
}

pub fn renderAdvancedInto(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    images_arr: *lm.NDArray(F),
    options: types.RenderAdvancedOptions,
) !void {
    const dims = try calcAllFramesImageDims(cam_inps, meshes, config);
    try luca.imageops.validateImageBatchArray(images_arr, dims);
    try renderCore(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        images_arr,
        dims,
        options,
    );
}

// --------------------------------------------------------------------------------------
// Core Render Orchestration
// --------------------------------------------------------------------------------------

fn elapsedNs(start: Timestamp, end: Timestamp) u64 {
    const dur = start.durationTo(end);
    const ns = dur.raw.nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

fn renderCore(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
    out_dir_path: ?[]const u8,
    images_arr_opt: ?*lm.NDArray(F),
    dims: [5]usize,
    options: types.RenderAdvancedOptions,
) !void {
    const total_start = Timestamp.now(user_io, .awake);
    const num_cams = dims[0];
    const num_frames = dims[1];
    const max_ch = dims[2];
    const max_rows = dims[3];
    const max_cols = dims[4];

    if (options.bench_capture) |caps| {
        if (caps.len < num_frames * num_cams) {
            return error.BenchCaptureTooSmall;
        }
    }

    const need_disk = config.save_strategy == .disk or config.save_strategy == .both;
    var out_dir_opt: ?std.Io.Dir = null;
    defer if (out_dir_opt) |*dir| {
        dir.close(user_io);
    };
    if (need_disk) {
        const dir_path = out_dir_path orelse return error.MissingOutputDirPath;
        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(user_io, dir_path);
        out_dir_opt = try cwd.openDir(user_io, dir_path, .{});
    }

    var static_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer static_arena.deinit();
    const static_alloc = static_arena.allocator();

    const active_roles = sceneprep.collectActiveRoles(cam_inps);
    const mf_channels = sceneprep.maxMultifieldChannels(cam_inps);
    const static_meshes = try static_alloc.alloc(sceneprep.MeshStatic, meshes.len);
    for (meshes, 0..) |*mesh_inp, mm| {
        static_meshes[mm] = try sceneprep.createMeshStaticFromInput(
            static_alloc,
            mesh_inp,
            active_roles,
            mf_channels,
        );
    }

    const prep_cameras = try static_alloc.alloc(CameraPrepared, num_cams);
    var built_cams: usize = 0;
    defer {
        for (0..built_cams) |cc| {
            prep_cameras[cc].deinit(outer_alloc);
        }
    }
    for (cam_inps, 0..) |cam_inp, cc| {
        prep_cameras[cc] = try CameraPrepared.init(outer_alloc, cam_inp.asLuca());
        built_cams += 1;
    }

    var scratch_frame_opt: ?lm.NDArray(F) = null;
    defer if (scratch_frame_opt) |*arr| {
        outer_alloc.free(arr.slice);
        arr.deinit(outer_alloc);
    };
    if (images_arr_opt == null) {
        scratch_frame_opt = try lm.NDArray(F).initFlat(
            outer_alloc,
            &.{ max_ch, max_rows, max_cols },
        );
    }

    const requested_workers = scalingpolicy.availableThreadBudget(config.parallel);
    var thread_pool: ?scalingpolicy.ManagedThreadPool = if (requested_workers > 1)
        scalingpolicy.ManagedThreadPool.init(outer_alloc, requested_workers)
    else
        null;
    defer if (thread_pool) |*pool| {
        pool.deinit();
    };
    var chunk_exec: ?luca.parachunkexec.ParaChunkExecutor = if (thread_pool) |*pool|
        pool.executor()
    else
        null;

    const prep_end = Timestamp.now(user_io, .awake);
    var e2e = types.EndToEndTimes{
        .scene_prep_ns = elapsedNs(total_start, prep_end),
    };

    var frame_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer frame_arena.deinit();

    for (0..num_frames) |ff| {
        _ = frame_arena.reset(.retain_capacity);
        const frame_alloc = frame_arena.allocator();

        const bvh_start = Timestamp.now(user_io, .awake);
        const exec_ptr: ?*luca.parachunkexec.ParaChunkExecutor = if (chunk_exec) |*exec|
            exec
        else
            null;
        var tlas = try accel.buildAccelerationStructuresWithExecutor(
            outer_alloc,
            frame_alloc,
            exec_ptr,
            static_meshes,
            ff,
        );
        defer tlas.deinit(outer_alloc);
        const bvh_end = Timestamp.now(user_io, .awake);
        const bvh_ns = elapsedNs(bvh_start, bvh_end);
        e2e.bvh_build_ns += bvh_ns;
        const bvh_nodes = tlas.totalNodes();

        for (cam_inps, 0..) |cam_inp, cc| {
            const cam_prep = &prep_cameras[cc];
            var frame_view = if (images_arr_opt) |batch|
                try luca.imageops.frameImageView(outer_alloc, batch, cc, ff)
            else
                scratch_frame_opt.?;
            defer if (images_arr_opt != null) {
                frame_view.deinit(outer_alloc);
            };

            const rend_start = Timestamp.now(user_io, .awake);
            const primary_rays = try renderCameraImage(
                outer_alloc,
                exec_ptr,
                &cam_inp,
                cam_prep,
                &tlas,
                config.ambient_refractive_index,
                &frame_view,
            );
            const rend_end = Timestamp.now(user_io, .awake);
            const rend_ns = elapsedNs(rend_start, rend_end);
            e2e.render_ns += rend_ns;

            var save_ns: u64 = 0;
            if (need_disk) {
                const save_start = Timestamp.now(user_io, .awake);
                const cam_ch = cam_inp.render_format.channels();
                const save_ch: usize = if (cam_inp.render_format == .rgb) 3 else 1;
                var save_view = try subImageView(
                    outer_alloc,
                    &frame_view,
                    @intCast(cam_ch),
                    @intCast(cam_inp.pixels_num[1]),
                    @intCast(cam_inp.pixels_num[0]),
                );
                defer save_view.deinit(outer_alloc);

                try luca.imageio.saveImages(
                    user_io,
                    out_dir_opt,
                    cc,
                    ff,
                    cam_ch,
                    &save_view,
                    save_ch,
                    cam_inp.output_files,
                    config.output_name_format,
                );
                const save_end = Timestamp.now(user_io, .awake);
                save_ns = elapsedNs(save_start, save_end);
                e2e.save_ns += save_ns;
            }

            if (options.bench_capture) |caps| {
                caps[ff * num_cams + cc] = .{
                    .bvh_build_ns = if (cc == 0) bvh_ns else 0,
                    .render_ns = rend_ns,
                    .save_ns = save_ns,
                    .primary_rays = primary_rays,
                    .bvh_nodes = bvh_nodes,
                };
            }
        }
    }

    const total_end = Timestamp.now(user_io, .awake);
    e2e.total_ns = elapsedNs(total_start, total_end);
    if (options.end_to_end_capture) |out_e2e| {
        out_e2e.* = e2e;
    }
}

fn subImageView(
    outer_alloc: std.mem.Allocator,
    frame_view: *const lm.NDArray(F),
    channels: usize,
    rows: usize,
    cols: usize,
) !lm.NDArray(F) {
    const view_dims = try outer_alloc.dupe(usize, &.{ channels, rows, cols });
    errdefer outer_alloc.free(view_dims);
    const view_strides = try outer_alloc.dupe(usize, frame_view.strides);
    return .{
        .slice = frame_view.slice,
        .dims = view_dims,
        .strides = view_strides,
    };
}

// --------------------------------------------------------------------------------------
// Per-Camera Rendering Dispatch
// --------------------------------------------------------------------------------------

pub fn renderCameraImage(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    cam_inp: *const types.CameraInput,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    frame_view: *lm.NDArray(F),
) !u64 {
    const width: usize = @intCast(cam_inp.pixels_num[0]);
    const height: usize = @intCast(cam_inp.pixels_num[1]);

    switch (cam_inp.mode) {
        .ray_cast => |opts| {
            if (cam_prep.prep_psf.mode != .identity_fast) {
                try renderRayCastPSF(
                    outer_alloc,
                    chunk_exec,
                    cam_inp.render_format,
                    opts,
                    cam_prep,
                    scene_tlas,
                    frame_view,
                );
            } else {
                renderRowsDispatch(
                    chunk_exec,
                    cam_inp,
                    cam_prep,
                    scene_tlas,
                    ambient_ri,
                    height,
                    frame_view,
                );
            }
            const sub: u64 = @intCast(opts.sub_sample);
            return @as(u64, @intCast(width)) * @as(u64, @intCast(height)) * sub * sub;
        },
        .ray_trace => |opts| {
            renderRowsDispatch(
                chunk_exec,
                cam_inp,
                cam_prep,
                scene_tlas,
                ambient_ri,
                height,
                frame_view,
            );
            return @as(u64, @intCast(width)) *
                @as(u64, @intCast(height)) *
                @as(u64, @intCast(opts.samples));
        },
    }
}

fn renderRowsDispatch(
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    cam_inp: *const types.CameraInput,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    height: usize,
    frame_view: *lm.NDArray(F),
) void {
    if (chunk_exec == null or chunk_exec.?.workers_num <= 1 or height <= 1) {
        renderRowRange(
            cam_inp,
            cam_prep,
            scene_tlas,
            ambient_ri,
            0,
            height,
            frame_view,
        );
        return;
    }

    const RowCtx = struct {
        cam_inp: *const types.CameraInput,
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
                ctx.cam_inp,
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
        .cam_inp = cam_inp,
        .cam_prep = cam_prep,
        .scene_tlas = scene_tlas,
        .ambient_ri = ambient_ri,
        .frame_view = frame_view,
    };
    const exec = chunk_exec.?;
    const eff_workers = scalingpolicy.renderWorkers(
        @intCast(@min(exec.workers_num, std.math.maxInt(u16))),
        height,
    );
    const grain_size = scalingpolicy.scanlineGrainSize(height, eff_workers);
    luca.parachunkexec.runDynRange(
        exec,
        @ptrCast(&row_ctx),
        RowAdapter.run,
        height,
        grain_size,
    );
}

fn renderRowRange(
    cam_inp: *const types.CameraInput,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    ambient_ri: F,
    row_start: usize,
    row_end: usize,
    frame_view: *lm.NDArray(F),
) void {
    switch (cam_inp.mode) {
        .ray_cast => |opts| renderRowRangeRayCast(
            cam_inp.render_format,
            opts,
            cam_prep,
            scene_tlas,
            row_start,
            row_end,
            frame_view,
        ),
        .ray_trace => |opts| renderRowRangeRayTrace(
            cam_inp.render_format,
            opts,
            cam_prep,
            scene_tlas,
            ambient_ri,
            row_start,
            row_end,
            frame_view,
        ),
    }
}

// --------------------------------------------------------------------------------------
// Ray-Cast Kernel (Direct & PSF Tile Resolve)
// --------------------------------------------------------------------------------------

inline fn makeObservedRay(
    cam_prep: *const CameraPrepared,
    obs_x_px: F,
    obs_y_px: F,
) ?ray_mod.Ray {
    const cam_ray = cam_prep.rayFromObservedRasterPoint(obs_x_px, obs_y_px) catch
        return null;
    return .{
        .origin = cam_ray.origin,
        .direction = cam_ray.dir,
    };
}

inline fn castPrimaryChannels(
    primary_ray: ray_mod.Ray,
    scene_tlas: *const accel.Tlas,
    render_format: luca.RenderFormat,
    bg_val: F,
    out_ch: []F,
) void {
    var hit = types.HitRecord{};
    if (intersect.intersectTlas(primary_ray, scene_tlas, render_format, &hit)) {
        for (0..out_ch.len) |cc| {
            out_ch[cc] = hit.channels[cc];
        }
    } else {
        for (0..out_ch.len) |cc| {
            out_ch[cc] = bg_val;
        }
    }
}

fn renderRowRangeRayCast(
    render_format: luca.RenderFormat,
    opts: types.RayCastOpts,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    row_start: usize,
    row_end: usize,
    frame_view: *lm.NDArray(F),
) void {
    const width: usize = @intCast(cam_prep.pixels_num[0]);
    const num_ch: usize = @intCast(render_format.channels());
    const sub_n: usize = @intCast(opts.sub_sample);
    const inv_sub: F = 1.0 / @as(F, @floatFromInt(sub_n));
    const inv_total: F = inv_sub * inv_sub;

    var acc: [luca.max_channels]F = undefined;
    var sample_vals: [luca.max_channels]F = undefined;

    for (row_start..row_end) |jj| {
        const jj_f: F = @floatFromInt(jj);
        for (0..width) |ii| {
            const ii_f: F = @floatFromInt(ii);
            for (0..num_ch) |cc| {
                acc[cc] = 0.0;
            }

            for (0..sub_n) |sy| {
                const obs_y = jj_f + (@as(F, @floatFromInt(sy)) + 0.5) * inv_sub;
                for (0..sub_n) |sx| {
                    const obs_x = ii_f + (@as(F, @floatFromInt(sx)) + 0.5) * inv_sub;
                    if (makeObservedRay(cam_prep, obs_x, obs_y)) |prim_ray| {
                        castPrimaryChannels(
                            prim_ray,
                            scene_tlas,
                            render_format,
                            opts.background_value,
                            sample_vals[0..num_ch],
                        );
                        for (0..num_ch) |cc| {
                            acc[cc] += sample_vals[cc];
                        }
                    } else {
                        for (0..num_ch) |cc| {
                            acc[cc] += opts.background_value;
                        }
                    }
                }
            }

            for (0..num_ch) |cc| {
                const base = frame_view.subBase2(cc, jj);
                frame_view.slice[base + ii] = acc[cc] * inv_total;
            }
        }
    }
}

fn renderRayCastPSF(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    render_format: luca.RenderFormat,
    opts: types.RayCastOpts,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    frame_view: *lm.NDArray(F),
) !void {
    const width: usize = @intCast(cam_prep.pixels_num[0]);
    const height: usize = @intCast(cam_prep.pixels_num[1]);
    const tiles_x = (width + psf_tile_px - 1) / psf_tile_px;
    const tiles_y = (height + psf_tile_px - 1) / psf_tile_px;
    const total_tiles = tiles_x * tiles_y;
    const num_ch: usize = @intCast(render_format.channels());
    const sub_n: usize = @intCast(opts.sub_sample);
    const halo_px: usize = @intCast(cam_prep.prep_psf.halo_px);
    const max_scratch_w = (psf_tile_px + 2 * halo_px) * sub_n;
    const max_scratch_h = (psf_tile_px + 2 * halo_px) * sub_n;
    const scratch_plane = max_scratch_w * max_scratch_h;
    const workers: usize = if (chunk_exec) |exec|
        @max(exec.workers_num, 1)
    else
        1;

    const worker_scratch = try outer_alloc.alloc(F, workers * num_ch * scratch_plane);
    defer outer_alloc.free(worker_scratch);
    const worker_tmp = try outer_alloc.alloc(F, workers * scratch_plane);
    defer outer_alloc.free(worker_tmp);

    const TileCtx = struct {
        render_format: luca.RenderFormat,
        opts: types.RayCastOpts,
        cam_prep: *const CameraPrepared,
        scene_tlas: *const accel.Tlas,
        frame_view: *lm.NDArray(F),
        width: usize,
        height: usize,
        tiles_x: usize,
        num_ch: usize,
        scratch_plane: usize,
        worker_scratch: []F,
        worker_tmp: []F,
    };
    const TileAdapter = struct {
        fn run(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            tile_start: usize,
            tile_end: usize,
        ) void {
            const ctx: *const TileCtx = @ptrCast(@alignCast(ctx_ptr));
            const w_s_base = worker_idx * ctx.num_ch * ctx.scratch_plane;
            const scratch = ctx.worker_scratch[w_s_base .. w_s_base + ctx.num_ch * ctx.scratch_plane];
            const w_t_base = worker_idx * ctx.scratch_plane;
            const tmp = ctx.worker_tmp[w_t_base .. w_t_base + ctx.scratch_plane];

            for (tile_start..tile_end) |tt| {
                const tx = tt % ctx.tiles_x;
                const ty = tt / ctx.tiles_x;
                renderOnePSFTile(
                    ctx.render_format,
                    ctx.opts,
                    ctx.cam_prep,
                    ctx.scene_tlas,
                    ctx.width,
                    ctx.height,
                    tx,
                    ty,
                    scratch,
                    tmp,
                    ctx.frame_view,
                );
            }
        }
    };

    var ctx = TileCtx{
        .render_format = render_format,
        .opts = opts,
        .cam_prep = cam_prep,
        .scene_tlas = scene_tlas,
        .frame_view = frame_view,
        .width = width,
        .height = height,
        .tiles_x = tiles_x,
        .num_ch = num_ch,
        .scratch_plane = scratch_plane,
        .worker_scratch = worker_scratch,
        .worker_tmp = worker_tmp,
    };

    if (chunk_exec != null and workers > 1 and total_tiles > 1) {
        luca.parachunkexec.runDynRange(
            chunk_exec.?,
            @ptrCast(&ctx),
            TileAdapter.run,
            total_tiles,
            1,
        );
    } else {
        TileAdapter.run(@ptrCast(&ctx), 0, 0, total_tiles);
    }
}

fn renderOnePSFTile(
    render_format: luca.RenderFormat,
    opts: types.RayCastOpts,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    width: usize,
    height: usize,
    tx: usize,
    ty: usize,
    scratch: []F,
    tmp: []F,
    frame_view: *lm.NDArray(F),
) void {
    const num_ch: usize = @intCast(render_format.channels());
    const sub_n: usize = @intCast(opts.sub_sample);
    const inv_sub: F = 1.0 / @as(F, @floatFromInt(sub_n));
    const inv_total: F = inv_sub * inv_sub;
    const psf = cam_prep.prep_psf;
    const halo_px: isize = @intCast(psf.halo_px);

    const core_x0: usize = tx * psf_tile_px;
    const core_y0: usize = ty * psf_tile_px;
    const core_x1: usize = @min(core_x0 + psf_tile_px, width);
    const core_y1: usize = @min(core_y0 + psf_tile_px, height);
    const core_w = core_x1 - core_x0;
    const core_h = core_y1 - core_y0;

    const scr_x0: isize = @as(isize, @intCast(core_x0)) - halo_px;
    const scr_y0: isize = @as(isize, @intCast(core_y0)) - halo_px;
    const scr_w_px: usize = core_w + 2 * @as(usize, @intCast(psf.halo_px));
    const scr_h_px: usize = core_h + 2 * @as(usize, @intCast(psf.halo_px));
    const scr_w_sub = scr_w_px * sub_n;
    const scr_h_sub = scr_h_px * sub_n;
    const plane_len = scr_w_sub * scr_h_sub;
    const core_off_sub = @as(usize, @intCast(psf.halo_px)) * sub_n;

    var sample_vals: [luca.max_channels]F = undefined;
    for (0..scr_h_sub) |sy| {
        const obs_y = @as(F, @floatFromInt(scr_y0)) +
            (@as(F, @floatFromInt(sy)) + 0.5) * inv_sub;
        for (0..scr_w_sub) |sx| {
            const obs_x = @as(F, @floatFromInt(scr_x0)) +
                (@as(F, @floatFromInt(sx)) + 0.5) * inv_sub;
            if (makeObservedRay(cam_prep, obs_x, obs_y)) |prim_ray| {
                castPrimaryChannels(
                    prim_ray,
                    scene_tlas,
                    render_format,
                    opts.background_value,
                    sample_vals[0..num_ch],
                );
            } else {
                for (0..num_ch) |cc| {
                    sample_vals[cc] = opts.background_value;
                }
            }
            const flat = sy * scr_w_sub + sx;
            for (0..num_ch) |cc| {
                scratch[cc * plane_len + flat] = sample_vals[cc];
            }
        }
    }

    const core_w_sub = core_w * sub_n;
    const core_h_sub = core_h * sub_n;
    const rad_x = psf.radius_x_subpx;
    const rad_y = psf.radius_y_subpx;

    for (0..num_ch) |cc| {
        const src = scratch[cc * plane_len .. (cc + 1) * plane_len];
        switch (psf.mode) {
            .separable => {
                // Horizontal pass into tmp for rows [core_off - rad_y .. core_off + core_h_sub + rad_y)
                const y_lo = core_off_sub -| rad_y;
                const y_hi = @min(scr_h_sub, core_off_sub + core_h_sub + rad_y);
                for (y_lo..y_hi) |sy| {
                    const row_base = sy * scr_w_sub;
                    for (0..core_w_sub) |cx| {
                        const sx_center: isize = @intCast(core_off_sub + cx);
                        var sum: F = 0.0;
                        for (0..psf.weights_x.len) |kk| {
                            const off = @as(isize, @intCast(kk)) - @as(isize, @intCast(rad_x));
                            const sx = sx_center + off;
                            const val: F = if (sx < 0 or sx >= @as(isize, @intCast(scr_w_sub)))
                                opts.background_value
                            else
                                src[row_base + @as(usize, @intCast(sx))];
                            sum += psf.weights_x[kk] * val;
                        }
                        tmp[sy * core_w_sub + cx] = sum;
                    }
                }

                // Vertical pass + box average into output pixels
                for (0..core_h) |py| {
                    const out_base = frame_view.subBase2(cc, core_y0 + py);
                    for (0..core_w) |px| {
                        var px_sum: F = 0.0;
                        for (0..sub_n) |ssy| {
                            const sy_center: isize = @intCast(core_off_sub + py * sub_n + ssy);
                            for (0..sub_n) |ssx| {
                                const cx = px * sub_n + ssx;
                                var vsum: F = 0.0;
                                for (0..psf.weights_y.len) |kk| {
                                    const off = @as(isize, @intCast(kk)) -
                                        @as(isize, @intCast(rad_y));
                                    const sy = sy_center + off;
                                    const val: F = if (sy < 0 or
                                        sy >= @as(isize, @intCast(scr_h_sub)))
                                        opts.background_value
                                    else
                                        tmp[@as(usize, @intCast(sy)) * core_w_sub + cx];
                                    vsum += psf.weights_y[kk] * val;
                                }
                                px_sum += vsum;
                            }
                        }
                        frame_view.slice[out_base + core_x0 + px] = px_sum * inv_total;
                    }
                }
            },
            .nonseparable => {
                const kw = 2 * rad_x + 1;
                const kh = 2 * rad_y + 1;
                for (0..core_h) |py| {
                    const out_base = frame_view.subBase2(cc, core_y0 + py);
                    for (0..core_w) |px| {
                        var px_sum: F = 0.0;
                        for (0..sub_n) |ssy| {
                            const sy_center: isize = @intCast(core_off_sub + py * sub_n + ssy);
                            for (0..sub_n) |ssx| {
                                const sx_center: isize = @intCast(
                                    core_off_sub + px * sub_n + ssx,
                                );
                                var vsum: F = 0.0;
                                for (0..kh) |ky| {
                                    const sy = sy_center + @as(isize, @intCast(ky)) -
                                        @as(isize, @intCast(rad_y));
                                    for (0..kw) |kx| {
                                        const sx = sx_center + @as(isize, @intCast(kx)) -
                                            @as(isize, @intCast(rad_x));
                                        const val: F = if (sx < 0 or sy < 0 or
                                            sx >= @as(isize, @intCast(scr_w_sub)) or
                                            sy >= @as(isize, @intCast(scr_h_sub)))
                                            opts.background_value
                                        else
                                            src[
                                                @as(usize, @intCast(sy)) * scr_w_sub +
                                                    @as(usize, @intCast(sx))
                                            ];
                                        vsum += psf.weights_2d[ky * kw + kx] * val;
                                    }
                                }
                                px_sum += vsum;
                            }
                        }
                        frame_view.slice[out_base + core_x0 + px] = px_sum * inv_total;
                    }
                }
            },
            .identity_fast => unreachable,
        }
    }
}

// --------------------------------------------------------------------------------------
// Ray-Trace Kernel (Sobol + PSF Ray Jitter + Distortion + Thin-Lens DOF)
// --------------------------------------------------------------------------------------

inline fn samplePSFOffsetPx(
    psf: luca.PointSpreadFunc,
    u_pair: [2]F,
) [2]F {
    switch (psf) {
        .pixel_box => |box| {
            const r = box.supp_rad_px;
            return .{
                (u_pair[0] - 0.5) * (2.0 * r),
                (u_pair[1] - 0.5) * (2.0 * r),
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
            const sx = gauss.sigma_x_px;
            const sy = gauss.sigma_y_px;
            if (sx <= 0.0 and sy <= 0.0) {
                return .{ 0.0, 0.0 };
            }
            const max_s = @max(sx, sy);
            const ratio = gauss.supp_rad_px / max_s;
            const max_cdf = 1.0 - @exp(-0.5 * ratio * ratio);
            const u_rad = std.math.clamp(
                u_pair[0] * max_cdf,
                @as(F, 0.0),
                @as(F, 1.0 - 1.0e-12),
            );
            const rad = @sqrt(-2.0 * @log(1.0 - u_rad));
            const theta = 2.0 * std.math.pi * u_pair[1];
            const lx = sx * rad * @cos(theta);
            const ly = sy * rad * @sin(theta);
            const ct = @cos(gauss.theta_rad);
            const st = @sin(gauss.theta_rad);
            return .{
                lx * ct - ly * st,
                lx * st + ly * ct,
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

fn renderRowRangeRayTrace(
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

                const sample_color = if (makeObservedRay(cam_prep, obs_x, obs_y)) |base_ray| blk: {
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
