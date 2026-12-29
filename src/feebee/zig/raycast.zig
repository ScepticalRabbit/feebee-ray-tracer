// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Primary-ray casting kernel (`.ray_cast` camera mode): regular subpixel grid
//! integration, Luca lens distortion, and tiled PSF convolution.

const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const ray_mod = @import("ray.zig");
const raycommon = @import("raycommon.zig");
const types = @import("types.zig");
const accel = @import("accel.zig");
const intersect = @import("intersect.zig");

const CameraPrepared = luca.cameraprojops.CameraPrepared;

const psf_tile_px: usize = 32;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn renderCamera(
    outer_alloc: std.mem.Allocator,
    chunk_exec: ?*luca.parachunkexec.ParaChunkExecutor,
    render_format: luca.RenderFormat,
    opts: types.RayCastOpts,
    cam_prep: *const CameraPrepared,
    scene_tlas: *const accel.Tlas,
    frame_view: *lm.NDArray(F),
) !u64 {
    const width: usize = @intCast(cam_prep.pixels_num[0]);
    const height: usize = @intCast(cam_prep.pixels_num[1]);

    if (cam_prep.prep_psf.mode != .identity_fast) {
        try renderPSF(
            outer_alloc,
            chunk_exec,
            render_format,
            opts,
            cam_prep,
            scene_tlas,
            frame_view,
        );
    } else {
        const RowCtx = struct {
            render_format: luca.RenderFormat,
            opts: types.RayCastOpts,
            cam_prep: *const CameraPrepared,
            scene_tlas: *const accel.Tlas,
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
            .frame_view = frame_view,
        };
        raycommon.dispatchRowRanges(
            chunk_exec,
            height,
            @ptrCast(&row_ctx),
            RowAdapter.run,
        );
    }

    const sub: u64 = @intCast(opts.sub_sample);
    return @as(u64, @intCast(width)) * @as(u64, @intCast(height)) * sub * sub;
}

// --------------------------------------------------------------------------------------
// Private Ray-Cast Kernels
// --------------------------------------------------------------------------------------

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

fn renderRowRange(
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

            for (0..sub_n) |sub_y| {
                const obs_y = jj_f + (@as(F, @floatFromInt(sub_y)) + 0.5) * inv_sub;
                for (0..sub_n) |sub_x| {
                    const obs_x = ii_f + (@as(F, @floatFromInt(sub_x)) + 0.5) * inv_sub;
                    if (raycommon.makeObservedRay(cam_prep, obs_x, obs_y)) |prim_ray| {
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

fn renderPSF(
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
                const tile_x = tt % ctx.tiles_x;
                const tile_y = tt / ctx.tiles_x;
                renderOnePSFTile(
                    ctx.render_format,
                    ctx.opts,
                    ctx.cam_prep,
                    ctx.scene_tlas,
                    ctx.width,
                    ctx.height,
                    tile_x,
                    tile_y,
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
    tile_x: usize,
    tile_y: usize,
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

    const core_x0: usize = tile_x * psf_tile_px;
    const core_y0: usize = tile_y * psf_tile_px;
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
    for (0..scr_h_sub) |sub_y| {
        const obs_y = @as(F, @floatFromInt(scr_y0)) +
            (@as(F, @floatFromInt(sub_y)) + 0.5) * inv_sub;
        for (0..scr_w_sub) |sub_x| {
            const obs_x = @as(F, @floatFromInt(scr_x0)) +
                (@as(F, @floatFromInt(sub_x)) + 0.5) * inv_sub;
            if (raycommon.makeObservedRay(cam_prep, obs_x, obs_y)) |prim_ray| {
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
            const flat = sub_y * scr_w_sub + sub_x;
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
                const y_lo = core_off_sub -| rad_y;
                const y_hi = @min(scr_h_sub, core_off_sub + core_h_sub + rad_y);
                for (y_lo..y_hi) |sub_y| {
                    const row_base = sub_y * scr_w_sub;
                    for (0..core_w_sub) |core_x| {
                        const sx_center: isize = @intCast(core_off_sub + core_x);
                        var sum: F = 0.0;
                        for (0..psf.weights_x.len) |kk| {
                            const off = @as(isize, @intCast(kk)) -
                                @as(isize, @intCast(rad_x));
                            const sx_idx = sx_center + off;
                            const val: F = if (sx_idx < 0 or
                                sx_idx >= @as(isize, @intCast(scr_w_sub)))
                                opts.background_value
                            else
                                src[row_base + @as(usize, @intCast(sx_idx))];
                            sum += psf.weights_x[kk] * val;
                        }
                        tmp[sub_y * core_w_sub + core_x] = sum;
                    }
                }

                for (0..core_h) |py| {
                    const out_base = frame_view.subBase2(cc, core_y0 + py);
                    for (0..core_w) |px| {
                        var px_sum: F = 0.0;
                        for (0..sub_n) |ssy| {
                            const sy_center: isize = @intCast(
                                core_off_sub + py * sub_n + ssy,
                            );
                            for (0..sub_n) |ssx| {
                                const core_x = px * sub_n + ssx;
                                var vsum: F = 0.0;
                                for (0..psf.weights_y.len) |kk| {
                                    const off = @as(isize, @intCast(kk)) -
                                        @as(isize, @intCast(rad_y));
                                    const sy_idx = sy_center + off;
                                    const val: F = if (sy_idx < 0 or
                                        sy_idx >= @as(isize, @intCast(scr_h_sub)))
                                        opts.background_value
                                    else
                                        tmp[
                                            @as(usize, @intCast(sy_idx)) * core_w_sub +
                                                core_x
                                        ];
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
                            const sy_center: isize = @intCast(
                                core_off_sub + py * sub_n + ssy,
                            );
                            for (0..sub_n) |ssx| {
                                const sx_center: isize = @intCast(
                                    core_off_sub + px * sub_n + ssx,
                                );
                                var vsum: F = 0.0;
                                for (0..kh) |ky| {
                                    const sy_idx = sy_center + @as(isize, @intCast(ky)) -
                                        @as(isize, @intCast(rad_y));
                                    for (0..kw) |kx| {
                                        const sx_idx = sx_center +
                                            @as(isize, @intCast(kx)) -
                                            @as(isize, @intCast(rad_x));
                                        const val: F = if (sx_idx < 0 or sy_idx < 0 or
                                            sx_idx >= @as(isize, @intCast(scr_w_sub)) or
                                            sy_idx >= @as(isize, @intCast(scr_h_sub)))
                                            opts.background_value
                                        else
                                            src[
                                                @as(usize, @intCast(sy_idx)) * scr_w_sub +
                                                    @as(usize, @intCast(sx_idx))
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
