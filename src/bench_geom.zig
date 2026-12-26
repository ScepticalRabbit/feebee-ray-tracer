// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const benchargs = @import("bench/benchargs.zig");
const common = @import("bench/benchcommon.zig");
const benchstats = @import("bench/benchstats.zig");

const F = feebee.F;

const DEFAULT_OUT_DIR = "out/bench_stats_geom";
const DEFAULT_IMAGE_OUT_DIR = "out/bench_images_geom";
const DEFAULT_DATA_DIR_SUFFIX = "geom";
const DEFAULT_PIXELS_NUM = [2]u32{ 1600, 1000 };
const DEFAULT_SUB_SAMPLE: u32 = 1;
const DEFAULT_FOCAL_LENG: F = @floatCast(50.0e-3);
const DEFAULT_PIXELS_SIZE = [2]F{
    @floatCast(5.3e-6),
    @floatCast(5.3e-6),
};
const DEFAULT_FOV_SCALE: F = 1.0;
const DEFAULT_TEX_GREY_PATH = "texture/speckle_mono.bmp";
const DEFAULT_TEX_RGB_PATH = "texture/speckle_rgb.bmp";
const DEFAULT_ROT = luca.Rotation.init(0, 0, 0);

const mesh_types = [_]feebee.MeshType{
    .tri3,
    .quad4,
    .tri6,
    .quad8,
    .quad9,
};

const shader_types = [_]common.ShaderType{
    .nodal_grey,
    .nodal_rgb,
    .tex8_grey,
    .tex8_rgb,
};

const tex_func_shader_types = [_]common.ShaderType{
    .func,
    .func_rgb,
};

const samp_cfgs = [_]feebee.TexSampConfig{
    .{ .sample = .linear, .mode = .direct },
    .{ .sample = .cubic_catmull_rom, .mode = .direct },
    .{ .sample = .cubic_catmull_rom, .mode = .lut_lerp },
    .{ .sample = .cubic_mitchell_netravali, .mode = .lut_lerp },
    .{ .sample = .lanczos3, .mode = .lut_lerp },
    .{ .sample = .cubic_bspline, .mode = .lut_lerp },
    .{ .sample = .quintic_bspline, .mode = .direct },
    .{ .sample = .quintic_bspline, .mode = .lut_lerp },
};

const tex_func_cases = [_]common.TexFuncCase{
    .{ .builtin = .constant, .coord_mode = .param },
    .{ .builtin = .constant, .coord_mode = .uv },
    .{ .builtin = .sinusoidal, .coord_mode = .param },
    .{ .builtin = .sinusoidal, .coord_mode = .uv },
};

pub fn main(init: std.process.Init) !void {
    const outer_alloc = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var default_bench_args = benchargs.defaultBenchArgs(
        DEFAULT_OUT_DIR,
        DEFAULT_IMAGE_OUT_DIR,
        DEFAULT_DATA_DIR_SUFFIX,
    );
    default_bench_args.pixels_num = DEFAULT_PIXELS_NUM;
    default_bench_args.sub_sample = DEFAULT_SUB_SAMPLE;

    const bench_args = try benchargs.parseArgsWithDefaults(
        args,
        default_bench_args,
    );

    const render_defaults = common.BenchRenderDefaults{
        .pixels_num = bench_args.pixels_num,
        .sub_sample = bench_args.sub_sample,
        .focal_leng = DEFAULT_FOCAL_LENG,
        .pixels_size = DEFAULT_PIXELS_SIZE,
        .fov_scale = DEFAULT_FOV_SCALE,
        .rot = DEFAULT_ROT,
        .distort = benchargs.resolveDistortModel(bench_args.distort),
        .subpixel_center_map = bench_args.subpixel_center_map,
        .ray_mode = bench_args.ray_mode,
        .samples_per_px = bench_args.samples_per_px,
        .bvh_backend = bench_args.bvh_backend,
        .aabb_strat = bench_args.aabb_strat,
        .bezier_subdivs = bench_args.bezier_subdivs,
    };

    const texture_grey = try luca.imageio.loadImage(
        u8,
        1,
        outer_alloc,
        io,
        DEFAULT_TEX_GREY_PATH,
        .bmp,
    );
    defer texture_grey.deinit(outer_alloc);

    const texture_rgb = try luca.imageio.loadImage(
        u8,
        3,
        outer_alloc,
        io,
        DEFAULT_TEX_RGB_PATH,
        .bmp,
    );
    defer texture_rgb.deinit(outer_alloc);

    var stats = try benchstats.BenchStatsCollector.init(
        outer_alloc,
        bench_args.runs,
    );
    defer stats.deinit(outer_alloc);

    std.debug.print(
        "Starting Feebee Geom Benchmark " ++
            "({d}x{d}, {d} runs, {d} threads, {s}, suffix={s})...\n",
        .{
            bench_args.pixels_num[0],
            bench_args.pixels_num[1],
            bench_args.runs,
            bench_args.total_threads,
            @tagName(bench_args.ray_mode),
            bench_args.data_suffix,
        },
    );

    try common.writeBenchmarkConfig(
        outer_alloc,
        io,
        "bench_geom.zig",
        args,
        bench_args,
        DEFAULT_FOV_SCALE,
    );

    const paper = bench_args.shader_subset == .paper;
    const render_config = benchargs.applyRenderConfig(bench_args);

    for (mesh_types) |mesh_type| {
        if (!benchargs.matchesMeshSubset(bench_args.mesh_subset, mesh_type)) {
            continue;
        }
        if (bench_args.smoke and mesh_type != .tri3) {
            continue;
        }

        for (shader_types) |shader_type| {
            if (bench_args.smoke and shader_type != .nodal_grey) {
                continue;
            }

            for (samp_cfgs) |samp_cfg_item| {
                if (paper and (shader_type != .nodal_grey or
                    samp_cfg_item.sample != .linear))
                {
                    continue;
                }
                if (bench_args.smoke and samp_cfg_item.sample != .linear) {
                    continue;
                }
                if (bench_args.sample) |req_samp| {
                    if (samp_cfg_item.sample != req_samp) {
                        continue;
                    }
                }
                if (bench_args.sample_mode) |req_mode| {
                    if (samp_cfg_item.mode != req_mode) {
                        continue;
                    }
                }
                if (!common.shouldRun(shader_type, samp_cfg_item)) {
                    continue;
                }

                var data_dir_buf: [256]u8 = undefined;
                const data_dir = try std.fmt.bufPrint(
                    &data_dir_buf,
                    "{s}/{s}_{s}",
                    .{
                        bench_args.data_dir,
                        @tagName(mesh_type),
                        bench_args.data_suffix,
                    },
                );

                const samp_cfg = if (shader_type == .tex8_grey or
                    shader_type == .tex8_rgb)
                    samp_cfg_item
                else
                    null;

                try runSingleCase(
                    outer_alloc,
                    io,
                    mesh_type,
                    shader_type,
                    samp_cfg,
                    null,
                    data_dir,
                    bench_args,
                    render_defaults,
                    render_config,
                    texture_grey,
                    texture_rgb,
                    &stats,
                );
            }
        }

        if (bench_args.smoke or paper) {
            continue;
        }

        for (tex_func_shader_types) |shader_type| {
            for (tex_func_cases) |tex_func_case| {
                var data_dir_buf: [256]u8 = undefined;
                const data_dir = try std.fmt.bufPrint(
                    &data_dir_buf,
                    "{s}/{s}_{s}",
                    .{
                        bench_args.data_dir,
                        @tagName(mesh_type),
                        bench_args.data_suffix,
                    },
                );

                try runSingleCase(
                    outer_alloc,
                    io,
                    mesh_type,
                    shader_type,
                    null,
                    tex_func_case,
                    data_dir,
                    bench_args,
                    render_defaults,
                    render_config,
                    texture_grey,
                    texture_rgb,
                    &stats,
                );
            }
        }
    }

    try stats.writeRunCSVs(outer_alloc, io, bench_args.out_dir);
    try common.writeBenchmarkReport(
        outer_alloc,
        io,
        bench_args.out_dir,
        stats.stats_list.items,
    );
}

fn runSingleCase(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    mesh_type: feebee.MeshType,
    shader_type: common.ShaderType,
    samp_cfg: ?feebee.TexSampConfig,
    tex_func_case: ?common.TexFuncCase,
    data_dir: []const u8,
    bench_args: benchargs.BenchArgs,
    render_defaults: common.BenchRenderDefaults,
    render_config: feebee.RenderConfig,
    texture_grey: feebee.TexDataFix(u8, 1),
    texture_rgb: feebee.TexDataFix(u8, 3),
    stats: *benchstats.BenchStatsCollector,
) !void {
    const case_name = try common.calcCaseName(
        outer_alloc,
        mesh_type,
        shader_type,
        samp_cfg,
        tex_func_case,
        DEFAULT_FOV_SCALE,
    );
    defer outer_alloc.free(case_name);

    var case_samples = try benchstats.CaseSamples.init(
        outer_alloc,
        bench_args.runs,
    );
    defer case_samples.deinit(outer_alloc);

    const run_out_dir_base = if (bench_args.save_strategy == .disk or
        bench_args.save_strategy == .both)
        bench_args.out_dir
    else
        "";

    for (0..bench_args.runs) |rr| {
        const res = try common.runBenchmarkWithImageOut(
            u8,
            outer_alloc,
            io,
            mesh_type,
            shader_type,
            samp_cfg,
            tex_func_case,
            data_dir,
            render_defaults,
            texture_grey,
            texture_rgb,
            render_config,
            run_out_dir_base,
            bench_args.image_out_dir,
        );

        try stats.appendRunResult(
            outer_alloc,
            rr,
            case_name,
            mesh_type,
            shader_type,
            samp_cfg,
            tex_func_case,
            res,
        );
        try stats.writeRunCSV(outer_alloc, io, bench_args.out_dir, rr);
        case_samples.record(rr, res);
    }

    try stats.appendCaseStats(
        outer_alloc,
        case_name,
        mesh_type,
        shader_type,
        samp_cfg,
        tex_func_case,
        &case_samples,
    );

    const last_stats = stats.stats_list.items[stats.stats_list.items.len - 1];
    std.debug.print(
        "Case: {s:<48} | Render {d:>8.2} MPx/s | E2E {d:>8.2} MPx/s\n",
        .{
            case_name,
            last_stats.render_tp.median,
            last_stats.e2e_tp.median,
        },
    );
}
