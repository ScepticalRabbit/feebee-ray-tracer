// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");

pub const DistortMode = enum {
    none,
    mild_barrel,
    brown,
    brownext,
};

pub const TextureStorage = enum {
    u8,
    u16,
};

pub const ShaderSubset = enum {
    paper,
    all,
    texture,
};

pub const MeshSubset = enum {
    all,
    tri3,
    quad4,
    tri6,
    quad8,
    quad9,
};

pub const RayMode = enum {
    ray_cast,
    ray_trace,
};

pub const BvhBackend = enum {
    auto,
    classic,
    tinycurve,
    tinybvh,
};

pub const BenchArgs = struct {
    smoke: bool = false,
    data_dir: []const u8 = "data/bench",
    data_suffix: []const u8 = "fullraster",
    out_dir: []const u8,
    image_out_dir: []const u8,
    total_threads: u16 = 1,
    subpixel_center_map: feebee.SubPixelCenterMap = .per_tile,
    save_strategy: feebee.SaveStrategy = .memory,
    sample: ?feebee.TexSamp = null,
    sample_mode: ?feebee.TexSampMode = null,
    texture_storage: TextureStorage = .u8,
    shader_subset: ShaderSubset = .all,
    mesh_subset: MeshSubset = .all,
    pixels_num: [2]u32 = .{ 1600, 1000 },
    sub_sample: u32 = 1,
    runs: usize = 5,
    distort: DistortMode = .none,
    ray_mode: RayMode = .ray_cast,
    samples_per_px: usize = 1,
    bvh_backend: BvhBackend = .auto,
    aabb_strat: feebee.HighOrdAabbStrat = .expand,
    bezier_subdivs: u8 = 1,
};

pub fn defaultBenchArgs(
    default_out_dir: []const u8,
    default_image_out_dir: []const u8,
    default_data_suffix: []const u8,
) BenchArgs {
    return .{
        .out_dir = default_out_dir,
        .image_out_dir = default_image_out_dir,
        .data_suffix = default_data_suffix,
    };
}

pub fn parseArgsWithDefaults(
    args: anytype,
    defaults: BenchArgs,
) !BenchArgs {
    var bench_args = defaults;
    var skip_next = false;
    var positional_arg_count: usize = 0;

    for (args[1..], 1..) |raw_arg, ii| {
        if (skip_next) {
            skip_next = false;
            continue;
        }

        const arg = argToSlice(raw_arg);
        if (std.mem.startsWith(u8, arg, "--")) {
            if (ii + 1 >= args.len) {
                return error.MissingArgumentValue;
            }

            const value = argToSlice(args[ii + 1]);
            skip_next = true;

            if (std.mem.eql(u8, arg, "--data-dir")) {
                bench_args.data_dir = value;
            } else if (std.mem.eql(u8, arg, "--data-suffix")) {
                bench_args.data_suffix = value;
            } else if (std.mem.eql(u8, arg, "--total-threads")) {
                bench_args.total_threads = try parseInt(u16, value);
            } else if (std.mem.eql(u8, arg, "--subpixel-center-map")) {
                bench_args.subpixel_center_map =
                    try parseEnum(feebee.SubPixelCenterMap, value);
            } else if (std.mem.eql(u8, arg, "--save-strategy")) {
                bench_args.save_strategy =
                    try parseEnum(feebee.SaveStrategy, value);
            } else if (std.mem.eql(u8, arg, "--image-out-dir")) {
                bench_args.image_out_dir = value;
            } else if (std.mem.eql(u8, arg, "--sample")) {
                bench_args.sample = try parseEnum(feebee.TexSamp, value);
            } else if (std.mem.eql(u8, arg, "--sample-mode")) {
                bench_args.sample_mode =
                    try parseEnum(feebee.TexSampMode, value);
            } else if (std.mem.eql(u8, arg, "--texture-storage")) {
                bench_args.texture_storage =
                    try parseEnum(TextureStorage, value);
            } else if (std.mem.eql(u8, arg, "--shader-subset")) {
                bench_args.shader_subset =
                    try parseEnum(ShaderSubset, value);
            } else if (std.mem.eql(u8, arg, "--mesh-subset")) {
                bench_args.mesh_subset = try parseEnum(MeshSubset, value);
            } else if (std.mem.eql(u8, arg, "--out-dir")) {
                bench_args.out_dir = value;
            } else if (std.mem.eql(u8, arg, "--pixels-x")) {
                bench_args.pixels_num[0] = try parseInt(u32, value);
            } else if (std.mem.eql(u8, arg, "--pixels-y")) {
                bench_args.pixels_num[1] = try parseInt(u32, value);
            } else if (std.mem.eql(u8, arg, "--sub-sample")) {
                bench_args.sub_sample = try parseInt(u32, value);
            } else if (std.mem.eql(u8, arg, "--smoke")) {
                bench_args.smoke = try parseBool(value);
            } else if (std.mem.eql(u8, arg, "--runs")) {
                bench_args.runs = try parseInt(usize, value);
            } else if (std.mem.eql(u8, arg, "--distort")) {
                bench_args.distort = try parseEnum(DistortMode, value);
            } else if (std.mem.eql(u8, arg, "--ray-mode")) {
                bench_args.ray_mode = try parseEnum(RayMode, value);
            } else if (std.mem.eql(u8, arg, "--spp")) {
                bench_args.samples_per_px = try parseInt(usize, value);
            } else if (std.mem.eql(u8, arg, "--bvh-backend")) {
                bench_args.bvh_backend = try parseEnum(BvhBackend, value);
            } else if (std.mem.eql(u8, arg, "--aabb-strat")) {
                bench_args.aabb_strat =
                    try parseEnum(feebee.HighOrdAabbStrat, value);
            } else if (std.mem.eql(u8, arg, "--bezier-subdivs")) {
                bench_args.bezier_subdivs = try parseInt(u8, value);
            } else {
                return error.UnknownArgument;
            }
        } else {
            if (positional_arg_count != 0) {
                return error.UnknownArgument;
            }
            bench_args.total_threads = try parseInt(u16, arg);
            positional_arg_count += 1;
        }
    }

    if (bench_args.pixels_num[0] == 0 or bench_args.pixels_num[1] == 0) {
        return error.InvalidPixelsNum;
    }
    if (bench_args.sub_sample == 0) {
        return error.InvalidSubSample;
    }
    if (bench_args.runs == 0) {
        return error.InvalidRuns;
    }
    if (bench_args.samples_per_px == 0) {
        return error.InvalidSamplesPerPx;
    }

    return bench_args;
}

pub fn resolveDistortModel(distort: DistortMode) feebee.DistortParams {
    return switch (distort) {
        .none => .none,
        .mild_barrel => .{
            .brown_con = .{
                .k1 = -0.75,
                .k2 = 0.0,
                .k3 = 0.0,
                .p1 = 0.0,
                .p2 = 0.0,
            },
        },
        .brown => .{
            .brown_con = .{
                .k1 = -0.08,
                .k2 = 0.01,
                .k3 = -0.002,
                .p1 = 0.0004,
                .p2 = -0.0007,
            },
        },
        .brownext => .{
            .brown_con_ext = .{
                .k1 = -0.09,
                .k2 = 0.012,
                .k3 = -0.0015,
                .k4 = 0.004,
                .k5 = -0.0008,
                .k6 = 0.00015,
                .p1 = 0.0005,
                .p2 = -0.0006,
                .s1 = 0.0,
                .s2 = 0.0,
                .s3 = 0.0,
                .s4 = 0.0,
                .tau_x = 0.0,
                .tau_y = 0.0,
            },
        },
    };
}

pub fn resolveMeshBvh(
    bench_args: BenchArgs,
    elem_type: feebee.MeshType,
) feebee.MeshBvh {
    return switch (bench_args.bvh_backend) {
        .auto => .auto,
        .classic => .classic,
        .tinybvh => .tinybvh,
        .tinycurve => if (bench_args.aabb_strat == .bezier and
            elem_type.isCurved())
            .{ .tinycurve_bezier = .{ .subdivs = bench_args.bezier_subdivs } }
        else
            .tinycurve,
    };
}

pub fn matchesMeshSubset(
    mesh_subset: MeshSubset,
    mesh_type: feebee.MeshType,
) bool {
    return switch (mesh_subset) {
        .all => true,
        .tri3 => mesh_type == .tri3,
        .quad4 => mesh_type == .quad4,
        .tri6 => mesh_type == .tri6,
        .quad8 => mesh_type == .quad8,
        .quad9 => mesh_type == .quad9,
    };
}

pub fn applyRenderConfig(bench_args: BenchArgs) feebee.RenderConfig {
    return .{
        .save_strategy = bench_args.save_strategy,
        .parallel = .{ .threads = bench_args.total_threads },
    };
}

fn parseInt(comptime T: type, value: []const u8) !T {
    return std.fmt.parseInt(T, value, 10);
}

fn parseEnum(comptime T: type, value: []const u8) !T {
    return std.meta.stringToEnum(T, value) orelse error.InvalidEnumValue;
}

fn parseBool(value: []const u8) !bool {
    if (std.mem.eql(u8, value, "true")) {
        return true;
    }
    if (std.mem.eql(u8, value, "false")) {
        return false;
    }
    return error.InvalidBoolValue;
}

fn argToSlice(arg: anytype) []const u8 {
    return switch (@typeInfo(@TypeOf(arg))) {
        .pointer => |pointer_info| switch (pointer_info.size) {
            .slice => arg,
            else => std.mem.span(arg),
        },
        .array => arg[0..],
        else => @compileError("Unsupported command line argument type."),
    };
}
