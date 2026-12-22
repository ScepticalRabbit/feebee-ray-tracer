// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");

pub fn runExportedDemo(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    case_dir: []const u8,
    out_dir_path: []const u8,
    format: feebee.OutputFormat,
    bit_depth: feebee.BitDepth,
    channel_count: feebee.ChannelCount,
) !void {
    var loaded = try feebee.benchio.loadBenchScene(outer_alloc, io, case_dir);
    defer loaded.deinit();

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir_path);
    var out_dir = try cwd.openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    try feebee.renderScene(
        outer_alloc,
        io,
        &loaded.scene,
        &loaded.config,
        .{
            .out_dir = out_dir,
            .format = format,
            .bit_depth = bit_depth,
            .channel_count = channel_count,
        },
        null,
    );
}
