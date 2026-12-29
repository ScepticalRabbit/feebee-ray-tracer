// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const internals = @import("feebee_internal");
const feebee = @import("feebee");

pub fn runExportedDemo(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    case_dir: []const u8,
    out_dir_path: []const u8,
    save_opts: feebee.ImageSaveOpts,
    render_format: feebee.RenderFormat,
) !void {
    var loaded = try internals.benchio.loadBenchScene(outer_alloc, io, case_dir);
    defer loaded.deinit();

    const save_slice = [_]feebee.ImageSaveOpts{save_opts};
    for (loaded.cameras) |*cam| {
        cam.render_format = render_format;
        cam.output_files = &save_slice;
    }

    var config = loaded.config;
    config.save_strategy = .disk;

    _ = try feebee.render(
        outer_alloc,
        io,
        loaded.cameras,
        loaded.meshes,
        config,
        out_dir_path,
    );
}
