// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const internals = @import("feebee_internal");
const luca = @import("luca");
const demo_common = @import("demo_common.zig");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 2 and std.mem.eql(u8, args[1], "--full")) {
        try runFullTextureComparison(init.gpa, init.io);
        return;
    }
    if (args.len != 1) return error.ExpectedFullFlag;

    try demo_common.runExportedDemo(
        init.gpa,
        init.io,
        "data/fast/ex3g_dynamic_fast",
        "out/demo06_dynamic_deformation",
        .{ .format = .tiff, .file_bits = 8, .scaling = .{ .fixed = .{ 0.0, 1.0 } } },
        .mono,
    );
}

fn runFullTextureComparison(outer_alloc: std.mem.Allocator, io: std.Io) !void {
    const F = feebee.F;
    var scene = try internals.benchio.loadBenchScene(outer_alloc, io, "data/full/ex3g_dynamic");
    defer scene.deinit();

    const bmp = try luca.imageio.loadBMP(u8, 1, outer_alloc, io, "data/full/shared_speckle.bmp");
    defer bmp.deinit(outer_alloc);
    var texture = try feebee.TexDataFix(F, 1).init(outer_alloc, bmp.rows_num, bmp.cols_num);
    defer texture.deinit(outer_alloc);
    for (texture.array.slice, bmp.array.slice) |*texel, code| {
        texel.* = @as(F, @floatFromInt(code)) / 255.0;
    }

    for (scene.meshes) |*mesh| {
        const shader = if (mesh.shaders.mono_direct) |*input| input else return error.ExpectedTexture;
        if (shader.* != .tex_f) return error.ExpectedTexture;
        shader.tex_f.tex = texture;
    }

    const output_files = [_]feebee.ImageSaveOpts{
        .{ .format = .tiff, .file_bits = 8, .scaling = .{ .fixed = .{ 0.0, 1.0 } } },
        .{ .format = .fimg },
    };
    for (scene.cameras) |*camera| {
        camera.render_format = .mono;
        camera.output_files = &output_files;
    }
    scene.config.save_strategy = .disk;
    _ = try feebee.render(
        outer_alloc,
        io,
        scene.cameras,
        scene.meshes,
        scene.config,
        "out/demo06_dynamic_deformation_full/float_texture",
    );

    const columns: F = @floatFromInt(texture.cols_num);
    const rows: F = @floatFromInt(texture.rows_num);
    for (scene.meshes) |*mesh| {
        switch (mesh.shaders.mono_direct.?.tex_f.uvs) {
            .nodal => |*uvs| {
                for (0..uvs.dims[0]) |nn| {
                    const u = uvs.get(&.{ nn, 0 });
                    const v = uvs.get(&.{ nn, 1 });
                    // Choose Luca UVs whose texel positions match C++ Feebee's pixel centres.
                    uvs.set(&.{ nn, 0 }, (u * columns - 0.5) / (columns - 1.0));
                    uvs.set(&.{ nn, 1 }, (v * rows - 0.5) / (rows - 1.0));
                }
            },
            .elemental => |*uvs| {
                for (0..uvs.dims[0]) |ee| {
                    for (0..uvs.dims[1]) |nn| {
                        const u = uvs.get(&.{ ee, nn, 0 });
                        const v = uvs.get(&.{ ee, nn, 1 });
                        uvs.set(&.{ ee, nn, 0 }, (u * columns - 0.5) / (columns - 1.0));
                        uvs.set(&.{ ee, nn, 1 }, (v * rows - 0.5) / (rows - 1.0));
                    }
                }
            },
            .indexed => |*idx| {
                for (0..idx.values.dims[0]) |nn| {
                    const u = idx.values.get(&.{ nn, 0 });
                    const v = idx.values.get(&.{ nn, 1 });
                    idx.values.set(&.{ nn, 0 }, (u * columns - 0.5) / (columns - 1.0));
                    idx.values.set(&.{ nn, 1 }, (v * rows - 0.5) / (rows - 1.0));
                }
            },
        }
    }
    _ = try feebee.render(
        outer_alloc,
        io,
        scene.cameras,
        scene.meshes,
        scene.config,
        "out/demo06_dynamic_deformation_full/legacy_uv",
    );
}
