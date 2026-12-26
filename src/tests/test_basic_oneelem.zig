// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_basic_oneelem.zig` using Feebee's `.ray_cast` mode.

const std = @import("std");
const feebee = @import("feebee");
const support = @import("test_support.zig");

const F = feebee.F;
const pixel_num_oneelem = [2]u32{ 128, 128 };

fn runOneElemCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    mesh_type: feebee.MeshType,
    gold_dir_root: []const u8,
    data_dir_root: []const u8,
    config: feebee.RenderConfig,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const prepared = try support.prepareSingleMeshCase(
        local_alloc,
        io,
        case_name,
        mesh_type,
        pixel_num_oneelem,
        1.15,
        data_dir_root,
    );

    const case_dir_name = try std.fmt.allocPrint(
        local_alloc,
        "oneelem_{s}_{s}_func_checker",
        .{ case_name, @tagName(mesh_type) },
    );
    const gold_dir = try std.fmt.allocPrint(
        local_alloc,
        "{s}/{s}",
        .{ gold_dir_root, case_dir_name },
    );

    const mesh_input = feebee.MeshInput{
        .mesh_type = mesh_type,
        .coords = prepared.sim_data.coords,
        .connect = prepared.sim_data.connect,
        .disp = prepared.sim_data.field,
        .shaders = .{ .mono_direct = .{ .func = .{
            .uvs = null,
            .coord_mode = .para,
            .builtin = .checker,
            .params = .{
                .coord_scale = .{ 4.0, 4.0 },
                .settings = .{ .checker = .{} },
            },
            .output_gain = 255.0,
            .scaling = .auto,
        } } },
        .material = .unlit,
    };

    const camera_input = feebee.CameraInput{
        .pixels_num = prepared.camera.pixels_num,
        .pixels_size = prepared.camera.pixels_size,
        .pos_world = prepared.camera.pos_world,
        .rot_world = prepared.camera.rot_world,
        .roi_cent_world = prepared.camera.roi_cent_world,
        .focal_length = prepared.camera.focal_length,
        .distort = .none,
        .render_format = .mono,
        .mode = .{ .ray_cast = .{
            .sub_sample = 1,
            .background_value = 127.5,
        } },
    };

    var run_config = config;
    run_config.save_strategy = .memory;

    const result = try feebee.render(
        local_alloc,
        io,
        &[_]feebee.CameraInput{camera_input},
        &[_]feebee.MeshInput{mesh_input},
        run_config,
        null,
    );
    const render_result = result orelse return error.NoResult;
    defer local_alloc.free(render_result.slice);

    const frames_num = render_result.dims[1];
    for (0..frames_num) |ff| {
        if (!support.isValidOneElemFrame(case_name, mesh_type, ff)) {
            continue;
        }
        const gold_path = try support.prepareBasicGold(
            local_alloc,
            io,
            gold_dir,
            &render_result,
            0,
            ff,
            0,
        );
        support.compareNDArrayToGold(
            local_alloc,
            io,
            &render_result,
            0,
            ff,
            0,
            1,
            gold_path,
            support.rel_tol,
            support.abs_tol,
        ) catch |err| {
            const fail_dir = try std.fmt.allocPrint(
                local_alloc,
                "basic_oneelem/{s}",
                .{case_dir_name},
            );
            try support.saveComparisonArtifactsFromResult(
                local_alloc,
                io,
                support.default_fails_root,
                fail_dir,
                &render_result,
                0,
                ff,
                0,
                gold_path,
                1,
            );
            try support.recordGoldFailure(err);
        };
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    const config = feebee.RenderConfig{
        .save_strategy = .memory,
        .parallel = .{ .threads = 3 },
    };
    const gold_dir_root = support.basicGoldRoot();
    const data_dir_root = "data/edge";

    const midside_mesh_types = [_]feebee.MeshType{ .tri6, .quad8, .quad9 };
    const full_mesh_types = [_]feebee.MeshType{ .tri3, .tri6, .quad4, .quad8, .quad9 };

    const cases = [_]struct {
        name: []const u8,
        mesh_types: []const feebee.MeshType,
    }{
        .{ .name = "distort_rot", .mesh_types = &full_mesh_types },
        .{ .name = "distort_shear", .mesh_types = &full_mesh_types },
        .{ .name = "distort_stretch", .mesh_types = &full_mesh_types },
        .{ .name = "distort_bulge", .mesh_types = &midside_mesh_types },
        .{ .name = "distort_tan", .mesh_types = &midside_mesh_types },
        .{ .name = "vertbulge", .mesh_types = &midside_mesh_types },
        .{ .name = "bulgein_rot", .mesh_types = &midside_mesh_types },
        .{ .name = "bulgeout_rot", .mesh_types = &midside_mesh_types },
    };

    for (cases) |case| {
        for (case.mesh_types) |mesh_type| {
            try runOneElemCase(
                allocator,
                io,
                case.name,
                mesh_type,
                gold_dir_root,
                data_dir_root,
                config,
            );
        }
    }
}
