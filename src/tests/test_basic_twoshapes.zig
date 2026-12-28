// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_basic_twoshapes.zig` using Feebee's `.ray_cast` mode.

const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const support = @import("test_support.zig");

const F = feebee.F;
const pixel_num_twoshapes = [2]u32{ 160, 100 };
const pixel_size_twoshapes = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
const focal_length_twoshapes: F = @floatCast(50.0e-3);

const TwoShapesShaderKind = enum {
    nodal_grey,
    nodal_rgb,
    tex_u8_mono_catmull_direct,
    tex_u8_mono_catmull_lutlerp,
    tex_u8_mono_linear_direct,
    tex_u16_mono_catmull_direct,
    tex_f64_mono_catmull_direct,
    tex_u8_rgb_catmull_direct,
    func_checker_uvs,
    func_eggbox_worldc,
    func_lambertian_normavg,
    func_lambertian_normexact,
    func_rgb_checker_uvs,

    fn isRgb(self: TwoShapesShaderKind) bool {
        return switch (self) {
            .nodal_rgb, .tex_u8_rgb_catmull_direct, .func_rgb_checker_uvs => true,
            else => false,
        };
    }
};

fn convertU16TexToF(
    allocator: std.mem.Allocator,
    tex_u16: feebee.TexDataFix(u16, 1),
) !feebee.TexDataFix(F, 1) {
    var tex_f = try feebee.TexDataFix(F, 1).init(
        allocator,
        tex_u16.rows_num,
        tex_u16.cols_num,
    );
    for (tex_u16.array.slice, 0..) |pixel_val, ii| {
        tex_f.array.slice[ii] = @as(F, @floatFromInt(pixel_val)) / 65535.0;
    }
    return tex_f;
}

fn sliceFieldToSingleFrame(
    allocator: std.mem.Allocator,
    field: luca.Field,
) !luca.Field {
    const node_n = field.getCoordN();
    const chan_n = field.getFieldsN();
    var result = try luca.Field.initAlloc(allocator, 1, node_n, chan_n);
    for (0..node_n) |nn| {
        for (0..chan_n) |cc| {
            result.array.set(&.{ 0, nn, cc }, field.array.get(&.{ 0, nn, cc }));
        }
    }
    return result;
}

fn buildRgbField(
    allocator: std.mem.Allocator,
    temp: luca.Field,
    disp: luca.Field,
) !luca.Field {
    const time_n = temp.getTimeN();
    const node_n = temp.getCoordN();
    var field = try luca.Field.initAlloc(allocator, time_n, node_n, 3);
    for (0..time_n) |tt| {
        for (0..node_n) |nn| {
            field.array.set(&.{ tt, nn, 0 }, temp.array.get(&.{ tt, nn, 0 }));
            field.array.set(&.{ tt, nn, 1 }, disp.array.get(&.{ tt, nn, 0 }));
            field.array.set(&.{ tt, nn, 2 }, disp.array.get(&.{ tt, nn, 1 }));
        }
    }
    return field;
}

fn loadShapeMesh(
    allocator: std.mem.Allocator,
    io: std.Io,
    shape_dir_name: []const u8,
    mesh_type: feebee.MeshType,
    shader_kind: TwoShapesShaderKind,
    texture_u8_grey: feebee.TexDataFix(u8, 1),
    texture_u8_rgb: feebee.TexDataFix(u8, 3),
    texture_u16_grey: feebee.TexDataFix(u16, 1),
    texture_f64_grey: feebee.TexDataFix(F, 1),
) !luca.meshtypes.MeshInput {
    const elem_str = @tagName(mesh_type);
    const dir = try std.fmt.allocPrint(
        allocator,
        "data/shapes/{s}/{s}/",
        .{ shape_dir_name, elem_str },
    );
    const temp_files = &[_][]const u8{
        try std.fmt.allocPrint(allocator, "{s}temperature.csv", .{dir}),
    };
    const disp_files = &[_][]const u8{
        try std.fmt.allocPrint(allocator, "{s}disp_x.csv", .{dir}),
        try std.fmt.allocPrint(allocator, "{s}disp_y.csv", .{dir}),
        try std.fmt.allocPrint(allocator, "{s}disp_z.csv", .{dir}),
    };
    const sim = try luca.meshio.loadSimData(
        allocator,
        io,
        try std.fmt.allocPrint(allocator, "{s}coords.csv", .{dir}),
        try std.fmt.allocPrint(allocator, "{s}connect.csv", .{dir}),
        temp_files,
        disp_files,
    );
    const uvs = try luca.uvio.loadUVMap(
        allocator,
        io,
        try std.fmt.allocPrint(allocator, "{s}uvs.csv", .{dir}),
    );
    const raw_temp = sim.field orelse return error.MissingTemperature;
    const raw_disp = sim.disp orelse return error.MissingDisplacement;

    const temp = try sliceFieldToSingleFrame(allocator, raw_temp);
    const disp = try sliceFieldToSingleFrame(allocator, raw_disp);

    const shaders: feebee.MeshShaderSetInput = if (shader_kind.isRgb()) blk: {
        const pipe_source: feebee.PipeSourceInput = switch (shader_kind) {
            .nodal_rgb => .{ .nodal = .{
                .field = try buildRgbField(allocator, temp, disp),
                .output_gain = 255.0,
                .scaling = .auto,
                .scale_over = .over_frames,
            } },
            .tex_u8_rgb_catmull_direct => .{ .tex_rgb_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture_u8_rgb,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_rgb_checker_uvs => .{ .func_rgb = .{
                .uvs = .{ .nodal = uvs.array },
                .coord_mode = .uv,
                .builtin = .checker,
                .params = .{
                    .coord_scale = .{ 20.0, 20.0 },
                    .settings = .{ .checker = .{} },
                },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            else => unreachable,
        };
        const stages = try allocator.alloc(feebee.ShaderPipeStageInput, 1);
        stages[0] = luca.shaderops.stageSource(pipe_source);
        break :blk .{
            .rgb_pipe = .{
                .stages = stages,
                .resolver = .{ .identity = luca.shaderpipe.identity_channels_3[0..3] },
            },
        };
    } else blk: {
        const mono_shader: feebee.ShaderMonoInput = switch (shader_kind) {
            .nodal_grey => .{ .nodal = .{
                .field = temp,
                .output_gain = 255.0,
                .scaling = .auto,
                .scale_over = .over_frames,
            } },
            .tex_u8_mono_catmull_direct => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture_u8_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .tex_u8_mono_catmull_lutlerp => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture_u8_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .lut_lerp },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .tex_u8_mono_linear_direct => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture_u8_grey,
                .samp_cfg = .{ .sample = .linear, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .tex_u16_mono_catmull_direct => .{ .tex_u16 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture_u16_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 65535.0,
                .scaling = .auto,
            } },
            .tex_f64_mono_catmull_direct => .{ .tex_f = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture_f64_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_checker_uvs => .{ .func = .{
                .uvs = .{ .nodal = uvs.array },
                .coord_mode = .uv,
                .builtin = .checker,
                .params = .{
                    .coord_scale = .{ 20.0, 20.0 },
                    .settings = .{ .checker = .{} },
                },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_eggbox_worldc => .{ .func = .{
                .coord_mode = .world_reference,
                .builtin = .eggbox,
                .params = .{
                    .coord_scale = .{ 1.0, 1.0 },
                    .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_lambertian_normavg, .func_lambertian_normexact => .{ .func = .{
                .coord_mode = .para,
                .builtin = .lambertian_normal_z,
                .params = .{ .settings = .{ .lambertian_normal_z = .{} } },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            else => unreachable,
        };
        break :blk .{ .mono_direct = mono_shader };
    };

    return .{
        .mesh_type = mesh_type,
        .normals = switch (shader_kind) {
            .func_lambertian_normavg => .{ .avg = null },
            .func_lambertian_normexact => .exact,
            else => .none,
        },
        .coords = sim.coords,
        .connect = sim.connect,
        .disp = disp,
        .shaders = shaders,
    };
}

fn runTwoShapesCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    mesh_type: feebee.MeshType,
    shader_kind: TwoShapesShaderKind,
    texture_u8_grey: feebee.TexDataFix(u8, 1),
    texture_u8_rgb: feebee.TexDataFix(u8, 3),
    texture_u16_grey: feebee.TexDataFix(u16, 1),
    texture_f64_grey: feebee.TexDataFix(F, 1),
    gold_dir_root: []const u8,
    config: feebee.RenderConfig,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const luca_meshes = try local_alloc.alloc(luca.meshtypes.MeshInput, 2);
    luca_meshes[0] = try loadShapeMesh(
        local_alloc,
        io,
        "cube_surf",
        mesh_type,
        shader_kind,
        texture_u8_grey,
        texture_u8_rgb,
        texture_u16_grey,
        texture_f64_grey,
    );
    luca_meshes[1] = try loadShapeMesh(
        local_alloc,
        io,
        "sphere_surf",
        mesh_type,
        shader_kind,
        texture_u8_grey,
        texture_u8_rgb,
        texture_u16_grey,
        texture_f64_grey,
    );

    const cube_center = [3]F{ 0.0045, 0.0, -0.010 };
    const sphere_center = [3]F{ -0.0045, 0.0, 0.0 };
    luca.sceneops.centerMeshGroupAt(
        luca_meshes,
        luca.sceneops.meshGroupSingle(0),
        cube_center,
    );
    luca.sceneops.centerMeshGroupAt(
        luca_meshes,
        luca.sceneops.meshGroupSingle(1),
        sphere_center,
    );

    const feebee_meshes = [_]feebee.MeshInput{
        feebee.MeshInput.fromLuca(luca_meshes[0], .unlit, .auto),
        feebee.MeshInput.fromLuca(luca_meshes[1], .unlit, .auto),
    };

    const case_dir_name = try std.fmt.allocPrint(
        local_alloc,
        "twoshapes_{s}_{s}",
        .{ @tagName(mesh_type), @tagName(shader_kind) },
    );
    const gold_dir = try std.fmt.allocPrint(
        local_alloc,
        "{s}/{s}",
        .{ gold_dir_root, case_dir_name },
    );

    const target = luca.sceneops.boundsCenterOverMeshes(luca_meshes);
    const rot = luca.Rotation.init(
        0,
        std.math.degreesToRadians(20.0),
        std.math.degreesToRadians(-20.0),
    );
    const pos = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
        luca_meshes,
        target,
        pixel_num_twoshapes,
        pixel_size_twoshapes,
        focal_length_twoshapes,
        rot,
        0.9,
    );

    const camera_input = feebee.CameraInput{
        .render_format = if (shader_kind.isRgb()) .rgb else .mono,
        .pixels_num = pixel_num_twoshapes,
        .pixels_size = pixel_size_twoshapes,
        .pos_world = pos,
        .rot_world = rot,
        .roi_cent_world = target,
        .focal_length = focal_length_twoshapes,
        .distort = .none,
        .mode = .{ .ray_cast = .{
            .sub_sample = 2,
            .background_value = 127.5,
        } },
    };

    var run_config = config;
    run_config.save_strategy = .memory;

    const result = try feebee.render(
        local_alloc,
        io,
        &[_]feebee.CameraInput{camera_input},
        &feebee_meshes,
        run_config,
        null,
    );
    const render_result = result orelse return error.NoResult;
    defer local_alloc.free(render_result.slice);

    const frames_num = render_result.dims[1];
    const channels_num: usize = if (shader_kind.isRgb()) 3 else 1;

    for (0..frames_num) |ff| {
        for (0..channels_num) |ch| {
            const gold_path = try support.prepareBasicGold(
                local_alloc,
                io,
                gold_dir,
                &render_result,
                0,
                ff,
                ch,
            );
            support.compareNDArrayToGold(
                local_alloc,
                io,
                &render_result,
                0,
                ff,
                ch,
                1,
                gold_path,
                support.rel_tol,
                support.abs_tol,
            ) catch |err| {
                const fail_dir = try std.fmt.allocPrint(
                    local_alloc,
                    "basic_twoshapes/{s}",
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
                    ch,
                    gold_path,
                    1,
                );
                try support.recordGoldFailure(err);
            };
        }
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    const config = feebee.RenderConfig{
        .save_strategy = .memory,
        .parallel = .{ .threads = 3 },
    };
    const gold_dir_root = support.basicGoldRoot();

    const texture_u8_grey = try luca.imageio.loadImage(
        u8,
        1,
        allocator,
        io,
        "texture/speck128_mono_u8.bmp",
        .bmp,
    );
    defer texture_u8_grey.deinit(allocator);

    const texture_u8_rgb = try luca.imageio.loadImage(
        u8,
        3,
        allocator,
        io,
        "texture/speck128_rgb_u8.bmp",
        .bmp,
    );
    defer texture_u8_rgb.deinit(allocator);

    const texture_u16_grey = try luca.imageio.loadImage(
        u16,
        1,
        allocator,
        io,
        "texture/speck128_mono_u16.tiff",
        .tiff,
    );
    defer texture_u16_grey.deinit(allocator);

    var texture_f64_grey = try convertU16TexToF(allocator, texture_u16_grey);
    defer texture_f64_grey.deinit(allocator);

    const mesh_types = [_]feebee.MeshType{ .tri3, .tri6, .quad4, .quad8, .quad9 };
    const shader_kinds = std.enums.values(TwoShapesShaderKind);

    for (mesh_types) |mesh_type| {
        for (shader_kinds) |shader_kind| {
            try runTwoShapesCase(
                allocator,
                io,
                mesh_type,
                shader_kind,
                texture_u8_grey,
                texture_u8_rgb,
                texture_u16_grey,
                texture_f64_grey,
                gold_dir_root,
                config,
            );
        }
    }
}
