// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_basic_featurezoo.zig` using Feebee's `.ray_cast` mode.
//! Exercises all 6 zoo meshes, 2 frames, 6 cameras (pinhole, tilt, Brown-Conrady
//! distortion, isotropic & anisotropic Gaussian PSF), mono & RGB, serial & threaded.

const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const support = @import("test_support.zig");

const F = feebee.F;
const pixel_size_zoo = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
const focal_length_zoo: F = @floatCast(50.0e-3);

const ZooCase = struct {
    shape: []const u8,
    elem: []const u8,
    mesh_type: feebee.MeshType,
};

const zoo_cases = [_]ZooCase{
    .{ .shape = "cube_surf", .elem = "quad9", .mesh_type = .quad9 },
    .{ .shape = "cube_surf", .elem = "tri6", .mesh_type = .tri6 },
    .{ .shape = "cylinder_surf", .elem = "quad8", .mesh_type = .quad8 },
    .{ .shape = "cylinder_surf", .elem = "tri6", .mesh_type = .tri6 },
    .{ .shape = "platewithhole_surf", .elem = "quad4", .mesh_type = .quad4 },
    .{ .shape = "platewithhole_surf", .elem = "tri3", .mesh_type = .tri3 },
};

const mesh_centers = [zoo_cases.len][3]F{
    .{ -0.015, 0.0075, 0.0 },
    .{ 0.0, 0.0075, 0.0 },
    .{ 0.015, 0.0075, 0.0 },
    .{ -0.015, -0.0075, 0.0 },
    .{ 0.0, -0.0075, 0.0 },
    .{ 0.015, -0.0075, 0.0 },
};

const ZooParallelCase = struct {
    name: []const u8,
    parallel: feebee.ParallelConfig,
};

const zoo_parallel_cases = [_]ZooParallelCase{
    .{ .name = "serial", .parallel = .serial },
    .{ .name = "threads_4", .parallel = .{ .threads = 4 } },
};

const ZooInput = union(enum) {
    mono: feebee.TexDataFix(u8, 1),
    rgb: feebee.TexDataFix(u8, 3),
};

fn sliceFieldToTwoFrames(
    allocator: std.mem.Allocator,
    field: luca.Field,
) !luca.Field {
    const time_n = field.getTimeN();
    const node_n = field.getCoordN();
    const chan_n = field.getFieldsN();
    const last_t = if (time_n > 1) time_n - 1 else 0;
    var result = try luca.Field.initAlloc(allocator, 2, node_n, chan_n);
    for (0..node_n) |nn| {
        for (0..chan_n) |cc| {
            result.array.set(&.{ 0, nn, cc }, field.array.get(&.{ 0, nn, cc }));
            result.array.set(&.{ 1, nn, cc }, field.array.get(&.{ last_t, nn, cc }));
        }
    }
    return result;
}

fn buildRgbFieldTwoFrames(
    allocator: std.mem.Allocator,
    temp: luca.Field,
    disp: luca.Field,
) !luca.Field {
    const node_n = temp.getCoordN();
    const last_temp = if (temp.getTimeN() > 1) temp.getTimeN() - 1 else 0;
    const last_disp = if (disp.getTimeN() > 1) disp.getTimeN() - 1 else 0;
    var field = try luca.Field.initAlloc(allocator, 2, node_n, 3);
    for (0..node_n) |nn| {
        field.array.set(&.{ 0, nn, 0 }, temp.array.get(&.{ 0, nn, 0 }));
        field.array.set(&.{ 0, nn, 1 }, disp.array.get(&.{ 0, nn, 0 }));
        field.array.set(&.{ 0, nn, 2 }, disp.array.get(&.{ 0, nn, 1 }));
        field.array.set(&.{ 1, nn, 0 }, temp.array.get(&.{ last_temp, nn, 0 }));
        field.array.set(&.{ 1, nn, 1 }, disp.array.get(&.{ last_disp, nn, 0 }));
        field.array.set(&.{ 1, nn, 2 }, disp.array.get(&.{ last_disp, nn, 1 }));
    }
    return field;
}

fn loadZooMesh(
    comptime T: type,
    comptime C: usize,
    comptime bits: u8,
    allocator: std.mem.Allocator,
    io: std.Io,
    case: ZooCase,
    case_index: usize,
    texture: feebee.TexDataFix(T, C),
) !luca.meshtypes.MeshInput {
    const dir = try std.fmt.allocPrint(
        allocator,
        "data/shapes/{s}/{s}/",
        .{ case.shape, case.elem },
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

    const temp = try sliceFieldToTwoFrames(allocator, raw_temp);
    const disp = try sliceFieldToTwoFrames(allocator, raw_disp);

    const normals: feebee.NormalInput = switch (case_index % 3) {
        0 => .none,
        1 => .exact,
        else => .{ .avg = null },
    };

    const gain = luca.imageops.getScaleMax(bits);
    const shaders: feebee.MeshShaderSetInput = if (C == 3) blk: {
        const pipe_source: feebee.PipeSourceInput = switch (case_index) {
            0, 2 => .{ .tex_rgb_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture,
                .samp_cfg = .{
                    .sample = if (case_index != 0) .linear else .cubic_catmull_rom,
                    .mode = if (case_index != 0) .direct else .lut_lerp,
                },
                .output_gain = gain,
                .scaling = .auto,
            } },
            1, 5 => .{ .nodal = .{
                .field = try buildRgbFieldTwoFrames(allocator, temp, disp),
                .output_gain = gain,
                .scaling = .auto,
                .scale_over = if (case_index == 1) .over_frames else .within_frames,
            } },
            3, 4 => .{ .func_rgb = .{
                .coord_mode = if (case_index == 3) .world_reference else .world_deformed,
                .builtin = if (case_index == 3) .checker else .eggbox,
                .params = if (case_index == 3)
                    .{
                        .coord_scale = .{ 1000.0, 1000.0 },
                        .settings = .{ .checker = .{} },
                    }
                else
                    .{
                        .coord_scale = .{ 1.0, 1.0 },
                        .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                    },
                .output_gain = gain,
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
        const mono_shader: feebee.ShaderMonoInput = switch (case_index) {
            0, 2 => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = texture,
                .samp_cfg = .{
                    .sample = if (case_index != 0) .linear else .cubic_catmull_rom,
                    .mode = if (case_index != 0) .direct else .lut_lerp,
                },
                .output_gain = gain,
                .scaling = .auto,
            } },
            1, 5 => .{ .nodal = .{
                .field = temp,
                .output_gain = gain,
                .scaling = .auto,
                .scale_over = if (case_index == 1) .over_frames else .within_frames,
            } },
            3, 4 => .{ .func = .{
                .coord_mode = if (case_index == 3) .world_reference else .world_deformed,
                .builtin = if (case_index == 3) .checker else .eggbox,
                .params = if (case_index == 3)
                    .{
                        .coord_scale = .{ 1000.0, 1000.0 },
                        .settings = .{ .checker = .{} },
                    }
                else
                    .{
                        .coord_scale = .{ 1.0, 1.0 },
                        .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                    },
                .output_gain = gain,
                .scaling = .auto,
            } },
            else => unreachable,
        };
        break :blk .{ .mono_direct = mono_shader };
    };

    return .{
        .mesh_type = case.mesh_type,
        .normals = normals,
        .coords = sim.coords,
        .connect = sim.connect,
        .disp = if (case_index % 2 == 1) disp else null,
        .shaders = shaders,
    };
}

fn buildZooScene(
    comptime T: type,
    comptime C: usize,
    comptime bits: u8,
    allocator: std.mem.Allocator,
    io: std.Io,
    texture: feebee.TexDataFix(T, C),
) ![]luca.meshtypes.MeshInput {
    const meshes = try allocator.alloc(luca.meshtypes.MeshInput, zoo_cases.len);
    for (zoo_cases, 0..) |case, ii| {
        meshes[ii] = try loadZooMesh(T, C, bits, allocator, io, case, ii, texture);
    }
    const plate = &meshes[5];
    for (0..plate.coords.mat.rows_num) |nn| {
        const xx = plate.coords.mat.get(nn, 0);
        const yy = plate.coords.mat.get(nn, 1);
        plate.coords.mat.set(nn, 0, -yy);
        plate.coords.mat.set(nn, 1, xx);
    }
    for (0..zoo_cases.len) |ii| {
        luca.sceneops.centerMeshGroupAt(
            meshes,
            luca.sceneops.meshGroupSingle(ii),
            mesh_centers[ii],
        );
    }
    return meshes;
}

fn makeZooCamera(
    meshes: []luca.meshtypes.MeshInput,
    pixels_num: [2]u32,
    rot: luca.Rotation,
    sub_sample: u32,
    distort: feebee.DistortParams,
    psf: feebee.PointSpreadFunc,
) feebee.CameraInput {
    const target = luca.sceneops.boundsCenterOverMeshes(meshes);
    return .{
        .pixels_num = pixels_num,
        .pixels_size = pixel_size_zoo,
        .pos_world = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
            meshes,
            target,
            pixels_num,
            pixel_size_zoo,
            focal_length_zoo,
            rot,
            1.1,
        ),
        .rot_world = rot,
        .roi_cent_world = target,
        .focal_length = focal_length_zoo,
        .distort = distort,
        .psf = psf,
        .mode = .{ .ray_cast = .{
            .sub_sample = sub_sample,
            .background_value = 127.5,
        } },
    };
}

fn buildAllZooCameras(meshes: []luca.meshtypes.MeshInput) [6]feebee.CameraInput {
    const deg = std.math.degreesToRadians;
    const brown: feebee.DistortParams = .{ .brown_con = .{
        .k1 = -0.12,
        .k2 = 0.035,
        .p1 = 0.0002,
        .p2 = -0.0001,
    } };
    const gaussian: feebee.PointSpreadFunc = .{ .gaussian = .{
        .sigma_px = 0.65,
        .supp_rad_px = 2.0,
    } };
    return .{
        makeZooCamera(
            meshes,
            .{ 400, 250 },
            luca.Rotation.init(0, 0, 0),
            1,
            .none,
            .{ .pixel_box = .{} },
        ),
        makeZooCamera(
            meshes,
            .{ 400, 250 },
            luca.Rotation.init(0, deg(25.0), 0),
            2,
            brown,
            .{ .pixel_box = .{} },
        ),
        makeZooCamera(
            meshes,
            .{ 250, 400 },
            luca.Rotation.init(0, deg(-28.0), 0),
            2,
            .none,
            gaussian,
        ),
        makeZooCamera(
            meshes,
            .{ 400, 250 },
            luca.Rotation.init(deg(90.0), deg(25.0), 0),
            2,
            brown,
            gaussian,
        ),
        makeZooCamera(
            meshes,
            .{ 400, 250 },
            luca.Rotation.init(deg(18.0), deg(38.0), deg(26.0)),
            2,
            .none,
            .{ .anisotropic_gaussian = .{
                .sigma_x_px = 0.55,
                .sigma_y_px = 0.9,
                .theta_rad = deg(25.0),
                .supp_rad_px = 2.5,
            } },
        ),
        makeZooCamera(
            meshes,
            .{ 400, 250 },
            luca.Rotation.init(deg(-90.0), deg(-20.0), deg(5.0)),
            2,
            brown,
            .{ .pixel_box = .{} },
        ),
    };
}

fn runZooCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    pcase: ZooParallelCase,
    zoo_inp: ZooInput,
    gold_dir_root: []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const luca_meshes = switch (zoo_inp) {
        .mono => |tex| try buildZooScene(u8, 1, 8, local_alloc, io, tex),
        .rgb => |tex| try buildZooScene(u8, 3, 8, local_alloc, io, tex),
    };
    const feebee_meshes = try local_alloc.alloc(feebee.MeshInput, luca_meshes.len);
    for (luca_meshes, 0..) |lm_mesh, ii| {
        feebee_meshes[ii] = feebee.MeshInput.fromLuca(lm_mesh, .unlit, .auto);
    }

    const all_cameras = buildAllZooCameras(luca_meshes);
    var rgb_cams_buf: [2]feebee.CameraInput = undefined;
    const cameras: []const feebee.CameraInput = switch (zoo_inp) {
        .mono => &all_cameras,
        .rgb => blk: {
            rgb_cams_buf = .{ all_cameras[0], all_cameras[1] };
            for (&rgb_cams_buf) |*cam| {
                cam.render_format = .rgb;
            }
            break :blk &rgb_cams_buf;
        },
    };

    const suite_tag = switch (zoo_inp) {
        .mono => "featurezoo_mono",
        .rgb => "featurezoo_rgb",
    };
    const channels_num: usize = switch (zoo_inp) {
        .mono => 1,
        .rgb => 3,
    };
    const gold_dir = try std.fmt.allocPrint(
        local_alloc,
        "{s}/{s}",
        .{ gold_dir_root, suite_tag },
    );

    const run_config = feebee.RenderConfig{
        .save_strategy = .memory,
        .parallel = pcase.parallel,
    };
    const result = try feebee.render(
        local_alloc,
        io,
        cameras,
        feebee_meshes,
        run_config,
        null,
    );
    const render_result = result orelse return error.NoResult;
    defer local_alloc.free(render_result.slice);

    const cameras_num = render_result.dims[0];
    const frames_num = render_result.dims[1];
    for (0..cameras_num) |cc| {
        for (0..frames_num) |ff| {
            for (0..channels_num) |ch| {
                const gold_path = try support.prepareBasicGold(
                    local_alloc,
                    io,
                    gold_dir,
                    &render_result,
                    cc,
                    ff,
                    ch,
                );
                support.compareNDArrayToGold(
                    local_alloc,
                    io,
                    &render_result,
                    cc,
                    ff,
                    ch,
                    1,
                    gold_path,
                    support.rel_tol,
                    support.abs_tol,
                ) catch |err| {
                    const fail_dir = try std.fmt.allocPrint(
                        local_alloc,
                        "basic_featurezoo/{s}/{s}",
                        .{ suite_tag, pcase.name },
                    );
                    try support.saveComparisonArtifactsFromResult(
                        local_alloc,
                        io,
                        support.default_fails_root,
                        fail_dir,
                        &render_result,
                        cc,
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
}

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    const gold_dir_root = support.basicGoldRoot();
    const texture_grey = try luca.imageio.loadImage(
        u8,
        1,
        allocator,
        io,
        "texture/speck128_mono_u8.bmp",
        .bmp,
    );
    defer texture_grey.deinit(allocator);

    const texture_rgb = try luca.imageio.loadImage(
        u8,
        3,
        allocator,
        io,
        "texture/speck128_rgb_u8.bmp",
        .bmp,
    );
    defer texture_rgb.deinit(allocator);

    for (zoo_parallel_cases) |pcase| {
        try runZooCase(allocator, io, pcase, .{ .mono = texture_grey }, gold_dir_root);
    }
    for (zoo_parallel_cases) |pcase| {
        try runZooCase(allocator, io, pcase, .{ .rgb = texture_rgb }, gold_dir_root);
    }
}
