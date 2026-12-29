// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Port of Riley's `test_basic_shaderpipe.zig` using Feebee's `.ray_cast` mode.
//! Exercises generic pipe stages (normalise, affine_map, lut_map, blend, clamp,
//! grey_to_emissivity), resolvers (identity, sum, greybody_band, expression),
//! multifield func_multi & tex_multi, mixed camera formats, and gold comparisons.

const std = @import("std");
const luca = @import("luca");
const feebee = @import("feebee");
const lm = luca.lagomath;
const support = @import("test_support.zig");

const F = feebee.F;

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    const sample_tol: F = if (F == f32) 1.0e-5 else 1.0e-9;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const local_alloc = arena.allocator();

    const prepared = try support.prepareSingleMeshCase(
        local_alloc,
        io,
        "distort_rot",
        .quad4,
        .{ 48, 48 },
        1.15,
        "data/edge",
    );

    const stages = [_]feebee.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .func = .{
                .builtin = .checker,
                .params = .{ .coord_scale = .{ 4, 4 }, .settings = .{ .checker = .{} } },
                .scaling = .none,
            } },
            .register_dest = .{ .kind = .channel, .index = 0 },
        } },
        .{ .shader = .{
            .shader = .{ .func = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{ .value = 0.25 } } },
                .scaling = .none,
            } },
            .register_dest = .{ .kind = .channel, .index = 1 },
        } },
    };
    const sum_slots = [_]feebee.Register{
        .{ .kind = .channel, .index = 0 },
        .{ .kind = .channel, .index = 1 },
    };
    const sum_pipe = feebee.ShaderPipeInput{
        .stages = &stages,
        .resolver = .{ .sum = &sum_slots },
    };

    const mesh = feebee.MeshInput{
        .mesh_type = .quad4,
        .coords = prepared.sim_data.coords,
        .connect = prepared.sim_data.connect,
        .disp = prepared.sim_data.field,
        .shaders = .{ .mono_pipe = sum_pipe },
        .material = .unlit,
    };
    const cam_in = feebee.CameraInput{
        .pixels_num = prepared.camera.pixels_num,
        .pixels_size = prepared.camera.pixels_size,
        .pos_world = prepared.camera.pos_world,
        .rot_world = prepared.camera.rot_world,
        .roi_cent_world = prepared.camera.roi_cent_world,
        .focal_length = prepared.camera.focal_length,
        .render_format = .mono,
        .mode = .{ .ray_cast = .{ .sub_sample = 1, .background_value = 0.0 } },
    };
    const config = feebee.RenderConfig{
        .save_strategy = .memory,
        .parallel = .{ .threads = 3 },
    };

    // 1. Generic transform stages (normalise -> affine_map -> lut_map -> blend)
    const generic_stages = [_]feebee.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .func_rgb = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{
                    .value_rgb = .{ 0.3, 0.4, 0.0 },
                } } },
                .scaling = .none,
            } },
            .register_dest = .{ .kind = .field, .index = 0 },
        } },
        .{ .normalise = .{
            .register_source = .{ .kind = .field, .index = 0 },
            .register_dest = .{ .kind = .channel, .index = 0 },
            .components = 3,
        } },
        .{ .affine_map = .{
            .register_source = .{ .kind = .channel, .index = 0 },
            .register_dest = .{ .kind = .field, .index = 3 },
            .gain = 2.0,
            .offset = 0.1,
        } },
        .{ .lut_map = .{
            .register_source = .{ .kind = .field, .index = 3 },
            .register_dest = .{ .kind = .field, .index = 4 },
            .lookup = .{ .first = 0.0, .step = 1.0, .values = &.{ 0.0, 10.0, 20.0 } },
        } },
        .{ .blend = .{
            .a = .{ .kind = .field, .index = 4 },
            .b = .{ .kind = .channel, .index = 1 },
            .register_dest = .{ .kind = .channel, .index = 3 },
            .alpha = .{ .register = .{ .kind = .channel, .index = 0 } },
        } },
    };
    const generic_slot = [_]feebee.Register{.{ .kind = .channel, .index = 3 }};
    var generic_mesh = mesh;
    generic_mesh.shaders = .{ .mono_pipe = .{
        .stages = &generic_stages,
        .resolver = .{ .identity = &generic_slot },
    } };
    const generic_img = (try feebee.render(
        local_alloc,
        io,
        &.{cam_in},
        &.{generic_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(generic_img.slice);

    var generic_fg: usize = 0;
    for (generic_img.slice) |val| {
        if (val != 0.0) {
            generic_fg += 1;
            try std.testing.expectApproxEqAbs(@as(F, 5.68), val, sample_tol);
        }
    }
    try std.testing.expect(generic_fg > 0);

    // 2. Timed nodal direct vs pipe parity + frame clamping
    const nodes_num = prepared.sim_data.coords.mat.rows_num;
    var timed_field = try luca.Field.initAlloc(local_alloc, 3, nodes_num, 1);
    for (0..3) |ff| {
        for (0..nodes_num) |nn| {
            timed_field.array.set(&.{ ff, nn, 0 }, @as(F, @floatFromInt(ff + 1)) * 0.2);
        }
    }
    const zero_disp = try luca.Field.initAlloc(local_alloc, 4, nodes_num, 3);
    @memset(zero_disp.array.slice, 0.0);

    const nodal_mono: feebee.ShaderMonoInput = .{ .nodal = .{
        .field = timed_field,
        .scaling = .none,
    } };
    const nodal_src: feebee.PipeSourceInput = .{ .nodal = .{
        .field = timed_field,
        .scaling = .none,
    } };
    var direct_mesh = mesh;
    direct_mesh.disp = zero_disp;
    direct_mesh.shaders = .{ .mono_direct = nodal_mono };
    const direct_img = (try feebee.render(
        local_alloc,
        io,
        &.{cam_in},
        &.{direct_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(direct_img.slice);

    const parity_stage = [_]feebee.ShaderPipeStageInput{.{ .shader = .{
        .shader = nodal_src,
        .register_dest = .{ .kind = .channel, .index = 0 },
    } }};
    const parity_slots = [_]feebee.Register{.{ .kind = .channel, .index = 0 }};
    const parity_pipe = feebee.ShaderPipeInput{
        .stages = &parity_stage,
        .resolver = .{ .identity = &parity_slots },
    };
    var pipe_mesh = direct_mesh;
    pipe_mesh.shaders = .{ .mono_pipe = parity_pipe };
    const pipe_img = (try feebee.render(
        local_alloc,
        io,
        &.{cam_in},
        &.{pipe_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(pipe_img.slice);

    try std.testing.expectEqual(@as(usize, 4), pipe_img.dims[1]);
    for (direct_img.slice, pipe_img.slice) |expected, actual| {
        try std.testing.expectApproxEqAbs(expected, actual, sample_tol);
    }

    // 3. func_multi & tex_multi_f & tex_multi_u8 (up to 8 channels)
    const func_channels = [_]feebee.FuncChannel{
        .{ .builtin = .constant, .params = .{ .settings = .{ .constant = .{ .value = 0.2 } } } },
        .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 0.3 } } },
            .output_gain = 2.0,
            .output_offset = 0.1,
        },
        .{
            .builtin = .linear,
            .params = .{ .settings = .{ .linear = .{ .coeffs = .{ 0.4, 0.0, 0.0 } } } },
        },
        .{
            .builtin = .eggbox,
            .params = .{ .settings = .{ .eggbox = .{ .mean = 0.5, .contrast = 0.0 } } },
        },
    };
    const func_stages = [_]feebee.ShaderPipeStageInput{.{ .shader = .{
        .shader = .{ .func_multi = .{ .channels = &func_channels } },
        .register_dest = .{ .kind = .channel, .index = 0 },
    } }};
    const slots_4 = [_]feebee.Register{
        .{ .kind = .channel, .index = 0 },
        .{ .kind = .channel, .index = 1 },
        .{ .kind = .channel, .index = 2 },
        .{ .kind = .channel, .index = 3 },
    };
    var mf_cam = cam_in;
    mf_cam.render_format = .{ .multifield = 4 };
    var func_mesh = direct_mesh;
    func_mesh.shaders = .{ .multifield_pipe = .{
        .stages = &func_stages,
        .resolver = .{ .identity = &slots_4 },
    } };
    const func_img = (try feebee.render(
        local_alloc,
        io,
        &.{mf_cam},
        &.{func_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(func_img.slice);

    var func_fg: usize = 0;
    for (0..func_img.dims[3]) |yy| {
        for (0..func_img.dims[4]) |xx| {
            const c0 = func_img.get(&.{ 0, 0, 0, yy, xx });
            if (c0 > 0.199) {
                func_fg += 1;
                try std.testing.expectApproxEqAbs(@as(F, 0.2), c0, sample_tol);
                try std.testing.expectApproxEqAbs(
                    @as(F, 0.7),
                    func_img.get(&.{ 0, 0, 1, yy, xx }),
                    sample_tol,
                );
                try std.testing.expectApproxEqAbs(
                    @as(F, 0.4),
                    func_img.get(&.{ 0, 0, 2, yy, xx }),
                    sample_tol,
                );
                try std.testing.expectApproxEqAbs(
                    @as(F, 0.5),
                    func_img.get(&.{ 0, 0, 3, yy, xx }),
                    sample_tol,
                );
            }
        }
    }
    try std.testing.expect(func_fg > 0);

    var mf_tex = try feebee.TexDataDyn(F).init(local_alloc, 4, 2, 2);
    for (0..4) |ch| {
        for (0..2) |rr| {
            for (0..2) |cc| {
                mf_tex.setVal(ch, rr, cc, @as(F, @floatFromInt(ch + 1)) * 0.1);
            }
        }
    }
    const tex_uvs = try lm.NDArray(F).initFlat(local_alloc, &.{ nodes_num, 2 });
    @memset(tex_uvs.slice, 0.5);
    const tex_stages = [_]feebee.ShaderPipeStageInput{.{ .shader = .{
        .shader = .{ .tex_multi_f = .{
            .uvs = .{ .nodal = tex_uvs },
            .tex = mf_tex,
            .samp_cfg = .{ .sample = .nearest },
            .output_gain = 2.0,
            .output_offset = 0.05,
        } },
        .register_dest = .{ .kind = .channel, .index = 0 },
    } }};
    var tex_mesh = direct_mesh;
    tex_mesh.shaders = .{ .multifield_pipe = .{
        .stages = &tex_stages,
        .resolver = .{ .identity = &slots_4 },
    } };
    const tex_img = (try feebee.render(
        local_alloc,
        io,
        &.{mf_cam},
        &.{tex_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(tex_img.slice);

    var tex_fg: usize = 0;
    for (0..tex_img.dims[3]) |yy| {
        for (0..tex_img.dims[4]) |xx| {
            if (tex_img.get(&.{ 0, 0, 0, yy, xx }) > 0.249) {
                tex_fg += 1;
                for (0..4) |ch| {
                    const expected = @as(F, @floatFromInt(ch + 1)) * 0.2 + 0.05;
                    try std.testing.expectApproxEqAbs(
                        expected,
                        tex_img.get(&.{ 0, 0, ch, yy, xx }),
                        sample_tol,
                    );
                }
            }
        }
    }
    try std.testing.expect(tex_fg > 0);

    // 4. Shared world_reference & world_deformed geometry check
    try runSharedWorldGeometryCase(local_alloc, io, mesh, cam_in, config, sample_tol);

    // 5. Sum pipe gold comparison (frames 0 and last)
    const sum_gold_dir = try std.fmt.allocPrint(
        local_alloc,
        "{s}/shaderpipe_sum_quad4",
        .{support.basicGoldRoot()},
    );
    const sum_img = (try feebee.render(
        local_alloc,
        io,
        &.{cam_in},
        &.{mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(sum_img.slice);

    for ([_]usize{ 0, sum_img.dims[1] - 1 }) |ff| {
        const gold_path = try support.prepareBasicGold(
            local_alloc,
            io,
            sum_gold_dir,
            &sum_img,
            0,
            ff,
            0,
        );
        support.compareNDArrayToGold(
            local_alloc,
            io,
            &sum_img,
            0,
            ff,
            0,
            1,
            gold_path,
            support.rel_tol,
            support.abs_tol,
        ) catch |err| {
            try support.saveComparisonArtifactsFromResult(
                local_alloc,
                io,
                support.default_fails_root,
                "basic_shaderpipe/shaderpipe_sum_quad4",
                &sum_img,
                0,
                ff,
                0,
                gold_path,
                1,
            );
            try support.recordGoldFailure(err);
        };
    }

    // 6. IR greybody_band pipe gold comparison
    const ir_gold_dir = try std.fmt.allocPrint(
        local_alloc,
        "{s}/shaderpipe_ir_quad4",
        .{support.basicGoldRoot()},
    );
    var temperature = try luca.Field.initAlloc(local_alloc, 1, nodes_num, 1);
    for (0..nodes_num) |nn| {
        temperature.array.set(&.{ 0, nn, 0 }, 290.0 + @as(F, @floatFromInt(nn)) * 5.0);
    }
    const response: feebee.SpectralBandResponse = .{
        .wavelengths_m = &.{ 8.0e-6, 9.0e-6, 10.0e-6, 11.0e-6, 12.0e-6 },
        .response = &.{ 0.0, 1.0, 1.0, 1.0, 0.0 },
    };
    const radiance = try response.prepareRadianceLookup(local_alloc, 280.0, 340.0, 0.25);
    const speckle = try luca.imageio.loadImage(
        u8,
        1,
        local_alloc,
        io,
        "texture/speck128_mono_u8.bmp",
        .bmp,
    );
    const ir_stages = [_]feebee.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .nodal = .{ .field = temperature, .scaling = .none } },
            .register_dest = .{ .kind = .field, .index = 0 },
        } },
        .{ .shader = .{
            .shader = .{ .tex_u8 = .{
                .uvs = .{ .nodal = prepared.uvs.array },
                .tex = speckle,
                .samp_cfg = .{ .sample = .linear, .mode = .direct },
                .scaling = .{ .fixed = .{ 0.0, 255.0 } },
            } },
            .register_dest = .{ .kind = .channel, .index = 0 },
        } },
        .{ .grey_to_emissivity = .{
            .register_source = .{ .kind = .channel, .index = 0 },
            .register_dest = .{ .kind = .parameter, .index = 0 },
            .emissivity_at_black = 0.95,
            .emissivity_at_white = 0.55,
        } },
    };
    var ir_mesh = mesh;
    ir_mesh.shaders = .{ .ir_pipe = .{
        .stages = &ir_stages,
        .resolver = .{ .greybody_band = .{
            .temperature = .{ .kind = .field, .index = 0 },
            .emissivity = .{ .kind = .parameter, .index = 0 },
            .radiance = radiance,
        } },
    } };
    var ir_cam = cam_in;
    ir_cam.render_format = .ir;
    const ir_img = (try feebee.render(
        local_alloc,
        io,
        &.{ir_cam},
        &.{ir_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(ir_img.slice);

    for ([_]usize{ 0, ir_img.dims[1] - 1 }) |ff| {
        const gold_path = try support.prepareBasicGold(
            local_alloc,
            io,
            ir_gold_dir,
            &ir_img,
            0,
            ff,
            0,
        );
        support.compareNDArrayToGold(
            local_alloc,
            io,
            &ir_img,
            0,
            ff,
            0,
            1,
            gold_path,
            support.rel_tol,
            support.abs_tol,
        ) catch |err| {
            try support.saveComparisonArtifactsFromResult(
                local_alloc,
                io,
                support.default_fails_root,
                "basic_shaderpipe/shaderpipe_ir_quad4",
                &ir_img,
                0,
                ff,
                0,
                gold_path,
                1,
            );
            try support.recordGoldFailure(err);
        };
    }

    // 7. Expression resolver check
    const expr_stages = [_]feebee.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .func_rgb = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{
                    .value_rgb = .{ 0.2, 0.5, 0.8 },
                } } },
                .scaling = .none,
            } },
            .register_dest = .{ .kind = .channel, .index = 0 },
        } },
        .{ .shader = .{
            .shader = .{ .func_rgb = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{
                    .value_rgb = .{ 0.1, 0.2, 0.3 },
                } } },
                .scaling = .none,
            } },
            .register_dest = .{ .kind = .parameter, .index = 0 },
        } },
        .{ .shader = .{
            .shader = .{ .func = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{ .value = 2.0 } } },
                .scaling = .none,
            } },
            .register_dest = .{ .kind = .field, .index = 0 },
        } },
    };
    const expr_ops = [_]feebee.ResolverOp{
        .{ .load = .{ .kind = .channel, .index = 0 } },
        .{ .load = .{ .kind = .parameter, .index = 0 } },
        .multiply,
        .{ .load = .{ .kind = .channel, .index = 1 } },
        .{ .load = .{ .kind = .parameter, .index = 1 } },
        .multiply,
        .add,
        .{ .load = .{ .kind = .channel, .index = 2 } },
        .{ .load = .{ .kind = .parameter, .index = 2 } },
        .multiply,
        .add,
        .{ .load = .{ .kind = .field, .index = 0 } },
        .multiply,
        .{ .load = .{ .kind = .constant, .index = 0 } },
        .multiply,
        .{ .store = 0 },
    };
    var expr_mesh = mesh;
    expr_mesh.disp = null;
    expr_mesh.shaders = .{ .mono_pipe = .{
        .stages = &expr_stages,
        .resolver = .{ .expression = .{
            .operations = &expr_ops,
            .constants = &.{0.5},
        } },
    } };
    const expr_img = (try feebee.render(
        local_alloc,
        io,
        &.{cam_in},
        &.{expr_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer local_alloc.free(expr_img.slice);

    var expr_found = false;
    for (expr_img.slice) |px| {
        if (px < 0.35) {
            continue;
        }
        try std.testing.expectApproxEqAbs(@as(F, 0.36), px, sample_tol);
        expr_found = true;
    }
    try std.testing.expect(expr_found);
}

fn runSharedWorldGeometryCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    mesh: feebee.MeshInput,
    camera_mono: feebee.CameraInput,
    config: feebee.RenderConfig,
    tolerance: F,
) !void {
    const ref_shader: feebee.ShaderMonoInput = .{ .func = .{
        .coord_mode = .world_reference,
        .builtin = .linear,
        .params = .{ .settings = .{ .linear = .{ .coeffs = .{ 0.5, 20.0, -10.0 } } } },
        .scaling = .none,
    } };
    const def_shader: feebee.ShaderMonoInput = .{ .func = .{
        .coord_mode = .world_deformed,
        .builtin = .linear,
        .params = .{ .settings = .{ .linear = .{ .coeffs = .{ 0.25, -10.0, 20.0 } } } },
        .scaling = .none,
    } };

    var direct_mesh = mesh;
    direct_mesh.shaders = .{ .mono_direct = ref_shader };
    const ref_img = (try feebee.render(
        allocator,
        io,
        &.{camera_mono},
        &.{direct_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer allocator.free(ref_img.slice);

    direct_mesh.shaders = .{ .mono_direct = def_shader };
    const def_img = (try feebee.render(
        allocator,
        io,
        &.{camera_mono},
        &.{direct_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer allocator.free(def_img.slice);

    const stages = [_]feebee.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .func = ref_shader.func },
            .register_dest = .{ .kind = .channel, .index = 0 },
        } },
        .{ .shader = .{
            .shader = .{ .func = ref_shader.func },
            .register_dest = .{ .kind = .channel, .index = 1 },
        } },
        .{ .shader = .{
            .shader = .{ .func = def_shader.func },
            .register_dest = .{ .kind = .channel, .index = 2 },
        } },
    };
    const regs = [_]feebee.Register{
        .{ .kind = .channel, .index = 0 },
        .{ .kind = .channel, .index = 1 },
        .{ .kind = .channel, .index = 2 },
    };
    var pipe_mesh = mesh;
    pipe_mesh.shaders = .{ .mono_pipe = .{
        .stages = &stages,
        .resolver = .{ .sum = &regs },
    } };
    const pipe_img = (try feebee.render(
        allocator,
        io,
        &.{camera_mono},
        &.{pipe_mesh},
        config,
        null,
    )) orelse return error.NoResult;
    defer allocator.free(pipe_img.slice);

    var varied: usize = 0;
    for (ref_img.slice, def_img.slice, pipe_img.slice) |ref_v, def_v, actual| {
        try std.testing.expectApproxEqAbs(2.0 * ref_v + def_v, actual, tolerance);
        if (@abs(ref_v - def_v) > 0.01) {
            varied += 1;
        }
    }
    try std.testing.expect(varied > 0);
}
