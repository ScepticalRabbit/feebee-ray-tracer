// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const types = @import("types.zig");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const MeshGeomFrame = struct {
    mesh_type: luca.MeshType,
    elem_count: usize,
    elem_coords: []const F,
};

pub const MeshStatic = struct {
    mesh_type: luca.MeshType,
    normals: luca.NormalStatic,
    material: types.Material,
    bvh: types.MeshBvh,
    coords_orig: luca.Coords,
    connect: luca.Connect,
    disp: ?luca.Field,
    shaders: luca.shadertypes.MeshShaderSetStatic,
    multifield_channels: u8 = 1,
    needs_coords_ref: bool = false,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn validateInputs(
    cam_inps: []const types.CameraInput,
    meshes: []const types.MeshInput,
    config: types.RenderConfig,
) !void {
    if (cam_inps.len == 0) {
        return error.NoCameras;
    }
    if (meshes.len == 0) {
        return error.NoMeshes;
    }
    if (!std.math.isFinite(config.ambient_refractive_index) or
        config.ambient_refractive_index <= 0.0)
    {
        return error.InvalidAmbientRefractiveIndex;
    }
    if (config.save_strategy == .disk or config.save_strategy == .both) {
        try luca.imageio.validateOutputNameFormat(config.output_name_format);
    }

    for (cam_inps) |cam| {
        if (cam.pixels_num[0] == 0 or cam.pixels_num[1] == 0) {
            return error.InvalidCameraPixels;
        }
        if (!std.math.isFinite(cam.pixels_size[0]) or cam.pixels_size[0] <= 0.0 or
            !std.math.isFinite(cam.pixels_size[1]) or cam.pixels_size[1] <= 0.0)
        {
            return error.InvalidCameraPixelSize;
        }
        if (!std.math.isFinite(cam.focal_length) or cam.focal_length <= 0.0) {
            return error.InvalidCameraFocalLength;
        }
        if (cam.render_format.channels() == 0 or
            cam.render_format.channels() > luca.max_channels)
        {
            return error.InvalidChannelCount;
        }

        switch (cam.mode) {
            .ray_cast => |opts| {
                if (opts.sub_sample == 0) {
                    return error.InvalidSubSample;
                }
            },
            .ray_trace => |opts| {
                if (cam.render_format == .multifield) {
                    return error.MultifieldRequiresRayCast;
                }
                if (opts.samples == 0 or opts.min_samples == 0 or
                    opts.min_samples > opts.samples)
                {
                    return error.InvalidSampleCount;
                }
                if (!std.math.isFinite(opts.adaptive_error_threshold) or
                    opts.adaptive_error_threshold < 0.0)
                {
                    return error.InvalidAdaptiveThreshold;
                }
                if (opts.max_depth == 0) {
                    return error.InvalidMaxDepth;
                }
                if (opts.thin_lens) |lens| {
                    if (!std.math.isFinite(lens.aperture_radius) or
                        lens.aperture_radius < 0.0 or
                        !std.math.isFinite(lens.focus_dist) or
                        lens.focus_dist <= 0.0)
                    {
                        return error.InvalidThinLens;
                    }
                }
            },
        }
    }

    for (meshes) |mesh| {
        const elems_num = mesh.connect.getElemsNum();
        if (elems_num == 0) {
            return error.InvalidMesh;
        }
        if (mesh.connect.getNodesPerElem() != mesh.mesh_type.getNodesNum()) {
            return error.InvalidMesh;
        }
        const resolved = try types.resolveMeshBvh(
            mesh.bvh,
            mesh.mesh_type.isCurved(),
        );
        if (!buildconfig.enable_tinybvh and resolved == .tinybvh) {
            return error.TinyBvhDisabled;
        }
        if (resolved == .tinybvh and mesh.mesh_type != .tri3) {
            return error.TinyBvhOnlySupportsTri3;
        }
        switch (mesh.material) {
            .refractive => |refr| {
                if (!std.math.isFinite(refr.refractive_index) or
                    refr.refractive_index <= 0.0)
                {
                    return error.InvalidMesh;
                }
                if (!std.math.isFinite(refr.thickness) or refr.thickness <= 0.0) {
                    return error.InvalidMesh;
                }
                if (refr.priority < 0) {
                    return error.InvalidMesh;
                }
            },
            else => {},
        }
    }
}

pub fn collectActiveRoles(
    cam_inps: []const types.CameraInput,
) luca.shadertypes.ActiveShaderRoles {
    var roles = luca.shadertypes.ActiveShaderRoles.empty;
    for (cam_inps) |cam| {
        roles.insert(std.meta.activeTag(cam.render_format));
    }
    return roles;
}

pub fn maxMultifieldChannels(cam_inps: []const types.CameraInput) u8 {
    var max_ch: u8 = 1;
    for (cam_inps) |cam| {
        switch (cam.render_format) {
            .multifield => |count| max_ch = @max(max_ch, count),
            else => {},
        }
    }
    return max_ch;
}

pub fn countFrames(
    meshes: []const types.MeshInput,
    cam_inps: []const types.CameraInput,
) usize {
    var num_frames: usize = 1;
    for (meshes) |mesh| {
        if (mesh.disp) |field| {
            num_frames = @max(num_frames, field.getTimeN());
        }
        for (cam_inps) |cam| {
            const role = std.meta.activeTag(cam.render_format);
            const selected = luca.shaderops.selectShader(
                luca.ShaderMonoInput,
                luca.ShaderPipeInput,
                &mesh.shaders,
                role,
            ) orelse continue;
            switch (selected) {
                .direct => |shader| switch (shader.*) {
                    .nodal => |nodal| {
                        num_frames = @max(num_frames, nodal.field.getTimeN());
                    },
                    .elem => |elem| {
                        num_frames = @max(num_frames, elem.field.getTimeN());
                    },
                    else => {},
                },
                .pipe => |pipe| {
                    for (pipe.stages) |stage| {
                        switch (stage) {
                            .shader => |src| switch (src.shader) {
                                .nodal => |nodal| {
                                    num_frames = @max(num_frames, nodal.field.getTimeN());
                                },
                                .elem => |elem| {
                                    num_frames = @max(num_frames, elem.field.getTimeN());
                                },
                                else => {},
                            },
                            else => {},
                        }
                    }
                },
            }
        }
    }
    return num_frames;
}

pub fn countMaxChannels(cam_inps: []const types.CameraInput) u8 {
    var max_ch: u8 = 0;
    for (cam_inps) |cam| {
        max_ch = @max(max_ch, cam.render_format.channels());
    }
    return max_ch;
}

pub fn createMeshStaticFromInput(
    static_alloc: std.mem.Allocator,
    mesh_input: *const types.MeshInput,
    active_roles: luca.shadertypes.ActiveShaderRoles,
    multifield_channels: u8,
) !MeshStatic {
    var shaders: luca.shadertypes.MeshShaderSetStatic = .{};
    var needs_coords_ref = false;

    if (active_roles.contains(.mono)) {
        if (mesh_input.shaders.mono_direct) |shader| {
            const st = try createShaderMonoStatic(static_alloc, shader, mesh_input);
            shaders.mono = .{ .direct = st };
            needs_coords_ref = needs_coords_ref or monoNeedsCoordsRef(&st);
        } else if (mesh_input.shaders.mono_pipe) |pipe| {
            const st = try createShaderPipeStatic(static_alloc, pipe, mesh_input);
            shaders.mono = .{ .pipe = st };
            needs_coords_ref = needs_coords_ref or pipeNeedsCoordsRef(&st);
        }
    }
    if (active_roles.contains(.ir)) {
        if (mesh_input.shaders.ir_direct) |shader| {
            const st = try createShaderMonoStatic(static_alloc, shader, mesh_input);
            shaders.ir = .{ .direct = st };
            needs_coords_ref = needs_coords_ref or monoNeedsCoordsRef(&st);
        } else if (mesh_input.shaders.ir_pipe) |pipe| {
            const st = try createShaderPipeStatic(static_alloc, pipe, mesh_input);
            shaders.ir = .{ .pipe = st };
            needs_coords_ref = needs_coords_ref or pipeNeedsCoordsRef(&st);
        }
    }
    if (active_roles.contains(.rgb)) {
        if (mesh_input.shaders.rgb_pipe) |pipe| {
            const st = try createShaderPipeStatic(static_alloc, pipe, mesh_input);
            shaders.rgb = st;
            needs_coords_ref = needs_coords_ref or pipeNeedsCoordsRef(&st);
        }
    }
    if (active_roles.contains(.multifield)) {
        if (mesh_input.shaders.multifield_pipe) |pipe| {
            const st = try createShaderPipeStatic(static_alloc, pipe, mesh_input);
            shaders.multifield = st;
            needs_coords_ref = needs_coords_ref or pipeNeedsCoordsRef(&st);
        }
    }

    const normals = try luca.normals.createNormalStaticFromInput(
        static_alloc,
        mesh_input.normals,
        &mesh_input.connect,
    );

    return .{
        .mesh_type = mesh_input.mesh_type,
        .normals = normals,
        .material = mesh_input.material,
        .bvh = mesh_input.bvh,
        .coords_orig = mesh_input.coords,
        .connect = mesh_input.connect,
        .disp = mesh_input.disp,
        .shaders = shaders,
        .multifield_channels = multifield_channels,
        .needs_coords_ref = needs_coords_ref,
    };
}

pub fn calcFrameCoords(
    frame_alloc: std.mem.Allocator,
    mesh_static: *const MeshStatic,
    frame_idx: usize,
) !luca.Coords {
    const disp_field = mesh_static.disp orelse return mesh_static.coords_orig;
    const nodes_num = mesh_static.coords_orig.getNodesNum();
    var coords_def = try luca.Coords.initAlloc(frame_alloc, nodes_num);
    const safe_frame = @min(frame_idx, disp_field.getTimeN() - 1);

    for (0..nodes_num) |nn| {
        const dx = disp_field.array.get(&[_]usize{ safe_frame, nn, 0 });
        const dy = disp_field.array.get(&[_]usize{ safe_frame, nn, 1 });
        const dz = disp_field.array.get(&[_]usize{ safe_frame, nn, 2 });
        coords_def.mat.set(nn, 0, mesh_static.coords_orig.x(nn) + dx);
        coords_def.mat.set(nn, 1, mesh_static.coords_orig.y(nn) + dy);
        coords_def.mat.set(nn, 2, mesh_static.coords_orig.z(nn) + dz);
    }
    return coords_def;
}

/// Gather node coordinates into flat `[elem][local_node][3]` for BVH construction.
pub fn gatherFrameElemCoords(
    frame_alloc: std.mem.Allocator,
    coords_frame: *const luca.Coords,
    connect: *const luca.Connect,
) ![]F {
    const elems_num = connect.getElemsNum();
    const nodes_per_elem = connect.getNodesPerElem();
    const out = try frame_alloc.alloc(F, elems_num * nodes_per_elem * 3);

    for (0..elems_num) |ee| {
        const elem_nodes = connect.getElem(ee);
        const elem_base = ee * nodes_per_elem * 3;
        for (0..nodes_per_elem) |nn| {
            const node_idx = elem_nodes[nn];
            const dst = elem_base + nn * 3;
            out[dst + 0] = coords_frame.x(node_idx);
            out[dst + 1] = coords_frame.y(node_idx);
            out[dst + 2] = coords_frame.z(node_idx);
        }
    }
    return out;
}

/// Compute per-element shading normals in BVH leaf order (`elem_order`) using
/// `luca.normals`. Returns an empty slice when `normals` does not require
/// node accumulation (`.none`, `.exact`).
/// Layout when non-empty: `[elem][3][local_node]` (matches `luca.normals` output).
pub fn prepareNormalsForElemOrder(
    frame_alloc: std.mem.Allocator,
    mesh_type: luca.MeshType,
    normals: luca.NormalStatic,
    coords_frame: *const luca.Coords,
    connect: *const luca.Connect,
    elem_order: []const u32,
) ![]F {
    switch (normals) {
        .none, .exact => return &.{},
        .avg, .angle_avg => {},
    }

    const elems_num = connect.getElemsNum();
    const nodes_per_elem = mesh_type.getNodesNum();
    const orig_inds = try frame_alloc.alloc(usize, elems_num);
    defer frame_alloc.free(orig_inds);
    if (elem_order.len == 0) {
        for (0..elems_num) |ii| {
            orig_inds[ii] = ii;
        }
    } else if (elem_order.len == elems_num) {
        for (elem_order, 0..) |orig_u32, ii| {
            const orig_idx: usize = @intCast(orig_u32);
            if (orig_idx >= elems_num) {
                return error.InvalidElemOrder;
            }
            orig_inds[ii] = orig_idx;
        }
    } else {
        return error.InvalidElemOrder;
    }

    var prep_normals = try lm.NDArray(F).initFlat(
        frame_alloc,
        &.{ elems_num, 3, nodes_per_elem },
    );
    defer prep_normals.deinit(frame_alloc);

    switch (mesh_type) {
        .tri3 => try luca.normals.prepNormalsInto(
            .tri3,
            frame_alloc,
            coords_frame,
            connect,
            orig_inds,
            normals,
            &prep_normals,
        ),
        .tri3opt => try luca.normals.prepNormalsInto(
            .tri3opt,
            frame_alloc,
            coords_frame,
            connect,
            orig_inds,
            normals,
            &prep_normals,
        ),
        .quad4 => try luca.normals.prepNormalsInto(
            .quad4,
            frame_alloc,
            coords_frame,
            connect,
            orig_inds,
            normals,
            &prep_normals,
        ),
        .tri6 => try luca.normals.prepNormalsInto(
            .tri6,
            frame_alloc,
            coords_frame,
            connect,
            orig_inds,
            normals,
            &prep_normals,
        ),
        .quad8 => try luca.normals.prepNormalsInto(
            .quad8,
            frame_alloc,
            coords_frame,
            connect,
            orig_inds,
            normals,
            &prep_normals,
        ),
        .quad9 => try luca.normals.prepNormalsInto(
            .quad9,
            frame_alloc,
            coords_frame,
            connect,
            orig_inds,
            normals,
            &prep_normals,
        ),
    }

    return prep_normals.slice;
}

/// Prepare `luca.shadertypes.MeshShaderSetPrepared` gathered in BVH leaf order
/// (`elem_order`) for a single frame. All allocations come from `frame_alloc` (arena).
pub fn prepareShadersForElemOrder(
    frame_alloc: std.mem.Allocator,
    mesh_static: *const MeshStatic,
    elem_order: []const u32,
    frame_idx: usize,
) !luca.shadertypes.MeshShaderSetPrepared {
    const coords_ref_opt: ?lm.NDArray(F) = if (mesh_static.needs_coords_ref)
        try gatherCoordsForOrder(
            frame_alloc,
            &mesh_static.coords_orig,
            &mesh_static.connect,
            elem_order,
        )
    else
        null;

    const hit_geom = luca.meshhit.MeshHitGeomPrepared{
        .coords_ref = coords_ref_opt,
    };

    var out: luca.shadertypes.MeshShaderSetPrepared = .{};
    if (mesh_static.shaders.mono) |*exec| {
        out.mono = try prepareExec(
            frame_alloc,
            exec,
            &mesh_static.connect,
            elem_order,
            frame_idx,
            1,
            hit_geom,
        );
    }
    if (mesh_static.shaders.ir) |*exec| {
        out.ir = try prepareExec(
            frame_alloc,
            exec,
            &mesh_static.connect,
            elem_order,
            frame_idx,
            1,
            hit_geom,
        );
    }
    if (mesh_static.shaders.rgb) |*pipe| {
        out.rgb = try preparePipe(
            frame_alloc,
            pipe,
            &mesh_static.connect,
            elem_order,
            frame_idx,
            3,
            hit_geom,
        );
    }
    if (mesh_static.shaders.multifield) |*pipe| {
        out.multifield = try preparePipe(
            frame_alloc,
            pipe,
            &mesh_static.connect,
            elem_order,
            frame_idx,
            mesh_static.multifield_channels,
            hit_geom,
        );
    }
    return out;
}

// --------------------------------------------------------------------------------------
// Private Helpers: Static Shader Preparation
// --------------------------------------------------------------------------------------

fn createNodalStatic(input: luca.NodalInput) luca.shadertypes.NodalStatic {
    const scale_all = input.scale_over == .over_frames or input.scaling == .fixed;
    const bounds: luca.imageops.ScalingParams = if (scale_all)
        luca.imageops.getScalingParamsNDArray(&input.field.array, null, input.scaling)
    else
        .{ .min = 0.0, .range = 1.0 };
    const factors = luca.imageops.getScaleFactors(input.scaling, null, bounds);
    return .{
        .field = input.field,
        .output_gain = input.output_gain,
        .output_offset = input.output_offset,
        .scaling = input.scaling,
        .scale_over = input.scale_over,
        .scale_mul = factors.mul * input.output_gain,
        .scale_add = factors.add * input.output_gain + input.output_offset,
    };
}

fn createElemStatic(input: luca.ElemInput) luca.shadertypes.ElemStatic {
    const scale_all = input.scale_over == .over_frames or input.scaling == .fixed;
    const bounds: luca.imageops.ScalingParams = if (scale_all)
        luca.imageops.getScalingParamsNDArray(&input.field.array, null, input.scaling)
    else
        .{ .min = 0.0, .range = 1.0 };
    const factors = luca.imageops.getScaleFactors(input.scaling, null, bounds);
    return .{
        .field = input.field,
        .output_gain = input.output_gain,
        .output_offset = input.output_offset,
        .scaling = input.scaling,
        .scale_over = input.scale_over,
        .scale_mul = factors.mul * input.output_gain,
        .scale_add = factors.add * input.output_gain + input.output_offset,
    };
}

fn createTexStatic(
    comptime T: type,
    comptime C: usize,
    alloc: std.mem.Allocator,
    input: luca.TexInput(luca.TexDataFix(T, C)),
    connect: *const luca.Connect,
    coords_num: usize,
) !luca.shadertypes.TexStatic(T, C) {
    const bounds = luca.imageops.getScalingParamsTex(T, C, &input.tex, input.scaling);
    const factors = luca.imageops.getScaleFactors(input.scaling, null, bounds);
    return .{
        .elem_uvs = try luca.createUVStaticFromInput(
            alloc,
            input.uvs,
            connect,
            coords_num,
        ),
        .tex = input.tex,
        .samp_cfg = input.samp_cfg,
        .output_gain = input.output_gain,
        .output_offset = input.output_offset,
        .scaling = input.scaling,
        .scale_mul = factors.mul * input.output_gain,
        .scale_add = factors.add * input.output_gain + input.output_offset,
    };
}

fn createTexMultiStatic(
    comptime T: type,
    alloc: std.mem.Allocator,
    input: luca.TexInput(luca.TexDataDyn(T)),
    connect: *const luca.Connect,
    coords_num: usize,
) !luca.shadertypes.TexMultiStatic(F) {
    try luca.validatearrays.checkTexMultiLayout(input.tex);
    const elem_uvs = try luca.createUVStaticFromInput(
        alloc,
        input.uvs,
        connect,
        coords_num,
    );

    const float_tex: luca.TexDataDyn(F) = if (comptime T == F) input.tex else blk: {
        const src = &input.tex.array;
        const channels = src.dims[0];
        const rows = input.tex.rows_num;
        const cols = input.tex.cols_num;
        const dst = try luca.TexDataDyn(F).init(alloc, channels, rows, cols);
        for (0..channels) |cc| {
            for (0..rows) |rr| {
                const src_start = src.subBase2(cc, rr);
                const dst_start = dst.array.subBase2(cc, rr);
                for (0..cols) |kk| {
                    dst.array.slice[dst_start + kk] =
                        @floatFromInt(src.slice[src_start + kk]);
                }
            }
        }
        break :blk dst;
    };

    const bounds = luca.imageops.getScalingParamsTex(
        F,
        null,
        &float_tex,
        input.scaling,
    );
    const factors = luca.imageops.getScaleFactors(input.scaling, null, bounds);
    return .{
        .elem_uvs = elem_uvs,
        .tex = float_tex,
        .samp_cfg = input.samp_cfg,
        .output_gain = input.output_gain,
        .output_offset = input.output_offset,
        .scaling = input.scaling,
        .scale_mul = factors.mul * input.output_gain,
        .scale_add = factors.add * input.output_gain + input.output_offset,
    };
}

fn createSpeckleStatic(
    alloc: std.mem.Allocator,
    input: luca.SpeckleInput,
    mesh_input: *const types.MeshInput,
) !*luca.shadertypes.SpeckleStatic {
    const params = try luca.speckleparams.resolveForMesh(
        input.params,
        mesh_input.mesh_type,
        &mesh_input.coords,
        &mesh_input.connect,
        input.uvs,
    );
    const payload = try alloc.create(luca.shadertypes.SpeckleStatic);
    payload.resources = try luca.speckleparams.initResources(alloc, params);
    payload.elem_uvs = try luca.createUVStaticFromInput(
        alloc,
        input.uvs,
        &mesh_input.connect,
        mesh_input.coords.getNodesNum(),
    );
    payload.output_gain = input.output_gain;
    payload.output_offset = input.output_offset;
    payload.bits = input.bits;
    payload.scaling = input.scaling;
    return payload;
}

fn createFuncStatic(
    alloc: std.mem.Allocator,
    input: luca.FuncInput,
    connect: *const luca.Connect,
    coords_num: usize,
) !luca.shadertypes.FuncStatic {
    const factors = luca.imageops.getScaleFactors(
        input.scaling,
        null,
        .{ .min = 0.0, .range = 1.0 },
    );
    const elem_uvs: ?lm.NDArray(F) = if (input.coord_mode == .uv)
        try luca.createUVStaticFromInput(
            alloc,
            input.uvs orelse return error.MissingUVsForFuncShader,
            connect,
            coords_num,
        )
    else
        null;
    return .{
        .elem_uvs = elem_uvs,
        .coord_mode = input.coord_mode,
        .builtin = input.builtin,
        .params = luca.shaderfunc.normFuncShaderParams(input.builtin, input.params),
        .output_gain = input.output_gain,
        .output_offset = input.output_offset,
        .scaling = input.scaling,
        .scale_mul = factors.mul * input.output_gain,
        .scale_add = factors.add * input.output_gain + input.output_offset,
        .needs_normal = input.builtin == .lambertian_normal_z,
    };
}

fn createFuncMultiStatic(
    alloc: std.mem.Allocator,
    input: luca.FuncMultiInput,
    connect: *const luca.Connect,
    coords_num: usize,
) !luca.shadertypes.FuncStatic {
    const channels = try alloc.alloc(
        luca.shadertypes.FuncChannelPrepared,
        input.channels.len,
    );
    var needs_normal = false;
    for (input.channels, 0..) |ch, cc| {
        const factors = luca.imageops.getScaleFactors(
            ch.scaling,
            null,
            .{ .min = 0.0, .range = 1.0 },
        );
        channels[cc] = .{
            .builtin = ch.builtin,
            .params = luca.shaderfunc.normFuncShaderParams(ch.builtin, ch.params),
            .scale_mul = factors.mul * ch.output_gain,
            .scale_add = factors.add * ch.output_gain + ch.output_offset,
        };
        needs_normal = needs_normal or ch.builtin == .lambertian_normal_z;
    }
    const elem_uvs: ?lm.NDArray(F) = if (input.coord_mode == .uv)
        try luca.createUVStaticFromInput(
            alloc,
            input.uvs orelse return error.MissingUVsForFuncShader,
            connect,
            coords_num,
        )
    else
        null;
    return .{
        .elem_uvs = elem_uvs,
        .coord_mode = input.coord_mode,
        .channels = channels,
        .needs_normal = needs_normal,
    };
}

fn createShaderMonoStatic(
    alloc: std.mem.Allocator,
    input: luca.ShaderMonoInput,
    mesh_input: *const types.MeshInput,
) !luca.shadertypes.ShaderMonoStatic {
    const connect = &mesh_input.connect;
    const coords_num = mesh_input.coords.getNodesNum();
    return switch (input) {
        .nodal => |nn| .{ .nodal = createNodalStatic(nn) },
        .elem => |ee| .{ .elem = createElemStatic(ee) },
        .tex_u8 => |tt| .{
            .tex_u8 = try createTexStatic(u8, 1, alloc, tt, connect, coords_num),
        },
        .tex_u16 => |tt| .{
            .tex_u16 = try createTexStatic(u16, 1, alloc, tt, connect, coords_num),
        },
        .tex_f => |tt| .{
            .tex_f = try createTexStatic(F, 1, alloc, tt, connect, coords_num),
        },
        .func => |ff| .{
            .func = try createFuncStatic(alloc, ff, connect, coords_num),
        },
        .speckle => |ss| .{
            .speckle = try createSpeckleStatic(alloc, ss, mesh_input),
        },
    };
}

fn createPipeSourceStatic(
    alloc: std.mem.Allocator,
    input: luca.PipeSourceInput,
    mesh_input: *const types.MeshInput,
) !luca.shadertypes.PipeSourceStatic {
    const connect = &mesh_input.connect;
    const coords_num = mesh_input.coords.getNodesNum();
    return switch (input) {
        .nodal => |nn| .{ .nodal = createNodalStatic(nn) },
        .elem => |ee| .{ .elem = createElemStatic(ee) },
        .tex_u8 => |tt| .{
            .tex_u8 = try createTexStatic(u8, 1, alloc, tt, connect, coords_num),
        },
        .tex_u16 => |tt| .{
            .tex_u16 = try createTexStatic(u16, 1, alloc, tt, connect, coords_num),
        },
        .tex_f => |tt| .{
            .tex_f = try createTexStatic(F, 1, alloc, tt, connect, coords_num),
        },
        .tex_rgb_u8 => |tt| .{
            .tex_rgb_u8 = try createTexStatic(u8, 3, alloc, tt, connect, coords_num),
        },
        .tex_rgb_u16 => |tt| .{
            .tex_rgb_u16 = try createTexStatic(u16, 3, alloc, tt, connect, coords_num),
        },
        .tex_rgb_f => |tt| .{
            .tex_rgb_f = try createTexStatic(F, 3, alloc, tt, connect, coords_num),
        },
        .tex_multi_u8 => |tt| .{
            .tex_multi_f = try createTexMultiStatic(u8, alloc, tt, connect, coords_num),
        },
        .tex_multi_u16 => |tt| .{
            .tex_multi_f = try createTexMultiStatic(u16, alloc, tt, connect, coords_num),
        },
        .tex_multi_f => |tt| .{
            .tex_multi_f = try createTexMultiStatic(F, alloc, tt, connect, coords_num),
        },
        .func => |ff| .{
            .func = try createFuncStatic(alloc, ff, connect, coords_num),
        },
        .func_rgb => |ff| .{
            .func_rgb = try createFuncStatic(alloc, ff, connect, coords_num),
        },
        .func_multi => |ff| .{
            .func_multi = try createFuncMultiStatic(alloc, ff, connect, coords_num),
        },
        .speckle => |ss| .{
            .speckle = try createSpeckleStatic(alloc, ss, mesh_input),
        },
    };
}

fn createShaderPipeStatic(
    alloc: std.mem.Allocator,
    pipe: luca.ShaderPipeInput,
    mesh_input: *const types.MeshInput,
) !luca.shadertypes.ShaderPipeStatic {
    const stages = try alloc.alloc(
        luca.shadertypes.ShaderPipeStageStatic,
        pipe.stages.len,
    );
    for (pipe.stages, 0..) |stage, si| {
        stages[si] = switch (stage) {
            .shader => |src| .{ .shader = .{
                .shader = try createPipeSourceStatic(alloc, src.shader, mesh_input),
                .register_dest = src.register_dest,
                .channels = switch (src.shader) {
                    .nodal => |nn| @intCast(nn.field.getFieldsN()),
                    .elem => |ee| @intCast(ee.field.getFieldsN()),
                    .tex_rgb_u8, .tex_rgb_u16, .tex_rgb_f, .func_rgb => 3,
                    .tex_multi_u8 => |tt| @intCast(tt.tex.array.dims[0]),
                    .tex_multi_u16 => |tt| @intCast(tt.tex.array.dims[0]),
                    .tex_multi_f => |tt| @intCast(tt.tex.array.dims[0]),
                    .func_multi => |ff| @intCast(ff.channels.len),
                    else => 1,
                },
            } },
            .grey_to_emissivity => |mm| .{
                .grey_to_emissivity = luca.shadertypes.GreyToEmissivityPrepared.init(mm),
            },
            .clamp => |cc| .{ .clamp = cc },
            .affine_map => |mm| .{ .affine_map = mm },
            .lut_map => |mm| .{ .lut_map = luca.shadertypes.LUTMapPrepared.init(mm) },
            .blend => |mm| .{ .blend = luca.shadertypes.BlendPrepared.init(mm) },
            .normalise => |mm| .{ .normalise = mm },
        };
    }

    return .{
        .stages = stages,
        .resolver = try luca.shaderpipe.createResolverPreparedFromInput(
            alloc,
            pipe.resolver,
        ),
        .constants = pipe.constants,
    };
}

fn monoNeedsCoordsRef(shader: *const luca.shadertypes.ShaderMonoStatic) bool {
    return switch (shader.*) {
        .func => |ff| ff.coord_mode == .world_reference,
        else => false,
    };
}

fn pipeNeedsCoordsRef(pipe: *const luca.shadertypes.ShaderPipeStatic) bool {
    for (pipe.stages) |stage| {
        switch (stage) {
            .shader => |src| switch (src.shader) {
                .func, .func_rgb, .func_multi => |ff| {
                    if (ff.coord_mode == .world_reference) {
                        return true;
                    }
                },
                else => {},
            },
            else => {},
        }
    }
    return false;
}

// --------------------------------------------------------------------------------------
// Private Helpers: Per-Frame Leaf-Order Shader Preparation
// --------------------------------------------------------------------------------------

fn elemAtOrder(elem_order: []const u32, pos: usize) usize {
    return if (elem_order.len > 0) @intCast(elem_order[pos]) else pos;
}

fn gatherCoordsForOrder(
    frame_alloc: std.mem.Allocator,
    coords: *const luca.Coords,
    connect: *const luca.Connect,
    elem_order: []const u32,
) !lm.NDArray(F) {
    const elems_num = connect.getElemsNum();
    const nodes_per_elem = connect.getNodesPerElem();
    var out = try lm.NDArray(F).initFlat(
        frame_alloc,
        &.{ elems_num, 3, nodes_per_elem },
    );
    for (0..elems_num) |pp| {
        const coord_inds = connect.getElem(elemAtOrder(elem_order, pp));
        for (0..nodes_per_elem) |nn| {
            const node_idx = coord_inds[nn];
            out.set(&[_]usize{ pp, 0, nn }, coords.x(node_idx));
            out.set(&[_]usize{ pp, 1, nn }, coords.y(node_idx));
            out.set(&[_]usize{ pp, 2, nn }, coords.z(node_idx));
        }
    }
    return out;
}

fn gatherElemUVsForOrder(
    frame_alloc: std.mem.Allocator,
    static_uvs: *const lm.NDArray(F),
    elem_order: []const u32,
) !lm.NDArray(F) {
    const elems_num = static_uvs.dims[0];
    const nodes_per_elem = static_uvs.dims[2];
    const elem_stride = 2 * nodes_per_elem;
    if (elem_order.len == 0) {
        return static_uvs.*;
    }
    var out = try lm.NDArray(F).initFlat(
        frame_alloc,
        &.{ elems_num, 2, nodes_per_elem },
    );
    for (0..elems_num) |pp| {
        const src_base = elemAtOrder(elem_order, pp) * elem_stride;
        const dst_base = pp * elem_stride;
        @memcpy(
            out.slice[dst_base .. dst_base + elem_stride],
            static_uvs.slice[src_base .. src_base + elem_stride],
        );
    }
    return out;
}

fn prepareNodal(
    frame_alloc: std.mem.Allocator,
    nodal: *const luca.shadertypes.NodalStatic,
    connect: *const luca.Connect,
    elem_order: []const u32,
    frame_idx: usize,
) !luca.shadertypes.NodalPrepared {
    const elems_num = connect.getElemsNum();
    const comps_num = nodal.field.getFieldsN();
    const nodes_per_elem = connect.getNodesPerElem();
    const safe_frame = @min(frame_idx, nodal.field.getTimeN() - 1);

    var scale_mul = nodal.scale_mul;
    var scale_add = nodal.scale_add;
    if (nodal.scale_over == .within_frames and
        (nodal.scaling == .auto or nodal.scaling == .frac))
    {
        const bounds = luca.imageops.getScalingParamsNDArray(
            &nodal.field.array,
            safe_frame,
            nodal.scaling,
        );
        const factors = luca.imageops.getScaleFactors(nodal.scaling, null, bounds);
        scale_mul = factors.mul * nodal.output_gain;
        scale_add = factors.add * nodal.output_gain + nodal.output_offset;
    }

    var elem_field = try lm.NDArray(F).initFlat(
        frame_alloc,
        &.{ elems_num, comps_num, nodes_per_elem },
    );
    for (0..elems_num) |pp| {
        const coord_inds = connect.getElem(elemAtOrder(elem_order, pp));
        for (0..comps_num) |cc| {
            for (0..nodes_per_elem) |nn| {
                const val = nodal.field.array.get(
                    &[_]usize{ safe_frame, coord_inds[nn], cc },
                );
                elem_field.set(&[_]usize{ pp, cc, nn }, val);
            }
        }
    }

    return .{
        .elem_field = elem_field,
        .output_gain = nodal.output_gain,
        .output_offset = nodal.output_offset,
        .scaling = nodal.scaling,
        .scale_over = nodal.scale_over,
        .scale_mul = scale_mul,
        .scale_add = scale_add,
    };
}

fn prepareElem(
    frame_alloc: std.mem.Allocator,
    elem: *const luca.shadertypes.ElemStatic,
    elem_order: []const u32,
    frame_idx: usize,
) !luca.shadertypes.ElemPrepared {
    const elems_num = elem.field.getCoordN();
    const comps_num = elem.field.getFieldsN();
    const safe_frame = @min(frame_idx, elem.field.getTimeN() - 1);

    var scale_mul = elem.scale_mul;
    var scale_add = elem.scale_add;
    if (elem.scale_over == .within_frames and
        (elem.scaling == .auto or elem.scaling == .frac))
    {
        const bounds = luca.imageops.getScalingParamsNDArray(
            &elem.field.array,
            safe_frame,
            elem.scaling,
        );
        const factors = luca.imageops.getScaleFactors(elem.scaling, null, bounds);
        scale_mul = factors.mul * elem.output_gain;
        scale_add = factors.add * elem.output_gain + elem.output_offset;
    }

    var elem_field = try lm.NDArray(F).initFlat(
        frame_alloc,
        &.{ elems_num, comps_num },
    );
    for (0..elems_num) |pp| {
        const orig_ee = elemAtOrder(elem_order, pp);
        for (0..comps_num) |cc| {
            const val = elem.field.array.get(&[_]usize{ safe_frame, orig_ee, cc });
            elem_field.set(&[_]usize{ pp, cc }, val);
        }
    }

    return .{
        .elem_field = elem_field,
        .output_gain = elem.output_gain,
        .output_offset = elem.output_offset,
        .scaling = elem.scaling,
        .scale_over = elem.scale_over,
        .scale_mul = scale_mul,
        .scale_add = scale_add,
    };
}

fn prepareTex(
    comptime T: type,
    comptime C: usize,
    frame_alloc: std.mem.Allocator,
    tex: *const luca.shadertypes.TexStatic(T, C),
    elem_order: []const u32,
) !luca.shadertypes.TexPrepared(T, C) {
    return .{
        .elem_uvs = try gatherElemUVsForOrder(frame_alloc, &tex.elem_uvs, elem_order),
        .tex = tex.tex,
        .samp_cfg = tex.samp_cfg,
        .output_gain = tex.output_gain,
        .output_offset = tex.output_offset,
        .scaling = tex.scaling,
        .scale_mul = tex.scale_mul,
        .scale_add = tex.scale_add,
    };
}

fn prepareTexMulti(
    frame_alloc: std.mem.Allocator,
    tex: *const luca.shadertypes.TexMultiStatic(F),
    elem_order: []const u32,
) !luca.shadertypes.TexMultiPrepared(F) {
    return .{
        .elem_uvs = try gatherElemUVsForOrder(frame_alloc, &tex.elem_uvs, elem_order),
        .tex = tex.tex,
        .samp_cfg = tex.samp_cfg,
        .output_gain = tex.output_gain,
        .output_offset = tex.output_offset,
        .scaling = tex.scaling,
        .scale_mul = tex.scale_mul,
        .scale_add = tex.scale_add,
    };
}

fn prepareFunc(
    frame_alloc: std.mem.Allocator,
    func_s: *const luca.shadertypes.FuncStatic,
    elem_order: []const u32,
    hit_geom: luca.meshhit.MeshHitGeomPrepared,
) !luca.shadertypes.FuncPrepared {
    const elem_uvs: ?lm.NDArray(F) = if (func_s.elem_uvs) |*uvs|
        try gatherElemUVsForOrder(frame_alloc, uvs, elem_order)
    else
        null;
    return .{
        .elem_uvs = elem_uvs,
        .hit_geometry = hit_geom,
        .coord_mode = func_s.coord_mode,
        .builtin = func_s.builtin,
        .params = func_s.params,
        .output_gain = func_s.output_gain,
        .output_offset = func_s.output_offset,
        .scaling = func_s.scaling,
        .scale_mul = func_s.scale_mul,
        .scale_add = func_s.scale_add,
        .needs_normal = func_s.needs_normal,
        .channels = func_s.channels,
    };
}

fn prepareSpeckle(
    frame_alloc: std.mem.Allocator,
    speck: *const luca.shadertypes.SpeckleStatic,
    elem_order: []const u32,
) !luca.shadertypes.SpecklePrepared {
    const bounds: luca.imageops.ScalingParams = switch (speck.scaling) {
        .fixed => |range| .{
            .min = range[0],
            .range = if (range[1] > range[0]) range[1] - range[0] else 1.0,
        },
        else => .{ .min = 0.0, .range = 1.0 },
    };
    const factors = luca.imageops.getScaleFactors(speck.scaling, speck.bits, bounds);
    return .{
        .elem_uvs = try gatherElemUVsForOrder(frame_alloc, &speck.elem_uvs, elem_order),
        .resources = &speck.resources,
        .output_gain = speck.output_gain,
        .output_offset = speck.output_offset,
        .bits = speck.bits,
        .scaling = speck.scaling,
        .scale_mul = factors.mul,
        .scale_add = factors.add,
    };
}

fn prepareMono(
    frame_alloc: std.mem.Allocator,
    shader: *const luca.shadertypes.ShaderMonoStatic,
    connect: *const luca.Connect,
    elem_order: []const u32,
    frame_idx: usize,
    hit_geom: luca.meshhit.MeshHitGeomPrepared,
) !luca.shadertypes.ShaderMonoPrepared {
    return switch (shader.*) {
        .nodal => |*nn| .{
            .nodal = try prepareNodal(frame_alloc, nn, connect, elem_order, frame_idx),
        },
        .elem => |*ee| .{
            .elem = try prepareElem(frame_alloc, ee, elem_order, frame_idx),
        },
        .tex_u8 => |*tt| .{
            .tex_u8 = try prepareTex(u8, 1, frame_alloc, tt, elem_order),
        },
        .tex_u16 => |*tt| .{
            .tex_u16 = try prepareTex(u16, 1, frame_alloc, tt, elem_order),
        },
        .tex_f => |*tt| .{
            .tex_f = try prepareTex(F, 1, frame_alloc, tt, elem_order),
        },
        .func => |*ff| .{
            .func = try prepareFunc(frame_alloc, ff, elem_order, hit_geom),
        },
        .speckle => |ss| .{
            .speckle = try prepareSpeckle(frame_alloc, ss, elem_order),
        },
    };
}

fn preparePipeSource(
    frame_alloc: std.mem.Allocator,
    source: *const luca.shadertypes.PipeSourceStatic,
    connect: *const luca.Connect,
    elem_order: []const u32,
    frame_idx: usize,
    hit_geom: luca.meshhit.MeshHitGeomPrepared,
) !luca.shadertypes.PipeSourcePrepared {
    return switch (source.*) {
        .nodal => |*nn| .{
            .nodal = try prepareNodal(frame_alloc, nn, connect, elem_order, frame_idx),
        },
        .elem => |*ee| .{
            .elem = try prepareElem(frame_alloc, ee, elem_order, frame_idx),
        },
        .tex_u8 => |*tt| .{
            .tex_u8 = try prepareTex(u8, 1, frame_alloc, tt, elem_order),
        },
        .tex_u16 => |*tt| .{
            .tex_u16 = try prepareTex(u16, 1, frame_alloc, tt, elem_order),
        },
        .tex_f => |*tt| .{
            .tex_f = try prepareTex(F, 1, frame_alloc, tt, elem_order),
        },
        .tex_rgb_u8 => |*tt| .{
            .tex_rgb_u8 = try prepareTex(u8, 3, frame_alloc, tt, elem_order),
        },
        .tex_rgb_u16 => |*tt| .{
            .tex_rgb_u16 = try prepareTex(u16, 3, frame_alloc, tt, elem_order),
        },
        .tex_rgb_f => |*tt| .{
            .tex_rgb_f = try prepareTex(F, 3, frame_alloc, tt, elem_order),
        },
        .tex_multi_f => |*tt| .{
            .tex_multi_f = try prepareTexMulti(frame_alloc, tt, elem_order),
        },
        .func => |*ff| .{
            .func = try prepareFunc(frame_alloc, ff, elem_order, hit_geom),
        },
        .func_rgb => |*ff| .{
            .func_rgb = try prepareFunc(frame_alloc, ff, elem_order, hit_geom),
        },
        .func_multi => |*ff| .{
            .func_multi = try prepareFunc(frame_alloc, ff, elem_order, hit_geom),
        },
        .speckle => |ss| .{
            .speckle = try prepareSpeckle(frame_alloc, ss, elem_order),
        },
    };
}

fn preparePipe(
    frame_alloc: std.mem.Allocator,
    pipe: *const luca.shadertypes.ShaderPipeStatic,
    connect: *const luca.Connect,
    elem_order: []const u32,
    frame_idx: usize,
    channels: u8,
    hit_geom: luca.meshhit.MeshHitGeomPrepared,
) !luca.shadertypes.ShaderPipePrepared {
    const stages = try frame_alloc.alloc(
        luca.shadertypes.ShaderPipeStagePrepared,
        pipe.stages.len,
    );
    for (pipe.stages, 0..) |*stage, si| {
        stages[si] = switch (stage.*) {
            .shader => |*src| .{ .shader = .{
                .shader = try preparePipeSource(
                    frame_alloc,
                    &src.shader,
                    connect,
                    elem_order,
                    frame_idx,
                    hit_geom,
                ),
                .register_dest = src.register_dest,
                .channels = src.channels,
            } },
            .grey_to_emissivity => |mm| .{ .grey_to_emissivity = mm },
            .clamp => |cc| .{ .clamp = cc },
            .affine_map => |mm| .{ .affine_map = mm },
            .lut_map => |mm| .{ .lut_map = mm },
            .blend => |mm| .{ .blend = mm },
            .normalise => |mm| .{ .normalise = mm },
        };
    }

    return .{
        .stages = stages,
        .resolver = pipe.resolver,
        .constants = pipe.constants,
        .channels = channels,
        .hit_geometry = hit_geom,
    };
}

fn prepareExec(
    frame_alloc: std.mem.Allocator,
    exec: *const luca.shadertypes.ShaderExecutionStatic,
    connect: *const luca.Connect,
    elem_order: []const u32,
    frame_idx: usize,
    channels: u8,
    hit_geom: luca.meshhit.MeshHitGeomPrepared,
) !luca.shadertypes.ShaderExecutionPrepared {
    return switch (exec.*) {
        .direct => |*mono| .{
            .direct = try prepareMono(
                frame_alloc,
                mono,
                connect,
                elem_order,
                frame_idx,
                hit_geom,
            ),
        },
        .pipe => |*pipe| .{
            .pipe = try preparePipe(
                frame_alloc,
                pipe,
                connect,
                elem_order,
                frame_idx,
                channels,
                hit_geom,
            ),
        },
    };
}
