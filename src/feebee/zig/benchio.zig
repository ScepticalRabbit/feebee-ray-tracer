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
const Vec3F = buildconfig.Vec3F;
const ray_mod = @import("ray.zig");
const types = @import("types.zig");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const LoadedBenchScene = struct {
    arena: std.heap.ArenaAllocator,
    cameras: []types.CameraInput,
    meshes: []types.MeshInput,
    config: types.RenderConfig,
    frame_count: usize,

    pub fn deinit(self: *LoadedBenchScene) void {
        self.arena.deinit();
    }
};

pub const LegacyFimg = struct {
    data: []F,
    height: usize,
    width: usize,
    channels: usize,

    pub fn deinit(self: *LegacyFimg, alloc: std.mem.Allocator) void {
        alloc.free(self.data);
    }
};

const JsonCamera = struct {
    center: [3]f64,
    pixel_00_center: [3]f64,
    pixel_spacing: [6]f64,
    defocus_disc: [6]f64,
};

const JsonMesh = struct {
    element_count: usize,
    nodes_per_element: usize,
    surface_type: u8,
    material: u8,
    object_type: u8,
    priority: i32,
    refractive_index: f64,
    thickness: f64,
    coords_file: []const u8,
    normals_file: []const u8,
    colors_file: ?[]const u8 = null,
    uvs_file: ?[]const u8 = null,
    texture_file: ?[]const u8 = null,
    texture_height: usize = 0,
    texture_width: usize = 0,
};

const JsonScene = struct {
    image_width: usize,
    image_height: usize,
    frame_count: usize,
    samples: usize,
    min_samples: usize,
    adaptive_error_threshold: f64,
    shading: u8,
    texture_sampler: u8,
    max_depth: u32,
    min_refractive_depth: u32,
    refractive_index: f64,
    background_color: [3]f64,
    grayscale: bool,
    cameras: []const JsonCamera,
    meshes: []const JsonMesh,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

/// Build a `CameraInput` from look-at parameters (useful for legacy fixtures & demos).
pub fn cameraFromView(
    image_width: u32,
    image_height: u32,
    center: Vec3F,
    target: Vec3F,
    vertical_fov_deg: F,
    focal_length_in: F,
    angle_cone_deg: F,
    render_format: luca.RenderFormat,
    mode: types.CameraMode,
) !types.CameraInput {
    const view_up = lm.initVec3(F, 0.0, 1.0, 0.0);
    const forward_raw = center.sub(target);
    const dist = ray_mod.vec3Norm(forward_raw);
    if (dist == 0.0) {
        return error.CoincidentCameraPoints;
    }
    const focal_length: F = if (focal_length_in == 0.0) dist else focal_length_in;
    const z_cam = forward_raw.mulScal(1.0 / dist);
    const right = ray_mod.vec3StableNormalized(ray_mod.vec3Cross(view_up, forward_raw));
    const up = ray_mod.vec3StableNormalized(ray_mod.vec3Cross(forward_raw, right));

    const rot_mat = buildconfig.Mat33F.initRows(.{
        .{ right.vec[0], up.vec[0], z_cam.vec[0] },
        .{ right.vec[1], up.vec[1], z_cam.vec[1] },
        .{ right.vec[2], up.vec[2], z_cam.vec[2] },
    });
    var rot = luca.Rotation.fromMat33(rot_mat);
    rot.matrix = rot_mat;

    const fov_rad = vertical_fov_deg * std.math.pi / 180.0;
    const vp_height = 2.0 * @tan(fov_rad * 0.5) * focal_length;
    const px_size = vp_height / @as(F, @floatFromInt(image_height));

    var final_mode = mode;
    if (angle_cone_deg > 0.0) {
        switch (final_mode) {
            .ray_trace => |*rt| {
                const cone_rad = angle_cone_deg * std.math.pi / 180.0;
                rt.thin_lens = .{
                    .aperture_radius = focal_length * @tan(cone_rad * 0.5),
                    .focus_dist = focal_length,
                };
            },
            .ray_cast => {},
        }
    }

    return .{
        .pixels_num = .{ image_width, image_height },
        .pixels_size = .{ px_size, px_size },
        .pos_world = center,
        .rot_world = rot,
        .roi_cent_world = target,
        .focal_length = focal_length,
        .render_format = render_format,
        .mode = final_mode,
    };
}

/// Parse a legacy C++ Feebee `.fimg` buffer (`FIMG64\n<H> <W> <C>\n<interleaved f64>`).
pub fn parseLegacyFIMG(
    outer_alloc: std.mem.Allocator,
    bytes: []const u8,
) !LegacyFimg {
    const nl1 = std.mem.indexOfScalar(u8, bytes, '\n') orelse
        return error.InvalidFimgHeader;
    const magic = std.mem.trimEnd(u8, bytes[0..nl1], "\r");
    const is_f64 = std.mem.eql(u8, magic, "FIMG64");
    const is_f32 = std.mem.eql(u8, magic, "FIMG32");
    if (!is_f64 and !is_f32) {
        return error.InvalidFimgMagic;
    }

    const nl2_rel = std.mem.indexOfScalar(u8, bytes[nl1 + 1 ..], '\n') orelse
        return error.InvalidFimgHeader;
    const dims_line = std.mem.trimEnd(
        u8,
        bytes[nl1 + 1 .. nl1 + 1 + nl2_rel],
        "\r",
    );
    var tok = std.mem.tokenizeScalar(u8, dims_line, ' ');
    const h_str = tok.next() orelse return error.InvalidFimgHeader;
    const w_str = tok.next() orelse return error.InvalidFimgHeader;
    const c_str = tok.next() orelse return error.InvalidFimgHeader;
    const height = try std.fmt.parseInt(usize, h_str, 10);
    const width = try std.fmt.parseInt(usize, w_str, 10);
    const channels = try std.fmt.parseInt(usize, c_str, 10);

    const payload = bytes[nl1 + 1 + nl2_rel + 1 ..];
    const count = height * width * channels;
    const elem_bytes: usize = if (is_f64) 8 else 4;
    const expected_bytes = count * elem_bytes;
    if (payload.len < expected_bytes) {
        return error.TruncatedFimgPayload;
    }
    if (payload.len != expected_bytes) {
        return error.UnexpectedFimgPayloadSize;
    }

    const data = try outer_alloc.alloc(F, count);
    errdefer outer_alloc.free(data);

    if (is_f64) {
        for (0..count) |ii| {
            const raw = std.mem.readInt(u64, payload[ii * 8 ..][0..8], .little);
            const val: f64 = @bitCast(raw);
            data[ii] = @floatCast(val);
        }
    } else {
        for (0..count) |ii| {
            const raw = std.mem.readInt(u32, payload[ii * 4 ..][0..4], .little);
            const val: f32 = @bitCast(raw);
            data[ii] = @floatCast(val);
        }
    }

    return .{
        .data = data,
        .height = height,
        .width = width,
        .channels = channels,
    };
}

/// Load a legacy C++ Feebee `.fimg` file (`FIMG64\n<H> <W> <C>\n<interleaved f64>`).
pub fn loadLegacyFIMG(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !LegacyFimg {
    const bytes = try readAllFile(outer_alloc, io, path);
    defer outer_alloc.free(bytes);
    return parseLegacyFIMG(outer_alloc, bytes);
}

/// Save an interleaved `[row][col][chan]` float slice in legacy C++ Feebee `.fimg` format
/// (`FIMG64\n<H> <W> <C>\n<raw little-endian f64>`).
pub fn saveLegacyFIMG(
    io: std.Io,
    path: []const u8,
    data: []const F,
    height: usize,
    width: usize,
    channels: usize,
) !void {
    const cwd = std.Io.Dir.cwd();
    var file = try cwd.createFile(io, path, .{ .truncate = true });
    defer file.close(io);

    var write_buf: [8192]u8 = undefined;
    var file_writer = file.writer(io, &write_buf);
    const writer = &file_writer.interface;

    try writer.print("FIMG64\n{d} {d} {d}\n", .{ height, width, channels });
    for (data) |val| {
        const val_f64: f64 = @floatCast(val);
        var raw_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &raw_bytes, @bitCast(val_f64), .little);
        try writer.writeAll(&raw_bytes);
    }
    try file_writer.flush();
}

/// Convert a 5-D planar `[cam][frame][chan][row][col]` render output into a legacy
/// interleaved `[row][col][chan]` slice for comparison against C++ Feebee gold `.fimg`.
pub fn extractInterleavedFrame(
    outer_alloc: std.mem.Allocator,
    batch: *const lm.NDArray(F),
    cam_idx: usize,
    frame_idx: usize,
    height: usize,
    width: usize,
    channels: usize,
) ![]F {
    const out = try outer_alloc.alloc(F, height * width * channels);
    for (0..height) |rr| {
        for (0..width) |cc| {
            const dst = (rr * width + cc) * channels;
            for (0..channels) |ch| {
                out[dst + ch] = batch.get(&[_]usize{ cam_idx, frame_idx, ch, rr, cc });
            }
        }
    }
    return out;
}

pub fn loadBenchScene(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    case_dir: []const u8,
) !LoadedBenchScene {
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    const json_path = try std.fmt.allocPrint(alloc, "{s}/scene.json", .{case_dir});
    const json_bytes = try readAllFile(alloc, io, json_path);
    const parsed = try std.json.parseFromSlice(
        JsonScene,
        alloc,
        json_bytes,
        .{ .ignore_unknown_fields = true },
    );
    const js = parsed.value;

    const render_format: luca.RenderFormat = if (js.grayscale) .mono else .rgb;
    const tex_samp: luca.TexSamp = switch (js.texture_sampler) {
        0 => .nearest,
        1 => .lanczos2,
        2 => .lanczos3,
        3 => .cubic_catmull_rom,
        4 => .cubic_mitchell_netravali,
        5 => .cubic_bspline,
        6 => .quintic_bspline,
        else => .nearest,
    };

    const cameras = try alloc.alloc(types.CameraInput, js.cameras.len);
    for (js.cameras, 0..) |jc, cc| {
        cameras[cc] = jsonCameraToInput(
            jc,
            @intCast(js.image_width),
            @intCast(js.image_height),
            render_format,
            .{
                .samples = js.samples,
                .min_samples = js.min_samples,
                .adaptive_error_threshold = @floatCast(js.adaptive_error_threshold),
                .max_depth = js.max_depth,
                .min_refractive_depth = js.min_refractive_depth,
                .background_color = vec3FromF64(js.background_color),
            },
        );
    }

    const meshes = try alloc.alloc(types.MeshInput, js.meshes.len);
    for (js.meshes, 0..) |jm, mm| {
        const mesh_normal_type: luca.NormalType = switch (js.shading) {
            0 => .none,
            1 => if (jm.nodes_per_element == 3) .angle_avg else .exact,
            2 => .angle_avg,
            else => .exact,
        };
        meshes[mm] = try jsonMeshToInput(
            alloc,
            io,
            case_dir,
            jm,
            js.frame_count,
            mesh_normal_type,
            tex_samp,
        );
    }

    return .{
        .arena = arena,
        .cameras = cameras,
        .meshes = meshes,
        .config = .{
            .save_strategy = .memory,
            .ambient_refractive_index = @floatCast(js.refractive_index),
        },
        .frame_count = js.frame_count,
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

fn jsonCameraToInput(
    jc: JsonCamera,
    width: u32,
    height: u32,
    render_format: luca.RenderFormat,
    base_rt: types.RayTraceOpts,
) types.CameraInput {
    const center = vec3FromF64(jc.center);
    const px00 = vec3FromF64(jc.pixel_00_center);
    const px_x = vec3FromF64(jc.pixel_spacing[0..3].*);
    const px_y = vec3FromF64(jc.pixel_spacing[3..6].*);
    const def_x = vec3FromF64(jc.defocus_disc[0..3].*);

    const px_size_x = ray_mod.vec3Norm(px_x);
    const px_size_y = ray_mod.vec3Norm(px_y);
    const right = px_x.mulScal(1.0 / px_size_x);
    const up = px_y.mulScal(-1.0 / px_size_y);
    const z_cam = ray_mod.vec3StableNormalized(ray_mod.vec3Cross(right, up));

    const rot_mat = buildconfig.Mat33F.initRows(.{
        .{ right.vec[0], up.vec[0], z_cam.vec[0] },
        .{ right.vec[1], up.vec[1], z_cam.vec[1] },
        .{ right.vec[2], up.vec[2], z_cam.vec[2] },
    });
    var rot = luca.Rotation.fromMat33(rot_mat);
    rot.matrix = rot_mat;

    const w_f: F = @floatFromInt(width);
    const h_f: F = @floatFromInt(height);
    const vp_center = px00
        .add(px_x.mulScal(0.5 * (w_f - 1.0)))
        .add(px_y.mulScal(0.5 * (h_f - 1.0)));
    const to_vp = vp_center.sub(center);
    const focal_length = @abs(ray_mod.vec3Dot(to_vp, z_cam));
    const dx_world = ray_mod.vec3Dot(to_vp, right);
    const dy_world = ray_mod.vec3Dot(to_vp, up);
    const pp_x = 0.5 * w_f - dx_world / px_size_x;
    const pp_y = 0.5 * h_f + dy_world / px_size_y;

    var rt_opts = base_rt;
    const aperture = ray_mod.vec3Norm(def_x);
    if (aperture > 0.0) {
        rt_opts.thin_lens = .{
            .aperture_radius = aperture,
            .focus_dist = focal_length,
        };
    }

    return .{
        .pixels_num = .{ width, height },
        .pixels_size = .{ px_size_x, px_size_y },
        .pos_world = center,
        .rot_world = rot,
        .roi_cent_world = vp_center,
        .focal_length = focal_length,
        .principal_point_px = .{ pp_x, pp_y },
        .render_format = render_format,
        .mode = .{ .ray_trace = rt_opts },
    };
}

const VertexKey = struct {
    x: u64,
    y: u64,
    z: u64,
};

fn floatBits(val: F) u64 {
    if (comptime F == f64) {
        return @bitCast(if (val == 0.0) @as(f64, 0.0) else val);
    }
    const v32: f32 = if (val == 0.0) 0.0 else val;
    return @as(u64, @as(u32, @bitCast(v32)));
}

fn jsonMeshToInput(
    alloc: std.mem.Allocator,
    io: std.Io,
    case_dir: []const u8,
    jm: JsonMesh,
    frame_count: usize,
    normal_type: luca.NormalType,
    tex_samp: luca.TexSamp,
) !types.MeshInput {
    const mesh_type = try luca.MeshType.fromNodesPerElem(jm.nodes_per_element);
    const elems_num = jm.element_count;
    const nodes_per_elem = jm.nodes_per_element;
    const raw_nodes = elems_num * nodes_per_elem;

    const coords_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ case_dir, jm.coords_file });
    const raw_coords = try readF64BinAsF(alloc, io, coords_path);

    var coords: luca.Coords = undefined;
    var connect = try luca.Connect.initAlloc(alloc, elems_num, nodes_per_elem);
    var disp_opt: ?luca.Field = null;

    // Deduplicate identical vertices when node-averaged normals are requested
    // so `luca.normals` sees shared nodes; UVs are supplied per element-local node.
    const dedup_nodes = normal_type.needsNodeAccumulation();

    if (dedup_nodes) {
        var map = std.AutoHashMap(VertexKey, usize).init(alloc);
        var unique_list: std.ArrayList([3]F) = .empty;
        var raw_to_unique = try alloc.alloc(usize, raw_nodes);
        for (0..elems_num) |ee| {
            for (0..nodes_per_elem) |nn| {
                const raw_idx = ee * nodes_per_elem + nn;
                const px = raw_coords[raw_idx * 3 + 0];
                const py = raw_coords[raw_idx * 3 + 1];
                const pz = raw_coords[raw_idx * 3 + 2];
                const key = VertexKey{
                    .x = floatBits(px),
                    .y = floatBits(py),
                    .z = floatBits(pz),
                };
                const gop = try map.getOrPut(key);
                if (!gop.found_existing) {
                    gop.value_ptr.* = unique_list.items.len;
                    try unique_list.append(alloc, .{ px, py, pz });
                }
                raw_to_unique[raw_idx] = gop.value_ptr.*;
                connect.table.set(ee, nn, gop.value_ptr.*);
            }
        }
        const unique_n = unique_list.items.len;
        coords = try luca.Coords.initAlloc(alloc, unique_n);
        for (unique_list.items, 0..) |pt, ii| {
            coords.mat.set(ii, 0, pt[0]);
            coords.mat.set(ii, 1, pt[1]);
            coords.mat.set(ii, 2, pt[2]);
        }
        if (frame_count > 1) {
            var disp = try luca.Field.initAlloc(alloc, frame_count, unique_n, 3);
            const frame_stride = raw_nodes * 3;
            for (0..frame_count) |ff| {
                const fbase = ff * frame_stride;
                for (0..raw_nodes) |raw_idx| {
                    const uid = raw_to_unique[raw_idx];
                    disp.array.set(
                        &[_]usize{ ff, uid, 0 },
                        raw_coords[fbase + raw_idx * 3 + 0] - coords.x(uid),
                    );
                    disp.array.set(
                        &[_]usize{ ff, uid, 1 },
                        raw_coords[fbase + raw_idx * 3 + 1] - coords.y(uid),
                    );
                    disp.array.set(
                        &[_]usize{ ff, uid, 2 },
                        raw_coords[fbase + raw_idx * 3 + 2] - coords.z(uid),
                    );
                }
            }
            disp_opt = disp;
        }
    } else {
        coords = try luca.Coords.initAlloc(alloc, raw_nodes);
        for (0..raw_nodes) |ii| {
            coords.mat.set(ii, 0, raw_coords[ii * 3 + 0]);
            coords.mat.set(ii, 1, raw_coords[ii * 3 + 1]);
            coords.mat.set(ii, 2, raw_coords[ii * 3 + 2]);
        }
        for (0..elems_num) |ee| {
            for (0..nodes_per_elem) |nn| {
                connect.table.set(ee, nn, ee * nodes_per_elem + nn);
            }
        }
        if (frame_count > 1) {
            var disp = try luca.Field.initAlloc(alloc, frame_count, raw_nodes, 3);
            const frame_stride = raw_nodes * 3;
            for (0..frame_count) |ff| {
                const fbase = ff * frame_stride;
                for (0..raw_nodes) |nn| {
                    disp.array.set(
                        &[_]usize{ ff, nn, 0 },
                        raw_coords[fbase + nn * 3 + 0] - raw_coords[nn * 3 + 0],
                    );
                    disp.array.set(
                        &[_]usize{ ff, nn, 1 },
                        raw_coords[fbase + nn * 3 + 1] - raw_coords[nn * 3 + 1],
                    );
                    disp.array.set(
                        &[_]usize{ ff, nn, 2 },
                        raw_coords[fbase + nn * 3 + 2] - raw_coords[nn * 3 + 2],
                    );
                }
            }
            disp_opt = disp;
        }
    }

    const material: types.Material = switch (jm.material) {
        1 => .diffuse,
        2 => .specular,
        3 => .{
            .refractive = .{
                .refractive_index = @floatCast(jm.refractive_index),
                .thickness = @floatCast(jm.thickness),
                .object_type = @fromBackingInt(@intCast(jm.object_type)),
                .priority = jm.priority,
            },
        },
        else => .unlit,
    };

    var shaders: luca.MeshShaderSetInput = .{};
    if (jm.surface_type == 0) {
        const colors_path = try std.fmt.allocPrint(
            alloc,
            "{s}/{s}",
            .{ case_dir, jm.colors_file.? },
        );
        const raw_colors = try readF64BinAsF(alloc, io, colors_path);

        var rgb_field = try luca.Field.initAlloc(alloc, frame_count, elems_num, 3);
        var mono_field = try luca.Field.initAlloc(alloc, frame_count, elems_num, 1);
        for (0..frame_count) |ff| {
            const fbase = ff * elems_num * 3;
            for (0..elems_num) |ee| {
                const r = raw_colors[fbase + ee * 3 + 0];
                const g = raw_colors[fbase + ee * 3 + 1];
                const b = raw_colors[fbase + ee * 3 + 2];
                rgb_field.array.set(&[_]usize{ ff, ee, 0 }, r);
                rgb_field.array.set(&[_]usize{ ff, ee, 1 }, g);
                rgb_field.array.set(&[_]usize{ ff, ee, 2 }, b);
                mono_field.array.set(
                    &[_]usize{ ff, ee, 0 },
                    0.2126 * r + 0.7152 * g + 0.0722 * b,
                );
            }
        }
        const stage_buf = try alloc.create([1]luca.ShaderPipeStageInput);
        shaders.rgb_pipe = luca.shaderops.identityRGB(
            .{ .elem = .{ .field = rgb_field } },
            stage_buf,
        );
        shaders.mono_direct = .{ .elem = .{ .field = mono_field } };
    } else {
        const uvs_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ case_dir, jm.uvs_file.? });
        const raw_uvs = try readF64BinAsF(alloc, io, uvs_path);
        var uv_arr = try lm.NDArray(F).initFlat(alloc, &.{ elems_num, nodes_per_elem, 2 });
        for (0..elems_num) |ee| {
            for (0..nodes_per_elem) |nn| {
                const raw_idx = ee * nodes_per_elem + nn;
                uv_arr.set(&[_]usize{ ee, nn, 0 }, raw_uvs[raw_idx * 2 + 0]);
                uv_arr.set(&[_]usize{ ee, nn, 1 }, raw_uvs[raw_idx * 2 + 1]);
            }
        }

        const tex_path = try std.fmt.allocPrint(
            alloc,
            "{s}/{s}",
            .{ case_dir, jm.texture_file.? },
        );
        const tex_f: luca.TexDataFix(F, 1) = if (std.mem.endsWith(u8, tex_path, ".bmp")) blk: {
            const tex = try luca.imageio.loadBMP(F, 1, alloc, io, tex_path);
            for (tex.array.slice) |*val| {
                val.* /= 255.0;
            }
            break :blk tex;
        } else blk: {
            var legacy = try loadLegacyFIMG(alloc, io, tex_path);
            defer legacy.deinit(alloc);
            var tex = try luca.TexDataFix(F, 1).init(alloc, legacy.height, legacy.width);
            for (0..legacy.height) |rr| {
                for (0..legacy.width) |cc| {
                    tex.array.set(
                        &[_]usize{ 0, rr, cc },
                        legacy.data[(rr * legacy.width + cc) * legacy.channels],
                    );
                }
            }
            break :blk tex;
        };

        const tex_inp = luca.TexInput(luca.TexDataFix(F, 1)){
            .uvs = .{ .elemental = uv_arr },
            .tex = tex_f,
            .samp_cfg = .{ .sample = tex_samp, .mode = .direct },
        };
        shaders.mono_direct = .{ .tex_f = tex_inp };

        const stage_buf = try alloc.create([1]luca.ShaderPipeStageInput);
        stage_buf[0] = luca.shaderops.stageSource(.{ .tex_f = tex_inp });
        const grey_to_rgb = try alloc.dupe(luca.Register, &[_]luca.Register{
            .{ .kind = .channel, .index = 0 },
            .{ .kind = .channel, .index = 0 },
            .{ .kind = .channel, .index = 0 },
        });
        shaders.rgb_pipe = .{
            .stages = stage_buf,
            .resolver = .{ .identity = grey_to_rgb },
        };
    }

    const normals_input: luca.NormalInput = switch (normal_type) {
        .none => .none,
        .exact => .exact,
        .avg => .{ .avg = null },
        .angle_avg => .{ .angle_avg = null },
    };

    return .{
        .mesh_type = mesh_type,
        .normals = normals_input,
        .coords = coords,
        .connect = connect,
        .disp = disp_opt,
        .shaders = shaders,
        .material = material,
    };
}

fn vec3FromF64(vals: [3]f64) buildconfig.Vec3F {
    return lm.initVec3(
        F,
        @floatCast(vals[0]),
        @floatCast(vals[1]),
        @floatCast(vals[2]),
    );
}

fn readAllFile(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    var file = try cwd.openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    const stat = try file.stat(io);
    const size: usize = @intCast(stat.size);
    const buf = try outer_alloc.alloc(u8, size);
    errdefer outer_alloc.free(buf);

    var read_buf: [8192]u8 = undefined;
    var file_reader = file.reader(io, &read_buf);
    const reader = &file_reader.interface;
    try reader.readSliceAll(buf);
    return buf;
}

fn readF64BinAsF(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![]F {
    const bytes = try readAllFile(outer_alloc, io, path);
    defer outer_alloc.free(bytes);
    if ((bytes.len % 8) != 0) {
        return error.InvalidBinaryArray;
    }
    const count = bytes.len / 8;
    const out = try outer_alloc.alloc(F, count);
    errdefer outer_alloc.free(out);

    for (0..count) |ii| {
        const raw = std.mem.readInt(u64, bytes[ii * 8 ..][0..8], .little);
        const val_f64: f64 = @bitCast(raw);
        out[ii] = @floatCast(val_f64);
    }
    return out;
}
