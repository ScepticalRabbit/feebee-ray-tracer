// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const meshtypes = @import("meshtypes.zig");
const types = @import("types.zig");
const imageio = @import("imageio.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const LoadedBenchScene = struct {
    arena: std.heap.ArenaAllocator,
    scene: types.SceneDescriptor,
    config: types.RenderConfig,

    pub fn deinit(self: *LoadedBenchScene) void {
        self.arena.deinit();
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

    const cameras = try alloc.alloc(types.CameraDescriptor, js.cameras.len);
    for (js.cameras, 0..) |jc, cc| {
        cameras[cc] = .{
            .center = vec3FromF64(jc.center),
            .pixel_00_center = vec3FromF64(jc.pixel_00_center),
            .pixel_spacing_x = vec3FromF64(jc.pixel_spacing[0..3].*),
            .pixel_spacing_y = vec3FromF64(jc.pixel_spacing[3..6].*),
            .defocus_disc_x = vec3FromF64(jc.defocus_disc[0..3].*),
            .defocus_disc_y = vec3FromF64(jc.defocus_disc[3..6].*),
        };
    }

    const meshes = try alloc.alloc(types.MeshDescriptor, js.meshes.len);
    for (js.meshes, 0..) |jm, mm| {
        const coords_path = try std.fmt.allocPrint(
            alloc,
            "{s}/{s}",
            .{ case_dir, jm.coords_file },
        );
        const normals_path = try std.fmt.allocPrint(
            alloc,
            "{s}/{s}",
            .{ case_dir, jm.normals_file },
        );
        const coords = try readF64BinAsF(alloc, io, coords_path);
        const normals = try readF64BinAsF(alloc, io, normals_path);

        var colors: []const F = &.{};
        var uvs: []const F = &.{};
        var texture = types.Texture{};

        if (jm.colors_file) |cf| {
            const colors_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ case_dir, cf });
            colors = try readF64BinAsF(alloc, io, colors_path);
        }
        if (jm.uvs_file) |uf| {
            const uvs_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ case_dir, uf });
            uvs = try readF64BinAsF(alloc, io, uvs_path);
        }
        if (jm.texture_file) |tf| {
            const tex_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ case_dir, tf });
            const tex_img = if (std.mem.endsWith(u8, tex_path, ".bmp"))
                try imageio.loadBMP8(alloc, io, tex_path)
            else
                try imageio.loadFIMG(alloc, io, tex_path);
            texture = .{
                .data = tex_img.data,
                .height = tex_img.height,
                .width = tex_img.width,
            };
        }

        meshes[mm] = .{
            .element_count = jm.element_count,
            .element_type = try meshtypes.ElementType.fromNodesPerElem(jm.nodes_per_element),
            .surface_type = @fromBackingInt(@intCast(jm.surface_type)),
            .material = @fromBackingInt(@intCast(jm.material)),
            .object_type = @fromBackingInt(@intCast(jm.object_type)),
            .priority = jm.priority,
            .refractive_index = @floatCast(jm.refractive_index),
            .thickness = @floatCast(jm.thickness),
            .coordinates = coords,
            .normals = normals,
            .colors = colors,
            .uvs = uvs,
            .texture = texture,
        };
    }

    return .{
        .arena = arena,
        .scene = .{
            .meshes = meshes,
            .cameras = cameras,
            .frame_count = js.frame_count,
            .refractive_index = @floatCast(js.refractive_index),
        },
        .config = .{
            .image_height = js.image_height,
            .image_width = js.image_width,
            .samples = js.samples,
            .min_samples = js.min_samples,
            .adaptive_error_threshold = @floatCast(js.adaptive_error_threshold),
            .shading = @fromBackingInt(@intCast(js.shading)),
            .texture_sampler = @fromBackingInt(@intCast(js.texture_sampler)),
            .max_depth = js.max_depth,
            .min_refractive_depth = js.min_refractive_depth,
            .background_color = vec3FromF64(js.background_color),
            .grayscale = js.grayscale,
        },
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

fn vec3FromF64(vals: [3]f64) buildconfig.Vec3F {
    return lagomath.initVec3(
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
