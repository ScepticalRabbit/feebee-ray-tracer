// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const Vec3F = buildconfig.Vec3F;
const ray_mod = @import("ray.zig");
const scalingpolicy = @import("scalingpolicy.zig");

pub const ParallelConfig = scalingpolicy.ParallelConfig;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const node_coords_dim: usize = 3;
pub const uv_coords_dim: usize = 2;
pub const max_elements_per_leaf: usize = 4;
pub const interior_list_max: usize = 10;
pub const max_bvh_stack: usize = 128;

pub const ObjectType = enum(u8) {
    solid = 0,
    shell = 1,
};

pub const RefractiveOpts = struct {
    refractive_index: F = 1.5,
    thickness: F = 1.0,
    object_type: ObjectType = .solid,
    priority: i32 = 0,
};

pub const Material = union(enum) {
    unlit,
    diffuse,
    specular,
    refractive: RefractiveOpts,
};

pub const HighOrdAabbStrat = enum(u8) {
    expand = 0,
    bezier = 1,
};

pub const BvhConfig = struct {
    highord_aabb_strat: HighOrdAabbStrat = .expand,
    bezier_subdivs: u8 = 0,
};

pub const BezierConfig = struct {
    subdivs: u8 = 1,
};

pub const MeshBvh = union(enum) {
    /// Default: `tinycurve` for tri3/quad4, `tinycurve_bezier` (subdivs = 1) for higher-order.
    auto,
    classic,
    tinycurve,
    tinycurve_bezier: BezierConfig,
    tinybvh,
};

pub const ResolvedMeshBvh = union(enum) {
    classic,
    tinycurve,
    tinycurve_bezier: BezierConfig,
    tinybvh,
};

pub fn resolveMeshBvh(
    mesh_bvh: MeshBvh,
    is_curved: bool,
) error{InvalidBvhForElementType}!ResolvedMeshBvh {
    return switch (mesh_bvh) {
        .auto => if (is_curved)
            .{ .tinycurve_bezier = .{ .subdivs = 1 } }
        else
            .tinycurve,
        .classic => .classic,
        .tinycurve => .tinycurve,
        .tinycurve_bezier => |cfg| if (is_curved)
            .{ .tinycurve_bezier = cfg }
        else
            error.InvalidBvhForElementType,
        .tinybvh => .tinybvh,
    };
}

pub const MeshInput = struct {
    // Geometry (mirrors luca.MeshInput)
    mesh_type: luca.MeshType,
    normal_type: luca.NormalType = .exact,
    subtess_divs: ?u8 = null,
    coords: luca.Coords,
    connect: luca.Connect,
    disp: ?luca.Field = null,

    // Surface appearance (Luca) & ray-tracing optics/acceleration (Feebee)
    shaders: luca.MeshShaderSetInput,
    material: Material = .unlit,
    bvh: MeshBvh = .auto,

    pub fn fromLuca(
        mesh: luca.MeshInput,
        material: Material,
        bvh_opt: MeshBvh,
    ) MeshInput {
        return .{
            .mesh_type = mesh.mesh_type,
            .normal_type = mesh.normal_type,
            .subtess_divs = mesh.subtess_divs,
            .coords = mesh.coords,
            .connect = mesh.connect,
            .disp = mesh.disp,
            .shaders = mesh.shaders,
            .material = material,
            .bvh = bvh_opt,
        };
    }

    pub fn asLuca(self: MeshInput) luca.MeshInput {
        return .{
            .mesh_type = self.mesh_type,
            .normal_type = self.normal_type,
            .subtess_divs = self.subtess_divs,
            .coords = self.coords,
            .connect = self.connect,
            .disp = self.disp,
            .shaders = self.shaders,
        };
    }
};

pub const ThinLensOpts = struct {
    aperture_radius: F,
    focus_dist: F,
};

pub const RayCastOpts = struct {
    sub_sample: u32 = 1,
    subpixel_center_map: luca.SubPixelCenterMap = .per_tile,
    background_value: F = 0.0,
};

pub const RayTraceOpts = struct {
    samples: usize = 16,
    min_samples: usize = 1,
    adaptive_error_threshold: F = 0.0,
    max_depth: u32 = 2,
    min_refractive_depth: u32 = 4,
    background_color: luca.Vec3F = luca.Vec3F.initZeros(),
    thin_lens: ?ThinLensOpts = null,
};

pub const CameraMode = union(enum) {
    ray_cast: RayCastOpts,
    ray_trace: RayTraceOpts,
};

pub const CameraInput = struct {
    pixels_num: [2]u32,
    pixels_size: [2]F,
    pos_world: luca.Vec3F,
    rot_world: luca.Rotation,
    roi_cent_world: luca.Vec3F,
    focal_length: F,
    principal_point_px: ?[2]F = null,
    distort: luca.DistortParams = .none,
    psf: luca.PointSpreadFunc = .{ .pixel_box = .{} },
    coord_sys: luca.CameraCoordSys = .opengl,
    render_format: luca.RenderFormat = .mono,
    output_files: []const luca.ImageSaveOpts = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .none },
    },
    mode: CameraMode = .{ .ray_trace = .{} },

    pub fn fromLucaRayCast(cam: luca.CameraInput) CameraInput {
        return .{
            .pixels_num = cam.pixels_num,
            .pixels_size = cam.pixels_size,
            .pos_world = cam.pos_world,
            .rot_world = cam.rot_world,
            .roi_cent_world = cam.roi_cent_world,
            .focal_length = cam.focal_length,
            .principal_point_px = cam.principal_point_px,
            .distort = cam.distort,
            .psf = cam.psf,
            .coord_sys = cam.coord_sys,
            .render_format = cam.render_format,
            .output_files = cam.output_files,
            .mode = .{
                .ray_cast = .{
                    .sub_sample = cam.sub_sample,
                    .subpixel_center_map = cam.subpixel_center_map,
                    .background_value = cam.background_value,
                },
            },
        };
    }

    pub fn fromLucaRayTrace(cam: luca.CameraInput, opts: RayTraceOpts) CameraInput {
        return .{
            .pixels_num = cam.pixels_num,
            .pixels_size = cam.pixels_size,
            .pos_world = cam.pos_world,
            .rot_world = cam.rot_world,
            .roi_cent_world = cam.roi_cent_world,
            .focal_length = cam.focal_length,
            .principal_point_px = cam.principal_point_px,
            .distort = cam.distort,
            .psf = cam.psf,
            .coord_sys = cam.coord_sys,
            .render_format = cam.render_format,
            .output_files = cam.output_files,
            .mode = .{ .ray_trace = opts },
        };
    }

    pub fn asLuca(self: CameraInput) luca.CameraInput {
        return switch (self.mode) {
            .ray_cast => |opts| .{
                .pixels_num = self.pixels_num,
                .pixels_size = self.pixels_size,
                .pos_world = self.pos_world,
                .rot_world = self.rot_world,
                .roi_cent_world = self.roi_cent_world,
                .focal_length = self.focal_length,
                .sub_sample = opts.sub_sample,
                .principal_point_px = self.principal_point_px,
                .background_value = opts.background_value,
                .distort = self.distort,
                .psf = self.psf,
                .coord_sys = self.coord_sys,
                .subpixel_center_map = opts.subpixel_center_map,
                .render_format = self.render_format,
                .output_files = self.output_files,
            },
            .ray_trace => |opts| .{
                .pixels_num = self.pixels_num,
                .pixels_size = self.pixels_size,
                .pos_world = self.pos_world,
                .rot_world = self.rot_world,
                .roi_cent_world = self.roi_cent_world,
                .focal_length = self.focal_length,
                .sub_sample = 1,
                .principal_point_px = self.principal_point_px,
                .background_value = opts.background_color.vec[0],
                .distort = self.distort,
                .psf = self.psf,
                .coord_sys = self.coord_sys,
                .subpixel_center_map = .per_tile,
                .render_format = self.render_format,
                .output_files = self.output_files,
            },
        };
    }
};

pub const SaveStrategy = enum {
    memory,
    disk,
    both,
};

pub const RenderConfig = struct {
    save_strategy: SaveStrategy = .memory,
    output_name_format: []const u8 = "rtimage_{frame}_cam{camera}",
    ambient_refractive_index: F = 1.0003,
    parallel: ParallelConfig = .auto,
    report_perf: bool = false,
};

pub const FrameBenchCapture = struct {
    bvh_build_ns: u64 = 0,
    render_ns: u64 = 0,
    save_ns: u64 = 0,
    primary_rays: u64 = 0,
    bvh_nodes: usize = 0,
};

pub const EndToEndTimes = struct {
    scene_prep_ns: u64 = 0,
    bvh_build_ns: u64 = 0,
    render_ns: u64 = 0,
    save_ns: u64 = 0,
    total_ns: u64 = 0,
};

pub const RenderAdvancedOptions = struct {
    /// Optional per-(frame, camera) timing capture in frame-major, camera-minor order.
    bench_capture: ?[]FrameBenchCapture = null,
    /// Optional end-to-end stage timings (scene prep, BVH build, render, save).
    end_to_end_capture: ?*EndToEndTimes = null,
};

pub const HitRecord = struct {
    point_intersection: Vec3F = Vec3F.initZeros(),
    normal_surface: Vec3F = Vec3F.initZeros(),
    normal_shading: Vec3F = Vec3F.initZeros(),
    elem_interp_coords: Vec3F = Vec3F.initZeros(),
    face_color: Vec3F = Vec3F.initZeros(),
    emission: Vec3F = Vec3F.initZeros(),
    channels: [luca.max_channels]F = @splat(0.0),
    t: F = std.math.inf(F),
    material: Material = .unlit,
    hit_blas_idx: i32 = -1,

    pub inline fn normalizeAndFlipNormals(self: *HitRecord, ray: ray_mod.Ray) void {
        self.normal_shading = ray_mod.vec3StableNormalized(self.normal_shading);
        self.normal_surface = ray_mod.vec3StableNormalized(self.normal_surface);
        if (ray.direction.dot(self.normal_surface) > 0.0) {
            self.normal_surface = ray_mod.vec3Negate(self.normal_surface);
        }
    }

    pub inline fn alignNormals(self: *HitRecord) void {
        if (self.normal_shading.dot(self.normal_surface) < 0.0) {
            self.normal_shading = ray_mod.vec3Negate(self.normal_shading);
        }
    }
};

pub const InteriorEntry = struct {
    absorption: Vec3F = Vec3F.initZeros(),
    refractive_index: F = 1.0003,
    priority: i32 = -1,
    blas_idx: i32 = -1,
};

pub const RayState = struct {
    ray: ray_mod.Ray = .{},
    accumulated_color: Vec3F = Vec3F.initOnes(),
    interior_list: [interior_list_max]InteriorEntry = undefined,
    sampler: luca.SobolSampler = .{},
    depth: u32 = 0,
    interior_count: u8 = 0,
};
