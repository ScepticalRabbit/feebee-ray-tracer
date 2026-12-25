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
const sobol = @import("sobol.zig");
const imageio = @import("imageio.zig");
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

pub const SurfaceType = enum(u8) {
    solid_color = 0,
    texture = 1,
};

pub const MaterialType = enum(u8) {
    diffuse = 1,
    specular = 2,
    refractive = 3,
    unlit = 4,
};

pub const ObjectType = enum(u8) {
    solid = 0,
    shell = 1,
};

pub const ShadingType = enum(u8) {
    flat = 0,
    blended = 1,
    angle_averaged = 2,
};

pub const RayMode = enum(u8) {
    ray_trace = 0,
    ray_cast = 1,
};

pub const SampleMode = enum(u8) {
    sobol = 0,
    rect = 1,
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

pub inline fn isCurvedMesh(mesh_type: luca.MeshType) bool {
    return mesh_type == .tri6 or mesh_type == .quad8 or mesh_type == .quad9;
}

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

pub const TextureSampler = enum(u8) {
    nearest = 0,
    lanczos_2 = 1,
    lanczos_3 = 2,
    catmull_rom = 3,
    mitchell_netravali = 4,
    bspline = 5,
    quintic_spline = 6,
};

pub const Texture = struct {
    data: []const F = &.{},
    height: usize = 0,
    width: usize = 0,
};

pub const MeshDescriptor = struct {
    element_count: usize,
    element_type: luca.MeshType,
    surface_type: SurfaceType,
    material: MaterialType,
    object_type: ObjectType = .solid,
    priority: i32 = 0,
    refractive_index: F = 1.0003,
    thickness: F = 1.0,
    /// Flat `[frames, elements, nodes_per_element, 3]`.
    coordinates: []const F,
    /// Flat `[frames, elements, nodes_per_element, 3]`.
    normals: []const F,
    /// Solid color only: flat `[frames, elements, 3]`.
    colors: []const F = &.{},
    /// Texture only: flat `[elements, nodes_per_element, 2]`.
    uvs: []const F = &.{},
    /// Texture only: `[texture_height, texture_width]`.
    texture: Texture = .{},
    bvh: MeshBvh = .auto,
};

pub const CameraDescriptor = struct {
    center: Vec3F,
    pixel_00_center: Vec3F,
    pixel_spacing_x: Vec3F,
    pixel_spacing_y: Vec3F,
    defocus_disc_x: Vec3F = Vec3F.initZeros(),
    defocus_disc_y: Vec3F = Vec3F.initZeros(),

    pub fn isThinLens(self: CameraDescriptor) bool {
        const norm_sq = ray_mod.vec3NormSq(self.defocus_disc_x) +
            ray_mod.vec3NormSq(self.defocus_disc_y);
        return norm_sq > 0.0;
    }

    pub fn fromView(
        image_width: usize,
        image_height: usize,
        center: Vec3F,
        target: Vec3F,
        vertical_fov_deg: F,
        focal_length_in: F,
        angle_cone_deg: F,
    ) !CameraDescriptor {
        const view_up = lm.initVec3(F, 0.0, 1.0, 0.0);
        const forward_raw = center.sub(target);
        const dist = ray_mod.vec3Norm(forward_raw);
        if (dist == 0.0) {
            return error.CoincidentCameraPoints;
        }
        const focal_length: F = if (focal_length_in == 0.0) dist else focal_length_in;
        const forward = forward_raw.mulScal(1.0 / dist);
        const right_raw = ray_mod.vec3Cross(view_up, forward_raw);
        const right = ray_mod.vec3StableNormalized(right_raw);
        const up = ray_mod.vec3StableNormalized(ray_mod.vec3Cross(forward_raw, right_raw));

        const fov_rad = vertical_fov_deg * std.math.pi / 180.0;
        const vp_height = 2.0 * @tan(fov_rad * 0.5) * focal_length;
        const aspect = @as(F, @floatFromInt(image_width)) /
            @as(F, @floatFromInt(image_height));
        const vp_width = vp_height * aspect;

        const vp_x = right.mulScal(vp_width);
        const vp_y = up.mulScal(-vp_height);
        const px_x = vp_x.mulScal(1.0 / @as(F, @floatFromInt(image_width)));
        const px_y = vp_y.mulScal(1.0 / @as(F, @floatFromInt(image_height)));

        const upper_left = center
            .sub(forward.mulScal(focal_length))
            .sub(vp_x.mulScal(0.5))
            .sub(vp_y.mulScal(0.5));
        const pixel_00 = upper_left.add(px_x.add(px_y).mulScal(0.5));

        const cone_rad = angle_cone_deg * std.math.pi / 180.0;
        const defocus_radius = focal_length * @tan(cone_rad * 0.5);

        return .{
            .center = center,
            .pixel_00_center = pixel_00,
            .pixel_spacing_x = px_x,
            .pixel_spacing_y = px_y,
            .defocus_disc_x = right.mulScal(defocus_radius),
            .defocus_disc_y = up.mulScal(defocus_radius),
        };
    }
};

pub const SceneDescriptor = struct {
    meshes: []const MeshDescriptor,
    cameras: []const CameraDescriptor,
    frame_count: usize = 1,
    refractive_index: F = 1.0003,
};

pub const RenderConfig = struct {
    image_height: usize,
    image_width: usize,
    samples: usize = 1,
    min_samples: usize = 1,
    adaptive_error_threshold: F = 0.0,
    shading: ShadingType = .flat,
    texture_sampler: TextureSampler = .nearest,
    max_depth: u32 = 2,
    min_refractive_depth: u32 = 4,
    background_color: Vec3F = Vec3F.initZeros(),
    grayscale: bool = false,
    ray_mode: RayMode = .ray_trace,
    sample_mode: SampleMode = .sobol,
    subpx_n: u8 = 1,
    parallel: ParallelConfig = .auto,
};

pub const FileOutputConfig = struct {
    out_dir: std.Io.Dir,
    format: imageio.OutputFormat = .bmp_24bit,
    bit_depth: imageio.BitDepth = .bit_8,
    channel_count: imageio.ChannelCount = .rgb,
};

pub const HitRecord = struct {
    point_intersection: Vec3F = Vec3F.initZeros(),
    normal_surface: Vec3F = Vec3F.initZeros(),
    normal_shading: Vec3F = Vec3F.initZeros(),
    elem_interp_coords: Vec3F = Vec3F.initZeros(),
    face_color: Vec3F = Vec3F.initZeros(),
    emission: Vec3F = Vec3F.initZeros(),
    t: F = std.math.inf(F),
    refractive_index: F = 1.0003,
    thickness: F = 1.0,
    material: MaterialType = .unlit,
    object_type: ObjectType = .solid,
    hit_blas_idx: i32 = -1,
    hit_blas_priority: i32 = 0,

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
    sampler: sobol.SobolSampler = .{},
    depth: u32 = 0,
    interior_count: u8 = 0,
};
