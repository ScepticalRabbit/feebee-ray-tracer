// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Public Zig API for the Feebee ray tracer.

const luca = @import("luca");

pub const buildconfig = @import("buildconfig.zig");
pub const F = luca.F;
pub const Vec2F = luca.Vec2F;
pub const Vec3F = luca.Vec3F;
pub const Mat22F = luca.Mat22F;
pub const Mat33F = luca.Mat33F;
pub const Mat44F = luca.Mat44F;

pub const lagomath = luca.lagomath;

pub const meshtypes = luca.meshtypes;
pub const fieldtypes = luca.fieldtypes;
pub const csvio = luca.csvio;
pub const meshio = luca.meshio;
pub const uvio = luca.uvio;
pub const rotation = luca.rotation;
pub const parachunkexec = luca.parachunkexec;

pub const shapefun = @import("shapefun.zig");
pub const imageio = @import("imageio.zig");
pub const sobol = @import("sobol.zig");
pub const ray = @import("ray.zig");
pub const types = @import("types.zig");
pub const bvh = @import("bvh.zig");
pub const tinycurvebvh = @import("tinycurvebvh.zig");
pub const tinybvh = @import("tinybvh.zig");
pub const accel = @import("accel.zig");
pub const intersect = @import("intersect.zig");
pub const texsampler = @import("texsampler.zig");
pub const materials = @import("materials.zig");
pub const scalingpolicy = @import("scalingpolicy.zig");
pub const render = @import("render.zig");
pub const benchio = @import("benchio.zig");

pub const MeshType = luca.MeshType;
pub const Coords = luca.Coords;
pub const Connect = luca.Connect;
pub const Field = luca.Field;
pub const UVMap = luca.UVMap;
pub const Rotation = luca.Rotation;
pub const BitDepth = imageio.BitDepth;
pub const ChannelCount = imageio.ChannelCount;
pub const OutputFormat = imageio.OutputFormat;

pub const SurfaceType = types.SurfaceType;
pub const MaterialType = types.MaterialType;
pub const ObjectType = types.ObjectType;
pub const ShadingType = types.ShadingType;
pub const RayMode = types.RayMode;
pub const SampleMode = types.SampleMode;
pub const HighOrdAabbStrat = types.HighOrdAabbStrat;
pub const BvhConfig = types.BvhConfig;
pub const BezierConfig = types.BezierConfig;
pub const MeshBvh = types.MeshBvh;
pub const ResolvedMeshBvh = types.ResolvedMeshBvh;
pub const resolveMeshBvh = types.resolveMeshBvh;
pub const isCurvedMesh = types.isCurvedMesh;
pub const TextureSampler = types.TextureSampler;
pub const Texture = types.Texture;
pub const MeshDescriptor = types.MeshDescriptor;
pub const CameraDescriptor = types.CameraDescriptor;
pub const SceneDescriptor = types.SceneDescriptor;
pub const RenderConfig = types.RenderConfig;
pub const ParallelConfig = types.ParallelConfig;
pub const FileOutputConfig = types.FileOutputConfig;
pub const renderScene = render.renderScene;
