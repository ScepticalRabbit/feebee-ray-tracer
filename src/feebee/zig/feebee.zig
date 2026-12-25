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

// Re-exported Luca modules
pub const meshtypes = luca.meshtypes;
pub const fieldtypes = luca.fieldtypes;
pub const shapefun = luca.shapefun;
pub const normals = luca.normals;
pub const sobol = luca.sobol;
pub const cameratypes = luca.cameratypes;
pub const cameraframeops = luca.cameraframeops;
pub const cameraio = luca.cameraio;
pub const cameramodels = luca.cameramodels;
pub const cameraprojops = luca.cameraprojops;
pub const texturetypes = luca.texturetypes;
pub const textureops = luca.textureops;
pub const speckleconfig = luca.speckleconfig;
pub const speckleparams = luca.speckleparams;
pub const shadertypes = luca.shadertypes;
pub const shaderops = luca.shaderops;
pub const shadereval = luca.shadereval;
pub const shaderfunc = luca.shaderfunc;
pub const shaderpipe = luca.shaderpipe;
pub const sceneops = luca.sceneops;
pub const imageops = luca.imageops;
pub const imageio = luca.imageio;
pub const csvio = luca.csvio;
pub const meshio = luca.meshio;
pub const uvio = luca.uvio;
pub const rotation = luca.rotation;
pub const parachunkexec = luca.parachunkexec;

// Native Feebee modules
pub const ray = @import("ray.zig");
pub const raycommon = @import("raycommon.zig");
pub const raycast = @import("raycast.zig");
pub const raytrace = @import("raytrace.zig");
pub const types = @import("types.zig");
pub const sceneprep = @import("sceneprep.zig");
pub const bvh = @import("bvh.zig");
pub const tinycurvebvh = @import("tinycurvebvh.zig");
pub const tinybvh = @import("tinybvh.zig");
pub const accel = @import("accel.zig");
pub const intersect = @import("intersect.zig");
pub const materials = @import("materials.zig");
pub const scalingpolicy = @import("scalingpolicy.zig");
pub const render_mod = @import("render.zig");
pub const benchio = @import("benchio.zig");

// Shared Luca top-level types
pub const MeshType = luca.MeshType;
pub const NormalType = luca.NormalType;
pub const Coords = luca.Coords;
pub const Connect = luca.Connect;
pub const Field = luca.Field;
pub const UVMap = luca.UVMap;
pub const Rotation = luca.Rotation;
pub const SimDataFiles = luca.SimDataFiles;
pub const SimData = luca.SimData;
pub const SobolSampler = luca.SobolSampler;

pub const CameraCoordSys = luca.CameraCoordSys;
pub const SubPixelCenterMap = luca.SubPixelCenterMap;
pub const FOVScaling = luca.FOVScaling;
pub const FrameFitMode = luca.FrameFitMode;
pub const OrbitCam = luca.OrbitCam;
pub const StereoPairPosRot = luca.StereoPairPosRot;
pub const CameraPlaneMetrics = luca.CameraPlaneMetrics;
pub const BrownConParams = luca.BrownConParams;
pub const BrownConExtParams = luca.BrownConExtParams;
pub const BrownConPoly = luca.BrownConPoly;
pub const BrownConExtPolyParams = luca.BrownConExtPolyParams;
pub const PolyMap = luca.PolyMap;
pub const PolyMode = luca.PolyMode;
pub const DistortParams = luca.DistortParams;
pub const DistortModel = luca.DistortModel;
pub const PointSpreadFunc = luca.PointSpreadFunc;
pub const SeparablePSF = luca.SeparablePSF;
pub const PixelBoxPSF = luca.PixelBoxPSF;
pub const GaussianPSF = luca.GaussianPSF;
pub const AnisotropicGaussianPSF = luca.AnisotropicGaussianPSF;

pub const TexSamp = luca.TexSamp;
pub const TexSampMode = luca.TexSampMode;
pub const TexSampConfig = luca.TexSampConfig;
pub const TexDataFix = luca.TexDataFix;
pub const TexDataDyn = luca.TexDataDyn;

pub const MeshShaderSetInput = luca.MeshShaderSetInput;
pub const ShaderMonoInput = luca.ShaderMonoInput;
pub const SpeckleInput = luca.SpeckleInput;
pub const SpeckleParams = luca.SpeckleParams;
pub const Disk2DParams = luca.Disk2DParams;
pub const Gaussian2DParams = luca.Gaussian2DParams;
pub const Perlin2DParams = luca.Perlin2DParams;
pub const ShaderPipeInput = luca.ShaderPipeInput;
pub const ShaderPipeStageInput = luca.ShaderPipeStageInput;
pub const PipeSourceInput = luca.PipeSourceInput;
pub const NodalInput = luca.NodalInput;
pub const ElemInput = luca.ElemInput;
pub const FuncInput = luca.FuncInput;
pub const FuncMultiInput = luca.FuncMultiInput;
pub const TexInput = luca.TexInput;
pub const RenderFormat = luca.RenderFormat;
pub const ScaleOver = luca.ScaleOver;
pub const FuncCoordMode = luca.FuncCoordMode;
pub const FuncShaderBuiltin = luca.FuncShaderBuiltin;
pub const FuncShaderParams = luca.FuncShaderParams;
pub const FuncChannel = luca.FuncChannel;
pub const RegisterKind = luca.RegisterKind;
pub const Register = luca.Register;
pub const ResolverOp = luca.ResolverOp;
pub const SpectralBandResponse = luca.SpectralBandResponse;
pub const ResolverInput = luca.ResolverInput;
pub const LookupTable = luca.LookupTable;
pub const ScaleStrategy = luca.ScaleStrategy;

pub const ImageFormat = luca.ImageFormat;
pub const ImageSaveOpts = luca.ImageSaveOpts;
pub const CodePacking = luca.CodePacking;
pub const LoadedCamera = luca.LoadedCamera;
pub const LoadedStereoPair = luca.LoadedStereoPair;
pub const max_channels = luca.max_channels;

// Feebee-specific types & entry points
pub const ObjectType = types.ObjectType;
pub const RefractiveOpts = types.RefractiveOpts;
pub const Material = types.Material;
pub const HighOrdAabbStrat = types.HighOrdAabbStrat;
pub const BvhConfig = types.BvhConfig;
pub const BezierConfig = types.BezierConfig;
pub const MeshBvh = types.MeshBvh;
pub const ResolvedMeshBvh = types.ResolvedMeshBvh;
pub const resolveMeshBvh = types.resolveMeshBvh;
pub const MeshInput = types.MeshInput;
pub const ThinLensOpts = types.ThinLensOpts;
pub const RayCastOpts = types.RayCastOpts;
pub const RayTraceOpts = types.RayTraceOpts;
pub const CameraMode = types.CameraMode;
pub const CameraInput = types.CameraInput;
pub const SaveStrategy = types.SaveStrategy;
pub const RenderConfig = types.RenderConfig;
pub const ParallelConfig = types.ParallelConfig;
pub const FrameBenchCapture = types.FrameBenchCapture;
pub const EndToEndTimes = types.EndToEndTimes;
pub const RenderAdvancedOptions = types.RenderAdvancedOptions;

pub const calcAllFramesImageDims = render_mod.calcAllFramesImageDims;
pub const render = render_mod.render;
pub const renderInto = render_mod.renderInto;
pub const renderAdvanced = render_mod.renderAdvanced;
pub const renderAdvancedInto = render_mod.renderAdvancedInto;
