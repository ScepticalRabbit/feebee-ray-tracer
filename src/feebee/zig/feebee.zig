// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Public Zig API for the Feebee ray tracer.

const internals = @import("feebee_internal");
const luca = internals.luca;
const types = internals.types;
const render_mod = internals.render_mod;

pub const F = luca.F;
pub const Vec3F = luca.Vec3F;
pub const initVec3 = luca.lagomath.initVec3;
pub const identityRGB = luca.shaderops.identityRGB;
pub const cameraFromView = internals.benchio.cameraFromView;

// Shared Luca top-level types
pub const MeshType = luca.MeshType;
pub const NormalType = luca.NormalType;
pub const NormalInput = luca.NormalInput;
pub const NormalConnect = luca.NormalConnect;
pub const IndexTable = luca.IndexTable;
pub const Coords = luca.Coords;
pub const Connect = luca.Connect;
pub const Field = luca.Field;
pub const UVInput = luca.UVInput;
pub const UVMap = luca.UVMap;
pub const Rotation = luca.Rotation;

pub const CameraCoordSys = luca.CameraCoordSys;
pub const SubPixelCenterMap = luca.SubPixelCenterMap;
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

// Feebee-specific types & entry points
pub const ObjectType = types.ObjectType;
pub const RefractiveOpts = types.RefractiveOpts;
pub const Material = types.Material;
pub const HighOrdAabbStrat = types.HighOrdAabbStrat;
pub const BvhConfig = types.BvhConfig;
pub const BezierConfig = types.BezierConfig;
pub const MeshBvh = types.MeshBvh;
pub const MeshInput = types.MeshInput;
pub const ThinLensOpts = types.ThinLensOpts;
pub const RayCastOpts = types.RayCastOpts;
pub const RayTraceOpts = types.RayTraceOpts;
pub const CameraMode = types.CameraMode;
pub const CameraInput = types.CameraInput;
pub const SaveStrategy = types.SaveStrategy;
pub const RenderConfig = types.RenderConfig;
pub const ParallelConfig = types.ParallelConfig;

pub const initImageBatchArray = luca.imageops.initImageBatchArray;
pub const calcAllFramesImageDims = render_mod.calcAllFramesImageDims;
pub const render = render_mod.render;
pub const renderInto = render_mod.renderInto;
