// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

pub const Precision = enum {
    f32,
    f64,

    pub fn defaultSimdVectorWidth(precision: Precision) u32 {
        return switch (precision) {
            .f32 => 16,
            .f64 => 8,
        };
    }
};

pub const SimdMode = enum { off, on };
pub const SimdLeafMode = enum { off, inner4, inner8 };
pub const SimdBvhMode = enum { off, bvh4, bvh8 };
pub const SimdNewtonMode = enum { off, inner, outer, hybrid };
pub const SimdPacketMode = enum { off, sample_packet, tile_2x4, strip_1xs, hybrid };
pub const SimdTexMode = enum { off, inner, outer };
pub const SimdBvhBuildMode = enum { off, on };

pub const Options = struct {
    precision: Precision = .f64,
    simd: SimdMode = .on,
    simd_vector_width: u32 = 0,
    simd_leaf: SimdLeafMode = .inner8,
    simd_bvh: SimdBvhMode = .off,
    simd_newton: SimdNewtonMode = .off,
    simd_packet: SimdPacketMode = .off,
    simd_tex: SimdTexMode = .off,
    simd_bvh_build: SimdBvhBuildMode = .off,
};
