// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const meshtypes = @import("meshtypes.zig");
const types = @import("types.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const leaf_simd_width: usize = switch (buildconfig.simd_leaf) {
    .inner8 => 8,
    else => 4,
};

pub const LeafVecF = @Vector(leaf_simd_width, F);

pub const Tri3LeafPack = struct {
    v0x: LeafVecF,
    v0y: LeafVecF,
    v0z: LeafVecF,
    e0x: LeafVecF,
    e0y: LeafVecF,
    e0z: LeafVecF,
    e2x: LeafVecF,
    e2y: LeafVecF,
    e2z: LeafVecF,
    base_elem_idx: u32,
};

pub const Quad4LeafPack = struct {
    blx: LeafVecF,
    bly: LeafVecF,
    blz: LeafVecF,
    brx: LeafVecF,
    bry: LeafVecF,
    brz: LeafVecF,
    elx: LeafVecF,
    ely: LeafVecF,
    elz: LeafVecF,
    erx: LeafVecF,
    ery: LeafVecF,
    erz: LeafVecF,
    etx: LeafVecF,
    ety: LeafVecF,
    etz: LeafVecF,
    qnx: LeafVecF,
    qny: LeafVecF,
    qnz: LeafVecF,
    base_elem_idx: u32,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub inline fn usesSimdLeaf(elem_type: meshtypes.ElementType) bool {
    if (comptime buildconfig.simd_leaf == .off) {
        return false;
    }
    return elem_type == .tri3;
}

pub inline fn leafMaxElements(elem_type: meshtypes.ElementType) usize {
    if (comptime buildconfig.simd_leaf == .inner8) {
        if (elem_type == .tri3) {
            return 8;
        }
    }
    return types.max_elements_per_leaf;
}

pub inline fn packsForLeaf(elem_count: usize) usize {
    return @divCeil(elem_count, leaf_simd_width);
}

pub fn packTri3Leaf(
    coords: []const F,
    elem_indices: []const usize,
    frame_coord_base: usize,
    min_elem: usize,
    leaf_count: usize,
    dst_elem_base: usize,
    dst_packs: []Tri3LeafPack,
) void {
    const W = leaf_simd_width;
    const pack_count = packsForLeaf(leaf_count);
    for (0..pack_count) |pp| {
        var v0x: [W]F = @splat(0.0);
        var v0y: [W]F = @splat(0.0);
        var v0z: [W]F = @splat(0.0);
        var e0x: [W]F = @splat(0.0);
        var e0y: [W]F = @splat(0.0);
        var e0z: [W]F = @splat(0.0);
        var e2x: [W]F = @splat(0.0);
        var e2y: [W]F = @splat(0.0);
        var e2z: [W]F = @splat(0.0);

        const chunk_start = pp * W;
        const chunk_len = @min(W, leaf_count - chunk_start);
        for (0..chunk_len) |ll| {
            const orig_elem = elem_indices[min_elem + chunk_start + ll];
            const src = frame_coord_base + orig_elem * 9;
            const n0x = coords[src + 0];
            const n0y = coords[src + 1];
            const n0z = coords[src + 2];
            v0x[ll] = n0x;
            v0y[ll] = n0y;
            v0z[ll] = n0z;
            e0x[ll] = coords[src + 3] - n0x;
            e0y[ll] = coords[src + 4] - n0y;
            e0z[ll] = coords[src + 5] - n0z;
            e2x[ll] = coords[src + 6] - n0x;
            e2y[ll] = coords[src + 7] - n0y;
            e2z[ll] = coords[src + 8] - n0z;
        }

        dst_packs[pp] = .{
            .v0x = v0x,
            .v0y = v0y,
            .v0z = v0z,
            .e0x = e0x,
            .e0y = e0y,
            .e0z = e0z,
            .e2x = e2x,
            .e2y = e2y,
            .e2z = e2z,
            .base_elem_idx = @intCast(dst_elem_base + chunk_start),
        };
    }
}

pub fn packQuad4Leaf(
    coords: []const F,
    elem_indices: []const usize,
    frame_coord_base: usize,
    min_elem: usize,
    leaf_count: usize,
    dst_elem_base: usize,
    dst_packs: []Quad4LeafPack,
) void {
    const W = leaf_simd_width;
    const pack_count = packsForLeaf(leaf_count);
    for (0..pack_count) |pp| {
        var blx: [W]F = @splat(0.0);
        var bly: [W]F = @splat(0.0);
        var blz: [W]F = @splat(0.0);
        var brx: [W]F = @splat(0.0);
        var bry: [W]F = @splat(0.0);
        var brz: [W]F = @splat(0.0);
        var elx: [W]F = @splat(0.0);
        var ely: [W]F = @splat(0.0);
        var elz: [W]F = @splat(0.0);
        var erx: [W]F = @splat(0.0);
        var ery: [W]F = @splat(0.0);
        var erz: [W]F = @splat(0.0);
        var etx: [W]F = @splat(0.0);
        var ety: [W]F = @splat(0.0);
        var etz: [W]F = @splat(0.0);
        var qnx: [W]F = @splat(0.0);
        var qny: [W]F = @splat(0.0);
        var qnz: [W]F = @splat(0.0);

        const chunk_start = pp * W;
        const chunk_len = @min(W, leaf_count - chunk_start);
        for (0..chunk_len) |ll| {
            const orig_elem = elem_indices[min_elem + chunk_start + ll];
            const src = frame_coord_base + orig_elem * 12;
            const c_blx = coords[src + 0];
            const c_bly = coords[src + 1];
            const c_blz = coords[src + 2];
            const c_brx = coords[src + 3];
            const c_bry = coords[src + 4];
            const c_brz = coords[src + 5];
            const c_trx = coords[src + 6];
            const c_try = coords[src + 7];
            const c_trz = coords[src + 8];
            const c_tlx = coords[src + 9];
            const c_tly = coords[src + 10];
            const c_tlz = coords[src + 11];

            blx[ll] = c_blx;
            bly[ll] = c_bly;
            blz[ll] = c_blz;
            brx[ll] = c_brx;
            bry[ll] = c_bry;
            brz[ll] = c_brz;

            elx[ll] = c_tlx - c_blx;
            ely[ll] = c_tly - c_bly;
            elz[ll] = c_tlz - c_blz;
            erx[ll] = c_trx - c_brx;
            ery[ll] = c_try - c_bry;
            erz[ll] = c_trz - c_brz;
            etx[ll] = c_trx - c_tlx;
            ety[ll] = c_try - c_tly;
            etz[ll] = c_trz - c_tlz;

            const abx = c_brx - c_blx;
            const aby = c_bry - c_bly;
            const abz = c_brz - c_blz;
            const cdx = c_tlx - c_trx;
            const cdy = c_tly - c_try;
            const cdz = c_tlz - c_trz;
            qnx[ll] = aby * cdz - abz * cdy;
            qny[ll] = abz * cdx - abx * cdz;
            qnz[ll] = abx * cdy - aby * cdx;
        }

        dst_packs[pp] = .{
            .blx = blx,
            .bly = bly,
            .blz = blz,
            .brx = brx,
            .bry = bry,
            .brz = brz,
            .elx = elx,
            .ely = ely,
            .elz = elz,
            .erx = erx,
            .ery = ery,
            .erz = erz,
            .etx = etx,
            .ety = ety,
            .etz = etz,
            .qnx = qnx,
            .qny = qny,
            .qnz = qnz,
            .base_elem_idx = @intCast(dst_elem_base + chunk_start),
        };
    }
}
