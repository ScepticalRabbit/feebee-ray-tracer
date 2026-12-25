// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const demo_common = @import("demo_common.zig");

pub fn main(init: std.process.Init) !void {
    try demo_common.runExportedDemo(
        init.gpa,
        init.io,
        "data/fast/ex3g_dynamic_fast",
        "out/demo06_dynamic_deformation",
        .{ .format = .tiff, .file_bits = 8, .scaling = .{ .fixed = .{ 0.0, 1.0 } } },
        .mono,
    );
}
