// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Entry point for `zig build test-verif`: replicates Riley's focused analytic
//! verification suite (`A1 element solver`, `A2 lens reprojection`, `B silhouette and
//! edge crossings`, `A1 and C material reprojection`, `E visibility`, `F production
//! strip folds`, `distortion roundtrip`, and `distortion oracle`) for Feebee's
//! `.ray_cast` mode and intersection kernels.

const std = @import("std");
const internals = @import("feebee_internal");
const feebee = @import("feebee");
const support = @import("tests/test_support.zig");
const solver = @import("tests/test_verif_solver.zig");
const atoc = @import("tests/test_verif_atoc.zig");
const visibility = @import("tests/test_verif_visibility.zig");
const fold_gate = @import("tests/test_verif_fold_gate.zig");
const distort = @import("tests/test_verif_distortion.zig");

comptime {
    if (feebee.F != f64 or internals.buildconfig.default_simd != .on) {
        @compileError("test_verif.zig requires precision=f64 and simd=on");
    }
}

test "focused analytic verification suite" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    support.beginSuiteRun();

    try support.printStatus(io, "\nRunning Feebee verification tests (.ray_cast).\n\n", .{});
    try support.runCase(allocator, io, "A1 element solver", solver.run);
    try support.runCase(allocator, io, "A2 lens reprojection", atoc.runLens);
    try support.runCase(allocator, io, "B silhouette and edge crossings", atoc.runBoundary);
    try support.runCase(allocator, io, "A1 and C material reprojection", atoc.runMaterial);
    try support.runCase(allocator, io, "E visibility", visibility.run);
    try support.runCase(allocator, io, "F production strip folds", fold_gate.run);
    try support.runCase(allocator, io, "distortion roundtrip", distort.runRoundtrip);
    try support.runCase(allocator, io, "distortion oracle", distort.runOracle);

    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = support.durationToSeconds(start, end);
    try support.printStatus(
        io,
        "\nVerification tests took {d:.3} seconds.\n",
        .{elapsed_s},
    );
    try support.finishSuiteRun(io);
}
