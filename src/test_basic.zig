// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

//! Entry point for `zig build test-basic`: replicates Riley's `test-basic` suite
//! (`oneelem`, `twoshapes`, `featurezoo`, `shaderpipe`) using Feebee's `.ray_cast`
//! mode and compares against Feebee-specific basic regression renders.

const std = @import("std");
const support = @import("tests/test_support.zig");
const oneelem = @import("tests/test_basic_oneelem.zig");
const twoshapes = @import("tests/test_basic_twoshapes.zig");
const featurezoo = @import("tests/test_basic_featurezoo.zig");
const shaderpipe = @import("tests/test_basic_shaderpipe.zig");

test "basic test suite" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    support.beginSuiteRun();

    try support.printStatus(io, "\nRunning Feebee basic test suite (.ray_cast).\n\n", .{});
    try support.runSuite(allocator, io, "oneelem", oneelem.run);
    try support.runSuite(allocator, io, "twoshapes", twoshapes.run);
    try support.runSuite(allocator, io, "featurezoo", featurezoo.run);
    try support.runSuite(allocator, io, "shaderpipe", shaderpipe.run);

    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = support.durationToSeconds(start, end);
    try support.printStatus(
        io,
        "\nBasic test suite complete. Took {d:.3} seconds.\n\n",
        .{elapsed_s},
    );
    try support.finishSuiteRun(io);
}
