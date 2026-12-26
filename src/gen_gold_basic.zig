// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)

const std = @import("std");
const support = @import("tests/test_support.zig");
const oneelem = @import("tests/test_basic_oneelem.zig");
const twoshapes = @import("tests/test_basic_twoshapes.zig");
const featurezoo = @import("tests/test_basic_featurezoo.zig");
const shaderpipe = @import("tests/test_basic_shaderpipe.zig");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 2) return error.ExpectedOutputDirectory;
    const out_dir = if (args.len == 2) args[1] else "gold/basic_feebee_new";
    try std.Io.Dir.cwd().createDir(init.io, out_dir, .default_dir);

    support.basic_gold_output = out_dir;
    support.beginSuiteRun();
    try support.printStatus(init.io, "Generating Feebee basic gold in {s}\n", .{out_dir});
    try support.runSuite(init.gpa, init.io, "oneelem", oneelem.run);
    try support.runSuite(init.gpa, init.io, "twoshapes", twoshapes.run);
    try support.runSuite(init.gpa, init.io, "featurezoo", featurezoo.run);
    try support.runSuite(init.gpa, init.io, "shaderpipe", shaderpipe.run);
    try support.finishSuiteRun(init.io);
}
