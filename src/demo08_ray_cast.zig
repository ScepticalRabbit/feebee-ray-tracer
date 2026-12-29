// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)

const std = @import("std");
const quickstart = @import("demo00_quickstart.zig");

pub fn main(init: std.process.Init) !void {
    try quickstart.run(init, true, "out/demo08_ray_cast");
}
