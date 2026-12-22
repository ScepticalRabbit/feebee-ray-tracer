// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley (Copyright (c) 2025-2026 scepticalrabbit & James Panayis, MIT)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;

const csvio = @import("csvio.zig");
const meshtypes = @import("meshtypes.zig");
const fieldtypes = @import("fieldtypes.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const SimData = struct {
    coords: meshtypes.Coords,
    connect: meshtypes.Connect,
    field: ?fieldtypes.Field,
    disp: ?fieldtypes.Field,

    pub fn deinit(self: *SimData, outer_alloc: std.mem.Allocator) void {
        self.coords.deinit(outer_alloc);
        self.connect.deinit(outer_alloc);
        if (self.field) |*fld| {
            fld.deinit(outer_alloc);
        }
        if (self.disp) |*dsp| {
            dsp.deinit(outer_alloc);
        }
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn parseCoords(
    outer_alloc: std.mem.Allocator,
    csv_lines: *const std.ArrayList([]const u8),
) !meshtypes.Coords {
    const coord_count: usize = csv_lines.items.len;
    var coords = try meshtypes.Coords.initAlloc(outer_alloc, coord_count);
    errdefer coords.deinit(outer_alloc);

    const num_coords: u8 = 3;
    var num_count: u8 = 0;

    for (csv_lines.items, 0..) |line_str, ii| {
        var split_iter = std.mem.splitScalar(u8, line_str, ',');
        while (split_iter.next()) |num_str| {
            const num = try std.fmt.parseFloat(F, std.mem.trim(u8, num_str, " \r\t"));
            coords.mat.set(ii, num_count, num);
            num_count += 1;
            if (num_count >= num_coords) {
                num_count = 0;
                break;
            }
        }
    }

    return coords;
}

pub fn parseConnect(
    outer_alloc: std.mem.Allocator,
    csv_lines: *const std.ArrayList([]const u8),
) !meshtypes.Connect {
    const elem_count = csv_lines.items.len;
    var split_iter = std.mem.splitScalar(u8, csv_lines.items[0], ',');
    var nodes_per_elem: usize = 0;
    while (split_iter.next()) |num_str| {
        if (std.mem.trim(u8, num_str, " \r\t").len > 0) {
            nodes_per_elem += 1;
        }
    }

    var connect = try meshtypes.Connect.initAlloc(
        outer_alloc,
        elem_count,
        nodes_per_elem,
    );
    errdefer connect.deinit(outer_alloc);

    for (csv_lines.items, 0..) |line_str, ii| {
        var node_idx: usize = 0;
        var row_iter = std.mem.splitScalar(u8, line_str, ',');
        while (row_iter.next()) |num_str| {
            const trimmed = std.mem.trim(u8, num_str, " \r\t");
            if (trimmed.len == 0) continue;
            const num_f = try std.fmt.parseFloat(F, trimmed);
            const num_i: usize = @intFromFloat(num_f);
            connect.table_mem[ii * nodes_per_elem + node_idx] = num_i;
            node_idx += 1;
        }
    }

    return connect;
}

pub fn getFieldTimeN(csv_lines: *const std.ArrayList([]const u8)) usize {
    var split_iter = std.mem.splitScalar(u8, csv_lines.items[0], ',');
    var time_num: usize = 0;
    while (split_iter.next()) |num_str| {
        if (std.mem.trim(u8, num_str, " \r\t").len > 0) {
            time_num += 1;
        }
    }
    return time_num;
}

pub fn parseField(
    csv_lines: *const std.ArrayList([]const u8),
    field_idx: u8,
    field_out: *fieldtypes.Field,
) !void {
    var inds = [_]usize{ 0, 0, field_idx };
    for (csv_lines.items, 0..) |line_str, ii| {
        inds[0] = 0;
        inds[1] = ii;
        var split_iter = std.mem.splitScalar(u8, line_str, ',');
        while (split_iter.next()) |num_str| {
            const trimmed = std.mem.trim(u8, num_str, " \r\t");
            if (trimmed.len == 0) continue;
            const num_f = try std.fmt.parseFloat(F, trimmed);
            field_out.array.set(inds[0..], num_f);
            inds[0] += 1;
        }
    }
}

pub fn loadSimData(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    coord_path: []const u8,
    connect_path: []const u8,
    field_paths: ?[]const []const u8,
    disp_paths: ?[]const []const u8,
) !SimData {
    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    var lines = try csvio.readCsvToList(local_alloc, io, coord_path);
    var coords = try parseCoords(outer_alloc, &lines);
    errdefer coords.deinit(outer_alloc);
    lines.clearRetainingCapacity();

    lines = try csvio.readCsvToList(local_alloc, io, connect_path);
    var connect = try parseConnect(outer_alloc, &lines);
    errdefer connect.deinit(outer_alloc);
    lines.clearRetainingCapacity();

    var field: ?fieldtypes.Field = null;
    errdefer if (field) |*fld| fld.deinit(outer_alloc);
    if (field_paths) |paths| {
        if (paths.len > 0) {
            lines = try csvio.readCsvToList(local_alloc, io, paths[0]);
            const time_num = getFieldTimeN(&lines);
            const coord_num = lines.items.len;
            field = try fieldtypes.Field.initAlloc(
                outer_alloc,
                time_num,
                coord_num,
                @intCast(paths.len),
            );
            try parseField(&lines, 0, &field.?);
            lines.clearRetainingCapacity();

            for (paths[1..], 1..) |path, ii| {
                lines = try csvio.readCsvToList(local_alloc, io, path);
                try parseField(&lines, @intCast(ii), &field.?);
                lines.clearRetainingCapacity();
            }
        }
    }

    var disp: ?fieldtypes.Field = null;
    errdefer if (disp) |*dsp| dsp.deinit(outer_alloc);
    if (disp_paths) |paths| {
        if (paths.len > 0) {
            lines = try csvio.readCsvToList(local_alloc, io, paths[0]);
            const time_num = getFieldTimeN(&lines);
            const coord_num = lines.items.len;
            disp = try fieldtypes.Field.initAlloc(
                outer_alloc,
                time_num,
                coord_num,
                @intCast(paths.len),
            );
            try parseField(&lines, 0, &disp.?);
            lines.clearRetainingCapacity();

            for (paths[1..], 1..) |path, ii| {
                lines = try csvio.readCsvToList(local_alloc, io, path);
                try parseField(&lines, @intCast(ii), &disp.?);
                lines.clearRetainingCapacity();
            }
        }
    }

    return .{
        .coords = coords,
        .connect = connect,
        .field = field,
        .disp = disp,
    };
}
