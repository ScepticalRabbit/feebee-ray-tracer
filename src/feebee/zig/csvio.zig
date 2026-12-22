// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley (Copyright (c) 2025-2026 scepticalrabbit & James Panayis, MIT)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn readCsvToList(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !std.ArrayList([]const u8) {
    const cwd = std.Io.Dir.cwd();
    var file = try cwd.openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    var read_buf: [64 * 1024]u8 = undefined;
    var file_reader = file.reader(io, &read_buf);
    const reader = &file_reader.interface;

    var lines: std.ArrayList([]const u8) = .empty;
    errdefer freeCsvLines(outer_alloc, &lines);

    while (try reader.takeDelimiter('\n')) |line| {
        const line_trimmed = std.mem.trim(u8, line, " \r\t");
        if (line_trimmed.len == 0) continue;
        const line_dup = try outer_alloc.dupe(u8, line_trimmed);
        try lines.append(outer_alloc, line_dup);
    }

    return lines;
}

pub fn freeCsvLines(
    outer_alloc: std.mem.Allocator,
    lines: *std.ArrayList([]const u8),
) void {
    for (lines.items) |line| {
        outer_alloc.free(line);
    }
    lines.deinit(outer_alloc);
}

pub fn countCsvCols(line: []const u8) usize {
    var cols_num: usize = 0;
    var iter = std.mem.splitScalar(u8, line, ',');
    while (iter.next()) |cell| {
        if (cell.len > 0) {
            cols_num += 1;
        }
    }
    return cols_num;
}

pub fn loadScalarCsv2D(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !lagomath.NDArray(F) {
    var local_arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer local_arena.deinit();
    const local_alloc = local_arena.allocator();

    const lines = try readCsvToList(local_alloc, io, path);
    return loadScalarCsv2DFromLines(outer_alloc, lines.items);
}

pub fn loadScalarCsv2DFromLines(
    outer_alloc: std.mem.Allocator,
    lines: []const []const u8,
) !lagomath.NDArray(F) {
    if (lines.len == 0) return error.EmptyCsv;

    const rows_num = lines.len;
    const cols_num = countCsvCols(lines[0]);
    var array = try lagomath.NDArray(F).initFlat(
        outer_alloc,
        &[_]usize{ rows_num, cols_num },
    );
    errdefer {
        outer_alloc.free(array.slice);
        array.deinit(outer_alloc);
    }

    for (lines, 0..) |line, rr| {
        var iter = std.mem.splitScalar(u8, line, ',');
        var cc: usize = 0;
        while (iter.next()) |cell| {
            if (cell.len == 0) continue;
            if (cc >= cols_num) return error.CSVColsMismatch;
            const parsed = try parseCellFloat(cell);
            array.set(&[_]usize{ rr, cc }, parsed);
            cc += 1;
        }
        if (cc != cols_num) return error.CSVColsMismatch;
    }

    return array;
}

fn parseCellFloat(cell: []const u8) !F {
    return std.fmt.parseFloat(F, std.mem.trim(u8, cell, " \r\n\t"));
}
