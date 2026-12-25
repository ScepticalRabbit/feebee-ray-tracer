// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
// Adapted from Riley (Copyright (c) 2025-2026 scepticalrabbit & James Panayis, MIT)
// and C++ Feebee rtiowriter (Copyright (c) 2025 The Computer Aided Validation Team, MIT)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const BitDepth = enum(u8) {
    bit_8 = 8,
    bit_10 = 10,
    bit_12 = 12,
    bit_16 = 16,

    pub fn maxCodeRange(self: BitDepth) u32 {
        return switch (self) {
            .bit_8 => 255,
            .bit_10 => 1023,
            .bit_12 => 4095,
            .bit_16 => 65535,
        };
    }
};

pub const ChannelCount = enum(u8) {
    mono = 1,
    rgb = 3,
};

pub const OutputFormat = enum(u8) {
    ppm = 0,
    tiff_8bit = 1,
    tiff_16bit = 2,
    bmp_8bit = 3,
    bmp_24bit = 4,

    pub fn extension(self: OutputFormat) []const u8 {
        return switch (self) {
            .ppm => ".ppm",
            .tiff_8bit, .tiff_16bit => ".tiff",
            .bmp_8bit, .bmp_24bit => ".bmp",
        };
    }
};

pub const FloatImage = struct {
    width: usize,
    height: usize,
    channels: usize,
    data: []F,

    pub fn deinit(self: *FloatImage, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.data);
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

/// Save an interleaved `[height][width][channels]` float image (`channels` = 1 or 3)
/// in the requested Feebee file format (matching C++ Feebee quantization and headers).
pub fn saveFeebeeImage(
    io: std.Io,
    out_dir: std.Io.Dir,
    base_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
    format: OutputFormat,
    bit_depth: BitDepth,
    channel_count: ChannelCount,
) !void {
    std.debug.assert(src_channels == 1 or src_channels == 3);
    std.debug.assert(pixels.len >= height * width * src_channels);

    var name_buf: [512]u8 = undefined;
    const file_name = try std.fmt.bufPrint(
        &name_buf,
        "{s}{s}",
        .{ base_name, format.extension() },
    );

    switch (format) {
        .ppm => try savePPM(io, out_dir, file_name, pixels, height, width, src_channels),
        .bmp_8bit => try saveBMP8(
            io,
            out_dir,
            file_name,
            pixels,
            height,
            width,
            src_channels,
        ),
        .bmp_24bit => try saveBMP24(
            io,
            out_dir,
            file_name,
            pixels,
            height,
            width,
            src_channels,
        ),
        .tiff_8bit => try saveTIFF8(
            io,
            out_dir,
            file_name,
            pixels,
            height,
            width,
            src_channels,
            channel_count,
        ),
        .tiff_16bit => try saveTIFF16(
            io,
            out_dir,
            file_name,
            pixels,
            height,
            width,
            src_channels,
            bit_depth,
            channel_count,
        ),
    }
}

/// Save a lossless little-endian binary float64 image (`FIMG` header + interleaved payload).
pub fn saveFIMG(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    channels: usize,
) !void {
    std.debug.assert(pixels.len >= height * width * channels);

    var file = try out_dir.createFile(io, file_name, .{});
    defer file.close(io);

    var write_buf: [8192]u8 = undefined;
    var file_writer = file.writer(io, &write_buf);
    const writer = &file_writer.interface;

    try writer.print("FIMG64\n{d} {d} {d}\n", .{ width, height, channels });
    for (0..(height * width * channels)) |ii| {
        const val_f64: f64 = @floatCast(pixels[ii]);
        const bits: u64 = @bitCast(val_f64);
        try writer.writeInt(u64, bits, .little);
    }
    try file_writer.flush();
}

/// Load a lossless `FIMG64` file (written by `saveFIMG` or Python export scripts).
pub fn loadFIMG(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !FloatImage {
    const cwd = std.Io.Dir.cwd();
    var file = try cwd.openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    var read_buf: [8192]u8 = undefined;
    var file_reader = file.reader(io, &read_buf);
    const reader = &file_reader.interface;

    const magic = (try reader.takeDelimiter('\n')) orelse return error.InvalidFIMG;
    if (!std.mem.eql(u8, std.mem.trim(u8, magic, " \r\t"), "FIMG64")) {
        return error.InvalidFIMG;
    }

    const dims_line = (try reader.takeDelimiter('\n')) orelse return error.InvalidFIMG;
    var iter = std.mem.tokenizeScalar(u8, std.mem.trim(u8, dims_line, " \r\t"), ' ');
    const width_str = iter.next() orelse return error.InvalidFIMG;
    const height_str = iter.next() orelse return error.InvalidFIMG;
    const ch_str = iter.next() orelse return error.InvalidFIMG;

    const width = try std.fmt.parseInt(usize, width_str, 10);
    const height = try std.fmt.parseInt(usize, height_str, 10);
    const channels = try std.fmt.parseInt(usize, ch_str, 10);
    const total = width * height * channels;

    const data = try outer_alloc.alloc(F, total);
    errdefer outer_alloc.free(data);

    for (0..total) |ii| {
        const bits = try reader.takeInt(u64, .little);
        const val_f64: f64 = @bitCast(bits);
        data[ii] = @floatCast(val_f64);
    }

    return .{
        .width = width,
        .height = height,
        .channels = channels,
        .data = data,
    };
}

/// Load an uncompressed 8-bit grayscale BMP as a `[height][width]` normalized float image.
pub fn loadBMP8(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !FloatImage {
    const cwd = std.Io.Dir.cwd();
    var file = try cwd.openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);

    var read_buf: [8192]u8 = undefined;
    var file_reader = file.reader(io, &read_buf);
    const reader = &file_reader.interface;

    const sig0 = try reader.takeByte();
    const sig1 = try reader.takeByte();
    if (sig0 != 'B' or sig1 != 'M') {
        return error.InvalidBMP;
    }
    _ = try reader.takeInt(u32, .little); // file size
    _ = try reader.takeInt(u32, .little); // reserved
    const pixel_offset = try reader.takeInt(u32, .little);

    const dib_size = try reader.takeInt(u32, .little);
    if (dib_size < 40 or pixel_offset < 14 + dib_size) {
        return error.InvalidBMP;
    }
    const width_i32 = try reader.takeInt(i32, .little);
    const height_i32 = try reader.takeInt(i32, .little);
    const planes = try reader.takeInt(u16, .little);
    const bpp = try reader.takeInt(u16, .little);
    const compression = try reader.takeInt(u32, .little);
    if (width_i32 <= 0 or height_i32 == 0 or planes != 1 or bpp != 8 or compression != 0) {
        return error.UnsupportedBMP;
    }

    const width: usize = @intCast(width_i32);
    const top_down = height_i32 < 0;
    const height: usize = @intCast(@abs(height_i32));

    // Skip remaining header + palette bytes up to pixel_offset (already read 34 bytes).
    const skip_bytes: usize = @as(usize, pixel_offset) - 34;
    for (0..skip_bytes) |_| {
        _ = try reader.takeByte();
    }

    const row_stride: usize = (width + 3) & ~@as(usize, 3);
    const row_pad: usize = row_stride - width;
    const data = try outer_alloc.alloc(F, width * height);
    errdefer outer_alloc.free(data);

    for (0..height) |rr| {
        const dst_row = if (top_down) rr else (height - 1 - rr);
        const row_base = dst_row * width;
        for (0..width) |cc| {
            const byte = try reader.takeByte();
            data[row_base + cc] = @as(F, @floatFromInt(byte)) / 255.0;
        }
        for (0..row_pad) |_| {
            _ = try reader.takeByte();
        }
    }

    return .{
        .width = width,
        .height = height,
        .channels = 1,
        .data = data,
    };
}

// --------------------------------------------------------------------------------------
// Private Helper Functions
// --------------------------------------------------------------------------------------

inline fn clamp01(val: F) F {
    return std.math.clamp(val, @as(F, 0.0), @as(F, 1.0));
}

inline fn quantize8(val: F) u8 {
    return @intFromFloat(clamp01(val) * 255.999);
}

inline fn quantize16(val: F, max_code: u32) u16 {
    const scale: F = @floatFromInt(max_code);
    return @intFromFloat(clamp01(val) * scale + 0.5);
}

inline fn pixelChannel(
    pixels: []const F,
    width: usize,
    src_channels: usize,
    row: usize,
    col: usize,
    ch: usize,
) F {
    const idx = (row * width + col) * src_channels;
    if (src_channels == 1) {
        return pixels[idx];
    }
    return pixels[idx + ch];
}

fn savePPM(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
) !void {
    var file = try out_dir.createFile(io, file_name, .{});
    defer file.close(io);

    var write_buf: [8192]u8 = undefined;
    var file_writer = file.writer(io, &write_buf);
    const writer = &file_writer.interface;

    try writer.print("P3\n{d} {d}\n255\n", .{ width, height });
    for (0..height) |rr| {
        for (0..width) |cc| {
            const red = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 0));
            const grn = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 1));
            const blu = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 2));
            try writer.print("{d} {d} {d}\n", .{ red, grn, blu });
        }
    }
    try file_writer.flush();
}

fn saveBMP24(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
) !void {
    var file = try out_dir.createFile(io, file_name, .{});
    defer file.close(io);

    var write_buf: [8192]u8 = undefined;
    var file_writer = file.writer(io, &write_buf);
    const writer = &file_writer.interface;

    const width_u32: u32 = @intCast(width);
    const height_u32: u32 = @intCast(height);
    const row_stride: u32 = (width_u32 * 3 + 3) & ~@as(u32, 3);
    const row_pad: u32 = row_stride - width_u32 * 3;
    const pixel_bytes: u32 = row_stride * height_u32;
    const header_size: u32 = 54;
    const file_size: u32 = header_size + pixel_bytes;

    try writer.writeAll("BM");
    try writer.writeInt(u32, file_size, .little);
    try writer.writeInt(u16, 0, .little);
    try writer.writeInt(u16, 0, .little);
    try writer.writeInt(u32, header_size, .little);

    try writer.writeInt(u32, 40, .little);
    try writer.writeInt(i32, @intCast(width_u32), .little);
    try writer.writeInt(i32, @intCast(height_u32), .little);
    try writer.writeInt(u16, 1, .little);
    try writer.writeInt(u16, 24, .little);
    try writer.writeInt(u32, 0, .little);
    try writer.writeInt(u32, pixel_bytes, .little);
    try writer.writeInt(i32, 2835, .little);
    try writer.writeInt(i32, 2835, .little);
    try writer.writeInt(u32, 0, .little);
    try writer.writeInt(u32, 0, .little);

    var rr: usize = height;
    while (rr > 0) {
        rr -= 1;
        for (0..width) |cc| {
            const blu = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 2));
            const grn = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 1));
            const red = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 0));
            try writer.writeByte(blu);
            try writer.writeByte(grn);
            try writer.writeByte(red);
        }
        for (0..row_pad) |_| {
            try writer.writeByte(0);
        }
    }
    try file_writer.flush();
}

fn saveBMP8(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
) !void {
    var file = try out_dir.createFile(io, file_name, .{});
    defer file.close(io);

    var write_buf: [8192]u8 = undefined;
    var file_writer = file.writer(io, &write_buf);
    const writer = &file_writer.interface;

    const width_u32: u32 = @intCast(width);
    const height_u32: u32 = @intCast(height);
    const row_stride: u32 = (width_u32 + 3) & ~@as(u32, 3);
    const row_pad: u32 = row_stride - width_u32;
    const pixel_bytes: u32 = row_stride * height_u32;
    const palette_size: u32 = 256 * 4;
    const data_offset: u32 = 54 + palette_size;
    const file_size: u32 = data_offset + pixel_bytes;

    try writer.writeAll("BM");
    try writer.writeInt(u32, file_size, .little);
    try writer.writeInt(u16, 0, .little);
    try writer.writeInt(u16, 0, .little);
    try writer.writeInt(u32, data_offset, .little);

    try writer.writeInt(u32, 40, .little);
    try writer.writeInt(i32, @intCast(width_u32), .little);
    try writer.writeInt(i32, @intCast(height_u32), .little);
    try writer.writeInt(u16, 1, .little);
    try writer.writeInt(u16, 8, .little);
    try writer.writeInt(u32, 0, .little);
    try writer.writeInt(u32, pixel_bytes, .little);
    try writer.writeInt(i32, 2835, .little);
    try writer.writeInt(i32, 2835, .little);
    try writer.writeInt(u32, 256, .little);
    try writer.writeInt(u32, 256, .little);

    for (0..256) |ii| {
        const val: u8 = @intCast(ii);
        try writer.writeByte(val);
        try writer.writeByte(val);
        try writer.writeByte(val);
        try writer.writeByte(0);
    }

    var rr: usize = height;
    while (rr > 0) {
        rr -= 1;
        for (0..width) |cc| {
            const val = quantize8(pixelChannel(pixels, width, src_channels, rr, cc, 0));
            try writer.writeByte(val);
        }
        for (0..row_pad) |_| {
            try writer.writeByte(0);
        }
    }
    try file_writer.flush();
}

fn writeTiffTag(writer: anytype, id: u16, typ: u16, count: u32, value: u32) !void {
    try writer.writeInt(u16, id, .little);
    try writer.writeInt(u16, typ, .little);
    try writer.writeInt(u32, count, .little);
    try writer.writeInt(u32, value, .little);
}

fn saveTIFF8(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
    channel_count: ChannelCount,
) !void {
    try saveTIFFCommon(
        io,
        out_dir,
        file_name,
        pixels,
        height,
        width,
        src_channels,
        false,
        .bit_8,
        channel_count,
    );
}

fn saveTIFF16(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
    bit_depth: BitDepth,
    channel_count: ChannelCount,
) !void {
    try saveTIFFCommon(
        io,
        out_dir,
        file_name,
        pixels,
        height,
        width,
        src_channels,
        true,
        bit_depth,
        channel_count,
    );
}

fn saveTIFFCommon(
    io: std.Io,
    out_dir: std.Io.Dir,
    file_name: []const u8,
    pixels: []const F,
    height: usize,
    width: usize,
    src_channels: usize,
    is_16bit: bool,
    bit_depth: BitDepth,
    channel_count: ChannelCount,
) !void {
    var file = try out_dir.createFile(io, file_name, .{});
    defer file.close(io);

    var write_buf: [8192]u8 = undefined;
    var file_writer = file.writer(io, &write_buf);
    const writer = &file_writer.interface;

    const width_u32: u32 = @intCast(width);
    const height_u32: u32 = @intCast(height);
    const spp: u16 = @backingInt(channel_count);
    const bits_per_sample: u16 = if (is_16bit) 16 else 8;
    const bytes_per_sample: u32 = if (is_16bit) 2 else 1;
    const photometric: u16 = if (channel_count == .rgb) 2 else 1;
    const pixel_bytes: u32 = width_u32 * height_u32 * @as(u32, spp) * bytes_per_sample;
    const pixel_offset: u32 = 8;

    const bps_array_bytes: u32 = if (channel_count == .rgb) 6 else 0;
    const ifd_offset: u32 = pixel_offset + pixel_bytes;
    const bps_offset: u32 = ifd_offset + 2 + 10 * 12 + 4;
    const max_code = bit_depth.maxCodeRange();

    try writer.writeAll("II");
    try writer.writeInt(u16, 42, .little);
    try writer.writeInt(u32, ifd_offset, .little);

    for (0..height) |rr| {
        for (0..width) |cc| {
            for (0..spp) |ch| {
                const raw = pixelChannel(pixels, width, src_channels, rr, cc, ch);
                if (is_16bit) {
                    try writer.writeInt(u16, quantize16(raw, max_code), .little);
                } else {
                    try writer.writeByte(quantize8(raw));
                }
            }
        }
    }

    try writer.writeInt(u16, 10, .little);
    try writeTiffTag(writer, 256, 4, 1, width_u32);
    try writeTiffTag(writer, 257, 4, 1, height_u32);
    if (channel_count == .rgb) {
        try writeTiffTag(writer, 258, 3, 3, bps_offset);
    } else {
        try writeTiffTag(writer, 258, 3, 1, bits_per_sample);
    }
    try writeTiffTag(writer, 259, 3, 1, 1);
    try writeTiffTag(writer, 262, 3, 1, photometric);
    try writeTiffTag(writer, 273, 4, 1, pixel_offset);
    try writeTiffTag(writer, 277, 3, 1, spp);
    try writeTiffTag(writer, 278, 4, 1, height_u32);
    try writeTiffTag(writer, 279, 4, 1, pixel_bytes);
    try writeTiffTag(writer, 296, 3, 1, 2);
    try writer.writeInt(u32, 0, .little);

    if (bps_array_bytes > 0) {
        for (0..3) |_| {
            try writer.writeInt(u16, bits_per_sample, .little);
        }
    }
    try file_writer.flush();
}
