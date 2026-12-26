// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const feebee = @import("feebee");
const common = @import("benchcommon.zig");

const F = feebee.F;

pub const CaseSamples = struct {
    total_elems_vals: []F,
    total_px_vals: []F,
    primary_rays_vals: []F,
    bvh_nodes_vals: []F,
    scene_prep_times: []F,
    bvh_build_times: []F,
    render_times: []F,
    save_times: []F,
    frame_times: []F,
    e2e_times: []F,
    bvh_tp_vals: []F,
    render_tp_vals: []F,
    frame_tp_vals: []F,
    e2e_tp_vals: []F,

    pub fn init(allocator: std.mem.Allocator, runs: usize) !CaseSamples {
        return .{
            .total_elems_vals = try allocator.alloc(F, runs),
            .total_px_vals = try allocator.alloc(F, runs),
            .primary_rays_vals = try allocator.alloc(F, runs),
            .bvh_nodes_vals = try allocator.alloc(F, runs),
            .scene_prep_times = try allocator.alloc(F, runs),
            .bvh_build_times = try allocator.alloc(F, runs),
            .render_times = try allocator.alloc(F, runs),
            .save_times = try allocator.alloc(F, runs),
            .frame_times = try allocator.alloc(F, runs),
            .e2e_times = try allocator.alloc(F, runs),
            .bvh_tp_vals = try allocator.alloc(F, runs),
            .render_tp_vals = try allocator.alloc(F, runs),
            .frame_tp_vals = try allocator.alloc(F, runs),
            .e2e_tp_vals = try allocator.alloc(F, runs),
        };
    }

    pub fn deinit(self: *const CaseSamples, allocator: std.mem.Allocator) void {
        allocator.free(self.total_elems_vals);
        allocator.free(self.total_px_vals);
        allocator.free(self.primary_rays_vals);
        allocator.free(self.bvh_nodes_vals);
        allocator.free(self.scene_prep_times);
        allocator.free(self.bvh_build_times);
        allocator.free(self.render_times);
        allocator.free(self.save_times);
        allocator.free(self.frame_times);
        allocator.free(self.e2e_times);
        allocator.free(self.bvh_tp_vals);
        allocator.free(self.render_tp_vals);
        allocator.free(self.frame_tp_vals);
        allocator.free(self.e2e_tp_vals);
    }

    pub fn record(
        self: *CaseSamples,
        run_idx: usize,
        result: common.BenchResult,
    ) void {
        self.total_elems_vals[run_idx] = @floatFromInt(result.total_elems);
        self.total_px_vals[run_idx] = @floatFromInt(result.total_px);
        self.primary_rays_vals[run_idx] = @floatFromInt(result.primary_rays);
        self.bvh_nodes_vals[run_idx] = @floatFromInt(result.bvh_nodes);
        self.scene_prep_times[run_idx] = result.scene_prep_ms;
        self.bvh_build_times[run_idx] = result.bvh_build_ms;
        self.render_times[run_idx] = result.render_ms;
        self.save_times[run_idx] = result.save_ms;
        self.frame_times[run_idx] = result.frame_ms;
        self.e2e_times[run_idx] = result.e2e_ms;
        self.bvh_tp_vals[run_idx] = result.metrics.bvh_tp_melem_s;
        self.render_tp_vals[run_idx] = result.metrics.render_tp_mpx_s;
        self.frame_tp_vals[run_idx] = result.metrics.frame_tp_mpx_s;
        self.e2e_tp_vals[run_idx] = result.metrics.e2e_tp_mpx_s;
    }

    pub fn toBenchStats(
        self: *const CaseSamples,
        allocator: std.mem.Allocator,
        case_name: []const u8,
        mesh_type: feebee.MeshType,
        shader_type: common.ShaderType,
        samp_cfg: ?feebee.TexSampConfig,
        tex_func_case: ?common.TexFuncCase,
    ) !common.BenchStats {
        return .{
            .name = try allocator.dupe(u8, case_name),
            .mesh_type = mesh_type,
            .shader_type = shader_type,
            .samp_cfg = samp_cfg,
            .tex_func_case = tex_func_case,
            .total_elems = try common.calcMedianMAD(
                allocator,
                self.total_elems_vals,
            ),
            .total_px = try common.calcMedianMAD(
                allocator,
                self.total_px_vals,
            ),
            .primary_rays = try common.calcMedianMAD(
                allocator,
                self.primary_rays_vals,
            ),
            .bvh_nodes = try common.calcMedianMAD(
                allocator,
                self.bvh_nodes_vals,
            ),
            .scene_prep = try common.calcMedianMAD(
                allocator,
                self.scene_prep_times,
            ),
            .bvh_build = try common.calcMedianMAD(
                allocator,
                self.bvh_build_times,
            ),
            .render = try common.calcMedianMAD(allocator, self.render_times),
            .save = try common.calcMedianMAD(allocator, self.save_times),
            .frame = try common.calcMedianMAD(allocator, self.frame_times),
            .e2e = try common.calcMedianMAD(allocator, self.e2e_times),
            .bvh_tp = try common.calcMedianMAD(allocator, self.bvh_tp_vals),
            .render_tp = try common.calcMedianMAD(
                allocator,
                self.render_tp_vals,
            ),
            .frame_tp = try common.calcMedianMAD(
                allocator,
                self.frame_tp_vals,
            ),
            .e2e_tp = try common.calcMedianMAD(allocator, self.e2e_tp_vals),
        };
    }
};

pub const BenchStatsCollector = struct {
    stats_list: std.ArrayList(common.BenchStats) = .empty,
    run_csv_rows: []std.ArrayList(u8) = &.{},

    pub fn init(
        allocator: std.mem.Allocator,
        runs: usize,
    ) !BenchStatsCollector {
        const run_csv_rows = try allocator.alloc(std.ArrayList(u8), runs);
        for (0..runs) |rr| {
            run_csv_rows[rr] = .empty;
            try run_csv_rows[rr].appendSlice(
                allocator,
                common.benchmarkCSVHeader(),
            );
        }
        return .{
            .run_csv_rows = run_csv_rows,
        };
    }

    pub fn deinit(
        self: *BenchStatsCollector,
        allocator: std.mem.Allocator,
    ) void {
        for (self.stats_list.items) |stats| {
            allocator.free(stats.name);
        }
        self.stats_list.deinit(allocator);
        for (self.run_csv_rows) |*rows| {
            rows.deinit(allocator);
        }
        if (self.run_csv_rows.len > 0) {
            allocator.free(self.run_csv_rows);
        }
    }

    pub fn appendRunResult(
        self: *BenchStatsCollector,
        allocator: std.mem.Allocator,
        run_idx: usize,
        case_name: []const u8,
        mesh_type: feebee.MeshType,
        shader_type: common.ShaderType,
        samp_cfg: ?feebee.TexSampConfig,
        tex_func_case: ?common.TexFuncCase,
        result: common.BenchResult,
    ) !void {
        const row = try common.formatBenchmarkCSVRow(
            allocator,
            case_name,
            mesh_type,
            shader_type,
            samp_cfg,
            tex_func_case,
            common.calcBenchmarkCSVValuesFromResult(result),
        );
        defer allocator.free(row);
        try self.run_csv_rows[run_idx].appendSlice(allocator, row);
    }

    pub fn appendCaseStats(
        self: *BenchStatsCollector,
        allocator: std.mem.Allocator,
        case_name: []const u8,
        mesh_type: feebee.MeshType,
        shader_type: common.ShaderType,
        samp_cfg: ?feebee.TexSampConfig,
        tex_func_case: ?common.TexFuncCase,
        case_samples: *const CaseSamples,
    ) !void {
        try self.stats_list.append(
            allocator,
            try case_samples.toBenchStats(
                allocator,
                case_name,
                mesh_type,
                shader_type,
                samp_cfg,
                tex_func_case,
            ),
        );
    }

    pub fn writeRunCSVs(
        self: *const BenchStatsCollector,
        allocator: std.mem.Allocator,
        io: std.Io,
        out_dir_base: []const u8,
    ) !void {
        for (self.run_csv_rows, 0..) |_, rr| {
            try self.writeRunCSV(allocator, io, out_dir_base, rr);
        }
    }

    pub fn writeRunCSV(
        self: *const BenchStatsCollector,
        allocator: std.mem.Allocator,
        io: std.Io,
        out_dir_base: []const u8,
        run_idx: usize,
    ) !void {
        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(io, out_dir_base);

        const file_name = try std.fmt.allocPrint(
            allocator,
            "bench_run{d}.csv",
            .{run_idx},
        );
        defer allocator.free(file_name);

        const csv_path = try std.fs.path.join(
            allocator,
            &[_][]const u8{ out_dir_base, file_name },
        );
        defer allocator.free(csv_path);

        var file = try cwd.createFile(io, csv_path, .{});
        defer file.close(io);

        var write_buf: [4096]u8 = undefined;
        var buffered_writer = file.writer(io, &write_buf);
        try buffered_writer.interface.writeAll(
            self.run_csv_rows[run_idx].items,
        );
        try buffered_writer.interface.flush();
    }
};
