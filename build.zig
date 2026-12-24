// --------------------------------------------------------------------------------------
// Feebee: A Native Zig Ray Tracer for Scientific Camera Simulation and DIC
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildoptions = @import("src/feebee/zig/buildoptions.zig");

const RunEntry = struct {
    step_name: []const u8,
    description: []const u8,
    source_path: []const u8,
    forward_args: bool = false,
};

const TestEntry = struct {
    step_name: []const u8,
    description: []const u8,
    source_path: []const u8,
    filters: []const []const u8 = &.{},
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(
        bool,
        "strip",
        "Omit debug information from built binaries",
    ) orelse false;

    const defaults: buildoptions.Options = .{};
    const options: buildoptions.Options = .{
        .precision = b.option(
            buildoptions.Precision,
            "precision",
            "Floating point precision: f64 or f32",
        ) orelse defaults.precision,
        .simd = b.option(
            buildoptions.SimdMode,
            "simd",
            "Master SIMD switch: on or off",
        ) orelse defaults.simd,
        .simd_vector_width = b.option(
            u32,
            "simd-vector-width",
            "SIMD vector width S (0 uses precision default: 8 for f64, 16 for f32)",
        ) orelse defaults.simd_vector_width,
        .simd_leaf = b.option(
            buildoptions.SimdLeafMode,
            "simd-leaf",
            "Leaf intersection SIMD: off, inner4, or inner8",
        ) orelse defaults.simd_leaf,
        .simd_newton = b.option(
            buildoptions.SimdNewtonMode,
            "simd-newton",
            "Curved-element Newton SIMD: off, inner, outer, or hybrid",
        ) orelse defaults.simd_newton,
        .simd_packet = b.option(
            buildoptions.SimdPacketMode,
            "simd-packet",
            "Ray-packet SIMD: off, sample_packet, tile_2x4, strip_1xs, or hybrid",
        ) orelse defaults.simd_packet,
        .simd_tex = b.option(
            buildoptions.SimdTexMode,
            "simd-tex",
            "Texture sampler SIMD: off, inner, or outer",
        ) orelse defaults.simd_tex,
        .simd_bvh_build = b.option(
            buildoptions.SimdBvhBuildMode,
            "simd-bvh-build",
            "BVH construction SIMD: off or on",
        ) orelse defaults.simd_bvh_build,
    };

    const build_options_module = createBuildOptionsModule(b, options);
    const luca_module = lucaModule(b, target, optimize, options);
    const lagomath_module = luca_module.import_table.get("lagomath").?;

    const tinybvh_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    tinybvh_mod.addIncludePath(b.path("vendor/tinybvh"));
    const cpp_flags: []const []const u8 = if (target.result.cpu.arch == .x86_64)
        &.{ "-std=c++17", "-mavx2", "-mfma" }
    else
        &.{"-std=c++17"};
    tinybvh_mod.addCSourceFile(.{
        .file = b.path("vendor/tinybvh/tiny_bvh_c.cpp"),
        .flags = cpp_flags,
    });
    const tinybvh_lib = b.addLibrary(.{
        .linkage = .static,
        .name = "tinybvh_c",
        .root_module = tinybvh_mod,
    });
    const tinybvh_c_hdr = b.addTranslateC(.{
        .root_source_file = b.path("vendor/tinybvh/tiny_bvh_c.h"),
        .target = target,
        .optimize = optimize,
    });

    const feebee_module = b.addModule("feebee", .{
        .root_source_file = b.path("src/feebee/zig/feebee.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
            .{ .name = "luca", .module = luca_module },
            .{ .name = "lagomath", .module = lagomath_module },
            .{ .name = "tinybvh_c", .module = tinybvh_c_hdr.createModule() },
        },
    });
    feebee_module.linkLibrary(tinybvh_lib);

    const tests = [_]TestEntry{
        .{
            .step_name = "test-unit",
            .description = "Run native unit and smoke tests",
            .source_path = "src/test_unit.zig",
        },
        .{
            .step_name = "test-fast",
            .description = "Run fast C++ Feebee parity benchmark suite",
            .source_path = "src/test_fast_parity.zig",
        },
        .{
            .step_name = "test-full",
            .description = "Run full-resolution C++ Feebee parity suite",
            .source_path = "src/test_full_parity.zig",
        },
    };

    const all_tests_step = b.step("test", "Run default test suite");
    for (tests) |entry| {
        const test_step = b.step(entry.step_name, entry.description);
        const test_run = addTestRunStep(
            b,
            target,
            optimize,
            strip,
            build_options_module,
            lagomath_module,
            feebee_module,
            entry,
        );
        test_step.dependOn(&test_run.step);
        all_tests_step.dependOn(&test_run.step);
    }

    const demos = [_]RunEntry{
        .{
            .step_name = "demo00-quickstart",
            .description = "Run the basic triangle quickstart demo",
            .source_path = "src/demo00_quickstart.zig",
        },
        .{
            .step_name = "demo01-basic-scene",
            .description = "Run the basic plate-with-hole scene demo",
            .source_path = "src/demo01_basic_scene.zig",
        },
        .{
            .step_name = "demo02-element-types",
            .description = "Run the all-five-element-types scene demo",
            .source_path = "src/demo02_element_types.zig",
        },
        .{
            .step_name = "demo03-texturing",
            .description = "Run the speckle texturing and B-spline sampler demo",
            .source_path = "src/demo03_texturing.zig",
        },
        .{
            .step_name = "demo04-materials",
            .description = "Run the materials and shading demo",
            .source_path = "src/demo04_materials.zig",
        },
        .{
            .step_name = "demo05-nested-refraction",
            .description = "Run the nested refractive volumes demo",
            .source_path = "src/demo05_nested_refraction.zig",
        },
        .{
            .step_name = "demo06-dynamic-deformation",
            .description = "Run the multi-frame dynamic deformation demo",
            .source_path = "src/demo06_dynamic_deformation.zig",
        },
        .{
            .step_name = "demo07-dof-stereo",
            .description = "Run the stereo and thin-lens depth-of-field demo",
            .source_path = "src/demo07_dof_stereo.zig",
        },
    };
    const demos_check_step = b.step(
        "demos-check",
        "Compile all Zig demo executables without running them",
    );
    for (demos) |entry| {
        const exe = createDemoExe(
            b,
            target,
            optimize,
            strip,
            build_options_module,
            lagomath_module,
            feebee_module,
            entry,
        );
        demos_check_step.dependOn(&exe.step);
        const run_cmd = b.addRunArtifact(exe);
        const run_step = b.step(entry.step_name, entry.description);
        run_step.dependOn(&run_cmd.step);
    }

    const bench_perf_exe = createDemoExe(
        b,
        target,
        optimize,
        strip,
        build_options_module,
        lagomath_module,
        feebee_module,
        .{
            .step_name = "bench-perf",
            .description = "Single-threaded performance benchmark runner",
            .source_path = "src/bench_perf.zig",
        },
    );
    const install_bench = b.addInstallArtifact(bench_perf_exe, .{});
    const bench_step = b.step("install-bench-perf", "Build zig-out/bin/bench-perf");
    bench_step.dependOn(&install_bench.step);

    const bench_geom_exe = createDemoExe(
        b,
        target,
        optimize,
        strip,
        build_options_module,
        lagomath_module,
        feebee_module,
        .{
            .step_name = "bench-geom",
            .description = "Large-mesh Riley-style geometry BVH benchmark",
            .source_path = "src/bench_geom.zig",
        },
    );
    const install_bench_geom = b.addInstallArtifact(bench_geom_exe, .{});
    const bench_geom_step = b.step(
        "install-bench-geom",
        "Build zig-out/bin/bench-geom",
    );
    bench_geom_step.dependOn(&install_bench_geom.step);
}

fn lucaModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    options: buildoptions.Options,
) *std.Build.Module {
    return b.dependency("luca", .{
        .target = target,
        .optimize = optimize,
        .precision = options.precision,
        .simd = options.simd,
        .@"simd-vector-width" = options.simd_vector_width,
    }).module("luca");
}

fn createBuildOptionsModule(
    b: *std.Build,
    options: buildoptions.Options,
) *std.Build.Module {
    const build_options = b.addOptions();
    build_options.addOption(buildoptions.Options, "values", options);
    return build_options.createModule();
}

fn addTestRunStep(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    build_options_module: *std.Build.Module,
    lagomath_module: *std.Build.Module,
    feebee_module: *std.Build.Module,
    entry: TestEntry,
) *std.Build.Step.Run {
    const test_mod = b.createModule(.{
        .root_source_file = b.path(entry.source_path),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
            .{ .name = "lagomath", .module = lagomath_module },
            .{ .name = "feebee", .module = feebee_module },
        },
    });
    const test_exe = b.addTest(.{
        .root_module = test_mod,
        .filters = entry.filters,
    });
    return b.addRunArtifact(test_exe);
}

fn createDemoExe(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    build_options_module: *std.Build.Module,
    lagomath_module: *std.Build.Module,
    feebee_module: *std.Build.Module,
    entry: RunEntry,
) *std.Build.Step.Compile {
    const exe_mod = b.createModule(.{
        .root_source_file = b.path(entry.source_path),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
            .{ .name = "lagomath", .module = lagomath_module },
            .{ .name = "feebee", .module = feebee_module },
        },
    });
    return b.addExecutable(.{
        .name = entry.step_name,
        .root_module = exe_mod,
    });
}
