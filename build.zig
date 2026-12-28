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
        .enable_tinybvh = b.option(
            bool,
            "enable-tinybvh",
            "Enable vendored TinyBVH C++ backend (Zig-only; excluded from Python wheels)",
        ) orelse defaults.enable_tinybvh,
    };

    const build_options_module = createBuildOptionsModule(b, options);
    const luca_module = lucaModule(b, target, optimize, options);

    const internals = createInternalsModule(
        b,
        target,
        optimize,
        build_options_module,
        luca_module,
        options.enable_tinybvh,
    );
    const feebee_module = b.addModule("feebee", .{
        .root_source_file = b.path("src/feebee/zig/feebee.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "feebee_internal", .module = internals }},
    });

    // Python wheels always build pure Zig (no vendored TinyBVH C++ backend).
    var python_options = options;
    python_options.enable_tinybvh = false;
    const python_build_options = createBuildOptionsModule(b, python_options);
    const python_internals = createInternalsModule(
        b,
        target,
        optimize,
        python_build_options,
        luca_module,
        false,
    );
    const python_feebee_module = b.createModule(.{
        .root_source_file = b.path("src/feebee/zig/feebee.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "feebee_internal", .module = python_internals }},
    });

    const abi_module = b.createModule(.{
        .root_source_file = b.path("src/feebee/zig/c_feebee.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .pic = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "feebee", .module = python_feebee_module },
            .{ .name = "feebee_internal", .module = python_internals },
        },
    });
    const python_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "c_feebee",
        .root_module = abi_module,
    });
    python_lib.install_name = "@rpath/libc_feebee.dylib";
    const python_install = b.addInstallArtifact(python_lib, .{
        .dest_dir = .{ .override = .prefix },
        .implib_dir = if (target.result.os.tag == .windows)
            .{ .override = .prefix }
        else
            .disabled,
    });
    b.step("python-library", "Build Feebee's Python shared library")
        .dependOn(&python_install.step);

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
        .{
            .step_name = "test-basic",
            .description = "Run Riley-equivalent basic .ray_cast test suite",
            .source_path = "src/test_basic.zig",
        },
        .{
            .step_name = "test-verif",
            .description = "Run Riley-equivalent analytic .ray_cast verification suite",
            .source_path = "src/test_verif.zig",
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
            feebee_module,
            entry,
        );
        test_step.dependOn(&test_run.step);
        all_tests_step.dependOn(&test_run.step);
    }

    const gen_basic_gold = createDemoExe(
        b,
        target,
        optimize,
        strip,
        build_options_module,
        feebee_module,
        .{
            .step_name = "gen-gold-basic",
            .description = "Generate Feebee basic FIMG and TIFF references",
            .source_path = "src/gen_gold_basic.zig",
        },
    );
    const gen_basic_gold_run = b.addRunArtifact(gen_basic_gold);
    gen_basic_gold_run.addPassthruArgs();
    b.step("gen-gold-basic", "Generate Feebee basic FIMG and TIFF references")
        .dependOn(&gen_basic_gold_run.step);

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
            .forward_args = true,
        },
        .{
            .step_name = "demo07-dof-stereo",
            .description = "Run the stereo and thin-lens depth-of-field demo",
            .source_path = "src/demo07_dof_stereo.zig",
        },
        .{
            .step_name = "demo08-ray-cast",
            .description = "Run the triangle ray-casting demo",
            .source_path = "src/demo08_ray_cast.zig",
        },
    };
    const demo_work_dir = b.option(
        []const u8,
        "demo-work-dir",
        "Set the working directory for Zig demos",
    );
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
            feebee_module,
            entry,
        );
        demos_check_step.dependOn(&exe.step);
        const run_cmd = b.addRunArtifact(exe);
        if (entry.forward_args) run_cmd.addPassthruArgs();
        if (demo_work_dir) |cwd| run_cmd.setCwd(.{ .cwd_relative = cwd });
        const run_step = b.step(entry.step_name, entry.description);
        run_step.dependOn(&run_cmd.step);
    }

    const bench_perf_exe = createDemoExe(
        b,
        target,
        optimize,
        strip,
        build_options_module,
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

    const bench_bvh_exe = createDemoExe(
        b,
        target,
        optimize,
        strip,
        build_options_module,
        feebee_module,
        .{
            .step_name = "bench-bvh",
            .description = "Large-mesh BVH build and traversal benchmark",
            .source_path = "src/bench_bvh.zig",
        },
    );
    const install_bench_bvh = b.addInstallArtifact(bench_bvh_exe, .{});
    const bench_bvh_step = b.step(
        "install-bench-bvh",
        "Build zig-out/bin/bench-bvh",
    );
    bench_bvh_step.dependOn(&install_bench_bvh.step);

    const benches = [_]RunEntry{
        .{
            .step_name = "bench-fullraster",
            .description = "Run the Riley-style fullraster benchmark",
            .source_path = "src/bench_fullraster.zig",
        },
        .{
            .step_name = "bench-geom",
            .description = "Run the Riley-style geom benchmark",
            .source_path = "src/bench_geom.zig",
        },
    };
    const bench_bins_step = b.step(
        "install-bench-bins",
        "Install benchmark binaries under the selected prefix bin directory",
    );
    for (benches) |entry| {
        const run_exe = createDemoExe(
            b,
            target,
            optimize,
            strip,
            build_options_module,
            feebee_module,
            entry,
        );
        const run_cmd = b.addRunArtifact(run_exe);
        run_cmd.addPassthruArgs();
        const run_step = b.step(entry.step_name, entry.description);
        run_step.dependOn(&run_cmd.step);

        const install_artifact = addBenchInstallStep(
            b,
            target,
            optimize,
            strip,
            build_options_module,
            feebee_module,
            entry,
            options,
        );
        const install_step = b.step(
            b.fmt("install-{s}", .{entry.step_name}),
            b.fmt("Install the {s} benchmark executable", .{entry.step_name}),
        );
        install_step.dependOn(&install_artifact.step);
        bench_bins_step.dependOn(&install_artifact.step);
    }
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

fn createInternalsModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    build_options_module: *std.Build.Module,
    luca_module: *std.Build.Module,
    enable_tinybvh: bool,
) *std.Build.Module {
    if (!enable_tinybvh) {
        return b.createModule(.{
            .root_source_file = b.path("src/feebee/zig/internals.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "build_options", .module = build_options_module },
                .{ .name = "luca", .module = luca_module },
            },
        });
    }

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

    const internals = b.createModule(.{
        .root_source_file = b.path("src/feebee/zig/internals.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
            .{ .name = "luca", .module = luca_module },
            .{ .name = "tinybvh_c", .module = tinybvh_c_hdr.createModule() },
        },
    });
    internals.linkLibrary(tinybvh_lib);
    return internals;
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
            .{ .name = "feebee", .module = feebee_module },
            .{ .name = "feebee_internal", .module = feebee_module.import_table.get("feebee_internal").? },
            .{ .name = "luca", .module = feebee_module.import_table.get("feebee_internal").?.import_table.get("luca").? },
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
            .{ .name = "feebee", .module = feebee_module },
            .{ .name = "feebee_internal", .module = feebee_module.import_table.get("feebee_internal").? },
            .{ .name = "luca", .module = feebee_module.import_table.get("feebee_internal").?.import_table.get("luca").? },
        },
    });
    return b.addExecutable(.{
        .name = entry.step_name,
        .root_module = exe_mod,
    });
}

fn addBenchInstallStep(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    build_options_module: *std.Build.Module,
    feebee_module: *std.Build.Module,
    entry: RunEntry,
    options: buildoptions.Options,
) *std.Build.Step.InstallArtifact {
    const basename = std.fs.path.basename(entry.source_path);
    const binary_name = benchmarkBinaryName(
        b,
        basename[0 .. basename.len - ".zig".len],
        options,
    );
    const exe_mod = b.createModule(.{
        .root_source_file = b.path(entry.source_path),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
            .{ .name = "feebee", .module = feebee_module },
            .{ .name = "feebee_internal", .module = feebee_module.import_table.get("feebee_internal").? },
            .{ .name = "luca", .module = feebee_module.import_table.get("feebee_internal").?.import_table.get("luca").? },
        },
    });
    const executable = b.addExecutable(.{
        .name = binary_name,
        .root_module = exe_mod,
    });
    return b.addInstallArtifact(executable, .{});
}

fn benchmarkBinaryName(
    b: *std.Build,
    base_name: []const u8,
    options: buildoptions.Options,
) []const u8 {
    const precision = @tagName(options.precision);
    const simd_tag = if (options.simd == .on) "simd" else "scalar";
    const default_width = options.precision.defaultSimdVectorWidth();

    if (options.simd_vector_width == 0 or
        options.simd_vector_width == default_width)
    {
        return b.fmt("{s}_{s}_{s}", .{ base_name, precision, simd_tag });
    }
    return b.fmt(
        "{s}_{s}_{s}_v{d}",
        .{ base_name, precision, simd_tag, options.simd_vector_width },
    );
}
