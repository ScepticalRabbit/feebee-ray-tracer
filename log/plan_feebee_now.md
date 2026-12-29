# Feebee — Luca Migration Plan & Design Decisions (`plan_feebee_now.md`)

Consolidated architectural decisions, module reconciliation, and phased rollout for migrating **Feebee** onto **Luca** (`~/luca-render/`).

---

## Completed: Phase 1 Deduplication & Conventions

- **Dependency tree matches Riley:** `build.zig` depends only on `luca` (zero direct `@import("lagomath")` in `src/`).
- **Explicit provenance conventions:**
  - Internal Feebee files use `const luca = @import("luca");` (one dot of depth: `luca.MeshType`, `luca.Coords`, `luca.parachunkexec`, etc.).
  - Lagomath is accessed via `const lm = @import("luca").lagomath;`.
  - Public facade (`src/feebee/zig/feebee.zig`) re-exports shared types under `feebee.*` so external callers only import `"feebee"`.
- **Deleted 7 duplicate modules:** `csvio`, `fieldtypes`, `meshio`, `meshtypes`, `parachunkexec`, `rotation`, and `uvio`; `buildconfig.zig` re-exports `F`, `Vec2F`, `Vec3F`, `Mat22F`, `Mat33F`, and `Mat44F` from `luca`.

---

## Settled Design Decisions

### Decision 1: Flat `feebee.MeshInput` Composing Luca's Inner Types
Define a flat `feebee.MeshInput` using Luca's inner types directly alongside Feebee's ray-tracing fields (avoiding `.mesh.shaders` vs `.material` split-brain nesting and zero churn in Luca/Riley), with zero-copy `fromLuca` and `asLuca` helpers:

```zig
pub const MeshInput = struct {
    // Geometry (mirrors luca.MeshInput)
    mesh_type: luca.MeshType,
    normal_type: luca.NormalType = .exact,
    subtess_divs: ?u8 = null,
    coords: luca.Coords,
    connect: luca.Connect,
    disp: ?luca.Field = null,

    // Surface appearance (Luca) & ray-tracing optics/acceleration (Feebee)
    shaders: luca.MeshShaderSetInput,
    material: Material = .unlit,
    bvh: MeshBvh = .auto,

    pub fn fromLuca(mesh: luca.MeshInput, material: Material, bvh: MeshBvh) MeshInput { ... }
    pub fn asLuca(self: MeshInput) luca.MeshInput { ... }
};
```

### Decision 2: Tagged Union `feebee.Material`
Collapse the 5 loose material/volume fields (`material`, `object_type`, `priority`, `refractive_index`, `thickness`) into a single `union(enum)`:

```zig
pub const RefractiveOpts = struct {
    refractive_index: F = 1.5,
    thickness: F = 1.0,
    object_type: ObjectType = .solid,
    priority: i32 = 0,
};

pub const Material = union(enum) {
    unlit,
    diffuse,
    specular,
    refractive: RefractiveOpts,
};
```

### Decision 3: Flat `feebee.CameraInput` with Per-Camera `CameraMode`
Mirror `luca.CameraInput` at the top level and move imaging/sampling mode off `RenderConfig` onto the camera via `mode: CameraMode` (`ray_cast` vs `ray_trace`), allowing mixed ray-casting and ray-tracing cameras (with different resolutions and `render_format`s) in the same scene:

```zig
pub const ThinLensOpts = struct {
    aperture_radius: F,
    focus_dist: F,
};

pub const RayCastOpts = struct {
    sub_sample: u32 = 1,
    subpixel_center_map: luca.SubPixelCenterMap = .per_tile,
    background_value: F = 0.0,
};

pub const RayTraceOpts = struct {
    samples: usize = 16,
    min_samples: usize = 1,
    adaptive_error_threshold: F = 0.0,
    max_depth: u32 = 2,
    min_refractive_depth: u32 = 4,
    background_color: luca.Vec3F = luca.Vec3F.initZeros(),
    thin_lens: ?ThinLensOpts = null,
};

pub const CameraMode = union(enum) {
    ray_cast: RayCastOpts,
    ray_trace: RayTraceOpts,
};

pub const CameraInput = struct {
    pixels_num: [2]u32,
    pixels_size: [2]F,
    pos_world: luca.Vec3F,
    rot_world: luca.Rotation,
    roi_cent_world: luca.Vec3F,
    focal_length: F,
    principal_point_px: ?[2]F = null,
    distort: luca.DistortParams = .none,
    psf: luca.PointSpreadFunc = .{ .pixel_box = .{} },
    coord_sys: luca.CameraCoordSys = .opengl,
    render_format: luca.RenderFormat = .mono,
    output_files: []const luca.ImageSaveOpts = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .none },
    },
    mode: CameraMode = .{ .ray_trace = .{} },

    pub fn fromLucaRayCast(cam: luca.CameraInput) CameraInput { ... }
    pub fn fromLucaRayTrace(cam: luca.CameraInput, opts: RayTraceOpts) CameraInput { ... }
    pub fn asLuca(self: CameraInput) luca.CameraInput { ... }
};
```

### Decision 4: Shaders × Materials Interaction & BVH Leaf-Order Single-Hit Evaluation
1. **Shader role:** For `.unlit`, the Luca shader output is the final radiance/value (also acts as emitter for diffuse bounces). For `.diffuse` / `.specular` / `.refractive`, the Luca shader supplies surface albedo/reflectance/tint while `materials.zig` handles transport.
2. **`RenderFormat` vs `CameraMode`:** `.ray_cast` supports `.mono`, `.rgb`, `.ir`, and `.multifield: N`; `.ray_trace` supports `.mono`, `.rgb`, and `.ir`, rejecting `.multifield` with `error.MultifieldRequiresRayCast`.
3. **Per-element colors/fields:** Use Luca's new `ElemInput` / `ElemShader` (no node-duplication hacks).
4. **Memory layout & evaluation:** Gather `luca.MeshShaderSetPrepared` in **BVH leaf order (`elem_order`)** once per frame (contiguous `[elem][comp][local_node]`, zero connectivity chasing) and evaluate hits via `luca.shadereval.evalHit` (Design A, inner-SIMD `luca.textureops.sampOneLane` when `simd == .on`, `sampScal` when `.off`).

### Decision 5: Texture Sampling & UV Conventions (`luca.textureops`)
- Delete `src/feebee/zig/texsampler.zig` and adopt Luca's consistent texel-centre UV convention (`u, v ∈ [0, 1]`, `tex_x = u * (W - 1)`, `tex_y = v * (H - 1)`, no `v`-flip, `@round` for `.nearest`) across all 8 samplers.
- **Deliberate deviation from C++ Feebee:** Fixes C++ Feebee's internal inconsistency (`sampleNearest` flipped `1.0 - v` and truncated while `sampleKernel` did not flip `v` and used `u * W - 0.5`). Cross-verify textured `ray_cast` outputs against Riley and update/separate legacy C++ texture golds with user approval.

### Decision 6: 5-D Planar Image Buffer (`[cam][frame][chan][row][col]`) & `luca.imageio`
- Adopt Riley's exact 5-D planar `lm.NDArray(F)` layout `.{ cameras.len, num_frames, max_channels, max_rows, max_cols }` using Luca's lifted batch buffer helpers.
- Remove Feebee's hardcoded `[0, 1]` clamp in `writePixelColor`: keep in-memory floats raw/unclamped (preserving HDR radiance, IR, and multifield FEM values) and delegate save-time scaling/clamping/quantization to `luca.ImageSaveOpts` + `luca.imageio`.
- Delete `src/feebee/zig/imageio.zig`; keep a small planar-to-interleaved index adapter in `test_fast_parity.zig` / `test_full_parity.zig` for legacy C++ gold `.fimg` comparisons.

### Decision 7: Shared FEM Geometry Helpers in Luca
- Use `luca.MeshType.isCurved()`, `luca.shapefun.evalSurfAndJacobian` (delete local `shapefun.zig`), `luca.sobol` (delete local `sobol.zig` + `sobol_matrices.bin`), and `luca.NormalType.angle_averaged`.

### Decision 8: Riley-Style Entry Points & Benchmark Timing Capture
Replace `SceneDescriptor` + `renderScene` with Riley's 5-function entry-point API (omitting `render_groups` for now to keep ray-level parallelisation simple):

```zig
pub const SaveStrategy = enum { memory, disk, both };

pub const RenderConfig = struct {
    save_strategy: SaveStrategy = .memory,
    output_name_format: []const u8 = "rtimage_{frame}_cam{camera}",
    ambient_refractive_index: F = 1.0003,
    parallel: ParallelConfig = .auto,
    report_perf: bool = false,
};

pub const FrameBenchCapture = struct {
    bvh_build_ns: u64 = 0,
    render_ns: u64 = 0,
    save_ns: u64 = 0,
    primary_rays: u64 = 0,
    bvh_nodes: usize = 0,
};

pub const EndToEndTimes = struct {
    scene_prep_ns: u64 = 0,
    bvh_build_ns: u64 = 0,
    render_ns: u64 = 0,
    save_ns: u64 = 0,
    total_ns: u64 = 0,
};

pub const RenderAdvancedOptions = struct {
    /// Optional per-(frame, camera) timing capture in frame-major, camera-minor order.
    bench_capture: ?[]FrameBenchCapture = null,
    /// Optional end-to-end stage timings (scene prep, BVH build, render, save).
    end_to_end_capture: ?*EndToEndTimes = null,
};
```

Public entry points (`outer_alloc`, `user_io`, inputs, non-const outputs last):
- `calcAllFramesImageDims(cam_inps, meshes, config) ![5]usize`
- `render(outer_alloc, user_io, cam_inps, meshes, config, out_dir_path) !?lm.NDArray(F)`
- `renderInto(outer_alloc, user_io, cam_inps, meshes, config, out_dir_path, images_arr) !void`
- `renderAdvanced(outer_alloc, user_io, cam_inps, meshes, config, out_dir_path, options) !?lm.NDArray(F)`
- `renderAdvancedInto(outer_alloc, user_io, cam_inps, meshes, config, out_dir_path, images_arr, options) !void`

---

## Phased Rollout Order

1. **Luca Prerequisites** ([plan_luca_now.md](./plan_luca_now.md)): Implement items 1–9 in `~/luca-render/` with unit tests.
2. **Feebee Phase 2a — Core Type Switch & Entry Points:**
   - Adopt `MeshInput`, `Material`, `CameraInput` (`CameraMode`), `RenderConfig`, `render*` entry points, 5-D `[cam][frame][chan][row][col]` output, `luca.imageio`, `luca.sobol`, `luca.shapefun`, and `luca.normals`.
   - Keep `benchio.zig` as a parity fixture adapter; verify `test-unit`, `test-fast`, and `test-full` stay green.
3. **Feebee Phase 2b — Luca Shaders & Texture Samplers:**
   - Wire `luca.MeshShaderSetPrepared` (BVH leaf order) + `luca.shadereval.evalHit` + `ElemInput` + `luca.textureops.sampOneLane`; delete `texsampler.zig`.
   - Verify procedural speckle, nodal fields, `ElemInput`, `u8`/`u16`/`F` textures, and `ShaderPipe`s.
4. **Feebee Phase 2c — Distortion Models & PSFs:**
   - Wire `CameraPrepared.calcPinholeRasterPoint` (all Luca distortion models) into `ray_cast` and `ray_trace`.
   - Add `halo_px` tile subpixel scratch + `prep_psf` separable resolve in `ray_cast` (and PSF support in `ray_trace`).
   - Split rendering machinery into `raycommon.zig`, `raycast.zig`, and `raytrace.zig` (with `render.zig` orchestrating frames/cameras).
5. **Feebee Phase 2d — Replicate Riley `test-verif` and `test-basic` Suites (`.ray_cast`):**
   - Port Riley's `test-basic` suite (`oneelem`, `twoshapes`, `featurezoo`, `shaderpipe`) using `.ray_cast` mode and compare against Riley's `gold/basic` reference outputs, dumping failures (`render`, `ref`, `diff`) to `./fails/<case>/` (gitignored).
   - Port Riley's `test-verif` analytic verification suite (`A1 element solver`, `A2 lens reprojection`, `B silhouette & edge crossings`, `A1/C material reprojection`, `E visibility`, `F production strip folds`, `distortion roundtrip`, `distortion oracle`) for Feebee's `.ray_cast` path and intersection kernels.
   - Expose `zig build test-basic` and `zig build test-verif` targets in `build.zig`.
