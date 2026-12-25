# Feebee → Luca Migration & Feature Reconciliation Checklist

Audit of conflicts, gaps, and ownership boundaries between **Feebee** (`src/feebee/zig/`) and **Luca** (`~/luca-render/src/`) so that shared scientific imaging primitives live cleanly in Luca (serving both Riley and Feebee) while ray-tracing-specific features stay in Feebee via thin wrappers.

---

## A. Direct Module Duplicates (Replace with Luca)

### 1. Core Data & Utility Modules (`fieldtypes`, `rotation`, `csvio`, `meshio`, `uvio`, `parachunkexec`)
- **Feebee:** Local copies in `src/feebee/zig/{fieldtypes,rotation,csvio,meshio,uvio,parachunkexec}.zig`.
- **Luca:** Canonical modules in `luca.{fieldtypes,rotation,csvio,meshio,uvio,parachunkexec}`.
- **Conflict:** Divergent local copies; risk of API drift and duplicate maintenance.
- **Target:** **Replace with Luca.** Delete Feebee's local copies and re-export directly from `luca`.
- **Parity check:** Re-run `test-unit`, `test-fast`, `test-full`, and `demos-check` (`f64` & `f32`).

### 2. Element Topology Enum (`ElementType` vs `luca.MeshType`)
- **Feebee:** `meshtypes.ElementType` (`tri3`, `quad4`, `tri6`, `quad8`, `quad9`) with `nodesPerElem()` and `isCurved()`.
- **Luca:** `luca.MeshType` (`tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`) with `getNodesNum()` and `fromNodesPerElem()`.
- **Conflict:** Naming differences (`nodesPerElem` vs `getNodesNum`), Luca includes `tri3opt` (Riley rasteriser alias), and Luca lacks `isCurved()`.
- **Target:** **Add `isCurved()` to `luca.MeshType`**, delete `src/feebee/zig/meshtypes.zig`, and map `.tri3opt` identically to `.tri3` inside Feebee.

### 3. Shape Functions & Surface Jacobians (`shapefun.zig`)
- **Feebee:** `src/feebee/zig/shapefun.zig` provides `evalSurfAndJacobian(N, xi, eta, &nodes)` for curved Newton-Raphson ray-element intersection (`tri6`, `quad8`, `quad9`).
- **Luca:** `luca.shapefun` provides shape functions and nodal derivatives (`NodalDerivs`) for Riley.
- **Conflict:** Separate implementations; potential local node-ordering or derivative-sign differences.
- **Target:** **Unify in `luca.shapefun`.** Add `evalSurfAndJacobian` (pure FEM geometry) to Luca and delete Feebee's local `shapefun.zig`.
- **Parity check:** Verify `tri6`, `quad8`, `quad9` local node ordering and `d_xi × d_eta` normal orientation against `test-unit` and `ex3b_elements`.

---

## B. Cameras, Optics & Ray Generation

### 4. Camera Pose, Intrinsics & Ray Generation (`CameraDescriptor` vs `luca.CameraInput`)
- **Feebee:** `types.CameraDescriptor` stores precomputed raster-plane vectors (`center`, `pixel_00_center`, `pixel_spacing_x`, `pixel_spacing_y`) plus `fromView(...)`.
- **Luca:** `luca.CameraInput` / `CameraPreparedType` stores physical intrinsics (`pixels_num`, `pixels_size`, `focal_length`, `principal_point_px`), OpenGL/OpenCV pose (`pos_world`, `rot_world`, `coord_sys`), `roi_cent_world`, lens distortion (`distort`), and `psf`.
- **Conflict:** Different parameterisations; Feebee currently has no lens distortion or principal-point offset, while Luca has no primary ray-generation helper.
- **Target:** **Use `luca.CameraInput` as canonical camera; add primary ray-generation helper in Luca (`cameraprojops` / `cameratypes`)** that accounts for `principal_point_px`, `rot_world`, `focal_length`, and `distort` (via `calcPinholeRasterPoint`). Keep a `fromView` / legacy conversion helper in `benchio.zig` for existing C++ Feebee parity fixtures.

### 5. Thin-Lens Depth of Field (DoF)
- **Feebee:** `CameraDescriptor.defocus_disc_x`, `defocus_disc_y`, `isThinLens()` (aperture cone angle + focus distance).
- **Luca:** Models blur via post-process/tile `PointSpreadFunc` (`psf`), not physical aperture rays.
- **Conflict:** Riley does not trace aperture rays; Feebee needs thin-lens ray jitter (`ex3h_dof_stereo_fast`, `demo07_dof_stereo`).
- **Target:** **Keep in Feebee via wrapper** `FeebeeCamera { camera: luca.CameraInput, aperture_radius: F = 0.0, focus_dist: ?F = null }` (or `defocus_disc_x/y` derived during camera prep).

### 6. Pixel Sampling & Ray Mode (`sub_sample` vs `samples` / `Sobol` / `adaptive` / `ray_mode`)
- **Feebee:** `RenderConfig` has `samples`, `min_samples`, `adaptive_error_threshold`, `sample_mode` (`.sobol` / `.rect`), `subpx_n`, `ray_mode` (`.ray_trace` / `.ray_cast`), `max_depth`, `min_refractive_depth`.
- **Luca:** `CameraInput` has `sub_sample: u32` and `subpixel_center_map` (`.full_in_mem` / `.per_tile`).
- **Conflict:** Adaptive Monte Carlo / Sobol path-tracing settings and bounce depths are ray-tracer-only; `subpixel_center_map` is rasteriser-only.
- **Target:** **Keep ray-tracing sampling & bounce config in Feebee's `RenderConfig`.** In `.rect` mode, Feebee can read `camera.sub_sample` as the grid dimension `subpx_n` for seamless parity with Riley.

### 7. Background Color (`background_value: F` vs `background_color: Vec3F`)
- **Feebee:** `RenderConfig.background_color: Vec3F` (RGB).
- **Luca:** `CameraInput.background_value: F` (scalar grayscale).
- **Conflict:** Scalar vs RGB background.
- **Target:** **Keep RGB `background_color` in Feebee** (defaulting from `camera.background_value` broadcast to `[3]F` when unspecified), or widen in Luca if Riley adds RGB backgrounds.

### 8. Stereo Camera Pairs & Camera CSV I/O
- **Feebee:** `SceneDescriptor.cameras: []const CameraDescriptor` (manual setup).
- **Luca:** `luca.StereoPairInput`, `luca.cameraio` (`LoadedCamera`, `LoadedStereoPair`), `OrbitCam`, `FrameFitMode`.
- **Conflict:** None—pure upgrade for Feebee.
- **Target:** **Adopt `luca.CameraInput` slice / `luca.StereoPairInput` + `luca.cameraio` directly** in Feebee.

---

## C. Meshes, Deformation & Normals

### 9. Indexed vs Pre-Expanded Mesh Storage (`MeshDescriptor` vs `luca.MeshInput`)
- **Feebee:** `MeshDescriptor` requires callers to pre-expand flat `[frames, elements, nodes_per_element, 3]` `coordinates` and `normals` arrays.
- **Luca:** `luca.MeshInput` takes indexed `coords: Coords`, `connect: Connect`, optional `disp: ?Field` (per-frame nodal displacements), and optional `subtess_divs: ?u8`.
- **Conflict:** Pre-expanded flat arrays duplicate vertex data and do not match Riley/Luca's FEM workflow.
- **Target:** **Adopt `luca.MeshInput` inside Feebee's mesh wrapper.** During Feebee scene/frame preparation, compute deformed element coordinates from `coords + disp` (and optionally run `luca.meshsubtess` when `subtess_divs != null`). Keep a legacy adapter in `benchio.zig` for `data/fast/` and `data/full/` fixtures.

### 10. Normal Computation & Shading Modes (`ShadingType` vs `luca.NormalType`)
- **Feebee:** `ShadingType` (`.flat`, `.blended`, `.angle_averaged`) + caller-supplied per-node `normals`.
- **Luca:** `luca.NormalType` (`.none`, `.exact`, `.avg`) computed in `luca.normals`.
- **Conflict:** Luca does not have `.angle_averaged` (area/angle-weighted vertex normal averaging); Feebee's `.flat` vs `.blended` also controls whether hit evaluation uses geometric face normal or interpolated nodal normal.
- **Target:** **Add `.angle_averaged` to `luca.NormalType` and `luca.normals`** (useful to Riley too). Have Feebee compute nodal normals via `luca.normals` during scene prep instead of requiring pre-expanded normal buffers.

### 11. Per-Mesh BVH Backend Selection (`MeshBvh`)
- **Feebee:** `MeshDescriptor.bvh: MeshBvh` (`.auto`, `.classic`, `.tinycurve`, `.tinycurve_bezier`, `.tinybvh`).
- **Luca:** None (Riley is a rasteriser with no BVH).
- **Conflict:** Ray-tracer-specific acceleration structure policy.
- **Target:** **Keep in Feebee** on the wrapper struct `FeebeeMesh`.

### 12. Volumetric & Optical Mesh Properties (`object_type`, `priority`, `refractive_index`, `thickness`)
- **Feebee:** `MeshDescriptor` has `object_type` (`.solid`/`.shell`), `priority: i32`, `refractive_index: F`, `thickness: F`; `SceneDescriptor` has ambient `refractive_index: F`.
- **Luca:** None.
- **Conflict:** Strictly needed for nested refractive media (`demo05_nested_refraction`, `ex3f_nested`) and Beer-Lambert absorption.
- **Target:** **Keep in Feebee** on `FeebeeMesh` and `FeebeeScene`.

---

## D. Shaders, Textures & Materials

### 13. Surface Appearance (`SurfaceType` vs `luca.MeshShaderSetInput`)
- **Feebee:** `SurfaceType` (`.solid_color` with per-element `[frames, elems, 3]` `colors`, or `.texture` with grayscale `f64` `Texture` + per-element-node `uvs`).
- **Luca:** `luca.MeshShaderSetInput` (`mono_direct`, `mono_pipe`, `ir_direct`, `ir_pipe`, `rgb_pipe`, `multifield_pipe`) supporting nodal fields, `u8`/`u16`/`F` 1/3/N-channel textures, built-in function shaders, procedural speckle, and multi-stage `ShaderPipe`s (LUT, blend, clamp, affine, emissivity).
- **Conflict:** Feebee's `SurfaceType` is a tiny subset of Luca's shader system, EXCEPT Feebee has per-element constant RGB color (`colors[frame][elem][3]`) which Luca's `NodalInput` (per-node) does not directly represent.
- **Target:** **Adopt `luca.MeshShaderSetInput` for surface albedo/emission in Feebee**, and either add an `ElemField` / per-element color source to Luca or provide a tiny adapter in `benchio.zig` for legacy per-element solid colors.

### 14. Random-Access Single-Hit Shader Evaluation in `luca.shaderops`
- **Feebee:** Evaluates surface shading at an arbitrary closest hit `(elem_idx, xi, eta, normal)` after BVH traversal.
- **Luca:** `luca.shaderops` currently evaluates against Riley's tile/visible-element `Prepared` structures (`vis_orig_elem_inds`, `ShadeContext` with tile scratch buffers).
- **Conflict:** Ray tracing cannot pre-compact a "visible element list" per tile (secondary reflected/refracted rays can hit any element in the scene).
- **Target:** **Add a random-access hit-evaluation API in `luca.shaderops`** that evaluates `MeshShaderSetStatic` directly by `(orig_elem_idx, frame_idx, xi, eta, normal)` without visible-element compaction. *(Highest-priority Luca addition for this migration.)*

### 15. Texture Samplers & UV Coordinate Conventions (`texsampler.zig` vs `luca.textureops`)
- **Feebee:** `types.TextureSampler` (7 filters: `nearest`, `lanczos_2`, `lanczos_3`, `catmull_rom`, `mitchell_netravali`, `bspline`, `quintic_spline`) in `texsampler.zig`; grayscale `f64` only.
- **Luca:** `luca.TexSamp` (same 7 filters + `linear`) with `.direct`, `.lut`, and `.lut_lerp` modes + SIMD in `luca.textureops`, supporting `u8`, `u16`, `F` and 1/3/N channels.
- **Conflict:** Subtle coordinate-convention differences to audit carefully: Feebee's `sampleNearest` flips `1.0 - v` while `sampleKernel` uses `v * height - 0.5` without flipping, and normalizes filter weights by `sum_weight_x`/`sum_weight_y`.
- **Target:** **Delete `feebee.texsampler` and use `luca.textureops`.** Reconcile UV `v`-orientation and boundary clamping/normalization against `test-fast` (`all 7 texture samplers`) and `test-full` (`ex3c_texture`).

### 16. Light Transport / BSDF Materials (`MaterialType` & `materials.zig`)
- **Feebee:** `MaterialType` (`.unlit`, `.diffuse`, `.specular`, `.refractive`), `RayStack`, Fresnel reflectance, nested-volume `InteriorEntry`, Beer-Lambert absorption.
- **Luca:** No BSDF or multi-bounce transport (surface shaders only).
- **Conflict:** Purely ray-tracer-specific physics.
- **Target:** **Keep 100% in Feebee.** Luca shaders compute the surface reflectance/albedo (and optionally emission) at the hit point; Feebee's `materials.zig` drives ray scattering, reflection, refraction, and absorption.

---

## E. Image I/O, Output Formats & Pixel Layout

### 17. Image Load/Save (`feebee.imageio` vs `luca.imageio`)
- **Feebee:** `imageio.zig` with `OutputFormat` (`ppm`, `tiff_8bit`, `tiff_16bit`, `bmp_8bit`, `bmp_24bit`), `BitDepth`, `ChannelCount`, `loadFIMG`, `loadBMP8`.
- **Luca:** `luca.imageio` with `ImageFormat` (`csv`, `fimg`, `ppm`, `bmp`, `tiff`), `ImageSaveOpts` (`file_bits`, `adc_bits`, `scaling`, `packing`), `loadImage`, `saveImage`, `saveImages`.
- **Conflict:** Duplicate image encoders/decoders with slightly different option structs; verify `luca.imageio.loadBMP` handles uncompressed 8-bit grayscale BMPs into `TexDataFix(F, 1)` (used by `data/full/shared_speckle.bmp`).
- **Target:** **Replace `feebee.imageio` with `luca.imageio`** (and add/verify 8-bit grayscale BMP loading in `luca.imageio` if needed).

### 18. Output Buffer Layout (Interleaved vs Planar) & `RenderFormat`
- **Feebee:** Interleaved `[row][col][channel]` flat `[]F` with `grayscale: bool`.
- **Luca:** Planar `[channel][row][col]` `lagomath.NDArray(F)` with `luca.RenderFormat` (`.mono`, `.rgb`, `.ir`, `.multifield: u8`).
- **Conflict:** Memory layout mismatch; Feebee's `grayscale: bool` only models 1 or 3 channels whereas Luca supports `.ir` and `.multifield`.
- **Target:** **Adopt `luca.RenderFormat` and planar `[channel][row][col]` output in Feebee** (matching `luca.imageio.saveImage` directly without transposing), keeping an adapter in `test_fast_parity.zig` / `test_full_parity.zig` if gold `.fimg` files are interleaved.

### 19. Parity Benchmark Fixture Loader (`benchio.zig`)
- **Feebee:** `src/feebee/zig/benchio.zig` parses C++ Feebee `scene.json` + `.bin` exports for `test-fast`, `test-full`, and `bench-perf`.
- **Luca:** None.
- **Conflict:** Specific to C++ Feebee parity testing.
- **Target:** **Keep in Feebee** as an adapter translating legacy parity fixtures into `FeebeeScene` / `luca.MeshInput` / `luca.CameraInput`.

---

## F. Build & Configuration

### 20. Build Options & Precision/SIMD Plumbing (`buildoptions.zig`, `buildconfig.zig`)
- **Feebee:** `buildoptions.zig` has shared options (`precision`, `simd`, `simd_vector_width`) plus Feebee-specific options (`simd_leaf`, `simd_newton`, `simd_packet`, `simd_tex`, `simd_bvh_build`).
- **Luca:** `luca.buildoptions` / `luca.buildconfig` defines `precision`, `simd`, `simd_vector_width`, `F`, `Vec2F`, `Vec3F`, `Mat22F`, `Mat33F`, `Mat44F`.
- **Conflict:** Duplicate `F`/`Vec*`/`Mat*` definitions and tolerance constants.
- **Target:** **Re-export `F`, `Vec*`, `Mat*` from `luca.buildconfig`** and keep only Feebee-specific SIMD flags and ray-tracing tolerances in `src/feebee/zig/buildconfig.zig`.

---

## Summary: Target Wrapper Types in Feebee

```zig
pub const FeebeeMesh = struct {
    mesh: luca.MeshInput,
    material: MaterialType = .unlit,
    object_type: ObjectType = .solid,
    priority: i32 = 0,
    refractive_index: F = 1.0003,
    thickness: F = 1.0,
    bvh: MeshBvh = .auto,
};

pub const FeebeeCamera = struct {
    camera: luca.CameraInput,
    aperture_radius: F = 0.0,
    focus_dist: ?F = null,
};

pub const FeebeeScene = struct {
    meshes: []const FeebeeMesh,
    cameras: []const FeebeeCamera,
    frame_count: usize = 1,
    ambient_refractive_index: F = 1.0003,
};
```

## Recommended Migration Phases
1. **Phase 1 (Drop-in deduplication):** Items **1, 2, 17, 20** — remove duplicate core/I/O modules and re-export from `luca`.
2. **Phase 2 (Luca extensions):** Items **3, 4, 10, 14, 15** — add `evalSurfAndJacobian`, primary ray generation, `.angle_averaged` normals, random-access hit shading in `luca.shaderops`, and verify `luca.textureops` UV conventions.
3. **Phase 3 (Feebee scene & shader switchover):** Items **5–9, 11–13, 16, 18, 19** — switch Feebee's public API to `FeebeeMesh` / `FeebeeCamera` / `FeebeeScene` wrapping Luca types, keeping `benchio.zig` as the parity adapter so `test-unit`, `test-fast`, and `test-full` stay green throughout.
