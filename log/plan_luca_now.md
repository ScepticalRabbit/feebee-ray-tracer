# Luca — Immediate Additions (`plan_luca_now.md`)

Changes to add to **Luca** (`~/luca-render/`) to support the Feebee migration while keeping shared scientific imaging primitives clean for both **Riley** and **Feebee**.

---

## 1. `MeshType.isCurved()` (`meshtypes.zig`)
- Add `pub inline fn isCurved(self: MeshType) bool` returning `true` for `.tri6`, `.quad8`, and `.quad9`.
- Replaces Feebee's temporary `types.isCurvedMesh`.

## 2. Per-Element Constant Shader (`ElemInput` / `ElemStatic` / `ElemPrepared`)
- Add `ElemInput` alongside `NodalInput` in `shadertypes.zig`, with `.elem` variants on `ShaderMonoInput`, `PipeSourceInput`, `ShaderMonoStatic`, `PipeSourceStatic`, `ShaderMonoPrepared`, and `PipeSourcePrepared`.
- Stores per-element data `[elem][comp]` (no `local_node` dimension) with `output_gain`, `output_offset`, `scaling: ScaleStrategy`, and `scale_over: ScaleOver`.
- Evaluation is a direct lookup by `elem_idx` + `scale_mul * val + scale_add` (zero shape-function interpolation).
- Replaces Feebee's legacy `SurfaceType.solid_color` without node-duplication hacks, and will also be exposed in Riley ([plan_riley_future.md](./plan_riley_future.md)).

## 3. Scattered Single-Hit Shader Evaluator (`shadereval.zig` — Design A)
- New module `luca.shadereval` evaluating any `ShaderExecutionPrepared` (`.direct` or `.pipe`) at one arbitrary hit point with zero heap allocation and zero churn in Riley:
  ```zig
  pub fn HitEvalPoint(comptime N: usize) type {
      return struct {
          elem_idx: usize,
          weights: [N]F,
          xi: F,
          eta: F,
          world_pos: [3]F,
          normal: [3]F,
      };
  }

  pub fn evalHit(
      comptime N: usize,
      exec: *const shadertypes.ShaderExecutionPrepared,
      hit: HitEvalPoint(N),
      out_channels: []F,
  ) void
  ```
- Reads directly from contiguous `[elem][comp][local_node]` slices in `MeshShaderSetPrepared` (no `LocalShaderBuff(N)` stack `@memcpy` for single rays).
- Uses `textureops.sampOneLane` (inner-SIMD across filter taps) when `buildconfig.config.simd == .on`, and `textureops.sampScal` when `.off`.
- Supports all shader sources (`nodal`, `elem`, `tex_*`, `func_*`, `speckle`) and full `ShaderPipePrepared` execution (`RegistersOutputScalar` + stages + resolver).

## 4. Sobol Quasi-Monte Carlo Sampler (`sobol.zig` + `sobol_matrices.bin`)
- Move `src/feebee/zig/sobol.zig` and `src/feebee/zig/sobol_matrices.bin` (416 KB, Joe-Kuo 1024-D 52-bit direction numbers, MIT License) into Luca and export `luca.sobol` / `luca.SobolSampler`.
- Shared between Feebee (pixel, lens, and bounce sampling) and future Riley Sobol/MC pixel sampling ([plan_riley_future.md](./plan_riley_future.md)).

## 5. Primary Ray Generation from `CameraPrepared` (`cameraprojops`)
- Add helpers to construct world-space primary rays `(origin, direction)` from `CameraPrepared`:
  - `rayFromIdealRasterPoint(cam_prep, ideal_x_px, ideal_y_px)` using `principal_point_px`, `pixels_size`, `focal_length`, and `rot_world` (`+x` right, `+y` up, `-z` forward).
  - `rayFromObservedRasterPoint(cam_prep, obs_x_px, obs_y_px)` applying `calcPinholeRasterPoint` when `distort != .none`.

## 6. Curved Surface & Jacobian Evaluation (`shapefun.zig`)
- Promote Feebee's `evalSurfAndJacobian(comptime N: usize, xi: F, eta: F, nodes: *const [N]Vec3F)` into `luca/src/shapefun.zig`.
- Verify `tri6`, `quad8`, and `quad9` local node ordering and `d_xi × d_eta` sign match `luca.shapefun.parentNodeCoords`.

## 7. Angle-Averaged Normals (`normals.zig`)
- Add `.angle_averaged` to `luca.NormalType` and implement angle-weighted vertex normal averaging in `luca/src/normals.zig` (matching Feebee's `ShadingType.angle_averaged` and available to Riley).

## 8. 8-Bit Grayscale BMP Loading (`imageio.zig`)
- Verify/ensure `imageio.loadBMP` supports uncompressed 8-bit grayscale BMPs into `TexDataFix(F, 1)` with exact `byte / 255.0` normalization (required for `data/full/shared_speckle.bmp`).

## 9. 5-D Image Batch Buffer Helpers (`imageops.zig` / `sceneops.zig`)
- Lift Riley's `[cam][frame][chan][row][col]` output batch helpers into Luca so Riley (`raster`/`rasterInto`) and Feebee (`render`/`renderInto`) share identical buffer semantics:
  - `calcImageBatchDims`
  - `validateImageBatchArray`
  - `initImageBatchArray`
  - `frameImageView` (wrapping `fixedPrefixView`)
