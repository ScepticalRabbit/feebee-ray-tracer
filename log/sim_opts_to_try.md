# Feebee Portable SIMD Optimisation Plan (`@Vector`)

## 1. Architecture & Riley Pattern

All SIMD work follows Riley's portable `@Vector` module layout so the scalar implementation
remains cleanly buildable, testable, and A/B-comparable at all times:

- **`FILE.zig`**: Thin public wrapper and import entry point for callers; selects `_scalar`
  or `_simd` via `comptime` checks on `buildconfig.zig` enums.
- **`FILE_common.zig`**: Shared types, constants, and helpers used by both `_scalar` and
  `_simd` (omitted when scalar and SIMD are fully independent).
- **`FILE_scalar.zig`**: Existing scalar implementation (omitted when all scalar code
  lives in `_common`).
- **`FILE_simd.zig`**: Portable Zig `@Vector` implementation.

### Build Configuration (`buildoptions.zig`, `buildconfig.zig`, `build.zig`)

Lifted from Riley and extended with per-subsystem A/B strategy enums:

- **Master options:**
  - `-Dsimd=on|off` (`SimdMode`, default `.on` once SIMD lands)
  - `-Dsimd-vector-width=0|4|8|16` (`0` uses precision default targeting 512-bit vectors:
    `S = 8` for `f64`, `S = 16` for `f32`, letting LLVM lower to 2×256-bit on AVX2 or
    1×512-bit on AVX-512 Zen 4)
- **Standard SIMD types in `buildconfig.zig`:**
  - `pub const S = config.simd_vec_width;` (`SimdWidth = S`)
  - `pub const VecSF = @Vector(S, F);`
  - `pub const VecSU = @Vector(S, usize);`
  - `pub const VecSI = @Vector(S, isize);`
  - `pub const VecSB = @Vector(S, bool);`
  - `pub const VecSU8 = @Vector(S, u8);`
  - `pub const VecSU32 = @Vector(S, u32);`
  - `pub const VecSI32 = @Vector(S, i32);`
- **Per-subsystem A/B strategy enums (`buildoptions.zig` / `build.zig`):**
  - `-Dsimd-leaf=off|inner4|inner8`
  - `-Dsimd-bvh=off|bvh4|bvh8`
  - `-Dsimd-newton=off|inner|outer|hybrid`
  - `-Dsimd-packet=off|sample_packet|tile_2x4|strip_1xs|hybrid`
  - `-Dsimd-tex=off|inner|outer`
  - `-Dsimd-bvh-build=off|on`

---

## 2. Benchmark & Acceptance Protocol

Every candidate below is A/B tested against the scalar baseline at **both 1T and 8T**
(`zig build ... -Doptimize=ReleaseFast -Dcpu=native`, `f64`) and logged in
`./log/simd_perf_log.md`:

- **Workloads:**
  - `B2`: `tri3_plate_512_16spp_1f` (400 `TRI3`, 512×512, 16 spp)
  - `B8`: `tri3_plate_512_64spp_1f` (400 `TRI3`, 512×512, 64 spp)
  - `G1`–`G5`: `geom_1e5` (`tri3`, `quad4`, `tri6`, `quad8`, `quad9`, 512×320, 4 spp)
  - `B7`: `quad8_cube_diffuse_256_8spp` (24 `QUAD8`, 256×256, 8 spp, `max_depth=15`)
  - **`T1` (new):** Speckle-textured mesh with **Catmull-Rom** sampler (512×512, 16 spp)
- **Correctness gates:**
  - `zig fmt --check src/`
  - `zig build test-unit -Dsimd=off` and `zig build test-unit -Dsimd=on` (including
    scalar-vs-SIMD parity tests across all element types, materials, and samplers)
  - `zig build test-fast -Doptimize=ReleaseFast` with `-Dsimd=off` and `-Dsimd=on`
  - Strict IEEE `f64` everywhere except transcendental texture kernels (e.g. Lanczos `sin`
    via Riley's `maths_simd.zig`), where small ULP tolerances are allowed provided
    `test-fast` parity passes.

---

## 3. Numbered List of SIMD Optimisations to Investigate

### Step 0 — SIMD Infrastructure & Baseline Harness (Prerequisite)
- Port Riley's `SimdMode`, `S`/`SimdWidth`, `VecSF`/`VecSU`/`VecSI`/`VecSB`/`VecSU8`/
  `VecSU32`/`VecSI32`, and per-subsystem strategy enums into `buildoptions.zig`,
  `buildconfig.zig`, and `build.zig`.
- Add the `T1` speckle-texture + Catmull-Rom benchmark workload.
- Record clean 1T and 8T scalar baselines in `./log/simd_perf_log.md`.

---

### SIMD-01 — SoA Leaf Geometry Packing + Inner-SIMD Leaf Intersection (`TRI3`, `QUAD4`)
- **Files:** `bvh.zig` / `bvh_common.zig` / `bvh_scalar.zig` / `bvh_simd.zig`,
  `intersect.zig` / `intersect_common.zig` / `intersect_scalar.zig` / `intersect_simd.zig`
- **Type:** **Inner SIMD** (1 ray vs 4 or 8 primitives in parallel).
- **Strategy & A/B Variants:**
  - Pack each BVH leaf's `<= W` (`W = 4` or `W = 8`) primitives into contiguous SoA arrays
    at BVH build time (`v0x[W], v0y[W], v0z[W], e1x[W], ...`, padded with degenerate
    sentinels so masked-out lanes never hit).
  - Precompute triangle edges (`e1 = v1 - v0`, `e2 = v2 - v0`) at leaf-pack time to avoid
    re-subtracting per ray.
  - Test `inner4` (`@Vector(4, F)`, `max_elements_per_leaf = 4`) vs `inner8`
    (`@Vector(8, F)`, `max_elements_per_leaf = 8` on AVX-512).
- **Why first:** Directly closes the remaining `1.20×` gap vs C++ Feebee on `B2`/`B8`
  (where C++ uses 4-wide Eigen leaf arrays), speeds up **all** ray types (primary +
  incoherent secondary), and requires zero ray-packet divergence handling.

---

### SIMD-02 — Wide BVH Traversal (`BVH4` & `BVH8`)
- **Files:** `bvh_simd.zig`, `intersect_simd.zig`
- **Type:** **Inner SIMD** (1 ray vs 4 or 8 child AABBs simultaneously).
- **Strategy & A/B Variants:**
  - Collapse the SAH `BVH2` tree into a `BVH4` (4-wide SoA child bounds: `min_x[4]`,
    `max_x[4]`, ..., child indices, leaf counts) or `BVH8` (8-wide SoA child bounds).
  - Single ray evaluates all 4 or 8 child AABB slab tests in one vector pass, extracts the
    hit bitmask, sorts hit children nearest-first, and pushes only valid hits with
    `t_near <= best_hit.t`.
  - A/B test `bvh4` vs `bvh8` (and compare tree depth, BVH build overhead, and traversal
    speed on `G1`–`G5`, `B2`/`B8`, and `B7`).
- **Why high value:** Cuts BVH depth by `2×` (`BVH4`) to `3×` (`BVH8`), slashes cache misses
  on 100k-element meshes (`G1`–`G5`), and accelerates incoherent secondary rays (`B7`) where
  outer ray packets degrade.

---

### SIMD-03 — Texture Sampling & Spline Kernels (`texsampler`)
- **Files:** `texsampler.zig` / `texsampler_common.zig` / `texsampler_scalar.zig` /
  `texsampler_simd.zig`, plus `maths_simd.zig` (lifted from Riley for `sinApproxSIMD`)
- **Type:** **Inner SIMD** vs **Outer SIMD** (A/B tested, matching Riley's `TexSIMDPolicy`).
- **Strategy & A/B Variants:**
  - **Inner SIMD (`-Dsimd-tex=inner`):** For 4-tap (`Catmull-Rom`, `B-spline`,
    `Mitchell-Netravali`, `Lanczos-2`) and 6-tap (`Lanczos-3`, `Quintic spline`) separable
    kernels, compute the 4 horizontal weights in `@Vector(4, F)` (or 8-padded
    `@Vector(8, F)` for 6-tap), load contiguous texel rows directly into vectors when
    in-bounds, and evaluate the 2D tensor-product sum with vector FMA + horizontal reduce.
  - **Outer SIMD (`-Dsimd-tex=outer`):** When paired with ray packets (SIMD-05), evaluate UV
    coordinates and polynomial spline weights across `S` rays in parallel with scalar texel
    gathers.
- **Target workload:** `T1` (speckle texture + Catmull-Rom) and `sampler_*` fast parity
  cases.

---

### SIMD-04 — Curved-Element Newton Solver & Shape Functions (`TRI6`, `QUAD8`, `QUAD9`)
- **Files:** `shapefun.zig` / `shapefun_common.zig` / `shapefun_scalar.zig` /
  `shapefun_simd.zig`, `intersect_simd.zig`
- **Type:** **Inner SIMD** vs **Outer SIMD** vs **Hybrid** (A/B tested).
- **Strategy & A/B Variants:**
  - **4a — Inner SIMD (`-Dsimd-newton=inner`):** Vectorise nodal shape-function evaluation
    and surface/Jacobian accumulation over the `N` nodes of one element (`@Vector(8, F)`
    for `QUAD8` and padded `TRI6`; `@Vector(8, F)` + 9th lane or `@Vector(16, F)` for
    `QUAD9`), plus vectorised 2D projection & winding-number initial guess.
  - **4b — Outer SIMD (`-Dsimd-newton=outer`):** Given a packet of `S` rays hitting the
    same curved element, run lockstep Newton iterations in SoA (`xi`, `eta`, `t`, residual,
    2×2 Jacobian inverse) with active-lane masking and early-out when all active lanes
    converge (mirroring Riley's `newton_simd.zig`).
  - **4c — Hybrid (`-Dsimd-newton=hybrid`):** Dispatch outer SIMD when `>= K` lanes hit the
    same curved element, and fall back to inner-SIMD single-ray Newton for sparse/divergent
    tails (`< K` active lanes, silhouettes, secondary rays).
- **Target workloads:** `G3` (`tri6`), `G4` (`quad8`), `G5` (`quad9`), and `B7` (`quad8`
  diffuse).

---

### SIMD-05 — Primary Ray Generation, Sobol Jitter & Ray-Packet Traversal (`render`, `ray`, `sobol`)
- **Files:** `ray.zig` / `ray_simd.zig`, `sobol.zig` / `sobol_simd.zig`,
  `render.zig` / `render_common.zig` / `render_scalar.zig` / `render_simd.zig`,
  `intersect_simd.zig`
- **Type:** **Outer SIMD** over `S` rays + **Hybrid** fallback to single-ray inner SIMD.
- **Gather / Packing Strategies to A/B Test:**
  - **`sample_packet`:** Pack `S` consecutive samples (`kk .. kk + S`) of the **same pixel**.
    At `16–64 spp` (`B2`, `B8`, `T1`), all `S` rays share the same pixel origin and hit the
    exact same BVH leaves and elements (~100% coherence!), while simplifying pixel
    accumulation to a single vector reduce.
  - **`tile_2x4`:** Pack a `2×4` spatial pixel block (for `S = 8`; `2×2` for `S = 4`).
    Excels at low SPP (`1–4 spp`, e.g. `G1`–`G5`) where within-pixel packing lacks enough
    samples to fill `S = 8` lanes.
  - **`strip_1xs`:** Pack `1×S` horizontal pixels along a scanline (simplest contiguous
    output store to `out_image`).
  - **`hybrid`:** Automatically choose `sample_packet` when `samples >= S` (and non-adaptive
    or `min_samples >= S`) and `tile_2x4` when `samples < S`; also drop from packet
    traversal to single-ray `BVH4`/`BVH8` + inner-SIMD leaf intersection whenever active
    lanes fall below a utilisation threshold (e.g., secondary bounces in `B7` or thin-lens
    DoF / refractive splits).
- **Secondary components vectorised in packet mode:**
  - Sobol 2D pixel jitter & lens disc sampling across `S` lanes.
  - Slab precomputation (`inv_dir`, `neg_orig_inv_dir`) across `S` rays.
  - Packet frustum / `S`-ray slab test against BVH nodes (`any(hit_mask)` to descend).

---

### SIMD-06 — BVH Construction Acceleration (`bvh_simd.zig`)
- **Files:** `bvh_simd.zig`
- **Type:** **Inner SIMD** over elements and SAH bins.
- **Strategy:**
  - Vectorise Stage 1 element AABB/centroid computation across `S` elements at a time.
  - Vectorise Stage 2 binned SAH cost evaluation across all 16 bins (`@Vector(8, F)` in 2
    passes) and prefix/suffix bound scans.
- **Target workloads:** `G1`–`G5` BVH build time (currently `10.4–13.2 ms` at 8T, ~35–40%
  of `G1`/`G2` total frame time).

---

### SIMD-07 — Post-Sample Accumulation, Luminance & Output Conversion (`render_simd.zig`)
- **Files:** `render_simd.zig`
- **Type:** **Outer SIMD** over `S` pixels/samples.
- **Strategy:**
  - Vectorise sample averaging, `[0, 1]` clamping, RGB→grayscale luminance conversion
    (`0.2126 R + 0.7152 G + 0.0722 B`), and contiguous stores to `out_image` (especially
    when paired with `strip_1xs` or `tile_2x4` ray packets).
