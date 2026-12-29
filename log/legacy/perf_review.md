# Feebee Zig Single-Threaded Scalar Performance Review (Opt 1–11)

This document lists 11 concrete single-threaded, **scalar-only** (no `@Vector` / SIMD)
optimisation candidates identified from reviewing the hot rendering path of the Zig
Feebee prototype against the CAVL Performance Oriented Software Guide and CAVL Zig Style
Guide.

- **Precision & Target:** `f64`, scalar, `-Doptimize=ReleaseFast -Dcpu=native`.
- **Constraint:** Preserve Stage 1 numerical parity (`zig build test-unit` and
  `zig build test-fast -Doptimize=ReleaseFast`).
- **Baseline:** Recorded in `./log/perf_opt_log.md` (Step 0, post-`fastMemset` fix).
- **Previously tested:** Opt 12 (manual `@mulAdd` FMA pass) was tested and **reverted**
  (`0.91×–1.01×`); see `./log/perf_opt_log.md`.

---

## Summary Table

| # | Optimisation | Primary File(s) | Main Target Workloads | Expected Gain | Parity Risk |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | Push-time AABB culling + `(node_idx, t_near)` stack + `neg_orig_inv_dir` slab test | `intersect.zig` | B1–B7 (all) | High (especially B1–B3) | None |
| **2** | Pack `BlasNode` & `TlasNode` to 64 bytes (1 cache line) | `bvh.zig` | B1–B7 (larger meshes most) | Medium | None |
| **3** | Tighten planar element AABB expansion (`TRI3`/`QUAD4`) | `bvh.zig` | B1–B3 | Medium–High | Very low |
| **4** | Comptime-specialise `intersectBlas` per `ElementType` | `intersect.zig` | B1–B7 | Medium | None |
| **5** | Single-mesh TLAS fast path (`blases.len == 1`) | `intersect.zig` | B1–B7 (single-mesh scenes) | Low–Medium | None |
| **6** | Defer `overwriteHitAttributes` & `point_intersection` until post-traversal | `intersect.zig` | B1–B7 (multi-hit rays) | Medium | None |
| **7** | Fuse `evaluateSurface` + `faceJacobian` + squared residual check in Newton | `intersect.zig`, `shapefun.zig` | B4–B7 (curved elements) | High (B4–B7) | Very low |
| **8** | Skip redundant ray normalisation in `buildRayProjectionBasis` | `intersect.zig` | B4–B7 (curved elements) | Low–Medium | Very low |
| **9** | In-place iterative ray loop + `UNLIT` early exit + uninit `interior_list` | `render.zig`, `materials.zig` | B1–B7 (B1–B6 unlit, B7 diffuse) | Medium–High | None |
| **10** | Hoist pixel origin out of sample loop + comptime-specialise `renderImageSingleThread` | `render.zig` | B1–B7 | Low–Medium | None |
| **11** | Fast `vec3StableNormalized` + `@ctz` bit-skip in `sobol.sample` | `ray.zig`, `sobol.zig` | B1–B7 | Low–Medium | Very low |

---

## A. BVH Layout & Traversal

### Opt 1 — Push-Time AABB Culling, `(node_idx, t_near)` Stack, and Precomputed `neg_orig_inv_dir` Slab Test

- **Files:** `src/feebee/zig/intersect.zig` (`intersectAABB` L91–113, `intersectTlas` L345–410, `intersectBlas` L412–506)
- **Current behaviour:**
  1. Every internal node calls `intersectAABB` on **both** children to sort near/far, discards the hit/miss booleans (`_ = intersectAABB(...)`), pushes **both** children unconditionally, and then pops each child and calls `intersectAABB` **a second time** on the exact same AABB. That doubles the total number of AABB slab tests per ray and causes missed children to be pushed/popped unnecessarily.
  2. Each slab test computes `(box.corner_min[ii] - ray.origin.vec[ii]) * inv_dir.vec[ii]`.
- **Proposed change:**
  1. Precompute `neg_orig_inv_dir = .{ -ray.origin.vec[0] * inv_dir.vec[0], ... }` once per ray so each slab bound is `box.corner * inv_dir + neg_orig_inv_dir` (a single FMA with zero subtraction before multiply).
  2. Test the root AABB once before entering the loop. For internal nodes, evaluate both child AABBs once:
     - Only push children that hit **and** have `t_near <= hit_out.t`.
     - If both hit, push the farther child with its `t_near` onto a stack of `struct { node_idx: u32, t_near: F }` and continue directly into the nearer child without a stack push/pop.
     - When popping from the stack, skip immediately if `entry.t_near > hit_out.t` without re-testing the AABB.
- **Expected impact:** Cuts AABB tests by ~2× and halves BVH stack traffic across every workload (biggest win on traversal-bound `TRI3` B1/B2 and `QUAD4` B3).
- **Parity risk:** None (exact same hit selection and `t_near` ordering; watch NaN/Inf handling when `ray.direction[ii] == 0` so `0 * Inf` does not produce unexpected `NaN` in `neg_orig_inv_dir`).

---

### Opt 2 — Pack `BlasNode` and `TlasNode` to 64 Bytes (One Cache Line)

- **Files:** `src/feebee/zig/bvh.zig` (`BlasNode` L80–87, `TlasNode` L117–122)
- **Current behaviour:**
  - `AABB` is `6 × f64 = 48` bytes.
  - `BlasNode` stores `leaf_elem_offset: usize` (8 B), `element_count: usize` (8 B), and `left_child_idx: ?usize` (16 B = 8 B payload + 8 B padded tag) → **80 bytes** per node.
  - `TlasNode` has the same `usize` + `?usize` fields → **80 bytes** per node.
  - Every node straddles two 64-byte L1 cache lines, causing split loads during traversal.
- **Proposed change:**
  - Replace `usize` / `?usize` with `u32` (sufficient for up to 4 billion elements/nodes) and encode leaf vs internal using `element_count == 0` (internal, `first_child_or_elem` is `left_child_idx`) vs `element_count > 0` (leaf, `first_child_or_elem` is `leaf_elem_offset`):
    - `bounding_box: AABB` (48 B)
    - `first_child_or_elem: u32` (4 B)
    - `count: u32` (4 B)
    - Total: **56 bytes** (or explicitly `align(64)` padded to **64 bytes** so every node sits in exactly one cache line, and `std.debug.assert(@sizeOf(BlasNode) <= 64)`).
  - Apply the identical layout to `TlasNode`.
- **Expected impact:** Reduces BVH memory footprint by 20–30%, eliminates split cache-line fetches, and removes the `?usize` optional tag branch in the traversal loop. Modest on 24-element cubes, larger on 400+ element plates and high-poly meshes.
- **Parity risk:** None.

---

### Opt 3 — Tighten Planar Element AABB Expansion (`TRI3` / `QUAD4`)

- **Files:** `src/feebee/zig/bvh.zig` (L451: `box.expand(0.1, buildconfig.tol.aabb_min_buffer)`)
- **Current behaviour:**
  - Every element AABB — including flat `TRI3` and `QUAD4` elements — is inflated by **10% of its max extent on every side** (`+20%` width per axis, `+73%` box volume).
  - That 10% safety margin exists only because quadratic curved elements (`TRI6`, `QUAD8`, `QUAD9`) can bulge outside the convex hull of their nodes. For `TRI3` and `QUAD4`, the element is strictly contained within its nodal AABB.
  - Inflated AABBs cause severe overlap between sibling BVH nodes, forcing rays to traverse neighbouring leaves and test false-positive elements.
- **Proposed change:**
  - For `.tri3` and `.quad4`, expand only by `buildconfig.tol.aabb_min_buffer` (`1e-9`, zero relative buffer) to guard against axis-aligned degenerate zero-thickness boxes.
  - Keep `0.1` relative expansion for curved `.tri6`, `.quad8`, `.quad9`.
- **Expected impact:** Significant reduction in visited BVH nodes and wasted `intersectTri3` / `intersectQuad4` tests on B1, B2, and B3.
- **Parity risk:** Very low (flat triangles and bilinear quads lie strictly inside the convex hull of their vertices; `1e-9` absolute buffer handles coplanar/axis-aligned grazing rays).

---

### Opt 4 — Comptime-Specialise `intersectBlas` per `ElementType`

- **Files:** `src/feebee/zig/intersect.zig` (`intersectBlas` L412–506)
- **Current behaviour:**
  - Inside the innermost leaf-element loop (L475–481), `intersectBlas` switches on runtime `mesh_blas.element_type` for every single element tested, computes `coords_per_elem` dynamically, and keeps `proj_basis` live on the stack even for planar `TRI3` / `QUAD4` meshes.
- **Proposed change:**
  - Dispatch **once** at the entry of `intersectBlas` via `switch (mesh_blas.element_type)` into a comptime-specialised `intersectBlasElem(comptime elem_type: meshtypes.ElementType, ...)`.
  - Inside `intersectBlasElem`:
    - `nodes_per_elem` and `coords_per_elem` become comptime constants (allowing constant-stride slice indexing and better LLVM register allocation).
    - `proj_basis` is completely eliminated for `.tri3` and `.quad4`.
    - The leaf loop calls the single concrete intersection kernel directly with zero runtime switch.
- **Expected impact:** Removes per-element branch overhead and reduces register pressure inside the traversal loop across B1–B7.
- **Parity risk:** None.

---

### Opt 5 — Single-Mesh TLAS Fast Path (`blases.len == 1`)

- **Files:** `src/feebee/zig/intersect.zig` (`intersectTlas` L345–410)
- **Current behaviour:**
  - Even when a scene has only 1 mesh (true for B1–B7 and many single-specimen DIC scenes), `intersectTlas` allocates a 64-entry stack, pushes root `0`, runs the TLAS loop, tests the TLAS root AABB, and then calls `intersectBlas`, which immediately tests the identical BLAS root AABB again.
- **Proposed change:**
  - At the top of `intersectTlas`, if `scene_tlas.blases.len == 1`, skip the TLAS stack and loop completely and call `intersectBlas` directly on `&scene_tlas.blases[0]`.
- **Expected impact:** Removes TLAS stack setup, loop overhead, and a redundant root AABB test on every ray in single-mesh scenes (B1–B7).
- **Parity risk:** None.

---

### Opt 6 — Defer `overwriteHitAttributes` and `point_intersection` Until Post-Traversal

- **Files:** `src/feebee/zig/intersect.zig` (`intersectBlas` L483–502, `overwriteHitAttributes` L779–883)
- **Current behaviour:**
  - Whenever an element hit beats the current `hit_out.t`, `intersectBlas` immediately computes `rayAtT`, copies all BLAS metadata, and calls `overwriteHitAttributes` — which evaluates shape weights, interpolates UVs, samples textures (potentially cubic/bicubic/Lanczos), and computes nodal normal interpolation or a full `faceJacobian` + cross product for blended shading.
  - If a subsequent BVH leaf yields a closer hit, all of that work is thrown away.
- **Proposed change:**
  - During TLAS/BLAS traversal, record only the lightweight winning hit state: `best_t`, `best_interp_coords`, `best_geom_normal`, `best_blas_ptr`, and `best_elem_idx`.
  - After traversal finishes (only if a hit was found), compute `point_intersection`, copy BLAS metadata, and call `overwriteHitAttributes` **exactly once** for the final closest hit.
- **Expected impact:** Eliminates wasted texture sampling, shape-function evaluation, and Jacobian computation on occluded hits; also shrinks the leaf loop body, improving instruction cache density and register allocation in `intersectBlas`.
- **Parity risk:** None (strictly identical output for the closest hit).

---

## B. Element Intersection & Curved-Element Newton Solver

### Opt 7 — Fuse `evaluateSurface` + `faceJacobian` and Use Squared Residual Check in Newton Loop

- **Files:** `src/feebee/zig/intersect.zig` (`intersectCurvedElem` L275–343, `evaluateSurface` L595–608), `src/feebee/zig/shapefun.zig`
- **Current behaviour:**
  - On **every** Newton iteration (up to 30 iterations per element test on `TRI6`, `QUAD8`, `QUAD9`):
    1. `evaluateSurface(N, xi, eta, &nodes)` computes `shapeWeights(N, xi, eta)` and loops `0..N` over `nodes`.
    2. `shapefun.faceJacobian(N, xi, eta, &nodes)` immediately recomputes all the `(1 ± xi)`, `(1 ± eta)`, `xi^2`, `eta^2` polynomials for `dN/dxi` and `dN/deta`, and loops `0..N` over `
    nodes` a second time.
    3. `ray_mod.vec3Norm(resid) < res_tol` executes a hardware `@sqrt` on every iteration just to compare against `res_tol`.
- **Proposed change:**
  1. Add a fused `shapefun.evalSurfAndJacobian(comptime N: usize, xi: F, eta: F, nodes: *con
  st [N]Vec3F)` helper that computes `N_i`, `dN_i/dxi`, and `dN_i/deta` together using shared polynomial terms and accumulates `surf_pt`, `d_xi`, and `d_eta` in a single pass over `nodes`.
  2. Precompute `const res_tol_sq = res_tol * res_tol;` before the Newton loop and check 
 `ray_mod.vec3NormSq(resid) < res_tol_sq`, removing `@sqrt` from every iteration.
- **Expected impact:** Directly attacks the hottest inner loop of curved elements (B4 `TRI6`, B5/B7 `QUAD8`, B6 `QUAD9`). Expect a substantial speedup on all curved-element benchmarks.
- **Parity risk:** Very low (`vec3NormSq(r) < tol * tol` is algebraically equivalent to `vec3Norm(r) < tol` for `tol >= 1e-12` in `f64`, well above subnormal range).

---

### Opt 8 — Skip Redundant Ray Normalisation in `buildRayProjectionBasis`

- **Files:** `src/feebee/zig/intersect.zig` (`buildRayProjectionBasis` L115–126)
- **Current behaviour:**
  - `buildRayProjectionBasis` is called once per curved-element BLAS traversal per ray.
  - It calls `vec3StableNormalized(ray.direction)` (which does `abs_max`, divide, `sqrt`, divide) even though all primary and scattered rays in Feebee are already unit-length.
  - Then it takes `cross(ez, axis)` where `axis` is `(1,0,0)` or `(0,1,0)`, and calls `vec3StableNormalized` again. Since `ez` is unit length and `|ez.x| < 0.9` (or `|ez.y| <= 1`), `cross(ez, (1,0,0)) = (0, ez.z, -ez.y)` has length `sqrt(ez.y^2 + ez.z^2) >= sqrt(0.19) ≈ 0.436`, so it can never overflow or underflow — a simple single `1 / sqrt(ez.y^2 + ez.z^2)` suffices, and `cross(ez, axis)` has one known zero component.
- **Proposed change:**
  - Assert unit length in Debug (`std.debug.assert(@abs(ray_mod.vec3NormSq(ray.direction) - 1.0) < 1.0e-6)`) and use `ez = ray.direction` directly.
  - Compute `ex` directly from the two non-zero components of `cross(ez, axis)` with a single `1.0 / @sqrt(...)` instead of full `vec3StableNormalized`.
- **Expected impact:** Eliminates two `vec3StableNormalized` calls (including two divisions and a `sqrt`) on every ray entering a curved-element BLAS (B4–B7).
- **Parity risk:** Very low (rays are already normalised at creation in `primaryRayPinhole`, `primaryRayThinLens`, and `materials.zig`; verify all ray creation sites).

---

## C. Path Tracing & Render Loop

### Opt 9 — In-Place Iterative Ray Loop, `UNLIT` Early Exit, and Uninitialised `interior_list`

- **Files:** `src/feebee/zig/render.zig` (`traceRayStack` L284–444), `src/feebee/zig/materials.zig` (`RayStack` L20–34), `src/feebee/zig/types.zig` (`RayState`)
- **Current behaviour:**
  1. `RayState` is ~512 bytes (primarily because of `interior_list: [16]InteriorEntry` with default initialisers).
  2. On **every** primary ray, `traceRayStack` constructs a `RayState` (zero-initialising the entire 16-entry `interior_list`), copies ~512 bytes into `stack.items[0]` (`stack.push`), then immediately copies ~512 bytes back out into `current_state` (`stack.pop`) — and repeats that full push+pop copy on every diffuse/specular bounce!
  3. For `.unlit` materials (B1–B6), the ray terminates on the very first bounce after hitting a surface, yet it still pays for `RayStack` push/pop, `interior_count` checks, and `RayState` initialisation.
- **Proposed change:**
  1. Keep `current_state` as a local variable in `traceRayStack` without pushing the primary ray onto `stack` at all.
  2. In `types.RayState`, leave `interior_list: [interior_list_max]InteriorEntry = undefined` (it is always guarded by `interior_count: u8 = 0`), eliminating ~384 bytes of dead zero-initialisation per primary ray.
  3. On single-ray bounces (diffuse, specular, single-branch refractive), update `current_state` **in-place** and `continue` the loop — only push onto `stack` when a refractive hit genuinely splits into two rays (reflected + transmitted), and only pop from `stack` when the current path terminates.
  4. Fast-path primary `.unlit` hits: when `hit.material == .unlit`, accumulate `hit.face_color * throughput` and terminate without touching `stack`.
- **Expected impact:** Eliminates ~1 KB of struct copying and zero-initialisation per primary ray and per diffuse bounce. High impact on B1–B6 (unlit) and B7 (multi-bounce diffuse).
- **Parity risk:** None (identical ray order and evaluation; only avoids redundant copies).

---

### Opt 10 — Hoist Pixel Origin Out of Sample Loop & Comptime-Specialise `renderImageSingleThread`

- **Files:** `src/feebee/zig/render.zig` (`renderImageSingleThread` L180–282)
- **Current behaviour:**
  1. Inside the innermost `0..samples` loop (L206–211), the code recomputes `camera.pixel_00_center + pixel_spacing_x * (ii + jitter_x - 0.5) + pixel_spacing_y * (jj + jitter_y - 0.5)` from scratch on every sample, including two `@floatFromInt` conversions of `ii` and `jj`.
  2. Inside the sample loop, runtime branches check `is_thin_lens` and `use_adaptive` on every sample, and `config.grayscale` on every pixel.
- **Proposed change:**
  1. Hoist `row_origin = camera.pixel_00_center + pixel_spacing_y * (@as(F, @floatFromInt(jj)) - 0.5)` to the `jj` loop, and `px_origin = row_origin + pixel_spacing_x * (@as(F, @floatFromInt(ii)) - 0.5)` to the `ii` loop. Then per sample, `pixel_sample = px_origin + pixel_spacing_x * jitter[0] + pixel_spacing_y * jitter[1]`.
  2. Comptime-specialise the inner render loop on `(comptime is_thin_lens: bool, comptime use_adaptive: bool, comptime is_grayscale: bool)` (8 tiny specialisations dispatched once per frame) so dead branches (lens disk sampling, Welford variance + `@sqrt`, RGB/gray switch) are compiled out completely.
- **Expected impact:** Cleaner inner sample loop, fewer float ops per sample, zero branch misprediction on camera/adaptive/output mode across B1–B7.
- **Parity risk:** Very low (slight reassociation of `ii + (jitter - 0.5)` vs `(ii - 0.5) + jitter`, well within `1e-15` in `f64`).

---

## D. Math & Sobol' Sampling

### Opt 11 — Fast `vec3StableNormalized` and `@ctz` Bit-Skip in `sobol.sample`

- **Files:** `src/feebee/zig/ray.zig` (`vec3StableNormalized` L58–73), `src/feebee/zig/sobol.zig` (`sample` L79–96)
- **Current behaviour:**
  1. `vec3StableNormalized` always computes `abs_max`, divides by `abs_max` (`1.0 / abs_max`, 3 multiplies), computes `norm`, divides by `norm` (`1.0 / len`, 3 multiplies) — paying **2 divisions + 6 multiplies + 1 sqrt + 2 branches** on every primary ray and every scattered ray, solely to guard against extreme `> 1e150` / `< 1e-150` magnitudes that almost never occur.
  2. `sobol.sample` loops bit-by-bit (`while (idx != 0) : (idx >>= 1)`), executing a branch `if ((idx & 1) != 0)` for every bit position up to the highest set bit, including all zero bits.
- **Proposed change:**
  1. In `vec3StableNormalized`, compute `len_sq = vec3NormSq(vec_in)`. In the overwhelmingly common normal range (`len_sq > 1.0e-100 and len_sq < 1.0e100` for `f64`), return `vec_in.mulScal(1.0 / @sqrt(len_sq))` directly (1 division, 1 sqrt, 3 multiplies); fall back to the `abs_max`-scaled path only for extreme/subnormal/overflowing vectors.
  2. In `sobol.sample`, use `@ctz(idx)` to jump directly to the next set bit (`const tz = @ctz(idx); result ^= sobol_matrices[mat_base + tz]; idx &= idx - 1;`), removing the unpredictable per-bit `if ((idx & 1) != 0)` branch.
- **Expected impact:** Reduces primary ray generation and Sobol' jitter/scatter overhead across B1–B7 (most noticeable on high-SPP scenes like B1/B2 and multi-bounce B7).
- **Parity risk:** Very low (exact same mathematical result to ~1 ULP for `vec3StableNormalized`; bit-identical for `sobol.sample`).
