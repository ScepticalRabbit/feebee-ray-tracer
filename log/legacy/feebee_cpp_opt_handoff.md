# C++ Feebee Single-Threaded Optimisation Handoff (`~/pyvale/src/pyvale/feebee/cpp/`)

This document hands off the verified, **scalar-only** (no SIMD intrinsics, no `-march=native`)
optimisations proven in the native Zig Feebee port (`/home/lloydf/feebee-ray-tracer`), so an
agent working in `~/pyvale/src/pyvale/feebee/cpp/` can port the same gains directly into C++
Feebee.

---

## 1. Proven Performance Targets (1 Thread, `f64`, Scalar — No SIMD)

Hardware: AMD Ryzen 7 8845HS, Linux. All timings are single-threaded (`OMP_NUM_THREADS=1`),
in-memory (no disk I/O), median of 3–5 runs after warm-up, verified at exact numerical parity.

| Workload | Elems | C++ Feebee (Now) | Zig Scalar (Now) | Blender `5.1.2` (1T, `f32` Embree) | Zig vs C++ | Zig vs Blender |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 400 | 0.2279 s | **0.0819 s** (`12.80 M/s`) | 0.1405 s (`7.46 M/s`) | **2.78×** | **1.72× faster** |
| **B2** `tri3_plate_512_16spp` (tot) | 400 | 0.8613 s | **0.3233 s** (`12.98 M/s`) | 0.5471 s (`7.67 M/s`) | **2.66×** | **1.69× faster** |
| **G1** `tri3_geom_1e5` (tot / rend) | 100,352 | 0.3691 s (tot) | **0.1760 s / 0.1464 s** | 0.1723 s / 0.1396 s | **2.10×** | 1.02× / 1.05× |
| **G2** `quad4_geom_1e5` (tot / rend) | 99,856 | 0.5305 s (tot) | **0.2037 s / 0.1688 s** | 0.2021 s / 0.1469 s | **2.60×** | 1.01× / 1.15× |
| **G3** `tri6_geom_1e5` (total) | 100,352 | 0.7384 s | **0.4942 s** | — (no native `tri6`) | **1.49×** | — |
| **G4** `quad8_geom_1e5` (total) | 99,856 | 0.7480 s | **0.5045 s** | — (no native `quad8`) | **1.48×** | — |
| **G5** `quad9_geom_1e5` (total) | 99,856 | 0.7696 s | **0.5093 s** | — (no native `quad9`) | **1.51×** | — |
| **B3** `quad4_cube_256_4spp` | 24 | 0.1981 s | **0.0404 s** (`6.50 M/s`) | — | **4.91×** | — |
| **B4** `tri6_cube_256_4spp` | 24 | 0.2514 s | **0.1568 s** (`1.67 M/s`) | — | **1.60×** | — |
| **B5** `quad8_cube_256_4spp` | 24 | 0.3009 s | **0.1987 s** (`1.32 M/s`) | — | **1.51×** | — |
| **B6** `quad9_cube_256_4spp` | 24 | 0.3087 s | **0.1996 s** (`1.31 M/s`) | — | **1.55×** | — |
| **B7** `quad8_cube_diffuse_256_8spp` | 24 | 1.0725 s | **0.7211 s** (`0.73 M/s`) | — | **1.49×** | — |

**Key message:** Every single speedup above comes from data layout, BVH traversal, and removing
redundant per-ray work — zero SIMD intrinsics, zero precision reduction (`f64` throughout), and
100% portable to standard C++17/20.

---

## 2. How to Benchmark & Verify in C++ Land

1. **High-geometry 100k-element benchmark (all 5 element types, pure `cpp_render_scene`):**
   ```bash
   cd /home/lloydf/feebee-ray-tracer
   # Generate 100k meshes once if missing:
   .venv/bin/python data/bench/gen_bench_data.py --sizes 1e5
   # Time C++ Feebee (1 thread):
   OMP_NUM_THREADS=1 ~/pyvale/.venv/bin/python out/perf_vs_cpp/bench_cpp_geom.py
   ```
   Verify `mean_px=0.500000` on all 5 element types.
2. **400-element plate benchmark (matches Blender `B1`):**
   ```bash
   cd /home/lloydf/pyvale
   OMP_NUM_THREADS=1 .venv/bin/python out/bench_feebee.py --threads 1 --width 256 --height 256 --spp 16
   ```
3. **Correctness:** Run `pyvale`'s existing Feebee test suite and verify image outputs against
   baseline renders after every optimisation step (do not change tolerances silently).
4. **Reference Zig implementation:** Every optimisation below is implemented cleanly in
   `/home/lloydf/feebee-ray-tracer/src/feebee/zig/` (`bvh.zig`, `intersect.zig`, `shapefun.zig`,
   `render.zig`, `materials.zig`, `ray.zig`, `sobol.zig`) if you want to inspect the exact
   working code.

---

## 3. Step-by-Step Optimisation Plan (Ordered by Impact & Dependency)

Implement and benchmark **one step at a time** so regressions are caught immediately.

### Phase A — Foundational Layout & Kernel Cleanup (Unlocks BVH & Element Speedups)

#### Step A1 — Flatten `BLAS_Node` Geometry Into Contiguous `BLAS` Arrays + Pack `alignas(64)` Nodes
- **Files:** `rtbvh.h`, `rtbvh.cpp`, `rtrayintersection.cpp`
- **Problem:** Each `BLAS_Node` currently owns 3 heap `std::vector<double>` allocations
  (`node_coords`, `node_normals`, `face_color`), inflating node size past 128 B and scattering
  leaf geometry across the heap.
- **Change:**
  - Move leaf geometry onto 3 flat contiguous `std::vector<double>` buffers on `BLAS`
    (`leaf_coords`, `leaf_normals`, `leaf_attrs`), reordered in leaf-traversal order once at
    the end of `build_single_BLAS`.
  - Pack `BLAS_Node` and `TLAS_Node` into a single 64-byte cache line:
    ```cpp
    struct alignas(64) BlasNode {
        double corner_min[3];          // 24 B
        double corner_max[3];          // 24 B
        uint32_t first_child_or_elem;  // 4 B (left child if count == 0, else leaf elem offset)
        uint32_t element_count;        // 4 B (0 => internal, >0 => leaf)
        // 8 B tail padding -> sizeof(BlasNode) == 64
        bool is_leaf() const { return element_count > 0; }
    };
    static_assert(sizeof(BlasNode) == 64);
    ```
  - Validate once upstream (`element_count <= UINT32_MAX / 2`) and always widen
    `size_t elem_idx = static_cast<size_t>(node.first_child_or_elem) + ll;` **before**
    multiplying by element stride (`coords_per_elem`) to avoid `u32` overflow on huge meshes.
- **Measured Zig gain:** **1.07×–1.08×** render + **1.07×–1.15×** BVH build on 100k elements
  (and much larger in C++ since it also eliminates `3 × num_nodes` heap allocations).

#### Step A2 — Direct Scalar Early-Out `TRI3` and `QUAD4` Kernels (Remove `IntersectionOutput` SoA Marshalling)
- **Files:** `rtrayintersection.cpp` (`intersect_bvh_tri3`, `intersect_bvh_quad4`)
- **Problem:** Both kernels copy rays into 4×3 Eigen matrices, unpack AoS coords into 4-wide
  SoA arrays, and return a 224-byte `IntersectionOutput` by value. On `QUAD4`, both quadratic
  roots (`u1`, `u2`) are evaluated with masks across 4 lanes even on flat quads (`|c| < eps`)
  where `u2` does not exist.
- **Change:** Test each element in the leaf directly against `best_t` with scalar early-outs
  (`disc <= eps`, `u1` bounds, `|c| < eps` skipping `u2`).
- **Measured gain:** Zig's scalar early-out `intersectQuad4` was **3.15× faster** than C++ on
  `HEX8` cubes (`B3`) and **2.39×–2.60× faster** on 100k `QUAD4` (`G2`).

#### Step A3 — Replace `Eigen::Matrix3d::inverse()` With Closed-Form 3×3 Cramer Solve in Newton
- **Files:** `rtrayintersection.cpp` (`intersect_newton_solver`)
- **Problem:** Every Newton iteration for `TRI6`, `QUAD8`, `QUAD9` builds an `Eigen::Matrix3d`,
  calls `determinant()`, and computes full `M.inverse() * (-resid)`.
- **Change:**
  ```cpp
  const Vec3 c1_x_c2 = col1.cross(col2);
  const double det = col0.dot(c1_x_c2);
  if (std::abs(det) < eps_sub_det) break;
  const double inv_det = 1.0 / det;
  const double dt   = rhs.dot(c1_x_c2) * inv_det;
  const double dxi  = rhs.dot(col2.cross(col0)) * inv_det;
  const double deta = rhs.dot(col0.cross(col1)) * inv_det;
  ```
- **Measured gain:** **1.25×–1.42×** faster curved-element Newton solves (`TRI6`/`QUAD8`/`QUAD9`).

---

### Phase B — High-Impact BVH & Traversal Optimisations (~1.8×–2.0× on 100k Elements)

#### Step B1 (Opt 3) — Remove Relative AABB Inflation on Planar `TRI3` and `QUAD4`
- **Files:** `rtbvh.cpp` (`build_single_BLAS`)
- **Problem:** Every element AABB is expanded by `+10%` of its max extent (`+73%` box volume),
  causing heavy sibling overlap on dense grids. That margin is only needed for curved quadratic
  elements (`TRI6`/`QUAD8`/`QUAD9`) that can bulge outside their nodal convex hull.
- **Change:** Use `relative_buffer = 0.0` (retaining `minimum_buffer = 1e-9` for axis-aligned
  degenerate planes) for `TRI3` and `QUAD4`; keep `0.1` for `TRI6`, `QUAD8`, `QUAD9`.
- **Measured Zig gain:** **1.13×–1.16×** across all planar workloads (`B1`, `B2`, `G1`, `G2`, `B3`)
  from a ~5-line change.

#### Step B2 (Opt 1) — Push-Time AABB Culling, Direct Near-Child Descent & `neg_orig_inv_dir` Slab Test
- **Files:** `rtrayintersection.cpp` (`intersect_AABB`, `intersect_BLAS`, `intersect_TLAS`)
- **Problem:** Current traversal tests both children with `intersect_AABB`, discards the hit
  booleans, pushes both children (including misses), and re-tests `intersect_AABB` upon popping.
- **Change:**
  - Precompute `RaySlabData` once per ray:
    - Clamp `|dir[i]| < 1e-150` to `±1e-150` before `inv_dir[i] = 1.0 / d` so
      `neg_orig_inv_dir[i] = -orig[i] * inv_dir[i]` is always finite (**critical:** avoids
      `0.0 * Inf = NaN` when a ray is axis-aligned!).
    - Store `t_lo = std::max(ray.t_min, 0.0)` and `t_hi = ray.t_max`.
  - Slab test simplifies to:
    ```cpp
    double t_min = slab.t_lo;
    double t_max = std::min(slab.t_hi, t_max_limit);
    for (int i = 0; i < 3; ++i) {
        double t0 = box.min[i] * slab.inv_dir[i] + slab.neg_orig_inv_dir[i];
        double t1 = box.max[i] * slab.inv_dir[i] + slab.neg_orig_inv_dir[i];
        t_min = std::max(t_min, std::min(t0, t1));
        t_max = std::min(t_max, std::max(t0, t1));
    }
    t_near_out = t_min;
    return t_min <= t_max;
    ```
  - Test root AABB once before the loop. At internal nodes, test both children once:
    - If both hit, push only the **farther** child `{uint32_t node_idx; double t_near;}` onto
      a fixed stack and descend directly into the **nearer** child (`node_idx = near; continue;`).
    - If only one hits, descend directly with zero stack traffic.
    - On pop, skip entries with `entry.t_near > best_t` with zero AABB re-test.
- **Measured Zig gain:** **1.14×–1.18×** on 100k `tri3`/`quad4`, **1.06×–1.08×** on 100k
  curved elements, **1.17×–1.21×** on `B1`.

#### Step B3 (Opt 4) — Template-Specialise `intersect_BLAS<N>` per Element Type
- **Files:** `rtrayintersection.cpp`, `rtbvh.h`
- **Problem:** Indirect function pointers (`intersection_function_ptr`,
  `overwrite_intersection_function_ptr`) and per-element runtime switches block inlining and
  keep curved-element `proj_basis` live on planar meshes.
- **Change:** Dispatch once at `intersect_BLAS` entry via `switch (blas.nodes_per_element)` into
  `template<int N> void intersect_BLAS_elem(...)` using `if constexpr (N >= 6)` for
  `proj_basis` and compile-time `constexpr size_t coords_per_elem = N * 3;`.
- **Measured Zig gain:** **1.15×–1.20×** on planar (`B1`, `B2`, `G1`, `G2`, `B3`) and
  **1.07×–1.09×** on curved elements (`G3`–`G5`, `B4`).

#### Step B4 (Opt 6) — Defer `overwrite_intersection` & `point_intersection` Until Post-Traversal
- **Files:** `rtrayintersection.cpp`
- **Problem:** Computing `point_intersection`, shape weights, Jacobians, and 4×4/6×6 texture
  kernels inside the BVH leaf loop wastes work on occluded hits and increases register pressure
  inside traversal.
- **Change:** Track only a lightweight `ClosestHit { double t; Vec3 interp; Vec3 geom_norm; const BLAS* blas; size_t elem_idx; }` during traversal; populate `HitRecord` and call
  `overwrite_intersection` **once** after `intersect_TLAS` returns.
- **Measured Zig gain:** **1.09×** on 100k `tri3`, **1.04×** on 100k `quad4` (even on a
  single-layer plate due to reduced register pressure; even larger on occluded/textured scenes).

---

### Phase C — Newton Solver, Ray Loop & Math Polish

#### Step C1 (Opt 7) — Fuse Surface + Jacobian Evaluation & Use Squared Residual in Newton
- **Files:** `rtshapefunctions.h`, `rtrayintersection.cpp`
- **Change:** Compute `N_i`, `dN_i/dxi`, `dN_i/deta` in one call and accumulate `surf_pt`,
  `d_xi`, `d_eta` in a single `0..N` pass over element nodes. Precompute
  `const double res_tol_sq = res_tol * res_tol;` and check `resid.squaredNorm() < res_tol_sq`
  to eliminate per-iteration `std::sqrt`.
- **Measured Zig gain:** **1.04×–1.08×** on all curved-element workloads (`QUAD8` `+7–8%`,
  `QUAD9` `+5–6%`, `TRI6` `+2–4%`, diffuse `QUAD8` `+6%`).

#### Step C2 (Opt 8) — Skip Redundant `stableNormalized()` in `build_ray_projection_basis`
- **Files:** `rtrayintersection.cpp`
- **Change:** All primary and scattered rays are already unit length (`assert(abs(|d|^2 - 1) < 1e-5)`).
  Use `ez = ray.direction` directly and normalise the 2-component cross product
  `(|ez.x| < 0.9 ? (0, ez.z, -ez.y) : (-ez.z, 0, ez.x))` with a single `1.0 / std::sqrt(...)`.
- **Measured Zig gain:** **1.04×–1.09×** on `B4`–`B7` curved-element cubes.

#### Step C3 (Opt 9) — In-Place Ray Loop, Primary `UNLIT` Fast Path & Uninitialised `interior_list`
- **Files:** `rtrender.cpp`, `rtmaterials.h`, `rtmaterials.cpp`
- **Change:**
  - Do not zero-initialise `RayState::interior_list` (always guarded by `interior_count == 0`).
  - Keep `current_state` in a local variable in `return_ray_color_stack` instead of pushing and
    immediately popping every primary ray through `ray_stack`.
  - Mutate `current_state` **in-place** for `shade_diffuse`, `shade_specular`, and Schmidt
    false-hit toggles; only push onto `ray_stack` on dual-ray refractive splits.
  - Fast-path `depth == 0 && hit.material == UNLIT` before computing `adaptive_offset`.
- **Measured Zig gain:** **1.10×–1.16×** on `B1`/`B2`, **1.04×–1.07×** on `B3`/`G1`/`G2`.

#### Step C4 (Opt 11) — Fast Normal-Range `stableNormalized` & `countr_zero` in Sobol'
- **Files:** `rtray.h` / `rtmaterials.cpp`, `rtsobolsampler.h`
- **Change:**
  - In `stableNormalized(v)`: check `len_sq = v.squaredNorm()`; if `len_sq > 1e-100 && len_sq < 1e100`,
    return `v * (1.0 / std::sqrt(len_sq))` directly; otherwise fall back to `abs_max` scaling.
  - In `sobol::sample`: replace bit-by-bit loop with `while (idx != 0) { unsigned b = std::countr_zero(idx); result ^= matrix[base + b]; idx &= idx - 1; }`.
- **Measured Zig gain:** **1.07×–1.08×** on high-SPP `B1`/`B2`, **1.01×–1.03×** across all other cases.

---

## 4. What NOT to Do (Verified Dead Ends)

1. **Do NOT manually force nested `std::fma` inside `dot()`:** Measured **0.91×–0.93× regression**
   on `TRI6`/`QUAD9` (`Opt 12`, reverted) because nested FMA serialises a 3-step dependency chain
   (~12 cycles) while the compiler already contracts beneficial FMAs.
2. **Do NOT 8-way template the outer pixel loop** on `(is_thin_lens, use_adaptive, grayscale)`:
   Measured **0.94×–1.02×** (`Opt 10.2`, reverted) — frame-constant flags have ~100% branch
   prediction, and 8 loop copies bloat instruction cache without unlocking inlining.
3. **Do NOT rely on `-march=native`:** Previously tested in C++ Feebee with negligible effect.

---

## 5. Known Reference Bugs (Keep Separate From Perf Commits)

Four reference bugs were logged in `/home/lloydf/feebee-ray-tracer/logs/bugs_cpp.md`:
1. `rtsobolsampler.h:151` — `bounce_decision` uses `SOBOL_BOUNCE_OFF_SCATTER` (`+1`) instead of `SOBOL_BOUNCE_OFF_DECISION` (`+0`).
2. `rtrayintersection.cpp:947` — `intersect_bvh_quad9` adds `+ 1.0` to `eta_values`.
3. `rtrayintersection.cpp:251` — `intersect_bvh_quad4` uses `edges_left` instead of `edges_bottom` for `du`.
4. `rtmaterials.h:493, 533` — function-local `static` variables cache `scene_ri` and `rr_min_depth_dielectric` across renders in the same process.

Do not silently fix these inside performance commits if validating pixel-for-pixel against
existing C++ gold outputs — fix them in a dedicated correctness PR with explicit approval.
