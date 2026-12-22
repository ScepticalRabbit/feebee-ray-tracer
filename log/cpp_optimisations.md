# Optimisation Suggestions for C++ Feebee (`~/pyvale/src/pyvale/feebee/cpp/`)

These concrete single-thread optimisations are derived from comparing C++ Feebee against the Stage 1 scalar Zig port (which runs **1.25×–3.15× faster** single-threaded on `f64` with zero SIMD) and profiling the shared BVH/intersection/shading hot paths.

---

## 1. Flatten Per-Node `BLAS_Node` Storage Into Contiguous `BLAS` Arrays

- **Where:** `rtbvh.h` (`BLAS_Node`, `BLAS`), `rtbvh.cpp` (`copy_data_to_BLAS_node_*`), `rtrayintersection.cpp` (`intersect_BLAS`)
- **Current issue:** Every `BLAS_Node` owns three separate `std::vector<double>` heap allocations (`node_coords`, `node_normals`, `face_color`), inflating node size and scattering leaf geometry across the heap.
- **Change:** Store three flat contiguous `std::vector<double>` buffers on `BLAS` (`leaf_coords`, `leaf_normals`, `leaf_attrs`) and store only `uint32_t leaf_elem_offset` and `uint32_t element_count` on `BLAS_Node`.
- **Expected impact:** Compact BVH nodes (~64 bytes), far fewer cache misses during traversal, and 3 allocations per mesh instead of `3 × num_nodes`.

---

## 2. Eliminate Missed-Child Pushes & Triple AABB Tests in BVH Traversal

- **Where:** `rtrayintersection.cpp` (`intersect_BLAS` lines 1225–1250, `intersect_TLAS` lines 1300–1325)
- **Current issue:** For every internal node, both children are tested with `intersect_AABB`, the boolean hit results are discarded, **both** children (including misses) are pushed onto the stack, and `intersect_AABB` is called a **third time** upon popping each child.
- **Change:**
  - Keep the boolean return values `hit_left` and `hit_right` from `intersect_AABB`.
  - Cull children where `!hit` or `t_near > intersection_record.t` **before** pushing onto the stack.
  - Store `(node_idx, t_near)` on the traversal stack so popped nodes only compare `t_near > intersection_record.t` instead of re-running `intersect_AABB`.
- **Expected impact:** Cuts AABB slab tests by ~2–3× and removes wasted stack pushes/pops on missed subtrees.

---

## 3. Defer Hit-Attribute & Shading Evaluation Until After BVH Traversal

- **Where:** `rtrayintersection.cpp` (`intersect_BLAS` line 1213), `rtrayintersection.h` (`overwrite_intersection_*`)
- **Current issue:** `overwrite_intersection_function_ptr` (shape functions, face Jacobians, nodal normal blending, and 4×4 / 6×6 texture kernel sampling) runs on **every intermediate closer hit** during BVH traversal, even when a later leaf is closer and overwrites the hit.
- **Change:** During traversal, store only `(t, elem_interp_coords, geometric_normal, hit_blas_idx, hit_elem_idx)` in `HitRecord`. Run `overwrite_intersection_*` **once** after `intersect_TLAS` finishes on the single winning hit.
- **Expected impact:** Eliminates wasted Jacobian and texture-filter evaluations on occluded geometry (especially valuable in dense meshes and B-spline/Lanczos/quintic textured scenes).

---

## 4. Replace Indirect Function Pointers With Direct Dispatch / Templates

- **Where:** `rtbvh.h`, `rtrayintersection.cpp` (`intersect_BLAS`), `rtrender.cpp` (`return_ray_color_stack`)
- **Current issue:** `intersection_function_ptr`, `overwrite_intersection_function_ptr`, and `ray_material_ptr` are invoked through function pointers on every leaf/hit, blocking inlining across the BVH → element → shading boundary.
- **Change:** Switch on `ElementNodeCount` at the `intersect_BLAS` entry point (or template `intersect_BLAS<ElementNodeCount>`) so leaf intersection inlines directly into the traversal loop.

---

## 5. Early-Out Scalar `QUAD4` Path & Remove `IntersectionOutput` Marshalling

- **Where:** `rtrayintersection.cpp` (`intersect_bvh_tri3`, `intersect_bvh_quad4`)
- **Current issue:**
  - Both kernels copy the ray into 4×3 Eigen matrices, unpack AoS coords into 4-wide SoA arrays, and return a 224-byte `IntersectionOutput` by value even when a leaf has 1–3 elements or misses immediately.
  - On `QUAD4`, both quadratic root branches (`u1` and `u2`) are evaluated with masks across all 4 lanes — even on flat quads (`|c| < eps`) where `u2` does not exist. Zig's scalar early-out `intersectQuad4` was **3.15× faster** than C++ on `HEX8` cubes.
- **Change:** Evaluate elements directly against `closest_t` inside the leaf loop with early-outs on `disc <= eps`, `u1` bounds, and `|c| < eps` (skipping `u2` on flat quads), writing only winning hits.

---

## 6. Replace `Eigen::Matrix3d::inverse()` With Closed-Form 3×3 Cramer Solve in Newton

- **Where:** `rtrayintersection.cpp` (`intersect_newton_solver` lines 864–871)
- **Current issue:** Every Newton iteration for `TRI6`, `QUAD8`, and `QUAD9` constructs an `Eigen::Matrix3d`, calls `M.determinant()`, and then computes the full 9-element `M.inverse() * (-residual)`.
- **Change:** Compute `c1_x_c2 = col1.cross(col2)` once, reuse it for `det = col0.dot(c1_x_c2)` and `delta.x = rhs.dot(c1_x_c2) / det`, and compute only `rhs.dot(col2.cross(col0)) / det` and `rhs.dot(col0.cross(col1)) / det`.
- **Expected impact:** ~25–40% faster curved-element Newton solves (`TRI6`, `QUAD8`, `QUAD9`), matching the 1.25×–1.42× speedup measured in Zig.

---

## 7. Compact `RayState` / Iterative Fast Path for Non-Splitting Rays

- **Where:** `rtmaterials.h` (`RayState`), `rtrender.cpp` (`return_ray_color_stack`)
- **Current issue:** Every primary ray pushes and pops a ~496-byte `RayState` (containing `std::array<InteriorEntry, 10>`) through `std::vector<RayState>`, even for `UNLIT`, `DIFFUSE`, `SPECULAR`, and background-miss rays that never split or enter dielectrics.
- **Change:**
  - Keep the current ray state in a local variable and update it in-place for single-child bounces (`DIFFUSE`, `SPECULAR`, TIR, or RR-selected `REFRACTIVE`), only pushing to the stack when a dielectric actually spawns **both** reflected and refracted rays (`depth < min_refractive_depth`).
  - Optionally specialise a lean `RayState` without `interior_list` when the scene has no `REFRACTIVE` `SOLID` meshes.
- **Expected impact:** Eliminates per-ray stack copy traffic and shrinks hot working set per thread.

---

## 8. Fix Reference Bugs Discovered During Porting (See `logs/bugs_cpp.md`)

While touching these files, also address the 4 correctness bugs logged in `logs/bugs_cpp.md`:
1. `rtsobolsampler.h:151` — `bounce_decision` uses `SOBOL_BOUNCE_OFF_SCATTER` (`+1`) instead of `SOBOL_BOUNCE_OFF_DECISION` (`+0`).
2. `rtrayintersection.cpp:947` — `intersect_bvh_quad9` adds `+ 1.0` to `eta_values`.
3. `rtrayintersection.cpp:251` — `intersect_bvh_quad4` uses `edges_left` instead of `edges_bottom` for `du`.
4. `rtmaterials.h:493, 533` — function-local `static` variables cache `scene_ri` and `rr_min_depth_dielectric` across renders in the same process.

---

## 9. How Zig Beat Single-Threaded Blender Cycles (`5.1.2`) — And How to Port Those Wins to C++

After adding three focused BVH optimisations (**Opt 1**, **Opt 2**, **Opt 3**) on top of our scalar `f64` Zig baseline (with **zero SIMD / `@Vector`**), Zig Feebee now outperforms single-threaded **Blender 5.1.2 Cycles CPU (`f32` + Intel Embree 4/8-wide SIMD)** on the 400-element `TRI3` plates and sits within `1.26×–1.49×` on 100,000-element meshes:

| Workload | Elems | Zig `f64` Scalar | Blender `f32` Embree (1T) | Zig vs Blender |
| :--- | ---: | ---: | ---: | :--- |
| **B1** `tri3_plate_256_16spp` (total) | 400 | **0.1166 s** (`8.99 M/s`, `111 ns/ray`) | 0.1405 s (`7.46 M/s`, `134 ns/ray`) | **1.20× faster** |
| **B2** `tri3_plate_512_16spp` (total) | 400 | **0.4819 s** (`8.70 M/s`, `115 ns/ray`) | 0.5471 s (`7.67 M/s`, `130 ns/ray`) | **1.14× faster** |
| **G1** `tri3_geom_1e5` (render) | 100,352 | 0.2035 s (`3.22 M/s`, `310 ns/ray`) | **0.1396 s** (`4.69 M/s`, `213 ns/ray`) | 1.46× slower |
| **G1** `tri3_geom_1e5` (total) | 100,352 | 0.2338 s (BVH `29.9 ms`) | **0.1723 s** (BVH `~32.7 ms`) | 1.36× slower |
| **G2** `quad4_geom_1e5` (render) | 99,856 | 0.2195 s (`2.99 M/s`, `335 ns/ray`) | **0.1469 s** (`4.46 M/s`, `224 ns/ray`) | 1.49× slower |
| **G2** `quad4_geom_1e5` (total) | 99,856 | 0.2547 s (BVH `34.9 ms`) | **0.2021 s** (BVH `~55.2 ms`) | 1.26× slower |

### Why This Beats Blender on 400-Element Plates (and What Still Separates 100k Elements)

- **Low-poly (400 tris):** The BVH fits completely in L1/L2 cache (~40 KB). Blender Cycles X pays a fixed ~20–30 ns/ray wavefront/SVM framework tax per ray (path-state queues, SVM shader bytecode VM for `Emission`, RGBA float32 render-pass accumulation). A lean, fused single-function ray tracer avoids all of that overhead, so `111 ns/ray` beats Cycles' `131 ns/ray` even in `f64` scalar.
- **High-poly (100k tris):** Embree's `f32` 4/8-wide SIMD BVH adds only `+82 ns/ray` going from 400 → 100k tris, whereas a scalar `f64` binary BVH adds `+199 ns/ray`. Even so, the three BVH optimisations below cut Zig's 100k-element render time by **1.40×–1.47×** (`0.2992 s → 0.2035 s` on `tri3`, `0.3072 s → 0.2195 s` on `quad4`).

### Concrete C++ Recipes for the 3 BVH Wins

All three optimisations are pure standard C++ (no SIMD intrinsics, no `-march=native` required) and can be ported directly into `~/pyvale/src/pyvale/feebee/cpp/`:

1. **Opt 1 — Push-Time AABB Culling, Direct Near-Child Descent, and `neg_orig_inv_dir` Slab Test (`rtrayintersection.cpp`):**
   - Precompute once per ray:
     ```cpp
     struct RaySlabData {
         double inv_dir[3];
         double neg_orig_inv_dir[3];
         double t_lo;
         double t_hi;
     };
     ```
     Clamp `|dir[i]| < 1e-150` to `±1e-150` before taking `1.0 / dir[i]` so `neg_orig_inv_dir[i] = -orig[i] * inv_dir[i]` is always finite and never produces `0 * Inf = NaN`.
   - Simplify `intersect_AABB` to:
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
   - Test the root AABB once before the loop. At internal nodes, test both children once: if both hit, push only the **farther** child `{uint32_t node_idx; double t_near;}` onto a fixed stack and immediately descend into the **nearer** child (`node_idx = near_idx; continue;`) with zero stack push/pop. When popping, skip any entry with `entry.t_near > hit.t` without re-testing its AABB.
   - *Measured Zig gain:* **1.18×** on 100k `tri3`, **1.14×** on 100k `quad4`, **1.17×–1.21×** on B1.

2. **Opt 2 — Pack `BLAS_Node` and `TLAS_Node` to a Single 64-Byte Cache Line (`rtbvh.h`):**
   - After flattening leaf geometry onto `BLAS` (Section 1 above), define:
     ```cpp
     struct alignas(64) BlasNode {
         double corner_min[3];       // 24 B
         double corner_max[3];       // 24 B
         uint32_t first_child_or_elem; // 4 B (left child if count == 0, else leaf offset)
         uint32_t element_count;     // 4 B (0 => internal, >0 => leaf)
         // 8 B implicit tail padding -> sizeof(BlasNode) == 64
     };
     static_assert(sizeof(BlasNode) == 64);
     ```
   - Validate once upstream (`element_count <= UINT32_MAX / 2`) and widen `size_t elem_idx = static_cast<size_t>(node.first_child_or_elem) + ll;` before multiplying by element stride.
   - *Measured Zig gain:* **1.07×–1.08×** incremental render speedup and **1.07×–1.15×** faster BVH build on 100k elements (eliminates split cache-line loads).

3. **Opt 3 — Remove Relative AABB Inflation on Planar `TRI3` and `QUAD4` Elements (`rtbvh.cpp`):**
   - In `build_single_BLAS`, C++ Feebee currently expands **every** element AABB by `10%` of its max extent (`+73%` box volume), which is only needed for curved quadratic elements (`TRI6`, `QUAD8`, `QUAD9`) that can bulge outside their nodal convex hull.
   - Change the expansion call to use `relative_buffer = 0.0` (keeping only `minimum_buffer = 1e-9` for axis-aligned degenerate planes) when `element_type` is `TRI3` or `QUAD4`, and keep `0.1` only for `TRI6`, `QUAD8`, `QUAD9`.
   - *Measured Zig gain:* **1.13×–1.16×** incremental speedup across all planar `TRI3`/`QUAD4` workloads (both 400-elem and 100k-elem plates) from a ~5-line change.
