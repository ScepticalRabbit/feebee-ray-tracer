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
