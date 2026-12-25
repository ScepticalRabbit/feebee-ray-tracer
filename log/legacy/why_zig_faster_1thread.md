# Why Single-Threaded Scalar Zig Feebee Outperforms C++ `pyvale.feebee`

## 1. Summary

At the end of Stage 1 (feature and correctness parity, `f64`, single-threaded, scalar-only Lagomath kernels with no explicit SIMD), Zig Feebee (`-Doptimize=ReleaseFast -Dcpu=native`) runs **1.25× to 3.15× faster** than C++ `pyvale.feebee` (`g++ 13.3.0 -O3 -DNDEBUG -fopenmp`, Eigen `3.4.0`, fixed-capacity allocation-free build) across every tested element type, and within **1.21×** of single-threaded Blender Cycles CPU (`f32` + Intel Embree AVX2) on the shared `TRI3` plate benchmark.

| Workload (`f64`, 1 Thread) | C++ Median (s) | Zig Total (s) | C++ M rays/s | Zig M rays/s | Zig Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tri3_plate_256_16spp_1f` (400 `TRI3`, Unlit, Flat) | 0.2279 | 0.1709 | 4.60 | 6.14 | **1.33×** |
| `tri3_plate_256_16spp_11f` (11 frames) | 2.4825 | 1.7789 | 4.65 | 6.48 | **1.40×** |
| `tri3_plate_512_16spp_1f` (512×512 @ 16 spp) | 0.8613 | 0.6188 | 4.87 | 6.78 | **1.39×** |
| `quad4_cube_256_4spp` (24 `QUAD4`, Unlit, Blended) | 0.1981 | 0.0628 | 1.32 | 4.17 | **3.15×** |
| `tri6_cube_256_4spp` (24 `TRI6` Newton, Blended) | 0.2514 | 0.1765 | 1.04 | 1.49 | **1.42×** |
| `quad8_cube_256_4spp` (24 `QUAD8` Newton, Blended) | 0.3009 | 0.2406 | 0.87 | 1.09 | **1.25×** |
| `quad9_cube_256_4spp` (24 `QUAD9` Newton, Blended) | 0.3087 | 0.2407 | 0.85 | 1.09 | **1.28×** |
| `quad8_cube_diffuse_256_8spp` (Diffuse `QUAD8`, 8 spp) | 1.0725 | 0.8457 | 0.49 | 0.62 | **1.27×** |

Reference (1 thread, 1 frame, `256×256 @ 16 spp`): Blender Cycles CPU = `0.1417 s` (`7.40 M rays/s`) vs Zig Feebee = `0.1709 s` (`6.14 M rays/s`, 1.21× slower) vs C++ Feebee = `0.2279 s` (`4.60 M rays/s`, 1.61× slower).

*(Hardware: AMD Ryzen 7 8845HS, Linux `7.0.0-44-generic`, Zig `0.17.1`, `pyvale` commit `5ffec2cb`.)*

---

## 2. Four Concrete Reasons Zig Is Faster

### 2.1 Flat Contiguous BVH Leaf Storage vs Per-Node `std::vector` Pointer-Chasing
- **C++ (`rtbvh.h`):** Every `BLAS_Node` owns three separate `std::vector<double>` heap allocations (`node_coords`, `node_normals`, `face_color`). This inflates `BLAS_Node` size and scatters leaf data across separate heap blocks, hurting L1/L2 cache locality during traversal.
- **Zig (`src/feebee/zig/bvh.zig`):** `BlasNode` is a compact value struct storing an integer `leaf_elem_offset`. All leaf coordinates, normals, and attributes are packed into three contiguous flat slices owned by `Blas` (3 allocations per mesh total, zero per-node allocations).

### 2.2 Inlined Direct Dispatch & Early-Outs vs Function Pointers + Masked 4-Wide Eigen Leaves
- **C++ (`rtrayintersection.cpp`):** Every leaf invokes `intersection_function_ptr`, `overwrite_intersection_function_ptr`, and `ray_material_ptr` through runtime function pointers, preventing the compiler from inlining across BVH traversal → element intersection → shading → material dispatch.
- **Masked leaf overhead on `QUAD4` (3.15× Zig speedup) and `TRI3` (1.33×–1.40×):**
  - C++'s `intersect_bvh_quad4` and `intersect_bvh_tri3` broadcast the ray into 4×3 Eigen arrays, unpack AoS coordinates into 4-wide SoA arrays, and execute both quadratic root branches (`u1` and `u2`) with masks across all 4 lanes — even on flat quads (`c ≈ 0`) where `u2` does not exist, and even on leaves with fewer than 4 elements or immediate misses. They also return a 224-byte `IntersectionOutput` struct by value.
  - Zig's `intersectBlas` (`src/feebee/zig/intersect.zig`) switches directly on `element_type` and inlines `intersectTri3` / `intersectQuad4` / `intersectCurvedElem` into a single compiled function with zero indirect calls. `intersectQuad4` early-outs immediately on `disc_sq <= eps` and skips `u2` on flat quads; `intersectTri3` early-outs on `det`, `u`, `v`, and `t`.

### 2.3 Lightweight 3×3 Cramer Solve + Riley Shape Functions vs Eigen `M.inverse()` in Newton
- **C++ (`rtrayintersection.cpp`):** Each Newton-Raphson iteration for `TRI6`, `QUAD8`, and `QUAD9` builds an `Eigen::Matrix3d`, computes `M.determinant()`, and then computes the full 9-element matrix inverse `M.inverse() * (-residual)`.
- **Zig (`src/feebee/zig/intersect.zig`, `src/feebee/zig/shapefun.zig`):** `solveLinear3x3Cols` computes `col1 × col2` once and reuses it for both `det` and `delta.x`, requiring only three dot products and two additional cross products instead of a full 3×3 inverse. Combined with Riley's scalar `shapefun.zig` kernels, this yields the **1.25×–1.42× speedup** on `TRI6`, `QUAD8`, and `QUAD9`.

### 2.4 Note on Compiler Flags
- Zig was compiled with `-Doptimize=ReleaseFast -Dcpu=native`, while `pyvale`'s CMake built C++ Feebee with `-O3 -DNDEBUG -fopenmp`. Prior testing in C++ showed `-march=native` has negligible impact on C++ Feebee's runtime, confirming that the **1.25×–3.15×** Zig speedup comes predominantly from the architectural and algorithmic differences in Sections 2.1–2.3.

---

## 3. Diagnostic Case Study: The Per-Ray 128 KB `fastMemset` Pitfall

During the initial benchmark run (before hoisting `RayStack`), Zig was **4.8× slower** than C++ on `TRI3` (`1.1223 s` vs `0.2279 s`). Disassembly (`objdump -d zig-out/bin/bench-perf`) revealed:

```asm
mov    $0x1fe08,%edx            ; 130,568 bytes (128 KB)
lea    -0x21028(%rbp),%rdi
xor    %esi,%esi
call   compiler_rt.fastMemset   ; executed once per primary ray
```

`var stack = materials.RayStack{};` inside `traceRayStack` caused LLVM to zero-initialize the entire 128 KB `[256]RayState` array on every primary ray (`~137 GB` of `memset` per `256×256 @ 16 spp` frame). Hoisting `var ray_stack: materials.RayStack = undefined;` outside the pixel loop and resetting `stack.len = 0;` per ray eliminated `fastMemset` completely, producing an immediate **6.57× speedup** (`1.1223 s → 0.1709 s`).

---

## 4. Major Untapped Headroom Remaining

The current Zig implementation is still an unoptimised Stage 1 baseline:
1. **BVH child culling (`intersect.zig`):** Currently tests both child AABBs, discards the miss booleans, pushes both children onto the stack, and re-tests `intersectAABB` on pop (3× AABB tests per visited node).
2. **Deferred hit-attribute evaluation (`intersect.zig`):** `overwriteHitAttributes` (shape functions, face Jacobians, texture sampling) runs on every intermediate closer hit during BVH traversal instead of once on the final closest hit.
3. **Compact `RayState` / non-splitting fast path (`render.zig`):** Every ray currently pushes/pops a ~520-byte `RayState` carrying a 10-entry dielectric `InteriorEntry` array even for unlit/diffuse/specular scenes.
4. **Explicit SIMD (`@Vector(4, F)`):** 4-wide leaf intersection and dual-AABB child testing.
5. **Multi-threading:** Parallel tile/scanline rendering across all 8 physical cores (16 threads).
