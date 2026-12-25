# TinyBVH vs Native Zig `tinycurvebvh` — Architecture & Performance Report

## 1. Per-Mesh BVH Architecture

To support per-mesh BVH selection while keeping a clean migration seam for Luca's `MeshInput`, BVH configuration was moved from `RenderConfig` onto `MeshDescriptor` (`bvh: MeshBvh = .auto`):

- **Defaults (`.auto`):**
  - Linear elements (`tri3`, `quad4`) → `.tinycurve` (no Bezier overhead).
  - Higher-order curved elements (`tri6`, `quad8`, `quad9`) → `.tinycurve_bezier` with `subdivs = 1`.
- **Validation:** `.tinycurve_bezier` on linear elements is rejected upstream in `validateSceneAndConfig` (`error.InvalidBvhForElementType`), and `.tinybvh` on non-`tri3` elements is rejected with `error.TinyBvhOnlySupportsTri3`.
- **Runtime:** Added [accel.zig](file:///home/lloydf/feebee-ray-tracer/src/feebee/zig/accel.zig) providing a unified `Tlas` over a tagged-union `Blas` (`classic`, `tinycurve`, `tinybvh`), allowing heterogeneous per-mesh BVH backends in the same scene with zero hot-path overhead inside concrete BLAS kernels.

---

## 2. Benchmark Progression (`geom_1e5`, `f64`, ReleaseFast)

**Workload:** `geom_1e5` (100,352 elements), 1 thread, 512×320, 4 spp, median of 3 runs (1 warmup), `f64`, SIMD enabled.
Note: `tinybvh(c)` runs `TBVH_LAYOUT_BVH4_CPU_DOUBLE` (`f64` AVX2+FMA), so `tri3` comparisons are apples-to-apples `f64` vs `f64`.

| Variant | Nodes | BVH Build | Render | Total | Throughput | `mean_px` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3` `tinycurve` (baseline) | 19,797 | 146.99 ms | 0.2153 s | 0.3668 s | 3.04 M/s | 0.500000 |
| `tri3` `tinycurve` (flat `Tri4Leaf` + FMA + shrunk node) | 19,797 | 53.34 ms | 0.0768 s | 0.1301 s | 8.53 M/s | 0.500000 |
| `tri3` `tinycurve` (`max_leaf=2`, branchless MT) | 20,821 | 61.79 ms | 0.0892 s | 0.1490 s | 7.35 M/s | 0.500000 |
| `tri3` `tinycurve` (SAH collapse from `max_leaf=1`) | 19,797 | 76.03 ms | 0.0772 s | 0.1532 s | 8.49 M/s | 0.500000 |
| **`tri3` `tinycurve` (final: flat + zero-scatter + `max_leaf=4`)** | **19,797** | **49.71 ms** | **0.0775 s** | **0.1252 s** | **8.46 M/s** | **0.500000** |
| `tri3` `tinybvh(c)` (`BVH4_CPU_DOUBLE`) | 44,356 | 39.97 ms | 0.0594 s | 0.0990 s | 11.03 M/s | 0.500000 |
| `tri6` `auto` (`tinycurve_bezier`, `subdivs=1`, `max_leaf=4`) | 19,797 | 76.59 ms | 0.2688 s | 0.3461 s | 2.44 M/s | 0.500000 |
| **`tri6` `auto` (`tinycurve_bezier`, `subdivs=1`, `max_leaf=2`)** | **20,821** | **82.45 ms** | **0.2020 s** | **0.2855 s** | **3.24 M/s** | **0.500000** |

### Net Improvements
- **`tri3` `tinycurve` render:** 0.2153 s → **0.0775 s** (**2.78× faster**, 3.04 → 8.46 M/s).
- **`tri3` `tinycurve` BVH build:** 146.99 ms → **49.71 ms** (**2.96× faster**).
- **`tri6` `auto` render:** 0.2688 s → **0.2020 s** (**1.33× faster**, 2.44 → 3.24 M/s).
- **Gap to `tinybvh(c)` on `tri3`:** narrowed from **2.32×** down to **1.29×** on render (and **1.24×** on build).

---

## 3. What Worked vs. What Didn't

### High-Impact Wins
1. **Single flat interleaved `Bvh4Node` + `Tri4Leaf` buffer (`tri3`):** Two-pass prefix-sum block count and single 32-byte aligned allocation (`bvh4_flat`), eliminating two separate heap indirections (`leaf_ranges` → `leaf_tri3_packs`) per leaf and running 4-wide `@Vector(4, F)` Möller-Trumbore inline with ray vectors live in SIMD registers.
2. **Shrinking hot `Bvh4Node` (all element types):** Moved `bin_child: [4]u32` (used only by `refit()`) to a cold parallel slice (`bvh4_bin_children`), reducing `Bvh4Node` from 256 bytes to 224 bytes.
3. **`@mulAdd(Vec4F, ...)` FMA + dropping `invalid_child` checks (all element types):** Used hardware FMA for all 6 slab tests and Möller-Trumbore cross/dot products, and relied on `(+inf, -inf)` bounds for empty lanes to remove per-lane `invalid_child` checks.
4. **Direct leaf encoding (all non-`tri3` element types):** Packed `leaf_bit | (elem_count << 28) | first_elem` directly into `node4.child[lane]` for leaves with `<= 7` elements, eliminating `leaf_ranges` lookups for `quad4`, `tri6`, `quad8`, and `quad9`.
5. **Zero-scatter `tri3` build:** `buildFlatTri3Buffer` reads directly from `mesh.coordinates` via `elem_indices` and stores original element indices in `Tri4Leaf.elem_idx`, avoiding `leaf_coords`/`elem_order` allocation and replacing 100k-element scatter copies with contiguous `dupe` of normals/attributes.
6. **Element-aware `max_leaf_elems`:** Using `max_leaf_elems = 2` for curved elements (`tri6`, `quad8`, `quad9`) cut wasted scalar Newton-Raphson solves by ~33%, while keeping `max_leaf_elems = 4` for linear `tri3`/`quad4` keeps 4-wide SIMD lanes full.

### What Didn't Help `tri3`
- **SAH-guided collapse from `max_leaf_elems = 1` on `tri3`:** The bottom-up SAH merge collapsed almost every `<= 4`-tri subtree back into the same 19,797-node tree (0.0772 s vs 0.0775 s) while adding +26 ms to build time (49.7 → 76.0 ms). Reverted `tri3` to `max_leaf_elems = 4`.

---

## 4. Why TinyBVH's C API Custom Geometry Isn't Suitable for Higher-Order Elements

TinyBVH's C API ([tiny_bvh_c.h](file:///home/lloydf/feebee-ray-tracer/vendor/tinybvh/tiny_bvh_c.h#L434-L453)) provides `tbvh_build_custom`, `tbvh_build_aabbs`, and `tbvh_set_custom_geometry`, but has three constraints that conflict with Feebee's requirements:

1. **`f32` only:** No `double` (`f64`) custom-geometry API exists in `tiny_bvh_c.h`.
2. **Binary `TBVH_LAYOUT_BVH` only:** Custom geometry cannot use `BVH4_CPU` / `BVH4_CPU_DOUBLE` 4-wide WiVe traversal.
3. **Indirect C callback per primitive:** Invokes a `tbvh_intersect_fn` function pointer per leaf element, preventing inlining and complicating `RayProjectionBasis` reuse.

**Conclusion:** Native Zig `tinycurvebvh` is the right default for both linear and curved elements (with `.tinybvh` available per-mesh for `tri3` when maximum triangle-only throughput is needed). The remaining ~1.29× `tri3` gap vs `tinybvh(c)` is primarily LLVM `@Vector(4, f64)` codegen vs hand-tuned AVX2 intrinsics in `tiny_bvh_x86_double.h`.

---

## 5. Exact BVH4 Parity & Cache-Line Alignment Follow-Up (`tri3`)

To confirm whether tree-construction differences explained the remaining gap vs `tinybvh(c)`, `tinycurvebvh` was updated to match TinyBVH's `BVH4_CPU_DOUBLE` pipeline on `tri3`:

1. **Exact binary SAH build:** Removed `aabb_min_buffer` padding on `tri3`, switched `tri3` centroids to AABB center `(bmin + bmax) * 0.5`, binned over `node.bounding_box` with half-area SAH cost + `forcedSplitNode`, split to `max_leaf_elems = 1`, and skipped `optimizeBinaryTree` on `tri3`.
2. **Bottom-up 4-slot DP collapse:** Replaced greedy largest-area expansion in `collapseToBvh4` with TinyBVH's bottom-up dynamic programming (`cost`, `dist`, `l_quads`, `decodeWalkBvh4`).
3. **DFS subtree-contiguous flat layout + 64-byte alignment:** Updated `buildFlatTri3Buffer` to emit `Bvh4Node` + `Tri4Leaf` blocks in 2-sweep DFS subtree-contiguous order (`BlockLayout`), padded `Bvh4Node` to 256 B with 64-byte `bvh4_flat` blocks and 64-byte aligned traversal stacks, and dropped the redundant `@abs(det) > eps4` check in `traverseBvh4OctantTri3`.

### Verification & Benchmark (`tri3`, `geom_1e5`, 100,352 tris, 1T, 512×320, 4 spp, `f64`, ReleaseFast, median of 5 runs)

- **Exact tree parity:** Verified by unit test (`tinycurvebvh matches tinybvh C node count on tri3 grid` in [test_unit.zig](file:///home/lloydf/feebee-ray-tracer/src/test_unit.zig)): both produce **11,605** interior BVH4 nodes (**44,356** total MBVH4 nodes including leaves) on `geom_1e5`.

| Backend | Interior Nodes | Total MBVH4 Nodes | BVH Build | Render | Total | Throughput | `mean_px` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tinycurve` (exact DP + 64B aligned) | 11,605 | 44,356 | 59.34 ms | 0.0788 s | 0.1393 s | 8.32 M/s | 0.500000 |
| `tinybvh(c)` (`BVH4_CPU_DOUBLE`) | 11,605 | 44,356 | 41.18 ms | 0.0615 s | 0.1037 s | 10.66 M/s | 0.500000 |

- **Result:** With the **exact same BVH**, the render gap sits at **1.28×** (`0.0788 s` vs `0.0615 s`), confirming that tree topology is no longer a factor and the remaining difference is strictly portable Zig `@Vector(4, f64)` codegen vs hand-written AVX2 intrinsics in `tiny_bvh_x86_double.h`.
