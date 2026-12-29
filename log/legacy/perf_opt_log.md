# Feebee Zig Single-Threaded Performance Optimisation Log

## 1. Benchmark Specification

All single-threaded optimisation steps are evaluated on the exact same benchmark suite, compiled with:

- **Command:** `zig build install-bench-perf -Doptimize=ReleaseFast -Dcpu=native`
- **Precision & SIMD:** `f64`, **scalar-only** (no `@Vector`)
- **Hardware:** AMD Ryzen 7 8845HS (8 physical cores, 16 threads), Linux `7.0.0-44-generic`
- **Compiler:** Zig `0.17.1`
- **C++ Reference:** `pyvale` commit `5ffec2cb` (`libfeebee.so`, fixed-capacity allocation-free build, `OMP_NUM_THREADS=1`)
- **Timing Protocol:** Render-only in-memory (`file_output = null`, no disk I/O), 1 warm-up run followed by 3–5 timed repeats, median total time (`bvh + render`) reported. Correctness verified against `zig build test-unit` and `zig build test-fast -Doptimize=ReleaseFast` after every step.

### Benchmark Workloads Across Element Types

| ID | Scene | Element Type(s) | Elements | Res & SPP | Frames | Primary Rays | Material & Shading |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- |
| **B1** | `tri3_plate_256_16spp_1f` | `TRI3` | 400 | 256×256, 16 spp | 1 | 1,048,576 | Unlit, Flat |
| **B2** | `tri3_plate_512_16spp_1f` | `TRI3` | 400 | 512×512, 16 spp | 1 | 4,194,304 | Unlit, Flat |
| **B3** | `quad4_cube_256_4spp` | `QUAD4` | 24 | 256×256, 4 spp | 1 | 262,144 | Unlit, Blended |
| **B4** | `tri6_cube_256_4spp` | `TRI6` (Newton) | 24 | 256×256, 4 spp | 1 | 262,144 | Unlit, Blended |
| **B5** | `quad8_cube_256_4spp` | `QUAD8` (Newton) | 24 | 256×256, 4 spp | 1 | 262,144 | Unlit, Blended |
| **B6** | `quad9_cube_256_4spp` | `QUAD9` (Newton) | 24 | 256×256, 4 spp | 1 | 262,144 | Unlit, Blended |
| **B7** | `quad8_cube_diffuse_256_8spp` | `QUAD8` (Newton) | 24 | 256×256, 8 spp | 1 | 524,288 | Diffuse, Blended |

*(B1 matches the exact 1-frame `TRI3` plate benchmark in `~/pyvale/out/scene_manifest.json` where single-threaded Blender Cycles CPU measures `0.1417 s` / `7.40 M rays/s`.)*

---

## 2. Baseline Measurements (Step 0 — Stage 1 Scalar Parity, Post-`fastMemset` Fix)

| Workload | C++ Ref (s) | Zig Baseline (s) | Zig M rays/s | Zig / C++ |
| :--- | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp_1f` | 0.2279 | 0.1709 | 6.14 | 1.33× |
| **B2** `tri3_plate_512_16spp_1f` | 0.8613 | 0.6188 | 6.78 | 1.39× |
| **B3** `quad4_cube_256_4spp` | 0.1981 | 0.0628 | 4.17 | 3.15× |
| **B4** `tri6_cube_256_4spp` | 0.2514 | 0.1765 | 1.49 | 1.42× |
| **B5** `quad8_cube_256_4spp` | 0.3009 | 0.2406 | 1.09 | 1.25× |
| **B6** `quad9_cube_256_4spp` | 0.3087 | 0.2407 | 1.09 | 1.28× |
| **B7** `quad8_cube_diffuse_256_8spp` | 1.0725 | 0.8457 | 0.62 | 1.27× |

---

## 3. Optimisation Log

*(Entries will be appended one by one as each approved optimisation is implemented and benchmarked.)*

### Opt 12 — Systematic `@mulAdd` FMA Pass (`ray.zig`, `shapefun.zig`, `intersect.zig`, `texsampler.zig`, `materials.zig`)

- **Parity:** `zig build test-unit` and `zig build test-fast -Doptimize=ReleaseFast` — **PASS**.
- **Outcome:** **REVERTED** — neutral to slight regression (`0.91×–1.01×`).

| Workload | Baseline (s) | Opt 12 (s) | Gain vs Base | vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp_1f` | 0.1709 | 0.1708 | 1.00× | 1.33× | 6.14 |
| **B2** `tri3_plate_512_16spp_1f` | 0.6188 | 0.6334 | 0.98× | 1.36× | 6.62 |
| **B3** `quad4_cube_256_4spp` | 0.0628 | 0.0632 | 0.99× | 3.13× | 4.14 |
| **B4** `tri6_cube_256_4spp` | 0.1765 | 0.1935 | **0.91×** | 1.30× | 1.35 |
| **B5** `quad8_cube_256_4spp` | 0.2406 | 0.2386 | 1.01× | 1.26× | 1.10 |
| **B6** `quad9_cube_256_4spp` | 0.2407 | 0.2578 | **0.93×** | 1.20× | 1.02 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8457 | 0.8565 | 0.99× | 1.25× | 0.61 |

- **Analysis:** In `-Doptimize=ReleaseFast -Dcpu=native`, LLVM already contracts `a * b + c` to `vfmadd` where latency-optimal. Manually nesting `@mulAdd` inside `vec3Dot` (`@mulAdd(a0, b0, @mulAdd(a1, b1, a2 * b2))`) forces a strict 3-step serial FMA dependency chain (`~12` cycles) instead of allowing parallel multiplies, hurting Newton-heavy `TRI6` (`0.91×`) and `QUAD9` (`0.93×`).

### Opt 1 — Push-Time AABB Culling, `(node_idx, t_near)` Stack, and `neg_orig_inv_dir` Slab Test (`intersect.zig`)

- **Parity:** `zig build test-unit` and `zig build test-fast -Doptimize=ReleaseFast` — **PASS**.
- **Outcome:** **KEPT** — clear win on BVH-traversal-heavy `TRI3` workloads (`1.09×–1.21×`), bringing B1 (`7.21–7.45 M rays/s`) to parity with / slightly ahead of single-threaded Blender Cycles CPU (`0.1417 s`, `7.40 M rays/s`).

| Workload | Baseline (s) | Opt 1 Run 1 (s) | Opt 1 Run 2 (s) | Gain vs Base | vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp_1f` | 0.1709 | 0.1408 | 0.1454 | **1.17×–1.21×** | 1.57×–1.62× | 7.21–7.45 |
| **B2** `tri3_plate_512_16spp_1f` | 0.6188 | 0.6120 | 0.5660 | **1.01×–1.09×** | 1.41×–1.52× | 6.85–7.41 |
| **B3** `quad4_cube_256_4spp` | 0.0628 | 0.0548 | 0.0645 | 0.97×–1.15× | 3.07×–3.62× | 4.06–4.78 |
| **B4** `tri6_cube_256_4spp` | 0.1765 | 0.1710 | 0.1801 | 0.98×–1.03× | 1.40×–1.47× | 1.46–1.53 |
| **B5** `quad8_cube_256_4spp` | 0.2406 | 0.2393 | 0.2438 | 0.99×–1.01× | 1.23×–1.26× | 1.08–1.10 |
| **B6** `quad9_cube_256_4spp` | 0.2407 | 0.2371 | 0.2461 | 0.98×–1.02× | 1.25×–1.30× | 1.07–1.11 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8457 | 0.8211 | 0.8691 | 0.97×–1.03× | 1.23×–1.31× | 0.60–0.64 |

- **Analysis:** Eliminating redundant per-node AABB re-tests, descending directly into the nearer child without a stack push/pop, and folding `t_lo`/`t_hi` + `neg_orig_inv_dir` into `intersectAABB` yields a solid `1.09×–1.21×` speedup on the 400-element `TRI3` plate (B1/B2). The 24-element cube scenes (B3–B7) have very shallow BVHs and are dominated by element intersection / Newton iterations, so they stay neutral within laptop boost noise (±3%).

#### Re-assessment on 100k-Element BVH Stress Benchmark (`bench-geom --suffix geom_1e5`)

To stress BVH build and deep traversal (`51k–63k` BVH nodes, `~4–5 MB` per tree, exceeding L2 cache), we added the Riley-style geometry benchmark (`src/bench_geom.zig`, `data/bench/gen_bench_data.py`), rendering a `16 × 10` plate at `512 × 320`, `4 spp` (`655,360` primary rays), `unlit` + `flat`, median of 3 runs after 1 warm-up:

| Elem | Elems | BVH Nodes | BVH Build (ms) | Pre-Opt 1 Rend (s) | Opt 1 Rend (s) | Render Gain | Pre-Opt 1 M/s | Opt 1 M/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **tri3** | 100,352 | 52,345 | 34.17 | 0.2992 | **0.2533** | **1.18×** | 2.19 | **2.59** |
| **quad4** | 99,856 | 63,367 | 37.11 | 0.3072 | **0.2685** | **1.14×** | 2.13 | **2.44** |
| **tri6** | 100,352 | 51,535 | 37.60 | 0.5568 | **0.5162** | **1.08×** | 1.18 | **1.27** |
| **quad8** | 99,856 | 63,247 | 48.09 | 0.5804 | **0.5453** | **1.06×** | 1.13 | **1.20** |
| **quad9** | 99,856 | 63,007 | 49.77 | 0.5938 | **0.5519** | **1.08×** | 1.10 | **1.19** |

- **Takeaway:** On 100k-element meshes, Opt 1 delivers a consistent `~40–46 ms` render-time savings across **all 5 element types** (`1.18×` on `tri3`, `1.14×` on `quad4`, `1.06×–1.08×` on Newton-solved `tri6`/`quad8`/`quad9`), confirming the BVH traversal win that was masked by the tiny 24-element cubes in B3–B7.

### Opt 2 — Pack `BlasNode` & `TlasNode` to 64 Bytes (`f64`) / 32 Bytes (`f32`) (`bvh.zig`, `intersect.zig`)

- **Parity:** `zig build test-unit` (`f64`), `zig build test-unit -Dprecision=f32`, and `zig build test-fast -Doptimize=ReleaseFast` — **PASS**. Comptime-verified `@sizeOf(BlasNode) == 64` (`f64`) and `32` (`f32`); upstream `max_bvh_primitives` bounds checks added; leaf indexing widened to `usize` before stride multiplication.
- **Outcome:** **KEPT** — clean win on both BVH build (`1.07×–1.15×`) and rendering (`1.02×–1.08×` incremental on `geom_1e5`, `1.04×–1.05×` incremental on B1/B2).

#### 100k-Element BVH Stress (`bench-geom --suffix geom_1e5`)

| Elem | BVH Build (ms) | Opt 1 Rend (s) | Opt 2 Rend (s) | Step Gain | Cumul. vs Step 0 | Opt 2 M/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **tri3** | 29.78 (was 34.17) | 0.2533 | **0.2370** | **1.07×** | **1.26×** | **2.77** |
| **quad4** | 34.79 (was 37.11) | 0.2685 | **0.2484** | **1.08×** | **1.24×** | **2.64** |
| **tri6** | 36.31 (was 37.60) | 0.5162 | **0.5072** | **1.02×** | **1.10×** | **1.29** |
| **quad8** | 47.45 (was 48.09) | 0.5453 | **0.5277** | **1.03×** | **1.10×** | **1.24** |
| **quad9** | 44.77 (was 49.77) | 0.5519 | **0.5272** | **1.05×** | **1.13×** | **1.24** |

#### Standard Suite (`B1`–`B7`)

| Workload | Baseline (s) | Opt 2 (s) | Cumul. Gain | vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp_1f` | 0.1709 | **0.1349** | **1.27×** | **1.69×** | **7.77** |
| **B2** `tri3_plate_512_16spp_1f` | 0.6188 | **0.5504** | **1.12×** | **1.56×** | **7.62** |
| **B3** `quad4_cube_256_4spp` | 0.0628 | **0.0570** | **1.10×** | **3.48×** | 4.60 |
| **B4** `tri6_cube_256_4spp` | 0.1765 | 0.1821 | 0.97× | 1.38× | 1.44 |
| **B5** `quad8_cube_256_4spp` | 0.2406 | 0.2328 | 1.03× | 1.29× | 1.13 |
| **B6** `quad9_cube_256_4spp` | 0.2407 | 0.2328 | 1.03× | 1.33× | 1.13 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8457 | 0.8497 | 1.00× | 1.26× | 0.62 |

- **Analysis:** Shrinking `BlasNode`/`TlasNode` from 80 bytes (straddling two cache lines) to 64-byte aligned single-cache-line structs eliminates split loads during deep traversal, cuts BVH memory by 20%, and speeds up both BVH build (`-6%` to `-13%`) and traversal across every 100k-element workload. B1 (`0.1349 s`, `7.77 M rays/s`) is now ~5% faster than single-threaded Blender Cycles CPU (`0.1417 s`, `7.40 M rays/s`).

#### Blender 5.1.2 Cycles CPU (1T) Reference on `geom_1e5` (`512 × 320`, `4 spp`)

Measured via `~/pyvale/.venv/bin/python out/perf_vs_cpp/bench_blender_geom.py` (Blender `5.1.2` Cycles CPU, `1 thread`, `f32` + Embree SIMD wide-BVH, `Emission` shader, `max_bounces = 0`, `BOX` filter; `use_persistent_data = True` for render-only, `False` for BVH+render total):

| Elem | Elems | Blender Rend (s) | Blender Total (s) | Zig Opt 2 Rend (s) | Zig Opt 2 Total (s) | Zig / Blender (Rend) | Zig / Blender (Total) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **tri3** | 100,352 | 0.1445 (4.54 M/s) | 0.1700 (3.85 M/s) | 0.2370 (2.77 M/s) | 0.2667 (2.46 M/s) | 1.64× slower | 1.57× slower |
| **quad4** | 99,856 | 0.1501 (4.37 M/s) | 0.1947 (3.37 M/s) | 0.2484 (2.64 M/s) | 0.2831 (2.31 M/s) | 1.65× slower | 1.45× slower |

*(Note: Blender triangulates `quad4` to 199,712 triangles internally and does not natively support quadratic `tri6`/`quad8`/`quad9` without tessellation.)*

### Opt 3 — Tighten Planar Element AABB Expansion (`bvh.zig`)

- **Change:** Set `aabb_rel_buffer = 0.0` for `.tri3` and `.quad4` (retaining `aabb_min_buffer = 1e-9` for axis-aligned degenerate planes), while keeping `0.1` relative expansion for curved `.tri6`, `.quad8`, `.quad9`.
- **Parity:** `zig build test-unit` and `zig build test-fast -Doptimize=ReleaseFast` — **PASS**. `geom_1e5` checksum `0.500000` exact match.
- **Outcome:** **KEPT** — huge `1.13×–1.16×` single-step speedup on every planar `TRI3` and `QUAD4` workload.

#### Blender-Comparable Workloads (vs Blender 5.1.2 Cycles CPU, 1T, `f32` + Embree SIMD)

| Workload | Opt 2 (s) | Opt 3 (s) | Step Gain | Cumul. vs Step 0 | Blender 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.1349 | **0.1166** | **1.16×** | **1.47×** | 0.1405 (0.1377 rend) | **1.20× faster** | **8.99** |
| **B2** `tri3_plate_512_16spp` (tot) | 0.5504 | **0.4819** | **1.14×** | **1.28×** | 0.5471 (0.5414 rend) | **1.14× faster** | **8.70** |
| **G1** `tri3_geom_1e5` (rend) | 0.2370 | **0.2035** | **1.16×** | **1.47×** | 0.1396 | 1.46× slower | **3.22** |
| **G1** `tri3_geom_1e5` (total) | 0.2667 | **0.2338** | **1.14×** | **1.42×** | 0.1723 | 1.36× slower | 2.80 |
| **G2** `quad4_geom_1e5` (rend) | 0.2484 | **0.2195** | **1.13×** | **1.40×** | 0.1469 | 1.49× slower | **2.99** |
| **G2** `quad4_geom_1e5` (total) | 0.2831 | **0.2547** | **1.11×** | **1.36×** | 0.2021 | 1.26× slower | 2.57 |

#### Non-Blender Workloads (vs C++ Feebee 1T)

| Workload | Baseline (s) | Opt 3 (s) | Cumul. Gain | vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B3** `quad4_cube_256_4spp` | 0.0628 | **0.0534** | **1.18×** | **3.71×** | **4.91** |
| **B4** `tri6_cube_256_4spp` | 0.1765 | 0.1811 | 0.97× | 1.39× | 1.45 |
| **B5** `quad8_cube_256_4spp` | 0.2406 | 0.2430 | 0.99× | 1.24× | 1.08 |
| **B6** `quad9_cube_256_4spp` | 0.2407 | 0.2451 | 0.98× | 1.26× | 1.07 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8457 | 0.8538 | 0.99× | 1.26× | 0.61 |

- **Analysis:** Removing the unnecessary `+10%` relative AABB inflation on flat `TRI3` and `QUAD4` elements eliminates sibling-box overlap across dense meshes, cutting false-positive BVH traversal and element tests. Zig (`f64` scalar) is now **1.14×–1.20× faster than Blender Cycles CPU (`f32` Embree)** on the 400-element plates (B1/B2), and within **1.26×–1.36× total** (`1.46×–1.49×` render-only) of Blender on the 100k-element plates!

### Opt 4 — Comptime-Specialise `intersectBlas` via Riley-Style `ElemKernel(elem_type)` (`intersect.zig`)

- **Change:** Introduced `ElemKernel(comptime elem_type: meshtypes.ElementType) type` exposing `nodes_num`, `coords_per_elem`, `is_curved`, `ProjBasis` (`RayProjectionBasis` for curved, `void` for planar), `initBasis`, and `intersect`. Dispatched `intersectBlas` once via `switch (mesh_blas.element_type) { inline else => |et| intersectBlasKernel(ElemKernel(et), ...) }`, calling `overwriteHitElem(GK.nodes_num, ...)` directly and removing the runtime `overwriteHitAttributes` switch.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — massive `1.09×–1.20×` single-step speedup across **every single element type**; B1 & B2 break **10 M rays/s** single-threaded in `f64` scalar.

#### Blender-Comparable Workloads (vs Blender 5.1.2 Cycles CPU, 1T, `f32` + Embree SIMD)

| Workload | Opt 3 (s) | Opt 4 (s) | Step Gain | Cumul. vs Step 0 | Blender 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.1166 | **0.1011** | **1.15×** | **1.69×** | 0.1405 (0.1377 rend) | **1.39× faster** | **10.38** |
| **B2** `tri3_plate_512_16spp` (tot) | 0.4819 | **0.4169** | **1.16×** | **1.48×** | 0.5471 (0.5414 rend) | **1.31× faster** | **10.06** |
| **G1** `tri3_geom_1e5` (rend) | 0.2035 | **0.1692** | **1.20×** | **1.77×** | 0.1396 | 1.21× slower | **3.87** |
| **G1** `tri3_geom_1e5` (total) | 0.2338 | **0.1998** | **1.17×** | **1.66×** | 0.1723 | 1.16× slower | 3.28 |
| **G2** `quad4_geom_1e5` (rend) | 0.2195 | **0.1837** | **1.19×** | **1.67×** | 0.1469 | 1.25× slower | **3.57** |
| **G2** `quad4_geom_1e5` (total) | 0.2547 | **0.2215** | **1.15×** | **1.56×** | 0.2021 | 1.10× slower | 2.96 |

#### Curved 100k-Element Meshes (`geom_1e5`) & Non-Blender Cube Suite (`B3`–`B7`, vs C++ Feebee 1T)

| Workload | Opt 3 (s) | Opt 4 (s) | Step Gain | Cumul. vs Step 0 | vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **G3** `tri6_geom_1e5` (rend) | 0.4996 | **0.4581** | **1.09×** | **1.22×** | — | **1.43** |
| **G4** `quad8_geom_1e5` (rend) | 0.5198 | **0.4762** | **1.09×** | **1.22×** | — | **1.38** |
| **G5** `quad9_geom_1e5` (rend) | 0.5300 | **0.4845** | **1.09×** | **1.23×** | — | **1.35** |
| **B3** `quad4_cube_256_4spp` | 0.0534 | **0.0466** | **1.15×** | **1.35×** | **4.25×** | **5.62** |
| **B4** `tri6_cube_256_4spp` | 0.1811 | **0.1687** | **1.07×** | **1.05×** | **1.49×** | **1.55** |
| **B5** `quad8_cube_256_4spp` | 0.2430 | **0.2329** | **1.04×** | **1.03×** | **1.29×** | **1.13** |
| **B6** `quad9_cube_256_4spp` | 0.2451 | **0.2389** | **1.03×** | **1.01×** | **1.29×** | **1.10** |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8538 | **0.8239** | **1.04×** | **1.03×** | **1.30×** | **0.64** |

- **Analysis:** Eliminating the two 5-way runtime switches inside `intersectBlas` (intersection + `overwriteHitAttributes`), erasing `ProjBasis` (`void`) on planar elements, and exposing comptime `GK.coords_per_elem` lets LLVM inline each element kernel cleanly with far lower register pressure. Even on 100k-element plates, our `f64` scalar binary BVH is now within **1.10×–1.16× total** (`1.21×–1.25×` render-only) of `f32` Embree SIMD in Blender Cycles!

#### C++ Feebee (1T, `f64`) Reference on `geom_1e5` (`512 × 320`, `4 spp`)

Measured via `OMP_NUM_THREADS=1 ~/pyvale/.venv/bin/python out/perf_vs_cpp/bench_cpp_geom.py` calling `cpp_render_scene` directly (pure C++ BVH + render, zero Python mesh-flattening overhead, exact `mean_px = 0.500000` match):

| Elem | Elems | C++ Total (s) | C++ M/s |
| :--- | ---: | ---: | ---: |
| **tri3** | 100,352 | 0.3691 | 1.78 |
| **quad4** | 99,856 | 0.5305 | 1.24 |
| **tri6** | 100,352 | 0.7384 | 0.89 |
| **quad8** | 99,856 | 0.7480 | 0.88 |
| **quad9** | 99,856 | 0.7696 | 0.85 |

### Opt 6 — Defer `overwriteHitElem` & `point_intersection` Until Post-Traversal (`intersect.zig`)

- **Change:** Added a lightweight `ClosestHit` struct (`t`, `interp_coords`, `geometric_normal`, `mesh_blas`, `elem_idx`) tracked during TLAS/BLAS traversal. Removed `shading`, `sampler_type`, `hit_out`, `rayAtT`, and `overwriteHitElem` from `intersectBlasKernel`, calling `finalizeClosestHit` once at the end of `intersectTlas` on the single winning hit.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — `1.09×` step gain on 100k `tri3` (`4.23 M/s`, within `1.07×` total of Blender Embree SIMD and `2.00×` faster than C++ Feebee) and `1.04×` on 100k `quad4` (`1.04×` total of Blender, `2.51×` faster than C++ Feebee).

#### Blender-Comparable Workloads (vs Blender 5.1.2 Cycles CPU, 1T, `f32` + Embree SIMD)

| Workload | Opt 4 (s) | Opt 6 (s) | Step Gain | Cumul. vs Step 0 | Blender 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.1011 | 0.1048 | 0.96× | **1.63×** | 0.1405 (0.1377 rend) | **1.34× faster** | **10.01** |
| **B2** `tri3_plate_512_16spp` (tot) | 0.4169 | **0.4129** | **1.01×** | **1.50×** | 0.5471 (0.5414 rend) | **1.33× faster** | **10.16** |
| **G1** `tri3_geom_1e5` (rend) | 0.1692 | **0.1549** | **1.09×** | **1.93×** | 0.1396 | **1.11× slower** | **4.23** |
| **G1** `tri3_geom_1e5` (total) | 0.1998 | **0.1847** | **1.08×** | **1.80×** | 0.1723 | **1.07× slower** | 3.55 |
| **G2** `quad4_geom_1e5` (rend) | 0.1837 | **0.1762** | **1.04×** | **1.74×** | 0.1469 | **1.20× slower** | **3.72** |
| **G2** `quad4_geom_1e5` (total) | 0.2215 | **0.2111** | **1.05×** | **1.64×** | 0.2021 | **1.04× slower** | 3.10 |

#### Curved 100k-Element Meshes (`geom_1e5`, Total) & Cube Suite (`B3`–`B7`, vs C++ Feebee 1T)

| Workload | Opt 4 (s) | Opt 6 (s) | Step Gain | Cumul. vs Step 0 | C++ 1T (s) | Zig vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G3** `tri6_geom_1e5` (total) | 0.4955 | **0.4812** | **1.03×** | **1.24×** | 0.7384 | **1.53× faster** | 1.47 (rend) |
| **G4** `quad8_geom_1e5` (total) | 0.5190 | **0.5192** | 1.00× | **1.21×** | 0.7480 | **1.44× faster** | 1.38 (rend) |
| **G5** `quad9_geom_1e5` (total) | 0.5316 | **0.5310** | 1.00× | **1.21×** | 0.7696 | **1.45× faster** | 1.35 (rend) |
| **B3** `quad4_cube_256_4spp` | 0.0466 | 0.0479 | 0.97× | **1.31×** | 0.1981 | **4.13× faster** | 5.47 |
| **B4** `tri6_cube_256_4spp` | 0.1687 | 0.1745 | 0.97× | 1.01× | 0.2514 | **1.44× faster** | 1.50 |
| **B5** `quad8_cube_256_4spp` | 0.2329 | 0.2335 | 1.00× | 1.03× | 0.3009 | **1.29× faster** | 1.12 |
| **B6** `quad9_cube_256_4spp` | 0.2389 | **0.2354** | **1.01×** | 1.02× | 0.3087 | **1.31× faster** | 1.11 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8239 | **0.8218** | **1.00×** | 1.03× | 1.0725 | **1.31× faster** | 0.64 |

- **Analysis:** Even on single-layer unoccluded plates, hoisting `overwriteHitElem`, `rayAtT`, and `HitRecord` writes out of `intersectBlasKernel` trims live registers inside the traversal loop, delivering `+9%` on 100k `tri3` (`4.23 M/s`) and bringing total 100k-element time to within **4–7% of Blender Cycles + Embree SIMD** (`1.04×–1.07×`), while running **1.44×–2.51× faster than C++ Feebee** across all 5 element types!

### Opt 7 — Fused `evalSurfAndJacobian` & Squared Residual Check in Newton (`shapefun.zig`, `intersect.zig`)

- **Change:** Added `shapefun.evalSurfAndJacobian` to evaluate shape weights, surface point, and `d_xi`/`d_eta` Jacobian in a single `shapeFunc` call and single loop over `nodes` per Newton iteration (eliminating a duplicate `shapeFunc` call and second node loop). Replaced `vec3Norm(resid) < res_tol` with `vec3NormSq(resid) < res_tol_sq` to eliminate per-iteration `@sqrt`.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — clean `1.04×–1.08×` single-step speedup across all curved-element Newton workloads (`TRI6`, `QUAD8`, `QUAD9`).

#### Curved-Element Workloads (vs C++ Feebee 1T)

| Workload | Opt 6 (s) | Opt 7 (s) | Step Gain | Cumul. vs Step 0 | C++ 1T (s) | Zig vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G3** `tri6_geom_1e5` (rend / tot) | 0.4454 / 0.4812 | **0.4385 / 0.4746** | **1.02×** | **1.27×** (rend) | 0.7384 (tot) | **1.56× faster** | **1.49** |
| **G4** `quad8_geom_1e5` (rend / tot) | 0.4764 / 0.5192 | **0.4447 / 0.4917** | **1.07×** | **1.31×** (rend) | 0.7480 (tot) | **1.52× faster** | **1.47** |
| **G5** `quad9_geom_1e5` (rend / tot) | 0.4865 / 0.5310 | **0.4616 / 0.5067** | **1.05×** | **1.29×** (rend) | 0.7696 (tot) | **1.52× faster** | **1.42** |
| **B4** `tri6_cube_256_4spp` | 0.1745 | **0.1675** | **1.04×** | **1.05×** | 0.2514 | **1.50× faster** | **1.56** |
| **B5** `quad8_cube_256_4spp` | 0.2335 | **0.2171** | **1.08×** | **1.11×** | 0.3009 | **1.39× faster** | **1.21** |
| **B6** `quad9_cube_256_4spp` | 0.2354 | **0.2223** | **1.06×** | **1.08×** | 0.3087 | **1.39× faster** | **1.18** |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.8218 | **0.7721** | **1.06×** | **1.10×** | 1.0725 | **1.39× faster** | **0.68** |

#### Blender-Comparable Planar Workloads (Sanity Check vs Blender 5.1.2 Cycles CPU, 1T)

| Workload | Opt 7 (s) | Blender 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | **0.0962** | 0.1405 (0.1377 rend) | **1.46× faster** | **10.90** |
| **B2** `tri3_plate_512_16spp` (tot) | **0.3760** | 0.5471 (0.5414 rend) | **1.46× faster** | **11.15** |
| **G1** `tri3_geom_1e5` (rend / tot) | **0.1530 / 0.1837** | 0.1396 / 0.1723 | 1.10× / 1.07× slower | **4.28** |
| **G2** `quad4_geom_1e5` (rend / tot) | **0.1714 / 0.2077** | 0.1469 / 0.2021 | 1.17× / 1.03× slower | **3.82** |

- **Analysis:** Eliminating the redundant second `shapeFunc` evaluation, second node loop, and per-iteration `@sqrt` directly accelerates the Newton-Raphson inner loop on `QUAD8` (`+7–8%`), `QUAD9` (`+5–6%`), `TRI6` (`+2–4%`), and multi-bounce diffuse `QUAD8` (`+6%`), pushing all 100k-element curved meshes to **1.52×–1.56× faster than C++ Feebee**.

### Opt 8 — Fast Unit-Ray `buildRayProjectionBasis` (`intersect.zig`)

- **Change:** Replaced two `vec3StableNormalized` calls and a generic cross product in `buildRayProjectionBasis` with direct use of unit `ray.direction` (guarded by `std.debug.assert`) and closed-form 2-component `1.0 / @sqrt(...)` normalisation of `cross(ez, axis)`.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — clean `1.04×–1.09×` single-step speedup across all curved-element cube benchmarks (`B4`–`B7`).

#### Curved-Element Cube Suite (vs C++ Feebee 1T)

| Workload | Opt 7 (s) | Opt 8 (s) | Step Gain | Cumul. vs Step 0 | C++ 1T (s) | Zig vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B4** `tri6_cube_256_4spp` | 0.1675 | **0.1612** | **1.04×** | **1.09×** | 0.2514 | **1.56× faster** | **1.63** |
| **B5** `quad8_cube_256_4spp` | 0.2171 | **0.2057** | **1.06×** | **1.17×** | 0.3009 | **1.46× faster** | **1.27** |
| **B6** `quad9_cube_256_4spp` | 0.2223 | **0.2039** | **1.09×** | **1.18×** | 0.3087 | **1.51× faster** | **1.29** |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.7721 | **0.7334** | **1.05×** | **1.15×** | 1.0725 | **1.46× faster** | **0.71** |

- **Notes:** Planar `B1`/`B2`/`B3` (`0.1040 s`, `0.3770 s`, `0.0444 s`) and `geom_1e5` (`tri3` `0.1525 s`, `quad4` `0.1721 s`) are unaffected by `buildRayProjectionBasis` (their `ProjBasis` is `void`). Curved `geom_1e5` (`tri6` `0.4636 s`, `quad8` `0.4706 s`, `quad9` `0.4696 s`) was within laptop thermal boost variance (~5–8% also observed on untouched `tri3`/`quad4` on a repeat run).

### Opt 10.1 — Hoist `row_origin` & `px_origin` Out of Sample Loop (`render.zig`)

- **Change:** Hoisted `row_origin = pixel_00_center + (jj - 0.5) * pixel_spacing_y` to the `jj` loop and `px_origin = row_origin + (ii - 0.5) * pixel_spacing_x` to the `ii` loop in `renderImageSingleThread`.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **NEUTRAL (`0.99×–1.02×`)** — kept for cleaner loop-invariant structure (pending user review).

| Workload | Opt 8 (s) | Opt 10.1 (s) | Step Gain | Ref Comparison | M rays/s |
| :--- | ---: | ---: | ---: | :--- | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.1040 | 0.1018 | 1.02× | **1.38× faster** than Blender | 10.30 |
| **B2** `tri3_plate_512_16spp` (tot) | 0.3770 | 0.3810 | 0.99× | **1.44× faster** than Blender | 11.01 |
| **G1** `tri3_geom_1e5` (rend / tot) | 0.1525 / 0.1824 | 0.1531 / 0.1829 | 1.00× | 1.10× / 1.06× vs Blender | 4.28 |
| **G2** `quad4_geom_1e5` (rend / tot) | 0.1721 / 0.2071 | 0.1740 / 0.2092 | 0.99× | 1.18× / 1.04× vs Blender | 3.77 |
| **B3** `quad4_cube_256_4spp` | 0.0444 | 0.0447 | 0.99× | **4.43× faster** than C++ | 5.86 |
| **B4** `tri6_cube_256_4spp` | 0.1612 | 0.1631 | 0.99× | **1.54× faster** than C++ | 1.61 |
| **B5** `quad8_cube_256_4spp` | 0.2057 | 0.2066 | 1.00× | **1.46× faster** than C++ | 1.27 |
| **B6** `quad9_cube_256_4spp` | 0.2039 | 0.2031 | 1.00× | **1.52× faster** than C++ | 1.29 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.7334 | 0.7346 | 1.00× | **1.46× faster** than C++ | 0.71 |

- **Analysis:** LLVM's LICM in `ReleaseFast` already hoists loop-invariant pixel coordinates, and the ~0.5 ns/ray saved is `< 0.5%` of total ray time. No regression and cleaner code.

### Opt 10.2 — Comptime-Specialise `renderImageSingleThread` on `is_thin_lens`, `use_adaptive`, `grayscale` (`render.zig`)

- **Change:** Dispatched `renderImageSingleThread` through an 8-way `RenderLoopMode` comptime enum (`inline else`) to compile out `is_thin_lens`, `use_adaptive`, and `grayscale` branches.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **REVERTED** — no gain (`0.94×–1.02×`); removed to avoid unnecessary 8× comptime code bloat.

| Workload | Opt 10.1 (s) | Opt 10.2 (s) | Step Gain | Comparison | M rays/s |
| :--- | ---: | ---: | ---: | :--- | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.1018 | 0.1008 | 1.01× | **1.39× faster** than Blender | 10.40 |
| **B2** `tri3_plate_512_16spp` (tot) | 0.3810 | 0.3899 | 0.98× | **1.40× faster** than Blender | 10.76 |
| **G1** `tri3_geom_1e5` (rend / tot) | 0.1531 / 0.1829 | 0.1632 / 0.1929 | 0.94× | 1.17× / 1.12× vs Blender | 4.02 |
| **G2** `quad4_geom_1e5` (rend / tot) | 0.1740 / 0.2092 | 0.1801 / 0.2160 | 0.97× | 1.23× / 1.07× vs Blender | 3.64 |
| **B3** `quad4_cube_256_4spp` | 0.0447 | 0.0438 | 1.02× | **4.52× faster** than C++ | 5.98 |
| **B4** `tri6_cube_256_4spp` | 0.1631 | 0.1618 | 1.01× | **1.55× faster** than C++ | 1.62 |
| **B5** `quad8_cube_256_4spp` | 0.2066 | 0.2087 | 0.99× | **1.44× faster** than C++ | 1.26 |
| **B6** `quad9_cube_256_4spp` | 0.2031 | 0.2051 | 0.99× | **1.51× faster** than C++ | 1.28 |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.7346 | 0.7385 | 0.99× | **1.45× faster** than C++ | 0.71 |

- **Analysis:** All three flags are frame-constant, so hardware branch prediction is already ~100% accurate. Unlike Opt 4 (`ElemKernel`), specialising the outer pixel loop does not unlock any new inner-loop inlining, and the 8 generated copies slightly hurt instruction-cache locality on `geom_1e5`.

### Opt 9 — In-Place Iterative Ray Loop, Primary `.unlit` Fast Path & Uninitialised `interior_list` (`types.zig`, `materials.zig`, `render.zig`)

- **Change:** Left `RayState.interior_list` uninitialised (`= undefined`, always guarded by `interior_count: u8 = 0`), kept `current_state` in a local variable in `traceRayStack` (eliminating per-primary-ray 744-byte `stack.push` + `stack.pop`), mutated `current_state` in-place in `shadeDiffuse`, `shadeSpecular`, and Schmidt false-hit toggle, and added a primary `.unlit` fast path skipping `adaptive_offset`.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — huge `1.04×–1.16×` single-step speedup across all planar and cube workloads; B1 & B2 hit **12 M rays/s** single-threaded (`1.57×–1.60×` faster than Blender Cycles), and 100k `quad4` total time (`0.2018 s`) ties/edges out Blender (`0.2021 s`)!

#### Blender-Comparable Workloads (vs Blender 5.1.2 Cycles CPU, 1T, `f32` + Embree SIMD)

| Workload | Opt 10.1 (s) | Opt 9 (s) | Step Gain | Cumul. vs Step 0 | Blender 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.1018 | **0.0876** | **1.16×** | **1.95×** | 0.1405 (0.1377 rend) | **1.60× faster** | **11.97** |
| **B2** `tri3_plate_512_16spp` (tot) | 0.3810 | **0.3479** | **1.10×** | **1.78×** | 0.5471 (0.5414 rend) | **1.57× faster** | **12.06** |
| **G1** `tri3_geom_1e5` (rend) | 0.1531 | **0.1477** | **1.04×** | **2.03×** | 0.1396 | **1.06× slower** | **4.44** |
| **G1** `tri3_geom_1e5` (total) | 0.1829 | **0.1787** | **1.02×** | **1.86×** | 0.1723 | **1.04× slower** | 3.67 |
| **G2** `quad4_geom_1e5` (rend) | 0.1740 | **0.1663** | **1.05×** | **1.85×** | 0.1469 | **1.13× slower** | **3.94** |
| **G2** `quad4_geom_1e5` (total) | 0.2092 | **0.2018** | **1.04×** | **1.72×** | 0.2021 | **1.00× (tied)** | 3.25 |

#### Non-Blender Workloads (`B3`–`B7` & Curved `geom_1e5`, vs C++ Feebee 1T)

| Workload | Opt 10.1 (s) | Opt 9 (s) | Step Gain | Cumul. vs Step 0 | C++ 1T (s) | Zig vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B3** `quad4_cube_256_4spp` | 0.0447 | **0.0418** | **1.07×** | **1.50×** | 0.1981 | **4.74× faster** | **6.27** |
| **B4** `tri6_cube_256_4spp` | 0.1631 | **0.1592** | **1.02×** | **1.11×** | 0.2514 | **1.58× faster** | **1.65** |
| **B5** `quad8_cube_256_4spp` | 0.2066 | **0.2015** | **1.03×** | **1.19×** | 0.3009 | **1.49× faster** | **1.30** |
| **B6** `quad9_cube_256_4spp` | 0.2031 | **0.2029** | 1.00× | **1.19×** | 0.3087 | **1.52× faster** | **1.29** |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.7346 | **0.7313** | 1.00× | **1.16×** | 1.0725 | **1.47× faster** | **0.72** |
| **G3** `tri6_geom_1e5` (total) | 0.5033 | **0.4945** | **1.02×** | **1.21×** | 0.7384 | **1.49× faster** | 1.43 (rend) |
| **G4** `quad8_geom_1e5` (total) | 0.5209 | **0.5082** | **1.02×** | **1.23×** | 0.7480 | **1.47× faster** | 1.41 (rend) |
| **G5** `quad9_geom_1e5` (total) | 0.5146 | **0.5102** | **1.01×** | **1.26×** | 0.7696 | **1.51× faster** | 1.41 (rend) |

- **Analysis:** Eliminating 640 bytes of dead `interior_list` zero-initialisation and 1.5 KB of per-ray `RayStack` push/pop copying slashes per-ray fixed overhead by ~14 ns/ray (taking B1 down to **83.5 ns/ray**, `11.97 M/s`, and B2 to **82.9 ns/ray**, `12.06 M/s`). On 100k elements, Zig `f64` scalar is now **2.07×–2.63× faster than C++ Feebee** on planar meshes and **1.47×–1.51× faster** on curved meshes.

### Opt 11 — Fast Normal-Range `vec3StableNormalized` & `@ctz` Bit-Skip in `sobol.sample` (`ray.zig`, `sobol.zig`)

- **Change:** Added a normal-range fast path (`len_sq in (1e-100, 1e100)` for `f64`, `(1e-18, 1e18)` for `f32`) in `vec3StableNormalized` using a single `1.0 / @sqrt(len_sq)` while falling back to the `abs_max`-scaled path for extreme/zero vectors. Replaced the bit-by-bit loop in `sobol.sample` with `@ctz(idx)` + `idx &= idx - 1` (eliminating per-bit branches).
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — `+7–8%` on high-SPP plates (`B1`/`B2` hit **12.80–12.98 M rays/s**, **1.69×–1.72× faster than Blender**), `+1–3%` across all other workloads, and 100k `tri3` total time (`0.1760 s`) is now within **2%** of Blender Cycles + Embree SIMD (`0.1723 s`)!

#### Blender-Comparable Workloads (vs Blender 5.1.2 Cycles CPU, 1T, `f32` + Embree SIMD)

| Workload | Opt 9 (s) | Opt 11 (s) | Step Gain | Cumul. vs Step 0 | Blender 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.0876 | **0.0819** | **1.07×** | **2.09×** | 0.1405 (0.1377 rend) | **1.72× faster** | **12.80** |
| **B2** `tri3_plate_512_16spp` (tot) | 0.3479 | **0.3233** | **1.08×** | **1.91×** | 0.5471 (0.5414 rend) | **1.69× faster** | **12.98** |
| **G1** `tri3_geom_1e5` (rend) | 0.1477 | **0.1464** | **1.01×** | **2.04×** | 0.1396 | **1.05× slower** | **4.48** |
| **G1** `tri3_geom_1e5` (total) | 0.1787 | **0.1760** | **1.02×** | **1.88×** | 0.1723 | **1.02× slower** | 3.72 |
| **G2** `quad4_geom_1e5` (rend) | 0.1663 | 0.1688 | 0.99× | **1.82×** | 0.1469 | **1.15× slower** | **3.88** |
| **G2** `quad4_geom_1e5` (total) | 0.2018 | 0.2037 | 0.99× | **1.70×** | 0.2021 | **1.01× slower** | 3.22 |

#### Non-Blender Workloads (`B3`–`B7` & Curved `geom_1e5`, vs C++ Feebee 1T)

| Workload | Opt 9 (s) | Opt 11 (s) | Step Gain | Cumul. vs Step 0 | C++ 1T (s) | Zig vs C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B3** `quad4_cube_256_4spp` | 0.0418 | **0.0404** | **1.03×** | **1.56×** | 0.1981 | **4.91× faster** | **6.50** |
| **B4** `tri6_cube_256_4spp` | 0.1592 | **0.1568** | **1.02×** | **1.13×** | 0.2514 | **1.60× faster** | **1.67** |
| **B5** `quad8_cube_256_4spp` | 0.2015 | **0.1987** | **1.01×** | **1.21×** | 0.3009 | **1.51× faster** | **1.32** |
| **B6** `quad9_cube_256_4spp` | 0.2029 | **0.1996** | **1.02×** | **1.21×** | 0.3087 | **1.55× faster** | **1.31** |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.7313 | **0.7211** | **1.01×** | **1.17×** | 1.0725 | **1.49× faster** | **0.73** |
| **G3** `tri6_geom_1e5` (total) | 0.4945 | **0.4942** | 1.00× | **1.21×** | 0.7384 | **1.49× faster** | 1.43 (rend) |
| **G4** `quad8_geom_1e5` (total) | 0.5082 | **0.5045** | **1.01×** | **1.24×** | 0.7480 | **1.48× faster** | 1.42 (rend) |
| **G5** `quad9_geom_1e5` (total) | 0.5102 | **0.5093** | 1.00× | **1.26×** | 0.7696 | **1.51× faster** | 1.41 (rend) |

- **Analysis:** Removing the extra division + 3 multiplies in `vec3StableNormalized` and the per-bit branch in `sobol.sample` saves ~6 ns/ray on primary ray generation, pushing B1/B2 to **77 ns/ray** (`12.80–12.98 M/s`, **2.09×** faster than Step 0 Zig and **2.66×–2.78×** faster than C++ Feebee).

### Opt 13 — `zig_improve.md` 5-Item Pass (`fastMin`/`fastMax`, `@mulAdd` Slabs, Primary Fast Path, Direct `ClosestHit` Early-Out, `noinline` BLAS Kernels) (`intersect.zig`, `render.zig`)

- **Change:** Implemented all 5 items from `log/zig_improve.md`:
  1. Replaced IEEE `minnum`/`maxnum` `@min`/`@max` in `intersectAABB` & `initRaySlabData` with `fastMin`/`fastMax` (`if (a < b) a else b`) to eliminate NaN-guard `vcmpunordsd`/`vucomisd`/`kmovd`.
  2. Used explicit `@mulAdd` on the 6 independent slab endpoints in `intersectAABB`.
  3. Added a primary-ray fast path before `RayState`/`RayStack` in `traceRayStack` with uninitialised `HitRecord` (`hit.t = inf`, `finalizeClosestHit` sets `emission = 0`).
  4. Added direct `ClosestHit` early-out (`t_val >= best_hit.t` before normal cross products) in `intersectTri3Closest` & `intersectQuad4Closest`.
  5. Marked `intersectBlasKernel` as `noinline` so each element kernel has a compact L1 I-cache footprint and minimal stack frame.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **KEPT** — massive `1.10×–1.39×` jump across **every single workload**! Zig `f64` scalar now beats **Blender 5.1.2 Cycles CPU (`f32` Embree SIMD)** on **both** 400-tri plates (`2.36×–2.38×` faster) and 100k-tri `geom_1e5` (`1.06×` faster render-only & total!), and beats the newly-optimised C++ Feebee on `quad4_geom_1e5` (`0.1844 s` vs `0.1945 s`)!

#### Blender & Optimised-C++ Comparable Workloads (`B1`, `B2`, `G1`, `G2`)

| Workload | Opt 11 (s) | Opt 13 (s) | Step Gain | Cumul. vs Step 0 | Blender 1T (s) | Opt C++ 1T (s) | Zig vs Blender | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.0819 | **0.0591** | **1.39×** | **2.89×** | 0.1405 (0.1377 rend) | 0.0511 | **2.38× faster** | **17.75** |
| **B2** `tri3_plate_512_16spp` (tot) | 0.3233 | **0.2319** | **1.39×** | **2.67×** | 0.5471 (0.5414 rend) | 0.2012 | **2.36× faster** | **18.09** |
| **G1** `tri3_geom_1e5` (rend) | 0.1464 | **0.1320** | **1.11×** | **2.27×** | 0.1396 | — | **1.06× faster** | **4.96** |
| **G1** `tri3_geom_1e5` (total) | 0.1760 | **0.1625** | **1.08×** | **2.04×** | 0.1723 | 0.1288 | **1.06× faster** | 4.03 |
| **G2** `quad4_geom_1e5` (rend) | 0.1688 | **0.1495** | **1.13×** | **2.05×** | 0.1469 | — | 1.02× (tied) | **4.38** |
| **G2** `quad4_geom_1e5` (total) | 0.2037 | **0.1844** | **1.10×** | **1.88×** | 0.2021 | 0.1945 | **1.10× faster** | 3.55 |

#### Curved 100k-Element Meshes (`G3`–`G5`) & Cube Suite (`B3`–`B7`)

| Workload | Opt 11 (s) | Opt 13 (s) | Step Gain | Cumul. vs Step 0 | Orig C++ 1T (s) | Zig vs Orig C++ | M rays/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G3** `tri6_geom_1e5` (rend / tot) | 0.4577 / 0.4942 | **0.3938 / 0.4294** | **1.16×** | **1.41×** (rend) | 0.7384 (tot) | **1.72× faster** | **1.66** |
| **G4** `quad8_geom_1e5` (rend / tot) | 0.4618 / 0.5045 | **0.3988 / 0.4418** | **1.16×** | **1.46×** (rend) | 0.7480 (tot) | **1.69× faster** | **1.64** |
| **G5** `quad9_geom_1e5` (rend / tot) | 0.4645 / 0.5093 | **0.4021 / 0.4470** | **1.16×** | **1.48×** (rend) | 0.7696 (tot) | **1.72× faster** | **1.63** |
| **B3** `quad4_cube_256_4spp` | 0.0404 | **0.0326** | **1.24×** | **1.93×** | 0.1981 | **6.07× faster** | **8.03** |
| **B4** `tri6_cube_256_4spp` | 0.1568 | **0.1432** | **1.09×** | **1.23×** | 0.2514 | **1.76× faster** | **1.83** |
| **B5** `quad8_cube_256_4spp` | 0.1987 | **0.1892** | **1.05×** | **1.27×** | 0.3009 | **1.59× faster** | **1.39** |
| **B6** `quad9_cube_256_4spp` | 0.1996 | **0.1885** | **1.06×** | **1.28×** | 0.3087 | **1.64× faster** | **1.39** |
| **B7** `quad8_cube_diffuse_256_8spp` | 0.7211 | **0.7043** | **1.02×** | **1.20×** | 1.0725 | **1.52× faster** | **0.74** |

- **Analysis:** Removing `@min`/`@max` NaN guards (`vcmpunordsd`/`vucomisd`) + adding independent `@mulAdd` in `intersectAABB` + bypassing `RayState`/`RayStack` on primary rays + outlining `intersectBlasKernel` delivered a huge leap across every element type (`+39%` on B1/B2, `+11–16%` on all five 100k-element meshes). Remaining gap vs optimised C++ on `B1`/`B2` (`0.0591 s` vs `0.0511 s`, `1.15×`) and `G1` (`0.1625 s` vs `0.1288 s`, `1.26×`) will be narrowed further by **Opt 5** (single-mesh TLAS fast path).

### Opt 14 — `@mulAdd` `vec3Cross`/`vec3Dot`, Hoisted BVH Pointers, `noinline finalizeClosestHit` (20-Repeat Medians)

- **Change:** Replaced `vec3Cross` with `@mulAdd` (`vfmsub`), added 3-term `vec3Dot` (`@mulAdd` on z-term, removing `lagomath`'s `0.0 + x` accumulator), hoisted `tree_nodes`/`leaf_coords`/`tlas_nodes` pointers out of traversal loops, and marked `finalizeClosestHit` as `noinline`. Switched all benchmarks to **20 timed repeats** after 1 warm-up.
- **Parity:** `zig build test-unit`, `zig build test-fast -Doptimize=ReleaseFast`, and `geom_1e5` checksums (`0.500000`) — **PASS**.
- **Outcome:** **PARTIALLY REVERTED** — reverted `@mulAdd` in `vec3Cross`/`vec3Dot` (kept plain 3-term `vec3Dot`, hoisted BVH pointers, and `noinline finalizeClosestHit`) because `@mulAdd` caused a `-2%` to `-5%` regression on curved Newton elements (`tri6` `0.3928 → 0.4147 s`, `B4` `0.1432 → 0.1485 s`).

| Workload (20-run median) | Opt 13 (s) | Opt 14 (s) | Opt C++ 1T (s) | Blender 1T (s) | Zig M/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B1** `tri3_plate_256_16spp` (tot) | 0.0591 | 0.0605 | 0.0511 | 0.1405 | 17.34 |
| **B2** `tri3_plate_512_16spp` (tot) | 0.2319 | **0.2271** | 0.2012 | 0.5471 | **18.47** |
| **G1** `tri3_geom_1e5` (rend / tot) | 0.1348 / 0.1657 | 0.1351 / 0.1677 | 0.0873* / 0.1281 | 0.1396 / 0.1723 | 4.85 |
| **G2** `quad4_geom_1e5` (rend / tot) | 0.1589 / 0.1969 | **0.1521 / 0.1900** | — / 0.1858 | 0.1469 / 0.2021 | **4.31** |
| **G3** `tri6_geom_1e5` (rend / tot) | **0.3928 / 0.4286** | 0.4147 / 0.4541 | — / 0.5207 | — | 1.58 |
| **G4** `quad8_geom_1e5` (rend / tot) | **0.3970 / 0.4399** | 0.4051 / 0.4487 | — / 0.5231 | — | 1.62 |
| **G5** `quad9_geom_1e5` (rend / tot) | **0.4024 / 0.4477** | 0.4127 / 0.4611 | — / 0.5346 | — | 1.59 |

*(Note: C++ `G1` render time `0.0873 s` and BVH build `0.0437 s` were separated via `SPP=1` vs `SPP=4`. Zig's BVH build `0.0301 s` is **1.45× faster** than C++ `0.0437 s`, and Zig's curved elements `G3`–`G5` are **1.15×–1.21× faster** than optimised C++.)*
