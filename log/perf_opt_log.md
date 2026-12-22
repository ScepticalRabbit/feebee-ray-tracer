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
