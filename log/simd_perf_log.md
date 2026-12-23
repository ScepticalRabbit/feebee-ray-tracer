# Feebee Portable SIMD Performance Log

## 1. Environment & Protocol

- **Hardware:** AMD Ryzen 7 8845HS (8 physical cores, Zen 4 with AVX2 & AVX-512), Linux
  `7.0.0-44-generic`
- **Compiler & Flags:** Zig `0.17.1`, `-Doptimize=ReleaseFast -Dcpu=native`, `f64`
  (default `S = 8`, 512-bit vector width)
- **Threading:** Measured at **1T** and **8T** (parallel scanlines + parallel BVH build
  with `bvh_parallel_elem_threshold = 1024`), median of 7 repeats after 1 warm-up via
  `scripts/bench_simd_ab.py`
- **Correctness Gate:** `zig fmt --check src/`, `zig build test-unit`, and
  `zig build test-fast -Doptimize=ReleaseFast` verified for both `-Dsimd=off` and
  `-Dsimd=on`

---

## 2. Step 0 — Scalar Baseline (`-Dsimd=off`)

| Workload | 1T BVH (ms) | 1T Rend (s) | 1T Tot (s) | 8T BVH (ms) | 8T Rend (s) | 8T Tot (s) | Mean Pixel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B2** `tri3_plate_512_16spp` | 0.11 | 0.2342 | 0.2344 | 0.10 | 0.0311 | 0.0312 | `0.599410` |
| **B8** `tri3_plate_512_64spp` | 0.13 | 0.9467 | 0.9468 | 0.15 | 0.1256 | 0.1258 | `0.599409` |
| **B7** `quad8_diffuse_256_8spp` | 0.01 | 0.7077 | 0.7077 | 0.00 | 0.0954 | 0.0954 | `0.476990` |
| **T1** `catmull_rom_speckle` | 0.12 | 0.1954 | 0.1955 | 0.12 | 0.0258 | 0.0259 | `0.656878` |
| **G1** `tri3_geom_1e5` | 29.76 | 0.1275 | 0.1573 | 10.60 | 0.0174 | 0.0278 | `0.500000` |
| **G2** `quad4_geom_1e5` | 34.83 | 0.1434 | 0.1782 | 11.93 | 0.0192 | 0.0310 | `0.500000` |
| **G3** `tri6_geom_1e5` | 35.95 | 0.3927 | 0.4285 | 12.06 | 0.0530 | 0.0650 | `0.500000` |
| **G4** `quad8_geom_1e5` | 43.11 | 0.3971 | 0.4399 | 13.15 | 0.0558 | 0.0684 | `0.500000` |
| **G5** `quad9_geom_1e5` | 45.03 | 0.3988 | 0.4446 | 14.08 | 0.0538 | 0.0679 | `0.500000` |

---

## 3. SIMD-01 — SoA Leaf Packing + Inner-SIMD Leaf Intersection (`TRI3`, `QUAD4`)

- **Files:** `bvh_simd.zig`, `intersect_simd.zig`, `bvh.zig`, `intersect.zig`
- **Variants A/B Tested:**
  - `inner4`: 4-wide `@Vector(4, f64)` SoA leaf packs (`max_elements_per_leaf = 4`)
  - `inner8`: 8-wide `@Vector(8, f64)` SoA leaf packs (`max_elements_per_leaf = 8` on Zen 4
    AVX-512)
- **Correctness:** `zig fmt --check`, `test-unit`, and `test-fast` (`ReleaseFast`) — **PASS**
  for `-Dsimd=off`, `inner4`, and `inner8`; `image_mean` matches scalar to `0.000000` across
  all 9 workloads.
- **Outcome:** **ACCEPTED `inner8` for `TRI3`** (now default in `buildoptions.zig`);
  **REJECTED `Quad4LeafPack` for `QUAD4`** (reverted `QUAD4` to scalar in `usesSimdLeaf`).

### 1-Thread A/B Results

| Workload | Scalar Rend / Tot (s) | `inner4` Rend / Tot (s) | `inner4` Rend Gain | `inner8` Rend / Tot (s) | `inner8` Rend Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B2** `tri3_plate_512_16spp` | 0.2342 / 0.2344 | 0.2046 / 0.2047 | 1.15× | **0.1967 / 0.1968** | **1.19×** |
| **B8** `tri3_plate_512_64spp` | 0.9467 / 0.9468 | 0.8231 / 0.8232 | 1.15× | **0.7933 / 0.7934** | **1.19×** |
| **T1** `catmull_rom_speckle` | 0.1954 / 0.1955 | 0.1862 / 0.1863 | 1.05× | **0.1810 / 0.1811** | **1.08×** |
| **G1** `tri3_geom_1e5` | 0.1275 / 0.1573 | 0.1129 / 0.1441 | 1.13× | **0.1079 / 0.1352** | **1.18×** |
| **G2** `quad4_geom_1e5` | 0.1434 / 0.1782 | 0.1399 / 0.1845 | 1.02× | 0.1428 / 0.1846 | 1.00× |
| **B7** `quad8_diffuse_256_8spp` | 0.7077 / 0.7077 | 0.7123 / 0.7123 | 0.99× | 0.7096 / 0.7096 | 1.00× |

### 8-Thread A/B Results

| Workload | Scalar Rend / Tot (s) | `inner4` Rend / Tot (s) | `inner4` Rend Gain | `inner8` Rend / Tot (s) | `inner8` Rend Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B2** `tri3_plate_512_16spp` | 0.0311 / 0.0312 | 0.0272 / 0.0273 | 1.14× | **0.0266 / 0.0268** | **1.17×** |
| **B8** `tri3_plate_512_64spp` | 0.1256 / 0.1258 | 0.1111 / 0.1113 | 1.13× | **0.1089 / 0.1090** | **1.15×** |
| **T1** `catmull_rom_speckle` | 0.0258 / 0.0259 | 0.0249 / 0.0250 | 1.04× | **0.0247 / 0.0248** | **1.05×** |
| **G1** `tri3_geom_1e5` | 0.0174 / 0.0278 | 0.0150 / 0.0256 | 1.16× | **0.0141 / 0.0238** | **1.24×** |
| **G2** `quad4_geom_1e5` | 0.0192 / 0.0310 | 0.0187 / 0.0323 | 1.03× | 0.0196 / 0.0327 | 0.98× |
| **B7** `quad8_diffuse_256_8spp` | 0.0954 / 0.0954 | 0.0958 / 0.0958 | 1.00× | 0.0954 / 0.0954 | 1.00× |

### Analysis
- **`TRI3` (`inner8`) is a clear win everywhere:** `+15%` to `+24%` faster ray tracing AND
  faster BVH builds on `G1` (`29.8 ms → 27.4 ms` at 1T, `10.6 ms → 9.7 ms` at 8T) because
  8-element leaves shrink the tree and `TRI3` skips duplicating `leaf_coords`.
- **vs C++ Feebee & Blender (8T total):**
  - `B2`: Zig `0.0268 s` now edges out C++ Feebee (`0.0269 s`) and is **3.15× faster than
    Blender** (`0.0844 s`).
  - `G1`: Zig `0.0238 s` is now **1.18× faster than Blender** (`0.0282 s`) and **2.13× faster
    than C++ Feebee** (`0.0508 s`).
- **Why `QUAD4` inner-pack was rejected:** `Quad4LeafPack` stores 18 vector fields
  (`1.15 KB` per 8-pack) while still requiring `leaf_coords` for `.blended` normals, adding
  `+7 ms` (1T) / `+1.5 ms` (8T) to BVH build with only `0–3%` render gain. `QUAD4` is better
  targeted via **SIMD-02 (BVH4/BVH8)** and **SIMD-05 (outer ray packets)**.
