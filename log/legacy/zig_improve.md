# Zig Feebee Performance Improvement Plan (`~/feebee-ray-tracer/src/feebee/zig/`)

After porting the scalar-only optimisations from Zig Feebee into C++ Feebee (`~/pyvale`), C++
Feebee surpassed Zig on all planar workloads while Zig retained a 5–9% edge on curved elements:

| Workload | Zig Scalar (Now) | C++ Feebee (Now) | Gap |
| :--- | ---: | ---: | :--- |
| **B1** `tri3_plate_256_16spp` (1T) | `0.0819 s` (`12.80 M/s`) | `0.0511 s` (`20.52 M/s`) | C++ **1.60× faster** |
| **B2** `tri3_plate_512_16spp` (1T) | `0.3233 s` (`12.98 M/s`) | `0.2012 s` (`20.84 M/s`) | C++ **1.61× faster** |
| **G1** `tri3_geom_1e5` (1T, tot) | `0.1875 s` (`0.1559 s` rend) | `0.1288 s` | C++ **1.46× faster** |
| **G2** `quad4_geom_1e5` (1T, tot) | `0.2156 s` (`0.1787 s` rend) | `0.1945 s` | C++ **1.11× faster** |

Disassembly (`objdump -d zig-out/bin/bench-geom` vs `build/libfeebee.so`) and source inspection
pinpoint **five concrete, portable, scalar-only improvements** for Zig Feebee.

---

## 1. Replace `@min`/`@max` With Branchless `<` Comparisons in `intersectAABB` (Highest Impact on `G1`/`G2`)

- **File:** `src/feebee/zig/intersect.zig` (`intersectAABB`, lines 160–181)
- **Root cause:** In Zig, `@min(a, b)` and `@max(a, b)` on floating-point types enforce IEEE-754
  `minnum`/`maxnum` semantics (suppressing NaN when one operand is NaN). In `bench-geom`, LLVM
  emits extra NaN checks and AVX-512/SSE masked selects for **every** `@min`/`@max`:
  ```asm
  vminsd      %xmm8, %xmm0, %xmm9
  vcmpunordsd %xmm8, %xmm8, %k1
  vmovsd      %xmm0, %xmm9, %xmm9{%k1}
  ...
  vucomisd    %xmm8, %xmm8
  vminsd      %xmm8, %xmm1, %xmm4
  vmaxsd      %xmm8, %xmm1, %xmm8
  setp        %al
  kmovd       %eax, %k1
  vmovsd      %xmm1, %xmm4, %xmm4{%k1}
  vmovsd      %xmm1, %xmm8, %xmm8{%k1}
  ```
  There are 12 `@min`/`@max` calls per AABB (24 per internal BVH node). Because `RaySlabData`
  already clamps `inv_dir` to `±1e150` so `t0`, `t1`, `t_min`, `t_max` are guaranteed non-NaN,
  every single one of those NaN guards is wasted work.
- **Fix:** Add tiny `fastMin` / `fastMax` helpers (matching C++ `std::min` / `std::max` semantics):
  ```zig
  inline fn fastMin(val_a: F, val_b: F) F {
      return if (val_a < val_b) val_a else val_b;
  }

  inline fn fastMax(val_a: F, val_b: F) F {
      return if (val_a > val_b) val_a else val_b;
  }
  ```
  LLVM lowers `if (a < b) a else b` directly to a single `vminsd` / `vmaxsd` (1 instruction,
  1 cycle, zero `vcmpunordsd`/`vucomisd`/`kmovd`).
- **Expected gain:** **1.20×–1.35×** on `G1`/`G2` and **1.10×–1.20×** on `B1`/`B2`.

---

## 2. Use `@mulAdd` Explicitly in `intersectAABB` Slab Computation

- **File:** `src/feebee/zig/intersect.zig` (`intersectAABB`, lines 169–172)
- **Root cause:** Unlike GCC `-O3 -march=x86-64-v3`, Zig does not auto-contract `a * b + c` into
  FMA (`vfmadd132sd`), emitting separate `vmulsd` + `vaddsd` (2 instructions, ~7 cycles vs 1
  instruction, ~4 cycles) for all 6 slab endpoints per AABB.
- **Note:** Unlike nested FMA inside `dot()` (which serialised a 3-step dependency chain in
  Opt 12), the 6 slab `t0`/`t1` evaluations are completely independent, so `@mulAdd` has zero
  dependency-chain penalty and directly matches GCC's codegen.
- **Fix:**
  ```zig
  const t0 = @mulAdd(F, box.corner_min[ii], slab.inv_dir.vec[ii], slab.neg_orig_inv_dir.vec[ii]);
  const t1 = @mulAdd(F, box.corner_max[ii], slab.inv_dir.vec[ii], slab.neg_orig_inv_dir.vec[ii]);
  ```
  Verify with `objdump -d` that `vfmadd*sd` is emitted and benchmark to confirm positive gain.

---

## 3. Primary-Ray Fast Path Before `RayState` / `RayStack` in `traceRayStack` (Highest Impact on `B1`/`B2`)

- **File:** `src/feebee/zig/render.zig` (`traceRayStack`, lines 298–355)
- **Root cause:** Every primary ray currently executes:
  - `stack.len = 0;`
  - `var current_state = types.RayState{ .ray = primary_ray, .sampler = sampler };`
  - `var hit = types.HitRecord{};` (zeroing the entire ~180 B struct)
  - `if (current_state.interior_count > 0)` check
  - `vec3Hadamard(accumulated_color, background_color)` + `add(total_color)` + `if (stack.len == 0)` on miss
  - `shadeUnlit` (`vec3Hadamard` + `add`) + `if (stack.len == 0)` on primary `UNLIT` hit
  On shallow-BVH, high-SPP workloads (`B1`/`B2`: 400 tris, 1M–4M rays), this per-ray scaffolding
  accounts for a large share of total runtime.
- **Fix:** Intersect the primary ray **before** constructing `RayState` or touching `stack`:
  ```zig
  var hit: types.HitRecord = undefined;
  hit.t = std.math.inf(F);
  const hit_anything = intersect.intersectTlas(
      primary_ray,
      scene_tlas,
      config.shading,
      config.texture_sampler,
      &hit,
  );
  if (!hit_anything) {
      return config.background_color;
  }
  if (config.max_depth > 0 and hit.material == .unlit) {
      return hit.face_color;
  }
  // Only construct RayState, zero stack.len, and enter the bounce loop for secondary rays.
  ```
  *(Note: ensure `finalizeClosestHit` initializes `hit_out.emission = Vec3F.initZeros()` when
  using `var hit: types.HitRecord = undefined;` so no fields are ever read uninitialized.)*
- **Expected gain:** **1.25×–1.40×** on `B1`/`B2` and **1.05×–1.10×** on `G1`/`G2`.

---

## 4. Pass `best_t` Into `intersectTri3` / `intersectQuad4` for Early-Out Before Normal Computation

- **File:** `src/feebee/zig/intersect.zig` (`intersectTri3`, `intersectQuad4`, `intersectBlasKernel`)
- **Root cause:** `intersectTri3(ray, elem_coords)` and `intersectQuad4(ray, elem_coords)` do not
  receive `best_hit.t`. On every ray-element hit (even occluded hits), Zig computes the geometric
  normal (`vec3Cross(edge0, edge2)` or `du`/`dv` + `vec3Cross(du, dv)`) and returns an 80-byte
  `ElemHit` struct by value before checking `elem_hit.t < best_hit.t`.
- **Fix:** Pass `best_t: F` into `intersectTri3` / `intersectQuad4` and reject
  `t_val >= best_t` **before** computing `geometric_normal` or populating `ElemHit`. Even better,
  write directly into `best_hit: *ClosestHit` on a closer hit to avoid returning an 80 B struct
  by value on every miss.
- **Expected gain:** **1.03×–1.08×** on planar scenes with overlapping geometry.

---

## 5. Outline Per-Element `intersectBlasKernel` Functions (`@call(.never_inline, ...)`)

- **File:** `src/feebee/zig/intersect.zig` (`intersectBlas`, lines 570–585)
- **Root cause:** `switch (mesh_blas.element_type) { inline else => |t| intersectBlasKernel(...) }`
  currently inlines all 5 element kernels (including the large curved-element Newton solver and
  adaptive hull code) into a single `intersect.intersectBlas` function with a **3.2 KB stack
  frame** (`sub $0xc78, %rsp`), and `render.traceRayStack` balloons to **24 KB** of machine code.
  In C++, each `intersect_BLAS_elem<ElemType>` is a separate compact function, keeping `TRI3` and
  `QUAD4` traversal tight in L1 I-cache with smaller stack frames.
- **Fix:** Mark `intersectBlasKernel` as `noinline` (or call via `@call(.never_inline, ...)`) so
  each monomorphised `ElemKernel` gets its own compact function body and minimal stack frame.
- **Expected gain:** Reduced L1 I-cache pressure and stack frame setup cost on `B1`, `B2`, `G1`, `G2`.

---

## Verification Checklist
1. Implement one item at a time and verify `zig build test-fast` passes with exact numerical parity.
2. Re-run `python out/perf_vs_cpp/run_zig_bench.py` (`B1`–`B7`) and
   `./zig-out/bin/bench-geom --suffix geom_1e5` (`G1`–`G5`) after each step.
3. Inspect `objdump -d zig-out/bin/bench-geom` on `intersectBlas` after Steps 1–2 to confirm
   `vcmpunordsd`/`vucomisd` NaN guards are gone and `vminsd`/`vmaxsd` + `vfmadd*sd` are emitted.
