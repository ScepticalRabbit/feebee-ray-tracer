# C++ Feebee Bugs & Discrepancies Log

This log records bugs or numerical quirks discovered in the C++ reference implementation
(`~/pyvale/src/pyvale/feebee/cpp/`) during the Stage 1 Zig port.

During Stage 1 (feature & correctness parity), Zig Feebee matches C++ Feebee's behaviour
verbatim unless explicitly approved otherwise. Fixes will be evaluated after parity is
established.

---

## 1. Sobol' `bounce_decision` uses scatter offset instead of decision offset

- **Location:** `~/pyvale/src/pyvale/feebee/cpp/rtsobolsampler.h` line 151
- **Code:**
  ```cpp
  static constexpr unsigned SOBOL_BOUNCE_OFF_DECISION = 0u;
  static constexpr unsigned SOBOL_BOUNCE_OFF_SCATTER = 1u;

  inline double bounce_decision(unsigned depth) const {
      return get(sobol_bounce_dim(depth) + SOBOL_BOUNCE_OFF_SCATTER);
  }
  ```
- **Issue:** `bounce_decision` adds `SOBOL_BOUNCE_OFF_SCATTER` (`+1`) instead of
  `SOBOL_BOUNCE_OFF_DECISION` (`+0`).
- **Impact:**
  1. Dimension `+0` of every bounce's 3-dimension block is unused.
  2. For diffuse bounces past `MAX_DEPTH / 2`, Russian roulette tests
     `u = dim(base + 3*d + 1) <= p`, and if the ray survives, `ray_diffuse` immediately
     reads `(dim(base + 3*d + 1), dim(base + 3*d + 2))` via `bounce_scatter`. The
     azimuth angle `r1 = 2 * pi * u` is therefore conditioned on `u <= p` and truncated
     to `[0, 2*pi*p]` instead of covering `[0, 2*pi)`.
- **Stage 1 action:** Replicated verbatim in Zig Feebee for C++ parity.

---

## 2. `intersect_bvh_quad9` adds `+ 1.0` to `eta` coordinate

- **Location:** `~/pyvale/src/pyvale/feebee/cpp/rtrayintersection.cpp` line 947
- **Code:**
  ```cpp
  EiLeafArray3d quad_coords = EiLeafArray3d::Zero();
  quad_coords.col(0) = xi_values;
  quad_coords.col(1) = eta_values + 1.0;
  ```
- **Issue:** `intersect_newton_solver<QUAD9>` already solves in `[-1, 1]^2`, and
  `overwrite_intersection_quad9` expects `eta` in `[-1, 1]`. Adding `1.0` shifts
  `eta` into `[0, 2]`, corrupting QUAD9 UV interpolation and Jacobian/angle-averaged
  shading normals.
- **Stage 1 action:** Replicated verbatim in Zig Feebee for C++ parity.

---

## 3. `intersect_bvh_quad4` uses `edges_left` instead of `edges_bottom` for `du`

- **Location:** `~/pyvale/src/pyvale/feebee/cpp/rtrayintersection.cpp` line 253
- **Code:**
  ```cpp
  EiLeafArray3d du = lerp_leaf(edges_left, edges_top, v_values);
  EiLeafArray3d dv = lerp_leaf(edges_left, edges_right, u_values);
  EiLeafMatrix3d geometric_normals = cross_rowwise_leaf(du.matrix(), dv.matrix());
  ```
- **Issue:** `du` interpolates between `edges_left` and `edges_top` instead of
  `edges_bottom` and `edges_top`. At `v = 0` (`u` near 0), `du` is parallel to `dv`
  (`edges_left`), producing a near-zero or distorted geometric normal (`normal_surface`).
- **Stage 1 action:** Replicated verbatim in Zig Feebee for C++ parity.

---

## 4. `ray_refractive` caches `scene_ri` and `rr_min_depth_dielectric` in function-local `static`s

- **Location:** `~/pyvale/src/pyvale/feebee/cpp/rtmaterials.h` lines 493 and 533
- **Code:**
  ```cpp
  static uint16_t RR_MIN_DEPTH_DIELECTRIC = materials::rr_min_depth_dielectric;
  ...
  static const double scene_ri = materials::scene_ri;
  ```
- **Issue:** Because both variables are `static`, they are initialised only on the first
  invocation of `ray_refractive<ObjectType>` in the process lifetime. Subsequent calls to
  `materials::set_scene_ri()` or `materials::set_dielectric_rr_depth()` are ignored by
  `ray_refractive` for the remainder of the process.
- **Stage 1 action:** Zig Feebee passes `scene_ri` and `min_refractive_depth` explicitly
  per render (no global state). For single-scene renders, behaviour is identical.

---

## 5. `ray_diffuse` Duff ONB discontinuity at `n_z == 0` (`copysign` sign-bit sensitivity)

- **Location:** `~/pyvale/src/pyvale/feebee/cpp/rtmaterials.cpp` line 46
- **Code:**
  ```cpp
  double sign = std::copysign(1.0, normal_shade.z());
  ```
- **Issue:** On flat diffuse faces whose analytical normal has `n_z = 0` (e.g. cubes rotated
  only about X or X/Z in `ex3b_elements` and `ex3g_dynamic`), floating-point rounding in the
  Jacobian cross product produces `±1e-18` or `±0.0`. Because `copysign(1.0, n_z)` has a
  step discontinuity at `0.0`, a 1-ULP sign-bit difference flips `sign` between `+1.0` and
  `-1.0`, rotating the tangent basis `(b1, b2)` by 180 degrees around the normal.
- **Impact:** Both orientations produce valid, unbiased cosine-weighted hemisphere samples,
  so the converged integral is unaffected, but individual low-SPP Sobol samples on `n_z = 0`
  faces can bounce in opposite azimuth directions across compilers/backends (yielding ~0.3%
  pixel outliers in `ex3g_dynamic` and ~2.2% in `ex3b_elements` with `MAE <= 5e-4`).
- **Stage 1 action:** Kept identical to C++ Feebee; full parity test uses `max_mae <= 1e-3`
  and `max_outlier_fraction <= 0.03` for `ex3b_elements` and `ex3g_dynamic`.
