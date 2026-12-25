# Riley — Future Shared Features from Luca (`plan_riley_future.md`)

Shared features being added to **Luca** (`~/luca-render/`) for Feebee that should be exposed in **Riley** (`~/riley-raster/`) when we next update Riley (deferred to minimise Riley churn during the Feebee migration).

---

## 1. Per-Element Constant Shader (`ElemShader` / `ElemInput`)
- Expose `luca.ElemInput` on `riley.api` and wire through `meshpipeline` / `shaderops` (compacted in `vis_orig_elem_inds` order just like `NodalPrepared`).
- Useful in Riley for flat per-element stress, strain, temperature, or element-ID ground-truth maps with zero shape-function interpolation cost.

## 2. Sobol / Monte Carlo Pixel Sampling (`luca.sobol`)
- Expose an optional pixel-sampling mode (`.grid` vs `.sobol`) using `luca.sobol` (Joe-Kuo 1024-D 52-bit Sobol generator moved from Feebee into Luca).
- Allows DIC UQ studies to compare regular `sub_sample × sub_sample` subpixel integration against quasi-Monte Carlo Sobol sampling (and stochastic PSF sampling).

## 3. Angle-Averaged Normals (`luca.NormalType.angle_avg`)
- Expose `.angle_avg` (Thürmer–Wüthrich interior-angle-weighted vertex normals) from `luca.normals` in Riley's normal preparation pipeline alongside `.none`, `.exact`, and `.avg`.
- Update `meshpipeline.zig` (`referenced_nodes_num` check using `normal_type.needsNodeAccumulation()`) and `c-riley.zig` (`normalTypeFromC`) to handle `.angle_avg`.

## 4. Shared 5-D Image Batch Buffer Helpers
- Switch Riley's `calcAllFramesImageDims` / output array validation / `fixedPrefixView` helpers in `riley.zig` to call Luca's lifted batch-buffer helpers ([plan_luca_now.md](./plan_luca_now.md#9-5-d-image-batch-buffer-helpers-imageopszig--sceneopszig)).
