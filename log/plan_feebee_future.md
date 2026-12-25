# Feebee — Future Enhancements (`plan_feebee_future.md`)

Deferred Feebee features and optimisations tracked for after the core Luca migration is complete.

---

## 1. Explicit `.emissive` Material Variant / Separate Emission Shader
- Currently `Material.unlit` serves as both unshaded surface color (matching Riley) and a diffuse light emitter in path-traced scenes.
- Future: Add an explicit `.emissive` variant or optional emission shader/multiplier on `Material` so surfaces can both scatter light and emit radiance independently.

## 2. `.multifield` Support in `.ray_trace` Mode
- Currently `RenderFormat.multifield` is supported on `.ray_cast` cameras (FE ground-truth field renders) and rejected on `.ray_trace` cameras with `error.MultifieldRequiresRayCast`.
- Future: Define spectral/multi-channel transport or auxiliary AOV output if `.multifield` is needed with `.ray_trace` cameras.

## 3. Optional Monte Carlo Sample / Firefly Clamping (`RayTraceOpts.sample_clamp`)
- In-memory radiance is unclamped by default (matching Riley and Luca's save-time `ScaleStrategy`).
- Future: Add optional `sample_clamp: ?F = null` on `RayTraceOpts` to suppress high-variance Monte Carlo fireflies before sample averaging.

## 4. Frame/Camera-Level `render_groups` Parallelisation
- Omitted from `RenderAdvancedOptions` initially because ray-level parallelisation scales well for `.ray_trace`.
- Future: Revisit `luca.rendergroups` if lightweight multi-frame/multi-camera `.ray_cast` workloads show Amdahl overhead from ray-only parallelisation.

## 5. Ray-Packet SIMD Traversal & Shading
- Coherent 4-ray / 8-ray packet traversal paired with `luca.shadereval.evalHitPacket` (`LocalShaderBuff(N)` + `luca.textureops.sampWide`/`sampLanes`).

## 6. Further BVH Layout & SIMD Optimisations
- Interleaved flat leaves in `bvh4_flat` for `quad4` (`Quad4LeafPack`) and 1–2 element curved leaves (`tri6`, `quad8`, `quad9`) to remove the `leaf_coords` pointer chase on leaf hits.
- Cache-aligned 64-byte `Fragment` struct in `tinycurvebvh.buildSubtreeBinnedSah` to close the remaining BVH build gap vs `tinybvh(c)`.
- Experimental AVX-512 8-wide `Bvh8` (`@Vector(8, f64)`) on Zen 4.
