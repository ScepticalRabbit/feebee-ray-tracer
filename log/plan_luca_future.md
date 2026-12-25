# Luca — Future Enhancements (`plan_luca_future.md`)

Deferred Luca improvements identified during the Feebee → Luca migration (not required for the initial switchover).

---

## 1. Ray-Packet Shader Evaluator (`shadereval.evalHitPacket`)
- Add a packet-wide evaluator alongside `evalHit` in `luca.shadereval` for coherent ray packets (e.g. 4 or 8 rays hitting the same element).
- Hoists per-element data once into `LocalShaderBuff(N)` and calls `textureops.sampWide` / `sampLanes` across the packet.

## 2. Unify Riley Scalar Shader Kernels onto `luca.shadereval` (Design B)
- Refactor Riley's `shaderkernels_scalar.zig` to call the same leaf-level scalar evaluation helpers as `luca.shadereval` (passing `&local_buf` instead of reading `NDArray` directly), eliminating duplicated scalar shader math between Riley and Feebee.
