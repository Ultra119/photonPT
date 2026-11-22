# Photon lighting redesign: historical `5f0a3e6` plan and diagnosis

> **Archived:** This document preserves the original pre-redesign diagnosis, target-pipeline blueprint, completed Phases 0–6 implementation plan, and initial `5f0a3e6` validation log moved out of [../lighting-redesign.md](../lighting-redesign.md). Every milestone below has since shipped (see [../lighting-redesign.md](../lighting-redesign.md) for current implementation status and acceptance criteria).

## Audit modules (`5f0a3e6`)

| Audit | Scope |
| --- | --- |
| [Pass graph, AOVs and host/composite audit](lighting-pipeline-5f0a3e6.md) | Execution order through final display, formats and sizes, Iris uniforms, synchronization, direct lighting, AO, SSR, LoD, forward translucency, volumetrics, scene TAA and exposure |
| [Raw transport and voxel audit](lighting-raw-transport-5f0a3e6.md) | Ray probabilities and energy, voxel producers and packing, coverage, emitter shapes, traversal counterexamples, GPU emitter index and MIS |
| [Temporal audit](lighting-temporal-5f0a3e6.md) | Jitter and sample registration, rejection and precision, history/parity, finite/kind semantics, moments and anti-lag |
| [Spatial reconstruction audit](lighting-reconstruction-5f0a3e6.md) | All four compute filter passes, hit-distance and variance contracts, geometry weights, joint upscale, edge and coverage policy |

## Historical diagnosis (`5f0a3e6`)

| Priority | Verified mechanism | Effect to measure in captured scenes |
| --- | --- | --- |
| P0 | **Finite block emitters discovered only by BSDF ray hits.** No area-light proposal or live irradiance cache; small-source hit probability falls roughly as `1/r²` (`1.26%` at 5 blocks to `0.0795%` at 20 blocks). | Sweep emitter distance at fixed camera distance; compare raw mean against area integration. |
| P0 | **Geometry and history registered to different sample locations.** Half/quarter full-pixel selection disagreed by half a framebuffer pixel with the unprojected center, and prior jitter was omitted on history lookup. | Replay identical samples with and without jitter; log mismatched receiver/depth taps at edges. |
| P0 | **Single bright observation could reset static history.** `deferred3_b` mutated accumulated RGB without updating moments; ray count, temporal evidence, and mean SE were conflated. | Inject intermittent fixed-mean signal and compare alpha, age, and RGB/variance before/after pass B. |
| P0 | **Spatial support and upsampling amplified sparse hits.** Rotating wide B/C disks varied on frozen history; 4-bit hit guide aliased misses and froze across EMA; D4 final fallback bypassed validation. | Replay frozen history through B/C and compare low-frequency residuals and cross-surface weights. |
| P0/P1 | **Missing support became different lighting.** Ray-limit, step-limit, volume exit, and sky miss were conflated; LoD/hand/forward branches lacked a shared validity contract. | Capture hit/miss/cap/unknown classifications across voxel and LoD boundaries. |

## Completed phased roadmap (`5f0a3e6` → shipped)

- **Phase 0 (Instrument and reproduce):** Added compile-time debug views (`GI_DEBUG_*`) and staged diagnostics across `rtgi_{trace,temporal,filter}.csh`, `d4_deferred_shading.fsh`, and `final.fsh`.
- **Phase 1 (Repair coordinates and validity — `ffebbb8`):** Added `rtgi_surface.glsl`, `rtgi_frame_state_img` parity/epoch/jitter records, bounded active rectangles, shared DDA bounds/finite checks, and removed `deferred3_b` history writeback.
- **Phase 2 (Fix the raw estimator):** Added `rtgi_emitter_marks_img` / `rtgi_emitter_index_img`, `rtgi_emitter_index.csh` (`deferred_a`–`_g`), `emitter_shape.glsl`, and `rtgi_emitters.glsl` with matched power MIS.
- **Phase 3 (Rebuild temporal statistics — `ffebbb8`):** Migrated temporal state to FP32 mean/statistics banks (`rtgi_accum_img`/`rtgi_history_img`, `rtgi_stats_{even,odd}_img`) and `RGBA32UI` guides (`rtgi_guide_{even,odd}_img`), with centered variance `V` and effective weight sum `Q`.
- **Phase 4 (Reconstruct stable diffuse — `ffebbb8`):** Rebuilt `rtgi_filter.csh` A–D as display-only scratch passes and updated `diffuse_lighting.glsl` to guide-compatible anchor reconstruction.
- **Phase 5 (Repair independent stage contracts):** Fixed I4–I14 cross-stage contracts (emission, fallback, histogram exposure, VL shadow comparison, refraction, DH/Voxy, SSR, BSDF, PCSS/SSRT) verified by `tools/shadercheck/stage_contracts_test.py`.
- **Phase 6 (Tune and release — `9879cef` + ReSTIR DI/GI + World Cache + STBN + 4-level occupancy + preset tiering):** Shipped ReSTIR DI, ReSTIR GI, World-Space Residual Radiance Cache, STBN, 4-level hierarchical empty-space skipping, and the `low`–`screenshot` quality tiers.

## Historical `5f0a3e6` compile sweep log

- WSL Ubuntu, Python 3 with NumPy and glslangValidator 16.2.0: `matrix_compute.py` reported **374 cases, 0 failures**; `voxel_packing_test.py` passed 1,000 round trips; scratch wrapper sweep passed **195 wrapper stages** across all three dimensions; `MC_VERSION=260300` smoke sweep passed **72 wrapper stages** including Intel/Vulkan and Colorwheel wrappers.
