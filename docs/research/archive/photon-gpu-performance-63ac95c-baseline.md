# Photon GPU performance baseline survey (`63ac95c`, pre-optimization)

> **Archived:** This file holds the pre-optimization `63ac95c` RX 6800 XT survey, reuse ablations, transport/scale sweeps, and the two completed optimization proposals (spatial reuse visibility reduction and hierarchical empty-space skipping) moved out of [../photon-gpu-performance.md](../photon-gpu-performance.md). For current post-optimization numbers and tiered preset benchmarks, see [../../PERFORMANCE_BENCHMARK.md](../../PERFORMANCE_BENCHMARK.md).

## Measurement setup (`63ac95c210b015ea3300c89778d29ae209d938c4`)

- **Hardware & Game:** Radeon RX 6800 XT, Ryzen 7 3700X, AMD OpenGL `26.11.2.261112`, Minecraft `26.3`, Iris `1.11.7+mc26.3`, Sodium `0.9.3-beta.1+mc26.3`, Viewfinder `2.1.4+26.3`.
- **Rendering:** `1920×1009`, FOV `63°`, `14` effective chunks, `Новый мир` clear noon, ticks frozen, half-scale GI, 1 ray, 2 bounces, `256×128×256` volume, emitter index, ReSTIR DI/GI and World Cache enabled, 4 contact AO rays, `2048²` shadow at 128m, SSR + VL on, TAAU off.
- **Scale of capture:** 28 planned variants across 7 camera views, 87 successful conditions, 10,032 profiled frames.

## Pre-optimization reference workloads (before shadow slowdown)

All values in ms/frame.

| View | Covered GPU | Trace | Reuse | Temporal + filters | Shadow draws | Deferred lighting |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coast | 22.81 | 6.03 | 11.87 | 0.43 | 1.21 | 1.18 |
| Canopy | 28.17 | 7.44 | 15.70 | 0.52 | 1.21 | 1.36 |
| Sky and leaves | 10.92 | 2.33 | 4.78 | 0.23 | 0.96 | 0.65 |
| Beach | 24.56 | 6.11 | 13.67 | 0.44 | 1.21 | 1.19 |

## Pre-optimization fresh-client reuse ablations

| Condition | Coast, total (trace / reuse) | Lava cave, total (trace / reuse) |
| --- | ---: | ---: |
| Reference | 23.04 (6.04 / 12.04) | 10.98 (3.61 / 3.09) |
| GI spatial and temporal reuse off | 12.72 (4.61 / 3.26) | 9.19 (3.38 / 1.53) |
| DI spatial and temporal reuse off | 16.58 (4.38 / 7.24) | 7.94 (2.31 / 1.38) |
| World cache off | 22.92 (5.99 / 11.98) | 10.84 (3.55 / 3.00) |
| All three off, emitter NEE kept | 7.19 (2.40 / —) | 5.89 (1.65 / —) |

Open-sky reference was `2.57 ms` covered (`0.04 ms` trace / `0.03 ms` reuse) at half scale and `3.17 ms` (`0.16 / 0.16 ms`) at native GI.

## Pre-optimization transport, scale, and coverage sweep

| Coast condition | Covered GPU | Trace | Reuse | Index build | Clear textures | Shadow draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference, ½ scale, one ray | 22.81 | 6.03 | 11.87 | 0.023 | 0.066 | 1.21 |
| ¼ scale, one ray, earlier pilot | 9.85 | 1.71 | 3.62 | 0.024 | 0.068 | 0.95 |
| ¼ scale, one ray, pressured | 28.33 | 1.69 | 3.63 | 0.023 | 0.078 | 15.77 |
| ½ scale, two rays, pressured | 43.78 | 8.11 | 11.98 | 0.024 | 0.068 | 15.86 |
| ½ scale, four rays, fresh client | 29.45 | 12.29 | 12.19 | 0.023 | 0.066 | 1.03 |
| Native, one ray, fresh client | 75.47 | 23.91 | 45.42 | 0.023 | 0.067 | 0.89 |
| Native, one ray, pressured | 90.13 | 23.87 | 44.96 | 0.023 | 0.068 | 13.72 |
| Native, two rays, earlier in survey | 83.34 | 32.29 | 45.01 | 0.024 | 0.064 | 1.31 |
| ½ scale with 0.75× TAAU, one ray | 14.58 | 3.59 | 6.76 | 0.023 | 0.076 | 0.96 |
| Native with 0.75× TAAU, one ray | 43.18 | 14.12 | 24.33 | 0.024 | 0.066 | 1.17 |
| 96×96×96 voxel volume, fresh client | 13.98 | 3.37 | 5.96 | 0.016 | 0.012 | 0.93 |
| 128×128×128 voxel volume | 17.77 | 4.36 | 8.76 | 0.017 | 0.014 | 1.18 |
| 384×128×384 voxel volume | 23.62 | 6.45 | 12.11 | 0.034 | 0.152 | 1.20 |
| 512×128×512 voxel volume, fresh client | 24.22 | 6.52 | 12.37 | 0.041 | 0.271 | 1.13 |
| DI, GI reuse and cache off, emitter NEE kept, pressured | 25.48 | 2.38 | — | 0.023 | 0.067 | 15.68 |
| DI, GI reuse, cache and emitter NEE off | 6.01 | 1.29 | — | — | 0.070 | 0.96 |

Key structural takeaways from the sweep:
- Reuse scaled with active GI receiver count (`4×` at native) rather than primary ray count (`RTGI_RAY_COUNT`).
- Bounce counts 1 / 2 / 3 took `5.10 / 6.04 / 6.78 ms` in coastal trace and `2.54 / 3.61 / 4.65 ms` in lava-cave trace.
- TAAU (`0.75×`) cut active trace/reuse work to `54–59%` while keeping full-viewport allocations.
- Raising volume size from `128` to `512` increased frame clear cost from `0.014` to `0.271 ms` while emitter index build remained `0.02–0.04 ms`.

## Completed engineering experiments (shipped post-`63ac95c`)

1. **Reduce visibility work and VGPR pressure in spatial reuse (`deferred1_b`):** Replaced DI/GI neighbor reservoir arrays with scalar counts + bitmasks, added 1-bit `tinted` flags to skip redundant final center visibility re-traces, added exact sample-geometry deduplication, skipped empty DI neighborhoods, reused center geometry in canonical MIS, and fused GI shift Jacobian with destination cosine.
2. **Accelerate empty-space visibility across `deferred1_a` and `deferred1_b`:** Packed 4-level (`32³ + 16³ + 8³ + 4³`) conservative occupancy masks into unused bits `8..17` of `rtgi_emitter_marks_img` with incremental DDA stepping. Combined with (1), Coast dropped from `23.04 → 15.20 ms` (`deferred1_b` `12.04 → 5.91 ms`, `-50.9%`) and Coast Native dropped from `75.47 → 46.99 ms` (`-37.7%`).
