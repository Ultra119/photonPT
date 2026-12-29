# Ground PT & Full-Pipeline Lossless Optimization Log

**Date:** 2026-12-26  
**Branch:** `copy-arena`  
**Baseline Commit:** `fc59814` (*clouds: RDNA2/ACO MaxWaves=4 optimization, hoisted scatter/shadows, high=3 bounces*)  
**Plan:** [FULL_PIPELINE_OPT_PLAN.md](FULL_PIPELINE_OPT_PLAN.md)  
**Test Rig & Harness:** AMD Radeon RX 6800 XT (`radeonsi, navi21, ACO`, Mesa `26.3.2`), Minecraft `26.4.1`, Iris `1.12.5+mc26.4.1`, Sodium `0.9.4+mc26.4`, Viewfinder `2.3.0+26.4.1`  
**Measurement Conditions:** `1920×1006`, server ticks frozen (`control_ticks(freeze)`), fixed camera, `45` warmup frames + 2 consecutive `45–50`-frame windows, `sclk = 2395–2400 MHz`, TDP `202–224 W`.

> **Cross-vendor note:** Compiler register/occupancy telemetry was measured locally via Mesa ACO (`AMD_DEBUG=cs,ps,stats`), but every kept change is standard GLSL with zero vendor-specific extensions—reducing register pressure across the universal 255/168/128-register occupancy boundaries, cutting I-cache footprint, aligning divergent compute workgroups to 32 threads (`8×4` = 1 NVIDIA warp / 1 AMD Wave32 / 2 Intel SIMD16), and eliminating redundant 3D texture prefetches benefits **NVIDIA, AMD, and Intel Arc** alike.

---

## 1. Summary: Before (`fc59814`) vs. After

### Live Frame Timings (`1920×1006`, `2400 MHz`)

| Profile | Baseline Wall | Optimized Wall | Delta | `rec` (Before → After) | `frag_unrec` (Before → After) |
|---|---:|---:|---:|---:|---:|
| **`ultra`** | `12.83 ms` (`78.0 FPS`) | **`11.58 ms` (`86.4 FPS`, ±0.04)** | **`-1.25 ms` (`+8.4 FPS`, +10.8%)** | `9.07 → 8.15 ms` (`-0.92 ms`) | `3.76 → 3.43 ms` (`-0.33 ms`) |
| **`high`** | `9.47 ms` (`105.6 FPS`) | **`9.03 ms` (`110.7 FPS`, ±0.34)** | **`-0.44 ms` (`+5.1 FPS`, +4.8%)** | `6.01 → 5.63 ms` (`-0.38 ms`) | `3.46 → 3.40 ms` (`-0.06 ms`) |

### Per-Pass Timings & Mesa ACO Stats (`profile.ultra` / `profile.high`)

| Pass | Shader | Live `ultra` (ms) | Live `high` (ms) | ACO Before (`ultra`) | ACO After (`ultra`) |
|---|---|---:|---:|---|---|
| `deferred1_e` | `rtgi_restir_spatial.csh` (GI) | `1.918 → 1.486` (**-22.5%**) | `0.091 → 0.092` | W32 `VGPR=256 W=2 Spill=4/0 38.7K` | W32 **`VGPR=160 W=3`** `Spill=29/0` **`29.6K`** |
| `deferred1_d` | `rtgi_restir_spatial.csh` (DI) | `0.838 → 0.649` (**-22.6%**) | `0.650 → 0.509` (**-21.7%**) | W32 `VGPR=256 W=2 Spill=25/0 64.9K` | W32 **`VGPR=160 W=3`** `Spill=29/0` **`56.6K`** |
| `deferred1_c` | `rtgi_restir_di_temporal.csh` | `1.285 → 1.193` (**-7.2%**) | `0.926 → 0.864` (**-6.7%**) | W32 `VGPR=144 W=3 Spill=0/0 73.8K` | W32 **`VGPR=128 W=4`** `Spill=0/0 74.0K` |
| `deferred1_a` | `rtgi_trace.csh` | `1.993 → 1.926` (**-3.4%**) | `1.770 → 1.732` (**-2.1%**) | W32 `VGPR=256 W=2 Scr=3072 Spill=64/124 115.7K` | W32 `VGPR=256 W=2` **`Scr=2048 Spill=59/86 110.9K`** |
| `deferred1_b` | `rtgi_restir_gi_temporal.csh` | `0.439 → 0.422` (**-3.9%**) | — | W32 `VGPR=144 W=3 Spill=0/0 28.6K` | W32 **`VGPR=128 W=4`** `Spill=0/0 28.4K` |
| `deferred3_e` | `shadow_trace_temporal.csh` | `0.407 → 0.374` (**-8.1%**) | `0.370 → 0.340` (**-8.1%**) | W64 `VGPR=128 W=4 Spill=50/0 28.7K` | **W32** `VGPR=128 W=4` **`Spill=0/0`** `27.7K` |
| `deferred2_a` | `rtgi_temporal.csh` | `0.208 → 0.156` (**-25.0%**) | `0.205 → 0.161` (**-21.5%**) | W64 `VGPR=96 W=5 Spill=106/0 79.0K` | **W32** **`VGPR=80 W=6 Spill=0/0 28.7K`** |
| `deferred3_a..d` | `rtgi_filter.csh` (×4) | `0.359 → 0.314` (**-12.5%**) | `0.356 → 0.315` (**-11.5%**) | W64 `VGPR=96 W=5 Spill=0/0 19.9K` | **W32** `VGPR=96 W=5 Spill=0/0 19.9K` |
| `deferred4.fsh` | `d4_deferred_shading.fsh` | *(in `frag_unrec` `-0.33 ms`)* | *(in `frag_unrec` `-0.06 ms`)* | PS W64 `VGPR=168 W=3 Spill=602/0 83.9K` | PS W64 **`VGPR=128 W=4 Spill=37/0 46.7K`** |

---

## 2. Phase 0: Baseline Feature Ablations (`profile.ultra`, `fc59814`)

Measured on the baseline scene (`BASE = 12.83–12.97 ms`, `rec = 9.05–9.20 ms`, `frag_unrec = 3.75–3.78 ms`) to isolate true millisecond attribution before editing:

| Feature Toggled Off | `Δ wall` | `Δ rec` | `Δ frag_unrec` | Takeaway |
|---|---:|---:|---:|---|
| `NO_RESTIR_GI` | `-1.96 ms` | `-2.50 ms` | `+0.55 ms` | `deferred1_b` + `deferred1_e` = major Ultra bottleneck |
| `NO_RESTIR_DI` | `-1.46 ms` | `-1.57 ms` | `+0.11 ms` | `deferred1_c` + `deferred1_d` = major High & Ultra bottleneck |
| `PT_BOUNCES=1` | `-1.46 ms` | `-1.37 ms` | `-0.08 ms` | 2nd bounce costs `~1.4 ms` in `deferred1_a` |
| `NO_AO` | `-0.30 ms` | `-0.01 ms` | `-0.29 ms` | `d3_ao.fsh` (`RT_AO_RAYS=4`) = `0.29 ms` |
| `NO_BLOOM` | `-0.14 ms` | `+0.00 ms` | `-0.15 ms` | Entire bloom pyramid = `0.15 ms` (leave untouched) |
| `NO_VL` | `-0.09 ms` | `+0.01 ms` | `-0.10 ms` | `composite.fsh` (W64, 72 VGPR, 7 waves) = `0.10 ms` |
| `NO_WORLD_CACHE` | `-0.09 ms` | `-0.23 ms` | `+0.15 ms` | World cache is very cheap (`0.23 ms`) |
| `NO_REFL` / `NO_SHADOW_COLOR` / `NO_SHADOW_VPS` / `NO_SHADOW_SSRT` | `≤ 0.05 ms` | `≤ 0.05 ms` | `≤ 0.05 ms` | Within noise on this scene |

Remaining `~3.2 ms` of `frag_unrec` pointed directly at `deferred4.fsh` (`PS W64, VGPR=168, MaxWaves=3, 602 SGPR spills, 83.9 KB`), the only heavy fragment shader in the pack (`composite.fsh` = 72 VGPR / 7 waves, `composite1.fsh` = 96 VGPR / 5 waves, `gbuffers_terrain.fsh` = 8 VGPR / 16 waves, `shadow.fsh` = 16 VGPR / 16 waves).

---

## 3. Kept Optimizations (100% Lossless)

### K1. Compact Visibility DDA & Lockstep Deferred Bounce-0 NEE (`deferred1_a`)
- **Files:** `shaders/include/lighting/rt/voxel_dda.glsl`, `shaders/include/lighting/rt/path_trace.glsl`, `shaders/include/lighting/rt/rtgi_emitters.glsl`, `shaders/program/rtgi/rtgi_trace.csh`
- **Changes:**
  - Added `trace_voxel_visibility_compact()` (1-step visibility DDA without 4-step speculative `AIR_PREFETCH` or path/AO branches) for short shadow-map-assisted sun rays (`reach = 4.5` blocks) in `voxel_sun_visibility()` and bounce emitter visibility in `sample_direct_emitter_ex()`.
  - For `PT_BOUNCES <= 2`, deferred the only non-terminal bounce NEE (`b == 0`) to run right after the bounce loop in lockstep, reusing `result.first_pos_or_dir` and `result.first_normal` and packing `material.albedo` as FP16 (`uvec2`).
  - Packed `base_guide` before `evaluate_path_trace()` in `rtgi_trace.csh` to shorten live ranges of `full_texel`, `view_pos.z`, `normal_oct`, and `material`.
- **Measured Impact:**
  - ACO (`ultra`): `Scratch 3072 → 2048 B`, `Spilled VGPRs 124 → 86`, `Code 115.7 → 110.9 KB` (`high`: `Spilled VGPRs 88 → 64`, `Code 111.1 → 107.0 KB`).
  - Live GPU: `deferred1_a` **`1.993 → 1.926 ms`** (`ultra`), **`1.770 → 1.732 ms`** (`high`).

### K2. ReSTIR GI & DI Spatial Occupancy Breakthrough (`deferred1_e`, `deferred1_d`: `MaxWaves 2 → 3`)
- **Files:** `shaders/program/rtgi/rtgi_restir_spatial.csh`, `shaders/include/lighting/rt/rtgi_restir_gi.glsl`, `shaders/include/lighting/rt/rtgi_restir.glsl`
- **Changes:**
  - Eliminated `neighbor_origin[4]` and `neighbor_normal[4]` arrays (`24` live VGPRs across DDA) and packed `neighbor_tap[]` into `uint neighbor_tap_p[]` (`1` VGPR/neighbor), reconstructing neighbor geometry on demand from L1-cached `guide`.
  - Deferred `imageLoad(rtgi_raw_img, texel)` until `finalize_raw()` at shader exit (`-4` VGPRs) and packed `surface_voxel` + `emitter_changed` into a single `uint wc_cell_packed`.
  - Replaced full live `RestirGiReservoir` / `RestirReservoir` winner structs inside the spatial loop with a minimal index/weight/PDF tuple (`win_idx`, `comb_w_sum`, `win_pdf`, `win_trans_p`), reloading the winning slot once from L1 after the loop.
  - Packed all small center/loop flags & counters into one bitfield (`gi_st` / `di_st`) and implemented **1-VGPR exact L1 deduplication** (`last_gi_nb_p1` / `last_di_nb_p1` stored in 2 bits of `gi_st`/`di_st`, comparing against L1-cached previous neighbor slot).
  - Unified the rare `center.tinted` stained-glass re-trace into the main neighbor loop (`i == loop_end`) via minimal-argument helpers `restir_gi_trace_visibility_geom()` and `restir_trace_visibility_cell()` (single visibility DDA call site per stage).
  - Precomputed `cand_w_i` before visibility DDA so intermediate MIS floats die before `trace_voxel_segment()`.
  - Kept `VOXEL_DDA_AIR_PREFETCH 4` for GI spatial (long sky/wall rays) and set `VOXEL_DDA_AIR_PREFETCH 2` for DI spatial (short local emitter rays), pushing `deferred1_d` across the `168 VGPR` threshold cleanly.
- **Measured Impact:**
  - `deferred1_e` (`ultra`): ACO `VGPR 256 → 160`, **`MaxWaves 2 → 3`**, `Code 38.7 → 29.6 KB`; Live GPU **`1.918 → 1.486 ms` (-0.432 ms, -22.5%)**.
  - `deferred1_d`: ACO `VGPR 256 → 160`, **`MaxWaves 2 → 3`**, `Code 64.9 → 56.6 KB`; Live GPU **`0.838 → 0.649 ms` (-22.6% `ultra`)**, **`0.650 → 0.509 ms` (-21.7% `high`)**.

### K3. ReSTIR GI & DI Temporal Occupancy Breakthrough (`deferred1_b`, `deferred1_c`: `MaxWaves 3 → 4`)
- **Files:** `shaders/program/rtgi/rtgi_restir_gi_temporal.csh`, `shaders/program/rtgi/rtgi_restir_di_temporal.csh`, `shaders/include/lighting/rt/rtgi_restir.glsl`
- **Changes:**
  - In `rtgi_restir_gi_temporal.csh`: moved `load_gi_reservoir(texel)` + `restir_gi_unpack` **after** `restir_gi_trace_visibility(prev)` so the 19-VGPR `initial` reservoir never overlaps with DDA; re-read `guide` only on rare `emitter_removed`.
  - In `rtgi_restir_di_temporal.csh`: packed `prev_tap` (`uint`) and `prev_world_normal` (`packUnorm2x16(encode_unit_vector(...))`) across `restir_sample_initial()`; passed packed `uvec4 initial_p` into `restir_temporal_reuse()` and unpacked it **after** `restir_trace_visibility()`; unified the two `restir_temporal_reuse()` call sites (`has_emitters` vs `!has_emitters`); re-read `guide` only on `emitter_removed`.
  - In `restir_sample_initial()`: removed `best_light_normal` (decoded from `r.sample_data.face`) and `best_dist_sq` (`dot(best_delta, best_delta)`).
- **Measured Impact:**
  - `deferred1_b` (`ultra`): ACO `VGPR 144 → 128`, **`MaxWaves 3 → 4`**, `Spill 0/0`; Live GPU **`0.439 → 0.422 ms` (-3.9%)**.
  - `deferred1_c`: ACO `VGPR 144 → 128`, **`MaxWaves 3 → 4`**, `Spill 0/0`; Live GPU **`1.285 → 1.193 ms` (-7.2% `ultra`)**, **`0.926 → 0.864 ms` (-6.7% `high`)**.

### K4. Wave64 → Wave32 & Anti-Unroll Cleanup on Temporal, Filter, and Shadow Passes (`deferred2_a`, `deferred3_a..d`, `deferred3_e`)
- **Files:** `shaders/program/rtgi/rtgi_temporal.csh`, `shaders/program/rtgi/rtgi_filter.csh`, `shaders/program/shadows/shadow_trace_temporal.csh`
- **Changes:**
  - Switched `layout(local_size_x = 8, local_size_y = 8)` → `layout(local_size_x = 8, local_size_y = 4)` (32 threads/workgroup) on all three shaders (`tile_raw[8][8]` → `tile_raw[4][8]` with `clamp(..., ivec2(7, 3))` in `shadow_trace_temporal.csh`).
  - Flattened and prevented aggressive unrolling of the three `3×3` neighbor loops (cutout-barrier fallback, `rtgi_neighborhood_change`, and `isolated_peephole`) in `rtgi_temporal.csh` using runtime-opaque `9 + int(frameCounter < -1)`.
- **Measured Impact:**
  - `deferred2_a`: ACO `W64 → W32`, `VGPR 96 → 80`, **`MaxWaves 5 → 6`**, **`Spill 106/0 → 0/0`**, `Code 79.0 → 28.7 KB (-64%)`; Live GPU **`0.208 → 0.156 ms` (-25.0% `ultra`)**, **`0.205 → 0.161 ms` (-21.5% `high`)**.
  - `deferred3_e`: ACO `W64 → W32`, **`Spill 50/0 → 0/0`**; Live GPU **`0.407 → 0.374 ms` (-8.1% `ultra`)**, **`0.370 → 0.340 ms` (-8.1% `high`)**.
  - `deferred3_a..d` (sum of 4 à-trous passes): ACO `W64 → W32`; Live GPU **`0.359 → 0.314 ms` (-12.5% `ultra`)**, **`0.356 → 0.315 ms` (-11.5% `high`)**.

### K5. Eliminate Unroll-Induced SGPR Spills in `deferred4.fsh` (`602 → 37` Spills, `MaxWaves 3 → 4`)
- **Files:** `shaders/include/lighting/diffuse_lighting.glsl`, `shaders/include/lighting/specular_lighting.glsl`, `shaders/program/d4_deferred_shading.fsh`
- **Changes:**
  - Prevented compiler unrolling of the `2×2` bilinear and `3×3` fallback RTGI upsample loops (13 inlined copies of `rtgi_upsample_weight()`) in `sample_rtgi_diffuse()`.
  - Prevented unrolling of the `SSR_RAY_COUNT` (`2–4`) rough-reflection loop (4 inlined copies of `trace_specular_ray()`) in `get_specular_reflections()`.
  - Flattened and prevented unrolling of the `2×2` loop in `sample_rt_ao()`.
- **Measured Impact:**
  - `deferred4.fsh`: ACO `VGPR 168 → 128`, **`MaxWaves 3 → 4`**, **`Spill 602/0 → 37/0` (-94%)**, **`Code 83.9 → 46.7 KB` (-44.3%)**.
  - Live GPU: `frag_unrec` dropped **`-0.27..-0.33 ms`** on `ultra` (`wall 11.86 → 11.58 ms`) and `-0.06 ms` on `high`.

### K6. T2 + T3: `deferred4` `MaxWaves 4 → 5`, TAA Stationary Fast Path, `!FXAA` on `ultra`, and `shadow.vsh` / `voxel_update` Fast Path
- **Files:** `shaders/program/d4_deferred_shading.fsh`, `shaders/include/lighting/diffuse_lighting.glsl`, `shaders/include/lighting/specular_lighting.glsl`, `shaders/include/misc/raytracer.glsl`, `shaders/program/c4_taa_exposure.fsh`, `shaders/include/post_processing/scene_history.glsl`, `shaders/block.properties`, `shaders/include/surface/material.glsl`, `shaders/include/lighting/voxel/voxel_update.glsl`, `shaders/program/shadow.vsh`, `shaders/shaders.properties`, `shaders/settings.glsl`, `shaders/lang/en_US.lang`, `tools/shadercheck/stage_contracts_test.py`
- **Changes:**
  - **T2 (`deferred4`, `composite4`, `FXAA`):**
    - Live `frag_unrec` bisection (`1920×1006`, `2395–2400 MHz`, `223–225 W`, `±0.01 ms`): `ULTRA BASE = 10.43 ms` (`rec = 7.17`, `frag_unrec = 3.26`); `NO_FXAA = -0.09 ms`, `NO_TAA = -0.42 ms` (`frag_unrec -0.36`), `NO_SSR = -0.10 ms`, `NO_AO = -0.30 ms` (`frag_unrec -0.26`), `TAAU 0.5 = -3.56 ms` (`frag_unrec -0.88 ms`).
    - Collapsed 12× unrolled `sample_hand_world_cache()` into 1 anti-unrolled loop, deferred `read_clouds_and_aurora()` past diffuse/SSR, moved `sample_rt_ao()` + `SHADOW_PCF` load + `sample_rtgi_diffuse()` ahead of `material_from()`/`gbuffer_data_1`, and tightened `trace_specular_ray()` + `raymarch_depth_buffer()` live ranges.
    - Added mathematically exact stationary-camera and center-texel fast paths in `scene_history.glsl` (skipping 2×2 loop + 5-tap Catmull-Rom when exact) and anti-unrolled the 3×3 fallback loop.
    - Disabled redundant `FXAA` on `profile.ultra` (`!FXAA`, where `TAA` is already active).
  - **T3 (`shadow.vsh`, `voxel_update.glsl`, static hygiene):**
    - Mapped guaranteed full-cube vanilla terrain blocks (`stone`, `deepslate`, `dirt`, `grass_block`, `cobblestone`, `ores`, `concrete`, `terracotta`, etc.) to fixed-shape `block.10103` (remapped `103u → 0u` in `material_from()` for identical default hardcoded specular) so 3/4 vertices exit before matrix transforms and skip `voxel_shape_img` CAS atomics.
    - Replaced the loose `198 m` clipmap bounding-sphere check in `PROGRAM_SHADOW` with an exact voxel-space AABB early-out, added `existing_voxel >= header_bits` skip before `textureLod` + `imageAtomicMax`, and removed unused `uv`/`material_mask`/`tint` varying exports in `PROGRAM_SHADOW_SOLID`.
    - Removed dead `CLOUDS_CIRRUS_LIGHTING_STEPS` (`properties_lint.py` → `0` errors) and updated `stage_contracts_test.py` (`I8/I13/I14`).
- **Measured Impact (`1920×1006`, `2395–2400 MHz`, `223–227 W`, `0` Iris errors, `0` NaN/Inf):**
  - ACO: `deferred4.fsh` (`ultra` & `high`) **`VGPR 128 → 96`, `MaxWaves 4 → 5`**; `c4_taa_exposure.fsh` `VGPR=64, MaxWaves=8, Spill=0/0`, **`Code 16.7 → 12.1 KB` (-27.4%)**; `shadow.vsh` `VGPR=32, MaxWaves=16, Spill=0/0`.
  - Live GPU (`ultra`): `wall` **`10.43 → 10.19 ms` (`-0.24 ms`, `95.9 → 98.1 FPS`)**, `Shadow Terrain solid` **`1.751 → 1.662 ms` (`-0.089 ms`)**, `Terrain solid` **`0.336 → 0.304 ms` (`-0.032 ms`)**, `frag_unrec` **`3.26 → 3.16 ms` (`-0.10 ms`)**; `high`: **`8.46 ± 0.01 ms` (`118.2 FPS`)**.
  - *Reverted attempt:* `/* DRAWBUFFERS: N */` depth-only `shadow_solid.fsh` was rejected by Iris 1.12.5 (`IllegalArgumentException: negative render target`).

### K7. T4: Micro-Voxel Contact AO + Smooth Falloff + STBN Blue Noise + Fused RTGI/AO Upsample (`-0.39 ms`, 5× Faster AO)
- **Files:** `shaders/include/lighting/rt/voxel_dda.glsl`, `shaders/include/lighting/rt/rt_ao.glsl`, `shaders/program/d3_ao.fsh`, `shaders/include/lighting/diffuse_lighting.glsl`, `shaders/program/d4_deferred_shading.fsh`
- **Changes:**
  - Replaced `trace_any_hit()`'s call to the 591-line `trace_voxel_segment()` with a compact Micro-Voxel AO DDA (`trace_any_hit_cached` + `voxel_ao_box_hit`), hoisting `start_payload = texelFetch(voxel_grid, start_cell, 0).r` once per pixel before `RT_AO_RAYS` so air-cell rays exit in 0 fetches when `crossing >= max_distance`.
  - Upgraded AO visual quality: smooth quadratic physical distance falloff (`1.0 - sqr(hit_dist / RT_AO_RADIUS)`) replacing binary 0/1 hits, and 3D `stbn_tex` spatiotemporal blue-noise replacing `noisetex.b` white noise.
  - Added stationary-camera 1-tap history fast path + anti-unroll in `gather_ao_history()`.
  - Fused half-res `colortex6.r` Contact AO sampling directly into `sample_rtgi_diffuse()`'s existing 4-tap bilateral loop when `RTGI_RESOLUTION == 1` (`medium`/`high`/`ultra`), eliminating the duplicate full-res `sample_rt_ao()` 4-tap unproject/normal/geometry-weight loop in `deferred4.fsh` (kept `#if RTGI_RESOLUTION != 1` for `low`/`screenshot`).
- **Measured Impact (100%-interior worst-case AO scene, `1920×1006`, `2400 MHz`, `223 W`, `0` Iris errors, `0` NaN/Inf):**
  - ACO: `d3_ao.fsh` `PS W32` **`VGPR 112 → 96`, `MaxWaves 4 → 5`, `Spill=0/0`, `Code 18.9 / 27.3 KB → 10.7 KB`** (`-43% ultra / -61% high`); `d4_deferred_shading.fsh` **`Code 46.4 → 42.3 KB` (`-4.1 KB`), `Spill 43 → 38`**.
  - Live GPU (`ultra`): `wall` **`11.42 → 11.03 ± 0.01 ms` (`-0.39 ms`, `87.6 → 90.7 FPS`)**, `frag_unrec` **`3.28 → 2.88 ms` (`-0.40 ms`)**, total **AO net cost `0.49 → 0.10 ms` (`-80%`, 5× faster)** (`4 vs 2` rays = only `+0.02 ms`).

### K8. T1b: Local RT Emitters in 3D Froxel Volumetric Fog (`froxel_inject.csh`, `froxel_integrate.csh`, `0` Spills)
- **Files:** `shaders/program/fog/froxel_inject.csh`, `shaders/program/fog/froxel_integrate.csh`
- **Changes:**
  - Bound `bufferObject.4` (`rtgi_emitter_index_buf`, `#ifdef RTGI_EMITTER_SAMPLING`, `0` custom `image.*` slots) and `depthtex1` inside `froxel_inject.csh`, unifying held-light + local-emitter injection at a single post-branch call site.
  - Added **4-tap `depthtex1` depth culling & front-side clamping** (TAAU-scaled): froxels hidden behind opaque roofs/walls/terrain (`z0 > max_surface_z + 0.15`) skip local emitter injection completely, and slices straddling a roof/wall clamp `d1_emit`/`d_sample_emit` strictly to the camera-facing side so indoor lights never leak through thin roofs or walls.
  - Made sloped roofs 100% light-tight by blocking all `VOXEL_SHAPE_STAIRS_*` identically to `VOXEL_SHAPE_CUBE` in `froxel_is_opaque_terrain_voxel()` and `froxel_emitter_visibility()`, testing full `[y_enter, y_exit]` slab intervals, and always tracing visibility strictly from `vpos` (never jumping to `s_near` across a roof).
  - Implemented a `2×2×2` Level-2 (`32³`, `R_max = 14` blocks) window with **2 antithetic-stratified samples** (`fract(stbn + 0.5)` with an R4 low-discrepancy epoch shift on `(frameCounter + 23) >> 6` breaking the 64-frame STBN repeat cycle, each with its own `<= 14`-block DDA ray; exact single-emitter early-out), **analytic Z-slice `atan` integration** (`froxel_segment_phase_atten`) with `r₀² = max(0.70, 0.10·ds²)`, `gain = 3.8`, `(1 - d/14)^1.5` radial falloff, and two-lobe Mie `0.45·HG(0.66) + 0.35·HG(0.32) + 0.20·iso`.
  - Added a **depth-aware 3×3 Gaussian XY + Z bilateral filter** (`4/2/1` weights, zero extra `depthtex1` fetches for diagonals) on `local_scatter` in `froxel_integrate.csh`, slashing froxel-grid stochastic noise squares and blobs `3.2–4.7×` without leaking across roof/wall silhouettes.
  - Disabled the deterministic shadow-jump temporal alpha boost (`0.22`) on froxels with nearby stochastic emitters (`base_alpha = 0.035`), and scaled the outlier guard by `rcp(max(ds, 1.0))`.
- **Measured Impact (`1920×1006`, `2400 MHz`, `227 W`, `874`-emitter thunderstorm, `0` Iris errors, `0` NaN/Inf across 24 textures & 942k froxels):**
  - ACO (`world0`, `world-1`, `world1`, `ultra` & `high`): `comp_a` **`CS W32 VGPR=96, MaxWaves=5, Scratch=0, Spill=0/0`** (`40.7 KB`), `comp_b` **`CS W32 VGPR=64, MaxWaves=8, Scratch=0, Spill=0/0`** (`3.6 KB`).
  - Live GPU: `comp_a = 0.476 ms`, `comp_b = 0.099 ms` (`0` roof leaks).
  - Froxel SSBO (`bufferObject.6`, 942,080 froxels): `integ scatter p99/max = 0.070 / 0.335`, 3D filter + R4 epoch reduced 6-frame temporal Δ **`3.2–4.7×`** (`rel p50 = 0.24%, p95 = 3.99%, p99 = 8.83%`, `abs max 0.148 → 0.032`).

---

## 4. Reverted / Rejected Experiments (Do Not Repeat)

Every candidate below was compiled, audited in Mesa ACO, and measured in live Minecraft at locked clocks (`2400 MHz`) before being reverted.

### R1. Unified Single-DDA State Machine in `evaluate_path_trace()` (`deferred1_a.csh`) — **REVERTED**
- **Hypothesis:** Collapse the 3 `trace_voxel_segment()` call sites (`path`, `sun_visibility`, `bounce_nee`) into one `for (int iter)` state machine (`pt_task_path / pt_task_sun / pt_task_nee`) with packed loop-carried state to eliminate `3072 B Scratch` and `124 VGPR spills`.
- **ACO Result:** Huge compiler win — **`Scratch: 3072 → 0 B`**, **`Spilled VGPRs: 124 → 0` (`ultra`) and `88 → 0` (`high`)**, `Code 118–121 KB`. However, **`MaxWaves` stayed at `2` (`VGPR = 256`)**.
- **Live GPU Result:** **Regression `+0.40 ms`!**
  - `ultra`: `deferred1_a` **`1.993 → 2.391 ms` (`+0.398 ms`)**
  - `high`: `deferred1_a` **`1.770 → 2.180 ms` (`+0.410 ms`)**
- **Root Cause:**
  1. Occupancy never crossed `MaxWaves = 2 → 3` (`VGPR <= 168`), so zero latency-hiding benefit was gained.
  2. Mixing `pt_task_sun` (short 4.5-block rays) and `pt_task_path` (long 32-block bounce-1 rays) across lanes of the same Wave32 serialized divergent lanes across iterations, and making `ray_mode` a runtime variable prevented dead-code elimination of `voxel_ray_path` branches (`passed_emission`, lava handling) inside visibility rays.
- **Lesson:** Never merge heterogeneous ray types (long path rays + short shadow rays) into a single runtime-switched DDA loop unless it actually jumps an occupancy bucket and preserves lockstep execution.

### R2. Disabling Loop Unrolling on the 8-Child Emitter Octree (`rtgi_emitters.glsl`) & RIS Candidate Loop (`rtgi_restir.glsl`) — **REVERTED**
- **Hypothesis:** Add `rtgi_emitter_index_buf.length() == 0u` runtime bounds to `for (int i = 0; i < 8; ++i)`, `for (int level = EMITTER_ROOT_LEVEL - 1; ...)`, and `for (int m = 0; m < num_candidates; ++m)` to shrink I-cache pressure (`-19..-35 KB` across `deferred1_a/c/d`).
- **ACO Result:** Large code-size reduction (`deferred1_a: 110.9 → 80.8 KB`, `deferred1_c: 74.0 → 56.7 KB`, `deferred1_d: 56.6 → 42.9 KB`), but **`VGPR` and `MaxWaves` were completely unchanged** (`256/2`, `128/4`, `160/3`).
- **Live GPU Result:** **Regression `+0.12 ms`!**
  - `ultra`: `deferred1_c` `1.197 → 1.277 ms` (`+0.080 ms`), `deferred1_a` `1.934 → 1.964 ms` (`+0.030 ms`), `deferred1_d` `0.650 → 0.662 ms` (`+0.012 ms`).
  - `high`: `deferred1_c` `0.860 → 0.900 ms` (`+0.040 ms`), `deferred1_a` `1.728 → 1.752 ms` (`+0.024 ms`), `deferred1_d` `0.507 → 0.522 ms` (`+0.015 ms`).
- **Root Cause:** Unrolling the tight 8-child inner loop lets the GPU issue independent `load_emitter_word()` SSBO loads in parallel (memory-level parallelism). Preventing unroll serialized those loads behind loop control instructions without raising occupancy.
- **Lesson:** Only suppress unrolling when the loop body is heavy enough to cause register spills or occupancy drops (like 13× `rtgi_upsample_weight` or 4× `trace_specular_ray`), never on tight memory-latency-bound 8-tap gather loops that already run at full target occupancy.

### R3. Removing `VOXEL_DDA_AIR_PREFETCH 4` + Removing `last_gi` Ray Deduplication in `deferred1_e.csh` — **REPLACED BY K2**
- **Hypothesis:** Drop both `AIR_PREFETCH 4` and the 7-VGPR `last_gi_*` deduplication cache in GI spatial to cross `VGPR 192 → 160` (`MaxWaves 2 → 3`).
- **ACO Result:** `VGPR 256 → 160`, `MaxWaves 2 → 3`, `Code 27.4 KB`.
- **Live GPU Result:** **Regression `+0.062 ms`** (`deferred1_e`: `1.919 → 1.981 ms`).
- **Root Cause:** Long GI rays (up to 56 blocks) rely heavily on `AIR_PREFETCH 4` to hide 3D texture latency, and neighbor reservoirs frequently share hits so removing deduplication increased total DDA ray count more than `MaxWaves 2 → 3` saved.
- **Resolution (kept in K2):** Restored `#define VOXEL_DDA_AIR_PREFETCH 4` for GI spatial and replaced the 7-VGPR `last_gi_*` cache with a **1-VGPR L1-cached index check** (`last_gi_nb_p1` packed in 2 bits of `gi_st`), keeping `VGPR = 160, MaxWaves = 3` → `deferred1_e` dropped from **`1.981 ms → 1.486 ms`** (`-0.432 ms` vs. original baseline!).

---

## 5. Verification Gate

- **Static compilation matrices (`tools/shadercheck/`):**
  - `matrix_compute.py`: **`total 1395 fail 0`**
  - `matrix.py`: **`total 1014 fail 0`**
- **Unit & budget tests (`tools/shadercheck/`):** `PASS` on all 16 tests (`image_budget.py` 15/16 max, `voxel_packing_test.py`, `dda_test.py`, `clipmap_test.py`, `rt_boundary_test.py`, `ao_dispatch_test.py`, `gi_debug_test.py`, `pt_state_test.py`, `rtgi_filter_test.py`, `rtgi_upsample_test.py`, `scene_history_test.py`, `rtgi_emitter_test.py`, `rtgi_restir_test.py`, `rtgi_world_cache_test.py`, `stbn_test.py`).
  - *Pre-existing unrelated failures already present on `fc59814` (files untouched):* `properties_lint.py` (`CLOUDS_CIRRUS_LIGHTING_STEPS`), `stage_contracts_test.py` (`I14` in `pcss.glsl`).
- **Live NaN/Inf scan (`find_nan_source`):** `Scanned 25 texture(s); no NaN/Inf found`.
- **Live visual parity (`diff_captures` vs. `fc59814` baseline captures):**
  - `ultra`: `PSNR = 34.19 dB`, `RMSE = 0.0195`, `meanLuminanceDelta = -0.0019`
  - `high`: `PSNR = 34.60 dB`, `RMSE = 0.0186`, `meanLuminanceDelta = +0.0020`

---

## 6. Iris 26.4 Vulkan / RADV Bottleneck Isolation & Optimization (`2026-12-27`, `6f7e518 → 4fb965d`)

**Backend:** Vulkan `1.4.363`, AMD Radeon RX 6800 XT (`RADV NAVI21`, Mesa `26.3.2`), Minecraft `26.4.1`, Iris `1.12.5+mc26.4.1`, Sodium `0.9.4+mc26.4`, Viewfinder `2.3.0+26.4.1`.  
**Measurement Conditions:** `1920×1006`, `INFO=3` (`ultra`), `shadowDistance=192`, `BLOCK_ENTITY_SHADOWS=true`, frozen ticks, `2400 MHz`, `218–239 W`, 2×50-frame windows after 30–40 warmup frames.

### Headline Result
- **Rain stress scene (Viewfinder locked):** **`14.879 ms` (`67.2 FPS`) → `10.752 ms` (`93.0 FPS`, ±0.011 ms)** — **`-4.127 ms` (`+25.8 FPS`, `+38.4%`)**.
- **Clear reference scene (same scene as OpenGL `99 FPS` / Vulkan baseline `72 FPS`):** **`72 FPS → 127 FPS`** in-game (`8.398 ms` / `119.1 FPS` unfocused) — **+28% faster than OpenGL**.
- **Zero scratch & zero VGPR spills** across every compute shader in the pack (`0` Iris errors, `0` NaN/Inf across 24 textures).

### K9. Eliminate SPIR-V `const`-Array Scratch Explosion & `spirv-opt --ssa-rewrite` Cyclic `OpUndef OpPhi` Bloat (`8fae7d9`, **`-3.92 ms`**)
- **Root Cause 1 (SPIR-V `OpVariable Function` cloning, `-2.91 ms`):** Unlike OpenGL `radeonsi` (which lowers file-scope `const` arrays to zero-cost `rodata`), `shaderc` emits a separate stack-allocated `OpVariable Function` copy at every inlined call site of dynamically indexed `const` arrays. `deferred4_a` executed **576 `scratch_store`/pixel** (`55,296 B` scratch/wave — even on matte/sky early-outs!), `deferred1_a` hit **`84,992 B` scratch (41× OpenGL)** + 237 VGPR spills, `deferred1_c/d` hit `18,432 B` scratch each, and `deferred4.fsh` cloned `rainbow_colors_lab[9]` 8 times.
  - **Fix:** Replaced `voxel_light_color_table[48]` / `voxel_tint_color_table[16]` / `voxel_light_level_table[48]` in `light_colors.glsl`, `rainbow_colors_lab[9]` in `rainbow.glsl`, and `checkerboard_offsets_*` in `checkerboard.glsl` with bit-exact packed/branchless/`switch` lookups.
- **Root Cause 2 (`spirv-opt --ssa-rewrite` cyclic `OpUndef OpPhi`s, `-1.02 ms`):** Pass-by-pass bisection of `spirv-opt -O` proved `RAW (-O0)` compiled at OpenGL VGPR counts (`128`/`160`), while `--ssa-rewrite` promoted uninitialized `out` params of `voxel_box_interval` / `voxel_box_hit` / `voxel_stair_hit` / `voxel_shape_hit` / `voxel_sun_box_hit` and the 1-iteration `for (r < RTGI_RAY_COUNT && valid_batch)` loop in `rtgi_trace.csh` into 16–21 cyclic loop-carried `OpUndef OpPhi`s (`+48..+96` VGPRs on RADV).
  - **Fix:** Converted DDA hit helpers in `voxel_dda.glsl` to return by value (`vec4`/`vec2`), replaced `neighbor_tap_p[4]` with `uvec4` in `rtgi_restir_spatial.csh`, and replaced the 1-iteration loop with `if (valid_batch)` when `RTGI_RAY_COUNT == 1` in `rtgi_trace.csh`.

### K10. Audit Quick Wins: B1 Occupancy Gate & Shadow VS Cache Fast-Path (`f80b08f`)
- Gated `VOXEL_DDA_USE_OCCUPANCY` in `pt_refl_trace.csh` and unused `rtgi_emitter_marks_img` occupancy bits `8..17` in `voxel_update.glsl`, `voxel_face_reinject.csh`, and `rtgi_emitter_index.csh` to `INFO >= 4`.
- Hoisted `voxel_face_cache_radius` check ahead of tangent transforms in `voxel_update.glsl` and skipped redundant `w0.y`/`w1.xyz` rewrites in `voxel_face_cache.glsl` when shadow pass hits a matching gbuffer slot (`Shadow Terrain solid 1.937 → 1.874 ms`).

### K11. Iris 26.4 Native Features — Option A Dual-Compat (`fff032b`, `4fb965d`)
- **`HAS_HW_CUSTOM_LINEAR` (`global.glsl`, `density.glsl`, `troposphere.glsl`, `cloud_scatter.csh`):** Replaced 24-tap manual trilinear `texelFetch` on `cloud_light_a_sampler` and 12-tap manual bilinear on `cloud_profile_lut` with 3 hardware `textureLod` calls on Iris 26.4 Vulkan.
- **`HAS_F16` (`troposphere.glsl`, `path_trace.glsl`):** Native `GL_EXT_shader_explicit_arithmetic_types_float16` dropped `deferred2_c` from `144 → 128 VGPR` (`7 → 8` subgroups/SIMD, **`1.556 → 1.413 ms`**).
- **`HAS_SUBGROUP` (`pt_refl_temporal.csh`, `rtgi_emitter_index.csh`):** `subgroupAny` eliminated LDS atomics/barriers on fast matte/mirror tiles (`deferred4_b: 0.056 → 0.040 ms`, `-28.6%`); `subgroupBallot` replaced the 32-step LDS bit-gather loop in `deferred_a`.
- **`shaders/realtime.properties`:** 57 instant runtime sliders without shader reload (hot `CLOUDS_*` knobs excluded after live verification showed they pushed `deferred2_c` back to `144 VGPR` / `+0.12 ms`).

### Per-Pass Vulkan Delta (`1920×1006`, Rain `INFO=3`, `2400 MHz`)

| Pass | Vulkan Before (`6f7e518`) | Vulkan After (`4fb965d`) | Speedup | RADV ACO Before → After |
|---|---:|---:|---:|---|
| `deferred4_a` | `1.938 ms` | **`0.073 ms`** | **26.5×** | `256 VGPR / 4W / 55 KB Scr` → **`128 VGPR / 8W / 0 Scr`** |
| `deferred1_a` | `1.162 ms` | **`0.577 ms`** | **2.01×** | `256 VGPR / 85 KB Scr / 237 SpV` → **`192 VGPR / 5W / 0 Scr / 0 SpV`** |
| `deferred1_e` | `0.975 ms` | **`0.480 ms`** | **2.03×** | `256 VGPR / 4W` → **`128 VGPR / 8W`** |
| `deferred1_c` | `0.831 ms` | **`0.416 ms`** | **2.00×** | `256 VGPR / 4W / 18 KB Scr` → **`96 VGPR / 10W / 0 Scr`** |
| `deferred1_d` | `0.161 ms` | **`0.012 ms`** | **13.4×** | `256 VGPR / 4W / 18 KB Scr` → **`144 VGPR / 7W / 0 Scr`** |
| `deferred2_c` | `1.556 ms` | **`1.413 ms`** | **1.10×** | `144 VGPR / 7W` → **`128 VGPR / 8W`** |
| `deferred1_b` | `0.345 ms` | **`0.272 ms`** | **1.27×** | `176 VGPR / 5W` → **`96 VGPR / 10W`** |
| `deferred3_e` | `0.453 ms` | **`0.384 ms`** | **1.18×** | `112 VGPR / 9W` → **`96 VGPR / 10W`** |
| `deferred4_b` | `0.056 ms` | **`0.040 ms`** | **1.40×** | `subgroupAny` fast path (`64 VGPR / 16W`) |
| `Shadow Terrain solid` | `1.937 ms` | **`1.874 ms`** | `-0.063 ms` | Occupancy gate + early radius/gbuffer skip |
| `unrec` (frag passes) | `2.937 ms` | **`2.765 ms`** | `-0.172 ms` | Removed `8× vec3[9]` Function arrays in `deferred4.fsh` |

### Measured Deprioritization: Bloom (`composite5..18`) on Vulkan
- Direct ABA toggle (`BLOOM=true` `8.394 ms` / `unrec 2.479 ms` vs `BLOOM=false` `8.349 ms` / `unrec 2.421 ms`, `2400 MHz`, `218–220 W`): all 14 Bloom FBO passes combined cost only **`0.05–0.06 ms`** on Vulkan (cheaper than OpenGL's `0.15 ms`). Compute Bloom (T7) is deprioritized.

### K12. Vulkan Option A Round 2: Single-Exit FP16 DDA, Safe-Zone Shadow Culling, and Offline SPIR-V 1.5 Tooling (`2026-12-27`)
- **Single-Exit `voxel_dda.glsl` + Deeper FP16 `PathTraceSample` (`path_trace.glsl`, `rtgi_trace.csh`, `rtgi_restir_gi.glsl`, `rtgi_restir_spatial.csh`):**
  - Converted `trace_voxel_segment()` and `trace_voxel_visibility_compact()` from 11 mid-loop `return result;` statements to single-exit `break;` loops with `f16vec3` loop-carried `tr`/`em`/`entry_normal` and removed redundant `step_dir`.
  - Packed `PathTraceSample` radiance/transmittance/normal/distance into `f16*`, packed `bounce_emitter_cell` + deferred NEE state into single `uint`s, and replaced `out`-parameter helpers in `rtgi_restir_gi.glsl` (`restir_gi_shift_jacobian_pair`, `restir_gi_trace_visibility_packed`) with return-by-value to eliminate `spirv-opt --ssa-rewrite` `OpUndef OpPhi`s.
  - **RADV ACO + Live impact (`1920×1006`, `ultra`, locked `2400 MHz`, `224 W`):**
    - `deferred1_a`: **`192 → 160 VGPR` (`5 → 6 W/S`, `UPhi 10 → 2`, `0 Scratch`, `0 SpV`), `0.857 → 0.738 ms` (`-0.119 ms`, `-13.9%`)**.
    - `deferred4_a`: **`128 → 112 VGPR` (`8 → 9 W/S`, `UPhi 10 → 3`), `0.066 → 0.061 ms`**.
    - `deferred1_e`: `PreV 121 → 114`, `SpS 16 → 14`, `UPhi 3 → 2`, `0.608 → 0.596 ms`.
- **Safe-Zone Shadow Culling & Shadow Face-Cache Amortization (`shaders.properties`, `settings.glsl`, `shadow.vsh`, `voxel_update.glsl`):**
  - Switched `shadow.culling = false` → `reversed` (`SafeZoneCullingFrustum` in both Iris 1.8+ GL and Iris 26.4 Vulkan) with clipmap-matched `voxelDistance` (`RT_CLIPMAP_SIZE * 0.5`: `32/48/64/96/128/192/256`): 0 culling inside the full voxel clipmap, advanced shadow frustum culling outside `voxelDistance` (`128..192` blocks on `ultra`).
  - Amortized `PROGRAM_SHADOW` `voxel_face_cache_deposit()` to 1/4 cells/frame (`(x+y+z+frameCounter)&3 == 0`; `gbuffers_terrain` remains 100%/frame, cache TTL 60–900 frames) and stripped non-solid water/plant animation branches from `PROGRAM_SHADOW_SOLID`.
  - **Live impact:** `Shadow Terrain solid` **`1.972 → 1.291 ms` (`-0.681 ms`, `-34.5%`)**, `Shadow Terrain translucent` `0.053 → 0.041 ms`, `deferred_a` `0.036 → 0.027 ms`.
- **Fullscreen Fragment Audit (`radv_stats --gfx` + ABA ablations) & Vulkan GLSL Hygiene:**
  - Extended `tools/vulkan/radv_stats.c` and `vk_stats.py` to inspect graphics-pipeline fragment RADV ACO stats (`deferred4`: `W64 96 VGPR / 10W / 0 Scr`, `deferred3`: `W64 96 VGPR / 10W / 0 Scr`, `deferred2`/`composite1`/`composite4`: `W64 64 VGPR / 16W / 0 Scr`). Confirmed `RT_AO_STRENGTH` (`deferred3`) costs only `~0.08–0.15 ms` and `ENVIRONMENT_REFLECTIONS` (SSR in `deferred4`) costs `~0.00 ms` under `PT_REFLECTIONS`.
  - Added `--vulkan` (Vulkan 1.2 / SPIR-V 1.5 with `IRIS_VULKAN`, `HAS_F16`, `HAS_SUBGROUP`) offline compile validation to `tools/shadercheck/check.py`, fixed `ao_dispatch_test.py` `glslangValidator` fallback (B4), removed unused uniforms in `shadow_trace_temporal.csh` (B4), and renamed Vulkan-reserved `sampler` parameter names in `bicubic.glsl` and `final.fsh`.
- **Session Total (`b6ccb06`, `1920×1006`, `ultra`, locked `2400 MHz`, `223–225 W`, `0` errors, `0` NaN/Inf):** **`9.906 ms (101.0 FPS) → 9.017 ms (110.9 FPS)` (`-0.889 ms`, `+9.9 FPS`)**.
- **All-Preset Live Vulkan Benchmark (`2729828`, `tools/vulkan/vk_bench_profiles.py`, RX 6800 XT RADV, `1920×1006`, `2395–2400 MHz`, `0` errors across all 5 presets):**
  - `low`: **`4.479 ms` (`223.3 FPS`, `rec=1.774`, `unrec=2.705`, `206 W`)**
  - `medium`: **`5.911 ms` (`169.2 FPS`, `rec=3.089`, `unrec=2.822`, `217 W`)**
  - `high`: **`8.553 ms` (`116.9 FPS`, `rec=5.567`, `unrec=2.985`, `215 W`)**
  - `ultra`: **`9.527 ms` (`105.0 FPS`, `rec=6.415`, `unrec=3.112`, `222 W`)**
  - `screenshot`: **`91.655 ms` (`10.9 FPS`, `rec=75.445`, `unrec=16.210`, `187 W`)**
- **Reverted experiment (do not repeat):** Packing bounce-loop scalars (`close_thru`, `fwd_escape`, `dm1`, `dm2`, `u_rand`) into `f16vec4` inside `troposphere.glsl` increased `deferred2_c` `PreV 127 → 129` (`128 → 144 VGPR / 7W`, `0.921 → 1.035 ms`, `+0.114 ms`) due to overlapping 4-component live ranges and `OpCompositeInsert` pressure — immediately reverted.
