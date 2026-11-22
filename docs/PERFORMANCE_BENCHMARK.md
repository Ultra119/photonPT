# Photon PT GPU Performance Benchmark & Preset Tuning (RX 6800 XT)

**Date:** 2026-11-22  
**Hardware:** AMD Radeon RX 6800 XT, Ryzen 7 3700X, AMD OpenGL `26.11.2.261112`  
**Game & Harness:** Minecraft `26.3`, Iris `1.11.7+mc26.3`, Sodium `0.9.3-beta.1+mc26.3`, Viewfinder `2.1.4+26.3`, [tools/viewfinder_benchmark.py](../tools/viewfinder_benchmark.py)  
**Test Setup:** `1920×1009` framebuffer, FOV `63°`, `14` effective render chunks, Overworld save `Новый мир`, clear noon, server ticks frozen, `120` warmup frames + `4×24` timed GPU frames per condition, fresh-client VRAM (`0.01–0.02 GiB` WDDM shared memory; repeat anchor drift `<= 0.04 ms`).  
**Reference Configuration (Ultra-equivalent half-scale baseline):** `RTGI_RESOLUTION=1` (`0.5×`), `RTGI_RAY_COUNT=1`, `PT_BOUNCES=2`, `RT_CLIPMAP_SIZE=256`, `RTGI_EMITTER_SAMPLING`, `RTGI_RESTIR_DI`, `RTGI_RESTIR_GI`, `RTGI_WORLD_CACHE`, `RTGI_STBN`, `RT_AO_STRENGTH=0.50`, `RT_AO_RAYS=4`, `shadowMapResolution=2048`, `shadowDistance=128.0`, `SHADOW_COLOR`, `ENVIRONMENT_REFLECTIONS`, `SSR_RAY_COUNT=2`, `VL`, `WATER_PARALLAX`, `TAAU=false`.

> For the pre-optimization `63ac95c` baseline survey, see [research/archive/photon-gpu-performance-63ac95c-baseline.md](research/archive/photon-gpu-performance-63ac95c-baseline.md). For the PTGISM glass study, WDDM reload slowdown investigation, and open experiments, see [research/photon-gpu-performance.md](research/photon-gpu-performance.md).

---

## 1. Zero-Quality-Loss Optimization Comparison (`63ac95c` → Current)

All numbers are **covered GPU ms/frame** (median of four 24-frame GPU timestamp windows).

| Scene (½-scale reference unless noted) | `63ac95c` Baseline | After 2-level (`8³+4³`) | After 4-level (`32³+16³+8³+4³`) | Total Change vs. Baseline | Trace `deferred1_a` (Base → Now) | Reuse `deferred1_b` (Base → Now) |
|---|---:|---:|---:|---:|---:|---:|
| **Coast** | 23.04 ms | 15.41 ms | **15.20 ms** *(first 15.34)* | **-7.84 ms (-34.0%, 1.52×)** | 6.04 → **4.69 ms** (-22.4%) | 12.04 → **5.91 ms** (**-50.9%**) |
| **Canopy** | 28.17 ms | 20.03 ms | **19.78 ms** *(first 19.81)* | **-8.39 ms (-29.8%, 1.42×)** | 7.44 → **6.11 ms** (-17.9%) | 15.70 → **8.90 ms** (**-43.3%**) |
| **Sky and leaves** | 10.92 ms | 7.49 ms | **7.41 ms** | **-3.51 ms (-32.1%, 1.47×)** | 2.33 → **1.66 ms** (-28.8%) | 4.78 → **2.16 ms** (**-54.8%**) |
| **Beach** | 24.56 ms | 16.58 ms | **16.36 ms** | **-8.20 ms (-33.4%, 1.50×)** | 6.11 → **4.69 ms** (-23.2%) | 13.67 → **7.19 ms** (**-47.4%**) |
| **Lava cave**\* | 10.98 ms | 10.69 ms | **10.69 ms** | **-0.29 ms (-2.6%)** | 3.61 → **3.77 ms** (+4.4%\*) | 3.09 → **2.81 ms** (**-9.1%**) |
| **Coast Native (`1920×1009`)** | 75.47 ms | 47.43 ms | **46.99 ms** | **-28.48 ms (-37.7%, 1.61×)** | 23.91 → **18.43 ms** (-22.9%) | 45.42 → **22.39 ms** (**-50.7%**) |

*\*In **Lava cave**, ~45% of the viewport is lava surface. The `63ac95c` baseline previously aborted rays starting inside the `1×1×1` lava voxel AABB on step 0 as `voxel_inside_solid` (causing grey cutouts and invalid-history trails). Those pixels now escape and trace full 2-bounce + NEE paths cleanly while total frame time remains faster than baseline.*

---

## 2. Full-Frame GPU Pass Breakdown & Reuse Ablations

### Per-pass GPU attribution (post-optimization reference)

| Pass / Scope | Coast (15.41 ms) | Canopy (20.03 ms) | Lava cave (10.69 ms) | Coast Native (47.43 ms) | Role |
|---|---:|---:|---:|---:|---|
| `deferred1_b` | **6.08 ms (39.4%)** | **9.08 ms (45.3%)** | **2.81 ms (26.3%)** | **22.91 ms (48.3%)** | ReSTIR DI + GI spatial reuse + cache deposit |
| `deferred1_a` | **4.70 ms (30.5%)** | **6.12 ms (30.6%)** | **3.77 ms (35.2%)** | **18.49 ms (39.0%)** | Voxel path trace + emitter NEE + ReSTIR temporal |
| `deferred/deferred4` | 1.19 ms (7.7%) | 1.37 ms (6.8%) | 1.22 ms (11.4%) | 0.89 ms (1.9%) | Direct shadows (PCSS/SSRT), SSR, GI/AO upsample |
| `Shadow Terrain solid` | 0.82 ms (5.3%) | 0.82 ms (4.1%) | 0.78 ms (7.3%) | 0.82 ms (1.7%) | Shadow rasterization + voxel updates |
| `deferred/deferred3` | 0.49 ms (3.2%) | 0.59 ms (3.0%) | 0.57 ms (5.4%) | 1.22 ms (2.6%) | 4-pass SVGF filter (`0.27 ms`) + contact AO (`0.22 ms`) |
| `composite/composite4` | 0.35 ms (2.3%) | 0.37 ms (1.8%) | 0.35 ms (3.2%) | 0.35 ms (0.7%) | Scene TAA |
| `Terrain solid` | 0.27 ms (1.8%) | 0.33 ms (1.6%) | 0.08 ms (0.7%) | 0.27 ms (0.6%) | Main G-buffer + voxel updates |
| `deferred/deferred2` | 0.25 ms (1.6%) | 0.28 ms (1.4%) | 0.26 ms (2.4%) | 0.81 ms (1.7%) | `deferred2_a` GI temporal (`0.16 ms`) + cloud upscale |
| `deferred1` residual | 0.23 ms (1.5%) | 0.12 ms (0.6%) | 0.02 ms (0.2%) | 0.25 ms (0.5%) | Quarter-resolution volumetric clouds |
| `deferred/deferred` | 0.13 ms (0.9%) | 0.13 ms (0.7%) | 0.14 ms (1.3%) | 0.13 ms (0.3%) | Emitter/occupancy index (`0.025 ms`) + sky map |
| `composite/composite` | 0.13 ms (0.8%) | 0.10 ms (0.5%) | 0.04 ms (0.3%) | 0.13 ms (0.3%) | Volumetric fog |
| Other (`prepare`, `Clear`, bloom/tonemap, FXAA, `final`, translucent) | ~0.60 ms (3.9%) | ~0.55 ms (2.7%) | ~0.60 ms (5.6%) | ~0.60 ms (1.3%) | Fixed non-GI overhead |

Everything outside `deferred1_a` + `deferred1_b` sums to **~4.5 ms** (~220 FPS ceiling on RX 6800 XT); **70–87%** of total GPU time lives in `deferred1_a` and `deferred1_b`.

### Reuse ablations (Coast & Lava cave, `63ac95c` → optimized)

| Condition | Coast: Base → Now `(trace / reuse)` | Lava cave: Base → Now `(trace / reuse)` |
|---|---|---|
| **Reference (DI + GI + Cache)** | 23.04 (6.04 / 12.04) → **15.20 (4.69 / 5.91)** | 10.98 (3.61 / 3.09) → **10.69 (3.77 / 2.81)** |
| **GI reuse off** | 12.72 (4.61 / 3.26) → **11.15 (3.91 / 2.66)** *(2.52 after DI-only trim)* | 9.19 (3.38 / 1.53) → **9.10 (3.53 / 1.47)** *(1.38 after DI-only trim)* |
| **DI reuse off** | 16.58 (4.38 / 7.24) → **11.41 (3.28 / 3.53)** | 7.94 (2.31 / 1.38) → **8.18 (2.57 / 1.50)** |
| **All reuse off (NEE kept)** | 7.19 (2.40 / —) → **6.89 (2.32 / —)** | 5.89 (1.65 / —) → **6.27 (2.16 / —)** |

Removing neighbor reservoir arrays in `deferred1_b` also eliminated the previous `+1.54 ms` combined register-spill penalty (`3.26 + 7.24 = 10.50` vs. `12.04 ms` on `63ac95c`; post-optimization DI + GI combined matches the sum of isolated passes).

---

## 3. Zero-Quality-Loss Optimizations Implemented

1. **4-level (`32³ + 16³ + 8³ + 4³`) conservative empty-space skipping + incremental DDA:** Packed `4×4×4` sub-brick occupancy (bits `8..15`), `16×16×16` empty flags (bit `16`), and `32×32×32` empty flags (bit `17`) into unused upper bits of the existing `r32ui` `rtgi_emitter_marks_img` during `voxel_update.glsl`, `deferred_b`, and `deferred_c` — **0 new images, 0 extra VRAM, 0 extra passes**, adding only `2.8 µs` to the index build while cutting DDA steps by up to 89% in sparse outdoor space ([voxel_update.glsl](../shaders/include/lighting/voxel/voxel_update.glsl), [rtgi_emitter_index.csh](../shaders/program/rtgi/rtgi_emitter_index.csh), [voxel_dda.glsl](../shaders/include/lighting/rt/voxel_dda.glsl)).
2. **Eliminated `deferred1_b` VGPR spills (~93 VGPRs/thread freed):** Replaced `RestirReservoir di_nbr[3]` and `RestirGiReservoir gi_nbr[4]` private arrays with scalar neighbor weight totals and validity bitmasks, unpacking reservoirs on demand from L1-warm storage ([rtgi_restir_spatial.csh](../shaders/program/rtgi/rtgi_restir_spatial.csh)).
3. **Removed redundant center final-visibility re-traces & duplicate geometry evaluations:** Packed a 1-bit `tinted` flag into DI `packed.y` bit `31` and GI `w1.x` bit `30` so untinted center winners reuse their `deferred1_a` visibility proof; reused precomputed center emitter geometry across all canonical MIS checks and fused `restir_gi_shift_jacobian_ex` with destination cosine ([rtgi_restir.glsl](../shaders/include/lighting/rt/rtgi_restir.glsl), [rtgi_restir_gi.glsl](../shaders/include/lighting/rt/rtgi_restir_gi.glsl), [rtgi_trace.csh](../shaders/program/rtgi/rtgi_trace.csh), [rtgi_restir_spatial.csh](../shaders/program/rtgi/rtgi_restir_spatial.csh)).
4. **Exact spatial sample-geometry deduplication & empty-neighborhood early-out:** Skipped canonical and untinted forward visibility rays when neighbors share identical sample geometry with center or the prior tested neighbor, skipped the DI spatial loop when neither center nor neighbors hold an active emitter, and trimmed `!RTGI_RESTIR_GI` spatial search to 3 neighbors (or 0 when `run_di == false`) ([rtgi_restir_spatial.csh](../shaders/program/rtgi/rtgi_restir_spatial.csh)).
5. **Emitter octree pre-fetch culling, bounce-range matching, and initial-RIS cleanup:** Culled out-of-reach/back-facing octree nodes before `load_emitter_word`, threaded `rt_bounce_max_distance` (`24.0`) on bounces, early-broke `restir_sample_initial` on `pmf <= 0`, and eliminated redundant voxel re-fetches inside `restir_sample_initial` ([rtgi_emitters.glsl](../shaders/include/lighting/rt/rtgi_emitters.glsl), [path_trace.glsl](../shaders/include/lighting/rt/path_trace.glsl), [rtgi_restir.glsl](../shaders/include/lighting/rt/rtgi_restir.glsl)).

---

## 4. Tiered Quality Presets (`shaders/shaders.properties`)

The five shipped profiles scale path-tracing cost cleanly from budget GPUs to still-frame captures. `Extreme` was renamed to **`Screenshot`** and configured with relaxed temporal history (`RTGI_SPP_CAP=255`, `RTGI_MIN_ACCUM=0.0`, `RTGI_ADAPT_STRENGTH=0.0`, `RTGI_FILTER_PHI=6.0`, `RTGI_MAX_RADIANCE=48.0`, `CLOUDS_TEMPORAL_UPSCALING=2`) for progressive still-frame convergence rather than gameplay.

| Tier | RTGI Scale / Rays / Bounces / Grid | Emitter NEE / DI / GI / Cache | Key Raster & History Settings | Custom Images (1080p) | RX 6800 XT Coast (`1920×1009`) |
|---|---|---|---|---:|---|
| **`Low`** | `0.25×` Quarter / 1 / 1 / `96` | NEE only (`!DI !GI !Cache`) | Standard history, AO off, `1024²` 64m shadow, no VL/SSR | 12 (`17.34 MiB`) | **3.08 ms measured (~324 FPS)** (`trace 0.29 / reuse 0.00`) |
| **`Medium`** | `0.5×` Half / 1 / 2 / `128` | NEE + **World Cache** (`!DI !GI`) | Standard history, AO 2r, `1536²` 96m shadow, VL on, SSR off | 12 (`63.66 MiB`) | **6.02 ms measured (~166 FPS)** (`trace 1.84 / reuse 0.10`) |
| **`High`** | `0.5×` Half / **2** / 2 / `256` | NEE + **ReSTIR DI** + **World Cache** (`!GI`) | Standard history, AO 4r, `2048²` 128m shadow, SSR 2r, parallax | 14 (`104.33 MiB`) | **~12.6 ms fresh-client (~80 FPS)** (`trace 5.47 / reuse 2.52`; Lava cave ~94 FPS) |
| **`Ultra`** | `0.5×` Half / 1 / 2 / `256` | Full **NEE + ReSTIR DI + ReSTIR GI + Cache** | Standard history, AO 4r (`0.75`), `2048²` 160m, colored shafts, caustics, SSR 4r | 14 (`104.33 MiB`) | **~15.8 ms fresh-client (~63 FPS)** (`trace 4.68 / reuse 6.03`; Lava cave ~92 FPS) |
| **`Screenshot`** | **`1.0×` Native** / **8** / **3** / **`384`** | Full **NEE + ReSTIR DI + ReSTIR GI + Cache** + voxelized entities | `SPP_CAP=255`, `MIN_ACCUM=0.0`, `ADAPT=0.0`, `PHI=6.0`, `MAX_RAD=48.0`, `CLOUDS=2`, `4096²` 192m shadow, AO 8r | 14 (`359.32 MiB`) | Still-frame quality capture mode (not for gameplay) |

See [pt_image_budget.md](pt_image_budget.md) for the full per-image allocation breakdown (note: Iris SSBOs add `2.0 MiB` for `RTGI_WORLD_CACHE`, plus `29.5 MiB` at half-scale or `118.2 MiB` at native for `RTGI_RESTIR_GI`).

### Note on cumulative-reload WDDM shadow slowdown
Repeated shader reloads inside one Minecraft/Iris session can grow process WDDM shared memory past `~0.30 GiB`, causing raster shadow/terrain draws to spike (`0.9 → 15+ ms`) while GI compute passes stay flat. Always start from a fresh client or pass `--pid <javaw_pid> --max-shared-gib 0.30` to [tools/viewfinder_benchmark.py](../tools/viewfinder_benchmark.py) when comparing raster/total frame times.
