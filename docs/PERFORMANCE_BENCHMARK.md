# Photon PT Performance Benchmark & Preset Tuning (RX 6800 XT)

**GPU:** AMD Radeon RX 6800 XT (`1920x1009`, Render Distance `14`, FOV `63`, ticks frozen)  
**Default Baseline:** `RTGI_RESOLUTION=1` (`0.5x`), `RTGI_RAY_COUNT=1`, `PT_BOUNCES=2`, `RT_CLIPMAP_SIZE=256`, `RT_AO_RAYS=4`, `shadowMapResolution=2048`, `shadowDistance=128.0`  
**Anchor Drift Across Reloads:** `9.854 ms` (Batch 1, `-0.1%` drift) / `9.619 ms` (Batch 2, `+0.5%` drift; capped below the `27.5 GB` AMD OpenGL GTT spillover cliff)

---

## 1. Raw Setting-Cost Benchmark (Before Optimization)

Key GPU passes:
- `d1`: `deferred1` (`rtgi_trace.csh` + quarter-res clouds)
- `d2`: `deferred2` (`rtgi_temporal.csh` + cloud upscale)
- `d3`: `deferred3` (`d3_ao.fsh` + `rtgi_filter.csh` 4 passes)
- `d4`: `deferred4` (`d4_deferred_shading.fsh` shadows + SSR + lighting)
- `sh`: `Shadow Terrain solid` (shadow map + voxelization)

| Setting / Override (vs Default Baseline) | Total GPU (ms) | Delta (ms) | GPU FPS | `d1` (ms) | `d2` (ms) | `d3` (ms) | `d4` (ms) | `sh` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default Baseline** (`0.5x`, `1 ray`, `2b`, `256³`) | **9.74** | `0.00` | **102.7** | 5.77 | 0.34 | 0.70 | 0.61 | 0.82 |
| `RTGI_RESOLUTION = 0` (`0.25x`) | **5.15** | `-4.59` | **194.3** | 1.72 | 0.15 | 0.38 | 0.59 | 0.80 |
| `RTGI_RESOLUTION = 2` (`1.0x`, `1 ray`) | **27.92** | `+18.18` | **35.8** | 21.34 | 1.56 | 2.05 | 0.61 | 0.84 |
| `RTGI_RAY_COUNT = 2` (`@ 0.5x`) | **15.34** | `+5.60` | **65.2** | 11.21 | 0.41 | 0.68 | 0.66 | 0.88 |
| `RTGI_RAY_COUNT = 4` (`@ 0.5x`) | **26.96** | `+17.22` | **37.1** | 22.45 | 0.52 | 0.68 | 0.78 | 0.84 |
| `RTGI_RAY_COUNT = 8` (`@ 0.5x`) | **51.44** | `+41.70` | **19.4** | 44.83 | 1.25 | 1.17 | 0.93 | 1.35 |
| `1.0x` + `RTGI_RAY_COUNT = 2` | **48.77** | `+39.03` | **20.5** | 40.95 | 2.53 | 2.18 | 0.62 | 0.87 |
| `1.0x` + `RTGI_RAY_COUNT = 4` | **87.57** | `+77.83` | **11.4** | 81.04 | 1.68 | 1.86 | 0.57 | 0.87 |
| `1.0x` + `RTGI_RAY_COUNT = 8` | **167.18** | `+157.44` | **6.0** | 159.44 | 2.42 | 2.06 | 0.58 | 0.96 |
| `PT_BOUNCES = 1` (`@ 0.5x, 1 ray`) | **7.14** | `-2.60` | **140.1** | 3.15 | 0.32 | 0.71 | 0.61 | 0.83 |
| `PT_BOUNCES = 3` (`@ 0.5x, 1 ray`) | **10.84** | `+1.10` | **92.3** | 6.41 | 0.60 | 0.71 | 0.69 | 0.86 |
| `RT_CLIPMAP_SIZE = 64` (2 chunks) | **5.41** | `-4.33` | **184.9** | 1.56 | 0.41 | 0.67 | 0.64 | 0.75 |
| `RT_CLIPMAP_SIZE = 96` (3 chunks) | **5.92** | `-3.82` | **168.9** | 2.24 | 0.33 | 0.68 | 0.61 | 0.72 |
| `RT_CLIPMAP_SIZE = 128` (4 chunks) | **6.74** | `-3.00` | **148.4** | 3.06 | 0.31 | 0.69 | 0.60 | 0.72 |
| `RT_CLIPMAP_SIZE = 192` (6 chunks) | **8.36** | `-1.38` | **119.6** | 4.54 | 0.33 | 0.71 | 0.60 | 0.78 |
| `RT_CLIPMAP_SIZE = 384` (12 chunks) | **12.99** | `+3.25` | **77.0** | 8.48 | 0.34 | 0.71 | 0.62 | 0.98 |
| `RT_CLIPMAP_SIZE = 512` (16 chunks) | **18.34** | `+8.60` | **54.5** | 12.49 | 0.61 | 0.71 | 0.60 | 1.07 |
| `RT_AO_STRENGTH = 0.00` (AO off) | **8.11** | `-1.63` | **123.3** | 4.41 | 0.28 | 0.46 | 0.57 | 0.85 |
| `RT_AO_RAYS = 2` | **9.68** | `-0.06` | **103.3** | 5.65 | 0.33 | 0.67 | 0.62 | 0.89 |
| `RT_AO_RAYS = 8` | **10.01** | `+0.27` | **99.9** | 5.65 | 0.53 | 0.74 | 0.63 | 0.88 |
| `RT_AO_RADIUS = 2.00` | **10.04** | `+0.30` | **99.6** | 5.65 | 0.57 | 0.72 | 0.64 | 0.91 |
| `RTGI_VOXELIZE_ENTITIES = 1` | **10.19** | `+0.45` | **98.1** | 5.75 | 0.54 | 0.69 | 0.65 | 0.93 |
| `RTGI_SPATIAL_FALLBACK = 0` | **9.93** | `+0.19` | **100.7** | 5.66 | 0.47 | 0.69 | 0.65 | 0.92 |
| `shadowMapResolution = 1024` | **9.88** | `+0.14` | **101.3** | 5.63 | 0.61 | 0.69 | 0.60 | 0.77 |
| `shadowMapResolution = 4096` | **10.82** | `+1.08` | **92.5** | 5.69 | 0.49 | 0.69 | 0.66 | 1.47 |
| `shadowDistance = 64.0` | **9.04** | `-0.70` | **110.6** | 5.65 | 0.30 | 0.69 | 0.60 | 0.33 |
| `shadowDistance = 96.0` | **9.27** | `-0.47` | **107.9** | 5.64 | 0.32 | 0.69 | 0.60 | 0.53 |
| `shadowDistance = 192.0` | **9.92** | `+0.18` | **100.8** | 5.64 | 0.40 | 0.69 | 0.59 | 1.06 |
| `SHADOW_VPS = false` | **9.44** | `-0.30` | **105.9** | 5.64 | 0.30 | 0.69 | 0.53 | 0.82 |
| `SHADOW_COLOR = false` | **9.50** | `-0.24` | **105.2** | 5.64 | 0.30 | 0.69 | 0.56 | 0.84 |
| `SHADOW_SSRT = false` | **9.55** | `-0.19` | **104.7** | 5.65 | 0.29 | 0.69 | 0.58 | 0.83 |
| `ENTITY_SHADOWS = false` | **9.55** | `-0.19` | **104.7** | 5.65 | 0.30 | 0.69 | 0.59 | 0.83 |
| `BLOCK_ENTITY_SHADOWS = true` | **9.58** | `-0.16` | **104.4** | 5.65 | 0.30 | 0.69 | 0.60 | 0.84 |
| `ENVIRONMENT_REFLECTIONS = false` (SSR off) | **9.53** | `-0.21` | **105.0** | 5.65 | 0.31 | 0.69 | 0.59 | 0.84 |
| `SSR_ROUGHNESS_SUPPORT = false` | **9.58** | `-0.16` | **104.4** | 5.65 | 0.30 | 0.69 | 0.59 | 0.86 |
| `SSR_RAY_COUNT = 1` | **9.55** | `-0.19` | **104.7** | 5.65 | 0.29 | 0.69 | 0.59 | 0.84 |
| `VL = false` (`c0_vl` `0.13 -> 0.01 ms`) | **10.07** | `+0.33` | **99.3** | 5.79 | 0.55 | 0.69 | 0.62 | 0.91 |
| `AIR_FOG_COLORED_LIGHT_SHAFTS = true` | *Broken* | — | — | *`#if defined A && defined B` in `raymarched.glsl` hid option from Iris* | | | | |
| `CLOUDS_TEMPORAL_UPSCALING = 2` (`0.5x`) | **9.66** | `-0.08` | **103.5** | 5.75 | 0.30 | 0.69 | 0.60 | 0.83 |
| `WATER_CAUSTICS = true` | **10.04** | `+0.30` | **99.6** | 5.66 | 0.56 | 0.69 | 0.66 | 0.86 |
| `TAAU = true` (`0.75x` render scale) | **6.45** | `-3.29` | **155.1** | 3.35 | 0.18 | 0.42 | 0.39 | 0.67 |

---

## 2. Bottlenecks Found & Optimizations Applied (`6527488`, `b8388ca`)

1. **Wavefront Stalling on Empty-Sky DDA Walks (`deferred1` = 60%–95% of frame):**
   - `rtgi_trace.csh` previously marched every sky-escaping ray up to `452–900` steps across the full cube diagonal (`221m–443m`) on both primary and secondary bounces, pinning entire 64-thread RDNA2 waves.
   - **Fix:** Capped `voxel_img` vertical height to `128` blocks (`±64m` Y, cutting 3D VRAM & frame-clear traffic by **50% at `256`**, **67% at `384`** so it fits in 128 MB Infinity Cache, and **75% at `512`**), decoupled volume coverage from per-bounce diffuse trace radii (`<= 72m` primary, `<= 24m` secondary), switched RTGI compute shaders to `8x8` (64-thread) coherent tiles, added low-throughput Russian Roulette before Bounce 2, and added a 0-DDA-step sky fast-path for distant surfaces outside the voxel grid.
2. **Redundant 48-Step Sun Shadow Marches & Material Switch Overhead (`voxel_dda.glsl`):**
   - Even when `shadowtex1` confirmed a hit surface was in direct sunlight, `trace_sun_visibility` still marched 48 voxel steps through empty sky and invoked the 230-line `get_voxel_material` switch + `rec709_to_rec2020` matrix multiply on every step; `trace_voxel_dda` also ran 6-plane AABB intersection on full `1x1x1` cubes (`98%` of blocks).
   - **Fix:** Shortened `shadowtex1`-confirmed sun checks to the `4.5m` near-field bias gap (`<= 8` steps), removed `get_voxel_material` from shadow marches, fast-pathed `VOXEL_SHAPE_CUBE` (`hit_t = t`, `hit_norm = entry_norm`), and deferred `get_voxel_material` to confirmed hits only.
3. **Denoise & Disabled-AO Waste (`d3_ao.fsh`, `rtgi_filter.csh`):**
   - Added top-of-`main()` early exit in `d3_ao.fsh` when `RT_AO_STRENGTH == 0.0`, reused `n_sample.a` linear depth in Pass 1 (eliminating 9 `depthtex1` fetches + 9 `4x4` unprojections/px), and tightened Pass 4 polish from `5x5` (`25` taps) to `3x3` (`9` taps, `-64%` fetches).
4. **Broken `AIR_FOG_COLORED_LIGHT_SHAFTS` Option:**
   - Replaced `#if defined AIR_FOG_COLORED_LIGHT_SHAFTS && defined SHADOW_COLOR` with nested `#ifdef` in `raymarched.glsl` and stripped trailing whitespace in `settings.glsl` so Iris exposes and applies the option in `Ultra` and `Extreme`.

---

## 3. Tuned Preset Benchmarks (Post-Optimization, `1920x1009`)

| Preset | Role | RT Res | Rays | Bounces | PT Dist | Shadows | RX 6800 XT GPU (ms) | RX 6800 XT FPS | Target GPU Estimate |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Low** | Budget Gameplay | `0.5x` | `1` | `1` | `96` (3 ch) | `1024` / `64m` | **3.30 ms** | **~303 FPS** | **~65–95 FPS** on RX 6500 XT / RX 580 (`~1/3` 6800 XT) |
| **Medium** | Midrange Gameplay | `0.5x` | `1` | `2` | `128` (4 ch) | `1536` / `96m` | **4.16 ms** | **~240 FPS** | **~100–140 FPS** on RX 6600 / RTX 3060 |
| **High** | High Gameplay | `0.5x` | `2` | `2` | `256` (8 ch) | `2048` / `128m` | **6.39 ms** | **~156 FPS** | **~140–165 FPS** on RX 6800 XT *(was `15.34 ms` / `65 FPS`)* |
| **Ultra** | Native-RT Gameplay | `1.0x` | `2` | `2` | `256` (8 ch) | `2048` / `160m` | **14.74 ms** | **~68 FPS** | **62–68 FPS** on RX 6800 XT *(was `48.77 ms` / `20.5 FPS`)* |
| **Extreme** | Best Quality PT | `1.0x` | `8` | `3` | `384` (12 ch) | `4096` / `192m` | **46.47 ms** | **~21.5 FPS** | **~45–58 FPS** (`35–60 FPS`) on RTX 5090 *(was `167+ ms` / `6 FPS`)* |

---

## 4. Post-Redesign Phase 6 Pipeline & VRAM Notes

After the lighting redesign (`ffebbb8`–`9879cef` + Phase 6 tuning):
- **Custom-image allocation:** 13 active production custom images per tier (14 with any active diagnostic image, always within Iris's 16-image limit). Nominal 1920×1080 VRAM totals are `62.82 MiB` (Low), `67.61 MiB` (Medium), `92.46 MiB` (High), `270.44 MiB` (Ultra), and `311.86 MiB` (Extreme); see [pt_image_budget.md](./pt_image_budget.md).
- **Pipeline additions vs. Section 3 timings:** GPU emitter index build (`deferred_a`–`_g`, scaled to `RT_CLIPMAP_SIZE`), FP32 temporal mean/statistics banks, and `RTGI_SPATIAL_FALLBACK=1` on `low` (previously measured at `~0 ms` overhead while fixing freshly disoccluded 1-frame noise).
- **Hardware re-capture status:** Section 3 timings above remain the pre-redesign RX 6800 XT baseline; a fresh warmed GPU timestamp capture (per `docs/research/lighting-redesign.md` performance gate) is pending an in-game RX 6800 XT run.

