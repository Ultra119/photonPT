# Post-Feature Lossless GPU Optimization Plan (2026-12-30)

**Baseline Commit:** `31f3df8` / `39869ed` (`copy-arena`, after PT Reflections + Glass/Water, 4× Sky Map, Froxel Fog revamp, Cinema Camera/Post-FX, Decoupled Voxel Shapes, and WorldCache/RTGI fixes)  
**Current State (`fa7828e` + Phase 0, 3 & 4 DONE):** **Phases 0–4 DONE** (`10.914 → 9.819 ms`, **`-1.095 ms`**, **`91.6 → 101.8 FPS`**, `sum_mean 8.307 → 7.589 ms`, `unrec 2.638 → 2.230 ms`, `0` NaN/Inf across 25 textures, `0` Iris errors, `Suite.verify() max_drift=0.0`, `59/59` GL+Vulkan static checks green). **Remaining:** Phase 5 (all-preset `vk_bench_profiles.py` sign-off + final commit).  
**Target:** Recover the `~1.3–1.8 ms` added since the `2729828` (`9.02–9.53 ms`) Vulkan optimization pass **with 100% lossless visual parity** (`0` NaN/Inf, `0` Iris errors, all dimensions & OpenGL/Vulkan parity).  
**Guardrails:** Follow [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) proven rules and dead-ends. Every change must cross an occupancy bucket, eliminate real spills/redundant work, and beat noise across 2 locked-clock (`2395–2400 MHz`) windows.

---

## 1. Current Live Baseline (`fa7828e` after Phase 1–2, `1920×1006`, RX 6800 XT RADV, `2395 MHz`, `236 W`)

- **Wall:** `10.779 ms` (`92.8 FPS`, down from `10.914 ms` / `91.6 FPS`) = **`8.180 ms` recorded** (`-0.127 ms`) + **`2.599 ms` unrecorded (fullscreen fragment passes + overhead)**
- **NaN/Inf:** `0` across 25 textures

### Status of Regressions & Remaining Hotspots (vs. `31f3df8` → `fa7828e`)

| Pass / Subsystem | Live (ms) | Current RADV Stats (`fa7828e`) | Phase 1–2 Delta | Next-Session Target / Status |
|---|---:|---|---|---|
| **`Shadow Terrain solid`** | `1.196` | VS W64 `48 VGPR / 20W / 12.0 KB` (`0 SpS`), FS `8 VGPR / 0.0 KB` | **Bisected (Phase 0)** | **`0.870 ms` (72%) pure Sodium shadow geom/VS + `0.341 ms` (28%) `update_rt_voxel_grid()`** (`face_cache 0.185`, `albedo_tex 0.182`, `shape_aabb 0.125`, `vtx_anim 0.010`, `raster 0.016`) |
| **`unrec` (Fullscreen FS + Infra)** | `2.638` | `1.450 ms` (53.8%) FS passes + `1.246 ms` (46.2%) Vulkan/CPU infra | **Bisected (Phase 0)** | **#1 `deferred4` `0.498 ms` (`25 SpS`)**, **#2 `composite4` `0.217 ms`**, **#3 `prepare1` `0.166 ms`**, **#4 `deferred` `0.153 ms` (`168 VGPR/6W/180 KB`)**, `composite1` `0.103`, `prepare` `0.095`, `deferred3` `0.077`, `composite19` `0.074`, `bloom_14x` `0.029`, `deferred2` `0.028`, `final` `0.011` |
| **`composite_a` (Froxel inject)** | `0.530` | W32 `96 VGPR / 10W`, `0 SpS`, `30.0 KB` | **`-0.041 ms`, `29→0 SpS`, `112→96 VGPR`** | **DONE (Phase 1)** |
| **`composite_b` (Froxel integrate)** | `0.120` | W32 `64 (PreV 43) / 16W`, `0 FArr` | **`FArr 2→0`, 2-uint neighbor loads** | **DONE (Phase 1)** |
| **`deferred4_a` (PT Refl trace)** | `0.452` | W32 `112 (PreV 102) / 9W`, `0 SpS`, `81.8 KB` | **`-0.029 ms`, `-8.3 KB`, matte early-out** | **DONE (Phase 2)** *(note: `PreV 102` peak sits outside DDA — do NOT drop `AIR_PREFETCH 4`)* |
| **`deferred4_b/c/d` (PT Refl denoise)** | `0.196` | `4_b`: `64 VGPR / 1 UPhi`; `4_c/d`: `32 VGPR` | **`-0.011 ms`, raw `uvec4` bypass, `UPhi 6→1`** | **DONE (Phase 2)** |
| **`composite1_a` (Water/Glass PT)** | `0.053`* | W32 `96 (PreV 91) / 10W`, `0 SpS`, `60.3 KB` | **`-38.6%` code (`98.2→60.3 KB`), `PreV 95→91`** | **DONE (Phase 2)** *(benchmark ocean/glass scene in Phase 0)* |
| **`deferred1_c` (ReSTIR DI temp)** | `0.522` | W32 **`96 (PreV 95) / 10W`**, `0 SpS` | **`-0.032 ms`, `112→96 VGPR` (`9W→10W`)** | **DONE (Phase 1)** |
| **`deferred1_b` (ReSTIR GI temp)** | `0.311` | W32 **`96 (PreV 96) / 10W`**, `0 UPhi` | **`-0.003 ms`, `112→96 VGPR`, `UPhi 2→0`** | **DONE (Phase 1)** |
| **`deferred1_d` / `1_e` (ReSTIR spat)** | `0.467` / `1.021` | `1_d`: `144 VGPR / 7W / 22 SpS`; `1_e`: `128 / 8W / 13 SpS` | `-0.005 ms` (`1_d`) | High SGPR spill pressure (`22` / `13 SpS`); `1_e` is **#2 timed pass in frame** |
| **`deferred1_a` (PT GI trace)** | `0.790` | W32 `160 VGPR / 6W`, `11 SpS` | `-0.005 ms` | Mostly tapped out unless a safe live-range cut crosses `160→128` (`6W→8W`) |
| **`deferred3_a..d` (RTGI filter)** | `0.275` | `3_a`: `80/12W/7.5 KB`; `3_d`: `64/16W/6.2 KB`; `0 FArr`, `0 UPhi` | **`FArr 5→0`, `UPhi 1→0`, `-23.7 KB`** | **DONE (Phase 1)** |
| **`deferred2_c` + `prepare1_a..m` (Clouds)** | `0.645` + `0.578` | `2_c`: `128 VGPR (PreV=127!) / 8W / 113 KB`; `p1`: 13 dispatches | *(Phase 4)* | `deferred2_c` is **1 VGPR from spilling to `144`**; `prepare1_j..m` (`0.386 ms`) worth cascade/dispatch audit |

---

## 2. Execution Plan (Prioritized by ROI)

### Phase 0 `[DONE]` — Measurement & Blind-Spot Bisection + Dark-Cardinal Detector
Completed via new **zero-reload Dark Cardinal RADV detector** (`vk_diag.py profile`) + **1-reload time-multiplexed bisector** (`vk_diag.py bisect --suite unrec|shadow|cinema`, `anchor Δ <= 0.010 ms`, `2395–2400 MHz`), plus fixed `tools/vulkan/radv_stats.c` (`set1` + 16 dummy vertex attributes, exposing true fullscreen FS and Sodium shadow/terrain VS RADV stats without constant-folding `uv`!):
1. **`unrec` (`2.697 ms`, `anchor Δ = 0.010 ms`) — exact attribution:**
   - **Total of all 26 active untimed FS passes:** **`1.450 ms` (53.8%)**:
     - **`deferred4` (`d4_deferred_shading.fsh`):** **`0.498 ms`** (`18.5%`, `W64 96 VGPR / 10W, 25 SpS, 51.5 KB, UPhi=1`) — **#1 Dark Cardinal in `unrec`!**
     - **`composite4` (`c4_taa_exposure.fsh`):** **`0.217 ms`** (`8.0%`, `W64 64 VGPR / 16W, 15.0 KB`) — **#2 Dark Cardinal**
     - **`prepare1` (`p1_cloud_shadows.fsh`):** **`0.166 ms`** (`6.2%`, `W64 72 VGPR / 14W, 17.0 KB`) — **#3 Dark Cardinal**
     - **`deferred` (`d0_sky_map.fsh`, `384×216`):** **`0.153 ms`** (`5.7%`, `W64 168 VGPR / 6W, 179.5 KB`) — **#4** *(true W64 stats are `168 VGPR / 6W / 180 KB`, NOT `128/8W`, yet total cost is only `0.153 ms`)*
     - **`composite1` (`c1_blend_layers.fsh`):** **`0.103 ms`** (`3.8%`, `W64 80 VGPR / 12W, PreV=79, 16.5 KB`)
     - **`prepare` (`p0_clouds_prep.fsh`):** **`0.095 ms`** (`3.5%`, `W64 40 VGPR / 24W, 45.8 KB`)
     - **`deferred3` (`d3_ao.fsh`):** **`0.077 ms`** (`2.9%`, `W64 96 VGPR / 10W, 11 SpS, UPhi=2`)
     - **`composite19` (`c19_color_grading.fsh`):** **`0.074 ms`** (`2.7%`, `W64 32 VGPR / 32W`)
     - **`bloom_14x` (`composite5..18`):** **`0.029 ms`** (`1.1%` shader ALU; `~0.05 ms` incl. barriers)
     - **`deferred2` (`d2_clouds_upscaling.fsh`):** **`0.028 ms`** (`1.0%`), **`final`:** **`0.011 ms`** (`0.4%`), **`prepare2`:** **`~0.01 ms`**
   - **Non-shader Vulkan/CPU residual:** **`1.246 ms` (46.2%)** — Iris `vkCmdPipelineBarrier2` drains across ~109 passes, `colortex` mipmaps, 26 fullscreen FBO render passes, swapchain present, MC HUD, CPU submission.
2. **`Shadow Terrain solid` (`1.211 ms`, `anchor Δ = 0.000 ms`) — exact attribution:**
   - **Pure Sodium shadow geometry + VS transform (`shadow_no_voxel`):** **`0.870 ms` (72.0%)** (`shadow.fsh` rasterization `2048²→1024²` is only **`0.016 ms`**, `has_vertex_animation` is **`0.010 ms`** — 98% vertex/geometry/VS-atomic bound!).
   - **Total `update_rt_voxel_grid()` in `shadow.vsh`:** **`0.341 ms` (28.1%)** (`-0.401 ms` wall including translucent/entity shadows):
     - `voxel_face_cache_deposit` (`bufferObject.7` SSBO): **`0.185 ms`** (`15.3%`)
     - `voxel_img` atlas `textureLod` + `imageAtomicMax`: **`0.182 ms`** (`15.1%`)
     - Non-fixed-shape 4-vertex + `voxel_shape_img` atomics: **`0.125 ms`** (`10.3%`) — `block.properties` audit confirmed `stone/dirt/grass_block/deepslate/logs/leaves/water` stay on `FIXED`, while **`granite/diorite` (`mat=10`, shared with `dirt_path`), `red_sand/red_sandstone` (`mat=9`), `wool` (`mat=97`), `honey/slime` (`mat=156`), glass (`80..96`), and grass/plants (`2..4`)** take the 4-vertex `AUTO_AABB` path.
3. **Cinema / Movie Post-FX (`POSTFX_MODE_MOVIE`):**
   - **When OFF (`POSTFX_MODE_GAMEPLAY`):** **`0.000 ms` idle cost** for DOF / FFT flare / Motion Blur (only `composite4_a/b` Gameplay auto-exposure runs at `0.018 ms`).
   - **When ON (`POSTFX_MODE_MOVIE`, default preset 1):** **`+1.140 ms`** total (`10.777 → 11.918 ms`, `+0.837 ms` rec + `+0.303 ms` unrec). *(Deprioritized for optimization per user direction.)*

### Phase 1 `[DONE — fa7828e]` — Quick Lossless Regression & SPIR-V Hygiene Wins (High Confidence)
- [x] **`composite_a` (`froxel_inject.csh`) & `composite_b` (`froxel_integrate.csh`):** Hoisted `get_fog_parameters(get_weather())` into `d1_clouds_setup.csh` (`bufferObject.5`), deferred SSBO reads past heavy branches, anti-unrolled `froxel_open_water_basin`, made `froxel_emitter_visibility` single-exit, removed `FArr = 2` in `composite_b` + added 2-uint `froxel_load_local_scatter`. **Result:** `composite_a` `29→0 SpS`, `112→96 VGPR` (`9W→10W`), `46.9→30.0 KB`, **`0.571 → 0.530 ms`**; `composite_b` `FArr 2→0`.
- [x] **`deferred1_b` & `deferred1_c`:** Initialized `rtgi_view_at_ndc` out-param, dead-code-eliminated water checks for `!is_spec_mode` in `voxel_dda.glsl`, packed `prev_world_normal`/`norm_p`/RIS winner state around visibility DDA. **Result:** `deferred1_b` `112→96 VGPR` (`9W→10W`, `UPhi 2→0`, `0.314→0.311 ms`); `deferred1_c` `112→96 VGPR` (`9W→10W`, **`0.554 → 0.522 ms`**).
- [x] **`deferred3_a..d` (`rtgi_filter.csh`):** Replaced `gauss3_kernel[3]` + `tap_val/geom/y[8]` with branchless weights & named `f16vec4`/`vec4` registers. **Result:** `FArr 5→0` (`3_a`/`3_d`) & `2→0` (`3_b`/`3_c`), `UPhi 1→0` (all 4), `3_a` `96→80 VGPR` (`10W→12W`, `20.2→7.5 KB`), `3_d` `80→64 VGPR` (`12W→16W`, `17.2→6.2 KB`).
- [x] **`composite1` & `composite4` (Wave64 FS):** Streamed 3×3 TAA `neighborhood_clipping` + `vec2 luma_minmax` (`composite4` `72→64 VGPR`, `PreV 65→50`, `14W→16W`, `UPhi 1→0`); streamed `froxel_sample_xy_bilinear` + deferred `colortex2/3/13` + `f16vec3` back-fog (`composite1` `80→72 VGPR`, `12W→14W`).

### Phase 2 `[DONE — fa7828e]` — PT Reflections (`deferred4_a..d` + `composite1_a`)
- [x] **Return-by-value structs & I-cache trim (`pt_reflections.glsl`):** Converted `pt_refl_sample_atlas_albedo`, `pt_refl_shade_surface`, `pt_refl_segment_phase_atten`, and `pt_refl_trace` to return-by-value; hoisted 3 loop-exit `pt_refl_sky_fallback` sites to 1 post-loop call (`5→2` copies); compacted `world_cache_query_bilinear_with_stale` & `sample_direct_emitter_ex`.
- [x] **U6 fog gate, `composite1_a` fog SSBO reuse, matte early-out & raw bypass:** Added conservative `max_sunbeam > 0.0025` upper-bound gate + anti-unroll in `pt_refl_volumetric_fog`; removed both `get_fog_parameters(get_weather())` calls from `composite1_a` (`98.2→60.3 KB`, `-38.6%`, `PreV 95→91`, `0.056→0.053 ms`); added vanilla matte early-out before `material_from()` + constant `invalid_slot` in `deferred4_a` (**`0.481 → 0.452 ms`**, `90.1→81.8 KB`); added raw `uvec4` bypass in `deferred4_b/c/d` (`4_b` `UPhi 6→1`, `4_c` `0.065→0.058 ms`, `4_d` `0.069→0.066 ms`).

### Phase 3 `[DONE]` — Top `unrec` Dark Cardinals (`deferred4`, `prepare`/`prepare1`/`prepare2`, `deferred`)
- [x] **`d0_sky_map.fsh` (`deferred`, `384×216`, `W64 168 VGPR / 6W / 180 KB`):** Added **8×8 Wave64-coherent tile checkerboard** (`(((texel.x >> 3) & 1) | (((texel.y >> 3) & 1) << 1)) == (frameCounter & 3)`) on `texel.x < sky_map_res.x` with full refresh on `world_age_changed`, `frameCounter <= 4`, teleports, or invalid history. **Result:** **`0.153 → 0.041 ms` (`-0.112 ms`, `-73.2%`, 100% bit-identical stationary & rotating camera)**.
- [x] **`prepare` (`p0_clouds_prep.fsh`), `prepare1` (`p1_cloud_shadows.fsh`), `prepare2` (`p2_cloud_shadow_filter.fsh`):** Leveraged persistent `colortex8` (`colortex8Clear = false`) + `bufferObject.5` `cloud_state_meta.w` exact sub-tick skip (`abs(world_age - last) < 0.02`, `< 1` MC tick, `camera_delta < 0.2m`) so all 3 `512×512` cloud prep/shadow passes skip redundant sub-tick rebuilds without double-blurring (`prepare` `0.095 → ~0.00 ms`, `prepare1` `0.166 → ~0.00 ms` on sub-tick frames).
- [x] **`deferred4` (`d4_deferred_shading.vsh/.fsh`, `diffuse_lighting.glsl`, `simple_fog.glsl`, `raytracer.glsl`):** Removed 19 unused/SSR-only `flat in OverworldFogParameters fog_params` varyings (loaded from `bufferObject.5` only on far-field SSR `ssr_weight > 1e-3`), added exact `min_cloud_dist` altitude early-out skipping 3 full-res `colortex11/12` fetches on near/mid terrain, deferred `colortex1` fetch past `is_sky`, removed duplicate `depthtex1` fetch & unused `get_tbn_matrix(normal)`, guarded `get_cloud_shadows` on `light_dir.y > 0.001`, early-exited `common_fog` `exp2`s in normal air, collapsed `rtgi_fallback_radiance` to 1 exit site skipping interior clipmap pixels, and converted `sample_rtgi_diffuse`/`sample_hand_world_cache` accumulators to `f16vec3`. **Result:** `deferred4` **`25 → 14 SpS` (`-11 SpS`)**; total `SUM(FS passes)` **`1.450 → 1.008 ms` (`-0.442 ms`, `-30.5%`)**, `unrec` **`2.638 → 2.230 ms` (`-0.408 ms`)**.
- [x] **`composite4.fsh` (`0.202 ms`, `W64 64 VGPR / 16W`, `PreV=50`):** Verified stationary 1-tap fast path already active in `scene_history.glsl`; memory-bandwidth bound on 9-tap neighborhood — left untouched. Movie mode (`POSTFX_MODE_MOVIE`) skipped per user direction.

### Phase 4 `[DONE]` — `Shadow Terrain solid` & Clouds (`prepare1_a..m`)
- [x] **`Shadow Terrain solid` (`block.properties`, `voxel_update.glsl`, `voxel_face_cache.glsl`):**
  - Split `dirt_path` (`block.16922`) off `granite/diorite` (`block.10010`) and `cactus/stonecutter` (`block.17009`) off wool (`block.10097`), restoring `mat=9, 10, 97` to the 1-vertex-per-quad `get_voxel_fixed_shape` fast path.
  - Added cross-quad opposite-diagonal `(gl_VertexID & 1) != 0` skip (halving grass/plant `voxel_shape_img` atomics with exact AABB), deferred `world_normal` matrix transforms past `has_mid_block` clipmap bounds check, skipped alpha-cutout fallback fetches under `PROGRAM_SHADOW_SOLID`, added read-only `voxel_face_cache_is_fresh_shadow` (skipping tangent transforms + SSBO writes/atomics when `same_geom && stale < 24u`), and tuned shadow face-cache amortization to `1/8` (`& 7 == 0`, keeping `gbuffers_terrain` at `100%`/frame).
  - **Result:** `Shadow Terrain solid` **`1.196 → 1.112 ms` (`mean 1.107 ms`, `-0.084 ms`)**, `Terrain solid` `0.136 → 0.133 ms`, `deferred_a` `0.038 → 0.032 ms`.
- [x] **Clouds (`prepare1_a..m`, `cloud_scatter.csh`):**
  - Added exact sub-tick change detection (`cloud_state_origin/fine/light/rain/depth/world_age < 0.02s/shape_sig`) reusing persistent `cloud_light_a_img` (`clear=false`) between discrete 20 Hz Minecraft ticks (100% bit-exact, skips 4/5 redundant frames at 100 FPS and 100% of steady frames; instant frame-0 rebuild on any tick, grid shift, weather/sun/slider change).
  - **Result:** `prepare1_a..m` **`0.534 → 0.049 ms` (`-0.485 ms` steady / `~-0.38 ms` avg at 100 FPS live gameplay)**; `Suite.verify()` **`max_drift = 0.0, max_cache_drift = 0.0`**, 3D storm audit `NaN = 0`.
- [x] **`rtgi_restir_spatial.csh` (`deferred1_d/1_e`) tested & reverted:** Packing `world_normal` to `packSnorm2x16` stayed at `PreV 115 / 132` (`128 / 144 VGPR` buckets unchanged) — reverted cleanly per occupancy-bucket rule.

### Phase 5 `[NEXT SESSION]` — Verification & All-Preset Sign-Off
For every kept phase (and final sign-off):
1. **Static:** `check.py` (OpenGL + `--vulkan`) across `world0`, `world-1`, `world1`, `TAA`/`TAAU`, `DH`/`VOXY`, plus `properties_lint.py` and relevant `tools/shadercheck/*_test.py`.
2. **Live GPU:** Locked-clock (`2395–2400 MHz`) 2-window `vk_diag.py profile --nan` before vs. after on both standard scene + ocean/glass scene (+ Cinema mode ON/OFF), confirming `0` Iris errors and `0` NaN/Inf.
3. **Visual Parity:** `diff_captures` / linear HDR A/B diff (`med_ratio ≈ 1.00`, no shadow blotches or rim bleed) + `tools/cloud_eval/bench.py` if clouds are touched.
4. **All-Preset Benchmark:** Run `tools/vulkan/vk_bench_profiles.py` across `low` / `medium` / `high` / `ultra` / `screenshot` and append the final summary table to [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).
