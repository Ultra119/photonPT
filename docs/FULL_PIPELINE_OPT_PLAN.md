# Pipeline Optimization & Architectural Upgrade Plan (Cross-Vendor GPU)

**Updated:** 2026-12-27  
**Branch:** `copy-arena`  
**Baseline Commit:** `23bae47` (*T1 3D Froxel Volumetric Fog + cave/underwater adaptive WB guard*)  
**Target GPUs:** Cross-vendor (**NVIDIA** Turing/Ampere/Ada/Blackwell, **AMD** RDNA2/3/4, **Intel Arc** Xe/Xe2) — register pressure, instruction-cache footprint, memory bandwidth, warp/wave divergence, and replacing layered heuristics with cleaner modern techniques.

---

## 1. Active Work Tracks (Remaining Bottlenecks & Upgrades)

| Track | Subsystem / Passes | Current Signal / Issue | Target Upgrade | Priority |
|---|---|---|---|---|
| **T1** | **3D Froxel Volumetric Fog (`composite_a/b`, `c1`, `d4`, `weather/fog`)** | **DONE (`3c560d3`, `23bae47`)** — replaced `c0_vl`, 18-tap bilateral, and legacy `BORDER_FOG` (`-1,413` lines); `bufferObject.6` 4×4×4 brick-tiled SSBO (`0` custom `image.*`), `comp_a=0.135–0.188 ms`, `comp_b=0.021 ms`, `c1` `96→80 VGPR / MaxWaves 5→6`, `high` `9.03→8.75 ms` | Promoted **T1b** below to P0 | **DONE** |
| **T1b** | **Local RT Emitters in 3D Froxel Fog (`froxel_inject.csh`, `froxel_integrate.csh`)** | **DONE** — depth-clamped (`depthtex1` 4-tap max) `2×2×2` Level-2 (`32³`, `R = 14` blocks) 2-sample antithetic-stratified local emitter injection over `bufferObject.4` with R4 STBN epoch anti-cycling, analytic froxel-segment `atan` integration (`r₀² = max(0.70, 0.10·ds²)`, two-lobe Mie `0.45·HG(0.66)+0.35·HG(0.32)+0.20·iso`), 100% roof-tight voxel DDA (cubes + stairs + slab interval + stained-glass tint + leaves), and a depth-aware 3×3 Gaussian XY + Z bilateral filter in `froxel_integrate.csh`; **`comp_a` `96 VGPR / 5W / 0 spill`, `comp_b` `64 VGPR / 8W / 0 spill`**, live 874-emitter storm **`comp_a = 0.476 ms`, `comp_b = 0.099 ms`**, `rel Δ p50/p95 = 0.24%/3.99%`, `0` leaks, `0` NaN/Inf | — | **DONE** |
| **T2** | **Fullscreen Fragment Chain (`deferred4`, `composite4`, `composite21`)** | **DONE (`63e5d51`)** — bisected `frag_unrec` (`3.26 ms`: `TAA=0.36`, `AO=0.26`, `FXAA=0.09`, `SSR=0.10`, `TAAU 0.5=-0.88 ms`); `d4` **`VGPR 128→96 / MaxWaves 4→5`** (+25% occupancy); `c4` stationary/center-texel fast path (`16.7→12.1 KB`); dropped `FXAA` on `profile.ultra` (`frag_unrec 3.26→3.16 ms`) | — | **DONE** |
| **T3** | **Shadow Raster & Lint Hygiene (`shadow.vsh`, `voxel_update.glsl`, `tools/shadercheck/`)** | **DONE (`63e5d51`)** — mapped vanilla full-cube terrain to fixed-shape `block.10103` (`103u→0u` in `material_from`), exact clipmap AABB early-out, `existing_voxel >= header_bits` skip, & dropped unused `shadow_solid.vsh` exports (`Shadow Terrain solid 1.751→1.662 ms`, `Terrain solid 0.336→0.304 ms`); removed dead `CLOUDS_CIRRUS_LIGHTING_STEPS` and updated `stage_contracts_test.py` (`I8/I13/I14`) | — | **DONE** |
| **T4** | **Contact AO (`d3_ao.fsh`, `rt_ao.glsl`, `voxel_dda.glsl`, `d4`)** | **DONE** — dedicated ~40-line Micro-Voxel AO DDA (`start_payload` hoisted once per pixel), smooth quadratic falloff `1-(t/r)²`, 3D `stbn_tex` blue noise, stationary history fast path, & fused half-res AO+RTGI upsample in `deferred4.fsh`; **`d3_ao` `112→80/96 VGPR`, code `-43..-61%`, `d4` `-4.1 KB`**; live indoor **`AO NET COST 0.49 → 0.10 ms` (-80% / 5× faster, `wall 11.42 → 11.03 ms`)** | — | **DONE** |
| **T6** | **RTGI Temporal Adaptation (`rtgi_temporal.csh`, `rtgi_filter.csh`)** | Three separate 3×3 loops (cutout fallback, `rtgi_neighborhood_change` + `evidence` thresholds, `isolated_peephole`) + double 2nd-max despeckle | Replace manual `evidence` / 3×3 change detection with **Dual-History (Fast / Slow EMA, ReBLUR-style)** for instant torch/door adaptation without false ReSTIR noise resets | **P0** |
| **T5a** | **Water Pass Cleanup (`gbuffers_water.fsh`)** | `gbuffers_water.fsh` is the only `gbuffers_*` pass with spills (**`128 VGPR, 50 SGPR spills, 35.8 KB`**); vertical waterfall faces skip behind-air fog & brighten at grazing side walls | Split/clean water vs stained-glass & vertical waterfall paths in `gbuffers_water.fsh` (`0` spills, `VGPR <= 96`) and fix waterfall fog/grazing brightness | **P1** |
| **T5b** | **Near-Field Voxel RT Specular Reflections (replaces near SSR)** | Near-field SSR suffers from screen-edge disocclusion and misses off-screen walls/ceilings/emitters; Hi-Z SSR pyramid skipped since near reflections are moving to RT | Replace near-field SSR (inside `RT_CLIPMAP_SIZE`) with **Voxel RT Specular Reflections** (`voxel_sampler` + `rtgi_world_cache` / sky), keeping lightweight SSR only as distant fallback | **P2** |
| **T7** | **Post-Processing & Frame Clears (`composite5..18`, `Clear textures`)** | 14 separate FBO passes for Bloom (`0.15 ms` @ 1080p, `~0.4–0.6 ms` @ 4K); `Clear textures` (`0.13 ms`/frame) | Audit `colortex0..15` `clear = false` where overwritten every frame; consolidate Bloom into 2–3 Wave32 compute passes (**Dual Kawase / SPD** with shared memory) if `>= 0.10 ms` win @ 1080p | **P2** |

---

## 2. Implementation Notes per Track

### T1 (DONE — `3c560d3`, `23bae47`): 3D Froxel Volumetric Fog
- Replaced `c0_vl` (`composite.fsh/vsh`, `raymarched.glsl`, `water_fog_vl.glsl`, `end_fog_vl.glsl`), 18-tap bilateral in `c1_blend_layers.fsh`, legacy `BORDER_FOG`, and dead `colortex7` fog buffer with `composite_a.csh` (`froxel_inject.csh`, Wave32 `4×4×2`, `80 VGPR / 6 waves / 0 spills`) and `composite_b.csh` (`froxel_integrate.csh`, Wave32 `8×4`, `48 VGPR / 10 waves / 0 spills`).
- Stored in `bufferObject.6` (`4×4×4` brick-tiled SSBO, `6×FP16` RGB scattering + RGB transmittance, `0` custom `image.*` slots; `FROXEL_QUALITY` `Low/Medium/High/Ultra` in `screen.fog`).
- Covers Overworld air (coupled to `get_cloud_profile()` weather + 3D `voxel_sampler` roof/sky visibility), Underwater, End, Nether, subtle held-light haze, seamless analytic far-field stitch (`DH`/`VOXY`/sky), exact translucent segment & cloud split, simple `common_fog` preserved for indoor caves (`CAVE_FOG`), and `!VL` analytic fallback for `profile.low`.
- Also gated outdoor adaptive WB in `c19_color_grading.vsh` off underground and underwater (`23bae47`).
- *Future optional follow-up (**T1b**):* inject local world emitters (`rtgi_emitter_index`) into `froxel_inject.csh` using the already-reserved SSBO header/format.

### T2 (DONE): Fullscreen Fragment Chain (`deferred4`, `composite4`, `composite21`)
- Bisected live `frag_unrec` (`3.26 ms` @ `1920×1006`, `2395–2400 MHz`): `TAA = 0.36 ms`, `RT AO = 0.26 ms`, `FXAA = 0.06–0.09 ms`, `SSR = 0.05–0.10 ms`; `TAAU_RENDER_SCALE=0.5` dropped `frag_unrec` by `-0.88 ms` (`3.26 → 2.39 ms`), isolating `~1.17 ms` scaled fragment cost vs `~2.1 ms` full-res post + CPU/present floor.
- `d4_deferred_shading.fsh` + `diffuse_lighting.glsl` + `specular_lighting.glsl` + `raytracer.glsl`: collapsed 12× unrolled `sample_hand_world_cache()` into 1 anti-unrolled loop, deferred `read_clouds_and_aurora()` past diffuse/SSR, ran `sample_rt_ao()` + `SHADOW_PCF` load + `sample_rtgi_diffuse()` before `material_from()`/`gbuffer_data_1`, and tightened `trace_specular_ray()` live ranges → ACO **`VGPR 128 → 96`, `MaxWaves 4 → 5`** on both `ultra` and `high`.
- `c4_taa_exposure.fsh` + `scene_history.glsl`: added exact stationary-camera & center-texel fast paths (skipping 5-tap Catmull-Rom + 2×2 reprojection when bit-identical) and anti-unrolled the 3×3 fallback (`Code 16.7 → 12.1 KB`, `VGPR=64, MaxWaves=8, Spill=0/0`).
- Disabled redundant `FXAA` on `profile.ultra` (`!FXAA`; `TAA` is active and sharper without post-TAA FXAA blur).

### T3 (DONE): Shadow Raster & Static Check Hygiene
- `block.properties` + `material.glsl` + `voxel_update.glsl` + `shadow.vsh`: moved guaranteed vanilla full-cube terrain blocks into fixed-shape `block.10103` (mapped `103u → 0u` in `material_from()` for bit-identical hardcoded specular), moved `(gl_VertexID & 3) != 0` early-out ahead of matrix multiplies, replaced the `198 m` bounding-sphere check with an exact voxel-space AABB early-out, skipped duplicate atlas fetches / `imageAtomicMax` when `existing_voxel >= header_bits`, and removed unused `uv`/`material_mask`/`tint` outputs in `PROGRAM_SHADOW_SOLID` → `Shadow Terrain solid 1.751 → 1.662 ms`, `Terrain solid 0.336 → 0.304 ms` (`shadow.vsh` ACO `32 VGPR / 16 waves / 0 spills`).
- Removed dead `CLOUDS_CIRRUS_LIGHTING_STEPS` from `settings.glsl`, `shaders.properties`, and `en_US.lang` (`properties_lint.py` → `0` errors), and updated `stage_contracts_test.py` (`I8/I13` froxel `shadowtex1` and `I14` `shadow_pcf_3d`) so all 17 unit/contract/lint tests pass.

### T4 (DONE): Micro-Voxel Contact AO + Fused Half-Res Upsample
- `voxel_dda.glsl` + `rt_ao.glsl` + `d3_ao.fsh`: replaced `trace_any_hit()`'s call to the 591-line `trace_voxel_segment()` with a dedicated compact Micro-Voxel AO DDA (`trace_any_hit_cached` + `voxel_ao_box_hit`), hoisting the starting-cell `voxel_grid` fetch once per pixel before the `RT_AO_RAYS` loop (rays staying in the starting air cell exit with zero 3D fetches), adding a stationary-camera fast path in `gather_ao_history()`, and upgrading quality with smooth physical quadratic distance falloff (`1.0 - sqr(hit_dist / RT_AO_RADIUS)`) + 3D `stbn_tex` blue-noise sampling (replacing `noisetex.b` white noise).
- `diffuse_lighting.glsl` + `d4_deferred_shading.fsh`: fused half-res `colortex6.r` AO upsampling directly into `sample_rtgi_diffuse()`'s existing 4-tap bilateral loop when `RTGI_RESOLUTION == 1` (`medium`/`high`/`ultra`), eliminating the redundant full-res `sample_rt_ao()` 4-tap pass (`d4` code `-4.1 KB`, `Spill 43 → 38`), plus skipped AO sampling on open-sky `SHADOW_SSRT` pixels (`light_levels.y == 1.0 && nightVision == 0`).
- Live worst-case 100%-interior scene (`1920×1006`, `2400 MHz`, `223 W`, `0` NaN/Inf): `wall` **`11.42 → 11.03 ms` (`-0.39 ms`)**, `frag_unrec` **`3.28 → 2.88 ms` (`-0.40 ms`)**, total **AO net cost `0.49 → 0.10 ms` (-80%, 5× faster)**.

### T1b (DONE): Local RT Emitters in 3D Froxel Volumetric Fog (`froxel_inject.csh`)
- Added `froxel_local_emitter_scattering()`, `froxel_segment_phase_atten()`, and `froxel_emitter_visibility()` in `shaders/program/fog/froxel_inject.csh` reading `bufferObject.4` (`rtgi_emitter_index_buf`, `#ifdef RTGI_EMITTER_SAMPLING`, `0` extra `image.*` slots).
- **Zero roof/wall leaks:** 4-tap `depthtex1` max-depth culling skips froxels hidden behind opaque roofs/walls (`z0 > max_surface_z + 0.15`) and clamps boundary slices straddling a roof strictly to the camera-facing side (`min(d_sample, max_surf_d - 0.12)`). All stairs (`VOXEL_SHAPE_STAIRS_*`) block 100% like cubes, slabs check the exact `[y_enter, y_exit]` interval, and visibility rays always originate strictly from depth-clamped `vpos`.
- **Dramatic, smooth halos at any distance:** Scans the `2×2×2` Level-2 (`32³`) window (`R_max = 14` blocks, exact C¹ seam-free with `(1 - d/14)^1.5` falloff so outdoor lamps/villages illuminate surrounding mist), takes **2 antithetic-stratified samples** (`fract(stbn + 0.5)` with an R4 low-discrepancy epoch shift breaking the 64-frame STBN cycle, each with its own `<= 14`-block visibility ray), analytically integrates `phase / (r(s)² + r₀²)` across `[d0, d1_emit]` with `r₀² = max(0.70, 0.10·ds²)`, `gain = 3.8`, and two-lobe Mie `0.45·HG(0.66) + 0.35·HG(0.32) + 0.20·iso`, and applies a **depth-aware 3×3 Gaussian XY + Z bilateral filter** in `froxel_integrate.csh` (`64 VGPR / 8 waves / 0 spills / 3.6 KB`) to eliminate froxel-grid noise squares and blobs without crossing depth silhouettes.
- **Verified (`1920×1006`, `2400 MHz`, `227 W`, `874`-emitter thunderstorm):** ACO **`comp_a` `CS W32 VGPR=96, MaxWaves=5, 0 spills`**, **`comp_b` `CS W32 VGPR=64, MaxWaves=8, 0 spills, 3.6 KB`** across all 3 dimensions; live **`comp_a = 0.476 ms`**, **`comp_b = 0.099 ms`**, `integ scatter p99/max = 0.070 / 0.335`, 3D filter + R4 epoch slashed temporal noise `3.2–4.7×` (`rel p50 = 0.24%, p95 = 3.99%, p99 = 8.83%`), `0` roof leaks, `0` Iris errors, `0` NaN/Inf.

### T5a / T5b (Revised — Hi-Z SSR dropped in favor of Near-Field RT Reflections)
- **T5a (P1 — `gbuffers_water.fsh`):** Still needed regardless of SSR vs RT reflections — unspill `gbuffers_water.fsh` (`50 → 0` SGPR spills, `VGPR <= 96`) by separating water vs stained-glass/ice paths, checking loop unrolling in `water_waves.glsl` / `water_caustics.glsl`, and fixing vertical waterfall behind-fog skipping & grazing side-wall brightness.
- **T5b (P2 — Near-Field Voxel RT Specular Reflections):** Instead of spending a compute pass on a Hi-Z SSR pyramid for near-field reflections, trace glossy/mirror RT reflections directly against `voxel_sampler` + `rtgi_world_cache` inside `RT_CLIPMAP_SIZE` (solving screen-edge disocclusion and off-screen emitters/ceilings), keeping lightweight SSR only for distant screen-space fallback.

### T6 (P0): Dual-History RTGI Temporal Adaptation (`rtgi_temporal.csh`)
- Replace `rtgi_neighborhood_change` (3×3 loop) + manual `evidence` thresholds with parallel fast (~4-frame) and slow (32–64-frame) EMA histories so broken/placed emitters and moving doors adapt immediately without false ReSTIR noise resets.

### T7 (P2): Buffer Clears & Compute Bloom
- Audit every `colortex0..15` clear flag in `shaders/shaders.properties` and set `clear = false` where unconditionally overwritten.
- Evaluate Dual Kawase / SPD compute bloom only if net GPU win is `>= 0.10 ms` at 1080p (or `>= 0.25 ms` at 1440p/4K) with identical Karis firefly stability.

---

## 3. Verification Gate (All Tracks)
Every kept change must satisfy:
1. **Cross-vendor cleanliness:** standard GLSL only; gains from lower register pressure, fewer fetches, smaller I-cache, or better algorithms.
2. **Static checks:** `check.py` on touched wrappers across profiles (`low`–`screenshot`) and dimensions (`world0`/`world-1`/`world1`), relevant `tools/shadercheck/*_test.py` (and `run_checks.sh` once T3 cleans lint).
3. **Visual & numeric parity:** `find_nan_source == 0`, linear HDR / `diff_captures` parity across outdoor forest, indoor cave, and water/sunset vistas.
4. **Live profiling:** 2-window median GPU ms + TDP + `pp_dpm_sclk` at locked clocks; revert any change whose net gain is within noise (`< 0.03 ms`).
