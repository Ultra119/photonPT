# Post-Feature Lossless GPU Optimization Plan (2026-12-30)

**Baseline Commit:** `31f3df8` (`copy-arena`, after PT Reflections + Glass/Water, 4× Sky Map, Froxel Fog revamp, Cinema Camera/Post-FX, Decoupled Voxel Shapes, and WorldCache/RTGI fixes)  
**Target:** Recover the `~1.3–1.8 ms` added since the `2729828` (`9.02–9.53 ms`) Vulkan optimization pass **with 100% lossless visual parity** (`0` NaN/Inf, `0` Iris errors, all dimensions & OpenGL/Vulkan parity).  
**Guardrails:** Follow [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) proven rules and dead-ends. Every change must cross an occupancy bucket, eliminate real spills/redundant work, and beat noise across 2 locked-clock (`2395–2400 MHz`) windows.

---

## 1. Current Live Baseline (`31f3df8`, `1920×1006`, RX 6800 XT RADV, `2395 MHz`, `237 W`)

- **Wall:** `10.844 ms` (`92.2 FPS`) = **`8.308 ms` recorded** + **`2.536 ms` unrecorded (fullscreen fragment passes + overhead)**
- **NaN/Inf:** `0` across 25 textures

### Regressions & New Hotspots vs. Previous Optimized Baseline (`4fb965d` / `b6ccb06`)

| Pass / Subsystem | Live (ms) | Current RADV Stats | Previous (`b6ccb06`) | Concrete Red Flag |
|---|---:|---|---|---|
| **`Shadow Terrain solid`** | `1.195` | VS + FS (`shadow.vsh`) | `1.291` *(RD 12+)* | **#1 pass even at RD=4** — audit `5c2af13` shape decode, non-fixed-shape blocks, & `bufferObject.7` writes |
| **`unrec` (Fullscreen FS)** | `2.536` | Wave64 FS passes | `2.48–3.11` | **`deferred` (`d0_sky_map.fsh`) is now 4× pixels (`384×216`), `128 VGPR / 8W / 159 KB`**; `deferred4` `25 SpS`; `composite1` `64→80 VGPR`; `composite4` `64→72 VGPR`; Cinema Post-FX untimed |
| **`composite_a` (Froxel inject)** | `0.571` | W32 `112 VGPR / 9W`, **`29 SpS`**, `46.9 KB` | `96 VGPR / 10W`, `0 SpS`, `0.476 ms` | **Regressed `+0.10 ms` & highest SGPR spill count in pack (`29 SpS`)** after fog revamp (`d72ef99`/`b8f1d8c`) |
| **`composite_b` (Froxel integrate)** | `0.116` | W32 `64 VGPR / 16W`, **`FArr = 2`** | `0.099 ms`, `0 FArr` | **2 SPIR-V Function arrays (`FArr`)** introduced in filter/integration |
| **`deferred4_a` (PT Refl trace)** | `0.481` | W32 `112 VGPR / 9W`, **`UPhi = 5`**, `90.1 KB` | `112 VGPR / UPhi = 3` | New U1–U6 features added `UPhi 3→5`, `90 KB` I-cache, and U6 fog march runs even in clear dry air |
| **`deferred4_b/c/d` (PT Refl denoise)** | `0.206` | `4_b`: `64 VGPR`, **`UPhi = 6`** | `0.040 ms` (`4_b`) | Verify LDS/fast-path overhead when glossy coverage is moderate |
| **`composite1_a` (Water/Glass PT)** | `0.056`* | W32 `96 VGPR / 10W`, `98.2 KB`, **`UPhi = 2`** | *(new)* | *Scales linearly with water/glass screen area (oceans/greenhouses → `0.5–1.0+ ms`); `98 KB` code & U6 march* |
| **`deferred1_c` (ReSTIR DI temp)** | `0.555` | W32 **`112 VGPR / 9W`**, **`UPhi = 5`** | **`96 VGPR / 10W`** | **Regressed `96→112 VGPR`** (`10W→9W`) + `5 UPhi` |
| **`deferred1_b` (ReSTIR GI temp)** | `0.315` | W32 **`112 VGPR / 9W`**, `UPhi = 2` | **`96 VGPR / 10W`** | **Regressed `96→112 VGPR`** (`10W→9W`) |
| **`deferred1_d` / `1_e` (ReSTIR spat)** | `0.473` / `1.021` | `1_d`: `144 VGPR / 7W / 23 SpS`; `1_e`: `128 / 8W / 14 SpS` | Same | High SGPR spill pressure (`23` / `14 SpS`); `1_e` is **#2 pass in frame** |
| **`deferred1_a` (PT GI trace)** | `0.796` | W32 `160 VGPR / 6W`, `11 SpS` | `160 VGPR / 6W` | Mostly tapped out unless a safe live-range cut crosses `160→128` (`6W→8W`) |
| **`deferred3_a..d` (RTGI filter)** | `0.276` | W32 `96 VGPR / 10W`, **`FArr = 5`** | — | **5 SPIR-V Function arrays (`FArr = 5`)** in `rtgi_filter.csh` |
| **`deferred2_c` + `prepare1_a..m` (Clouds)** | `0.646` + `0.578` | `2_c`: `128 VGPR (PreV=127!) / 8W / 113 KB`; `p1`: 13 dispatches | — | `deferred2_c` is **1 VGPR from spilling to `144`**; `prepare1_j..m` (`0.387 ms`) worth cascade/dispatch audit |

---

## 2. Execution Plan (Prioritized by ROI)

### Phase 0 — Measurement & Blind-Spot Bisection (No Code Changes First)
Before editing any shader, attribute the untimed `2.54 ms` (`unrec`) and `1.20 ms` (`Shadow Terrain solid`) accurately under locked `2400 MHz` clocks:
1. **Bisect `unrec` (`2.54 ms`)** with single-feature ABA runs (`vk_ablate.py` / 1-line guards):
   - `d0_sky_map.fsh` (`384×216` vs `192×108` cost — verify exact ms of commit `1ff6ff4`'s 4× sky map).
   - `d4_deferred_shading.fsh`, `d3_ao.fsh`, `c1_blend_layers.fsh`, `c4_taa_exposure.fsh`.
   - **Cinema Camera & Post-FX (`34e204b`..`8615b93`)**: measure overhead with cinema effects OFF (confirm `0.00 ms` idle cost) and with typical cinema presets ON (DOF, lens flare FFT, chromatic aberration, HUD).
2. **Bisect `Shadow Terrain solid` (`1.20 ms`)**:
   - Separate `shadow.fsh` rasterization cost vs. `update_rt_voxel_grid()` in `shadow.vsh` vs. `voxel_face_cache_deposit()` SSBO writes.
   - Audit `block.properties` / `voxel_update.glsl` after `5c2af13` to verify no high-frequency terrain/leaves/water blocks dropped off the `is_fixed_shape` vertex-0 fast path.
3. **Measure ocean / glass-heavy scene** so `composite1_a` (`pt_refl_water.csh`) and `gbuffers_water.fsh` are benchmarked under real load, not just 5% screen water.

### Phase 1 — Quick Lossless Regression & SPIR-V Hygiene Wins (High Confidence)
Target every concrete compiler regression introduced since `b6ccb06`:
1. **`composite_a` (`froxel_inject.csh`, `0.571 ms`, `29 SpS`, `112 VGPR`):**
   - Eliminate all `29` SGPR spills and drop `112 → 96 VGPR` (`9W → 10W`) or `80 VGPR` (`12W`) by splitting weather/fog parameter setup into compact live ranges (or a tiny uniform/setup reuse) and cutting `UPhi = 1`.
   - Replace `FArr = 2` in `composite_b` (`froxel_integrate.csh`, `0.116 ms`) with branchless math/switch (expected `-0.08..-0.15 ms` combined).
2. **`deferred1_b` & `deferred1_c` (`0.870 ms` combined, regressed `96 → 112 VGPR`):**
   - Inspect commits between `4fb965d` and `31f3df8` that bumped `deferred1_b` and `deferred1_c` from `96` (`10W`) → `112 VGPR` (`9W`), and eliminate `5 UPhi` in `deferred1_c` + `2 UPhi` in `deferred1_b` to restore `96 VGPR / 10W`.
3. **`deferred3_a..d` (`rtgi_filter.csh`, `0.276 ms`, `FArr = 5`):**
   - Inspect and remove the 5 `OpVariable Function` arrays (`FArr = 5`) and `2 UPhi` (target `96 → 64/80 VGPR`, `10W → 12–16W`).
4. **`composite1` (`c1_blend_layers.fsh`, `64 → 80 VGPR`) & `composite4` (`c4_taa_exposure.fsh`, `64 → 72 VGPR`):**
   - Trim live ranges added by `REFRACTION_ALL` / Beer-Lambert stacking / `TAA_STRENGTH` to restore `64 VGPR / 16W` Wave64 occupancy.

### Phase 2 — PT Reflections (`deferred4_a..d` + `composite1_a`, `0.78 ms` → ocean `1.3+ ms`)
1. **Eliminate `UPhi` bloat (`5` in `deferred4_a`, `6` in `deferred4_b`, `2` in `composite1_a`):**
   - Convert multi-`out` helpers (`pt_refl_sample_atlas_albedo`, `pt_refl_shade_surface`, `pt_refl_segment_phase_atten`) to compact struct/packed return-by-value so `spirv-opt --ssa-rewrite` stops emitting cyclic `OpUndef OpPhi`s. Target: `deferred4_a` **`112 → 96 VGPR` (`9W → 10W`)**, `composite1_a` **`96 → 80 VGPR` (`10W → 12W`)**.
2. **Tight early-outs & code-size trim (`90–98 KB` I-cache):**
   - Gate `pt_refl_volumetric_fog()` (U6) strictly when `fog_base` / `rainStrength` / `hit_dist` / `has_voxel_emitters()` actually produce visible scatter (skip 3× shadow-map + cloud-shadow taps on near/short rays or clear dry air below threshold).
   - Check Wave32 tile early-out (`subgroupAny`) in `deferred4_a` (skip full material/normal/puddle decode on pure sky/distant tiles) and `composite1_a` (skip non-translucent `8×4` tiles immediately before loading `colortex7`).
   - Verify whether `deferred4_c`/`4_d` (`0.134 ms`) can skip completely on empty/smooth-mirror tiles via `subgroupAll`.

### Phase 3 — `d0_sky_map` (`deferred`, `384×216` Wave64 `159 KB`) & Fullscreen `unrec`
*(Execute based on Phase 0 measured ms — only touch passes that actually cost `>= 0.15 ms`)*
1. **`d0_sky_map.fsh` (`128 VGPR / 8W Wave64 / 159.4 KB`):**
   - If Phase 0 confirms `384×216` costs `>= 0.25 ms`:
     - **Option A (Lossless):** Migrate `d0_sky_map` to Wave32 compute (halving divergence on horizon/cloud/star branches) + cut `159 KB` code size.
     - **Option B (Temporal amortization):** When `sky_is_stationary` (sun/weather unchanged), update half/quarter of sky-map texels per frame (checkerboard/interleaved) — `2–4×` cheaper with bit-identical stationary sky & reflections.
2. **`deferred4.fsh` (`25 SpS`, `96 VGPR / 10W Wave64`):**
   - Only if Phase 0 shows significant cost: eliminate `25` SGPR spills and verify whether sky pixels (`is_sky`) can branch cleanly before loading G-buffer/RTGI descriptors.
3. **Cinema Camera & Post-FX (`c2_dof_*`, `c4_camera_solve`, `c5_fft_*`, `c5_flare_*`):**
   - Audit RADV `vk_stats.py` (`VGPR`, `SpS`, `FArr`, `UPhi`) on all active post-FX compute shaders when Cinema mode is enabled; ensure zero pass/barrier cost when disabled.

### Phase 4 — `Shadow Terrain solid` (`1.20 ms`) & Clouds (`1.28 ms`)
1. **Shadow pass & `voxel_update.glsl`:**
   - Apply whatever Phase 0 bisection identifies as the dominant chunk of `1.195 ms` (e.g., skipping `voxel_face_cache_deposit` on shadow faces guaranteed occluded/underground or already fresh, ensuring every full-cube material class hits the vertex-0 early-out before `shadowModelViewInverse`, and minimizing `shadow.vsh` ALU/register footprint).
2. **Clouds (`deferred2_c` = `0.646 ms`, `prepare1_a..m` = `0.578 ms`):**
   - Give `deferred2_c` register headroom (`PreV = 127` is 1 VGPR below spilling to `144`!) and check if `113.2 KB` code size can be trimmed without hurting occupancy.
   - Audit `prepare1_j/k/l/m` (`0.387 ms` across 4 dispatches of `cloud_scatter.csh`): test whether slow-changing coarse/high cascades can be amortized across alternating frames or merged to cut dispatch/barrier overhead.

### Phase 5 — Verification & All-Preset Sign-Off
For every kept phase (and final sign-off):
1. **Static:** `check.py` (OpenGL + `--vulkan`) across `world0`, `world-1`, `world1`, `TAA`/`TAAU`, `DH`/`VOXY`, plus `properties_lint.py` and relevant `tools/shadercheck/*_test.py`.
2. **Live GPU:** Locked-clock (`2395–2400 MHz`) 2-window `vk_diag.py profile --nan` before vs. after on both standard scene + ocean/glass scene (+ Cinema mode ON/OFF), confirming `0` Iris errors and `0` NaN/Inf.
3. **Visual Parity:** `diff_captures` / linear HDR A/B diff (`med_ratio ≈ 1.00`, no shadow blotches or rim bleed) + `tools/cloud_eval/bench.py` if clouds are touched.
4. **All-Preset Benchmark:** Run `tools/vulkan/vk_bench_profiles.py` across `low` / `medium` / `high` / `ultra` / `screenshot` and append the final summary table to [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).
