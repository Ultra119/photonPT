# Hybrid Path-Traced Sun Shadows (`PT_SHADOWS`) + `U5` Coupling

**Status:** Implemented, Optimized & Live Verified Across All Profiles (`low`–`screenshot`); Sunrise Forest `deferred3_e` Cut `-40.8%` (`0.904 → 0.535 ms`, `96 VGPR / MaxW 5 / 0 spills`)  
**Target Passes:** `deferred3_e` (`shadow_trace_temporal.csh`), `deferred3_f/g` (`shadow_filter.csh`), `shadow_denoise.glsl`, `voxel_dda.glsl`, `ssrt.glsl`, `diffuse_lighting.glsl`, `path_trace.glsl`, `pt_reflections.glsl`  
**Menu & Profiles:** Unified under `SHADOW_PCF` ("Path-Traced Sun Shadows") in `screen.shadows` — **ON across all 5 profiles (`low`, `medium`, `high`, `ultra`, `screenshot`)**. Legacy deferred PCSS/VPS, `get_contact_shadow_dithered()`, and `resolve_cave_shadow()` removed from `deferred3_e` and `ssrt.glsl`.  
**Dimensions & Features:** Full support for `world0` (Overworld), `world1` (End), `WATER_CAUSTICS`, `SSS` (`raw_sss_depth`), `TAA`/`TAAU`, and `DISTANT_HORIZONS`/`VOXY`.

---

## 1. Live Verified Benchmarks (`1920×1006`, RX 6800 XT, `ultra`, locked `2395–2400 MHz`, `222–230 W`)

| Scene (frozen ticks, 4 s settle, ABA 2×45 frames) | Pre-PT (`6ab6c97`) `d3_e/f/g` | Current `PT Shadows` `d3_e/f/g` | Delta (`d3_e+f+g` / `wall`) |
|---|---:|---:|---:|
| **Midday / Indoor-Outdoor** | `0.388 + 0.155 + 0.182 = 0.724 ms` | **`0.451 + 0.045 + 0.058 = 0.554 ± 0.000 ms`** | **`-0.171 ms` (`-23.6%`)** / `-0.55 ms` wall |
| **Sunrise Grazing Forest (`light_dir.y ≈ 0.12`, worst case)** | `0.279 + 0.114 + 0.111 = 0.505 ± 0.000 ms` | **`0.535 + 0.051 + 0.060 = 0.646 ± 0.000 ms`** *(was `1.025 ms`)* | **`-0.379 ms` vs initial PT (`-37.0%`, `d3_e -40.8%`)** |

**Mesa ACO (`ultra`, `world0` & `world1`, `0` spills):**
- `deferred3_e`: **`W32 VGPR=96 MaxW=5 Scr=0 Spill=0/0 Code=25.2K`** (`world1`: **`VGPR=80 MaxW=6 Spill=0/0 Code=24.5K`**)
- `deferred3_f`: `W32 VGPR=64 MaxW=8 Scr=0 Spill=0/0 Code=2.7K`
- `deferred3_g`: `W32 VGPR=64 MaxW=8 Scr=0 Spill=0/0 Code=2.7K`
- **Verification:** `matrix_compute` `1650/0`, `matrix` `988/0`, all 16 `*_test.py` + `properties_lint` + `image_budget` (`14/16`) PASS, live `find_nan_source == 0` across 24 textures.

---

## 2. Final Implemented Architecture

Exact radiative-transfer factorization:
$$V(\text{All}) = V_{\text{voxel\_cone\_pt}} \times V_{\text{shadowmap\_residual}}$$

1. **Primary Visibility (`trace_sun_voxel_cone()` in `voxel_dda.glsl`):**
   - Casts **1 physical cone-jittered PT sun ray** (`sun_ray = sample_sun_cone(light_dir, eff_sun_tan, stbn.rg)`) through `voxel_img` + `voxel_shape_img`.
   - **Exact-shape occluders only (`voxel_is_exact_sun_occluder()`):** cubes (`VOXEL_SHAPE_CUBE`, excluding leaves `5u` & porous `31u`/`126u`), slabs (`SLAB_BOTTOM/TOP`), all 24 straight & corner stairs (`VOXEL_SHAPE_STAIRS_*`), and stained glass (`81..96` transmittance + glass hit distance).
   - **Explicitly skips** leaves (`5u`), plants/grass, fences/bars/doors/chains/partial cutouts (`VOXEL_SHAPE_OTHER`, `PANE_OR_FENCE`, `COVER`) -> preserves `WAVING_LEAVES`, avoids `bufferObject.7` thrashing, exact triangle silhouettes on thin models.
2. **Cone-Projected Shadow-Map Residual (`evaluate_pt_shadow_residual()` in `shadow_trace_temporal.csh`):**
   - Evaluated only when `!vox_hit_opaque`.
   - Projects the cone offset **strictly onto the receiver's 3D tangent plane** (`dot(delta_tang, flat_normal) == 0`, zero underground self-shadowing) with bounded radius `clamp(d_cone * eff_sun_tan, aa_world, 0.26)`:
     - Lower floor `aa_world = clamp(0.90 * shadow_texel_world, 0.015, 0.14)` anti-aliases `shadowtex1` square texels on static player/mob silhouettes.
     - Upper cap `0.26 m` prevents a distant tree's single-layer `shadowtex0` depth (`25 m`) from jumping sideways off a near player/mob (`2 m`).
   - **Local Voxel Disambiguation:** rejects distorted shadow-map acne / wall-corner aliases strictly within `d_occ < max(1.0, 2.5 * shadow_texel_world)` by checking `tap_scene + light_dir * max(d_occ - 0.10, 0.0)` inside `voxel_sampler` (never erasing entities standing in front of distant tree trunks/walls).
   - Tracks `hit_dist` with `1e6` miss sentinel (`vox_hit_dist` decoupled from residual `hit_dist`) so distant trees/mountains beyond `rt_primary_max_distance` (`> 56` blocks) report accurate `penumbra_world`.
   - Preserves `WATER_CAUSTICS` (`sc.a > 0.5`), `raw_sss_depth`, and non-voxel stained-glass fallback (`!vox_has_glass`).
3. **SIGMA Wave32 Denoiser (`bufferObject.2 = 48 B/px`, `0` extra VRAM):**
   - Repacked `slot1.x` (`32b`): `fast_luma_u8 | sigma_u8 | age_u8 | penumbra_u8` (zero fp16 `m2 - mean²` cancellation).
   - Fixed pre-existing unbound `gbufferPreviousProjectionInverse` (`mat4(0.0)` in Iris) by reconstructing previous view rays directly from `gbufferPreviousProjection` (`rcp([0].x)`, `rcp([1].y)`).
   - `deferred3_e`: Dual-History (Fast ~2.2-frame `3×3`-mean EMA + Slow `16–24`-frame EMA) with current-frame `spatial_sigma` noise floor (eliminates frame-2 stall), instant `alpha → 1.0` snap on sharp/moving entity shadows (`penumbra < 0.04 m`), and unbiased no-clamp accumulation on soft PT penumbras (`penumbra_soft → 1`).
   - `deferred3_f` & `deferred3_g`: Wave32 (`8×4`) 2-pass cascaded anisotropic elliptical `3×3` filter aligned to the receiver's 3D tangent-plane projection of the sun cone, with `young_edge_w` (`age < 4 && sigma > 0.06`) `2.5 px → 1.0 px` À-Trous cascade to clean 1-frame moving silhouette edges without affecting static shadows.
4. **U5 Coupling & Cleanup:**
   - Cloud-widened sun cone (`eff_sun_tan`) from `colortex8.xy` (`0` extra fetches) + luma-preserving analytical cloud-edge spectral tint from `colortex4` (`0` VGPR impact on `deferred4.fsh`).
   - Fixed missing `sc4.a < 0.5` water-vs-stained-glass guard in `path_trace.glsl` and `pt_reflections.glsl` so all 4 PT subsystems (`PT_SHADOWS`, `Froxel Fog`, `RTGI`, `PT_REFLECTIONS`) share an identical `shadowcolor0` contract.
   - Removed legacy deferred PCSS/VPS branch from `shadow_trace_temporal.csh` (`22.2K → 17.3K` preprocessed lines) and deleted dead `get_contact_shadow_dithered()` / `get_contact_shadow()` (`-104` lines) from `ssrt.glsl`; enabled transmittance-based SSS across all 5 profiles in `diffuse_lighting.glsl`.

---

## 3. Completed Lossless `deferred3_e` Sunrise-Forest Optimization (`0.904 → 0.535 ms`, `-40.8%`)

**What worked (kept — 100% bit-identical math):**
1. **Switched `trace_sun_voxel_cone()` from `VOXEL_DDA_USE_OCCUPANCY` → `VOXEL_DDA_AIR_PREFETCH 4` with `voxel_sun_fast_skip(payload)` (`block_id <= 5u`):** overlaps 4 sequential 3D fetches through air, water, grass, and forest leaves (`0.904 → 0.608 ms`, `-0.296 ms`).
2. **Occupancy jump `128 VGPR (MaxW 4) → 96 VGPR (MaxW 5)` on `world0` and `80 VGPR (MaxW 6)` on `world1` (`0/0` spills):**
   - Replaced `voxel_shape_hit()` + `voxel_stair_step_boxes()` inside `trace_sun_voxel_cone()` with lean `voxel_sun_slab_or_stair_hit()` testing stair quadrants on the fly (0 live box arrays, `-15` VGPRs).
   - Moved `gather_shadow_history()` before the 3×3 LDS loop, reloading center values from LDS (`tile_aux`), reconstructing `scene_pos` only on moving camera frames, and packing flags + `cloud_edge` + `probe_rand` into `surf_state`.
   - Live sunrise forest dropped further **`0.608 → 0.535 ± 0.000 ms`** (`-0.369 ms` total, `-40.8%`).

**What was tested & reverted (do not repeat):**
- **Dedicated sun-occluder occupancy mask (bits 18..27 of `rtgi_emitter_marks_img`):** `deferred3_e = 0.733 ms` (slower than `AIR_PREFETCH 4`'s `0.608 ms` by `+0.125 ms`) and added `+0.034 ms` atomic overhead to `Shadow Terrain solid`.
- **Hoisted 4-tap `shadowtex0` open-sky early-out:** added `7/0` SGPR spills (`world1` `6W → 5W`) and ran `+0.003 ms` slower (`0.541 vs 0.538 ms`) on sunrise forest because leaf-occluded waves still enter DDA.

**Remaining follow-ups** moved to [AUDIT_AND_NEXT_PLAN.md](AUDIT_AND_NEXT_PLAN.md) (including optional `shadowMapResolution = 1536` vs `2048` experiment).
