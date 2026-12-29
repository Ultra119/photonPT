# Codebase Audit: Spotted Bugs, Oddities & Next Optimization Plan

**Date:** 2026-12-27  
**Branch:** `copy-arena`  
**Context:** Concrete bugs, compiler warnings, occupancy regressions, and lossless performance/quality opportunities discovered during the `PT_SHADOWS` sunrise optimization, `T5a` water/deferred4 spill cleanup, `ReSTIR DI` occupancy recovery, and `U1`/`U2` coupling work.

---

## P0 — Concrete Bugs & Compiler Warnings

### B1. `pt_refl_trace.csh` (`deferred4_a`) Missing `INFO >= 4` Guard on `VOXEL_DDA_USE_OCCUPANCY` — **FIXED (`f80b08f`)**
- **File:** [pt_refl_trace.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/pt_refl_trace.csh#L59-L63)
- **Fixed:** Gated `VOXEL_DDA_USE_OCCUPANCY` to `#if defined RTGI_EMITTER_SAMPLING && INFO >= 4` with `#define VOXEL_DDA_AIR_PREFETCH 4` on gameplay tiers. Combined with SPIR-V `const`-array and `OpUndef OpPhi` fixes (`8fae7d9`), `deferred4_a` dropped from `1.938 ms` (`256 VGPR / 55 KB Scratch`) to **`0.055–0.073 ms` (`128 VGPR / 8W / 0 Scratch`)**.

### B2. OpenGL `used uninitialized` Warnings on Reload (`gbuffers_all_translucent.fsh` & `shadow.vsh`) — **FIXED (`b511335`)**
- **File:** [gbuffers_all_translucent.fsh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/gbuffers_all_translucent.fsh#L139)
- **Fixed:** `light_color` and `ambient_color` zero-initialized at declaration.

### B3. Thin-Block & Back-Face Eviction in `voxel_face_reinject.csh` (`bufferObject.7`) — **FIXED**
- **File:** [voxel_face_reinject.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/voxel_face_reinject.csh)
- **Root cause:** Per-face `dot(face_n, to_eye) > 0.15` eviction skipped back-facing slots cached by `shadow.vsh`, causing broken emitters/blocks to be re-injected into `voxel_img` forever (leaving full phantom light + a 1×1 square shadow on touching surfaces).
- **Fixed:** Eviction now tests block center (`voxel_cell + 0.5`) regardless of face normal (guarded by `cur_voxel == 0u`), never re-injects non-ceiling emitters (`face != 2u`), and zeroes the `3×3×3` `WorldCache` neighborhood around removed emitters to eliminate bounce-echo glow spots.

### B4. Unused Legacy Dead Code & Uniforms Left Behind After `PT_SHADOWS` — **PARTIALLY FIXED (`2026-12-27`)**
- **Files:**
  - [shadow_trace_temporal.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/shadows/shadow_trace_temporal.csh#L14-L35): **Fixed** — removed unused `uniform sampler2D noisetex;` and `uniform mat4 shadowModelViewInverse;`.
  - [ao_dispatch_test.py](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/ao_dispatch_test.py): **Fixed** — added `shutil.which("glslang") or shutil.which("glslangValidator")` fallback matching `check.py`.
  - [pcss.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/shadows/pcss.glsl#L15-L50): `resolve_cave_shadow()` is only used by the legacy `!SHADOW_PCF` fallback in `d4_deferred_shading.fsh`. Remaining optional cleanup.

---

## P1 — High-Impact Lossless Performance & Occupancy Wins (Updated `2026-12-27`, Iris 26.4 Vulkan)

Current live `ultra` top passes (`1920×1006`, RX 6800 XT RADV @ `2400 MHz`, `224–225 W`, `9.017 ms` / `110.9 FPS`, `0` errors, `0` NaN/Inf):

| Pass | Current Live Vulkan ms | Current RADV ACO | Status & Next Lossless Target |
|---|---:|---|---|
| `Unrec(frag+present)` | **`2.99 ms`** | All FS `0 Scr / 0 SpV / 0 FArr` (`deferred4/3` `W64 96 VGPR`, `deferred2/c1/c4` `W64 64 VGPR`) | Verified via `radv_stats --gfx`: Bloom `0.05 ms`, `deferred3` AO `0.08–0.15 ms`, `deferred4` SSR `~0.00 ms` under `PT_REFLECTIONS`. Remaining ~`2.7 ms` is distributed across 24 fullscreen passes + mipmaps + Vulkan swapchain/barriers. |
| `Shadow Terrain solid` | **`1.29 ms`** *(was `1.97 ms`)* | — | **`-0.68 ms (-34.5%)` landed:** `shadow.culling = reversed` (`SafeZoneCullingFrustum`) + clipmap-matched `voxelDistance` + 4-frame shadow face-cache amortization + solid animation trim. |
| `deferred2_c` (Clouds PT) | **`0.92 ms`** (overcast/mixed) | `128 VGPR / 8W / SpS=19 / 163 KB` | Already optimal (`f16vec4` scalar packing regressed `PreV 127→129` / `144 VGPR` — reverted). |
| `deferred1_a` (PT trace) | **`0.74 ms`** *(was `0.86 ms`)* | **`160 VGPR / 6W / 0 Scr / 0 SpV / UPhi=2`** | **`-0.12 ms (-13.9%)` landed:** single-exit `voxel_dda.glsl` + FP16 `PathTraceSample` dropped `192 → 160 VGPR` (`5→6W`). |
| `deferred1_e` | **`0.60 ms`** | **`128 VGPR / 8W / PreV=114 / SpS=14 / UPhi=2`** | Return-by-value `rtgi_restir_gi.glsl` trimmed `PreV 121→114` & `SpS 16→14`. |
| `deferred4_a` | **`0.061 ms`** | **`112 VGPR / 9W / 0 Scr / UPhi=3`** | Dropped `128 → 112 VGPR` (`8→9W`) from single-exit `voxel_dda.glsl`. |
| `deferred3_e` / `deferred2_a` | `0.21 ms` / `0.09 ms` | `96 VGPR / 10W` / `80 VGPR / 12W` | LDS (`1–2 KB`) is not an occupancy limiter and saves 6 VGPRs across `gather_shadow_history` in `deferred3_e`. |

### Quick-Win Check: `deferred_c` / `deferred_d` Occupancy Build on `low`–`ultra` — **FIXED (`f80b08f`, `fff032b`)**
- Gated `rtgi_emitter_marks_img` occupancy bits `8..17` under `#if INFO >= 4` across `voxel_update.glsl`, `voxel_face_reinject.csh`, and `rtgi_emitter_index.csh`.

---

## P2 — Lossless Quality & Visual Coherence Upgrades

### Q1. Complete `U1` for Vanilla Hardcoded Glossy Blocks (When `!SPECULAR_MAPPING` or No `_s` Texture) — **DONE**
- **Files:** [voxel_face_reinject.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/voxel_face_reinject.csh), [material.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/surface/material.glsl), [pt_reflections.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/pt_reflections.glsl)
- **Completed:** `voxel_face_reinject.csh` now populates `bufferObject.7` `w1.z` bits `22..31` from LabPBR/OldPBR (`colortex2`) with automatic fallback to `material_vanilla_pbr_summary()` (`colortex1`) at `32 VGPR / 16W / 0.035 ms`, and `pt_reflections.glsl` drives 2nd-bounce roughness weighting & metallic diffuse attenuation from it.

### Q2. `colortex2` Multi-Layer Translucent Conflict (Stained Glass Over Water)
- **Files:** [gbuffers_all_translucent.fsh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/gbuffers_all_translucent.fsh#L760), [c1_blend_layers.fsh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/c1_blend_layers.fsh#L345)
- **Oddity:** Both stained glass (`alpha = 1.0`) and water (`alpha = 0.0` or `0.25` for waterfall curtains) write into `colortex2` (`glass_filter_data`) without multiplicative blending, so viewing water through stained glass (or glass underwater) overwrites the rear layer's optical filter.
- **Upgrade:** Audit Iris per-target blend mode (`blend.gbuffers_water.colortex2`) or preserve water transmittance when stained glass draws on top (`DST_COLOR ZERO` for RGB).

### Q3. `d4_deferred_shading.fsh` PT Reflections ↔ SSR Boundary Seam — **DONE**
- **Files:** [d4_deferred_shading.fsh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/d4_deferred_shading.fsh#L643-L668), [pt_refl_storage.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/pt_refl_storage.glsl)
- **Completed:** Extended opaque PT reflection distance up to `96` blocks (`PT_REFL_DISTANCE`, up to `256` / full clipmap, decoupled from `PT_REFL_RAY_DISTANCE = 64`), completely disabled near-field SSR inside PT range (`0..84 m`), and restricted distant opaque SSR strictly to smooth mirrors (`roughness < 0.22`) so rough surfaces never crossfade into sharp mirror SSR.

### Q4. Water Surface Shadows & Remaining `UNIFIED_PT` Tracks (`U3`, `U4`, `U6`)
- **Water shadows (`gbuffers_all_translucent.fsh`):** `get_water_surface_shadow()` uses a single hard `shadowtex1` tap (no stained-glass tint, no smooth penumbra). Adding optional `SHADOW_COLOR` stained-glass tint + soft tap makes sunlit pools under stained glass match solid terrain.
- **Next `UNIFIED_PT` tracks:**
  - **U3:** `d0_sky_map` (`colortex4`) 1:1 sky/cloud/celestial parity (`256×144` or `384×216`, synced to `cloud_state_buf`, moon/stars/aurora in reflections + 2nd-bounce sun disc).
  - **U4:** Bidirectional Water ↔ PT Reflections (near-field PT reflections on water + visible water/clear glass Fresnel inside mirrors).
  - **U6:** Reflected volumetric godrays & emitter halos from Froxel Fog in puddles/water/mirrors.

### Q5. Dynamic Local/Blocklight Shadows from Player & Entities (Future Track)
- **Gap:** Sunlight already casts entity/player shadows via `shadowtex0/1`, and static blocks cast exact voxel shadows from local block lights in RTGI / ReSTIR DI via `voxel_img`. However, **players, mobs, and dynamic entities** do not cast crisp shadows from local blocklight emitters (torches, lanterns, lava, etc.)—`RTGI_VOXELIZE_ENTITIES=0` skips them by default, while `=1` only writes coarse 1×1×1 blocks.
- **Future direction:** Add crisp dynamic player & entity shadows under local block lights—e.g. extending `rtgi_blocklight_contact_shadow` (`depthtex2` / entity-inclusive depth) with longer reach and silhouette-aware stepping, and/or lightweight per-frame dynamic entity proxies / sub-voxel AABB capture in `voxel_shape_img` without 1-block shadow artifacts.

### Q6. Restore Non-Water Translucent Refraction (`REFRACTION_ALL`: Ice, Glass, Honey, Slime, Nether Portal)
- **Files:** [gbuffers_all_translucent.fsh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/gbuffers_all_translucent.fsh#L794-L802), [c1_blend_layers.fsh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/c1_blend_layers.fsh#L526-L570)
- **Gap:** Currently only water writes `normal_tangent.xy` to `colortex3` (`refraction_data`), and `c1_blend_layers.fsh` skips glass (`&& !is_glass_filter`), so `REFRACTION_ALL` behaves identically to `REFRACTION_WATER_ONLY`.
- **Upgrade:** Re-enable fast, zero-extra-pass screen-space refraction (`colortex3`) under `REFRACTION == REFRACTION_ALL` for ice, normal-mapped clear/stained glass (keeping colored `glass_filter_data` transmittance intact!), honey/slime blocks, and nether portals (`~0.00 ms` extra cost since `c1_blend_layers.fsh` already performs the depth-validated UV offset).

---

## Recommended Execution Order (Next Session)
1. **Live OpenGL Backend Verification (Option A Regression Check):** Boot Iris OpenGL (`1.8+` or `26.4` GL), verify `0` errors / `0` NaN/Inf across dimensions and confirm `shadow.culling = reversed` + single-exit DDA speedup on OpenGL as well.
2. **Quality Polish (`P2`):**
   - **Q2:** `colortex2` multi-layer translucent blending (stained glass over water).
   - **Q6:** Restore fast screen-space `REFRACTION_ALL` for ice, normal-mapped glass/stained glass, honey/slime, and nether portals.
   - **PT Reflections Roadmap** (see [PT_REFLECTIONS_ARCHITECTURE.md](PT_REFLECTIONS_ARCHITECTURE.md)): stairs/slabs material preservation, missing 1.20–1.21 vanilla blocks, procedural vanilla micro-bump, rain wetness film, stained/clear glass PT reflections.
   - **U3 / U4-B / U6:** `colortex4` 1:1 sky/cloud/celestial parity, water/clear glass visible inside mirrors, reflected volumetric godrays/emitter halos.
   - **Q5:** Dynamic player & entity shadows from local blocklight emitters.
3. **Optional Cleanup (`B4` remainder):** Audit whether legacy `!SHADOW_PCF` fallback (`resolve_cave_shadow()` in `pcss.glsl`) can be trimmed.
*(Completed on 2026-12-27 in `b6ccb06` & `2729828`: `deferred1_a` 192→160 VGPR, `deferred4_a` 128→112 VGPR, `Shadow Terrain solid` 1.97→1.29 ms via `SafeZoneCullingFrustum`, `radv_stats --gfx` fragment audit, `check.py --vulkan`, `ao_dispatch_test.py` & `shadow_trace_temporal.csh` B4 fixes, 5-preset Vulkan benchmark + README update.)*
