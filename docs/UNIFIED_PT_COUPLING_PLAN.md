# Unified Path-Traced Transport & Cross-Module Coupling Plan (`UNIFIED_PT`)

**Status:** Draft Roadmap (for upcoming sessions)  
**Companion Plans:** [PT_SHADOWS_PLAN.md](PT_SHADOWS_PLAN.md), [PT_REFLECTIONS_PLAN.md](PT_REFLECTIONS_PLAN.md), [FULL_PIPELINE_OPT_PLAN.md](FULL_PIPELINE_OPT_PLAN.md)  
**Goal:** Connect Photon's existing PT subsystems (`Clouds PT`, `Froxel Fog`, `RTGI + WorldCache`, `PT Sun Shadows`, `PT Reflections`, `Water/Translucents`) into a single physically coherent transport pipeline with zero isolated silos, keeping Wave32 occupancy high and `0` spills.

---

## Priority Overview

| Track | Coupling | Visual Payoff | Est. Cost (1080p) | VRAM / Images |
|---|---|---|---:|---|
| **U1** | `bufferObject.7` PBR Meta (`10` free bits) → PT Reflections *(DONE — LabPBR 1.3 / OldPBR + vanilla hardcoded fallback captured in `deferred_a` & consumed in `pt_reflections.glsl`; `deferred_a` `32 VGPR / 16W / 0 spill`, `deferred4_a` `112 VGPR / 9W / 0 spill`; RTGI caustics still pending)* | 2nd-bounce reflections on *all* vanilla & LabPBR/OldPBR glossy/metallic materials + exact `_s` emission | `~0.01 ms` | `0 B` / `0` images |
| **U2** | `voxel_face_reinject` → Instant `WorldCache` Invalidation *(DONE — `world_cache_invalidate_neighborhood` on eviction & geometry/emitter edits + persistent reset arm in `deferred1_f`; `deferred_a = 0.028 ms`, `32 VGPR / 16W / 0 spill`)* | 1-frame GI & reflection response when breaking blocks / opening doors / moving torches | `~0.01 ms` | `0 B` / `0` images |
| **U3** | `d0_sky_map` (`colortex4`) 1:1 Sky/Cloud/Celestial Parity *(DONE — `384×216` via shared `sky_meta_x`, `CLOUD_HAS_SKY_RADIANCE` sky lobes + aurora matching `d1_clouds_setup.csh` 1:1, moon & reflection stars in `colortex4`, 2nd-bounce analytic sun disc in `pt_reflections.glsl`; `+0.08–0.12 ms` live @ 2400 MHz, `0` NaN)* | Sharp clouds, moon, stars, aurora in reflections & water matching direct sky 1:1 (plus 2nd-bounce sun disc) | `+0.08–0.12 ms` | `+0.4 MiB` |
| **U4** | PT Reflections ↔ Water & Clear Glass (`composite1_a.csh` + `voxel_dda.glsl`) *(DONE — Direction A Wave32 `composite1_a.csh` `96 VGPR / 10W / 0 spill` + Direction B water `1u` 14/16 Fresnel/absorption & clear glass `80u` grazing Fresnel/transmission in `voxel_ray_specular`, `0` `bufferObject.7` slots, `0` RTGI/shadow impact)* | Near-field PT reflections on water (no SSR edge holes, full foliage/bamboo/vines) + visible water surfaces & clear glass panes inside mirrors | `~0.59 ms` net (half-screen lake) | `0` images |
| **U5** | `PT_SHADOWS` + `colortex8` + `Froxel Fog` Unified Colored Light Transport *(DONE — live verified; sunrise `deferred3_e` opt tracked in [PT_SHADOWS_PLAN.md](PT_SHADOWS_PLAN.md))* | Cloud-widened & analytically sunset/storm-tinted penumbras + soft stained-glass shadows matching colored froxel godrays, RTGI & reflections | `~0.01–0.05 ms` | `0 B` / `0` images |
| **U6** | `Froxel Volumetric Fog` → Reflected Godrays & Emitter Halos *(DONE — post-loop `pt_refl_volumetric_fog()` with 3-step `colortex8`+`shadowtex1`+`SHADOW_COLOR` sunbeams + 1-sample `bufferObject.4` analytic `pt_refl_segment_phase_atten()` emitter mist halos; `0` VGPR increase: `deferred4_a` `112 VGPR / 9W / 0 spill`, `composite1_a` `96 VGPR / 10W / 0 spill`, `+0.006 ms` opaque / `+0.128 ms` lake)* | Sunbeams and lantern mist halos visibly reflected in water, rain puddles, and polished floors | `+0.01–0.13 ms` | `0 B` / `0` images |

---

## Detailed Tracks

### U1. Unified Material Metadata in `bufferObject.7` + Glossy-Diffuse Caustics (P0)
**Files:** `voxel_face_cache.glsl`, `voxel_update.glsl`, `gbuffers_all_solid.vsh`, `pt_reflections.glsl`, `path_trace.glsl`
- **Free bits available right now:** `VoxelFaceSlot.w1.z` bits `22..31` (**10 unused bits**, `0` extra VRAM!).
- **Pack on deposit:**
  - `bits 22..25` (4b): quantized surface roughness (`0..15` -> `0.0..1.0`)
  - `bit  26`     (1b): metallic flag (`is_metal || is_hardcoded_metal`)
  - `bits 27..30` (4b): quantized LabPBR / hardcoded emission strength (`0..15`)
  - `bit  31`     (1b): valid PBR metadata flag
- **Downstream consumers:**
  1. **PT Reflections (`pt_reflections.glsl`):**
     - Trigger 2nd-bounce reflections from actual `roughness < 0.35 || is_metal` instead of hardcoded `block_id in {8, 11, 12, 13, 28}` — automatically supports copper, polished stone, glazed terracotta, and any LabPBR resource pack / modded shiny block.
     - Replace heuristic emitter masking (`smoothstep(0.18, 0.58, max_of(tex_srgb))`) with exact packed emission metadata when available.
  2. **RTGI (`path_trace.glsl`):**
     - When a diffuse GI ray hits a smooth metallic/mirror face (`roughness < 0.15 && is_metal` in `bufferObject.7`), sample a specular reflection bounce (`reflect(dir, normal)`) instead of diffuse cosine hemisphere — produces genuine bounced sunlight & metallic caustics on walls/ceilings inside interiors!
- **Gate:** `0` spills on `deferred1_a` and `deferred4_a`, `0` NaN/Inf, energy conservation verified (`throughput <= 1.0`).

### U2. Instant `WorldCache` Invalidation on World Edits (P0)
**Files:** `voxel_face_reinject.csh`, `rtgi_world_cache.glsl`
- Whenever `voxel_face_reinject.csh` detects a geometry change at `voxel_cell` (eviction via `depthtex1` broken block/opened door, or `packed_voxel` block-ID/emitter change vs cached `w0.z`), mark `world_cache_reset_bit` on the 6 neighboring cells (`±X, ±Y, ±Z`) in `bufferObject.1` (`world_cache_slots`).
- **Payoff:** Eliminates the 2–5 s lighting lag in `WorldCache` (and therefore in off-screen PT reflections and ceilings) when doors open, roofs break, or torches are placed/removed.
- **Gate:** `deferred_a` stays `<= 0.03 ms` (`<= 48 VGPR / 0 spills`).

### U3. 1:1 Sky, Cloud & Celestial Parity in `colortex4` (`d0_sky_map`) (P1)
**Files:** `shaders.properties`, `d0_sky_map.fsh`, `d0_sky_map.vsh`, `projection.glsl`, `sky.glsl`, `pt_reflections.glsl`
- Increase `size.buffer.colortex4` from `192 108` to `256 144` or `384 216` (updating `sky_map_res` and reserved metadata column index in `projection.glsl` / `d0_sky_map.fsh` / `d4_deferred_shading.vsh` / `pt_reflections.glsl` via a single shared constant!).
- Sync `d0_sky_map` cloud parameters directly from `cloud_state_buf` (same SSBO as `d1_clouds.csh`) so cloud shapes & phase in `colortex4` match primary-view clouds 1:1.
- Enable `draw_moon`, `draw_stars`, and `draw_aurora` inside `d0_sky_map` (keep `draw_sun` off in `colortex4` to avoid double-counting primary GGX sun glints, and add analytic `draw_sun` strictly on 2nd-bounce reflections `b >= 1` in `pt_reflections.glsl`).
- **Gate:** Measure `d0_sky_map` live delta (`<= +0.15 ms`), verify `c4(sky_map_res.x, *)` SH/fog metadata stays rock-solid.

### U4. PT Reflections ↔ Water & Clear Glass Bidirectional Coupling (P1)
**Files:** `gbuffers_water.fsh` (after T5a spill cleanup), `voxel_dda.glsl`, `pt_reflections.glsl`, `voxel_update.glsl`
- **Direction A — Water uses PT Reflections (`gbuffers_water.fsh`, Phase 4):**
  - Clean up `gbuffers_water.fsh` spills first (`T5a`: `128 VGPR / 50 SGPR spills → <= 96 VGPR / 0 spills`).
  - Trace near-field water reflections via `pt_refl_trace()` (or shared screen-space/compute water reflection pass) within `rt_primary_max_distance`, fading seamlessly into distant SSR + `colortex4`. Eliminates SSR screen-edge holes and reflects bridges, cave ceilings, and shorelines behind the camera.
- **Direction B — Mirrors & Puddles see Water Surfaces & Clear Glass (`voxel_dda.glsl` + `pt_reflections.glsl`):**
  - Currently `voxel_empty_for_transport()` skips water (`1u`) and clear glass (`80u`), so mirrors see straight through lakes to the riverbed and clear glass panes vanish.
  - Record water surface crossings (`air → water` boundary in `voxel_dda.glsl`, path mode only): apply realistic Fresnel (`F0 = 0.02`) reflecting sky/ceiling + tinted water absorption along the submerged segment.
  - On clear glass (`80u`), add subtle grazing Fresnel reflection (`F0 = 0.04`) while preserving full transmission through windows.

### U5. Unified `Sun → Cloud PT → Stained Glass → Ground PT Shadows` (P1, builds on [PT_SHADOWS_PLAN.md](PT_SHADOWS_PLAN.md))
**Files:** `cloud_shadows.glsl`, `shadow_trace_temporal.csh`, `pt_reflections.glsl`, `froxel_inject.csh`
- **Phase 2 of `PT_SHADOWS_PLAN.md`** already couples `colortex8.xy` transmittance + cloud height into `eff_sun_radius` (`0.000 ms`).
- **Next step (colored cloud transmittance):** Extend `colortex8` (or sample `cloud_light_a_sampler` at the cloud intercept) so sunset/storm cloud edges physically tint direct ground penumbras instead of acting purely as a scalar dimmer.
- Unify colored stained-glass transmission across `PT_SHADOWS` (soft colored ground shadow), `froxel_inject.csh` (colored volumetric sun shafts), `deferred1_a` (colored GI bounce), and `pt_reflections.glsl` (colored reflected light).

### U6. Reflected Volumetric Godrays & Emitter Halos from Froxel Fog (P2)
**Files:** `pt_reflections.glsl`, `pt_refl_trace.csh`, `froxel_fog.glsl`
- Replace the simple homogeneous `pt_refl_apply_hit_fog()` in `pt_reflections.glsl` with lightweight 2–4 step volumetric scattering along the reflected ray:
  - Sample `colortex8` + `shadowtex1` along `[0, min(hit_dist, 48.0)]` for reflected sunbeams (godrays) in rain/mist.
  - Optionally evaluate 1 analytic emitter-halo step against `bufferObject.4` (reusing `froxel_segment_phase_atten()`!) so streetlamps/torches in rain/fog cast glowing volumetric halos inside puddles, water, and polished floors.
- **Gate:** Keep `deferred4_a <= 160 VGPR / MaxWaves >= 3 / 0 spills` and total reflection cost `<= +0.20 ms` in rain/night scenes.

---

## Global Verification Gate (Every Track)
1. **Strict uniform check + Mesa ACO stats** (`AMD_DEBUG=cs,stats` / `ps,stats`) across `world0`, `world-1`, `world1` (`high` & `ultra`): `0` spills, no occupancy bucket regression.
2. **Fast static tests** (`dda_test.py`, `properties_lint.py`, `stage_contracts_test.py`, `image_budget.py`) — avoid slow full matrix runs during inner loops.
3. **Live Minecraft verification (`viewfinder`):** `0` errors on `reload_shaders`, `0` NaN/Inf via `find_nan_source`, locked-clock (`2400 MHz`) before/after per-pass GPU ms comparison.
