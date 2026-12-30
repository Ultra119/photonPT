# Unified Path-Traced Transport & Cross-Module Coupling Plan (`UNIFIED_PT`)

**Status:** Active Roadmap  
**Companion Docs:** [PT_REFLECTIONS_ARCHITECTURE.md](PT_REFLECTIONS_ARCHITECTURE.md), [PT_SHADOWS_ARCHITECTURE.md](PT_SHADOWS_ARCHITECTURE.md), [PERFORMANCE_BENCHMARK.md](PERFORMANCE_BENCHMARK.md)  
**Goal:** Keep Photon's PT subsystems (`Clouds PT`, `Froxel Fog`, `RTGI + WorldCache`, `PT Sun Shadows`, `PT Reflections`, `Water/Translucents`, `TAA`) physically coherent, fast, and spill-free on RDNA2 / Vulkan.

---

## Active Roadmap (Open Tracks)

| Track | Scope | Visual / Perf Payoff | Est. Cost (1080p) | VRAM / Images |
|---|---|---|---:|---|
| **U7** *(P1)* | Modern From-Scratch AAA TAA Rewrite (`composite4` + `scene_history.glsl`, optional Wave32 compute) | Crisp, flicker-free edges & foliage without motion smear or halos, held-item AA, working `TAA_STRENGTH` directly in `colortex5`, ~2× fewer texture fetches | `-0.10–0.25 ms` (faster) | `0 B` / `0` images |
| **U1-B** *(P2)* | Glossy-Diffuse Metallic Caustics in RTGI (`path_trace.glsl` consuming `bufferObject.7` `U1` PBR meta) | Genuine bounced sunlight & metallic caustics on walls/ceilings from smooth metallic/mirror faces | `~0.02–0.05 ms` | `0 B` / `0` images |

### U7. Modern From-Scratch AAA TAA Rewrite (`composite4` / `scene_history.glsl`) (P1)
**Files:** `c4_taa_exposure.fsh`, `scene_history.glsl`, `c3_taau_prep.fsh`, `shaders.properties`
- **Root causes in legacy TAA:**
  - Nearest-neighbor integer `texelFetch(uv * size + jitter)` without sub-pixel jitter reconstruction causes ±1 px edge jumping & foliage/water shimmer.
  - Center-only depth reprojection patched with 3 nested fallback loops (`bilinear` + 3×3 + 4-tap pinhole = up to 22–31 taps/px) still aliases moving foreground silhouettes.
  - Per-channel Reinhard shifts hues on bright colored lights and lets single water/specular fireflies blow up `sigma`.
  - Unclamped 5-tap Catmull-Rom creates dark ringing halos around bright emitters/sky edges; held items (`is_hand`) get `0%` AA; `c19_color_grading` reads `colortex5` (not `colortex0`), so `TAA_STRENGTH` must act cleanly in `colortex5`.
- **Target clean AAA architecture (Karis UE4/UE5 + Playdead INSIDE + FSR2 style):**
  1. **5-tap closest-depth dilation** (center + 4 diagonals) for crisp foreground-edge reprojection with zero divergent loops (~2× fewer fetches than legacy `scene_history.glsl`).
  2. **Sub-pixel Blackman-Harris / Gaussian jitter reconstruction** (`w(d) = exp(-2.29 * |offset - jitter|²)`) so edges resolve smoothly across frames and `TAA_STRENGTH` (`0.00..1.00`, realtime) scales smoothly from crisp minimal AA (zero screen shake) to ultra-stable silky AA directly in `colortex5`.
  3. **Luminance-preserving Karis tonemap & variance weighting** (`rgb / (1 + luma)`) + clean YCoCg variance clipping (no hue shift, no specular firefly AABB bloat).
  4. **Anti-ringing Catmull-Rom history resampling** (clamped to 2×2 bilinear min/max, blending smoothly toward bilinear at high `TAA_STRENGTH`) + clean held-item (`is_hand`) AA, pinpoint night-star protection, and full `TAA_DOF_AWARE` / `TAAU` / `DH`/`Voxy` parity.
  5. Optional migration from Wave64 fragment to Wave32 compute if live A/B profiling warrants it.
- **Gate:** Faster or equal GPU ms vs legacy `composite4` (`<= 56 VGPR / 0 spills`), `0` NaN/Inf, verified across static, pan, foliage, water, held items, night stars, `TAAU`, and `DOF`.

### U1-B. Glossy-Diffuse Metallic Caustics in RTGI (`path_trace.glsl`) (P2)
**Files:** `path_trace.glsl`, `voxel_face_cache.glsl`
- When a diffuse GI ray hits a smooth metallic/mirror face (`roughness < 0.15 && is_metal` in `bufferObject.7`), sample a specular reflection bounce (`reflect(dir, normal)`) instead of diffuse cosine hemisphere.
- **Gate:** `0` spills on `deferred1_a`, `0` NaN/Inf, energy conservation verified (`throughput <= 1.0`).

---

## Completed Log

- **U1-A — `bufferObject.7` PBR Meta (`10` free bits) → PT Reflections:** LabPBR 1.3 / OldPBR + vanilla fallback captured in `deferred_a` (`32 VGPR / 16W / 0 spill`) and consumed in `pt_reflections.glsl` for 2nd-bounce reflections & exact `_s` emission (`~0.01 ms`, `0 B`).
- **U2 — Instant `WorldCache` Invalidation on World Edits:** `world_cache_invalidate_neighborhood()` in `voxel_face_reinject.csh` + persistent reset arm in `deferred1_f` (`deferred_a = 0.028–0.044 ms`, `32 VGPR / 16W / 0 spill`).
- **U3 — `colortex4` (`d0_sky_map`) 1:1 Sky, Cloud & Celestial Parity:** Upgraded to `384×216` via shared `sky_meta_x`, synced `atmosphere_cloud_sky_lobes()` (`CLOUD_HAS_SKY_RADIANCE`) + aurora 1:1 with `d1_clouds_setup.csh`, enabled moon & reflection stars in `colortex4`, added 2nd-bounce analytic sun disc in `pt_reflections.glsl` (`+0.08–0.12 ms` live @ 2400 MHz, `0` NaN).
- **U4 — PT Reflections ↔ Water & Clear Glass (Directions A & B):** Wave32 `composite1_a.csh` (`96 VGPR / 10W / 0 spill`) near-field water PT + Froxel-stripped distant SSR; water (`1u`, exact `14/16` height, Fresnel `F0 = 0.02` + Beer-Lambert absorption) and clear glass (`80u`, grazing `F0 = 0.04` + transmission) visible inside mirrors & puddles (`+0.013 ms` voxelization, `0` `bufferObject.7` slots, `0` RTGI/shadow impact).
- **U5 — Unified Colored Light Transport (`PT_SHADOWS` + `colortex8` + `Froxel Fog`):** Cloud-widened & sunset/storm-tinted penumbras + soft stained-glass shadows unified across ground shadows, froxel godrays, RTGI, and reflections.
- **U6 — Reflected Volumetric Godrays & Emitter Halos:** Post-loop `pt_refl_volumetric_fog()` (`#ifdef VL`, `0` VGPR overlap with DDA: `deferred4_a` `112 VGPR / 9W / 0 spill`, `composite1_a` `96 VGPR / 10W / 0 spill`) with 3-step `colortex8`+`shadowtex1`+`SHADOW_COLOR` sunbeams and 1-sample `bufferObject.4` analytic `pt_refl_segment_phase_atten()` emitter mist halos (`+0.006 ms` opaque / `+0.128 ms` full-screen lake).

---

## Global Verification Gate (Every Track)
1. **Static & compiler checks:** `check.py` (OpenGL + `--vulkan`) across `world0`, `world-1`, `world1` and feature toggles; `vk_stats.py` (`0` spills, no occupancy regression).
2. **Fast unit tests:** `properties_lint.py`, `dda_test.py`, `stage_contracts_test.py`, `voxel_packing_test.py`.
3. **Live verification (`viewfinder`):** `0` errors on `reload_shaders`, `0` NaN/Inf via `find_nan_source`, locked-clock (`2400 MHz`) before/after GPU ms comparison.
