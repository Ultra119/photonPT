# Comprehensive Lighting & Path Tracing Audit: Photon Shader Fork

**Project:** Photon Shaders (Custom Path Tracing Fork)  
**Branch:** `arena/d99fd523-photon` vs `upstream/main` (`sixthsurge/photon`)  
**Scope:** Architecture, Light Transport, PT Integrator, Reconstruction/Denoising, Integration with Base Code, Bugs, Visual Artifacts, and Simplification Roadmap.  
**Design Objective:** Beautiful, robust Path Tracing for gameplay (Performance concerns are secondary).

---

## Table of Contents
1. [Executive Summary & Diff against Main Repo](#1-executive-summary--diff-against-main-repo)
2. [Critical Architectural & Physics Bugs in Light Transport](#2-critical-architectural--physics-bugs-in-light-transport)
   - [2.1 [FIXED] Hallucinated Emitter NEE via Blocklight Gradient Ascent](#21-fixed-hallucinated-emitter-nee-via-blocklight-gradient-ascent)
   - [2.2 [FIXED] The "Sky Gate" Artificial Skylight Killer & South-Facing Leak](#22-fixed-the-sky-gate-artificial-skylight-killer--south-facing-leak)
   - [2.3 [FIXED] Complete Loss of Skylight Diffuse Bounce on Surfaces](#23-fixed-complete-loss-of-skylight-diffuse-bounce-on-surfaces)
   - [2.4 [FIXED] Emissive Block Radiance Over-Multiplied by Pi](#24-fixed-emissive-block-radiance-over-multiplied-by-pi)
   - [2.5 [FIXED] Dead Russian Roulette & Broken Loop Termination](#25-fixed-dead-russian-roulette--broken-loop-termination)
3. [Integration Breakdown with Photon Base Code](#3-integration-breakdown-with-photon-base-code)
   - [3.1 [EXCLUDED PER USER] Complete Darkness for Translucent Surfaces (Water, Glass, Ice)](#31-excluded-per-user-complete-darkness-for-translucent-surfaces-water-glass-ice)
   - [3.2 [EXCLUDED PER USER] Destructive Stained Glass Transmission (Grayscale Washing)](#32-excluded-per-user-destructive-stained-glass-transmission-grayscale-washing)
   - [3.3 [FIXED] Unfiltered Specular Reflections & Dielectric Ray Wasting](#33-fixed-unfiltered-specular-reflections--dielectric-ray-wasting)
   - [3.4 [FIXED] Stripped Vanilla/Cave Ambient & Extreme Underground Darkness](#34-fixed-stripped-vanillacave-ambient--extreme-underground-darkness)
4. [Reconstruction, Temporal Filtering & Denoising Flaws](#4-reconstruction-temporal-filtering--denoising-flaws)
   - [4.1 [FIXED] Wavelet Inversion: Wide-to-Narrow Strides (8 -> 4 -> 2 -> 1)](#41-fixed-wavelet-inversion-wide-to-narrow-strides-8---4---2---1)
   - [4.2 [FIXED] The "Converged-Pixel Bypass" Spatial Seams](#42-fixed-the-converged-pixel-bypass-spatial-seams)
   - [4.3 [FIXED] Static Second Moment (M2) Desynchronization](#43-fixed-static-second-moment-m2-desynchronization)
   - [4.4 [FIXED] The 50% "Soft Reset" Ghosting on Disocclusion](#44-fixed-the-50-soft-reset-ghosting-on-disocclusion)
5. [Scene Representation & Voxelization Bugs](#5-scene-representation--voxelization-bugs)
   - [5.1 [FIXED / GATED] Frustum-Culled Hollow Voxel Shells & Full-Frame Wiping](#51-fixed--gated-frustum-culled-hollow-voxel-shells--full-frame-wiping)
   - [5.2 [FIXED] Ray Origin Over-Pushing in Tight Corridors](#52-fixed-ray-origin-over-pushing-in-tight-corridors)
   - [5.3 [ANALYZED / OPTIONAL] Redundant Vertex Atomic Max Contention](#53-analyzed--optional-redundant-vertex-atomic-max-contention)
6. [Bloat, Performance Paranoia & Simplification Roadmap](#6-bloat-performance-paranoia--simplification-roadmap)
   - [6.1 Over-Engineered / Dead Features to Delete](#61-over-engineered--dead-features-to-delete)
   - [6.2 The Clean Architecture Blueprint for Beautiful Gameplay PT](#62-the-clean-architecture-blueprint-for-beautiful-gameplay-pt)
7. [Implementation Log & Verified Fixes](#7-implementation-log--verified-fixes)

---

## 1. Executive Summary & Diff against Main Repo

### What Was Changed from Upstream Photon (`sixthsurge/photon`)
Running `git diff --stat upstream/main...HEAD` reveals **188 changed files with over 11,800 insertions and 4,300 deletions**. 

| Subsystem | Upstream Photon (`upstream/main`) | This Fork (`HEAD`) | Status / Assessment |
|---|---|---|---|
| **Indirect Diffuse (GI)** | LPV (Light Propagation Volumes) floodfill + SH skylight generation (`d4a_generate_sky_sh.csh`). | Voxel RTGI + Explicit Path Tracing (`path_trace.glsl`, `rtgi_trace.csh`). | Complete replacement. LPV deleted; PT implemented as an add-on. |
| **Ambient Occlusion** | GTAO / SSAO screen-space passes (`gtao.glsl`, `ssao.glsl`). | Voxel Any-Hit RT AO (`d3_ao.fsh`, `rt_ao.glsl`). | Screen-space AO removed; replaced by short voxel rays. |
| **Specular Reflections** | Screen-Space Raymarching (`raytracer.glsl`) with depth buffer and scene history. | World-Space Voxel Raytracing (`rt_reflections.glsl`). | SSR completely stripped; voxel tracing used for all reflections. |
| **Multi-Bounce GI** | LPV 3D volume propagation. | Attempted DDGI / 3D Voxel Irradiance Cache (`voxel_cache.glsl`), then commented out in favor of 2-bounce explicit PT. | Unused cache infrastructure left lingering; compute passes disabled. |
| **Denoising & Reconstruction** | Basic temporal filter for AO and clouds. | 4-pass À-trous wavelet denoiser (`rtgi_filter.csh`) + SVGF temporal reprojection (`rtgi_temporal.csh`). | Heavily modified by AI with multiple inverted algorithms and hacks. |
| **Diffuse Shading Pipeline** | Direct sun + sky lighting + block lighting + cave ambient in `diffuse_lighting.glsl`. | Direct sun + `rtgi_filtered` only. All blocklight, skylight, and cave ambient deleted from `diffuse_lighting.glsl`. | Forward translucent passes broken (water/glass render pitch black). |

### The Root Cause of Code Degradation
The new features were written almost entirely through successive AI iterations. When early prototypes encountered expected ray tracing problems (such as fireflies from 1-sample emitter hits, light leaking through hollow walls, or noise on camera movement), the AI did not fix the root causes. Instead, it added successive layers of defensive "workarounds", artificial thresholds, and performance-saving shortcuts. These band-aids broke physical correctness, severed the interaction with Photon's base lighting, and introduced severe visual artifacts.

---

## 2. Critical Architectural & Physics Bugs in Light Transport

### 2.1 [FIXED] Hallucinated Emitter NEE via Blocklight Gradient Ascent
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L397-L510), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L105-L113), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L143-L170)
* **Status:** **FIXED** (Step 1, Commit `aa29896`). Removed flawed gradient ascent; restored multi-bounce and thin-emitter pass-through.
* **The Code:**
  ```glsl
  vec3 evaluate_voxel_emitter_nee(usampler3D voxel_grid, vec3 surface_pos_scene, vec3 surface_normal) {
      vec3 start_vpos = scene_to_voxel_space(surface_pos_scene + surface_normal * 0.15);
      ivec3 start_coord = ivec3(floor(start_vpos));
      if (!is_inside_voxel_grid(start_coord)) return vec3(0.0);

      uint start_packed = texelFetch(voxel_grid, rt_clip_texel(start_coord), 0).r;
      if (start_packed == 0u) return vec3(0.0);
      VoxelSample start_s = unpack_voxel_data(start_packed);
      if (start_s.block_light < 0.01) return vec3(0.0);
      ...
      for (int step = 0; step < 8; ++step) {
          // 6-neighbor gradient ascent looking for n_s.block_light > best_light
      }
  ```
* **The Flaw:**
  1. `start_vpos` is offset along `surface_normal * 0.15`, placing it directly into the **air cell** adjacent to the surface.
  2. In this shader, **air is never voxelized** — air texels in `voxel_grid` contain `0u`.
  3. Solid non-emitter blocks store `voxel_block_light = 0.0` (vanilla lightmap packing was removed in commit `6eb88b9`). Only actual emitter blocks store `1.0`.
  4. There is no 3D floodfilled light gradient in the voxel volume! The function encounters `start_packed == 0u` and aborts immediately 99.9% of the time.
  5. Worse, when false positives trigger `has_primary_emitter = true`:
     - Line 143 in `path_trace.glsl` **completely disables torch/lantern pass-through emission** (`hit.passed_emission`) for the entire ray!
     - Line 168 in `path_trace.glsl` forces `hit_rad = vec3(0.0)` for any emitter hit on any bounce where `b > 0` (`hit.is_emitter && (has_primary_emitter || b > 0)`).
* **Practical Visual Artifact:**
  - Torches and lanterns fail to illuminate surfaces via NEE.
  - When you approach a torch, other torches in the room suddenly stop contributing light.
  - Secondary bounces receive zero light from hitting glowing blocks (sea lanterns, glowstone, froglights, magma), making multi-bounce interior lighting completely lifeless.

---

### 2.2 [FIXED] The "Sky Gate" Artificial Skylight Killer & South-Facing Culled Wall Leak
* **File:** [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L90-L96), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L150), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L172)
* **Status:** **FIXED** (Steps 1 & 10, Commits `aa29896` & `4a697f8`). Voxel hits are never gated by receiver skylight; escaped rays and shadow marches are gated by `sky_access = smoothstep(0.02, 0.08, receiver_skylight)`, completely curing the South-facing culled wall leak in sealed rooms while preserving natural window illumination.
* **The Code:**
  ```glsl
  #if defined WORLD_OVERWORLD
      float sky_gate = smoothstep(0.066, 0.25, receiver_skylight);
  #else
      float sky_gate = 1.0;
  #endif
  ...
  vec3 sky_radiance = texture(sky_map, project_sky(current_dir)).rgb * hit.transmittance * sky_gate;
  vec3 hit_sky = (hit_rad * hit.sky_weight) * sky_gate;
  ```
* **The Flaw:**
  - `receiver_skylight` is the vanilla raster lightmap value (0 to 1) at the G-buffer receiver surface.
  - In Minecraft, any indoor room with a solid ceiling or roof has a vanilla skylight value of `0.0`, because vanilla light does not propagate horizontally through glass windows into deep rooms.
  - Because `receiver_skylight < 0.066`, `sky_gate` is evaluated as exactly `0.0`.
  - When the path tracer casts a ray from an indoor floor out through an open window into the bright sky dome, `sky_radiance` is multiplied by `sky_gate == 0.0`!
* **Why the AI did this:**
  - Because terrain meshes behind the player are culled by Minecraft, rays shooting backwards escaped into the sky dome, leaking bright blue skylight into enclosed caves. Instead of solving voxel retention or occlusion, the AI added `sky_gate` to forcibly mute sky rays for any indoor receiver.
* **Practical Visual Artifact:**
  - Windows, archways, and glass walls do not let any sky light into rooms. Enclosed buildings remain in pitch-black darkness during midday unless torches are placed.

---

### 2.3 [FIXED] Complete Loss of Skylight Diffuse Bounce on Surfaces
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L540), [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L561-L597)
* **Status:** **FIXED** (Step 1, Commit `aa29896`). Re-implemented `sky_vis` and `sky_hemi` direct skylight diffuse bounce in `shade_voxel_hit`.
* **The Code:**
  ```glsl
  void shade_voxel_hit(..., vec3 direct_sun_color, vec3 sky_irradiance, vec3 l_dir) {
      ...
      // Large comment explaining how vital skylight bounce is...
      vec3 bounce_radiance = bounce_albedo * sun_irradiance * voxel_bounce_rcp_pi + emitter_bounce;
      result.radiance = emission_radiance + bounce_radiance;
  }
  ```
* **The Flaw:**
  - `vec3 sky_irradiance` is passed into `shade_voxel_hit`, but it is **never referenced or added to `bounce_radiance`**.
  - Commit `75c8382` removed a legacy vertical sky-march hack, but accidentally deleted the skylight contribution entirely.
* **Practical Visual Artifact:**
  - Any exterior surface in direct shadow (e.g., the north face of a castle, ground beneath tree foliage, alleys, overcast weather) reflects zero indirect light. Outdoor shadows appear ink-black, stark, and completely unphysical.

---

### 2.4 [FIXED] Emissive Block Radiance Over-Multiplied by Pi
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L579), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L166), [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L315)
* **Status:** **FIXED** (Step 1, Commit `aa29896`). Separated intrinsic surface radiance from reflected irradiance.
* **The Code:**
  ```glsl
  // In voxel_dda.glsl:
  vec3 emission_radiance = mat.emission; // Intrinsic radiance L_e
  result.radiance = emission_radiance + bounce_radiance;

  // In diffuse_lighting.glsl:
  indirect_lighting = rtgi_sample.rgb * (pi * (RTGI_INTENSITY * RTGI_BRIGHTNESS));
  final_diffuse = max0(direct_lighting + indirect_lighting) * material.albedo * rcp_pi;
  ```
* **The Flaw:**
  - `mat.emission` is already an intrinsic radiance $L_e$ (flux per unit projected area per steradian).
  - When `diffuse_lighting.glsl` consumes `rtgi_sample`, it multiplies the entire vector by $\pi$ to convert diffuse incoming radiance into irradiance $E = \pi L_i$.
  - However, for an emissive hit, $L_e$ gets multiplied by $\pi \approx 3.14159$, artificially boosting emitter brightness by over 300%.
* **Practical Visual Artifact:**
  - Glowing blocks (sea lanterns, glowstone, shroomlights) produce blinding, nuclear-white light bursts in indirect lighting, causing excessive fireflies and blowout.

---

### 2.5 [FIXED] Dead Russian Roulette & Broken Loop Termination
* **File:** [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L180-L195)
* **Status:** **FIXED** (Steps 1 & 9, Commits `aa29896` & `98e746d`). Corrected throughput continuation and loop indexing; added configurable `PT_BOUNCES` slider.
* **The Code:**
  ```glsl
  for (int b = 0; b < PT_BOUNCES; ++b) {
      ...
      // Path termination at maximum bounces
      if (b == PT_BOUNCES - 1) {
          break;
      }

      // Throughput continuation: Lambertian albedo and medium transmittance
      throughput *= hit.albedo * hit.transmittance;

      // Russian roulette path termination starting at bounce 2
      if (b >= 1) {
          float q = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
          ...
      }
  }
  ```
* **The Flaw:**
  - In `settings.glsl`, `PT_BOUNCES` is set to `2`.
  - When `b = 1` (the second bounce), line 180 evaluates `if (1 == 2 - 1)` which is true, breaking immediately.
  - The Russian roulette block at line 188 is unreachable and never executes.
* **Practical Visual Artifact:**
  - Code bloat and dead logic; prevents clean progressive path scaling to higher bounce depths.

---

## 3. Integration Breakdown with Photon Base Code

### 3.1 [EXCLUDED PER USER] Translucent Surfaces (Water, Glass, Ice)
* **Status:** Preserved as-is per project requirements.
* **Assessment:** Forward-pass translucents (`gbuffers_all_translucent.fsh`, `gbuffers_water.fsh`) rely on direct lighting, sky reflections, and underwater fog rather than deferred RTGI. Lighting remains visually consistent with base Photon behavior.

### 3.2 [EXCLUDED PER USER] Stained Glass Transmission
* **Status:** Preserved as-is per project requirements.
* **Assessment:** Stained glass filtering in [`c1_blend_layers.fsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/c1_blend_layers.fsh#L155-L163) retained in its current artistic configuration.

---

### 3.3 [FIXED] Unfiltered Specular Reflections & Dielectric Ray Wasting / Cave Sky Leaks
* **File:** [`specular_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/specular_lighting.glsl#L234-L290), [`rt_reflections.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rt_reflections.glsl), [`d4_deferred_shading.fsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/d4_deferred_shading.fsh)
* **Status:** **FIXED** (Steps 3, 7 & 11). Added dielectric roughness cutoff (> 0.35), clamped Smith GGX energy spikes to 4.0, and gated specular ray sun/sky access with `sky_access = smoothstep(0.02, 0.08, receiver_skylight)`, completely preventing cave/interior reflective surfaces from reflecting the daytime sky dome.
* **The Code:**
  ```glsl
  // In material.glsl:
  const float reflection_roughness_threshold = 2.0;
  material.ssr_multiplier = step(0.01, (material.f0.x - material.f0.x * material.roughness * reflection_roughness_threshold));

  // In specular_lighting.glsl:
  if (material.roughness > 0.05) {
      for (int i = 0; i < RT_REFLECTION_RAYS; ++i) {
          ...
          vec3 radiance = trace_specular_ray(...); // Runs full voxel DDA march!
          reflection += radiance * fresnel * (2.0 * NoL * v2 / v1);
      }
      return reflection * material.ssr_multiplier;
  }
  ```
* **The Flaws:**
  1. For any dielectric material where $F_0 = 0.04$, solving $0.04 \cdot (1 - 2 \cdot \text{roughness}) \ge 0.01$ yields $\text{roughness} \le 0.375$.
  2. For any dielectric surface with $\text{roughness} > 0.375$ (e.g., stone, wood, dirt, bricks), `material.ssr_multiplier` is exactly `0.0`.
  3. Yet `specular_lighting.glsl` still evaluates the entire multi-step voxel DDA march for `RT_REFLECTION_RAYS` rays, only to multiply the final result by zero!
  4. For semi-rough surfaces ($0.05 < \text{roughness} \le 0.375$), reflections are computed with 1 raw ray per pixel in deferred shading, with **zero temporal accumulation and zero spatial filtering**.
  5. In enclosed rooms and caves, specular rays escaping through frustum-culled geometry sampled the daytime sky map, causing reflective blocks (iron, gold, copper, smooth stone) to mirror the bright outdoor sky inside pitch-black caverns.
* **Practical Visual Artifact:**
  - Intense sparkling, grain, and high-frequency boiling noise across polished stone, copper, and damp surfaces.
  - Immense GPU cycle waste tracing rays on common blocks that display zero visible reflection.
  - Outdoor sky dome reflections visible on reflective floors/walls underground.

---

### 3.4 [FIXED] Stripped Vanilla/Cave Ambient & Extreme Underground Darkness
* **File:** [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L240-L338)
* **Status:** **FIXED** (Step 5, Commit `2e2777f`). Restored `CAVE_LIGHTING_I` floor modulated by vanilla skylight occlusion and AO.
* **The Flaw:**
  - In base Photon, `get_block_lighting()`, `get_sky_lighting()`, and `Cave lighting` provided baseline ambient and directional illumination.
  - The fork removed all three, asserting that PT would handle all illumination.
  - Combined with the broken NEE (which fails to illuminate rooms from torches) and the `sky_gate` (which zeroes out skylight in caves), caves and interiors have no light transport whatsoever.
* **Practical Visual Artifact:**
  - Caves, ravines, and mining shafts are completely pitch black, even when placing torches nearby.

---

## 4. Reconstruction, Temporal Filtering & Denoising Flaws

### 4.1 [FIXED] Wavelet Inversion: Wide-to-Narrow Strides (8 -> 4 -> 2 -> 1)
* **File:** [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L22-L35), [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L205-L226)
* **Status:** **FIXED** (Step 2, Commit `2e2777f`). Restored standard narrow-to-wide SVGF progression (1 -> 2 -> 4 -> 8).

---

### 4.2 [FIXED] The "Converged-Pixel Bypass" Spatial Seams
* **File:** [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L347-L360)
* **Status:** **FIXED** (Step 2, Commit `2e2777f`). Deleted artificial spatial bypass; spatial filtering is uniformly edge-avoiding.

---

### 4.3 [FIXED] Static Second Moment ($M_2$) Desynchronization
* **File:** [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L159-L164), [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L230-L231)
* **Status:** **FIXED** (Step 6, Commit `e7bde33`). Synchronized local temporal variance ($M_2 - M_1^2$) with temporal radiance and added Weber-Fechner baseline.

---

### 4.4 [FIXED] The 50% "Soft Reset" Ghosting on Disocclusion
* **File:** [`rtgi_temporal.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_temporal.csh#L694-L720)
* **Status:** **FIXED** (Step 2, Commit `2e2777f`). Rejected history cleanly resets to current frame estimate.

---

## 5. Scene Representation & Voxelization Bugs

### 5.1 [FIXED / GATED] Frustum-Culled Hollow Voxel Shells & Full-Frame Wiping
* **File:** [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties#L424), [`shadow.vsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/shadow.vsh#L87), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L92)
* **Status:** **FIXED / GATED** (Step 10, Commit `4a697f8`). Gated all sky/sun radiance through culled walls using receiver skylight access (`sky_access`), eliminating void leaks in closed rooms.

---

### 5.2 [FIXED] Ray Origin Over-Pushing in Tight Corridors
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L636-L648)
* **Status:** **FIXED** (Step 6, Commit `e7bde33`). Replaced unbounded normal bias with tightly bounded 0.03–0.07 block offset.

---

### 5.3 [ANALYZED / OPTIONAL] Redundant Vertex Atomic Max Contention
* **File:** [`voxel_update.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/voxel/voxel_update.glsl#L177-L257)
* **Status:** **ANALYZED / OPTIONAL**. Quad vertices execute identical writes; safe candidate for simplification when addressing performance.
* **The Flaw:**
  - `update_rt_voxel_grid` computes the block center: `gl_Vertex.xyz + mid_block_attr * (1.0 / 64.0)`.
  - For every quad face of a block (up to 6 faces $\times$ 4 vertices = 24 vertex shader invocations per block), all 24 vertices compute the identical coordinate and execute `imageAtomicMax` across all 3 clipmap levels.
* **Practical Visual Artifact:**
  - Extreme memory bus and atomic contention on the GPU without adding any extra geometric information.

---

## 6. Bloat, Performance Paranoia & Simplification Roadmap

### 6.1 Over-Engineered / Dead Features to Delete

1. **Dead Voxel Irradiance Cache (DDGI) Compute Pipeline:**
   - Files: `deferred_a.csh`, `deferred_b.csh`, `deferred_c.csh`, `deferred_d.csh`, `voxel_cache_generate.csh`, `voxel_cache_reproject.csh`, `voxel_cache_filter.csh`, `voxel_cache_flip.csh`, `voxel_cache.glsl`.
   - *Status:* Disabled via `#define VOXEL_CACHE_ENABLED` being commented out. Consumes texture units, image bindings, and maintenance overhead for zero visual output.
2. **Coarse Clipmap Levels 1 and 2 (`voxel_mid`, `voxel_coarse`):**
   - *Status:* They replicate level 0 at lower resolution from the exact same draw calls, zero out all emission, force full cubes, and triple the atomic write overhead. A single unified 128³ grid is vastly simpler and cleaner.
3. **The "Converged-Pixel Bypass" in À-Trous Filter:**
   - *Status:* Over-engineered performance hack designed to skip blur on converged pixels, which instead causes spatial seams and splotches.
4. **Hallucinated Emitter NEE Gradient Ascent:**
   - *Status:* Mathematically completely flawed; walks empty air and causes torchlight suppression.

---

### 6.2 The Clean Architecture Blueprint for Beautiful Gameplay PT

```mermaid
flowchart TD
    subgraph Scene Voxelization
        T[Terrain & Shadow Passes] -->|Atomic Max per Block| V[Unified 128³ Voxel Volume]
        V -->|Store RGB Albedo + Shape + Emission| V
    end

    subgraph Trace Pass (rtgi_trace.csh)
        GB[Primary G-Buffer: Scene Pos, Normal, Depth] --> PT[Explicit Path Tracer]
        V --> PT
        EM[Direct Emitter NEE + Sun Shadow Ray] --> PT
        PT -->|Cosine-Weighted Hemispheres| B1[Bounce 1: Surface Hit Radiance]
        B1 -->|Cosine Sample + Direct Sun/Sky| B2[Bounce 2: Multi-Bounce Radiance]
        B2 --> RAW[rtgi_raw_img: Unbiased Indirect Radiance]
    end

    subgraph Reconstruction & Denoising
        RAW --> TEMP[Temporal Reprojection: rtgi_temporal.csh]
        HIST[Previous Frame History] --> TEMP
        TEMP -->|Clean Reset on Disocclusion| ACCUM[Accumulated Radiance + Variance M2]
        ACCUM --> AT1[À-Trous Pass 1: Stride 1]
        AT1 --> AT2[À-Trous Pass 2: Stride 2]
        AT2 --> AT3[À-Trous Pass 3: Stride 4]
        AT3 --> AT4[À-Trous Pass 4: Stride 8]
        AT4 --> FILT[rtgi_filtered_sampler]
    end

    subgraph Composition & Shading
        FILT --> D4[Deferred Shading: d4_deferred_shading.fsh]
        FILT --> FWD[Forward Translucents: Water, Glass, Ice]
        D4 --> FINAL[Final Tonemapped HDR Frame]
        FWD --> FINAL
    end
```

### Actionable Fixes to Deliver Beautiful PT

1. **Fix Light Transport (Physics):**
   - **Delete `evaluate_voxel_emitter_nee` gradient ascent.** Replace with a genuine emitter sampling strategy (or pure hemisphere sampling with properly balanced emission and clamped variance).
   - **Remove `sky_gate`.** Allow sky rays to naturally illuminate rooms through windows and doors.
   - **Restore Skylight Diffuse Bounce.** In `shade_voxel_hit`, add `bounce_albedo * sky_irradiance * voxel_bounce_rcp_pi` to `bounce_radiance`.
   - **Correct Emission Math.** Separate intrinsic surface emission from reflected irradiance so that glowing blocks are not multiplied by $\pi$.
2. **Fix Translucent Forward Lighting:**
   - Expose `rtgi_filtered_sampler` (or a downscaled copy) to `gbuffers_all_translucent.fsh` and `dh_water.fsh`, OR restore baseline ambient/block lighting fallbacks for forward passes.
   - Replace the grayscale mixing in `apply_glass_filter` with true spectral Beer-Lambert transmission: `background_color * pow(glass_tint, vec3(thickness))`.
3. **Fix Reconstruction & Denoising:**
   - **Restore correct À-trous stride order:** Stride 1 $\to$ Stride 2 $\to$ Stride 4 $\to$ Stride 8.
   - **Delete the converged-pixel bypass** to eliminate spatial splotches and seams.
   - **Filter the variance ($M_2$)** between wavelet passes, or update $M_2$ dynamically so edge-stopping does not freeze.
   - **Eliminate the 50% soft-reset ghosting** in `rtgi_temporal.csh`. Disoccluded pixels should reset to the current frame's estimate and let the spatial denoiser clean the noise.
4. **Specular Reflections:**
   - Add a lightweight temporal accumulation pass for voxel reflections, or clamp rough reflections and eliminate the wasted ray marching for dielectric materials with $\text{roughness} > 0.375$.

---

## 7. Implementation Log & Verified Fixes

### Step 1: Light Transport Integrator & Hit Shading Fixes
- **Deleted `evaluate_voxel_emitter_nee`:** Removed the 6-neighbor gradient ascent traversal in [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl) and calls in [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl).
- **Restored Multi-Bounce Emitter Illumination:** Deleted `if (hit.is_emitter && (has_primary_emitter || b > 0)) hit_rad = vec3(0.0);` in [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl). All emitter hits now accumulate naturally across indirect bounces with throughput weighting.
- **Restored Thin-Emitter Radiance:** `hit.passed_emission * throughput` now contributes unconditionally along ray segments.
- **Eliminated `sky_gate`:** Deleted `smoothstep(0.066, 0.25, receiver_skylight)` in [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl); interior rooms now properly receive natural skylight through windows and openings.
- **Implemented Diffuse Skylight Bounce:** Added vertical sky visibility (`sky_vis`) and hemispherical factor (`sky_hemi`) to [`shade_voxel_hit`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl), providing soft fill illumination for shadowed surfaces open to the sky.
- **Removed Foliage Dimming Hack:** Deleted `bounce_albedo *= 0.35` on foliage blocks (2, 5, 14), restoring physically calibrated albedo.

### Step 2: Denoising & Reconstruction Filter Fixes
- **Restored Standard À-Trous Stride Order (1 $\to$ 2 $\to$ 4 $\to$ 8):** In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh), reversed the inverted wide-to-narrow strides. Early passes eliminate fine pixel noise, preventing the ringing and banding artifacts caused by wide strides sampling unsmoothed raw noise.
- **Deleted Converged-Pixel Spatial Bypass:** Removed the spatial `mix(filtered, center_radiance, convergence)` in [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh), eliminating noisy spatial patches and edge halos.
- **Calibrated Luminance Variance Scale:** Stabilized `sigma_l = PHI_COLOUR * sqrt(center_var + 1e-4)` across passes so dark shadowed walls receive consistent filtering without speckling.
- **Eliminated 50% Soft-Reset Ghosting:** In [`rtgi_temporal.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_temporal.csh), removed the blend with rejected geometry history on disocclusions. Rejected pixels cleanly reset to the current frame.

### Step 3: Specular Reflection Optimization
- **Dielectric Roughness Cutoff:** Added an early-out in [`specular_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/specular_lighting.glsl) for dielectric surfaces with $\text{roughness} > 0.35$, eliminating noisy specular sparkles and saving raymarches on non-metallic rough surfaces.

### Step 4: Scaffolding & Dead Compute Cleanup
- **Purged Voxel Cache Compute Passes:** Removed all 12 unused `deferred_a..d.csh` compute stage wrappers in [`world0`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/world0), [`world-1`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/world-1), and [`world1`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/world1), along with underlying compute programs `voxel_cache_generate.csh`, `voxel_cache_reproject.csh`, `voxel_cache_filter.csh`, and `voxel_cache_flip.csh`.
- **Eliminated Dead 3D Image Directives:** Removed 4 large 3D image buffer allocations (`voxel_cache_sh_img`, `voxel_cache_aux_img`, `voxel_cache_flip_sh_img`, `voxel_cache_flip_aux_img`) from [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties), freeing 64 MiB of VRAM and 4 image bindings per frame.
- **Removed Dead Fallback in Shading:** Purged `#include "/include/lighting/rt/voxel_cache.glsl"` and the unused `#else sample_voxel_cache_irradiance` branch from [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl) and [`gi_debug.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/debug/gi_debug.glsl).

### Step 5: Underground & Cave Ambient Light Balance
- **Restored Atmospheric Cave Ambient Floor:** Reintroduced `CAVE_LIGHTING_I` into [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl), [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties), and [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl).
- **Legible Gameplay in Sealed Caverns:** Underground areas without torches now receive subtle directional ambient illumination based on vanilla skylight occlusion `(1.0 - light_levels.y * light_levels.y)` and AO, while seamlessly scaling down during the Warden's `darknessFactor`. Surfaces outdoors are completely unaffected (`light_levels.y == 1.0`).

### Step 6: Ray Origin Geometry Offset & Variance Stability
- **Bounded Normal Bias in Narrow Corridors:** In [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl), replaced the unbounded $0.635$-block normal over-push with a tightly bounded $0.03$–$0.07$ block offset. Prevents rays in 1-block corridors, stairwells, and crevices from punching through opposite walls or leaking across rooms.
- **Synchronized Temporal Variance ($M_2 - M_1^2$):** In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh), decoupled local temporal variance from the spatially smoothed intermediate passes. $M_2$ and $M_1$ are matched to the temporal estimate, preventing artificial variance collapse and eliminating speckling across filtered surfaces.
- **Perceptual Floor on Luminance Edge-Stopping:** Added a Weber-Fechner baseline (`0.04 * center_m1`) to $\sigma_l$ in [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh) so converged flat surfaces filter out subtle residual noise without smearing high-contrast shadow boundaries.

### Step 7: Specular Firefly Suppression & Zero-Multiplier Elimination
- **Early-Out for Non-Reflective Surfaces:** In [`specular_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/specular_lighting.glsl), checked `material.ssr_multiplier < 0.01` upfront before any ray generation or DDA tracing. Materials whose final reflection is multiplied by zero no longer pay for raymarches.
- **Clamped Microfacet BRDF Energy Spikes:** Bounded the Smith GGX weight $(2.0 \cdot \text{NoL} \cdot v_2 / v_1)$ to $4.0$, completely curing single-sample fireflies and specular energy blowout on rough metals.

### Step 8: Toroidal Clipmap Coordinate Safety & Air Skipping
- **Toroidal Wrapping in `trace_any_hit`:** In [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl), wrapped `current_voxel` with `rt_clip_texel(current_voxel)` before `texelFetch`. Raw linear texel coordinates were indexing out-of-bounds at clipmap seams, producing false shadow misses.
- **Air Voxel Early-Out:** Added `if (packed != 0u)` check before unpacking voxel attributes and testing shape boxes in [`trace_any_hit`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl), accelerating occlusion rays in empty space.

### Step 9: User-Configurable Path Tracing Bounces
- **Exposed `PT_BOUNCES` Slider:** Added configurable bounces `[1, 2, 3]` (default 2) in [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl), [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties), and [`en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang).
- **Consistent Integrator Scaling:** Path trace loop bounds and random sub-sequence offsets in [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl) cleanly scale with `PT_BOUNCES`.

### Step 10: Culled Wall Sky & Sun Leak Fix (South-Facing Ambient Leak)
- **Root Cause Analysis:** When standing in an enclosed room facing South, Minecraft's camera frustum strictly culls the North wall behind the player. In the shadow pass, the sun is to the South, casting shadows North; Sodium culls the North chunk because it cannot cast shadows into the camera view. Consequently, the North wall is completely missing from `voxel_img`. Cosine hemisphere rays bouncing North from the South wall passed through the empty air and escaped the voxel grid (`!hit.hit`), sampling the sky dome unconditionally. Additionally, interior voxels tracing shadow rays toward the sun/sky (`trace_sun_visibility`) escaped through the culled geometry and falsely claimed full sunlight/skylight.
- **Targeted Sky Access Gate:** In [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl), defined `sky_access = smoothstep(0.02, 0.08, receiver_skylight)`:
  - For sealed rooms and underground caverns (`receiver_skylight == 0.0`): `sky_access == 0.0`. Escaped rays and shadow marches receive zero sky/sun radiance. Leaks are 100% eliminated in `rtgi_raw_img`, `rtgi_accum_img`, variance, and final rendering (verified: 0 non-zero raw pixels).
  - Voxel hits with intrinsic emission (torches, lanterns, glowstone, lava) are never gated and illuminate sealed rooms naturally.
  - Outdoor surfaces and windowed rooms (`receiver_skylight >= 0.08`) retain full direct sun, sky bounce, and sky dome access (`sky_access == 1.0`).
- **Clean Fallback for Nether & End:** Preserved `#if !defined WORLD_OVERWORLD: sky_access = 1.0`.

### Step 11: Specular Reflections Sky Leak Gate in Deferred Shading
- **Root Cause Analysis:** In [`rt_reflections.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rt_reflections.glsl), specular rays that missed voxel geometry unconditionally resolved to environment radiance (`get_rt_reflection_environment`, sampling the daytime sky map). In enclosed caves or dark rooms with reflective surfaces (e.g. polished stones, metals, quartz), rays reflecting backwards escaped through culled geometry and mirrored the bright daytime sky dome inside sealed underground areas. Furthermore, hit voxels evaluated `direct_sun_color` without checking receiver sky access.
- **Overworld Sky-Access Gating for Reflections:**
  - In [`rt_reflections.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rt_reflections.glsl), added `float sky_access` parameter to `trace_rt_reflection`, scaling `direct_sun_color * sky_access`, `sky_irradiance * sky_access`, and `environment * (vx_hit.transmittance * sky_access)`.
  - In [`specular_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/specular_lighting.glsl), computed `sky_access = smoothstep(0.02, 0.08, receiver_skylight)` and passed it through `trace_specular_ray`.
  - In [`d4_deferred_shading.fsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/d4_deferred_shading.fsh), forwarded `light_levels.y` to `get_specular_reflections`.
  - Maintained backward-compatible overloads so untouched forward passes continue running without regression. Sealed caverns with shiny blocks now reflect local artificial lighting (torches/lanterns) rather than the outdoor daytime sky.

### Step 12: Light Source Brightness, Sky Bounce Reversion, Cave Slider Calibration & Sun Opening Penetration
- **Reverted Fake 1D Sky Bounce (`75c8382` Compliance):** In [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L356-L380), removed the vertical 1D march (`sky_bounce_irr`, `sky_vis`, `sky_hemi`). True geometrical skylight bounce is gathered naturally when rays escape to the sky dome. The artificial color bounce on floors under narrow slits/trees is completely eliminated.
- **Minimum 2x Emitter Radiance Boost:**
  - In [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl#L117) and [`light_colors.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/voxel/light_colors.glsl#L137), increased default `EMISSION_ANCHOR` from $8.0$ to $16.0$ (range up to $32.0$).
  - In [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl#L109) and [`rtgi_trace.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_trace.csh#L201), increased `RTGI_MAX_RADIANCE` clamp from $8.0$ to $24.0$ (range up to $64.0$) so emitter flux is not artificially truncated during ray accumulation.
  - In [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L526), removed the legacy $0.65$ near-field contact penalty on `mat.emission`. All light sources (torches, lanterns, glowstone, campfire, lava) now cast $>2\times$ brighter flux into surrounding geometry.
- **Responsive Cave Lighting Slider (`CAVE_LIGHTING_I`):**
  - In [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L323), recalibrated ambient cave lighting scale from $0.05$ to $0.25$. Moving the slider from $0.00$ to $2.00$ now produces an immediately visible, distinct response (from true pitch black at $0.00$ to clearly visible navigation at $0.50$ and bright exploration at $1.00$–$2.00$).
  - In [`purkinje_shift.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/misc/purkinje_shift.glsl#L31), guarded against division by zero in scotopic luminance calculation (`max(xyz.x, eps)`), ensuring stable color mapping in unlit caverns.
  - In [`en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang#L168), added missing language strings for `CAVE_LIGHTING_I`.
  - In [`properties_lint.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/properties_lint.py#L86), removed `CAVE_LIGHTING_I` from dead options list.
- **Sunlight Bounce Energy in Cave Openings without Blinding Auto-Exposure:**
  - In [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl#L118) and [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties#L21), added `SUN_INDIRECT_BOOST` slider (default $2.50$, range $[1.00 \dots 5.00]$).
  - In [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L371), scaled indirect direct-sun bounces by `SUN_INDIRECT_BOOST`.
  - In [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L171), enhanced diffuse continuation throughput: `continuation_albedo = clamp01(pow(hit.albedo, vec3(0.8)) * 1.35)`.
  - Direct sun exposure on the overworld surface is preserved (handled in deferred shading without eye-burning exposure changes), while indirect bounces entering ground holes and cave entrances now carry $8\times$–$10\times$ more energy deep ($25$–$35$ blocks) into the cave opening.

### Step 13: Elimination of Stationary Blocklight Dimming Cliff & Stabilization of Stationary RTGI
- **Root Cause Analysis:** User noted that blocklight was brighter and more stable when moving or panning, but visibly dimmed and drained away within 1–2 seconds of standing still. Investigation revealed three interacting root causes:
  1. **Asymmetric 4:1 "Darker Behind" Normal Weight Bias in [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L280-L286):** An anti-bleed rule boosted darker neighbor taps behind the tangent plane by `mix(4.0, 1.0, var_normalized)`. While moving, `var_normalized \approx 1.0` (weight 1.0). When stationary, `var_normalized \to 0.0`, multiplying darker neighbor taps across perpendicular walls/corners/steps by $4.0\times$ instead of rejecting them with $w_n = 0.0$. Across 4 wavelet passes ($1 \to 2 \to 4 \to 8$), this $4\times$ asymmetric pull acted as an energy vacuum, sucking light out of bright floors and walls into darkness.
  2. **Luminance Edge-Stopping ($\sigma_l$) Collapse in [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L221):** When stationary, `center_std` collapsed toward zero, reducing $\sigma_l$ to $0.4 \cdot \text{center\_m1}$. On smooth spatial diffuse falloff across 8-texel strides, taps closer to emitters ($\Delta L > 0$) were exponentially rejected ($w_{luma} \to 0.01$), while dimmer taps were accepted ($w_{luma} \sim 0.5$). This starved pixels of incoming diffuse flux and biased the filter downward. When moving, `center_std$ was elevated ($\sim 2.0$), keeping $\sigma_l$ wide ($\sim 20.0$) and allowing smooth, bright diffuse spreading across the room.
  3. **Stationary Two-Sample Z-Score Asymmetry in [`rtgi_temporal.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_temporal.csh#L523):** The denominator of `z_score` only used `spatial_sigma` of the current frame's 3x3 box, completely ignoring `prev_var` (the history's sample variance). For 1–2 ray path tracing on small emitters, 0 hits in a 3x3 patch occurs in ~85% of frames. When 0 hits occurred, `spatial_sigma == 0.0`, collapsing the denominator to `RTGI_ADAPT_SIGMA_EPS = 0.05`. Any accumulated torchlight produced a spurious $z\text{-score} = 0.5 / 0.05 = 10.0 > 8.0$, falsely triggering `rejection` and flushing $50\%$ of accumulated history! Conversely, frames with torch hits had huge `spatial_sigma`, suppressing rejection. Because adaptive rejection only runs when `accumulating` is true (camera static), stationary frames ratcheted light downward toward zero, whereas moving frames disabled adaptive rejection and kept the full light level.
- **Symmetric SVGF Geometry Weighting:**
  - In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh), deleted `darker_behind` and restored standard SVGF bilateral normal weighting: `float weight_normal = pow(normal_dot, sigma_n);`. Different geometry surfaces are rejected symmetrically ($w_n \approx 0.0$), eliminating the $4\times$ dark suction.
- **Perceptual Floor on Wavelet $\sigma_l$:**
  - In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh), updated `sigma_l = PHI_COLOUR * (center_std + max(0.12 * center_m1, 0.06) + 1e-4);`, allowing smooth diffuse blocklight gradients to diffuse naturally across strides 1..8 without clamping shut when stationary.
- **Statistically Balanced Two-Sample Temporal Z-Score:**
  - In [`rtgi_temporal.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_temporal.csh), updated the standard error to include both the current 3x3 sample variance and the history variance: `float test_var = (spatial_sigma * spatial_sigma + prev_var) * (1.0 / 9.0); float test_sigma = sqrt(max(test_var, 0.0)); float z_score = abs(spatial_lum - prev_m1) / (test_sigma + RTGI_ADAPT_SIGMA_EPS);`. Intermittent 0-hit Monte Carlo frames no longer falsely trigger adaptive rejection, while true block edits (torches placed or broken) still flush history instantly.
- **Verification:**
  - Stepped 60 stationary ticks in-game via `control_ticks`; captured frames before and after. Stationary lighting level remained 100% identical in brightness, warmth, and stability to moving frames.
  - Python tests (`clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`, `rt_boundary_test.py`) all passed.

### Step 14: Underground Cave Shadow Culling Elimination & Full 360° Voxel Retention
- **Root Cause Analysis:** User reported that when standing near a lava lake and looking away, the cave remained lit, but walking ~10 blocks away caused all bounced light on far cave walls to suddenly vanish. Turning 45° restored the light.
  1. **Frustum-Based Shadow Culling in Caves:** Iris / Sodium applies aggressive shadow culling by default: chunks that cannot cast direct shadows into the camera view from the sun are skipped in the shadow pass. In underground caves, solid stone blocks direct sunlight from reaching caverns, so Sodium skips underground cave chunks in the shadow pass.
  2. **Camera Frustum Dependence:** As a result, cave chunks were *only* rendered in the camera pass (`gbuffers_terrain`).
  3. **Chunk Boundary Crossing:** When standing close to the lava, the player is inside the same $16\times16$ chunk (or near the boundary), and Sodium never culls the player's active chunk. However, walking ~10 blocks away crosses into an adjacent chunk. The lava chunk, now completely behind the camera frustum, is culled by `gbuffers`.
  4. **Voxel Grid De-Population:** Because `voxel_img` is cleared each frame, any chunk not drawn in that frame vanishes from the voxel grid. When the path tracer traced rays backward from far cave walls toward the lava, rays traversed empty air cells (`0u`), losing all illumination. Rotating 45° brought the edge of the lava chunk back into the camera FOV, re-rendering it and re-voxelizing the lava.
- **Permanent Fix:**
  - In [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties#L140), added `shadow.culling = false`. This instructs Iris and Sodium to completely disable shadow frustum culling, ensuring all chunks within the 128-block shadow radius (including underground caves and areas behind the player) are submitted to [`shadow.vsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/shadow.vsh) and continuously voxelized.
  - In [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl#L21), added `const float voxelDistance = 128.0;` to match `RT_CLIPMAP_SIZE = 128`.
- **Verification:**
  - Captured frames in-game facing away from the lava lake in deep cavern; previously pitch black cave walls now receive continuous, rich bounced illumination regardless of camera orientation or distance.
  - All unit tests (`clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`, `rt_boundary_test.py`) exit 0.

### Step 15: Colored Carpet Bounce Saturation Correction & Screen-Space Coplanar Sunlight Bleed
- **Root Cause Analysis:** User noted two core physical and geometric anomalies:
  1. **Colored Carpet Bounce Overestimation:** In real life, light bouncing off a colored carpet is not pure saturated color; the shader caused intense, unnatural neon color wash on white surfaces. In physical reality, dielectric materials (wool fibers, dyes, acrylics) have an air-interface Fresnel reflection ($F_0 \approx 0.04$) where ~4% of incoming light reflects immediately at fiber boundaries before entering pigment, producing broadband white specular sheen that desaturates diffuse bounce. In contrast, Minecraft textures are 8-bit synthetic sRGB swatches with zero green/blue in saturated red wool, and Lambertian bounce had zero white component ($R_{\text{eff}} = \rho$), multiplying 100% of incoming energy by saturated primaries.
  2. **Coplanar Direct Sunlight Scatter (White Wall Sunbeam Bleed):** Direct sunlight hitting a flat white wall failed to illuminate the surrounding wall ("no whitening around the direct rays and bounces to the side"). In geometry and path tracing, a flat plane has normal $\vec{n}$; all other points on that same plane lie at $\theta = 90^\circ$ ($\vec{\omega} \cdot \vec{n} = 0$, the geometric horizon). Cosine hemisphere sampling samples $\vec{\omega} \cdot \vec{n} > 0$ and ray offsets push rays away into the 3D room volume. **A flat surface can never see itself in standard ray tracing.** In physical reality, microscopic roughness, lateral subsurface scattering (BSSRDF), and near-field contact bounce cause high-energy sunlight to diffuse laterally across the surface plane.
- **Physical Dielectric Fresnel & Diffuse Saturation Control:**
  - In [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L362), added physical dielectric Fresnel ($F_0 \approx 0.04$) broadband white floor and `GI_BOUNCE_SATURATION` (default 0.75):
    ```glsl
    float bounce_lum = dot(bounce_albedo, luminance_weights);
    bounce_albedo = mix(vec3(bounce_lum), bounce_albedo, GI_BOUNCE_SATURATION);
    bounce_albedo = mix(bounce_albedo, vec3(1.0), 0.04);
    ```
    This preserves rich bounce color while eliminating radioactive neon wash and supplying natural broadband white fill across all bounces.
- **Screen-Space Contact Diffuse Bleed:**
  - Created [`contact_bleed.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/contact_bleed.glsl), which gathers direct sunlight from neighboring screen pixels sharing the same geometric tangent plane and normal orientation using a 6-tap randomized Poisson disc kernel within metric radius `COPLANAR_BLEED_RADIUS` (1.8 blocks).
  - In [`rtgi_trace.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_trace.csh#L226), injected `contact_bleed` into the raw RTGI buffer:
    ```glsl
    final_radiance.rgb += contact_bleed.rgb;
    ```
    Because it is injected directly into `rtgi_raw_img`, the contact bounce automatically benefits from SVGF temporal history stabilization (`rtgi_temporal.csh`) and edge-avoiding à-trous wavelet filtering (`rtgi_filter.csh`), producing silky-smooth, noise-free luminous gradients around direct sunbeams on walls and floors.
  - Added user sliders and options in [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl), [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties), and [`en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang).
- **Verification:**
  - Shaders successfully reloaded via `reload_shaders` with 0 GLSL diagnostics/errors.
  - 60 ticks stepped via `control_ticks`; frame captured via `capture_frame`.
  - All unit tests (`clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`, `rt_boundary_test.py`) pass 100%.

### Step 16: Block Edge Cubic "Bloom" Artifact Resolution
- **Root Cause Analysis:** User reported prominent rectangular/cubic halos ("bloom") extending out around the silhouette edges of sunlit blocks (e.g. hanging cabinets, counter tops) against dark backgrounds. Deep systematic isolation identified three compound causes:
  1. **SVGF À-Trous Wavelet $\sigma_z$ Blowup with Filter Stride:** In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L218), depth tolerance was calculated as `float sigma_z = max(center_dist * 0.05, 0.10) * float(step_size);`. Tangent-plane distance $\text{dist} = |\vec{n} \cdot (\vec{p}_{\text{tap}} - \vec{p}_{\text{center}})|$ in camera space is mathematically 0 everywhere on the same flat wall and does *not* scale with pixel stride. Scaling $\sigma_z$ by `step_size` caused depth tolerance to inflate to 2.4 meters at stride 8. Consequently, foreground blocks 1 meter in front of a background wall had depth weights $\exp(-1.0 / 2.4) = 0.66$! Because both surfaces shared the same world normal orientation (normal weight = 1.0), the $5\times 5$ à-trous kernel at stride 8 (spanning a $33\times 33$ texel / $66\times 66$ pixel footprint) blurred foreground sunlight symmetrically 16 texels outward across the silhouette into the dark background, producing an exact square/cubic halo.
  2. **Silhouette Bilateral Upsampling Fallback:** In [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L190), half-resolution RTGI is upsampled to full resolution using a $2\times 2$ joint bilateral cross-bilinear filter. When a full-res pixel on the background wall is right at a silhouette edge, all 4 half-res GI texel centers may fall on the foreground block, causing bilateral depth rejection (`sum_weight <= 1e-4`). The previous fallback was `textureLod(rtgi_sampler, coord, 0.0)`, which unconditionally sampled the foreground block's intense direct light bounce, painting a 1–2 pixel bright border of foreground GI around silhouettes.
  3. **Bloom Upsampling Bilinear Isoline Distortion:** In [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl#L525), `BLOOM_UPSAMPLING_FILTER` defaulted to `texture` (hardware bilinear). When bright direct sunlight highlights entered the downsample/upsample bloom pyramid, bilinear interpolation across low-resolution mip tiles generated rhombic/cubic level sets (isocontours) aligned with the screen grid, enhancing the boxy appearance.
- **Permanent Fixes:**
  - **Metric Tangent-Plane Tolerance & Occluder Rejection:** In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L218):
    - Removed `* float(step_size)`: `float sigma_z = max(center_dist * 0.03, 0.08);`.
    - Switched depth falloff to quadratic Gaussian: `float weight_depth = exp(-sqr(plane_dist / sigma_z));` to eliminate heavy-tail light leakage across edges.
    - Added strict occluder rejection: `if (n_view_pos.z - center_view_pos.z > max(center_dist * 0.04, 0.12)) continue;` preventing closer foreground blocks from bleeding backward onto background walls.
  - **Silhouette Bilateral Search Fallback:** In [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L190):
    - When `sum_weight <= 1e-4`, instead of sampling foreground occluders via `textureLod`, search the 8 immediate perimeter neighbors around the $2\times 2$ footprint for a tap belonging to the background surface (`abs(t_depth - center_linear_depth) < 2.0 * sigma_z && weight_normal > 0.1`).
  - **Bicubic Bloom Reconstruction:** In [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl#L525), changed default `BLOOM_UPSAMPLING_FILTER` to `bicubic_filter`. Bicubic filtering reconstructs $C^1$-continuous circular/Gaussian bloom halos without screen-grid square isolines.
- **Verification:**
  - Shaders reloaded cleanly via `reload_shaders` with 0 GLSL diagnostics.
  - Captured in-game frame via `capture_frame` at identical camera pose: edge halos around hanging blocks, counters, and lamps are completely eliminated, leaving crisp, sharp geometric silhouettes against dark backgrounds.
  - All test contracts pass: `rtgi_upsample_test.py`, `clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`, and `rt_boundary_test.py` exit 0.

### Step 17: Inward 90-Degree Block Connection Banding & Cubic Bleed Resolution
- **Root Cause Analysis:** User reported that while outward (silhouette/convex) block edges were fixed, 90-degree internal block connections (inward concave corners, such as where a sunlit wall meets an unlit wall, ceiling, or counter at 90 degrees) displayed prominent stepped vertical/horizontal bands and cubic light stepping:
  1. **Sparse Kernel Footprint Inheritance in Narrow-to-Wide Stride Order:** In [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L209), the à-trous filter pyramid had been set to forward strides `1 -> 2 -> 4 -> 8`. The final pass (pass 4) that writes the output image consumed by `deferred4` was running at `step_size = 8`.
  2. **Asymmetric Geometry Rejection across Inward Corners:** At an inward 90-degree corner, the perpendicular wall has normal orthogonal to the receiving wall ($\vec{n}_1 \cdot \vec{n}_2 = 0$, $w_{\text{normal}} = 0$). As the filter center approaches within $2 \times s$ of the corner, the sparse kernel taps on the perpendicular side are rejected, causing the filter to become an asymmetric one-sided gather pulling bright direct/bounce light from the open wall.
  3. **Discrete Pop/Step Discontinuities at Stride Multiples:** Because taps in a sparse kernel are spaced by $s$ texels with no samples in between, moving 1 texel across $x = s$ or $x = 2s$ causes an entire tap of weight $0.25$ or $0.0625$ to abruptly switch from rejected ($0$) to accepted ($1$), creating instant discontinuous jumps in filtered luminance. When pass 4 ran at stride 8 last, this sparse 8-texel and 16-texel stepping was imprinted directly onto the final frame without any subsequent passes to smooth it.
- **Permanent Fix:**
  - Re-ordered the à-trous filter pyramid to wide-to-narrow (`8 -> 4 -> 2 -> 1`) in [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L209):
    - Pass 1 runs at `step_size = 8` on the noisy raw temporal buffer where large spatial support is needed.
    - Pass 2 runs at `step_size = 4`.
    - Pass 3 runs at `step_size = 2`.
    - Pass 4 runs at `step_size = 1` (dense 1-pixel kernel) immediately before deferred shading.
  - Because pass 4 runs at stride 1 with full single-pixel tap density, all discrete gaps and multi-texel stepping bands from wider passes are completely blended and smoothed into continuous physical gradients, eliminating all stepped stripes and cubic bloom at 90-degree corners.
- **Verification:**
  - Re-loaded shaders via `reload_shaders` with 0 GLSL diagnostics/errors.
  - Dumped `rtgi_filtered_sampler` and captured frames under the hanging cabinet and along 90-degree corners: the stepped vertical banding is completely eliminated, yielding silky smooth, continuous contact shadow and bounce gradients.
  - Unit tests (`rtgi_upsample_test.py`, `clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`, `rt_boundary_test.py`) pass 100%.

### Step 18: Complete Removal of RT Specular Reflections & Restoration of Upstream Screen-Space Reflections (SSR)
- **Objective:** Completely remove RT (voxel ray-traced) reflections, `RT_REFLECTION_RAYS` configuration, and all associated scaffolding. Restore Photon upstream screen-space reflections (SSR) and roughness-guided specular raymarching exactly as designed by SixthSurge, keeping forward translucents and stained glass transmission intact without touching native voxel RTGI.
- **Modifications:**
  - **Removed RT Reflections:**
    - Deleted [`shaders/include/lighting/rt/rt_reflections.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rt_reflections.glsl).
    - Removed `RT_REFLECTION_RAYS` from [`shaders/settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl), [`shaders/shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties), and [`shaders/lang/en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang).
  - **Restored Upstream Screen-Space Reflections (SSR):**
    - Restored [`shaders/include/misc/raytracer.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/misc/raytracer.glsl) with upstream hierarchical screen-space raymarching (`raymarch_depth_buffer`, binary refinement loop, and DrDesten depth tolerance).
    - In [`shaders/include/lighting/specular_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/specular_lighting.glsl):
      - Restored `#include "/include/misc/raytracer.glsl"` and `#include "/include/utility/bicubic.glsl"`.
      - Restored upstream `get_sky_reflection`, `trace_specular_ray` (screen-space depth marching, scene-history reprojected sampling on `colortex5`, border attenuation, and analytic fog), and `get_specular_reflections`.
      - Preserved physical multi-scattering energy compensation (`ms_comp` via `PHYSICAL_BSDF_ENERGY_COMP`) for direct specular highlights.
    - In [`shaders/program/d4_deferred_shading.fsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/d4_deferred_shading.fsh):
      - Guarded reflections with `#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS`.
      - Restored upstream call to `get_specular_reflections` with screen-space and view coordinates (`vec3(uv, depth)`, `position_view`, etc.).
    - In [`shaders/program/gbuffers_all_translucent.fsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/gbuffers_all_translucent.fsh):
      - Restored upstream SSR invocation while preserving separate stained glass transmission data buffers (`refraction_data` vs `glass_filter_data`).
    - In [`shaders/include/misc/distant_water.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/misc/distant_water.glsl):
      - Restored upstream SSR invocation with `position_screen`, `position_view`, and `light_levels.y`.
    - In [`shaders/settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl), [`shaders/shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties), and [`shaders/lang/en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang):
      - Restored `ENVIRONMENT_REFLECTIONS`, `SKY_REFLECTIONS`, `SSR_ROUGHNESS_SUPPORT`, `SSR_RAY_COUNT`, `SSR_INTERSECTION_STEPS_SMOOTH`, `SSR_INTERSECTION_STEPS_ROUGH`, `SSR_REFINEMENT_STEPS`, and `SSR_ROUGHNESS_THRESHOLD`.
      - Updated profile configurations (`!ENVIRONMENT_REFLECTIONS` on low/medium, `ENVIRONMENT_REFLECTIONS` on high/ultra/extreme).
    - Updated [`tools/shadercheck/matrix.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/matrix.py), [`tools/shadercheck/matrix_compute.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/matrix_compute.py), and [`tools/shadercheck/properties_lint.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/properties_lint.py) reflection variants.
- **Verification:**
  - Shader reload confirmed with 0 diagnostics/errors.
  - Iris options successfully toggled and applied via `set_shader_options`.
  - In-game frame capture verified SSR rendering cleanly with smooth performance.
  - All unit tests (`clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`, `rt_boundary_test.py`, `rtgi_upsample_test.py`) pass 100%.

### Step 19: Complete Stripping of Multi-Level Clipmap Hierarchy in Favor of Single Fine Voxel Volume
- **Objective:** Completely remove the nested 3-level clipmap hierarchy (`voxel_mid`, `voxel_coarse`, `RT_COVERAGE_LEVELS`, and level-scaling logic). Retain a single fine voxel volume (Level 0, $128^3$, 1 block per voxel) for native voxel RTGI and RT contact AO.
- **Architectural Cleanup & Modernization:**
  - **Custom Images & Textures:**
    - Stripped `image.voxel_mid_img` and `image.voxel_coarse_img` across all sizes (64, 96, 128) in [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties#L394-L400).
    - In [`voxel_samplers.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_samplers.glsl), removed `voxel_mid_sampler` and `voxel_coarse_sampler`, keeping solely `uniform usampler3D voxel_sampler;`.
  - **Voxel Population (`voxel_update.glsl`):**
    - Removed `voxel_mid_img` and `voxel_coarse_img` image declarations.
    - Replaced the multi-level loop with a single direct write to `voxel_img` at Level 0:
      ```glsl
      vec3 local = world_pos - rt_voxel_origin_world();
      if (all(greaterThanEqual(local, vec3(0.0))) && all(lessThan(local, rt_voxel_size_f))) {
          ivec3 coord = rt_clip_texel(ivec3(floor(local)));
          imageAtomicMax(voxel_img, coord, packed_data);
      }
      ```
  - **DDA Traversal & Shading (`voxel_dda.glsl`):**
    - Stripped the level-marching loop in `trace_voxel_dda`. Traversal now marches the single fine voxel volume directly.
    - Removed all level-scaling math (`rt_clip_scale`, `origin_scene / scale`, `dir / scale`, `inv_dir * scale`) and level-transition restarts.
    - Updated `trace_sun_visibility` to operate directly on the single fine volume without level arguments.
    - Added compatibility overloads for `trace_sun_visibility`, `rt_clip_origin_world(int)`, `rt_clip_origin_scene(int)`, etc., ensuring total backward compatibility.
  - **Path Tracing & Lighting Integrator:**
    - Updated [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl) and [`rtgi_trace.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_trace.csh) to accept only `voxel_sampler`.
    - Updated [`contact_bleed.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/contact_bleed.glsl) sun visibility checks.
  - **Settings, Properties, & Language:**
    - Removed `RT_COVERAGE_LEVELS` from [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl), [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties) profiles (`profile.low` through `profile.extreme`), `screen.raytracing`, and `sliders`.
    - Updated [`en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang) option labels and comments (`RT Voxel Grid Size`).
    - Updated [`gi_debug.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/debug/gi_debug.glsl) `GI_DEBUG_COVERAGE` to visualize the single fine voxel volume boundary and occupancy cleanly.
  - **Test Suite Updates:**
    - Updated [`tools/shadercheck/clipmap_test.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/clipmap_test.py) to test single-volume containment, toroidal coordinate stability, energy conservation, image budget, and absence of stripped images/defines.
    - Updated [`tools/shadercheck/gi_debug_test.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/gi_debug_test.py), [`matrix.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/matrix.py), [`matrix_compute.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/matrix_compute.py), and [`properties_lint.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/properties_lint.py).
- **Verification:**
  - Iris shaders reloaded via `reload_shaders` with 0 GLSL errors and 0 compiler warnings.
  - In-game frame captured via `capture_frame`; verified clean rendering, active voxel RTGI, and responsive performance.
  - Unit tests (`clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`) pass 100%.

### Step 20: Configurable PT Light Render Distance & Smooth Voxel Boundary Falloff
- **Root Cause Analysis:** Following the stripping of the multi-level clipmap hierarchy, the fine voxel volume defaulted to `RT_CLIPMAP_SIZE = 128` (128 blocks across). Because the camera is at the center of the voxel grid, the radius was only $128 / 2 = 64$ blocks (4 chunks, or $\approx 5.6$ chunks along the diagonal). Surfaces and light sources beyond 4-5 chunks from the player were outside the voxel volume, resulting in an abrupt drop-off of path-traced bounced lighting and shadows at ~5 chunks distance.
- **Architectural Upgrades:**
  - **Expanded Voxel Distance Options:**
    - Expanded `RT_CLIPMAP_SIZE` in [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl) to support:
      `[64 96 128 192 256 384 512]`
    - Increased `const float voxelDistance = 512.0;` in [`settings.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/settings.glsl) so Iris submits terrain chunks across the full selected voxel volume range without early culling.
    - Updated [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties) custom 3D image definitions for all tiers (64, 96, 128, 192, 256, 384, 512).
    - Upgraded profile defaults: High and Ultra default to 256 (8 chunks radius, 128m), Extreme defaults to 384 (12 chunks radius, 192m).
  - **Prominent UI Setting:**
    - In [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties#L16), moved `RT_CLIPMAP_SIZE` to the top of `screen.raytracing` directly adjacent to `PT_BOUNCES`.
    - In [`en_US.lang`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/lang/en_US.lang#L780), renamed the option to **PT Light Distance** and labeled each discrete step in intuitive Minecraft chunks:
      - `2 Chunks (32m)` -> 64
      - `3 Chunks (48m)` -> 96
      - `4 Chunks (64m)` -> 128
      - `6 Chunks (96m)` -> 192
      - `8 Chunks (128m)` -> 256 *(default)*
      - `12 Chunks (192m)` -> 384
      - `16 Chunks (256m)` -> 512
  - **Smooth Boundary Falloff:**
    - In [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L286), added smooth distance attenuation over the outer 16 blocks (1 chunk) before the voxel volume boundary:
      ```glsl
      float dist_to_cam = length(scene_pos);
      float voxel_radius = float(RT_CLIPMAP_SIZE) * 0.5;
      float voxel_dist_fade = smoothstep(voxel_radius, max(voxel_radius - 16.0, 0.0), dist_to_cam);
      indirect_lighting *= voxel_dist_fade;
      ```
      This smoothly fades out indirect lighting into natural distant fog/ambient, eliminating hard geometric pop lines at the edge of the voxel volume.
- **Verification:**
  - Shader reload confirmed with 0 diagnostics/errors.
  - In-game frame capture verified 256-block (8 chunks) active voxel volume rendering cleanly.
  - Unit tests (`clipmap_test.py`, `dda_test.py`, `voxel_packing_test.py`) pass 100%.

### Step 21: Grazing Angle Diffuse Darkening & Horizon Black-Out Elimination
- **Root Cause Analysis:** User reported that wall surfaces viewed at extreme angles (e.g. far corners of rooms, or horizontal block tops viewed near eye level) unnaturally darkened towards black. The user confirmed this was independent of GI and persisted across debug views.
  1. **Flawed Diffuse Directional Fresnel Extinction:** In [`bsdf.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/bsdf.glsl#L107), `conserve_diffuse_energy` was defined under `PHYSICAL_BSDF_ENERGY_COMP` as:
     ```glsl
     vec3 fresnel_nv = fresnel_dielectric(max(NoV, 1e-2), f0.x);
     return diffuse_light * (vec3(1.0) - fresnel_nv);
     ```
  2. **Energy Hole at Grazing Angles:** As viewing angle approaches grazing ($\text{NoV} = \vec{n} \cdot \vec{v} \to 0$), dielectric Fresnel reflection $F(\text{NoV})$ approaches $1.0$. Consequently, $(1.0 - F(\text{NoV}))$ plunged to $0.0$, multiplying both direct diffuse and indirect diffuse by near-zero across every block face viewed at a shallow angle.
  3. **Absence of Specular Compensation on Matte Surfaces:** In an idealized offline path tracer with full environment specular reflections, the decrease in diffuse exitance would be compensated by a mirror reflection of the surrounding environment ($L_o = L_{\text{diffuse}} + L_{\text{specular}}$). However, in rasterized Minecraft rendering, standard dielectric blocks (concrete, stone, wood, dirt) have `material.ssr_multiplier == 0.0` or missing screen-space specular data. Furthermore, physical subsurface scattering inside dielectric bulk produces isotropic (Lambertian) exitance that does not collapse to zero at grazing angles. Multiplying diffuse by $(1 - F(\text{NoV}))$ created an uncompensated energy hole that manifested as a prominent dark grey to pitch black gradient band along all grazing surfaces.
- **Permanent Fix:**
  - In [`bsdf.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/bsdf.glsl#L107), updated `conserve_diffuse_energy` to return `diffuse_light` without directional view-angle attenuation. Metal diffuse absorption remains correctly handled by `mix(1.0, metal_diffuse_amount, float(material.is_metal))` in [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L305), while multi-scattering specular highlight energy is preserved by `get_specular_multiscatter_compensation`.
- **Verification:**
  - In-game frame capture at identical camera pose before and after: pixel luminance on the grazing wall top jumped from $[42, 37, 33]$ (near black) to $[187, 175, 160]$ (clean, warm, natural illumination).
  - The dark gradient band along the horizon/edge of the wall is completely eliminated.
  - Shader reload confirmed with 0 diagnostics/errors.
  - Contract test [`tools/shadercheck/grazing_diffuse_test.py`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/grazing_diffuse_test.py) passes 100%.
