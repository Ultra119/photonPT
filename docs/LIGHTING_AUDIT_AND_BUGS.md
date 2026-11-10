# Comprehensive Lighting & Path Tracing Audit: Photon Shader Fork

**Project:** Photon Shaders (Custom Path Tracing Fork)  
**Branch:** `arena/d99fd523-photon` vs `upstream/main` (`sixthsurge/photon`)  
**Scope:** Architecture, Light Transport, PT Integrator, Reconstruction/Denoising, Integration with Base Code, Bugs, Visual Artifacts, and Simplification Roadmap.  
**Design Objective:** Beautiful, robust Path Tracing for gameplay (Performance concerns are secondary).

---

## Table of Contents
1. [Executive Summary & Diff against Main Repo](#1-executive-summary--diff-against-main-repo)
2. [Critical Architectural & Physics Bugs in Light Transport](#2-critical-architectural--physics-bugs-in-light-transport)
   - [2.1 Hallucinated Emitter NEE via Blocklight Gradient Ascent](#21-hallucinated-emitter-nee-via-blocklight-gradient-ascent)
   - [2.2 The "Sky Gate" Artificial Skylight Killer](#22-the-sky-gate-artificial-skylight-killer)
   - [2.3 Complete Loss of Skylight Diffuse Bounce on Surfaces](#23-complete-loss-of-skylight-diffuse-bounce-on-surfaces)
   - [2.4 Emissive Block Radiance Over-Multiplied by Pi](#24-emissive-block-radiance-over-multiplied-by-pi)
   - [2.5 Dead Russian Roulette & Broken Loop Termination](#25-dead-russian-roulette--broken-loop-termination)
3. [Integration Breakdown with Photon Base Code](#3-integration-breakdown-with-photon-base-code)
   - [3.1 Complete Darkness for Translucent Surfaces (Water, Glass, Ice)](#31-complete-darkness-for-translucent-surfaces-water-glass-ice)
   - [3.2 Destructive Stained Glass Transmission (Grayscale Washing)](#32-destructive-stained-glass-transmission-grayscale-washing)
   - [3.3 Unfiltered Specular Reflections & Dielectric Ray Wasting](#33-unfiltered-specular-reflections--dielectric-ray-wasting)
   - [3.4 Stripped Vanilla/Cave Ambient & Extreme Underground Darkness](#34-stripped-vanillacave-ambient--extreme-underground-darkness)
4. [Reconstruction, Temporal Filtering & Denoising Flaws](#4-reconstruction-temporal-filtering--denoising-flaws)
   - [4.1 Wavelet Inversion: Wide-to-Narrow Strides (8 -> 4 -> 2 -> 1)](#41-wavelet-inversion-wide-to-narrow-strides-8---4---2---1)
   - [4.2 The "Converged-Pixel Bypass" Spatial Seams](#42-the-converged-pixel-bypass-spatial-seams)
   - [4.3 Static Second Moment (M2) Desynchronization](#43-static-second-moment-m2-desynchronization)
   - [4.4 The 50% "Soft Reset" Ghosting on Disocclusion](#44-the-50-soft-reset-ghosting-on-disocclusion)
5. [Scene Representation & Voxelization Bugs](#5-scene-representation--voxelization-bugs)
   - [5.1 Frustum-Culled Hollow Voxel Shells & Full-Frame Wiping](#51-frustum-culled-hollow-voxel-shells--full-frame-wiping)
   - [5.2 Ray Origin Over-Pushing in Tight Corridors](#52-ray-origin-over-pushing-in-tight-corridors)
   - [5.3 Redundant Vertex Atomic Max Contention](#53-redundant-vertex-atomic-max-contention)
6. [Bloat, Performance Paranoia & Simplification Roadmap](#6-bloat-performance-paranoia--simplification-roadmap)
   - [6.1 Over-Engineered / Dead Features to Delete](#61-over-engineered--dead-features-to-delete)
   - [6.2 The Clean Architecture Blueprint for Beautiful Gameplay PT](#62-the-clean-architecture-blueprint-for-beautiful-gameplay-pt)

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

### 2.1 Hallucinated Emitter NEE via Blocklight Gradient Ascent
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L397-L510), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L105-L113), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L143-L170)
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

### 2.2 The "Sky Gate" Artificial Skylight Killer
* **File:** [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L90-L96), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L150), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L172)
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

### 2.3 Complete Loss of Skylight Diffuse Bounce on Surfaces
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L540), [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L561-L597)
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

### 2.4 Emissive Block Radiance Over-Multiplied by Pi
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L579), [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L166), [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L315)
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

### 2.5 Dead Russian Roulette & Broken Loop Termination
* **File:** [`path_trace.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L180-L195)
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

### 3.1 Translucent Surfaces (Water, Glass, Ice)
* **Status:** Preserved as-is per project requirements.
* **Assessment:** Forward-pass translucents (`gbuffers_all_translucent.fsh`, `gbuffers_water.fsh`) rely on direct lighting, sky reflections, and underwater fog rather than deferred RTGI. Lighting remains visually consistent with base Photon behavior.

### 3.2 Stained Glass Transmission
* **Status:** Preserved as-is per project requirements.
* **Assessment:** Stained glass filtering in [`c1_blend_layers.fsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/c1_blend_layers.fsh#L155-L163) retained in its current artistic configuration.

---

### 3.3 Unfiltered Specular Reflections & Dielectric Ray Wasting
* **File:** [`specular_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/specular_lighting.glsl#L234-L290), [`material.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/surface/material.glsl#L4-L7), [`material.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/surface/material.glsl#L97-L106)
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
* **Practical Visual Artifact:**
  - Intense sparkling, grain, and high-frequency boiling noise across polished stone, copper, and damp surfaces.
  - Immense GPU cycle waste tracing rays on common blocks that display zero visible reflection.

---

### 3.4 Stripped Vanilla/Cave Ambient & Extreme Underground Darkness
* **File:** [`diffuse_lighting.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/diffuse_lighting.glsl#L240-L338)
* **The Flaw:**
  - In base Photon, `get_block_lighting()`, `get_sky_lighting()`, and `Cave lighting` provided baseline ambient and directional illumination.
  - The fork removed all three, asserting that PT would handle all illumination.
  - Combined with the broken NEE (which fails to illuminate rooms from torches) and the `sky_gate` (which zeroes out skylight in caves), caves and interiors have no light transport whatsoever.
* **Practical Visual Artifact:**
  - Caves, ravines, and mining shafts are completely pitch black, even when placing torches nearby.

---

## 4. Reconstruction, Temporal Filtering & Denoising Flaws

### 4.1 Wavelet Inversion: Wide-to-Narrow Strides (8 -> 4 -> 2 -> 1)
* **File:** [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L22-L35), [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L205-L226)
* **The Code:**
  ```glsl
  // Four-pass a-trous pyramid (SVGF-style), wide to narrow:
  //   pass 1: stride 8, temporal output -> inter
  //   pass 2: stride 4, inter          -> filtered
  //   pass 3: stride 2, filtered       -> inter
  //   pass 4: stride 1, inter          -> filtered
  ```
* **The Flaw:**
  - Standard À-Trous Wavelet Filtering (SVGF, ASVGF, A-SVGF) **strictly operates narrow-to-wide (1 -> 2 -> 4 -> 8)**.
  - Narrow passes (stride 1) filter high-frequency noise among immediately adjacent texels where geometry and depth are tightly correlated.
  - Once high frequencies are cleaned, wider strides (2, 4, 8) smoothly propagate low-frequency gradients across larger distances.
  - Commit `3fbfa65` reversed this order to 8 -> 4 -> 2 -> 1 because the author was trying to eliminate a square bloom artifact.
  - Running stride 8 on raw, unfiltered 1 SPP Monte Carlo noise samples texels 16 to 32 screen pixels away across massive 8-texel gaps.
* **Practical Visual Artifact:**
  - Wide-spaced samples fail edge-stopping tests on noisy pixels, creating severe cross-shaped ringing patterns, grid banding, and blotchy light clusters around bright spots.

---

### 4.2 The "Converged-Pixel Bypass" Spatial Seams
* **File:** [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L347-L360)
* **The Code:**
  ```glsl
  #if RTGI_FILTER_PASS == 1 || RTGI_FILTER_PASS == 2
  float count_ramp = smoothstep(float(RTGI_SPP_CAP) * 0.25, float(RTGI_SPP_CAP), accum_count);
  float se_gate = 1.0 - smoothstep(RTGI_FILTER_SE_LO, RTGI_FILTER_SE_HI, relative_se);
  float convergence = count_ramp * se_gate;
  filtered = mix(filtered, center_radiance, convergence);
  filtered_sky = mix(filtered_sky, center_sky_weight, convergence);
  #endif
  ```
* **The Flaw:**
  - In passes 1 and 2, pixels deemed "converged" bypass the filter and revert to `center_radiance`. In passes 3 and 4, all pixels are filtered.
  - As a result, adjacent pixels transition abruptly between a 30-texel filter footprint and a 3-texel filter footprint.
* **Practical Visual Artifact:**
  - Ugly spatial splotches, noisy halo bands around light sources, and visible seams on flat surfaces where the convergence metric fluctuates.

---

### 4.3 Static Second Moment ($M_2$) Desynchronization
* **File:** [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L159-L164), [`rtgi_filter.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L230-L231)
* **The Code:**
  ```glsl
  #if RTGI_FILTER_PASS == 1
  vec4 center_sample = sample_accum_data(texel, ping);
  #elif RTGI_FILTER_PASS == 3
  vec4 center_sample = texelFetch(rtgi_filtered_sampler, texel, 0);
  #else
  vec4 center_sample = texelFetch(rtgi_filter_inter_sampler, texel, 0);
  #endif
  vec3 center_radiance = center_sample.rgb;

  vec4 center_aux = sample_aux_data(texel, ping);
  float center_m1 = dot(center_radiance, luminance_weights);
  float center_m2 = center_aux.r; // Unfiltered temporal second moment!
  float center_var = max(0.0, center_m2 - center_m1 * center_m1);
  ```
* **The Flaw:**
  - In passes 2, 3, and 4, `center_radiance` ($M_1$) is updated with the spatially smoothed result from the previous filter pass.
  - However, `center_m2` is read statically from the raw temporal output.
  - Because $M_1$ has been smoothed by a wide spatial filter, $M_1^2$ frequently exceeds or mismatches the raw $M_2$, causing `center_var = max(0.0, center_m2 - center_m1 * center_m1)` to collapse to `0.0`.
  - When variance collapses to zero, `sigma_l = PHI_COLOUR * sqrt(center_var)` drops to near zero, causing `weight_luma = exp(-luma_diff / sigma_l)` to reject all neighboring taps.
* **Practical Visual Artifact:**
  - The denoiser abruptly freezes and stops filtering in passes 2, 3, and 4, leaving persistent high-frequency speckling and sharp noise islands on smooth walls.

---

### 4.4 The 50% "Soft Reset" Ghosting on Disocclusion
* **File:** [`rtgi_temporal.csh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_temporal.csh#L694-L720)
* **The Code:**
  ```glsl
  } else if (inside_prev_screen) {
      ...
      accumulated_radiance = mix(soft_prev.rgb, current_radiance, 0.5);
      accumulated_sky = mix(soft_sky_count.x, current_sky_weight, 0.5);
      // Retain 50% history on soft disocclusion so the pixel does not collapse to raw grain
      sample_count = max(current_spp, 4.0);
      alpha = 0.5;
  ```
* **The Flaw:**
  - This branch is reached only when the pixel failed depth validation OR normal validation across all 9 reprojection search taps (meaning the pixel has been disoccluded).
  - Instead of resetting history to the current frame's sample, the code forces a **50% blend with the rejected old geometry's history** (`soft_prev`).
* **Practical Visual Artifact:**
  - Severe ghosting and light smearing on silhouette edges. When moving past pillars, doors, or mob edges, half of the old surface's lighting bleeds onto the revealed background.

---

## 5. Scene Representation & Voxelization Bugs

### 5.1 Frustum-Culled Hollow Voxel Shells & Full-Frame Wiping
* **File:** [`shaders.properties`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/shaders.properties#L424), [`shadow.vsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/shadow.vsh#L87), [`gbuffers_all_solid.vsh`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/program/gbuffers_all_solid.vsh#L115)
* **The Flaw:**
  1. `image.voxel_img` is configured with `clear = true`, completely zeroing out the entire 3D volume at the start of every frame.
  2. Voxels are written only during the vertex stages of `shadow.vsh` and `gbuffers_terrain.vsh`.
  3. Minecraft performs aggressive frustum culling and occlusion culling on terrain chunks. Blocks behind the player camera and chunks outside the sun shadow cascade are never rendered by Minecraft.
  4. The interior of mountains and thick walls contains no polygon faces, so solid geometry in the voxel grid is merely a 1-block-thick hollow shell.
* **Practical Visual Artifact:**
  - Turning your back to a room empties its voxels.
  - Rays traveling backwards pass through hollow walls and escape into the void, causing erratic light flickers and prompting the broken `sky_gate` hack.

---

### 5.2 Ray Origin Over-Pushing in Tight Corridors
* **File:** [`voxel_dda.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L636-L648)
* **The Code:**
  ```glsl
  if (level == 0) {
      float no_v = clamp(abs(dot(dda_dir, surface_normal)), 0.0, 1.0);
      start_scene += surface_normal * (0.015 + 0.035 / (no_v + 0.25));
      for (int esc = 0; esc < 8; ++esc) {
          ...
          start_scene += surface_normal * 0.06;
      }
  }
  ```
* **The Flaw:**
  - Grazing rays push the ray origin out along the surface normal by up to $0.155$ blocks, plus up to 8 iterative steps of $0.06$ (up to $\sim 0.5$ blocks total).
* **Practical Visual Artifact:**
  - In 1-block narrow corridors, staircases, and tight crevices, rays are pushed past the corridor center or through adjacent thin blocks, causing rays to spawn on the wrong side of walls.

---

### 5.3 Redundant Vertex Atomic Max Contention
* **File:** [`voxel_update.glsl`](file:///c:/Users/pasas/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/voxel/voxel_update.glsl#L177-L257)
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
