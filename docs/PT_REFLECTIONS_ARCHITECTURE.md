# Path-Traced Specular Reflections (`PT_REFLECTIONS`)

**Status:** Implemented & Verified  
**Scope:** Native full-resolution (`1.0×1.0`) 2-bounce textured voxel Path-Traced specular reflections across **all 3 dimensions** (`world0`, `world-1`, `world1`), covering opaque glossy terrain (metals, polished blocks, gems, obsidian, ice, rain puddles, LabPBR) + **held blocks/items in hand (`is_hand`)** within `rt_primary_max_distance` (`48`b `high`, `56`b `ultra`, `72`b `screenshot`), crossfading seamlessly to lightweight SSR + sky/clouds beyond the PT horizon.

---

## 1. Final Architecture

1. **Persistent World-Space Face & Atlas Cache (`bufferObject.7`, `4.00 MiB`, `0` custom `image.*`):**
   - `131,072` slots × 32 B (`shaders/include/lighting/voxel/voxel_face_cache.glsl`) indexed by modular world coordinates (`10+9+10` bits + 3-bit face).
   - Stores `packed_voxel`, `packed_shape`, exact `blocks.png` atlas UV rect, `RGB565` biome/vertex tint, and exact **3-bit dihedral (`D4`) tangent UV orientation** captured from `gbuffers_terrain.vsh`, `gbuffers_water.vsh`, and `shadow.vsh` with lock-free deterministic `atomicMax` `quad_rank` (zero multi-quad Z-fighting on stairs/slabs).
   - `deferred_a.csh` (`voxel_face_reinject.csh`, Wave32, `32 VGPR / 16W / 0 spill`, `0.014 ms`) re-stamps off-frustum cached cells (thick `-Y` ceilings, behind-camera walls/emitters) into `voxel_img` + `voxel_shape_img` + `rtgi_emitter_marks_img` with infinite in-radius retention + LRU slot replacement + frame-1 `depthtex1` frustum eviction of broken blocks/opened doors.
   - `WorldCache` (`rtgi_world_cache.glsl`) extended to `18000` frames (~3–5 min) with LRU slot reclaim so overhead ceilings stay lit indefinitely without greying out.
2. **2-Bounce Textured PT Reflection Library (`shaders/include/lighting/rt/pt_reflections.glsl`):**
   - Live `4096×4096` block atlas bound via `customTexture.block_atlas = minecraft:textures/atlas/blocks.png` (`0` custom `image.*`, `0` `colortexN`).
   - Full PT hit shading: textured `block_atlas` albedo × biome tint (`mip 0..1` on smooth mirrors), texture-masked specular emitter radiance matched 1:1 to `colortex5`, converged bilinear `WorldCache` GI, **`sample_direct_emitter_ex()` octree NEE (`bufferObject.4`)** on cold/unvisited walls, `shadowtex1` + `SHADOW_COLOR` tinted sunbeams, and **2nd mirror-in-mirror specular bounce** when hitting metals/gems/obsidian/ice.
   - Includes `voxel_dda.glsl` `voxel_box_hit()` 1-ULP boundary-flush precision fix eliminating black dithering on stairs, slabs, and partial shapes across both PT Reflections and RTGI.
3. **Full-Res Wave32 Pipeline (`deferred4_a..d.csh`, `bufferObject.8`, `0` custom `image.*`):**
   - `deferred4_a.csh` (`pt_refl_trace.csh`, Wave32 `8×4`): native `1.0×1.0`, matte/sky/distant early-out at `0` rays; deterministic mirror ray for `roughness <= 0.09` (covers iron/gold/diamond/obsidian centers & bevels + puddles with 0 noise & 0 lag); truncated GGX VNDF for `0.09..0.85`.
   - `deferred4_b.csh` (`pt_refl_temporal.csh`, Wave32 `8×4`): workgroup-level `wg_has_rough` gate skips the 60-load LDS halo on matte & smooth-mirror tiles; smooth mirrors pass straight through with `0` frames of lag; rough surfaces use Dual-History fast/slow luminance divergence + tone-mapped YCoCg variance clamp + exact stationary fast path.
   - `deferred4_c.csh` & `deferred4_d.csh` (`pt_refl_filter.csh`, Wave32 `8×4`): zero-blur bypass on smooth mirrors; 2-pass cascaded geometry-only SVGF (reusing dead `prev_bank` for `0` extra VRAM) on rough `0.095..0.85`.
   - `deferred4.fsh`: single coalesced 1-tap `pt_refl_load(0, texel, full_size)` + full-res demodulated Fresnel/albedo weight + smooth 8-block crossfade into distant SSR.
4. **Menu Option & Profiles:**
   - `PT_REFLECTIONS` ("Path-Traced Reflections") in `screen.reflections`: default **ON** on `high`, `ultra`, `screenshot`; default **OFF** on `low` and `medium`.
   - Follow-up Phase 4 (separate track): near-field water (`gbuffers_all_translucent.fsh` after T5a spill cleanup).
