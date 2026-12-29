# Path-Traced Specular Reflections (`PT_REFLECTIONS`)

**Status:** Implemented & Verified (including Phase 4 Wave32 Water PT, Alpha-Cutout Foliage/Bamboo/X-Cross Plants, Vanilla+LabPBR/OldPBR Material Overhaul, `U1` Vanilla+PBR 2nd-Bounce Metadata, Wave32 Adaptive Sub-Resolution, and `96`-Block Horizon with Near-SSR Removal)  
**Scope:** Native full-resolution (`1.0×1.0`) textured voxel Path-Traced specular reflections across **all 3 dimensions** (`world0`, `world-1`, `world1`), covering opaque glossy/rough terrain (metals, copper oxidation, polished stones, glazed terracotta, quartz, gems, ores, obsidian, ice, concrete, bricks, wood, rain puddles, LabPBR 1.3 & OldPBR packs), **held blocks/items in hand (`is_hand`)**, and **above-water surfaces (`composite1_a.csh`)**, extending up to `96` blocks with near-field & rough SSR disabled (distant SSR kept strictly as a far-field fallback for smooth mirrors & water).

---

## 1. Final Architecture

1. **Persistent World-Space Face & Atlas Cache (`bufferObject.7`, `8.00 MiB`, `0` custom `image.*`):**
   - `262,144` slots × 32 B (`shaders/include/lighting/voxel/voxel_face_cache.glsl`, `voxel_face_cache_radius = max(96, rt_primary_max_distance)`) indexed by modular world coordinates (`10+9+10` bits + 3-bit face; isotropic cutout foliage/vines/plants/grates collapse to canonical face `0u` for ~5–6× lower jungle pressure and two-sided texture lookup).
   - Stores `packed_voxel`, `packed_shape`, exact `blocks.png` atlas UV rect, `RGB565` biome/vertex tint, exact **3-bit dihedral (`D4`) tangent UV orientation**, and **U1 PBR metadata** (`w1.z` bits `22..31`: 4b roughness, 1b metal, 4b emission, 1b valid) captured from `gbuffers_terrain.vsh`, `gbuffers_water.vsh`, and `shadow.vsh` with lock-free deterministic `atomicMax` `quad_rank` (zero multi-quad Z-fighting on stairs/slabs).
   - `voxel_update.glsl` voxelizes non-solid plants/decor (`2u–4u` grass/flowers/ferns/kelp, `14u` bamboo/vines/sugar cane/lily pads, `15u` corals/cobwebs/petals, `58u` rails/redstone, `102u` dripstone/scaffolding, `127u` sculk vein) with automatic sub-voxel AABBs (`VOXEL_SHAPE_OTHER`) and canonical diagonal X-cross markers (`VOXEL_SHAPE_PLANT`, face `0u`), while guaranteed full-cube PBR classes (`10144–10155`) keep the 1-vertex-per-quad fast path.
   - `deferred_a.csh` (`voxel_face_reinject.csh`, Wave32, `32 VGPR / 16W / 0 spill`, `0.035 ms`) re-stamps off-frustum cached cells into `voxel_img` + `voxel_shape_img` + `rtgi_emitter_marks_img`, performs frame-1 `depthtex1` frustum eviction + `U2` instant `WorldCache` invalidation, and populates `U1` PBR metadata from `colortex2` (LabPBR/OldPBR) with automatic fallback to `colortex1` (`material_vanilla_pbr_summary()`) for vanilla or unauthored `_s` blocks.
   - `WorldCache` (`rtgi_world_cache.glsl`) extended to `18000` frames (~3–5 min) with LRU slot reclaim so overhead ceilings stay lit indefinitely without greying out.
2. **PBR Material System & Vanilla Block Palette (`material.glsl`, `bsdf.glsl`, `block.properties`, `item.properties`):**
   - Continuous `material.metalness` across diffuse (`metal_diffuse_amount = 0.15` under `PT_REFLECTIONS`), specular highlights, SSR, and PT demodulation; corrected Kulla-Conty `F_avg = 20/21 * f0 + 1/21` multi-scatter compensation; `(1 - r)³` roughness-attenuated environment Fresnel on dielectrics (eliminates grazing white plastic edges on flat rough blocks).
   - Balanced vanilla material classes (`0..155`, including full-cube classes `10144–10155` with 0 duplicates): metals (gold, iron, netherite, forged steel), per-pixel copper oxidation/patina blend, physical-IOR gems vs redstone block, obsidian/crying obsidian, ice variants, glazed terracotta, polished quartz/marble, polished stones, prismarine, cut stone bricks/tiles, concrete, terracotta, metallic/gem ores & gilded blackstone, snow, wet mud, wood, and high-porosity matte dirt/grass/sand/stone/wool (`0` reflection rays, realistic rain darkening/puddle suppression).
   - Full **LabPBR 1.3 & OldPBR** resource-pack support: smooth `pbr_reflection_multiplier()` across the entire `0.0..0.85` roughness range (replaces legacy Kneemund hard cliff at `0.375`), automatic detection of Iris default unbound `_s` textures `(0,0,0,0)` / `(0,0,0,1)` preserving vanilla materials on unmapped blocks, `switch`-based Rec.2020 metal F0/F82 tables (`0` Vulkan scratch spills), and normal-map grazing backfacing guards.
3. **2-Bounce Textured & Alpha-Cutout PT Reflection Library (`shaders/include/lighting/rt/pt_reflections.glsl`):**
   - Live `4096×4096` block atlas bound via `customTexture.block_atlas = minecraft:textures/atlas/blocks.png` (`0` custom `image.*`, `0` `colortexN`).
   - Dedicated `voxel_ray_specular` mode in `voxel_dda.glsl` hits leaves (`5u`), mangrove roots (`31u`), copper grates (`126u`), thin glowing plants (`37u/49u/59u`), bamboo/vines (`14u`), and diagonal X-cross plants (`voxel_plant_cross_hit_nd`) with alpha-cutout continuation (`alpha < 0.45`, up to 3 skips).
   - Full PT hit shading: textured `block_atlas` albedo × biome tint with roughness-scaled mip footprint, texture-masked + LabPBR `_s` specular emitter radiance matched 1:1 to `colortex5`, converged `WorldCache` GI, post-loop lockstep `sample_direct_emitter_ex()` octree NEE (`bufferObject.4`), `shadowtex1` + `SHADOW_COLOR` tinted sunbeams (with two-sided foliage SSS), and roughness-weighted **2nd mirror-in-mirror specular bounce** driven by `U1` PBR metadata (`roughness < 0.22`).
4. **Adaptive Wave32 Opaque Pipeline (`deferred4_a..d.csh`, `bufferObject.8`, `0` custom `image.*`):**
   - `deferred4_a.csh` (`pt_refl_trace.csh`, Wave32 `8×4`, `112 VGPR / 9W / 0 spill / 0 scratch`): decoupled `pt_refl_max_distance` (`PT_REFL_DISTANCE`, default `96`m, up to `256`m / full clipmap) and `pt_refl_ray_distance` (`PT_REFL_RAY_DISTANCE`, default `64`m — cuts horizontal-ray cost on vertical walls by `4.4×`, `+0.033 ms` vs `+0.144 ms` in clock-locked `2400 MHz` offline RX 6800 XT `bench_pt_refl_dist.py`); matte/sky/distant early-out at `0` rays; deterministic mirror ray strictly for liquids/glass (`roughness <= 0.025`); trimmed GGX VNDF (`0.52..0.35` lobe trim) with sub-grid STBN for `0.025..PT_REFL_MAX_ROUGHNESS`.
   - **Wave32-Coherent High-Roughness Sub-Resolution (`PT_REFL_ROUGH_SUBRES`):** `2×2` blocks of `8×4` workgroups (`16×8 px` = 4 independent Wave32s) map via a 4-frame rotating Bayer pattern. In default `Adaptive` (`1`) mode, smooth/glossy (`< 0.22`) and held items trace 100% full-res (4/4 Wave32s), satin (`0.22..0.45`) traces exact 1/2 checkerboard (Wave32s 2–3 exit at 0 rays), and rough (`0.45..PT_REFL_MAX_ROUGHNESS`) traces rotating 1/4 2×2 (Wave32s 1–3 exit at 0 rays); `Aggressive` (`2`) shifts cutoffs to `0.12 / 0.30`; `Off` (`0`, `screenshot` default) traces 100% full-res.
   - `deferred4_b.csh` (`pt_refl_temporal.csh`, Wave32 `8×4`, `64 VGPR / 16W / 0 spill`): workgroup-level `wg_has_rough` gate skips the `10×6` LDS halo on matte/mirror tiles; reconstructs `pt_refl_untraced` sub-res pixels from LDS + history; smooth continuous `cam_motion` scaling (no motion-onset noise spike); surface-first reprojection with smoothed-`hit_dist` virtual reflection parallax (`roughness < 0.22`).
   - `deferred4_c.csh` & `deferred4_d.csh` (`pt_refl_filter.csh`, Wave32 `8×4`, `32 VGPR / 16W / 0 spill`): zero-blur bypass on mirrors (`<= 0.03`); 2-pass cascaded geometry-only SVGF in **Reinhard tone-mapped space** (Pass 0 dense `3×3`, Pass 1 13-tap 2-ring À-Trous with history-adaptive center weight and contact hardening).
   - `deferred4.fsh`: single coalesced 1-tap `pt_refl_load(0, texel, full_size)` + full-res demodulated Fresnel/albedo weight (`* PT_REFL_INTENSITY`); near-field SSR completely disabled inside PT range (`0..pt_refl_max_distance - 12.0`), and distant SSR restricted strictly to smooth mirrors (`roughness < 0.22`) & far water.
5. **Full-Res Wave32 Water Pipeline (`gbuffers_water.fsh` → `colortex7` → `composite1_a.csh` → `colorimg13`, `0` new custom `image.*`):**
   - `gbuffers_water.fsh` skips above-water raytracing and packs wave normal, `Fresnel × ssr_multiplier × fog.a`, flat face ID, and skylight into `colortex7`.
   - `composite1_a.csh` (`pt_refl_water.csh`, Wave32 `8×4`, `96 VGPR / 10W / 0 spill / 0 scratch`) runs once per front-most visible above-water pixel (`PT_REFL_WATER_FAST`, horizon controlled by `PT_REFL_WATER_DISTANCE` up to full clipmap), applies matching Overworld `air_fog_analytic()` on PT hits, and hands off clipmap misses / far crossfade seamlessly to distant SSR (`colortex5` with Froxel fog subtraction).
6. **Menu Options (`screen.reflections`, 2 columns) & Profiles:**
   - Toggles: `PT_REFLECTIONS` (ON on `high`/`ultra`/`screenshot`; OFF on `low`/`medium`), `PT_REFL_SECOND_BOUNCE` (ON by default).
   - Distance sliders (`32..256 m`, `256 = Max (Clipmap)` auto-clamped to `RT_CLIPMAP_SIZE / 2 - 4`): `PT_REFL_DISTANCE` (`64 / 96 / 128`), `PT_REFL_RAY_DISTANCE` (`48 / 64 / 96`), `PT_REFL_WATER_DISTANCE` (`48 / 64 / 96`, **realtime**).
   - Quality & look controls: `PT_REFL_ROUGH_SUBRES` (`0=Full Res / 1=Adaptive / 2=Aggressive`), `PT_REFL_MAX_ROUGHNESS` (`0.15..0.95`, default `0.75 / 0.85 / 0.90`), `PT_REFL_ROUGHNESS_SCALE` (`0.25..2.00`, **realtime**), `PT_REFL_INTENSITY` (`0.00..2.00`, **realtime**).

---

## 2. Roadmap — Remaining Improvements & Known Gaps

### A. Materials & Vanilla Block Coverage
1. **Stairs, Slabs & Walls Material Preservation (High Impact):**
   - Currently `bottom`/`top` slabs (`10112–10113`) and all stairs (`10098`, `10104–10110`, `10128–10143`) spend their `material_mask` ID on voxel shape encoding, causing polished stone, quartz, and cut copper stairs/slabs to shade as generic matte `0u` next to glossy full blocks of the same material.
   - *Fix:* Decouple voxel shape from G-buffer material ID (either encode shape purely in `voxel_update.glsl` while emitting the real material class to `colortex1`, or expand `voxel_shape_img` auto-capture for stairs/slabs).
2. **Remaining Unclassified Vanilla 1.20–26.4.1 Blocks:**
   - Glossy/obsidian/metal/ceramic: `respawn_anchor`, `ender_chest`, `heavy_core`, `vault`, `crafter`, `frosted_ice`, `conduit`, `shulker_box` / `*_shulker_box`, `honeycomb_block`, `decorated_pot`.
   - Mechanisms & unlit stations: `piston`, `sticky_piston`, `observer`, `dispenser`, `dropper`, unlit `furnace`/`blast_furnace`/`smoker`.
   - Porous/natural: `farmland`, `snow` (layer), `moss_carpet`, `bee_nest`, `target`.
3. **Procedural Vanilla Micro-Bump / Bevel Normals (`HARDCODED_SPECULAR && !NORMAL_MAPPING`):**
   - Vanilla block faces are geometrically 100% flat (`flat_normal`). Adding subtle screen-space or atlas-gradient micro-normal perturbation (strength `0.02–0.05` modulated by material class) will give gold bevels, iron seams, polished stone grain, and bricks organic specular breakup without requiring a PBR resource pack.
4. **Rain Wetness Film Across All Surfaces (`rain_puddles.glsl`):**
   - Extend wetness beyond flat top-face puddles (`flat_normal.y > 0.99`) so exposed walls and non-puddle tops receive a continuous moisture film (roughness reduction proportional to `wetness * skylight * (1 - porosity)`).

### B. Path-Traced Reflection Transport & Parity
5. **PT → Distant Fallback Seam & Full Near-SSR Elimination — DONE (Phase 1):**
   - `PT_REFL_DISTANCE` extended to `96`m (`up to 256`m / full clipmap), decoupled from `PT_REFL_RAY_DISTANCE` (`64`m), near-field SSR (`0..84 m`) completely disabled, and distant opaque SSR restricted strictly to smooth mirrors (`roughness < 0.22`). Future: optional full removal of opaque distant SSR once distant sky/LOD fallback covers far mirrors cleanly.
6. **`U4-B` — Water Surfaces & Clear Glass Visible Inside Mirrors & Puddles:**
   - Detect `air → water` crossings in `voxel_ray_specular` (sky/ceiling Fresnel `F0 = 0.02` + submerged absorption) and grazing clear-glass Fresnel (`80u`, `F0 = 0.04`) while preserving transmission.
7. **`U3` — `colortex4` (`d0_sky_map`) 1:1 Sky, Cloud & Celestial Parity:**
   - Upgrade `colortex4` from `192×108` to `256×144` or `384×216`, sync directly to `cloud_state_buf`, and render moon, stars, and aurora inside `colortex4` (plus 2nd-bounce analytic sun disc in `pt_reflections.glsl`).
8. **`U6` — Reflected Volumetric Godrays & Emitter Halos from Froxel Fog:**
   - Replace homogeneous `pt_refl_apply_hit_fog()` with lightweight 2–4 step volumetric scattering along reflected rays (`colortex8` + `shadowtex1` sunbeams + `bufferObject.4` emitter mist halos).
9. **Stained & Clear Glass PT Reflections (`gbuffers_water.fsh`):**
   - Migrate glass panels from legacy SSR to the deferred/PT reflection stack so windows reflect off-screen rooms and foliage without SSR edge holes.
10. **Dynamic Entities & Player in Reflections:**
    - Hybrid near-field screen-space check against `depthtex0` (entity layer) or lightweight entity proxy cards so players, mobs, and minecarts appear in nearby mirrors and water.
