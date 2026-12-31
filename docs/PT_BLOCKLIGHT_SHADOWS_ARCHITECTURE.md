# 3-Channel Full-Res PT Direct Blocklight & Dynamic Entity Shadows Architecture

**Status:** Implemented & Live Verified on Iris 26.4 Vulkan (`0` errors, `0` NaN/Inf across 25 textures, OpenGL 4.3 + Vulkan 1.2 compile-checked)  
**Companion Doc:** [PT_SHADOWS_ARCHITECTURE.md](PT_SHADOWS_ARCHITECTURE.md)  
**Menu & Profiles:** `BLOCKLIGHT_ENTITY_SHADOWS` replaces legacy `RTGI_VOXELIZE_ENTITIES` in `screen.shadows` and `screen.raytracing`:
- **ON** on `high`, `ultra`, `screenshot` (alongside `RTGI_EMITTER_SAMPLING && RTGI_RESTIR_DI`; entity/block-entity triangle capture gated by `ENTITY_SHADOWS` / `BLOCK_ENTITY_SHADOWS`).
- **OFF** on `low` and `medium` (`!RTGI_RESTIR_DI` → falls back to coupled bounce-0 voxel emitter MIS in RTGI with `0.00 ms` Channel-3 overhead).
- Full parity across `world0` (Overworld), `world-1` (Nether), and `world1` (End), plus `TAA`/`TAAU`, `DISTANT_HORIZONS`, and `VOXY`.

---

## 1. Core Architectural Principle: 3 Independent Lighting Channels

Direct blocklight is **never** subtracted from half-res Indirect GI and **never** mixed into the 64-frame Indirect GI denoiser. Deferred shading (`d4_deferred_shading.fsh`) performs pure physical additive composition:

$$\text{Diffuse} = \underbrace{\text{Sun/Moon} \cdot V_{\text{sun}}}_{\text{Channel 1 (SIGMA)}} + \underbrace{L_{\text{indirect GI}}}_{\text{Channel 2 (RTGI)}} + \underbrace{L_{\text{direct blocklight}}}_{\text{Channel 3 (Full-Res Direct)}}$$

| Channel | Passes | Resolution | Denoiser | Contains |
|---|---|---:|---|---|
| **1. Sun / Moon Direct** | `deferred3_e/f/g` | `1.0×` | Full-res SIGMA (`bufferObject.2 [0..6*N)`) | Voxel cone + residual shadow map (terrain, foliage, entities, clouds, distant SSRT) |
| **2. Pure Indirect GI** | `deferred1_a/b/e/f` → `deferred2_a` → `deferred3_a..d` | `0.5×` | Winsorized 64-frame Dual-History + 4-pass à-trous + WorldCache | Sky/moonlight ambient, sun bounces, bounce-1+ emitter reflections, non-indexed emitters (zero entity RT) |
| **3. Direct Blocklight + Entities + Foliage** | `deferred1_c/d` (discovery) → `deferred3_h/i/j` (`world-1: e/f/g`) | `1.0×` | Entity-aware Dual-History + 2-pass anisotropic SIGMA (`bufferObject.2 [6*N..10*N)`) | 100% of bounce-0 direct emission from indexed emitters, with static voxels + animated entity triangles + foliage-only contact shadows in **one unified visibility ray** |

**Why this eliminates every hybrid artifact by construction:**
- **Zero subtraction seams:** Static block shadows, moonlight shadows, and entity shadows can never over-darken moonlight/skylight GI or produce `blur(H) - H` bright/dark Mach bands.
- **Zero grass double-shadowing:** Static voxels, entities, and foliage contact shadows (`rtgi_is_foliage`) multiply the same `vis_trans` inside Channel 3.
- **Zero Indirect GI smear:** Bounce-0 indexed emission is zeroed out of `path_trace.glsl` (`RTGI_RESTIR_DI`) and `deferred1_d` no longer writes `direct_emitter` into `rtgi_raw_img` or `WorldCache`.
- **Zero 18-frame ReSTIR DI trails:** `deferred1_c` (`rtgi_restir_di_temporal.csh`) traces static voxels only (no entity raytracing in the 28-frame reservoir bank).

---

## 2. File & Pass Map

| Subsystem | Files |
|---|---|
| **Entity & Block-Entity Capture** | `program/shadow.vsh`, `program/shadow_entities_capture.gsh`, `world*/shadow_{entities,block}.gsh`, `include/lighting/voxel/{voxel_update,emitter_ids,emitter_shape}.glsl`, `block.properties` |
| **3D Entity Acceleration Grid** | `include/lighting/rt/entity_grid.glsl`, `program/rtgi/ent_grid_build.csh`, `world*/shadowcomp{,1,2}_a.csh` |
| **Static Voxel Visibility Split** | `include/lighting/rt/voxel_dda.glsl` (`voxel_ray_visibility_no_be`, `voxel_ray_visibility_gi`, `trace_blocklight_voxel_vis`, `trace_voxel_visibility_compact_ex`), `include/lighting/rt/rtgi_restir_gi.glsl` |
| **Decoupled RTGI & Emitter Discovery** | `include/lighting/rt/path_trace.glsl`, `include/lighting/rt/rtgi_restir.glsl`, `program/rtgi/rtgi_emitter_index.csh`, `program/rtgi/rtgi_restir_di_temporal.csh`, `program/rtgi/rtgi_restir_spatial.csh` |
| **Full-Res Direct Blocklight + SVGF** | `include/lighting/shadows/sigma_denoise.glsl`, `include/lighting/shadows/shadow_denoise.glsl`, `include/lighting/shadows/blocklight_denoise.glsl`, `program/shadows/blocklight_trace_temporal.csh`, `program/shadows/blocklight_filter.csh`, `world0/1/deferred3_{h,i,j}.csh`, `world-1/deferred3_{e,f,g}.csh` |
| **Composition, Options & Diagnostics** | `program/d4_deferred_shading.fsh`, `include/lighting/diffuse_lighting.glsl`, `settings.glsl`, `shaders.properties`, `lang/en_US.lang`, `tools/shadercheck/{matrix_compute,properties_lint}.py`, `tools/vulkan/vk_entity_diag.py` |

---

## 3. Subsystem Details

### 3.1. Exact Animated Entity & Block-Entity Grid (`bufferObject.9`, `1.85 MiB`, `0` Extra SSBO Slots)
- **Capture (`shadow_entities_capture.gsh`):** Hooks `shadow_entities` and `shadow_block` without extra Minecraft draw calls (`world0`/`world1` pass vertices unchanged to `shadow.fsh`; `world-1` discards rasterization after capture). Captures up to `16,384` triangles in a `48 × 24 × 48` block volume (`±24 m XZ`, `±12 m Y`) centered on `rt_voxel_size >> 1`.
- **16-Micro-Triangle (`4×4`) Alpha Cutout & Phase-2 Payload:** Samples the 16 exact congruent micro-triangle centroids while `tex` is bound (bijection in `entity_tri_cutout_bit()`, discards empty 2nd player skin-layer boxes and `lightning_bolt`), storing linear Rec.2020 `albedo` + `alpha_u8` for slime/translucent colored shadow tinting and future Phase-2 PT reflections.
- **Block-Entity De-Duplication:** `voxel_update.glsl` stamps bit `28` (`VOXEL_SHAPE_BLOCK_ENTITY_BIT`) into `voxel_shape_img` when `BLOCK_ENTITY_SHADOWS && BLOCKLIGHT_ENTITY_SHADOWS` are active; direct visibility skips bit-28 static AABBs and intersects the exact animated triangles in `bufferObject.9`. Emissive block entities (campfires, beacons, enchanting tables) set `be_skip = voxel_emitter_id(material_mask) ? 1u : 0u` in `shadow.vsh` so they never self-occlude their own emitted light in `entity_grid`.
- **3-Stage Barrier-Safe Grid Build (`shadowcomp_a` → `shadowcomp1_a` → `shadowcomp2_a`, `0.019 ms`):** Double-buffered parity header (`ent_hdr[16]`), `108 B` L0-resident `4×4×4` coarse brick occupancy (`ent_brick_occ[28]`), `96 B` L0 scalar-cached 4-quadrant XZ tight 3D sub-AABBs (`ent_q_aabb[24]`), `6.9 KiB` L1-resident 1-bit cell occupancy (`ent_occ[1728]`), contiguous CSR lists (`ent_offsets`, `ent_refs[65536]` with 18-bit `6×6×6` local slab rejection masks packed into upper bits `[14..31]`), tight 1/16th-block per-cell sub-AABBs (`ent_cell_aabb[55296]`), 2-pass in-workgroup opaque quad-pair merging (`ENT_FLAG_QUAD`, averaging albedo, cutting refs ~40%), and 128-bit vectorized `uvec4 ent_tris[]` (`3 × uvec4 = 48 B/tri`). Total `bufferObject.9` size: `1,942,544 B`.

### 3.2. Half-Res Emitter Discovery & Wave32 LDS Coplanar Union (`deferred1_c/d` → `bufferObject.3`)
- `deferred1_c` (`rtgi_restir_di_temporal.csh`) keeps static voxel ReSTIR DI discovery using compact single-exit `trace_blocklight_voxel_vis` + `rtgi_receiver_origin_air`, converged 2-candidate RIS & Wave32-aligned 4-phase stationary hold strictly on already-lit, converged pixels (`p_cnt >= 24u`; empty/unconverged/distant pixels always run at 100% rate + 4 candidates, and broken torches still validate `emitter_index_member` every frame).
- **TAA Subpixel Stability & Spatial-Temporal Propagation (`deferred1_c`):** On stationary cameras, `cam_exact_static` misses fall through to `2×2` reprojection instead of resetting `M` on thin distant roof stairs/grass; empty or weak (`cur_pdf < 0.05`) pixels probe 2 rotated coplanar neighbors in `prev_bank` (`r = 2, 5`), borrow brighter neighbors (`capped prev.count <= 6u`), and verify exact visibility at `origin` inside `restir_temporal_reuse()` (overcoming underground cave-emitter octree dilution with `0` shadow leaks). `restir_target_pdf_from_geom()` floors `max(cos_y, 0.02)` so grazing box faces on non-full emitters (soul campfires, lanterns, amethyst) never suffer `1000×` target-PDF dropouts along `em_box` planes.
- `deferred1_d` (`rtgi_restir_spatial.csh`, `RTGI_SPATIAL_DI_FAST_FILL`) replaces legacy Pairwise-MIS visibility DDA (`0.376 ms`) with a **2-stage Wave32 `8×4` LDS coplanar union** (`64 VGPR / 48 PreV / 16 W/S / 0 SpS / 0 UPhi`, `1.5 KB` LDS):
  - **Stage 1:** `12` coplanar global taps (`r = 1` cardinal, `r = 3` diagonal, 2-phase outer `r = 7` cardinal / `r = 5` diagonal) overlapping deeply across adjacent `8×4` workgroups + Winsorized `avg_restir_y` from converged (`M >= 8`) non-foliage lit reservoirs only.
  - **Stage 2:** Lockstep union across `16` uniform checkerboard LDS peers (`(px + py) & 1 == (frameCounter & 1)`, pre-rotated `view_normal`, `0` global reads), raising 3%-emitter coverage from `31%` to `>99.5%` and eliminating frozen 12-tap "snowflake" stamps on multi-emitter ceilings/walls (`bl_out` ceiling `rel_std: 0.0477 → 0.0027`, `>10%` snowflakes `11,201 → 0`, coplanar bright spikes `80 → 0`).
  - Packs sorted top-4 keys + `many` + `avg_y` via `bl_pack_4slot_di()` (`pt_state.glsl`) into dead bank `1 - bank` (`0` extra VRAM, `0` races, `0` feedback into `deferred1_c`).
- `deferred1_c` continues to stamp `rtgi_frame_state_img` (`ivec2(3, bank)` = `di_stamp`, `ivec2(4, bank)` = bounce witness) and `rtgi_guide_emitter_changed` so broken torches reset Indirect GI on frame 1 and outdoor scenes without emitters skip `deferred1_d` and `deferred3_h/i/j` uniformly (`~0.00 ms`).

### 3.3. Full-Res Analytical Direct Blocklight, Non-Full Emitters & Unified Visibility (`blocklight_trace_temporal.csh`)
1. **Wave32-Coherent Parity-Free Top-4 Emitter Discovery:**
   - Unpacks the 4-slot `target_pdf`-sorted emitter lists (`bl_unpack_4slot_di`) across all coplanar `2×2` half-res corners (never skipping `(odd, odd)` pixels where bilinear `frac == (0, 0)`, eliminating the 4-cardinal probe loop and `(odd, odd)` parity drop-outs; neighbor top-2 dominant emitters can evict slot 3 so dominant lights are never crowded out on 5+ emitter clusters).
   - Sorts active keys into ascending order so all 32 lanes of every Wave32 trace the **same emitter** on each loop iteration `s` (coherent AABB early-outs and L1 entity/voxel cache hits).
2. **Physically Exact Analytical Radiance (`L_exact`) — Zero Squares & Zero Corner Micro-Shadows:**
   - **True Full-Cube Emitters (`!voxel_non_full_emitter && emitter_box_is_full_cube`):** `bl_full_cube_geom()` evaluates the **exact analytical Lambertian rectangle contour integral** (Stokes' theorem over the 4 face edges with exact axis-aligned horizon plane clipping and numerically stable `atan(clen, d) / clen`), matching unbiased area-light integration from `0.001 m` contact corners out to `56 m` with zero corner micro-shadows and zero cross-shaped face-center lobes.
   - **Non-Full / Open Emitters (`!full_em`):** Uses a smooth rotationally-invariant ellipsoidal area model (`length(areas * dir) * cauchy_scale` from `clamp(box_center, 0.18, 0.82)`), eliminating discontinuous 6-plane box-edge dark trenches ("squares") on amethyst clusters, fire, soul fire, glow lichen, torches, lanterns, candles, cave vines, and campfires.
   - **5+ Emitter Clusters (`cluster_scale`):** Disabled on foliage (`!two_sided`) and when `cell_cnt < 4`, and smoothly gated by top-4 brightness evenness (`cluster_w = smoothstep(0.50, 0.85, top4_even)`, `max_cscale = mix(1.0, 8.0, cluster_w * cluster_w)` with zero `1.15` floor). Uniform lava lakes and glowstone walls keep full `6–8×` cluster energy, while 1–4 dominant lights plus weak distant lights stay strictly `1.00×` with zero binary `many = 0↔1` jumps or ReSTIR starbursts.
3. **Non-Full & Open Emitter Voxelization (`block.properties`, `voxel_update.glsl`, `emitter_ids.glsl`, `emitter_shape.glsl`, `voxel_dda.glsl`):**
   - `fire` (`block.16952`) and `soul_fire` (`block.16955`) are separated from full-cube `shroomlight` (`block.10040`) and `soul_campfire` (`block.10043`) via `shape_code = 27`, keeping identical `material_mask = 40 / 43` in `material.glsl` while pulling their flame vertices inward in `voxel_update.glsl`. The CAS merge loop also prevents `force_non_full` emitters (including multi-face corner `glow_lichen`) from collapsing into `(0..16)^3` full cubes.
   - `voxel_non_full_emitter()` excludes all sub-voxel emitters (`33, 34, 36, 37, 41, 43, 45, 47..50, 54..57, 59, 62, 114..120, 125`) from full-cube promotion in sun DDA (`voxel_is_exact_sun_occluder`), Contact AO (`trace_any_hit_cached`), and buried-face culling (`voxel_occludes_emitter_face` / `emitter_cell_buried`) so adjacent visible walls/floors always receive direct light and exact sun shadows come from `shadowtex1`.
   - `voxel_open_emitter()` (all non-full emitters except solid-base `end_portal_frame`, `enchanting_table`, `sculk_sensor`, `lava_cauldron`, `dragon_egg`) passes through in indirect GI (`voxel_ray_path` + `voxel_ray_visibility_gi` in `rtgi_restir_gi.glsl`) and cross-emitter `trace_blocklight_voxel_vis()` (after `cell == em_cell`), removing fake `-40%` GI shadows and dark color tints behind amethyst/fire/torches. `voxel_thin_plant_emitter()` stays strictly on non-indexed wispy plants (`49u`, `59u`) and emits `passed_emission` only on `step > 0`.
4. **Unified Single-Ray Visibility (`vis_trans`):**
   - STBN disk jitter strictly clamped inside `[em_box.lo + 0.004, em_box.hi - 0.004]` for physical area-light penumbras.
   - **(1) Static voxel DDA first** (`trace_blocklight_voxel_vis`, single-exit zero-array shape tests, cached step-0 air skip from `rtgi_receiver_origin_air`, skips `rec709_to_rec2020` when untinted — static-occluded rays skip entity tracing completely; on stationary converged open floors with `pen_u8 == 0` and a 1px `3×3` guard band, 3/4 Wave32 tiles reuse proven `all_static_clear` bit 27 and re-verify every 4th frame).
   - **(2) Entity triangles second** (`entity_trace_visibility`, gated by `BLOCKLIGHT_ENTITY_SHADOWS`, `em_y > 0.005`, and `max_of(vis_trans) > 1e-4`; 4-quadrant tight sub-AABB culling → `4×4×4` brick-skipping `t_max_v`-free flat DDA → 1/16th cell sub-AABB → 18-bit `6×6×6` slab bitmask → parallelogram quad/triangle intersection with immediate opaque break; ALWAYS traced every frame).
   - **(3) 1-shot foliage-only contact shadow** (`blocklight_foliage_contact_shadow` via already-bound `depthtex1` + `rtgi_is_foliage` check on `colortex1`) run in `deferred3_h` **after** the emitter loop (disjoint VGPR live range) and **before** geometry-aware `3×3` LDS (`tile_g[4][8]`) + 20-frame temporal accumulation + 2-pass SIGMA denoising (eliminates raw 1-SPP grass speckles while keeping `deferred3_h` at `96 VGPR / 10 W/S`).
   - **Soft ground-contact penumbra floor:** `contact_pen = 0.085 * (1 - smoothstep(0.0, 0.28, blocker_dist))` on near-ground entity hits feathers rectangular foot-sole polygons naturally without detaching shadows; `penumbra_world` is only assigned when blocked energy exceeds `5%` of total unoccluded direct emitter energy.

### 3.4. Entity-Aware Dual-History & 2-Pass Anisotropic SIGMA (`bufferObject.2 [6*N..10*N)`)
- **Unified SSBO (`bufferObject.2`, `80 B/px`, `0` extra custom images):** Shares full-res `(linear_z, normal_code)` guide in Region `[0..4*N)` (written by `deferred3_e` in Overworld/End or `blocklight_trace_temporal` in Nether / `!SHADOW_PCF`, cleared to `0` on non-world pixels).
- **Geometry-Aware `3×3` LDS & TAA Reprojection (`deferred3_h`):** `tile_g[4][8]` (`128 B`) packs `(linear_z, normal_code)` to reject depth/normal mismatches inside the `3×3` variance window (stopping shadowed edges from inheriting lit neighbors' `mean_l`/`spatial_sigma` on camera turn); `gather_blocklight_history()` falls through to `2×2` reprojection on `cam_exact_static` TAA misses (`age < 5: 5.5% → 1.3%`).
- **`ent_zone` Flag (`flags_u8` bit 1):** Separates temporal behavior between static surfaces (`!cur_ent_zone && !hist_ent_zone`: generous `1.65–2.0× spatial_sigma` noise floor, `20–24` frame convergence) and dynamic entity shadow zones (`cur_ent_zone || hist_ent_zone`: responsive `mean_l`-driven `adapt`, instant `adapt >= 0.90` exit snap when `hist_ent_zone && !cur_ent_zone`, `0` ghost trails).
- **2-Pass Anisotropic Elliptical Filter (`blocklight_filter.csh`):** Always clears `prev_bank` outputs (`uvec2(0u)`) on `!hist_valid || hist_age <= 0.0` so stale `uint32` stats bits never alias as `fp16` `136.47`/NaN on waving-grass/water/glass pixels (`foliage max: 136.47 → 0.96`); excludes `hist_fast_luma` from `has_signal` and gates `young_edge_w` by `smoothstep(0.5, 1.5, penumbra_px)` so camera turns never smear warm torchlight across hard shadow edges. Early-outs on unlit dark pixels, converged zero-variance open lit walls, and converged deep solid umbra (`sigma_rel < 0.025` after `age >= 8`). Uses linearized exact plane-distance math (`2` FMAs/pair) + native `exp2()`, a 5-tap 1px cross on converged flat non-penumbra pixels in Pass 1 (`9`-tap anisotropic ellipse on all penumbras & young edges), and a 5-tap symmetric elliptical cross (`±major, ±minor`) in Pass 2.

---

## 4. What Old Voxel-Light Pieces Remain vs Replaced

- **Still Required:**
  - `voxel_img`, `voxel_shape_img`, and `emitter_index` (`deferred_a..h`): required by Channel 2 (bounce-1+ indirect GI, sun bounces, sky occlusion), Channel 3 (`em_box`, `emission`, static voxel shadows, stained glass), and PT Reflections.
  - `deferred1_c` / `deferred1_d`: required as the half-res emitter discovery & 5+ cluster energy oracle (`bufferObject.3`) and `emitter_changed` / `di_stamp` driver.
  - Coupled bounce-0 emitter MIS in `path_trace.glsl`: still active on `low`/`medium` (`!RTGI_RESTIR_DI`).
- **Replaced / Removed when `RTGI_RESTIR_DI` is ON:**
  - Bounce-0 direct indexed emitter shading in `path_trace.glsl` & `rtgi_restir_spatial.csh` (`rtgi_raw_img` / `WorldCache`).
  - Legacy `RTGI_VOXELIZE_ENTITIES` voxelization in `shadow.vsh` / `voxel_update.glsl`.
  - Legacy half-res `rtgi_blocklight_contact_shadow` in `deferred1_d` (replaced by 1-shot foliage-only SSCS in `deferred3_h`).

---

## 5. Live Verified Performance (RX 6800 XT RADV NAVI21, `1920×1006`, `ultra`, Locked `2395–2400 MHz`)

Measured with frozen ticks, `0` Iris errors, `0` NaN/Inf across 25 textures, and `32/32` OpenGL + Vulkan compile configs passing (multi-light scene with `1.50M` lit pixels and 3 animated entities):

| Configuration | Wall (ms) | FPS | Recorded (`sum_mean`) | `deferred1_c + d` | `deferred3_h` | `deferred3_i + j` | `shadowcomp*` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pre-`de8bb01` (`6f99de8`)** | `9.383` | `106.6` | `7.219` | `~0.99` | `—` | `—` | `0.000` |
| **Unoptimized `de8bb01` (`bda1a8d`), `ENTITY=true`** | `13.028` | `76.8` | `10.688` | `0.618 + 0.377 = 0.995` | `3.153` (`144 VGPR / 25 SpS / 7W`) | `0.239 + 0.221 = 0.460` | `0.032` |
| **Unoptimized `de8bb01` (`bda1a8d`), `ENTITY=false`** | `11.565` | `86.5` | `9.145` | `0.995` | `~1.61` (`128 VGPR / 14 SpS / 8W`) | `0.460` | `0.000` |
| **Optimized (`sh2`), `ENTITY=true`** | **`10.302`** *(A1: `10.240`)* | **`97.1`** | **`8.080`** | **`0.216 + 0.024 = 0.240`** | **`1.459`** (`96 VGPR / 4 SpS / 10W / 0 UPhi`) | **`0.190 + 0.117 = 0.307`** | **`0.019`** |
| **Optimized (`sh2`), `ENTITY=false`** | **`9.829`** *(ABA)* | **`101.7`** | **`7.643`** | **`0.240`** | **`~1.05`** (`96 VGPR / 10W`) | **`0.307`** | **`0.000`** |
| **Total Saved (`ENTITY=true`)** | **`-2.726 ms`** (`+20.3 FPS`) | — | **`-2.608 ms`** | **`-0.755 ms` (`-75.9%`)** | **`-1.694 ms` (`-53.7%`)** | **`-0.153 ms` (`-33.3%`)** | `-0.013` |
| **Total Saved (`ENTITY=false`)** | **`-1.736 ms`** (`+15.2 FPS`) | — | **`-1.502 ms`** | **`-0.755 ms`** | **`~-0.56 ms`** | **`-0.153 ms`** | `0.000` |
| **Overhead vs Pre-`de8bb01` (`ENTITY=false`)** | **`+0.446 ms`** | — | **`+0.424 ms`** | — | — | — | — |

| Pass (`sh2` `75b7345`, `ENTITY=true`) | W | VGPR (PreV) | SGPR | SpS / SpV | W/S | Scratch | LDS (B) | CodeKB | UPhi | Live Med (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `shadowcomp_a/1_a/2_a` | 32 | 64 / 64 / 32 | 108 | `0 / 0` | 16 | 0 | 0 | 1.5 / 0.5 / 1.1 | 0 | `0.019` total |
| `deferred1_c` (ReSTIR DI Discovery) | 32 | **96** (94) | 108 | `0 / 0` | **10** | 0 | 0 | 67.6 | 3 | `0.309` |
| `deferred1_d` (Wave32 LDS 4-Slot Union) | 32 | **64** (48) | 108 | `0 / 0` | **16** | 0 | 2048 | 8.1 | **0** | `0.213` |
| `deferred3_h` (Full-Res Direct + Stokes Cube + Foliage SSCS) | 32 | **96** (94) | 108 | `4 / 0` | **10** | 0 | 1024 | 49.8 | **0** | `1.434` |
| `deferred3_i` (SIGMA Pass 1) | 32 | **48** (41) | 108 | `0 / 0` | **16** | 0 | 0 | 4.6 | **0** | `0.143` |
| `deferred3_j` (SIGMA Pass 2 Cross) | 32 | **48** (38) | 108 | `0 / 0` | **16** | 0 | 0 | 4.1 | **0** | `0.071` |

*Quality & stability verification (`vk_entity_diag.py` `--fireflies`, `--grass`, `--snowflakes`, `--channels`, `--voxels`):*
- **Foliage DI max (waving grass/water/glass):** `136.4727` (with NaN) → **`0.9581`** (`142×` lower, `0` NaN/Inf).
- **Multi-emitter ceiling snowflakes (`Ch3 bl_out`):** `rel_std` `0.0477 → 0.0027`, `>10%` snowflakes `11,201 → 0`, `<-10%` clumps `3,858 → 0`, coplanar bright spikes `80 → 0`.
- **TAA temporal retention & distant noise:** `age < 5` `5.5% → 1.3%`, `sig_rel p50` `0.086 → 0.055`, distant coplanar `z=12..45 m` std `0.0874 → 0.0712`.
- **Emitter contact geometry:** Amethyst wall trench (`0.030 → 0.048` dip) & GI shadow (`-44%`) eliminated; full-cube froglight corners monotonic via Stokes contour integral; `fire`/`soul_fire`/`glow_lichen` guaranteed non-full in `voxel_img`.
