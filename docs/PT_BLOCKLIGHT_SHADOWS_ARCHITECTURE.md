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
| **Entity & Block-Entity Capture** | `program/shadow.vsh`, `program/shadow_entities_capture.gsh`, `world*/shadow_{entities,block}.gsh`, `include/lighting/voxel/voxel_update.glsl` |
| **3D Entity Acceleration Grid** | `include/lighting/rt/entity_grid.glsl`, `program/rtgi/ent_grid_build.csh`, `world*/shadowcomp{,1,2}_a.csh` |
| **Static Voxel Visibility Split** | `include/lighting/rt/voxel_dda.glsl` (`voxel_ray_visibility_no_be`, `trace_voxel_visibility_compact_ex`) |
| **Decoupled RTGI & Emitter Discovery** | `include/lighting/rt/path_trace.glsl`, `include/lighting/rt/rtgi_restir.glsl`, `program/rtgi/rtgi_restir_spatial.csh` |
| **Full-Res Direct Blocklight + SVGF** | `include/lighting/shadows/sigma_denoise.glsl`, `include/lighting/shadows/shadow_denoise.glsl`, `include/lighting/shadows/blocklight_denoise.glsl`, `program/shadows/blocklight_trace_temporal.csh`, `program/shadows/blocklight_filter.csh`, `world0/1/deferred3_{h,i,j}.csh`, `world-1/deferred3_{e,f,g}.csh` |
| **Composition, Options & Diagnostics** | `program/d4_deferred_shading.fsh`, `include/lighting/diffuse_lighting.glsl`, `settings.glsl`, `shaders.properties`, `lang/en_US.lang`, `tools/shadercheck/{matrix_compute,properties_lint}.py`, `tools/vulkan/vk_entity_diag.py` |

---

## 3. Subsystem Details

### 3.1. Exact Animated Entity & Block-Entity Grid (`bufferObject.9`, `1.85 MiB`, `0` Extra SSBO Slots)
- **Capture (`shadow_entities_capture.gsh`):** Hooks `shadow_entities` and `shadow_block` without extra Minecraft draw calls (`world0`/`world1` pass vertices unchanged to `shadow.fsh`; `world-1` discards rasterization after capture). Captures up to `16,384` triangles in a `48 × 24 × 48` block volume (`±24 m XZ`, `±12 m Y`) centered on `rt_voxel_size >> 1`.
- **16-Micro-Triangle (`4×4`) Alpha Cutout & Phase-2 Payload:** Samples the 16 exact congruent micro-triangle centroids while `tex` is bound (bijection in `entity_tri_cutout_bit()`, discards empty 2nd player skin-layer boxes and `lightning_bolt`), storing linear Rec.2020 `albedo` + `alpha_u8` for slime/translucent colored shadow tinting and future Phase-2 PT reflections.
- **Block-Entity De-Duplication:** `voxel_update.glsl` stamps bit `28` (`VOXEL_SHAPE_BLOCK_ENTITY_BIT`) into `voxel_shape_img` when `BLOCK_ENTITY_SHADOWS && BLOCKLIGHT_ENTITY_SHADOWS` are active; direct visibility skips bit-28 static AABBs and intersects the exact animated triangles in `bufferObject.9`.
- **3-Stage Barrier-Safe Grid Build (`shadowcomp_a` → `shadowcomp1_a` → `shadowcomp2_a`, `0.020 ms`):** Double-buffered parity header (`ent_hdr[16]`), `6.9 KiB` L1-resident 1-bit occupancy (`ent_occ[1728]`), contiguous CSR lists (`ent_offsets`, `ent_refs[65536]`), tight 1/16th-block per-cell sub-AABBs (`ent_cell_aabb[55296]`), and 128-bit vectorized `uvec4 ent_tris[]` (`3 × uvec4 = 48 B/tri`).

### 3.2. Half-Res Emitter Discovery (`deferred1_c/d` → `bufferObject.3`)
- `deferred1_c` (`rtgi_restir_di_temporal.csh`) and `deferred1_d` (`rtgi_restir_spatial.csh`) keep full static voxel ReSTIR DI (with zero entity raytracing, eliminating 18-frame ReSTIR ghost trails).
- `deferred1_d` publishes spatially-reused DI reservoirs into the dead previous-frame bank (`1 - bank`) of `bufferObject.3` (`0` extra VRAM, `0` races, leaves `bank` intact for next frame's temporal reuse).
- `deferred1_c` continues to stamp `rtgi_frame_state_img` (`ivec2(3, bank)` = `di_stamp`, `ivec2(4, bank)` = bounce witness) and `rtgi_guide_emitter_changed` so broken torches reset Indirect GI on frame 1 and outdoor scenes without emitters skip `deferred3_h/i/j` uniformly (`~0.00 ms`).

### 3.3. Full-Res Analytical Direct Blocklight & Unified Visibility (`blocklight_trace_temporal.csh`)
1. **Wave32-Coherent Sorted 4-Emitter Discovery:**
   - Collects up to **4 unique 28-bit emitter cell keys** (`uvec4 cells`, ignoring face bits) from the `2×2` coplanar half-res `di_reservoirs` + 4 cardinal neighbors (`avg_restir_y > 0.015`).
   - Sorts active keys into ascending order so all 32 lanes of every Wave32 trace the **same emitter** on each loop iteration `s` (coherent AABB early-outs and L1 entity/voxel cache hits).
2. **Zero-Firefly Analytical Radiance (`L_exact`):**
   - Evaluates exact exposed facing sides (`emitter_exposed_sides`, `emitter_face_weights`) and computes the **exposed-face-weighted centroid `em_point`** on the actual emitter surface (handles flush floor/wall glowstone and lava surfaces whose `box_center` sits behind the receiver plane).
   - Computes deterministic `em_rad = emission * (cos_x * proj_area / (pi * max(dist_sq, 0.12)))` — **0% ReSTIR weight variance and 0 fireflies** for 1–4 emitters.
   - For **5+ emitter clusters** (lava lakes, glowstone walls, multi-torch towns where a 5th distinct emitter is detected in the neighborhood), scales cleanly by `clamp(avg_restir_y / exact_unocc_y, 1.0, 12.0)`.
3. **Unified Single-Ray Visibility (`vis_trans`):**
   - STBN disk jitter strictly clamped inside `[em_box.lo + 0.004, em_box.hi - 0.004]` for physical area-light penumbras.
   - **(1) Entity triangles** (`entity_trace_visibility`, gated by `BLOCKLIGHT_ENTITY_SHADOWS` and skipping tiny `< 0.008` distant emitters on unanimous open floors).
   - **(2) Static voxel DDA** (`trace_voxel_visibility_compact_ex`, skipped on unanimous 1-emitter open interiors and dim distant lights `< dim_vox_thresh` when all 4 corners are coplanar lit untinted).
   - **(3) 1-shot foliage-only contact shadow** (`blocklight_foliage_contact_shadow` via `depthtex2` + `rtgi_is_foliage` check on `colortex1`) run once after the loop on the strongest unoccluded nearby emitter (`lit_y > 0.012`, `dist < 8 m`).
   - **Soft ground-contact penumbra floor:** `contact_pen = 0.085 * (1 - smoothstep(0.0, 0.28, blocker_dist))` on near-ground entity hits feathers rectangular foot-sole polygons naturally without detaching shadows.

### 3.4. Entity-Aware Dual-History & 2-Pass Anisotropic SIGMA (`bufferObject.2 [6*N..10*N)`)
- **Unified SSBO (`bufferObject.2`, `80 B/px`, `0` extra custom images):** Shares full-res `(linear_z, normal_code)` guide in Region `[0..4*N)` (written by `deferred3_e` in Overworld/End or `blocklight_trace_temporal` in Nether / `!SHADOW_PCF`).
- **`ent_zone` Flag (`flags_u8` bit 1):** Separates temporal behavior between static surfaces (`!cur_ent_zone && !hist_ent_zone`: generous `1.65–2.0× spatial_sigma` noise floor, `20–24` frame convergence) and dynamic entity shadow zones (`cur_ent_zone || hist_ent_zone`: responsive `mean_l`-driven `adapt`, instant `adapt >= 0.90` exit snap when `hist_ent_zone && !cur_ent_zone`, `0` ghost trails).
- **2-Pass Anisotropic Elliptical Filter (`blocklight_filter.csh`):** Early-outs on both unlit dark pixels and converged zero-variance open lit walls (`~0.06 ms`), and runs variance- + penumbra-guided anisotropic filtering (`max_axis_px = 8.5 → 4.5 px`, RGB-aware edge stopping, `scale_y` floor `0.01`) on penumbras and moving shadows.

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

## 5. Live Verified Baseline & Next-Session Optimization Roadmap

Measured on RX 6800 XT (`RADV NAVI21`, `1920×1006`, `ultra`, locked `2400 MHz`, `0` errors, `0` NaN/Inf across 25 textures) on a worst-case 9-emitter outdoor scene (`1.91M` lit pixels):

| Pass | Mode | W | VGPR (PreV) | SGPR | SpS / SpV | W/S | Scratch | CodeKB | Live Med (ms) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `shadowcomp_a/1_a/2_a` | OPT | 32 | 64 / 64 / 32 | 108 | `0 / 0` | 16 | 0 | 1.5 / 0.5 / 1.1 | `0.019` total |
| `deferred1_c` (ReSTIR DI Temporal) | OPT | 32 | **96** (95) | 108 | `0 / 0` | **10** | 0 | 66.0 | `0.814` |
| `deferred1_d` (ReSTIR DI Spatial) | OPT | 32 | **128** (125) | 108 | `7 / 0` | **8** | 0 | 36.6 | `0.450` |
| `deferred3_h` (Full-Res Direct Blocklight) | OPT | 32 | 144 (132) | 108 | **30 / 0** | **7** | 0 | 43.1 | **`5.668`** |
| `deferred3_i / j` (2-Pass SIGMA Filter) | OPT | 32 | **64** (46/42) | 108 | `0 / 0` | **16** | 0 | 3.4 / 3.2 | `0.369 + 0.329` |

**Target for Next Optimization Session (`deferred3_h`: `5.67 ms → ~1.5–2.0 ms`, 100% lossless):**
1. **Eliminate `30` SGPR spills & reach `112–128 VGPR (8–9W)`:** Split `blocklight_foliage_contact_shadow` out of `deferred3_h` (e.g., fold into `deferred3_i` Pass 1 or a lightweight conditional branch after LDS barrier) so its live state and `gbufferProjection`/`depthtex2` never overlap with the `entity_trace_visibility` + `trace_voxel_visibility_compact_ex` loop.
2. **Per-emitter static-visibility reuse on multi-light open floors:** Record a 1-bit `static_edge` hint (or 4-corner visibility bitmask) per half-res DI reservoir in `deferred1_d` so open multi-light floors skip redundant full-res static voxel DDA on emitters that are already unanimously unoccluded across `2×2` (cutting ~65% of 3D voxel fetches on 2–9 light outdoor scenes while keeping 100% full-res static voxel DDA on every static shadow edge).
3. **Global Entity AABB wave-uniform early-out:** Check `subgroupAll(ent_aabb_miss)` / cheap point-vs-entity-range check before entering `entity_trace_visibility` on distant background pixels.
4. **Tighten `deferred3_i / j` early-out on smooth lit interiors:** Skip filtering when `center_sigma_rel` is converged and `penumbra_px < 0.85` to bring filter cost from `0.70 ms` down to `~0.15–0.25 ms` on open interiors.
