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
- **3-Stage Barrier-Safe Grid Build (`shadowcomp_a` → `shadowcomp1_a` → `shadowcomp2_a`, `0.019 ms`):** Double-buffered parity header (`ent_hdr[16]`), `108 B` L0-resident `4×4×4` coarse brick occupancy (`ent_brick_occ[28]`), `96 B` L0 scalar-cached 4-quadrant XZ tight 3D sub-AABBs (`ent_q_aabb[24]`), `6.9 KiB` L1-resident 1-bit cell occupancy (`ent_occ[1728]`), contiguous CSR lists (`ent_offsets`, `ent_refs[65536]` with 18-bit `6×6×6` local slab rejection masks packed into upper bits `[14..31]`), tight 1/16th-block per-cell sub-AABBs (`ent_cell_aabb[55296]`), 2-pass in-workgroup opaque quad-pair merging (`ENT_FLAG_QUAD`, averaging albedo, cutting refs ~40%), and 128-bit vectorized `uvec4 ent_tris[]` (`3 × uvec4 = 48 B/tri`). Total `bufferObject.9` size: `1,942,544 B`.

### 3.2. Half-Res Emitter Discovery & Coplanar Hole-Fill (`deferred1_c/d` → `bufferObject.3`)
- `deferred1_c` (`rtgi_restir_di_temporal.csh`) keeps static voxel ReSTIR DI discovery using compact single-exit `trace_blocklight_voxel_vis` + `rtgi_receiver_origin_air`, converged 2-candidate RIS (`p_cnt >= 12`), and a Wave32-aligned 4-phase stationary-camera hold (still validating `emitter_index_member` every frame for 1-frame broken-torch reset; full updates on moving camera / disocclusions).
- `deferred1_d` (`rtgi_restir_spatial.csh`, `RTGI_SPATIAL_DI_FAST_FILL`) replaces legacy Pairwise-MIS visibility DDA (`0.376 ms`) with a `0.105 ms` (`64 VGPR / 16 W/S / 0 SpS / 0 UPhi`) zero-DDA 3-ring frame-rotated (`12` taps/frame = `48` distinct coplanar half-res taps over 4 frames) top-4 brightest (`target_pdf`-sorted) emitter gatherer + Winsorized `avg_restir_y` estimator, packed via `bl_pack_4slot_di()` (`pt_state.glsl`) into dead bank `1 - bank` (`0` extra VRAM, `0` races, `0` feedback into `deferred1_c`).
- `deferred1_c` continues to stamp `rtgi_frame_state_img` (`ivec2(3, bank)` = `di_stamp`, `ivec2(4, bank)` = bounce witness) and `rtgi_guide_emitter_changed` so broken torches reset Indirect GI on frame 1 and outdoor scenes without emitters skip `deferred1_d` and `deferred3_h/i/j` uniformly (`~0.00 ms`).

### 3.3. Full-Res Analytical Direct Blocklight & Unified Visibility (`blocklight_trace_temporal.csh`)
1. **Wave32-Coherent Parity-Free Top-4 Emitter Discovery:**
   - Unpacks the 4-slot `target_pdf`-sorted emitter lists (`bl_unpack_4slot_di`) across all coplanar `2×2` half-res corners (never skipping `(odd, odd)` pixels where bilinear `frac == (0, 0)`, eliminating the 4-cardinal probe loop and `(odd, odd)` parity drop-outs; neighbor top-2 dominant emitters can evict slot 3 so dominant lights are never crowded out on 5+ emitter clusters).
   - Sorts active keys into ascending order so all 32 lanes of every Wave32 trace the **same emitter** on each loop iteration `s` (coherent AABB early-outs and L1 entity/voxel cache hits).
2. **Zero-Firefly Analytical Radiance (`L_exact`):**
   - Evaluates exact exposed facing sides (`emitter_exposed_sides`, `emitter_face_weights`) and computes the **exposed-face-weighted centroid `em_point`** on the actual emitter surface (handles flush floor/wall glowstone and lava surfaces whose `box_center` sits behind the receiver plane).
   - Computes deterministic `em_rad = emission * (cos_x * proj_area / (pi * max(dist_sq, 0.12)))` — **0% ReSTIR weight variance and 0 fireflies** for 1–4 emitters.
   - For **5+ emitter clusters** (lava lakes, glowstone walls, multi-torch towns where a 5th distinct emitter is detected in the neighborhood), scales cleanly by `clamp(avg_restir_y / exact_unocc_y, 1.0, 12.0)`.
3. **Unified Single-Ray Visibility (`vis_trans`):**
   - STBN disk jitter strictly clamped inside `[em_box.lo + 0.004, em_box.hi - 0.004]` for physical area-light penumbras.
   - **(1) Static voxel DDA first** (`trace_blocklight_voxel_vis`, single-exit zero-array shape tests, cached step-0 air skip from `rtgi_receiver_origin_air`, skips `rec709_to_rec2020` when untinted — static-occluded rays skip entity tracing completely; on stationary converged open floors with `pen_u8 == 0` and a 1px `3×3` guard band, 3/4 Wave32 tiles reuse proven `all_static_clear` bit 27 and re-verify every 4th frame).
   - **(2) Entity triangles second** (`entity_trace_visibility`, gated by `BLOCKLIGHT_ENTITY_SHADOWS`, `em_y > 0.005`, and `max_of(vis_trans) > 1e-4`; 4-quadrant tight sub-AABB culling → `4×4×4` brick-skipping `t_max_v`-free flat DDA → 1/16th cell sub-AABB → 18-bit `6×6×6` slab bitmask → parallelogram quad/triangle intersection with immediate opaque break; ALWAYS traced every frame).
   - **(3) 1-shot foliage-only contact shadow** (`blocklight_foliage_contact_shadow` via already-bound `depthtex1` + `rtgi_is_foliage` check on `colortex1`) run in `deferred3_h` **after** the emitter loop (disjoint VGPR live range) and **before** `3×3` LDS + 20-frame temporal accumulation + 2-pass SIGMA denoising (eliminates raw 1-SPP grass speckles while keeping `deferred3_h` at `96 VGPR / 10 W/S`).
   - **Soft ground-contact penumbra floor:** `contact_pen = 0.085 * (1 - smoothstep(0.0, 0.28, blocker_dist))` on near-ground entity hits feathers rectangular foot-sole polygons naturally without detaching shadows; `penumbra_world` is only assigned when blocked energy exceeds `5%` of total unoccluded direct emitter energy.

### 3.4. Entity-Aware Dual-History & 2-Pass Anisotropic SIGMA (`bufferObject.2 [6*N..10*N)`)
- **Unified SSBO (`bufferObject.2`, `80 B/px`, `0` extra custom images):** Shares full-res `(linear_z, normal_code)` guide in Region `[0..4*N)` (written by `deferred3_e` in Overworld/End or `blocklight_trace_temporal` in Nether / `!SHADOW_PCF`, cleared to `0` on non-world pixels).
- **`ent_zone` Flag (`flags_u8` bit 1):** Separates temporal behavior between static surfaces (`!cur_ent_zone && !hist_ent_zone`: generous `1.65–2.0× spatial_sigma` noise floor, `20–24` frame convergence) and dynamic entity shadow zones (`cur_ent_zone || hist_ent_zone`: responsive `mean_l`-driven `adapt`, instant `adapt >= 0.90` exit snap when `hist_ent_zone && !cur_ent_zone`, `0` ghost trails).
- **2-Pass Anisotropic Elliptical Filter (`blocklight_filter.csh`):** Early-outs on sky/hand (`!hist_valid`), unlit dark pixels, converged zero-variance open lit walls, and converged deep solid umbra (`sigma_rel < 0.025` after `age >= 8`). Uses linearized exact plane-distance math (`2` FMAs/pair) + native `exp2()`, a 5-tap 1px cross on converged flat non-penumbra pixels in Pass 1 (`9`-tap anisotropic ellipse on all penumbras & young edges), and a 5-tap symmetric elliptical cross (`±major, ±minor`) in Pass 2.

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

| Pass (Optimized `ENTITY=true`) | W | VGPR (PreV) | SGPR | SpS / SpV | W/S | Scratch | CodeKB | UPhi | Live Med (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `shadowcomp_a/1_a/2_a` | 32 | 64 / 64 / 32 | 108 | `0 / 0` | 16 | 0 | 1.5 / 0.5 / 1.1 | 0 | `0.019` total |
| `deferred1_c` (ReSTIR DI Discovery) | 32 | **96** (94) | 108 | `0 / 0` | **10** | 0 | 63.9 | 3 | **`0.216`** |
| `deferred1_d` (Zero-DDA Coplanar Fill) | 32 | **48** (36) | 108 | `0 / 0` | **16** | 0 | 2.7 | **0** | **`0.024`** |
| `deferred3_h` (Full-Res Direct + Foliage SSCS) | 32 | **96** (93) | 108 | `4 / 0` | **10** | 0 | 42.9 | **0** | **`1.459`** |
| `deferred3_i` (SIGMA Pass 1) | 32 | **48** (41) | 108 | `0 / 0` | **16** | 0 | 4.5 | **0** | **`0.190`** |
| `deferred3_j` (SIGMA Pass 2 Cross) | 32 | **48** (38) | 108 | `0 / 0` | **16** | 0 | 4.1 | **0** | **`0.117`** |
