# Photon Path-Tracing Fork: Technical Audit & Improvement Roadmap

**Base comparison:** `upstream/main` (`sixthsurge/photon` @ `6e67b36`) vs current fork `HEAD`  
**Prior audit reviewed:** [`LIGHTING_AUDIT_AND_BUGS.md`](./LIGHTING_AUDIT_AND_BUGS.md)

---

## 1. Executive Assessment & Why [`LIGHTING_AUDIT_AND_BUGS.md`](./LIGHTING_AUDIT_AND_BUGS.md) Drifted

Across ~174 modified/added files (`+10,494 / -6,432` lines from upstream Photon), iterative AI sessions replaced Photon's LPV blocklight, SH skylight, and GTAO/SSAO with a voxel path tracer (`rtgi_trace.csh`), SVGF temporal accumulation (`rtgi_temporal.csh`), a 4-pass à-trous filter (`rtgi_filter.csh`), and voxel contact AO (`d3_ao.fsh`).

Whenever visual artifacts appeared, subsequent commits frequently patched symptoms with heuristic clamps, screen-space hacks, or vanilla-lightmap gates instead of fixing the underlying root causes—and in several cases undid fixes still marked `[FIXED]` in [`LIGHTING_AUDIT_AND_BUGS.md`](./LIGHTING_AUDIT_AND_BUGS.md):

1. **Wavelet stride order re-inverted:** Marked `[FIXED]` (`1 -> 2 -> 4 -> 8`) in §4.1 of [`LIGHTING_AUDIT_AND_BUGS.md`](./LIGHTING_AUDIT_AND_BUGS.md), then reverted back to `8 -> 4 -> 2 -> 1` in commit `677b7f2` (`../shaders/program/rtgi/rtgi_filter.csh`).
2. **Unused `sky_irradiance` reintroduced:** Marked `[FIXED]` in §2.3, then stripped again in commit `0810987`, leaving `sky_irradiance` fetched in `rtgi_trace.csh` and passed unused into `shade_voxel_hit`.
3. **Documented code never committed:** Step 20 (`b926ef8`) documented a 16-block `voxel_dist_fade` in `diffuse_lighting.glsl`, while the actual diff in that commit added only a blank line.
4. **Failing & stale test harness:** 4 of the Python test scripts in `../tools/shadercheck/` fail on `HEAD` (`pt_state_test.py` crashes on deleted `voxel_cache_generate.csh`; `rtgi_filter_test.py` asserts the deleted converged-pixel bypass; `rt_boundary_test.py` and `properties_lint.py` assert deleted DDGI/voxel-cache options and buffers).

---

## 2. Catalogue of Bugs & Architectural Flaws

### 2.1 Light Transport & Color Physics

1. **Missing `rec709_to_rec2020` Conversion (Root Cause of "Neon Carpet Bounce")**
   - **Files:** `../shaders/include/lighting/voxel/voxel_palette.glsl`, `../shaders/include/lighting/voxel/voxel_update.glsl`, `../shaders/include/lighting/voxel/light_colors.glsl`, `../shaders/include/lighting/rt/voxel_dda.glsl`, `../shaders/include/debug/gi_debug.glsl`
   - **Problem:** Photon's entire lighting pipeline runs in **linear Rec.2020** (`material.albedo = srgb_eotf_inv(albedo_srgb) * rec709_to_rec2020` in `material.glsl`). Voxel albedos, emitter colors, and stained-glass tints were kept in **sRGB / linear Rec.709** without multiplying by `rec709_to_rec2020`. Feeding Rec.709 `(1, 0, 0)` into a Rec.2020 pipeline treats sRGB primaries as hyper-saturated Rec.2020 laser primaries. Instead of fixing the color space, commit `b0de4fe` added `GI_BOUNCE_SATURATION = 0.75` plus a fake 4% white diffuse floor (`mix(bounce_albedo, vec3(1.0), 0.04)`), making pitch-black blocks reflect white light.
2. **Leftover 15-Block `sky_access` Gate (`receiver_skylight`)**
   - **File:** `../shaders/include/lighting/rt/path_trace.glsl`
   - **Problem:** `sky_access = smoothstep(0.02, 0.08, receiver_skylight)` was added before `shadow.culling = false` fixed frustum-culled rear walls. Because vanilla `receiver_skylight` hits `0.0` at 15 blocks horizontally from any opening, multiplying `direct_sun_color * sky_access` and `sky_radiance * sky_access` zeroes out all path-traced sun and sky light deeper than 15 blocks inside caves, tunnels, and windowed rooms—while `trace_sun_visibility` lacked a `shadowtex1` macro-occlusion check beyond 48 blocks.
3. **Non-Physical Multi-Bounce Albedo Amplification**
   - **File:** `../shaders/include/lighting/rt/path_trace.glsl`
   - **Problem:** `continuation_albedo = clamp01(pow(hit.albedo, vec3(0.8)) * 1.35)` clamps every channel `>= 0.687` (quartz, snow, sand, wool, birch) to `1.0` (lossless white mirror) and shifts hues when one channel saturates first.
4. **Screen-Space Contact Bleed (`contact_bleed.glsl`) Double-Counting & Wall Leaks**
   - **Files:** `../shaders/include/lighting/rt/contact_bleed.glsl`, `../shaders/program/rtgi/rtgi_trace.csh`
   - **Problem:** Duplicates first-bounce corner sunlight already integrated by `evaluate_path_trace`, performs no occlusion test between receiver and tap (bleeding sunlight through 1-block walls/pillars), and runs up to 7 extra 48-step `trace_sun_visibility` marches per pixel.
5. **Dead `sky_irradiance` Parameter & `PT_GLOSSY_TRANSPORT` RNG Reuse**
   - **Files:** `../shaders/program/rtgi/rtgi_trace.csh`, `../shaders/include/lighting/rt/path_trace.glsl`, `../shaders/include/lighting/rt/voxel_dda.glsl`
   - **Problem:** `sky_irradiance` is fetched and passed through `evaluate_path_trace` -> `trace_voxel_dda` -> `shade_voxel_hit` without ever being read. In `PT_GLOSSY_TRANSPORT`, `next_u.x < 0.2` is reused without rescaling for azimuth/radius sampling, restricting glossy $\phi$ to `[0°, 72°)` and punching a 26.5° hole around the diffuse normal.

### 2.2 Voxelization & Scene Representation

1. **No-Op "Toroidal" Addressing on a Per-Frame Cleared Volume**
   - **Files:** `../shaders/include/lighting/voxel/voxel_constants.glsl`, `../shaders/shaders.properties`
   - **Problem:** `image.voxel_img` has `clear = true` (up to `512³ × 4 B = 537 MB` cleared every frame). Because callers shift coordinates into `[0, dim)` and check `is_inside_voxel_grid` before calling `rt_clip_texel`, `floor(vec3(cell) / dim)` is identically `0.0`—making `rt_clip_texel` a pure floating-point no-op inside every DDA step.
2. **Hardcoded `voxelDistance = 512.0` & 48× Per-Block Atomic Contention**
   - **Files:** `../shaders/settings.glsl`, `../shaders/include/lighting/voxel/voxel_update.glsl`
   - **Problem:** `voxelDistance = 512.0` forces unculled chunk submission far beyond smaller `RT_CLIPMAP_SIZE` settings (`64..256`), and all 4 vertices of all 6 faces write identical block centers via `imageAtomicMax` in both `gbuffers_terrain` and `shadow`.
3. **`imageAtomicMax` Bit-Priority Inversion & Grass-Block Dirt Overwrite**
   - **File:** `../shaders/include/lighting/voxel/voxel_storage.glsl`
   - **Problem:** `block_id` (bits `25..31`) sits *above* `is_emitter` (bit `24`), so generic terrain (`111u`) and stairs/slabs (`98u..113u`) overwrite emitters (`32u..79u`). Across a grass block's 6 faces, upper bits tie and `quantized.b << 10u` wins, causing brown dirt sides/bottoms (higher blue channel) to overwrite green grass tops.
4. **Palette ID Mismatches & Bypassed Slab Heuristic**
   - **Files:** `../shaders/include/lighting/voxel/voxel_palette.glsl`, `../shaders/include/lighting/voxel/voxel_update.glsl`, `../shaders/block.properties`
   - **Problem:** `0u -> 111u` runs before `get_voxel_shape_class`, which early-returns `VOXEL_SHAPE_CUBE` for `111u` and bypasses the `at_midBlock` slab detector. `voxel_palette.glsl` maps `6u` (unused), `10u` (granite/diorite coded as wood), `11u` (obsidian/nether brick coded as terracotta), and `13u` (diamond/quartz coded as netherrack) incorrectly, while `99u..101u` and `103u` are orphan IDs absent from `block.properties`.

### 2.3 SVGF Temporal Accumulation & Spatial Filtering

1. **Double TAAU Scaling & Unclamped TAAU Borders**
   - **Files:** `../shaders/program/rtgi/rtgi_temporal.csh`, `../shaders/include/lighting/diffuse_lighting.glsl`
   - **Problem:** `pt_spatial_fallback` applies `taau_framebuffer_uv(n_uv)` to a UV already in framebuffer space (`0.75²` offset under default TAAU), and neighbor clamps use `target_res - 1` / `gi_res - 1` instead of `active_res - 1`, sampling zeroed out-of-viewport texels along top/right borders.
2. **Unguarded 16-Tap Catmull-Rom History Resampling**
   - **File:** `../shaders/program/rtgi/rtgi_temporal.csh`
   - **Problem:** Unconditionally filters 4×4 history taps without bilateral depth/normal checks or 2×2 AABB clamping, bleeding zeroed sky/disoccluded texels and negative-lobe ringing across edges while `prev_m1` / `m2` use point-sampled `prev_sample`.
3. **Oblique Wall View-Z Cutoff, Inverted Strides & Unpropagated Variance**
   - **File:** `../shaders/program/rtgi/rtgi_filter.csh`
   - **Problem:** `if (n_view_pos.z - center_view_pos.z > max(center_dist * 0.04, 0.12)) continue;` discards half the filter kernel on any obliquely viewed flat wall or floor (`plane_dist == 0.0`). Variance is never pre-blurred or propagated across passes `1 -> 2 -> 4 -> 8`, locking `sigma_l` shut on zero-hit pixels.

### 2.4 Base-Photon Integration & Repository Bloat

1. **Distant Chunks, Distant Horizons / Voxy (`LOD_MOD_ACTIVE`), Forward Translucents & Hand Depth:**
   - Out-of-volume terrain (`> RT_CLIPMAP_SIZE / 2`) traces rays from outside the voxel grid instead of smoothly blending to Photon's analytical sky/blocklight fallback.
   - `rtgi_*.csh` and `diffuse_lighting.glsl` hardcode `depthtex1` instead of `combined_depth_tex`, giving Distant Horizons / Voxy terrain zero indirect lighting, and omit `fix_hand_depth`, placing held items ~5 cm inside the player's head.
   - Forward translucents (`gbuffers_all_translucent.fsh`, `dh_water.fsh`, `voxy_translucent.glsl`) receive `indirect_lighting = vec3(0.0)`.
   - Nether (`NETHER_I`) and End (`END_AMBIENT_I`) surface `ambient_color` floors were dropped; `SKYLIGHT_I`, `BLOCKLIGHT_I`, `BLOCKLIGHT_R/G/B`, and `dynamicHandLight` are dead settings; `c22_copy_ao.fsh` (Intel AO buffer-flip fix) and `de_DE.lang` / `pt_BR.lang` / `tr_TR.lang` were deleted.
2. **VRAM & Debug/Test Bloat:**
   - `rtgi_state_img` (`rgba16f`) is allocated and written twice per frame even when `GI_DEBUG == 0`; `RTGI_INTENSITY` and `RTGI_BRIGHTNESS` are duplicate multipliers; `conserve_diffuse_energy` is a no-op; `GI_DEBUG_PROBE` and `GI_DEBUG_BYPASS` are dead modes; `docs/rt_pt_lighting_comparison.md.md` has a double extension.

---

## 3. Phased Atomic Improvement Roadmap

Each item below is scoped as an independent, verifiable Git commit.

### Phase 1: Physical Light Transport & Removal of Compensating Hacks
- [x] **Step 1a:** Convert voxel materials, emitter colors, and tints into linear **Rec.2020** (`* rec709_to_rec2020`), fix `GI_DEBUG_VARIANCE` luminance weights, remove the fake `GI_BOUNCE_SATURATION` / 4% white diffuse floor hack, and restore physical Lambertian `continuation_albedo = hit.albedo`.
- [x] **Step 1b:** Add hardware `shadowtex1` opaque macro-occlusion to `trace_sun_visibility`, store exact voxel-volume exit positions on misses, and remove the 15-block `receiver_skylight` `sky_access` cutoff on voxel hits (retaining only a subterranean out-of-volume void guard).
- [x] **Step 1c:** Remove the screen-space `contact_bleed.glsl` pass and `COPLANAR_*` settings that double-counted corner bounce, leaked through thin walls, and ran up to 7 extra shadow marches per pixel.
- [x] **Step 1d:** Remove the dead `sky_irradiance` parameter chain from `rtgi_trace.csh` / `path_trace.glsl` / `voxel_dda.glsl` and fix RNG reuse in `PT_GLOSSY_TRANSPORT`.

### Phase 2: Voxelization Accuracy, Priority & Throughput
- [x] **Step 2a:** Move `is_emitter` to bit 31 in `pack_voxel_data` so emitters win `imageAtomicMax` races, add top-face priority so dirt sides/bottoms stop overwriting green grass tops, and fix stale bitfield comments.
- [x] **Step 2b:** Align `voxel_palette.glsl` material cases with `block.properties` (including crimson/warped stems, wood `29u`, copper `27u`, gems/quartz `13u`, and double cut-copper slabs) and allow `111u` generic blocks to reach `at_midBlock` slab shape detection.
- [x] **Step 2c:** Deduplicate per-quad vertex atomic writes (`(gl_VertexID & 3) == 0`), early-out before vertex texture fetches for out-of-bounds/non-voxelized blocks, right-size `voxelDistance` (`256.0` max radius), and remove the no-op `rt_clip_texel` float division and dead clipmap overloads.

### Phase 3: SVGF Temporal & Spatial Reconstruction
- [x] **Step 3a:** Fix double `taau_framebuffer_uv` scaling in `pt_spatial_fallback` and clamp all RTGI/upsample neighbor taps to `active_res - 1`.
- [x] **Step 3b:** Guard 4×4 Catmull-Rom history resampling in `rtgi_temporal.csh` with bilateral depth/normal validation, 2×2 AABB clamping, and synchronized `prev_m1` / `prev_m2`.
- [x] **Step 3c:** Replace dead `sky_weight` channel with saturating primary ray `hit_dist`, pack exact `fp16` `(hit_dist, sample_count)` + `63×63` octahedral normal + `fast_m1` in auxiliary history, and wrap `frameCounter` in `rtgi_trace.csh`.
- [x] **Step 3d:** Overhaul `rtgi_temporal.csh` with 3D tangent-plane disocclusion, subpixel 2×2 bilateral + clamped Catmull-Rom reprojection, bilateral 3×3 raw moment seeding, and dual-history (`fast_m1` vs `main_m1`) dynamic reactivity during motion and rest.
- [x] **Step 3e:** Overhaul `rtgi_filter.csh` into a 4-stage ReBLUR-style world-space tangent-plane rotated Poisson denoiser with hit-distance contact sharpening, self-stabilizing recurrent Pass-1 feedback, and dense `5×5` Pass-4 polish.
- [x] **Step 3f:** Upgrade `sample_rtgi_smooth` in `diffuse_lighting.glsl` with grazing-compensated depth weighting and update reconstruction tests & shader instructions.

### Phase 4: Performance Optimization, Preset Calibration, Base-Photon Integration & Cleanup
- [x] **Step 4p (Viewfinder GPU Profiling & Preset Calibration):** Automated 44-setting GPU pass benchmark on RX 6800 XT (`./PERFORMANCE_BENCHMARK.md`), optimized voxel PT traversal/shadow marches/wave occupancy/ReBLUR passes (`2.4×–3.6×` speedup, up to `75%` less 3D VRAM), fixed `AIR_FOG_COLORED_LIGHT_SHAFTS` in Iris, and tuned `Low`–`Extreme` presets (`0.5x` RTGI on Low–High, `1.0x` on Ultra–Extreme).
- [x] **Step 4a:** Restore Photon's analytical sky + blocklight indirect fallback for forward translucents, distant chunks beyond `RT_CLIPMAP_SIZE / 2` (with smooth 4-block boundary blend), Distant Horizons / Voxy (`rtgi_opaque_depth.glsl` / `combined_depth_tex`), and Nether/End ambient (`NETHER_I`, `END_AMBIENT_I`), reconnecting `SKYLIGHT_I` and `BLOCKLIGHT_I` / `BLOCKLIGHT_R/G/B` via shared `rtgi_fallback_radiance()`.
- [x] **Step 4b:** Apply `fix_hand_depth` / hand receiver classification (`rtgi_hand` via `depthtex2` vs `depthtex1`) across RTGI/AO/D4 passes, and validate AO history via `flip.composite1.colortex6` + `rt_ao_history.glsl`.
- [x] **Step 4c:** Gate `rtgi_state_img` behind `GI_DEBUG == GI_DEBUG_RESET`, merge duplicate `RTGI_INTENSITY` / `RTGI_BRIGHTNESS`, prune dead `GI_DEBUG_PROBE` and `VOXEL_CACHE_MULTIBOUNCE` options (while keeping live `GI_DEBUG_BYPASS` Filter Convergence and the `grazing_diffuse_test.py`-guarded `conserve_diffuse_energy` helper), and align `tools/shadercheck/` + docs.
