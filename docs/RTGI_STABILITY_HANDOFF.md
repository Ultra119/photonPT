# RTGI Stability, ReSTIR GI & OpenGL/Vulkan Handoff

**Date:** 2026-12-28  
**Branch:** `copy-arena` (base commit `888192f`, uncommitted working changes listed below)  
**Test Rig:** AMD Radeon RX 6800 XT (RADV NAVI21, Mesa 26.3.2), Minecraft `26.4.1`, Iris `1.12.5+mc26.4.1`, Sodium `0.9.4+mc26.4`, Viewfinder `2.3.0+26.4.1` (`http://127.0.0.1:7150/mcp` — SSBO/texture dumps require **Vulkan** backend).

---

## 1. Completed & Verified in This Session

### A. Mesa OpenGL Compile Fix (`PACKED_TOK`) + Offline Mesa Checker
- **Fixed:** [path_trace.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L124-L133) renamed parameter `uint packed` → `uint packed_cell` in `pt_unpack_emitter_cell()` (`packed` is `PACKED_TOK` in Mesa OpenGL's GLSL lexer, though `glslang`/`shaderc` accepted it on Vulkan). Verified in-game on OpenGL.
- **Added:** [mesa_check.py](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/mesa_check.py) — compiles all **480** wrappers across `world0`, `world-1`, `world1` (`.vsh`/`.fsh`/`.gsh`/`.csh`, including `dh_*`, `clrwl_*`, `composite2` with `DOF`) via real Mesa `glCompileShader`. **Result:** `480 checked, 0 failed`.

### B. Root-Cause Fixes for Sunset ReSTIR GI Blobs (Verified Live on Vulkan + User Confirmed Direct-Angle Improvement)
Two proven bugs were found directly via `SSBO0` (`bufferObject.0`) + `colortex4` dumps on a sunset desert scene:
1. **`colortex4` (`d0_sky_map.fsh`) 170× Klein-Nishina sun aureole singularity leaking into diffuse GI:**
   - `colortex4` keeps `lum = 170.19` (`rgb = [213.75, 167.50, 68.56]`, `191×` median sky `0.89`) in 2 texels for specular reflections.
   - `voxel_environment()` sampled `colortex4` MIP 0 for diffuse PT on both primary `k=2` (`env`) and bounce-1 `k=1` (`surf`, hitting `clamp_bounce_radiance = 10.8`). ReSTIR GI latched onto that `pdf = 43.1` texel, cloned it across neighbors, blew up `rtgi_accum` from `0.43` → **`8.036` (`20×` flash)**, and triggered `rtgi_temporal` resets.
   - **Fixed in** [path_trace.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/path_trace.glsl#L106-L130): soft-compresses diffuse `voxel_environment()` sky samples above `3.0 * dome_y` (from `sky_sh_up` at `(191, 2)`), leaving `colortex4` untouched for specular/water.
2. **Horizon sky-ray `m0 = 1.0` (`7×`) weight explosion in ReSTIR GI temporal reuse:**
   - `restir_gi_temporal_eligible()` rejected `kind == restir_gi_kind_env` when `cos < 0.08`, forcing `p1_of_0 = 0 → m0 = 1.0` on every horizon sky ray (`cos = 0.05`, `W = 73.4`, `W*pdf = 4.07`) across the `64×64` STBN tile period, contaminating `w_sum` (and even normal `rad=0.28` winners with `W = 47`) for 6+ frames.
   - **Fixed in** [rtgi_restir_gi.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rtgi_restir_gi.glsl#L247-L254): distant sky directions have zero parallax under sub-pixel jitter, so `k == env` uses `cos > 1e-4`.
- **Measured impact on live sunset desert (`1920×1006`, frozen ticks):**
  - `SSBO0` peak `W * pdf`: **`20.57` → `3.13`** (`6.6×` drop); worst desert `acc_lum` spike `8.036 / 4.958 / 4.094` → `~1.15`.
  - `SINGLE_FILTERED |grad_x|`: `0.00465` → **`0.00390`** (`-16%` spatial noise).
  - `flt_rstd p50/p95/p99`: near `0.31/1.10/2.30%` → `0.24/0.88/2.00%`; mid `0.58/2.94/7.95%` → `0.45/2.59/7.80%`; far `1.71/9.61/20.03%` → `1.50/8.83/18.11%` (`max rr` `365%` → `169%`).
  - `deferred1_a`: `160 VGPR / 6W / 0 Scratch`; `deferred1_e`: `128 VGPR / 8W / 0 Scratch`; `find_nan_source`: `0 NaN/Inf`.

### C. Supporting RTGI Improvements Already Applied & Tested
- **TAAU floor `RTGI >= 0.25×` display resolution (0 extra VRAM):** [rtgi_surface.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rtgi_surface.glsl#L17-L33) (`rtgi_gi_active_size`), [rtgi_filter.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L110-L136), [gi_debug.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/debug/gi_debug.glsl#L158-L270).
- **Multi-ray `age_cap` fix + stratified STBN + per-ray `valid_rays`:**
  - [rtgi_temporal.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_temporal.csh#L552-L557): `age_cap = max(RTGI_SPP_CAP / RTGI_RAY_COUNT, min(RTGI_SPP_CAP, 64.0))` — previously `4` rays truncated history to `16` frames (`3.6×` noisier & `6.3×` larger `se` in `rtgi_filter`, flattening 4-ray PT!). With fix: `4r` `rstd p50/p99` dropped `1.81/6.12%` → **`0.50/1.73%`**.
  - [stbn.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/utility/stbn.glsl#L30-L46): antithetic `+0.5` for `2` rays, `2×2` quadrant stratification for `4` rays.
  - [rtgi_trace.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_trace.csh#L262-L360): per-ray `valid_rays` when `RTGI_RAY_COUNT > 1`.
- **Grazing origin exit-face snap (partial mitigation):** [voxel_dda.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/voxel_dda.glsl#L1264-L1308) (`rtgi_receiver_origin` snaps up to `0.35` blocks out of solid voxel when neighbor along face normal is air/emitter).
- **Contract suites all passing:** `rtgi_restir_test.py`, `pt_state_test.py`, `stbn_test.py`, `rtgi_filter_test.py`, `gi_debug_test.py`, `mesa_check.py`, `check.py` (GL + `--vulkan`).

---

## 2. Proven Dead-Ends (DO NOT REPEAT!)

1. **DO NOT disable `feedback_gi` in `rtgi_restir_spatial.csh` (naive Decoupled ReSTIR GI with `c=16`):**
   - Tested and **reverted**. Without spatial feedback, per-pixel reservoirs locked onto noisy `c=16` samples (`SINGLE_ACCUM |grad_x| +26%`, `SINGLE_FILTERED |grad_x| +39%`), producing severe **JPEG-like blocky à-trous artifacts** in-game.
2. **DO NOT drop `RTGI_RESTIR_GI` on `ultra` in favor of raw `4r 3b` without matching edge-stopping & contrast:**
   - User tested `4r 3b` without `RTGI_RESTIR_GI` and immediately saw it as **flatter & desaturated** vs stock `Ultra`.
   - Proven by `contrast_ab`: stock `Ultra` (`ReSTIR GI`) produces `se_p50 = 0.00064` (vs `0.00401` on `4r 3b` stock / `0.00241` on `SPP=255, PHI=4`) → `rtgi_filter.csh` keeps `6×` tighter edge-stopping, preserving 3D local shading and rich color saturation (`sat = 0.375` vs `0.352`).
3. **DO NOT replace `ReSTIR GI` with World-Space 4×4 Path Guiding lightly:**
   - Stress-tested: suffers `2×2×2` parallax error in corners/doorways (or 60–250 frame cold start at `1×1×1` at 20–40m), `+32` VGPR risk in `deferred1_a`, close-wall atomic contention, and `22°` coarse bins vs pinpoint windows.

---

## 3. Remaining Bugs to Solve in Next Session (User's Latest Visual Feedback)

User's exact report right after the `colortex4` Mie + `env temporal_eligible` fixes:
1. **Direct/perpendicular viewing angle (FIXED / mostly clean):**
   - Big floating sunlit blobs are **gone** under direct viewing angles. Only very faint, soft block-luminance drift at far distances.
2. **REMAINING BUG A — Oblique / grazing viewing angles ("Под косым углом происходит такой же ужас как и было под прямым до изменений, всё ездит и плавно моргает"):**
   - Under oblique/grazing angles at distance (~20m+), **the same sliding & smoothly pulsing blobs still happen!**
   - Also earlier on pure PT (`!WC`, `!DI`, `!ReSTIR_GI`): vertical sand side faces at ~170–180° relative to camera during flight violently flickered bright ↔ darker-than-shadow smoothed blobs (stabilizing below ~170°).
   - **Important note from user:** You must observe from **distance (~20–50m)** at an oblique angle — moving close makes it disappear!
3. **REMAINING BUG B — Small horizontal speckles/dots in shadow against sky ("есть небольшие точки горизонтально в тени над небом"):**
   - Likely silhouette/horizon edge pixels where TAA jitter swaps sky/terrain or vertical/top faces (`ages` oscillating `64 ↔ 4` as seen in `diagnose_live` at `(614,262)`, `(813,217)`, `(896,131)`), OR residual `k=1` `W=300+` (`m0 = 1.0`) samples in `SSBO0`.

---

## 4. Concrete Next-Session Investigation Plan (Start Here!)

Use the existing reusable tools already in the repo:
- [tools/rtgi_diag.py](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/tools/rtgi_diag.py): `status`, `inspect`, `ssbo`, `temporal`, `energy_ab`, `contrast_ab`, `diagnose_live`, `inspect_spikes`.
- [tools/vulkan/vk_rtgi_bench.py](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/tools/vulkan/vk_rtgi_bench.py): full 10-case Vulkan timing + ACO + stability sweep.
- [tools/shadercheck/mesa_check.py](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/tools/shadercheck/mesa_check.py): full 480-wrapper Mesa OpenGL check.

### Priority 1: Root-Cause Oblique/Grazing Angle Sliding & Pulsing Blobs (at 20–50m)
1. **Reproduce cleanly at 20–50m oblique angle** (looking across a sunlit desert/sand slope at ~75–88° grazing angle from normal, ticks frozen AND slowly translating camera via `set_scene` or live pose).
2. **Isolate by stage (cheapest first)** — dump `rtgi_guide_even/odd`, `rtgi_accum`, `rtgi_stats_even`, `rtgi_state_img` (under `GI_DEBUG_RESET` to see exact reset reason: `geometry` vs `adaptive` vs `invalid`!), `rtgi_filtered`, and `SSBO0` specifically filtered to **grazing pixels (`abs(dot(view_normal, normalize(view_pos))) < 0.25`) at `depth = 15..60m`**:
   - **Hypothesis 1 (`rtgi_restir_spatial.csh` `max_chord` & `search_radius` on oblique surfaces!):**
     - Look at [rtgi_restir_spatial.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_restir_spatial.csh#L379):
       `float max_chord = min(2.0, 0.25 + 3.0 * footprint / grazing);`
       `float search_radius = min(max_search_radius, max(2.5, 0.35 / max(footprint, 1e-4)));`
     - **CRITICAL:** `search_radius` is computed from **isotropic `footprint`** (NOT foreshortened `footprint / grazing`!!)!
     - At `20m` under an **oblique angle (`grazing = 0.15`)**:
       - `0.35 / footprint` = `7` texels, which along the oblique foreshortened axis spans **`7 * footprint / grazing = 0.35 / 0.15 = 2.33` BLOCKS** (and up to `max_chord = 2.0` blocks per hop × 6 feedback frames = **12 BLOCKS of sliding/cloning** along the oblique surface!!)!
     - **AND** in [rtgi_filter.csh](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/program/rtgi/rtgi_filter.csh#L152-L176):
       `step_px = clamp(int(round(max_world_step / footprint)), 1, base_step)` ALSO ignores `grazing`! So along the foreshortened axis, `step_px` stretches by `1 / grazing` (`5×–10×` wider in world blocks → **giant sliding/pulsing oblique blobs**)!
   - **Hypothesis 2 (`rtgi_temporal.csh` `gather_history` / `rtgi_geometry_weight` under oblique angles + TAA jitter):**
     - Check `rtgi_state_img` (`GI_DEBUG_RESET`) on oblique 20–50m pixels: are oblique pixels constantly resetting (`age` bouncing `64 → 4` via `rtgi_reset_geometry` or `rtgi_reset_adaptive`)?
     - Look at [rtgi_surface.glsl](file:///home/ultra119/Desktop/minecraft/mods_src/shaders/photon/shaders/include/lighting/rt/rtgi_surface.glsl#L183): `tolerance = clamp(0.02 + 0.05 * footprint + 0.012 * length(delta), 0.02, 0.10)`. At oblique angles, 24-bit depth/oct-normal error across a `2.0`-block foreshortened chord can reject history every few frames, leaving `age = 1..5` (raw noisy rays smeared into pulsing blobs).
   - **Hypothesis 3 (remaining `k=1` `W=300+` `m0 = 1.0` spikes in `SSBO0`):**
     - In `inspect_spikes`, `454` pixels still had `W*pdf > 2.0` (`W` up to `379.78` on `k=1` surface hits where `d < 0.25` or `cos < 0.08` triggered `m0 = 1.0` in `rtgi_restir_gi_temporal.csh`). Verify whether oblique surfaces hit `cos < 0.08` or `W*pdf` amplification more frequently.

### Priority 2: Fix Horizontal Dots in Shadow Against Sky
- Inspect the exact pixels in shadow near the sky/horizon edge (`rtgi_guide`, `rtgi_accum`, `rtgi_filtered`, `diffuse_lighting.glsl` `sample_rtgi_diffuse`) to see whether the horizontal dots come from:
  1. `rtgi_filter.csh` / `sample_rtgi_diffuse` failing bilateral upsample on 1-pixel horizon silhouette edges and falling back to unoccluded sky SH (`rtgi_fallback_radiance`), OR
  2. TAA jitter alternating sky vs shadowed terrain in `rtgi_trace.csh` / `rtgi_temporal.csh` (where `rtgi_accum` keeps `age = 0` or `missing_center` gets filled by neighbor sky-lit pixels).

### Priority 3: Final Verification & Cleanup
- Once oblique blobs & horizon shadow dots are fixed and visually verified by the user, run full `bash tools/shadercheck/run_checks.sh` + `./venv/bin/python tools/shadercheck/mesa_check.py` (480/480) + `find_nan_source` + live Vulkan/OpenGL smoke check.
