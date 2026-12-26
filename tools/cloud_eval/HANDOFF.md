# Cloud Optical Depth, PT Variance Reduction & RT Lighting Calibration — Handoff

**Date:** 2026-12-26  
**Branch:** `copy-arena`  
**HEAD Commit:** `27fa520` (*Calibrate volumetric cloud optical depth, scattering, and curved-Earth lighting*) — clean working tree (only this `HANDOFF.md` is untracked)  
**Previous Commit:** `12a3bc5` (*Rework cloud weather and storm rendering*)  
**GPU / Environment:** AMD Radeon RX 6800 XT (Mesa RADV/radeonsi ACO), offline Python venv `$HOME/.cache/photon-offline/bin/python`

---

## 1. What Was Completed & Committed in `27fa520`

1. **Unbiased & Low-Variance Offline Volumetric PT (`tools/offline/clouds_pt.comp`):**
   - Full rewrite: Woodcock Delta Tracking + Ratio Tracking NEE over solar/lunar disc, consistent 3D density across primary/shadow/bounce rays, two-segment curved-Earth shell traversal, curved-Earth environment + circular `colortex8` shadow mask + ground AP + aurora.
   - **3-stage progressive similarity** for fast, clean reference bakes (exact White Furnace `1.0000` conservation, `< 1.5–4%` parity vs single-stage `g_red = 0.92`):
     - `bounce == 0`: exact unclamped Mie (`g_eff = 0.8903`)
     - `bounce == 1`: exact Delta-M1 (`g_red = 0.92`, sharp 2nd-order aureole)
     - `bounce == 2`: exact Delta-M2 (`g_red2 = 0.72`)
     - `bounce >= 3`: exact diffusive similarity (`g_red3 = 0.30`) + gentler Ratio Tracking RR (`Tr < 0.01`, `p_rr = 0.50`).
   - Noise dropped sharply (`Day16_Storm` `hf_diff` `24.4% → 9.5%` at 512 SPP; `SunAw`/`Cumulus` `4.6–5.1%` at 384 SPP).
2. **Physical Optical Depth Across All 16 Tropospheric Profiles (`density.glsl`, `profiles.glsl`):**
   - Preserved convex UCLA-LES LWC curve `d * (0.38 + 0.62 * d) * mix(0.28, 0.95, smoothstep(0.0, 0.68, h))` (keeps 100% of 3D Nubis³ crevice/billow contrast and translucent silhouettes; concave `d/(d+0.12)` was tested and rejected for flattening internal relief and bloating opaque edges).
   - Scaled `body.y` per profile to Earth/LES optical depths + precipitating large-drop dilution `cb_atten = mix(1.0, 0.35, cb_dom_w)` inside 5 km Cb towers so background cumulus around `Day27`/`Day28` are realistic without over-densifying Cb/Storm cores.
   - Added Nyquist far-LOD Worley roll-off in `hzd_coarse_eval` (`A.a / A.b / A.g / base` rolled off toward exact measured `cloud_detail.dat` means `0.695 / 0.618` over `16–82 km`; `100%` bit-identical `<= 16 km`), passing real `cam_dist` (previously clobbered to `2000.0` at `>= 28 km`).
3. **RT Transport, Clipmap & Curved-Earth Terminator (`scatter_clipmap.glsl`, `cloud_scatter.csh`, `troposphere.glsl`, `atmosphere.glsl`, `d2_clouds_upscaling.fsh`):**
   - Reverted `12a3bc5`'s distant smoothing hacks (`d2_clouds_upscaling.fsh` `far_cloud`/`dist_blur`, and `troposphere.glsl` 4-tap `macro_tau` / `sun_tau_eff` / `wall_lit` / flattened horizon fallback).
   - Tightened 2-cascade clipmap to **`10 km` fine (`104.2 m` cell) / `40 km` coarse (`625 m` cell)** + depth-aware fine step `base_step = max(CLOUD_FINE_CELL, depth_m * 0.045)` in `cloud_scatter.csh` (`SCATTER_G = 0.60`, open-air exit fix, non-negative L1 clamp).
   - Added 3-order local scattering in `troposphere.glsl`: Order-1 Mie + Order-2 forward backlit aureole (`oct2_fwd`, `HG(0.76)`) + density-gated front-lit sub-surface reflection (`local_ms`) + thin-edge `thin_gate` on fallback `multi_fb` + lowered `sun_l1` (`1.484 → 1.15`).
   - Added curved-Earth local solar elevation `mu_local` in `cloud_sun_depth` + curved-Earth twilight sky/ground terminator `curve_sky_scale = clamp(exp(14.0 * (hit_mu - light.y) * twilight_w), 0.32, 1.65)` over `±100 km`.
4. **Offline Tools (`tools/cloud_eval/scenes.py`, `tools/offline/clouds.py`):**
   - Fixed `fly_at_base` camera Y for `CLOUDS_SCALE = 1.0` (`1795.91 - 40.0`).
   - Updated `Suite.render()` warm scatter passes (`2 → 6`) to match live MC steady-state diffusion convergence on thick `Day16_Storm`.

---

## 2. Verified Baseline Outputs (Commit `27fa520` — Do Not Re-Run Unless Needed)

### A. 3D `tau_col` Audit Across All 16 Profiles (`clip% = 0.00%` everywhere)
```
Profile              |  Occ% |   p10   p25   p50   p75   p90    p99 | clip%
----------------------------------------------------------------------------------
Day10 Cumulus        |  24.2 |   0.6   1.6   4.4  11.2  25.7   73.5 |  0.00
Day12 Scattered      |  26.0 |   0.6   1.9   7.5  22.0  44.6   91.0 |  0.00
Day13 Towering       |  27.9 |   0.7   2.2   7.2  19.3  40.1   93.6 |  0.00
Day14 Stratocumulus  |  46.9 |   0.6   1.7   4.2   8.6  13.6   26.6 |  0.00
Day15 Overcast/Rain  | 100.0 |  11.5  15.6  20.8  26.8  32.5   43.0 |  0.00
Day16 Storm          | 100.0 |  11.7  23.7  60.0  77.3  88.9  109.7 |  0.00
Day17 Streets        |  28.7 |   0.6   2.1   6.1  17.4  39.0   70.5 |  0.00
Day18 Undulatus      |  42.7 |   0.6   1.6   4.2   8.8  14.9   26.6 |  0.00
Day20 MultiZone      |   9.8 |   0.5   1.3   3.3   9.7  25.6   74.0 |  0.00
Day24 Fractocumulus  |  19.0 |   0.2   0.3   0.8   2.0   3.5    8.1 |  0.00
Day25 Stratus        | 100.0 |   9.8  13.2  17.4  21.8  26.5   34.7 |  0.00
Day26 Asperitas      |  94.3 |   1.6   4.2   9.9  16.7  22.1   29.7 |  0.00
Day27 IsolatedCb     |  23.0 |   0.7   1.8   5.8  21.8  72.4  151.8 |  0.00
Day28 Cumulonimbus   |  15.2 |   0.7   1.6   4.8  13.5  40.6  107.4 |  0.00
Day29 Showers        |  64.2 |   0.9   2.3   6.3  14.3  32.1   86.4 |  0.00
Day30 Supercell      |  88.6 |   2.4   7.4  16.1  42.6  61.2  117.5 |  0.00
```

### B. Clean Stage-3 PT Reference (`384–512 SPP`) vs `27fa520` RT v4
Cached on disk (if `/tmp` still alive): `/tmp/clean_pt_5scenes.npz`  
Visual comparison PNG: `/home/ultra119/.gemini/antigravity/brain/0f35f093-e7a3-42bd-87b7-3e66e1371812/scratch/v4_clean_pt_vs_rt.png`  
Rows in `v4_clean_pt_vs_rt.png` (cols: `CLEAN PT | RT v4`):
1. `Day10_SunAw_10d` (`time=251600, yaw=-90, pitch=-14`)
2. `Day10_Sun_Face` (`time=252250, yaw=90, pitch=-14`)
3. `Day10_Cumulus` (`time=244800, yaw=115, pitch=-14`)
4. `Day15_Rain` (`time=364800, yaw=100, pitch=-24`)
5. `Day16_Storm` (`time=388800, yaw=90, pitch=-14`)

```
=== CLEAN PT REFERENCE (Stage-3 g=0.30, 320x180) ===
  Day10_SunAw_10d  (384SPP in 44.6s): meanY=1.343 p10/50/90=[0.91 1.35 1.73] | hf_diff=4.6%
  Day10_Sun_Face   (384SPP in 51.4s): meanY=2.279 p10/50/90=[0.68 1.35 3.42] | hf_diff=8.3%
  Day10_Cumulus    (384SPP in 40.2s): meanY=1.879 p10/50/90=[1.32 1.85 2.46] | hf_diff=5.1%
  Day15_Rain       (384SPP in 20.5s): meanY=1.677 p10/50/90=[0.58 1.82 2.54] | hf_diff=6.3%
  Day16_Storm      (512SPP in 72.9s): meanY=1.162 p10/50/90=[0.38 1.11 2.07] | hf_diff=9.5%

=== RT v4 (27fa520, steady 6 warm passes) vs CLEAN PT (op > 0.70) ===
  Day10_SunAw_10d : l1=0.205 p50=0.97 missSh(>1.35)= 6.2% phanSh(<0.72)= 3.5% | thin l1=0.101 p50=1.00 >1.35=2.9%
  Day10_Sun_Face  : l1=0.334 p50=1.00 missSh(>1.35)=13.7% phanSh(<0.72)=13.8% | thin l1=0.161 p50=1.00 >1.35=4.6%
  Day10_Cumulus   : l1=0.261 p50=1.00 missSh(>1.35)= 8.1% phanSh(<0.72)= 9.8% | thin l1=0.164 p50=1.06 >1.35=8.5%
  Day15_Rain      : l1=0.170 p50=1.00 missSh(>1.35)= 1.0% phanSh(<0.72)= 3.1%
  Day16_Storm     : l1=0.299 p50=0.94 missSh(>1.35)= 6.7% phanSh(<0.72)=15.5%

=== CURVED-EARTH SUNSET TERMINATOR (Solar vs Anti-Solar) ===
  Term_1.1d_SunSide   : PT Y p50/p90=0.417/0.842 | RT Y p50/p90=0.356/0.599
  Term_1.1d_AntiSun   : PT Y p50/p90=0.183/0.246 | RT Y p50/p90=0.183/0.243
  Term_-0.2d_SunSide  : PT Y p50/p90=0.161/0.256 | RT Y p50/p90=0.130/0.197
  Term_-0.2d_AntiSun  : PT Y p50/p90=0.087/0.114 | RT Y p50/p90=0.080/0.100
```

### C. Static Checks & Wave32 GPU Performance (RX 6800 XT)
- `check.py`: `prepare1_a.csh`, `prepare1_m.csh`, `deferred.fsh`, `deferred1.fsh`, `deferred2.fsh`, `deferred2_b.csh`, `deferred2_c.csh` — all **`rc=0`**.
- `bench.py gpu` (Wave32, `217–250W`):
```
Scene            |   p0 | p1Sh |   d0 |  scW | d1_TU2 | d1_TU3 | GameTU2 | GameTU3 | TDP
--------------------------------------------------------------------------------------------------
Day10_Cumulus    | 0.03 | 0.19 | 0.27 | 0.43 |   2.74 |   1.46 |   2.43m |   1.73m | 217W
Day10_Sunset     | 0.03 | 0.32 | 0.28 | 0.48 |   2.64 |   1.47 |   2.56m |   1.92m | 218W
Day10_Sunset_Aw  | 0.03 | 0.31 | 0.26 | 0.46 |   2.45 |   1.34 |   2.41m |   1.80m | 220W
Day15_Rain       | 0.04 | 0.21 | 0.26 | 0.40 |   2.57 |   1.39 |   2.33m |   1.68m | 225W
Day16_Storm      | 0.05 | 0.28 | 0.43 | 0.62 |   4.59 |   2.40 |   3.90m |   2.69m | 250W
```
*(~15% faster than pre-session `2.80–4.41 / 2.01–3.10 ms` baseline.)*

### D. Reference Channel Stats of `shaders/image/cloud_detail.dat` (`colortex7`, `128^3`, un-mipped)
```
colortex7.R: mean=0.5030 std=0.1041 p10/50/90=[0.369 0.506 0.635]
colortex7.G: mean=0.6956 std=0.1050 p10/50/90=[0.553 0.706 0.824]
colortex7.B: mean=0.6932 std=0.1042 p10/50/90=[0.553 0.706 0.820]
colortex7.A: mean=0.6946 std=0.1013 p10/50/90=[0.557 0.706 0.820]
low_fbm    : mean=0.6949 std=0.0717
base       : mean=0.6182 std=0.0822
```

---

## 3. NEXT SESSION MISSION: 4 Specific Visual Issues Reported by User on `v4_clean_pt_vs_rt.png` & Live MC

The user reviewed `v4_clean_pt_vs_rt.png` and live Minecraft and identified **4 concrete RT lighting bugs** to fix next:

### Issue 1 (Row 3 `Day10_Cumulus`): RT shadows are **too BLUE and too DARK** compared to PT
- **User quote:** *"на третьем превью видно что в рт затенение синее и темнее чем в пт."*
- **Why (inspect first in `troposphere.glsl`):**
  1. Look at `troposphere.glsl` lines 250–255 (`sky_l1 = (dir.y >= 0.0) ? 2.80 : 0.25`) + lines 305–315 (`w_zen = mix(0.56, 0.92, confined)`):
     - High `sky_l1 = 2.80` pushes `sky = incident.y` toward `1.0`, which **starves `ground_acc = max0(cloud_albedo * (1 - T) - sky_total)`** of warm neutral terrain bounce (`cloud_ground_albedo = vec3(0.19, 0.20, 0.17)` illuminated by direct daytime sun!).
     - Simultaneously, `w_zen = mix(0.56, 0.92, confined)` routes `56–92%` of that huge `sky_total` into **`cloud_sky_zenith`** (deep dark saturated blue sky, `Y ≈ 0.19`, strong `B/R` ratio!), instead of bright neutral/warm horizon sky (`cloud_sky_fwd`/`cloud_sky_back`, `Y ≈ 1.3–1.6`) + ground bounce!
  2. Also check **multi-scattered sunlight vs sky ratio** in `Day10_Cumulus` shadowed undersides: in PT, daytime cumulus shadows receive warm neutral multi-scattered sunlight + neutral-warm ground bounce + bright horizon sky; in RT, `multi` (`0.90 * inc.x`) is slightly low in deep shadowed bases while `w_zen * cloud_sky_zenith` dominates, making them **both darker AND noticeably bluer**!
  3. **Measure first:** split RT vs PT **RGB / chromaticity (`R/G/B` ratio, `chrE`, `dE`)** on `Day10_Cumulus` (separately for `Fine < 5 km`, `Coarse 5–20 km`, and `Horizon > 20 km`), plus log `(direct, multi, sky_zen, sky_fwd, sky_back, ground)` RGB contributions vs PT!

### Issue 2 (Row 3 `Day10_Cumulus`): **Distant clouds turn DARK BLUE**
- **User quote:** *"дальние облака превращаются в темносиние на третьем."*
- **Why (direct smoking gun in `troposphere.glsl`!):**
  - Look at `Horiz (> 32 km)` on `Day10_Cumulus` from our zone probe: `PT Y = 1.85` vs `RT Y = 1.64`, **`inc.x = 0.34`** (vs `0.74–0.91` inside the light volume — **2.5× LOWER sunlit multiple scattering beyond `20 km`!!**).
  - Look at `cloud_horizon_incident_fallback` (`troposphere.glsl#L83-L100`):
    - Because `CLOUD_COARSE_EXTENT` was tightened to `40 km` (`±20 km`), everything beyond `20 km` now uses `cloud_horizon_incident_fallback`!
    - Inside `cloud_horizon_incident_fallback`:
      - `sky_fb = mix(0.72, 0.95, pow(h_eff, 0.58))` is HUGE (`0.72–0.95`), AND `confined = max(overcast, (1 - exp(-0.28 * sun_tau)) * 0.65)` pushes `w_zen` up to `0.80–0.92`, flooding distant clouds with **dark blue `cloud_sky_zenith`** (`sky_zen` is `~8×` darker & much bluer than horizon sky!) while `ground_acc` collapses to `~0.05`!
      - Meanwhile `multi_fb` collapsed to **`0.34`** because our new `3.2×` higher `body.y` made `sun_tau` 3.2× larger, so `low_ord = exp(-0.65 * tau_sim)` and `high_ord = 0.55 * exp(-0.22 * tau_sim) + ...` decayed too fast, AND `thin_gate` further cut `fb_raw.x` on soft distant cloud edges!
    - Result: beyond `20 km`, warm white sunlight (`multi_fb`) drops by `2.5×` while dark blue `w_zen * cloud_sky_zenith` takes over → **dark blue distant clouds!**

### Issue 3 (Row 2 `Day10_Sun_Face`): Backlit shadows are **slightly TOO BRIGHT**
- **User quote:** *"На втором же скрине наоборот немного светлее тени."*
- **Numeric confirmation:** `Day10_Sun_Face` still has `missSh(>1.35) = 13.7%` (dark backlit cloud interiors too bright).
- **Why (inspect first):**
  - On backlit clouds (`cos_vl > 0.3`), check which component is lifting shadowed cores (`sun_tau = 4..15`):
    1. `sky_l1 = 2.80` + `w_fwd = (1 - w_zen) * f_fwd` where `f_fwd = mix(0.18, 0.95, view_solar_side)` = **`0.95`** (facing the setting sun, even an occluded dark backlit core gets bright orange `cloud_sky_fwd` + `sky_l1 = 2.80`!).
    2. `sun_l1 = 1.15` (coarse `625 m` voxels still leak forward solar flux into shadowed cores).
    3. `oct2_fwd = 0.85 * oct2_ph * exp(-0.50 * sun_tau) * (1 - exp(-1.25 * sun_tau))` (check if `exp(-0.50 * sun_tau)` still leaks at `sun_tau = 4..8` inside backlit cores).

### Issue 4 (Distant Clouds — CRITICAL!): **"Месиво" (messy/noisy lighting) on distant clouds — NOT shape, it's LIGHTING! Was definitely better BEFORE.**
- **User quote:** *"мессиво на дальних всё так же есть. И это не из-за формы облака а то как свет работает. Раньше было определенно лучше."*
- **CRITICAL INSIGHT:** Remember we reverted `12a3bc5`'s distant lighting (`macro_tau` / `sun_tau_eff`) AND we multiplied `body.y` by `3.2×`!
  - Check what happens to **LIGHTING** on distant clouds (`> 20 km`) right now in `troposphere.glsl`:
    1. Beyond `20 km` (`CLOUD_COARSE_EXTENT = 40 km` → `±20 km`), `lv_w == 0` — there is **NO light volume**, so ALL lighting (`direct`, `local_ms`, `oct2_fwd`, `sun_open`, AND `cloud_horizon_incident_fallback`) is driven by **4-tap `cloud_sun_depth` (`coarse_sun = true`, `count = 4` over `5.2 km`: `ds = 380, 730, 1400, 2690 m`)**!
    2. With `3.2×` higher `body.y`, each `1–2.7 km` 3D Worley step produces huge pixel-to-pixel / step-to-step **`sun_tau` aliasing** (`0.2` vs `18.0` on adjacent distant pixels!).
    3. Even with Nyquist far-LOD on `colortex7` (`density.glsl`), `A.r` still has `1.3 km` cells and `cloud_sun_depth` only takes **4 coarse steps**, AND `local_ms` (`exp(-0.62 * sun_tau)`) + `direct` (`exp(-sun_tau)`) + `cloud_horizon_incident_fallback` (`exp(-0.65 * tau_sim)`) turn that 4-tap `sun_tau` aliasing into **high-contrast noisy lighting porridge ("месиво")** on tiny distant clouds!
    4. **Why was it better BEFORE (in `12a3bc5` / `HEAD` before `27fa520`)?**
       - Before `27fa520`:
         - `body.y = 1.0` (`3.2×` gentler `sun_tau` variance on 4 taps!),
         - `CLOUD_COARSE_EXTENT = 48 km` (`±24 km` smooth coarse light volume reached further), AND
         - `12a3bc5` had smooth analytic `macro_tau` (`sample_cloud_sun_macro_2d`) for distant `> 24 km` multiple scattering (which only looked "flat" on **mid-range** clouds when combined with our rejected concave `d/(d+0.12)` LWC curve AND `18 km` upscaler blur — NOT on truly far `> 30 km` horizon clouds!).
       - **Clean diagnosis & fix path for next session:**
         1. Render a quick A/B of **distant clouds (`> 25 km`, e.g., `Day10_Cumulus`, `Day10_Sunset_Hz`, `Day10_SunAw_10d`)**: compare `27fa520` RT vs `12a3bc5` RT vs **clean PT (`384 SPP`)** so we see numerically (spatial variance / `hf_diff` on `dist > 25 km`!) why PT distant clouds are clean while `27fa520` RT distant clouds are messy.
         2. Fix distant **lighting** cleanly (not blurring silhouettes!): e.g. for `cam_dist > 24–30 km` (`lv_w == 0`), drive `cloud_horizon_incident_fallback` from smooth analytic/macro `sun_tau` (zero 4-tap 3D Worley aliasing!) and damp harsh 4-tap `direct`/`local_ms` high-frequency noise strictly on distant horizon clouds (`> 25–35 km`), while keeping `0–25 km` clouds 100% crisp 3D!

---

## 4. Recommended Next-Session Workflow

1. **Triage RGB/chroma + distant lighting variance against clean PT first (fast — reuse/bake 384 SPP PT cache):**
   - Measure **linear RGB (`R, G, B`, `B/R`, `dE`, `chrE`)** and **distant (`> 25 km`) spatial `hf_diff` noise** of `27fa520` RT vs clean PT on `Day10_Cumulus`, `Day10_Sun_Face`, `Day10_SunAw_10d`, `Day10_Sunset_Hz`, `Day15_Rain`, `Day16_Storm`.
   - Split `Day10_Cumulus` into `Fine (<5 km)`, `Coarse (5–20 km)`, and `Horiz (>20 km)` with full RGB breakdown of `(direct, multi, sky_zen, sky_fwd, sky_back, ground)`.
2. **Fix all 4 RT lighting issues structurally in `troposphere.glsl` (and `atmosphere.glsl` / `cloud_scatter.csh` if needed):**
   - **Fix blue/dark shadows & dark-blue distant clouds (`Day10_Cumulus`):** rebalance `w_zen`, `sky_l1`, `sky_fb`, `multi_fb`, and `ground_acc` so daytime shadows & distant clouds receive true PT warm-neutral sunlit/ground bounce instead of dark saturated zenith blue.
   - **Fix slightly bright backlit shadows (`Day10_Sun_Face`):** tighten `oct2_fwd` decay / `sun_l1` / `f_fwd` inside occluded backlit cores so shadowed cores match PT darkness without losing the backlit silver lining.
   - **Fix distant-cloud lighting "месиво" (`> 25–30 km`):** eliminate 4-tap 3D Worley lighting aliasing on distant clouds (smooth macro `sun_tau` for distant fallback + check `cloud_sun_depth` distant sampling) while keeping `0–25 km` foreground/mid clouds 100% sculpted and sharp.
3. **Full verification:**
   - Render clean `384–512 SPP` PT vs new RT comparison sheets (including `Day10_Cumulus`, `Day10_Sun_Face`, `Day10_SunAw_10d`, `Day10_Sunset_Hz`, `Day15_Rain`, `Day16_Storm`) for user sign-off.
   - Run `eval.py` across all 8 `EVAL_SCENES` (`fly_at_base` is already fixed!), `check.py`, `bench.py gpu`, and live Viewfinder (`bench.py live --reload --nan`).
4. **Deferred to separate follow-up after clouds are signed off:**
   - Factor 3 from earlier handoff: bright beige lower-horizon air/border fog wall in-game (`shaders/include/fog/overworld/`, `d4_deferred_shading.fsh`).

---

## 5. Quick-Start Commands

```bash
export SHADER_ROOT="$PWD/shaders"
export NO_INJECT="shadowtex0"
export GLSLANG="$(which glslangValidator)"
PY="$HOME/.cache/photon-offline/bin/python"

# Compile-check touched cloud wrappers (run sequentially!)
for pair in "/world0/prepare1_a.csh comp" "/world0/prepare1_m.csh comp" "/world0/deferred.fsh frag" "/world0/deferred1.fsh frag" "/world0/deferred2.fsh frag" "/world0/deferred2_b.csh comp" "/world0/deferred2_c.csh comp"; do
    set -- $pair
    python3 tools/shadercheck/check.py "$1" "$2" || exit 1
done

# Wave32 GPU benchmark & live Viewfinder check
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py gpu --scenes Day10_Cumulus,Day10_Sunset,Day10_Sunset_Aw,Day15_Rain,Day16_Storm
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py live --reload --nan

# Full 8-scene PT/RT eval (uses cached Stage-3 PT in tools/cloud_eval/cache_pt/)
PHOTON_GPU=1 "$PY" tools/cloud_eval/eval.py --tag v4_baseline --size 320 180 --pt-spp 256
```
