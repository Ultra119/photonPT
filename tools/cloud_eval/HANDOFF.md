# Real-Time Multi-Bounce Cached Volumetric Cloud PT — Handoff (Stages 0–4 Complete)

**Date:** 2026-12-26  
**Branch:** `copy-arena`  
**Commit Chain:**
- `be8f0ad` — *clouds: checkpoint RT-PT v2 baseline and handoff*
- `10ae136` — *clouds: replace legacy RT with multi-bounce cached PT and 3-lobe radiance cache*
- `714724f` — *clouds: deterministic Delta-M + antithetic Bounce-1 split, fractus fix, and handoff*
- `HEAD` (Stage 4 commit) — *clouds: RDNA2/ACO MaxWaves=4 optimization, hoisted scatter/shadows, high=3 bounces*
- Untracked workspace files (leave untouched): `config.db`, `settings.json`

**Environment / Tools:**
- AMD Radeon RX 6800 XT (Mesa RADV/radeonsi ACO)
- Unified repo-local Python venv: **`./venv/bin/python`** (`moderngl`, `glcontext`, `pypng`, `numpy`, `scipy`, `pillow`, `matplotlib`, `pytest`)
- Extended `tools/cloud_eval/bench.py` flags:
  - `--defines CLOUDS_PT_BOUNCES=2` / `3` on `gpu`, `aco`, `pt_cmp`, `diag_zones`
  - `--pt-cache tools/cloud_eval/cache_pt/bench_51de00526bbb_320x180_s256` on `pt_cmp` and `diag_zones` (reuses baked 256–512 SPP PT references in seconds)

---

## 1. Completed Stages (0, 1, 2, 3, 4)

### Stage 0–2: Clean Multi-Bounce Cached PT Engine + 3-Lobe 3D Radiance Cache (`10ae136`)
- **Legacy RT completely deleted** from `shaders/include/sky/clouds/troposphere.glsl`.
- **Compact noise-free `PROGRAM_DEFERRED0` (`d0_sky_map`) evaluator:** 5–6× faster (`0.28–0.52 ms → 0.06–0.08 ms`, `VGPR=112, MaxWaves=4`).
- **Progressive Wiscombe Delta-M Multi-Bounce PT (`CLOUDS_PT_BOUNCES`):**
  - Slider `CLOUDS_PT_BOUNCES` (`[1 2 3 4 6 8]`) wired across `settings.glsl`, `shaders.properties`, `shaders/lang/en_US.lang`.
  - Updated profile layout (Stage 4 upgraded `high` and default `settings.glsl` from `2 → 3` bounces while still running faster than pre-Stage-4 `high`!):
    - `low`: `TU=4`, `CLOUDS_PT_BOUNCES=1`
    - `medium`: `TU=3`, `CLOUDS_PT_BOUNCES=2`
    - `high`: `TU=2`, **`CLOUDS_PT_BOUNCES=3`** *(upgraded in Stage 4)*
    - `ultra`: `TU=2`, `CLOUDS_PT_BOUNCES=3`
    - `screenshot`: `TU=1`, `CLOUDS_PT_BOUNCES=6` (`still_samples=256`)
- **Upgraded 3D World-Space Radiance Cache (`cloud_scatter.csh` + `scatter_clipmap.glsl`):**
  - Real 3-lobe sky transport `(sky_zen, sky_fwd, sky_back)` in `128×128×72` (`cloud_light_a/b_img`) + `coarse_sky_h[65536]` in `bufferObject.5 = 1400000` (Fine `96×96×24` @ 10 km, Coarse `64×64×16` @ 40 km).
  - Exact curved-Earth horizon occlusion + P1 realizability clamp + smooth circular cascade transitions (`Fine → Coarse → Fallback`).

### Stage 3: Bounce-1 Variance Reduction & Temporal Convergence (`714724f`)
- **Deterministic 3-branch Delta-M + Antithetic Bounce-1 Split (`troposphere.glsl`):**
  - `seg == 0` (`f_tot ≈ 65.4%`, 7 steps / 3 km): forward continuation along `dir` (continues into explicit `b = 2 .. CLOUDS_PT_BOUNCES - 1` on `high`/`ultra`/`screenshot`).
  - `seg == 1, 2` (`0.5 * rem ≈ 17.3%` each, 5 steps): antithetic `(+phi, +cos)` and `(phi + 0.5, 1 - cos)` wide `mie_p_dm` pair with soft `phase_b` cap `6.0`.
- **Fixed fractus-edge sky-hole bug** and raised `still_samples` in `d2_clouds_upscaling.fsh` (`34 → 128` gameplay, `256` screenshot).

### Stage 4: RDNA2 / Mesa ACO Lossless Optimization & `high = 3` Bounces (Current `HEAD`)
Root-cause feature ablation (`2400 MHz` locked) proved Bounce-1 (`br=0..2`) consumed **43–57%** of `d1_clouds`, `BOUNCES=3` collapsed occupancy to `MaxWaves=2` (`VGPR=192, Code=220 KB`), and `cloud_scatter.csh` / `cloud_shadows.glsl` were running unhoisted `clouds_storm_cell` & `sample_cloud_spatial_shape` inside 14–28 step ray loops. Cheap visual features (`tricubic`, `fractus`, `P2.5d`, `cirrus`, `sky LUT escape`, `ground 9-tap`) cost `< 0.09 ms` each and were preserved 100% intact.

- **Unified single-instance bounce kernel (`troposphere.glsl`, `density.glsl`, `d1_clouds.csh`):**
  - Unified `br = 0..2` and `b = 2..N-1` into one runtime-bounded segment loop (`total_segs`) and Bounce-0 `sun_tau0a/b` into a 1–2 loop.
  - Moved `cloud_pt_close_cache` **outside** the bounce loop (1 weighted-centroid cache fetch/pixel instead of 3–4×, zero VGPR overlap with bounce marching).
  - Added compile-time macro density `sample_cloud_macro_density_cached` (`detail_mode = 0`, 1-tap LUT) and single-call-site `cloud_sun_depth_macro` (with band-limited 5.2–20 km low-sun tail, eliminating duplicate `hzd_cb_envelope` + `colortex6` inlining).
  - Trimmed live ranges across the bounce loop (reconstructed `b1_orig` from `b1_dist`, eliminated `cur_pos`/`cur_dir`/`rng` on `BOUNCES=3`, replaced live `vec3 ground_base` with scalar `ground_vis`, packed `texel` into `uint` in `d1_clouds.csh`).
  - **Real Iris `/world0/deferred2_c.csh` Mesa ACO:** all gameplay tiers (`low`, `medium`, `high`, `ultra`) compile to **`VGPR=128, MaxWaves=4, Scratch=0`** (`Code ~155 KB`; offline harness `136 KB`, down from `171 / 220 KB` and `MaxWaves 3 / 2`).
- **Hoisted ray loops in `cloud_scatter.csh` and `cloud_shadows.glsl`:**
  - Added `sample_cloud_zone_hft_world`, `sample_cloud_density_profile_world_cached`, and `sample_cloud_density_profile_pair_cached` in `density.glsl`; hoisted 52 km zone + 124 km sparse Cb cache once per voxel in Pass 0 & Pass 9 (`cloud_scatter.csh`) and once per shadow ray in `cloud_shadows.glsl` (`p1Sh` Storm `0.30 → 0.17 ms`, **-43%**).
  - Tuned `compute_beam_world` step counts to voxel resolution and tightened warm coarse amortization (`4 → 2` full 16-ray iterations/frame on steady warm frames; cold-start/weather jumps still run all 8, `0.00%` steady-state diff).

---

## 2. Verified Stage 4 Results (Current `HEAD`, RX 6800 XT)

### A. Live Minecraft Performance (`bench.py live --reload --nan`, `high` profile)
- **Before Stage 4 (`714724f`, `high = 2` bounces):** `wall = 8.39 ms (119.2 FPS)`, `sc = 0.46 ms`.
- **After Stage 4 (`high = 2` bounces):** **`wall = 6.60 ms (151.5 FPS, ±0.04)`**, `sc = 0.38 ms`, `deferred2_c = 2.75 ms`, **`NaN check: Scanned 25 texture(s); no NaN/Inf found`**.
- **After Stage 4 (`high = 3` bounces, shipped):** **`wall = 6.89 ms (145.2 FPS, ±0.04)`**, `sc = 0.38 ms`, `deferred2_c = 2.99 ms`, **`NaN check: Scanned 25 texture(s); no NaN/Inf found`**.

### B. Offline Wave32 GPU (`bench.py gpu`, `960×540` TU2 / `640×360` TU3) & Mesa ACO
```
Before -> After (GameTU2 / d1_TU2):
  CLOUDS_PT_BOUNCES=2 (medium):
    Day10_Cumulus : d1_TU2 2.69 -> 2.16 ms (-20%) | GameTU2 2.18 -> 1.84 ms (-16%) | scW 0.45 -> 0.42 ms
    Day10_Sunset  : d1_TU2 2.57 -> 2.07 ms (-19%) | GameTU2 2.24 -> 1.89 ms (-16%) | scW 0.48 -> 0.41 ms
    Day15_Rain    : d1_TU2 2.85 -> 2.32 ms (-19%) | GameTU2 2.25 -> 1.91 ms (-15%) | scW 0.41 -> 0.37 ms
    Day16_Storm   : d1_TU2 4.15 -> 3.49 ms (-16%) | GameTU2 3.36 -> 2.73 ms (-19%) | p1Sh 0.30 -> 0.17 ms, scW 0.64 -> 0.51 ms

  CLOUDS_PT_BOUNCES=3 (high & ultra):
    Day10_Cumulus : d1_TU2 3.50 -> 2.36 ms (-33%) | GameTU2 2.62 -> 1.94 ms (-26%)
    Day10_Sunset  : d1_TU2 3.30 -> 2.25 ms (-32%) | GameTU2 2.64 -> 1.97 ms (-25%)
    Day15_Rain    : d1_TU2 3.66 -> 2.49 ms (-32%) | GameTU2 2.69 -> 1.98 ms (-26%)
    Day16_Storm   : d1_TU2 5.40 -> 3.82 ms (-29%) | GameTU2 4.04 -> 2.92 ms (-28%)

Mesa ACO (real /world0/deferred2_c.csh):
  low   (B=1): CS W32 VGPR=128 SGPR=108 MaxWaves=4 Scratch=0 Code=128560
  high  (B=2): CS W32 VGPR=128 SGPR=108 MaxWaves=4 Scratch=0 Code=155140 (was VGPR=160, MaxWaves=3)
  ultra (B=3): CS W32 VGPR=128 SGPR=108 MaxWaves=4 Scratch=0 Code=155720 (was VGPR=192, MaxWaves=2)
  shot  (B=6): CS W32 VGPR=144 SGPR=108 MaxWaves=3 Scratch=0 Code=155148
```

### C. Visual Parity & Validation (Zero Quality Loss)
- **Linear HDR A/B vs `714724f`** (6 scenes, `640×360`, 8 SPP): `med_ratio = 0.9987–1.0020`, `dark<0.72 <= 0.15%`, `NaN = 0`.
- **256-SPP Clean PT Parity (`bench.py pt_cmp`, `CLOUDS_PT_BOUNCES=3`, 16 SPP):**
  Cached PT dir: `tools/cloud_eval/cache_pt/bench_51de00526bbb_320x180_s256`
  ```
  Day10_SunAw_10d : l1=0.127 p50=0.95 miss= 0.3% phan= 8.3% B/R=1.02(0.94) chr=0.026 | SH30=1.01 | FAR p50=1.00 hf= 3.2%( 5.0%)
  Day10_Sun_Face  : l1=0.266 p50=1.06 miss=16.0% phan= 1.2% B/R=0.55(0.58) chr=0.023 | SH30=1.13 | FAR p50=1.00 hf=21.0%(21.7%)
  Day10_Cumulus   : l1=0.130 p50=1.00 miss= 3.6% phan= 2.7% B/R=1.10(1.06) chr=0.018 | SH30=1.00 | FAR p50=0.99 hf= 3.4%( 4.4%)
  Day15_Rain      : l1=0.130 p50=0.91 miss= 0.3% phan= 6.4% B/R=1.02(0.97) chr=0.013 | SH30=0.91 | FAR p50=0.99 hf= 1.9%( 4.6%)
  Day16_Storm     : l1=0.206 p50=0.99 miss= 8.5% phan= 9.4% B/R=1.10(1.05) chr=0.016 | SH30=1.00 | FAR p50=1.00 hf= 2.0%( 4.8%)
  ```
- **Static & 3D Audits:** `Suite.verify(): max_drift=0, max_cache_drift=0.0`; `3D audit: clip=0.00%, NaN=0`; `image_budget.py`: OK (15/16 max); `check.py` clean across `BOUNCES=1/2/3/6`, `TAAU`, `DISTANT_HORIZONS`, `VOXY`, `deferred.fsh`, `prepare1.fsh`, `prepare1_a/j.csh`.

---

## 3. Next Sessions

- **Next Session (Ground PT & Full-Pipeline RDNA2/ACO Optimization):** see [`docs/FULL_PIPELINE_OPT_PLAN.md`](../../docs/FULL_PIPELINE_OPT_PLAN.md).
- **Future Stage 5 (Separate `/grill-me`):** Unified Volumetric Fog (`shaders/include/fog/overworld/`, `c0_vl.fsh`, `d4_deferred_shading.fsh`) integrated with cloud shadows, cave skylight visibility, and aerial perspective.

---

## 4. Quick-Start Cloud Regression Commands

```bash
export SHADER_ROOT="$PWD/shaders" NO_INJECT="shadowtex0" GLSLANG="$(which glslangValidator)"
PY="./venv/bin/python"
CACHE="tools/cloud_eval/cache_pt/bench_51de00526bbb_320x180_s256"

PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py gpu --scenes Day10_Cumulus,Day10_Sunset,Day15_Rain,Day16_Storm --defines CLOUDS_PT_BOUNCES=3
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py pt_cmp --scenes Day10_SunAw_10d,Day10_Sun_Face,Day10_Cumulus,Day15_Rain,Day16_Storm --pt-spp 256 --rt-spp 16 --pt-cache "$CACHE" --defines CLOUDS_PT_BOUNCES=3
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py live --reload --nan
```
