# Real-Time Multi-Bounce Cached Volumetric Cloud PT — Handoff (Ready for Stage 4: RDNA2/ACO Optimization)

**Date:** 2026-12-26  
**Branch:** `copy-arena`  
**Commit Chain This Session:**
- `be8f0ad` — *clouds: checkpoint RT-PT v2 baseline and handoff*
- `10ae136` — *clouds: replace legacy RT with multi-bounce cached PT and 3-lobe radiance cache*
- `HEAD` (next commit) — *clouds: deterministic Delta-M + antithetic Bounce-1 split, fractus hole fix, still_samples=128*
- Untracked workspace files (leave untouched): `config.db`, `settings.json`

**Environment / Tools:**
- AMD Radeon RX 6800 XT (Mesa RADV/radeonsi ACO)
- Unified repo-local Python venv: **`./venv/bin/python`** (`moderngl`, `glcontext`, `pypng`, `numpy`, `scipy`, `pillow`, `matplotlib`, `pytest`)
- Extended `tools/cloud_eval/bench.py` flags:
  - `--defines CLOUDS_PT_BOUNCES=2` / `3` on `gpu`, `aco`, `pt_cmp`, `diag_zones`
  - `--pt-cache tools/cloud_eval/cache_pt/bench_51de00526bbb_320x180_s256` on `pt_cmp` and `diag_zones` (reuses baked 256–512 SPP PT references in seconds)

---

## 1. Completed Stages (0, 1, 2, 3)

### Stage 0–2: Clean Multi-Bounce Cached PT Engine + 3-Lobe 3D Radiance Cache (`10ae136`)
- **Legacy RT completely deleted** from `shaders/include/sky/clouds/troposphere.glsl` (`cloud_source_weights`, `local_ms`, `oct2_fwd`, `thin_gate`, `sun_l1` hacks, `CloudIntegral`/`integrate_cloud_step`).
- **Compact noise-free `PROGRAM_DEFERRED0` (`d0_sky_map`) evaluator:** 5–6× faster (`0.28–0.52 ms → 0.06–0.09 ms`, `VGPR=112, MaxWaves=4`).
- **Progressive Wiscombe Delta-M Multi-Bounce PT (`CLOUDS_PT_BOUNCES`):**
  - New slider `CLOUDS_PT_BOUNCES` (`[1 2 3 4 6 8]`) wired across `settings.glsl`, `shaders.properties`, `shaders/lang/en_US.lang`.
  - Profile layout:
    - `low`: `TU=4`, `CLOUDS_PT_BOUNCES=1`
    - `medium`: `TU=3`, `CLOUDS_PT_BOUNCES=2`
    - `high`: `TU=2`, `CLOUDS_PT_BOUNCES=2`
    - `ultra`: `TU=2`, `CLOUDS_PT_BOUNCES=3`
    - `screenshot`: `TU=1`, `CLOUDS_PT_BOUNCES=6` (`still_samples=256`)
  - Exact `atmosphere_scattering(w)` on escaping sky rays + lower-troposphere Rayleigh airlight on ground bounce + 6-tap reduced-extinction `cloud_sun_depth` (eliminated backlit Jensen overshoot).
- **Upgraded 3D World-Space Radiance Cache (`cloud_scatter.csh` + `scatter_clipmap.glsl`):**
  - Real 3-lobe sky transport `(sky_zen, sky_fwd, sky_back)` stored in `128×128×72` (`cloud_light_a/b_img`) + `coarse_sky_h[65536]` in `bufferObject.5 = 1400000` (Fine `96×96×24` @ 10 km, Coarse `64×64×16` @ 40 km).
  - Exact curved-Earth horizon occlusion in `compute_beam_world` + strict **P1 realizability clamp** (`|m.xyz| <= 0.95 * E0`, `|m.w| <= 0.95 * sky_sum`) + symmetric zero-mean L1 coupling (`0.72`).
  - **Fixed square storm seam:** replaced buggy `f_edge <= 0.46` early-return fade with smooth **circular** `Fine → Coarse` (`f_rad ∈ [0.36, 0.47]`) and `Coarse → Fallback` (`c_rad ∈ [0.36, 0.48]`) transitions + upward cloud-base voxel probe. Confirmed gone in live Minecraft.

### Stage 3: Bounce-1 Variance Reduction & Temporal Convergence (Current `HEAD`)
- **Root-cause ablation** proved `primary dither` and `sun_depth jitter` contributed `0.0%` of near-cloud grain; ~100% of near-cloud (`2–5 km`) 1-SPP noise (`CV 25–122%`) came from the `65.4% / 34.6%` Delta-M forward-vs-scatter coin flip + UP/DOWN sky-vs-ground bounce variance + unclamped Bounce-1 Mie fireflies.
- **Deterministic 3-branch Delta-M + Antithetic Bounce-1 Split (`troposphere.glsl`):**
  - `br == 0` (`f_tot ≈ 65.4%`, 7 steps / 3 km): forward continuation along `dir` (continues into explicit `b = 2 .. CLOUDS_PT_BOUNCES - 1` on `ultra`/`screenshot`).
  - `br == 1, 2` (`0.5 * rem ≈ 17.3%` each, 5 steps): antithetic `(+phi, +cos)` and `(phi + 0.5, 1 - cos)` wide `mie_p_dm` pair (cancels sky-vs-ground UP/DOWN noise on frame 1) with soft `phase_b` cap `6.0`.
- **Fixed fractus-edge sky-hole bug:** removed `+180 m` upward bounce-origin teleport on fractus wisps (cache lookup already probes upward) and prevented `br == 0` (`w == dir`) from falsely escaping into clear blue sky when the primary ray hit an opaque background cloud (`transmission < 0.05`).
- **Raised `still_samples` in `d2_clouds_upscaling.fsh`:** `34 → 128` gameplay (`192 → 256` screenshot), keeping instantaneous turn responsiveness untouched.

---

## 2. Verified Baseline Numbers (Current `HEAD`)

### A. Live Minecraft Camera Noise Reduction (`colortex9` & `colortex11`, RX 6800 XT)
- Live reload: `wall = 8.39 ms (119.2 FPS)`, `sc = 0.46 ms`, **`NaN check: Scanned 25 texture(s); no NaN/Inf found`**.
- Converged `colortex11` local 3×3 CV on user's live scene (`10ae136` → current `HEAD`):
  - `2.0–3.6 km`: **`6.5% → 3.1%`** (`p90: 13.8% → 9.1%`, **-52%**)
  - `3.6–5.0 km`: **`5.1% → 1.8%`** (`p90: 12.3% → 9.5%`, **-65%**)
  - `5.0–10.0 km`: **`3.9% → 1.6%`** (`p90: 12.3% → 8.2%`, **-59%**)
- Single-frame raw `colortex9` CV (`3.6–5.0 km`): **`25.2% → 14.6%`** (`-42%`).

### B. PT Parity vs 256–512 SPP Clean Offline PT (`bench.py pt_cmp`, `CLOUDS_PT_BOUNCES=2`, 16 SPP)
Cached PT dir: `tools/cloud_eval/cache_pt/bench_51de00526bbb_320x180_s256`
```
Day10_SunAw_10d : l1=0.129 p50=0.97 miss= 0.7% phan= 7.8% B/R=1.00(0.94) chr=0.025 | SH30=1.04 | FAR p50=1.00 hf= 2.7%( 5.0%)
Day10_Sun_Face  : l1=0.264 p50=1.06 miss=16.3% phan= 1.8% B/R=0.55(0.58) chr=0.023 | SH30=1.17 | FAR p50=1.00 hf=19.8%(21.7%)
Day10_Cumulus   : l1=0.132 p50=1.04 miss= 5.6% phan= 1.9% B/R=1.07(1.06) chr=0.017 | SH30=1.04 | FAR p50=1.00 hf= 2.8%( 4.4%)
Day15_Rain      : l1=0.138 p50=0.90 miss= 0.3% phan= 6.6% B/R=1.02(0.97) chr=0.013 | SH30=1.00 | FAR p50=1.01 hf= 1.1%( 4.6%)
Day16_Storm     : l1=0.200 p50=1.09 miss=14.6% phan= 2.3% B/R=1.03(1.05) chr=0.016 | SH30=1.09 | FAR p50=1.03 hf= 1.4%( 4.8%)
```

### C. RX 6800 XT Wave32 GPU Performance (`bench.py gpu`) & Mesa ACO (`bench.py aco`) — **Stage 4 Targets!**
```
CLOUDS_PT_BOUNCES=2 (high):
  Day10_Cumulus : p0=0.04 p1Sh=0.14 d0=0.08 scW=0.45 | d1_TU2=2.69 d1_TU3=1.39 | GameTU2=2.18m GameTU3=1.47m (242W)
  Day10_Sunset  : p0=0.04 p1Sh=0.24 d0=0.08 scW=0.48 | d1_TU2=2.57 d1_TU3=1.31 | GameTU2=2.24m GameTU3=1.55m (242W)
  Day15_Rain    : p0=0.05 p1Sh=0.16 d0=0.07 scW=0.41 | d1_TU2=2.85 d1_TU3=1.48 | GameTU2=2.25m GameTU3=1.50m (242W)
  Day16_Storm   : p0=0.05 p1Sh=0.30 d0=0.09 scW=0.64 | d1_TU2=4.15 d1_TU3=2.13 | GameTU2=3.36m GameTU3=2.25m (245W)

CLOUDS_PT_BOUNCES=3 (ultra):
  Day10_Cumulus : p0=0.04 p1Sh=0.14 d0=0.07 scW=0.45 | d1_TU2=3.50 d1_TU3=1.75 | GameTU2=2.62m GameTU3=1.66m (238W)
  Day10_Sunset  : p0=0.04 p1Sh=0.24 d0=0.08 scW=0.48 | d1_TU2=3.30 d1_TU3=1.67 | GameTU2=2.64m GameTU3=1.75m (236W)
  Day15_Rain    : p0=0.05 p1Sh=0.16 d0=0.07 scW=0.40 | d1_TU2=3.66 d1_TU3=1.86 | GameTU2=2.69m GameTU3=1.70m (237W)
  Day16_Storm   : p0=0.05 p1Sh=0.30 d0=0.09 scW=0.63 | d1_TU2=5.40 d1_TU3=2.71 | GameTU2=4.04m GameTU3=2.56m (239W)

Mesa ACO (d1_clouds [21]):
  high  (BOUNCES=2): CS W32 VGPR=160 SGPR=108 MaxWaves=3 Scratch=0 Spill=0/0 Code=171012
  ultra (BOUNCES=3): CS W32 VGPR=192 SGPR=108 MaxWaves=2 Scratch=0 Spill=0/0 Code=220152  <-- HUGE STAGE 4 WIN!
```

### D. Static Validation Status
- `matrix_compute.py`: **1395/1395 pass**, `matrix.py`: **1014/1014 pass**, `image_budget.py`: OK, `bench.py audit`: `max_drift=0, max_cache_drift=0.0, clip=0.00%, NaN=0`.
- Note pre-existing repo lint items outside our edits: `CLOUDS_CIRRUS_LIGHTING_STEPS` unused in `properties_lint.py` (from `01847a4`) and `I14` in `stage_contracts_test.py`.

---

## 3. Next Session Roadmap

### Stage 4 (Next Session): RDNA2 / Mesa ACO Lossless Optimization & Profile Polish
Follow `.agents/skills/gpu-shader-profiling/SKILL.md` strictly (100% lossless, verified via HDR A/B diff + `pt_cmp` + `aco` + `gpu`):
1. **Eliminate duplicate `cloud_pt_close_cache` + `cloud_sun_depth` inlining on `ultra` (`CLOUDS_PT_BOUNCES >= 3`):**
   - Currently `ultra` compiles to **`VGPR=192, MaxWaves=2, Code=220 KB`** vs `high` `VGPR=160, MaxWaves=3, Code=171 KB`, causing `d1_TU2` to jump from `2.69 → 3.50 ms` (`+0.81 ms`!) and Storm to `5.40 ms`.
   - Unify the Bounce-1 `br` loop and `b >= 2` bounce loop (or defer all cache closures to a single shared loop/call site after bouncing) so ACO compiles `cloud_pt_close_cache` and `cloud_sun_depth` **once**!
   - Target: **`VGPR <= 128, MaxWaves = 4`** on `high` AND **`VGPR <= 128–144, MaxWaves = 3–4`** on `ultra`, bringing `ultra` `GameTU2` under `~2.1–2.3 ms` (`Storm <= 3.0 ms`) with **0% visual regression**!
2. **Optimize `br = 0..2` bounce loop & `cloud_sun_depth` losslessly:**
   - Profile via `bench.py ablate` where the `+0.7 ms` from the 3-branch Bounce-1 split actually goes (`sample_cloud_sun_density_cached` steps vs `cloud_sun_depth` × 3 vs `cloud_pt_close_cache` × 3 vs `atmosphere_scattering` on sky escape).
   - Check if `br = 1, 2` (which only carry `17.3%` energy each!) can share 1 cheap cache lookup or use `4` steps / `4`-tap `cloud_sun_depth` with identical HDR A/B metrics (`p50_rel < 1.5%`, `pt_cmp` unchanged).
   - Check `cloud_scatter.csh` (`0.45–0.64 ms`, `VGPR=64, MaxWaves=8`): verify whether coarse/fine scatter can be trimmed losslessly too.
3. **Full Sign-Off across all profiles (`low`–`screenshot`, `TAAU`, `DH`/`VOXY`):**
   - Run `pt_cmp` (2-bounce + 3-bounce + `--with-upper`), `ab_git` vs current `HEAD`, `gpu`, `aco`, `audit`, `check.py` / `run_checks.sh`, and live `bench.py live --reload --nan`.

### Stage 5 (Draft — Separate `/grill-me` After Clouds Sign-Off): Unified Volumetric Fog
- Replace/unify analytic overworld air fog, bright beige lower-horizon border fog wall (Factor 3), and harsh cave-opening fog cutoffs (`shaders/include/fog/overworld/`, `c0_vl.fsh`, `d4_deferred_shading.fsh`) with a physically grounded unified volumetric fog pipeline (e.g., froxel/raymarched VL integrated with cloud shadows, cave skylight visibility, and aerial perspective).

---

## 4. Quick-Start Commands for Stage 4

```bash
export SHADER_ROOT="$PWD/shaders" NO_INJECT="shadowtex0" GLSLANG="$(which glslangValidator)"
PY="./venv/bin/python"
CACHE="tools/cloud_eval/cache_pt/bench_51de00526bbb_320x180_s256"

# Mesa ACO occupancy + Wave32 GPU ms (high & ultra)
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py aco --defines CLOUDS_PT_BOUNCES=2 | grep -E "===|\[20\]|\[21\]"
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py aco --defines CLOUDS_PT_BOUNCES=3 | grep -E "===|\[20\]|\[21\]"
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py gpu --scenes Day10_Cumulus,Day10_Sunset,Day15_Rain,Day16_Storm --defines CLOUDS_PT_BOUNCES=2
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py gpu --scenes Day10_Cumulus,Day10_Sunset,Day15_Rain,Day16_Storm --defines CLOUDS_PT_BOUNCES=3

# Fast PT parity check (reuses cached 256-512 SPP PT) + Live MC reload/NaN check
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py pt_cmp --scenes Day10_SunAw_10d,Day10_Sun_Face,Day10_Cumulus,Day15_Rain,Day16_Storm --pt-spp 256 --rt-spp 16 --pt-cache "$CACHE" --defines CLOUDS_PT_BOUNCES=2
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py pt_cmp --scenes Day10_SunAw_10d,Day10_Sun_Face,Day10_Cumulus,Day15_Rain,Day16_Storm --pt-spp 256 --rt-spp 16 --pt-cache "$CACHE" --defines CLOUDS_PT_BOUNCES=3
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py live --reload --nan
```
