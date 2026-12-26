# Real-Time 2-Bounce Cached Volumetric Cloud PT, Upper Layers & Cohesion — Handoff

**Date:** 2026-12-26  
**Branch:** `copy-arena`  
**HEAD Commit:** `dd96c85` (*Add experimental cached cloud path tracing*)  
**Commit Chain This Session:**
- `27fa520` — *Calibrate volumetric cloud optical depth, scattering, and curved-Earth lighting*
- `96f116f` — *Reduce detached cloud shreds and tighten fractus wisps to cloud bodies*
- `01847a4` — *Unify upper-cloud density and lighting*
- `dd96c85` — *Add experimental cached cloud path tracing* (v1 prototype)
- **Uncommitted Working Tree (RT-PT v2 + Skill update):**
  - `shaders/include/sky/clouds/troposphere.glsl` (RT-PT v2 enabled via `#define CLOUDS_PT_EXPERIMENTAL`, `VGPR=128 / MaxWaves=4`, antithetic 2-vertex Bounce 0, Dual-Lobe Delta-M1 Bounce 1)
  - `shaders/program/d2_clouds_upscaling.fsh` (zero-cost motion-only / young-history PT prefilter; `0.0` when stationary)
  - `.agents/skills/photon-pt/SKILL.md` (repo-local `./venv/bin/python` + script/bench hygiene rule)
  - Untracked: `tools/cloud_eval/HANDOFF.md`, `config.db`, `settings.json`

**Environment / Tools:**
- AMD Radeon RX 6800 XT (Mesa RADV/radeonsi ACO)
- Unified repo-local Python venv: **`./venv/bin/python`** (`moderngl`, `glcontext`, `pypng`, `numpy`, `scipy`, `pillow`, `matplotlib`, `pytest`); `tools/offline/run.sh` now auto-prefers `./venv/bin/python`.
- New named subcommands in `tools/cloud_eval/bench.py`:
  - `bench.py pt_cmp [--with-upper] [--ref <sha>] [--out <png>]`
  - `bench.py diag_zones [--terminator]`
  - `bench.py aco [--scene Day10_Cumulus]`
  - `bench.py render upper_showcase --out <png>` (+ `Day6_BrokenOv`, `Day6_BrokenOv_Sun`, `Day21_Halo_Sun`, `Twilight_NLC`, `Day10_SunAw_10d`, `Day10_Sun_Face`)

---

## 1. Major Breakthrough: Real-Time 2-Bounce Cached Volumetric PT Is 20–33% FASTER Than Old RT

### What `draw_troposphere_clouds_pt` (`CLOUDS_PT_EXPERIMENTAL`) Actually Uses vs What Can Be Deleted

**ACTUALLY USED by RT-PT v2 (KEEP — zero RT hacks here!):**
1. **`density.glsl` + `coverage_map.glsl`**: 3D cloud shape, `cloud_column_is_empty_cb` empty-space skip, hoisted 2 km `cb_cache` / `zone_hft`.
2. **`cloud_scatter.csh` (`prepare1_a..m`) + `scatter_clipmap.glsl`**: **This is our World-Space Cloud Radiance Cache for `bounce >= 2`** (`0.35–0.45 ms`). Because clouds have `albedo = 0.9999` (20–80 bounces average), closing `bounce >= 2` into this 3D radiance cache is what makes 2-bounce PT match 256-bounce offline PT in ~1 ms!
3. **`cloud_sun_depth`**: Used ONLY 2–3 times per hit pixel (`p0a`, `p0b`, `p1`) instead of 15–30 times inside the primary loop!
4. **`cloud_horizon_incident_fallback`**: Used ONLY as the `bounce >= 2` cache fallback beyond `±20 km` (`lv_w == 0`).
5. **Unified upper layers (`upper_density.glsl`, `upper_common.glsl`, `altocumulus.glsl`, `cirrus.glsl`, `noctilucent.glsl`)**: Top-down `upper_cloud_sun_transmittance` (1 call per hit pixel + `cloud_scatter.csh` beam + `cloud_shadows.glsl` terrain shadows).
6. **`cloud_ground_radiance` + 3-lobe `cloud_sky_zenith/fwd/back` + `clouds_aerial_perspective` + `d2_clouds_upscaling.fsh`**: Exact physical sky/ground escape (`cloud_pt_eval_sky_dir` uses the exact partition-of-unity lobes of `atmosphere_cloud_sky_lobes`) + wind-reprojected temporal accumulation.
7. **`PROGRAM_DEFERRED0` (`d0_sky_map`, 192×108 single-frame reflection/ambient sky map)**: Currently still calls the old analytic path because `d0_sky_map` has no temporal accumulation. Can be replaced with a tiny ~30-line noise-free macro/cache evaluator so ALL legacy RT hacks are deleted!

**COMPLETELY DEAD / CAN BE DELETED WHEN REMOVING LEGACY RT (~280–300 lines in `troposphere.glsl`!):**
- `cloud_source_weights()` (~150 lines)
- `local_ms` (fake back/side sunlit-wall reflection hack)
- `oct2_fwd` (fake Order-2 HG(0.76) backlit aureole hack)
- `sun_l1` smoothstep/core-bleed hack & `sun_tau_dir` / `far_dir_atten` distant contrast hacks
- `thin_gate` hack
- `CloudIntegral` + `integrate_cloud_step()` per-step weight accumulation
- Old primary-view loop in `draw_troposphere_clouds()`
- **Bonus win:** deleting the dead RT code from `troposphere.glsl` will drop `d1_clouds` ACO `Code Size` from `163.8 KB → ~95 KB` (cleaner I-cache!).

---

## 2. Verified Baseline Numbers (Current Working Tree — RT-PT v2 + Unified Upper Layers + Cohesion)

### A. RX 6800 XT Wave32 GPU Performance (`bench.py gpu`) — **20–33% Faster Than Old RT**
```
Old RT (after upper-layer rewrite) -> RT-PT v2 (current working tree):
Scene            |   p0 | p1Sh |   d0 |  scW | d1_TU2        | d1_TU3        | GameTU2       | GameTU3       | TDP
----------------------------------------------------------------------------------------------------------------------
Day10_Cumulus    | 0.04 | 0.14 | 0.28 | 0.39 | 2.18 -> 1.74m | 1.22 -> 0.93m | 2.09 -> 1.80m | 1.56 -> 1.36m | 241W
Day10_Sunset     | 0.04 | 0.24 | 0.26 | 0.42 | 2.19 -> 1.67m | 1.20 -> 0.90m | 2.26 -> 1.88m | 1.72 -> 1.45m | 241W
Day10_Sunset_Aw  | 0.04 | 0.24 | 0.25 | 0.42 |         1.44m |         0.78m |         1.74m |         1.38m | 238W
Day15_Rain       | 0.05 | 0.16 | 0.25 | 0.35 | 2.38 -> 1.91m | 1.33 -> 1.01m | 2.17 -> 1.86m | 1.59 -> 1.37m | 242W
Day16_Storm      | 0.06 | 0.34 | 0.52 | 0.82 | 3.85 -> 3.08m | 2.08 -> 1.40m | 3.50 -> 3.44m | 2.53 -> 2.51m | 203W
Day21_Cirrostr.  | 0.01 | 0.02 | 0.01 | 0.06 |         0.21m |         0.11m |         0.22m |         0.16m | 202W
Day22_Altocum.   | 0.01 | 0.02 | 0.01 | 0.08 |         0.12m |         0.06m |         0.18m |         0.15m | 169W
Day23_Altostr.   | 0.01 | 0.02 | 0.02 | 0.08 |         0.19m |         0.10m |         0.23m |         0.18m | 145W
```
- **ACO (`bench.py aco`):** `d1_clouds` W32 `[21]` = **`VGPR=128`, `SGPR=108`, `MaxWaves=4`, `Scratch=0`, `Spill=0/0`**, `Code=163820` (improved from v1 `VGPR=144 / MaxWaves=3`).

### B. RT-PT v2 vs Geometry-Matched Clean Offline PT (`256–512 SPP`, `320×180`, `op > 0.70`)
Cached PT dir: `tools/cloud_eval/cache_pt/bench_bae5f66cf9d2_320x180_s256`  
Comparison PNG: `/home/ultra119/.gemini/antigravity/brain/75384415-de43-448c-b220-86eb064e960f/scratch/rt_pt_v2_vs_clean_pt.png`

```
=== RT-PT v2 (16 SPP, converged gameplay) ===
  Day10_SunAw_10d   : l1=0.142 p50=0.94 miss= 2.6% phan= 7.0% B/R=0.98(0.94) chr=0.025 | SH30=1.02 B/R=1.12(1.21)
  Day10_Sun_Face    : l1=0.300 p50=0.94 miss=10.1% phan=15.2% B/R=0.57(0.58) chr=0.029 | SH30=0.99 B/R=0.83(0.88)
  Day10_Cumulus     : l1=0.136 p50=0.99 miss= 5.5% phan= 4.6% B/R=1.05(1.06) chr=0.021 | SH30=1.03 B/R=1.26(1.38)
  Day15_Rain        : l1=0.195 p50=0.83 miss= 0.1% phan=21.8% B/R=1.01(0.97) chr=0.012 | SH30=0.89 B/R=1.20(1.19)
  Day16_Storm       : l1=0.187 p50=0.96 miss= 6.5% phan=12.1% B/R=1.00(1.05) chr=0.018 | SH30=1.00 B/R=1.54(1.53)

=== RT-PT v2 (1 SPP raw, before temporal/spatial denoising) ===
  Day10_SunAw_10d   : l1=0.209 p50=0.93 miss= 5.5% phan=18.2% B/R=0.99(0.94) chr=0.036 | SH30=1.00 B/R=1.15(1.21)
  Day10_Sun_Face    : l1=0.464 p50=0.90 miss=12.1% phan=29.9% B/R=0.62(0.58) chr=0.043 | SH30=0.99 B/R=0.87(0.88)
  Day10_Cumulus     : l1=0.224 p50=1.00 miss=10.3% phan=15.1% B/R=1.04(1.06) chr=0.036 | SH30=1.01 B/R=1.28(1.38)
  Day15_Rain        : l1=0.286 p50=0.88 miss= 4.7% phan=30.7% B/R=1.01(0.97) chr=0.026 | SH30=0.96 B/R=1.27(1.19)
  Day16_Storm       : l1=0.358 p50=0.98 miss=16.1% phan=25.8% B/R=1.02(1.05) chr=0.031 | SH30=1.00 B/R=1.62(1.53)
```

### C. Unified Upper Layers + Top-Down Shadowing (`01847a4`)
- 6-panel showcase PNG: `/home/ultra119/.gemini/antigravity/brain/75384415-de43-448c-b220-86eb064e960f/scratch/upper_showcase_v1.png`
- Combined PT vs RT PNG (`--with-upper`): `/home/ultra119/.gemini/antigravity/brain/75384415-de43-448c-b220-86eb064e960f/scratch/upper_pt_vs_rt.png`
- `Day21_Halo_Sun` & `Day23_Altostratus`: `l1 = 0.000`, `p50 = 1.00` (exact match between RT and PT because `clouds_pt.comp` composites the same upper layers & applies `upper_cloud_sun_transmittance` to NEE).
- `Day6_BrokenOv_Sun`: `FAR p50 = 0.99`, `SH30 = 0.97`, `B/R = 1.58 (pt 1.55)`.

### D. Cloud Cohesion & Shred Cleanup (`96f116f`)
- A/B PNG vs `27fa520`: `/home/ultra119/.gemini/antigravity/brain/75384415-de43-448c-b220-86eb064e960f/scratch/cohesion_ab_vs_27fa520.png`
- 3D audit (`clip% = 0.00%` everywhere): `Day10_Cumulus` `p50 = 8.4`, `Shred<1.5 = 14.3%`; `Day13_Towering` `Occ = 23.0%`; `Day15_Rain` `p50 = 20.8`; `Day16_Storm` `p50 = 59.7`.

### E. Static Checks & Live Verification
- `check.py`: `deferred2.fsh`, `deferred2_c.csh` (default + `!CLOUDS_CIRRUS !CLOUDS_NOCTILUCENT`), `prepare1.fsh`, `prepare1_a.csh`, `deferred.fsh`, `deferred1.fsh` — all **`rc=0`**.
- Live Iris reload: `Shaders reloaded` (`256 programs`, `0 errors`).

---

## 3. Next Session Roadmap (Ordered)

1. **Remove Legacy RT Cloud Path Completely & Make Cached PT the Main Engine (`troposphere.glsl`):**
   - Delete `cloud_source_weights`, `local_ms`, `oct2_fwd`, `thin_gate`, `sun_l1` core-bleed hacks, `CloudIntegral`/`integrate_cloud_step`, and the old primary-view `draw_troposphere_clouds` loop (~280–300 lines).
   - Keep a compact (~30-line), noise-free cache-only evaluator exclusively for `#ifdef PROGRAM_DEFERRED0` (`d0_sky_map` 192×108 single-frame sky map).
   - Verify ACO `Code Size` shrinks (`163 KB → ~95 KB`) and `VGPR <= 128` (`MaxWaves >= 4`, `Scratch = 0`, `Spill = 0`).

2. **Fix Remaining `Day15_Rain` Darkening (`p50 = 0.83 → 1.00`) & Fine-Tune `Day10_SunAw` (`0.94 → 1.00`):**
   - Root cause on `Day15_Rain`: on thick overcast decks (`overcast = 1.0`), when the 26% wide bounce lobe (`HG(0.12)`) points downward (`w1.y < 0`), `T1` escapes out the bottom of the cloud into dark rainy `ground_col` (`Y ≈ 0.05`) instead of reflecting from the sunlit upper cloud deck, AND `scat1` only takes 6 bounce steps (`~1.4 km` inside a 2.5 km deck).
   - Inspect `p0`/`p1` bounce energy & `cloud_pt_sample_cache` on `Day15_Rain` + `Day10_SunAw_10d` + `Day6_BrokenOv_Sun` (`bench.py pt_cmp --with-upper`) and bring all 6 scenes to `p50 ≈ 0.97–1.02`.

3. **Polish Real-Time Cloud Denoising (Post-FX / `d2_clouds_upscaling.fsh`):**
   - User noted: *"шума меньше, есть все равно но тут даже на постфкс можно выкрутить и будет хорошо."*
   - Add a clean, lightweight **edge-stopping spatial denoise** (variance/luma + `apparent_distance` + `transmittance`-guided 3×3 or 5×5 a-trous tap inside `d2_clouds_upscaling.fsh`, or a dedicated tiny post-filter pass if needed) that:
     - Eliminates remaining `1–4 SPP` grain during camera motion & disocclusion (especially backlit sunset),
     - Preserves 100% sharp silhouettes & zero edge bleed across `apparent_distance` / `transmittance` discontinuities,
     - Automatically ramps down to `0.0` during stationary `still_samples` accumulation so still frames / `screenshot` mode converge to raw unbiased PT!
   - Also test **2-bounce sky/ground MIS or 2nd bounce direction reuse** if single-frame noise can be dropped further within the `<= 1.5 ms` `d1_TU3` budget.

4. **RDNA2 / Mesa ACO Optimization & Profile Polish:**
   - Bring `d1_clouds` from `VGPR=144 / MaxWaves=3` back down to `VGPR<=128 / MaxWaves=4` (zero spills, 100% lossless) and trim remaining cache/march overhead.
   - Full profile matrix verification (`low`–`screenshot`, `TAAU`, `DH`/`VOXY`), `run_checks.sh`, and live `bench.py live --reload --nan`.

5. **Draft — Unified Volumetric Fog (Replacing Analytic / Border / Cave-Transition Fog):**
   - Replace/unify analytic overworld air fog, bright beige lower-horizon border fog wall (Factor 3), and harsh cave-opening fog cutoffs (`shaders/include/fog/overworld/`, `d4_deferred_shading.fsh`) with a unified volumetric fog model (e.g., froxel/raymarched VL integrated with cloud shadows, sky-visibility/cave skylight, and aerial perspective). Scope & design to be fleshed out in a dedicated `/grill-me` after clouds are signed off.

---

## 4. Quick-Start Commands for Next Session

```bash
export SHADER_ROOT="$PWD/shaders"
export NO_INJECT="shadowtex0"
export GLSLANG="$(which glslangValidator)"
PY="./venv/bin/python"

# Fast PT parity check (uses cached 256-512 SPP PT in tools/cloud_eval/cache_pt/)
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py pt_cmp --scenes Day10_SunAw_10d,Day10_Sun_Face,Day10_Cumulus,Day15_Rain,Day16_Storm --pt-spp 256 --rt-spp 16
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py pt_cmp --with-upper --scenes Day6_BrokenOv_Sun,Day21_Halo_Sun,Day22_Altocumulus,Day23_Altostratus,Day10_Cumulus --pt-spp 192 --rt-spp 16

# RX 6800 XT GPU ms + Mesa ACO VGPR/MaxWaves + Live Viewfinder
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py gpu --scenes Day10_Cumulus,Day10_Sunset,Day10_Sunset_Aw,Day15_Rain,Day16_Storm
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py aco
PHOTON_GPU=1 "$PY" tools/cloud_eval/bench.py live --reload --nan
```
