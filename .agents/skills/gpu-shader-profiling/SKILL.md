---
name: gpu-shader-profiling
description: >-
  Root-cause GPU shader performance profiling and lossless optimization workflow
  for AMD RDNA2 / Mesa ACO and Iris Minecraft shaders. Use when investigating GPU
  ms spikes, high VGPR pressure, Wave64 vs Wave32 occupancy, pass-level bottlenecks,
  or validating that optimizations preserve 100% visual quality.
---

# GPU Shader Profiling & Lossless Optimization (RDNA2 / Mesa ACO / Iris)

## Core Principle
**Find the real hardware or algorithmic bottleneck before touching quality knobs.** Cutting step counts or distances hides occupancy stalls, branch divergence, and redundant loop work behind visual regressions (dithering, edge bleed). Chase **100% lossless** wins first.

## 1. Isolate Where Milliseconds Actually Go

1. **Measure the right signal (never guess from FPS under VSync or mixed load):**
   - Freeze ticks, fix camera/resolution, warm up the GPU, and take **median** frame/pass ms over 2 consecutive windows (`±` delta shows noise).
   - Always print **GPU power (TDP)** and **core clock (`pp_dpm_sclk`)** alongside ms:
     ```bash
     cat /sys/class/drm/card1/device/hwmon/hwmon*/power1_average /sys/class/drm/card1/device/pp_dpm_sclk
     ```
     On RX 6800 XT (230W PPT), sustained back-to-back dispatches >230W throttle `sclk` by up to ~1.5× (e.g. `2300 → 1500 MHz`). Never compare two runs at different clock states; either pace with brief sleeps or confirm identical `sclk`/TDP.
   - **Iris fragment-pass blind spot:** `profile_frames` does **not** individually time fullscreen fragment passes (`prepare`, `prepare1`, `deferred`, `deferred1`). Their cost hides in `wall_ms - sum(recorded_passes)`. Bisect them via `wall_ms` deltas with one feature toggled — or migrate them to compute passes, which `profile_frames` times directly.
2. **Run single-feature ablations on a fixed worst-case scene:**
   - Toggle one subsystem at a time (`NO_SUN_MARCH`, `NO_CUBIC3`, `NO_FRACTUS`, `NO_CB`, `NO_CIRRUS`, `NO_LIGHT_VOL`, etc.) in the same harness/dispatch.
   - Trust numbers over intuition: expensive-looking filters often cost `< 0.25 ms`, while one innocent inner-loop lookup or hash loop can eat 50–70% of the pass.

## 2. Inspect Compiler & Hardware Occupancy (`AMD_DEBUG`)

Always check Mesa ACO compiler stats on hot shaders before and after edits:
```bash
# Compute shaders:
AMD_DEBUG=cs,stats <runner> 2>&1 | grep -E "Shader Stats|VGPRS|Max Waves|Spilled|Scratch|Code Size"
# Fragment shaders:
AMD_DEBUG=ps,stats <runner> 2>&1 | grep -E "Shader Stats|VGPRS|Max Waves|Spilled|Scratch|Code Size"
```

Red flags on RDNA2:
- **Wave64 PS register squeeze (`168+ VGPRs`, `Max Waves <= 3`):** Iris runs fullscreen fragment passes as **Wave64**. High VGPRs starve latency hiding, and 1 edge pixel stalls 64 lanes across cloud/raymarch boundaries.
- **Any `Scratch > 0` or `Spilled VGPRs/SGPRs > 0`:** Typically caused by dynamically indexed local arrays (`const vec2 G[16]`) or divergent state-caching branches (`(i & 1) == 0` in Wave64). Replace tables with branchless bit-hash math; never ignore spills.
- **Vulkan / SPIR-V / RADV compiler traps (Iris 26.4 `shaderc -O`):**
  - **File-scope `const` arrays with dynamic indexing:** OpenGL `radeonsi` promotes them to zero-cost `rodata`, but `shaderc` clones them into per-call-site `OpVariable Function` stack copies on Vulkan (causing massive `scratch_store` traffic even before early-outs!). Replace with bit-packed math or compact `switch` helpers.
  - **Uninitialized `out` parameters inside loops (`spirv-opt --ssa-rewrite`):** `out` parameters not assigned on every path inside a loop get promoted into cyclic loop-carried `OpUndef OpPhi`s (`+48..+96` VGPRs on RADV). Return compact values (`vec4`/`vec2`) by value instead of `out` params, and avoid `for (i < 1 && cond)` 1-iteration wrapper loops.
  - **Live RADV telemetry & repo-local tools (`tools/vulkan/`):** Always store reusable profiling scripts and native helpers **locally in the repo (`tools/vulkan/`)**—never keep reusable scripts/binaries buried in `~/.gemini/antigravity/brain/.../scratch/` (use `/tmp` only for ephemeral `.spv`/build outputs). Use:
    - `python3 tools/vulkan/vk_diag.py profile --frames 50 --windows 2 --warmup 30 --nan` (live pass breakdown + TDP/sclk + `find_nan_source`)
    - `python3 tools/vulkan/vk_stats.py [--stage fragment] [--raw] [pass ...]` (dumps SPIR-V, runs `spirv-opt -O`, compiles via `tools/vulkan/radv_stats` using `VK_KHR_pipeline_executable_properties` for compute or `--gfx` fullscreen fragment passes, and counts `OpVariable Function` arrays & `OpUndef OpPhi`s)
    - `python3 tools/vulkan/vk_bisect_spv.py <pass>` (bisects which `spirv-opt` pass inflates VGPRs/Scratch)
    - `python3 tools/vulkan/vk_ablate.py KEY=VAL --restore KEY=VAL` (locked-clock A-B-A option ablation)
    - `python3 tools/vulkan/vk_bench_profiles.py [low medium high ultra screenshot]` (locked-clock multi-preset Vulkan benchmark)
    - `python3 tools/shadercheck/check.py --vulkan <wrapper> <stage>` (offline Vulkan 1.2 / SPIR-V 1.5 compile check with `IRIS_VULKAN`, `HAS_F16`, `HAS_SUBGROUP`)
- **I-cache bloat (`Code Size` jump):** Duplicating heavy density/lighting helpers across branches inflates code size and hurts throughput. Keep one unified evaluator.
- **Verify occupancy bucket changes:** Removing code only improves latency hiding if `VGPRs` actually cross a `Max Waves` threshold (e.g. `128 → 104 → 96 → 80` in W32). Measure both `Max Waves` and GPU ms before keeping a refactor (e.g. splitting a pass that stays at `Max Waves = 4` adds dispatch overhead for `0.00 ms` gain).

## 3. High-Leverage Lossless Optimization Patterns

1. **Wave64 Fragment → Wave32 Compute (`layout(local_size_x = 8, local_size_y = 4)`):**
   - Halves branch divergence (32 lanes instead of 64) and boosts occupancy (`Max Waves` +33–100%) with **100% bit-identical math** (`-3.2+ ms` on heavy raymarches).
   - Write directly to built-in `colorimg0..15` (`0` new custom `image.*` slots).
   - Replace vertex-shader `flat out` setup with a 1-thread setup compute pass (`workGroups = ivec3(1,1,1)`) writing into free tail bytes of an existing SSBO.
   - **Iris ordering trap:** Iris stops loading lettered compute passes (`stage_a..z`) at the **first disabled suffix**. Never place always-on compute passes after conditionally disabled passes (e.g. put clouds in `deferred2_b/c.csh` after unconditionally enabled `deferred2_a.csh`, never after conditional `deferred1_b..f.csh`).
2. **Ray-Stride & Loop Hoisting:**
   - Any field varying over kilometres (sparse storm cells, mesoscale weather zones) should be evaluated once per `2 km` ray stride with conservative padding covering both view stride and shadow ray reach, reducing hundreds of hash loops per pixel to 2 dot products.
3. **Mathematically Exact Early-Outs:**
   - Reject strictly empty regions before texture fetches: spherical convexity (`length(ro) < R && length(ro + rd * t_terrain) < R`), conservative coverage/altitude ceilings, and vertical band checks before `noisetex`/3D fetches.
4. **Hardware Filtering Over Analytic Noise:**
   - Replace multi-hash analytic 2D Perlin warps with a single bilinear `textureLod` on smooth pre-baked noise channels (`noisetex.rga`, avoiding white-noise channels like `noisetex.b`). Test `textureGather` on RDNA2 before keeping it—it can saturate TA/TC and run slower than scalar fetches.
5. **Precomputed Caches — Check Net Cost Honestly:**
   - Compute `net_ms = new_prep_pass + modified_main_pass - old_main_pass`. If a precomputed shadow/light volume adds a pass + VGPRs for `< 0.25 ms` net savings, **revert it**.

## 4. Strict "Zero Quality Loss" Verification Gate

Never eyeball quality or rely only on median `p50`:
1. **Linear HDR A/B diff vs baseline commit** across multiple scenes (day, sunset facing/horizon/away, rain, storm, multi-zone, night):
   - Check `med_ratio`, `p50_rel`, `p95_rel`, `dark<0.72` (shadow blotches), **`bright>1.35` (backlit rim bleed)**, and `NaN == 0`.
2. **Reference Path-Tracer check (`≥ 192–256 SPP`) for any lighting/shadow approximation:**
   - Backlit sunset rims have a huge forward-scattering Mie spike (`40–80×`); Jensen's inequality (`mix(exp(-a), exp(-b)) > exp(-mix(a, b))`) or coarse voxel lookups at `dist = 0` can leave `p50 = 1.00` untouched while blowing up `RelY` (`12% → 59%`) and `bright>1.35` (`3.5% → 17%`).
3. **Static + Live Sign-Off:**
   - `check.py` across all touched wrappers and profile tiers (`low` through `screenshot`, `TAAU`, `DH`/`VOXY`), `properties_lint.py`, live `reload_shaders` (`0` errors/warnings), `find_nan_source` (`0 NaN/Inf`), and `profile_frames` before/after comparison.
