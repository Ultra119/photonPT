---
name: photon-pt
description: >-
  Develop, debug, optimize and validate Photon PT/RT Minecraft Iris shaders,
  settings and profiles. Use targeted measurements of the active shader
  passes to diagnose rendering bugs and evaluate performance or quality changes.
---

# Photon PT/RT Shader Project

## Measure before speculating

When a measurement can settle a question, run the cheapest reliable test as soon as you identify the active pass. Read only enough code to choose that test. Use the current working tree as the baseline and preserve staged changes.

1. **Choose a signal.** Decide what result would change your next action. Reuse the pack's diagnostics, debug views, profiler, offline GLSL runner or focused shader checks. If a signal is missing, add a small temporary probe to the real pass. Avoid reimplementing shader math or writing screenshot analysis scripts when the value is directly measurable.
2. **Isolate the cause.** Reproduce the relevant conditions. Hold unrelated inputs fixed and change one variable. Compare the same signal before and after. If the result is within noise, repeat or choose a more sensitive probe. Drop explanations contradicted by the data.
3. **Use the result to narrow the search.** If a pass receives bad input, move upstream. If its output is correct, check the next consumer. Stop exploring alternatives once a controlled test isolates the cause. If the test misses the reported symptom, check its coverage before drawing conclusions.
4. **Verify and report briefly.** Remove diagnostic overrides, repeat the original measurement and check a nearby regression case. Give the conditions, before/after values with units and any limits. Keep large logs out of context. If direct measurement is unavailable, identify the missing signal and label any remaining inference.

| Question | Useful first measurement |
|---|---|
| Which pass costs GPU time? | Compare median GPU milliseconds over warmed-up runs with one feature toggled at fixed resolution and camera. VSync can hide differences in FPS. |
| Where does lighting change? | Probe the same surface's linear radiance or transmittance before and after the suspect pass, before exposure and tone mapping. |
| Does camera motion alter a world field? | Freeze time, move the camera and sample the same world points through the actual cache and filter. For temporal artifacts, also check reprojection and history rejection in the live path. |
| Does an option break a shader? | Compile the affected wrapper with that option on and off. Start with the first failing diagnostic. |

## Goal
A **gameplay-first, physically based path-traced fork of Photon Shader** for Minecraft + Iris (`CUSTOM_IMAGES`, `COMPUTE_SHADERS`, `SSBO`):
- Preserve Photon's signature atmosphere, clouds, and playability while driving lighting and optics with physically grounded transport (voxel diffuse PT/RTGI, ReSTIR DI/GI, world cache, voxel RT contact AO, GGX SSR).
- Keep `low`–`ultra` tuned for real-time gameplay and `screenshot` for still-frame convergence; keep near PT seamless with distant fallback, shadows, fog, and LOD mods.

## Architecture & Pipeline
- **Shared code:** Edit `shaders/program/` and `shaders/include/`; `world0`/`world-1`/`world1` are thin dimension wrappers. Leading `/` in `#include` resolves under `shaders/`.
- **RTGI passes:** `deferred_a`+ (emitter index & occupancy) → `deferred1_a` primary path trace (`rtgi_trace.csh`) → `_b` ReSTIR GI temporal → `_c` ReSTIR DI temporal → `_d` ReSTIR DI spatial → `_e` ReSTIR GI spatial & cache deposit → `_f` world-cache resolve → `deferred2_a` temporal → `deferred3_a`–`_d` filters (`deferred3.fsh` runs contact AO separately) → `deferred4` shading.
- **Voxel volume:** `RT_CLIPMAP_SIZE` controls one grid-snapped 1-block/voxel volume (Y capped at 128). `voxel_img` is rebuilt each frame from shadow and G-buffer draws—keep shadow passes active and `shadow.culling=false` in all dimensions (including Nether before shadow vertex discard).
- **Reference docs:** See `.github/instructions/photon-shaders.instructions.md`, `docs/style_guide.md`, `docs/PERFORMANCE_BENCHMARK.md`, and `docs/research/lighting-redesign.md`. Always resolve doc drift against live code.

## Development Rules & Traps
- **Fix root causes, not symptoms:** Prefer physical/mathematical fixes (energy conservation, color-space accuracy, float32 depth precision, proper biases) over ad-hoc hacks. Cheap physically plausible approximations are fine when they meaningfully save GPU time.
- **Cover all dimensions & modes:** Keep Overworld, Nether, End, `TAA`/`TAAU`, `VL` on/off, and `DISTANT_HORIZONS`/`VOXY` compiling and consistent.
- **Color & energy invariants:** Working radiance is linear Rec.2020; packed voxel fallback albedo is linear Rec.709 until `voxel_palette.glsl` converts it (never double-convert). Voxel albedo encodes reflectance; emitter radiance comes from the ID palette (`emitter_shape.glsl` bounds). Never multiply traced indirect GI by contact AO.
- **GPU & Iris constraints:** Avoid inflating VGPRs or adding divergent loops in hot passes (`deferred1_*`, `deferred4`, `composite1`). Keep `allowConcurrentCompute=false` and ≤ 16 active `image.*` per tier. `image.*` syntax is `sampler format internalFormat pixelType clear relative width height [depth]` (2nd bool is `relative`, not mipmaps; single-space separators). Respect `.clang-format-ignore` (`shaders/program/voxy.json` is preprocessed config, not plain JSON).
- **Options & style:** Follow `docs/style_guide.md` (`snake_case`, `PascalCase` structs, `SCREAMING_SNAKE_CASE` macros). Keep `settings.glsl`, `shaders.properties`, `shaders/lang/en_US.lang`, and `tools/shadercheck/properties_lint.py` synchronized. Iris only discovers boolean options from bare `#ifdef`/`#ifndef` (not `#if defined` alone)—preserve `#ifdef` decoys in `settings.glsl`.

## Agent Workflow & Validation
- **Runner self-test:** After changing the headless harness run `python3 tests/offline/smoke.py` in WSL.
- **Protect context & git state:** Never read `shaders/settings.glsl` raw (huge inline slider comments)—parse `#define`/`const` via a short script. Check `git branch`/`git status` before editing.
- **Static checks (WSL/POSIX, `export SHADER_ROOT="$PWD/shaders"`):**
  - Export `GLSLANG` if needed (`bash tools/shadercheck/bootstrap_glslang.sh` builds 15.0.0).
  - During diagnosis compile the affected wrappers with `check.py` (e.g. `NO_INJECT=shadowtex0 python3 tools/shadercheck/check.py /world0/deferred1_a.csh comp`, supporting `NAME=val`, `!NAME`, `+DISTANT_HORIZONS`). For final shader validation run `bash tools/shadercheck/run_checks.sh` once. It includes voxel packing, properties lint, PT state and RT boundary checks.
  - Read `matrix.py`'s reported failure count (its exit code does not fail on shader errors). Never run same-basename/defines `check.py` calls concurrently (`/tmp/check_*` collides).
- **Offline GLSL measurements:** See the [offline guide](../../../docs/testing/offline.md). In WSL/Linux run `bash tools/offline/run.sh clouds --only base --verify --size 128 72 --samples 2 --output "$(mktemp -d)/check"` for world and cache stability. Read `max_drift` and `max_cache_drift` in the output. Keep repeatable cases in `tests/offline/<suite>.json` and test selectors outside the shader pack.
- **Live verification & profiling:** Offline previews isolate shader code. They cannot verify Iris integration, TAA, terrain composition or GPU performance. With `minecraft-viewfinder`, use `capture_frame`/`get_diagnostics`/debug views for integration checks. Keep the current pack loaded for time, weather and camera changes. Respect user instructions about reloads. When loading a new build, verify zero Iris errors. Freeze ticks (`control_ticks`) and avoid concurrent WSL/CPU load when profiling (`profile_frames`, `tests/gpu_telemetry.py`).
