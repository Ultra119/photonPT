---
name: photon-pt
description: >-
  Project goals, architecture, shader development rules, editing traps, and
  validation workflow for the Photon PT/RT Minecraft Iris shader fork. Use
  whenever developing, debugging, optimizing, or refactoring shaders, settings,
  or profiles in this repository.
---

# Photon PT/RT Shader Project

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
- **Runner self-test:** After changing the headless harness run `python3 tests/offline/smoke.py` in WSL. Add `--verify` to cloud captures to check world-space stability across camera and biome changes.
- **Protect context & git state:** Never read `shaders/settings.glsl` raw (huge inline slider comments)—parse `#define`/`const` via a short script. Check `git branch`/`git status` before editing.
- **Static checks (WSL/POSIX, `export SHADER_ROOT="$PWD/shaders"`):**
  - Export `GLSLANG` if needed (`bash tools/shadercheck/bootstrap_glslang.sh` builds 15.0.0).
  - Run `bash tools/shadercheck/run_checks.sh`, `python3 tools/shadercheck/voxel_packing_test.py`, `properties_lint.py`, `pt_state_test.py`, `rt_boundary_test.py`, and compile world wrappers with `check.py` (e.g. `NO_INJECT=shadowtex0 python3 tools/shadercheck/check.py /world0/deferred1_a.csh comp`; supports `NAME=val`, `!NAME`, `+DISTANT_HORIZONS`).
  - Read `matrix.py`'s reported failure count (its exit code does not fail on shader errors). Never run same-basename/defines `check.py` calls concurrently (`/tmp/check_*` collides).
- **Offline visual checks (WSL/Linux):** Read [the offline runner guide](../../../docs/testing/offline.md). From the repository root run `bash tools/offline/run.sh clouds --list`. For a quick baseline run `bash tools/offline/run.sh clouds --only tops base shelf --size 384 216 --samples 6 --output /tmp/photon-before` into a fresh directory before editing. Repeat after editing with a new output and `--compare /tmp/photon-before`. Use unique paths for concurrent agents. Inspect matched PNGs, `index.html` and `results.json`. Use `--frames` and `--step` for motion. Store repeatable cases in `tests/offline/<suite>.json`. Extend the shared harness for other passes. Keep test selectors outside the shader pack.
- **Live verification & profiling:** Offline previews isolate shader code. They cannot verify Iris integration, TAA, terrain composition or GPU performance. With `minecraft-viewfinder`, use `capture_frame`/`get_diagnostics`/debug views for integration checks. Keep the current pack loaded for time, weather and camera changes. Respect user instructions about reloads. When loading a new build, verify zero Iris errors. Freeze ticks (`control_ticks`) and avoid concurrent WSL/CPU load when profiling (`profile_frames`, `tests/gpu_telemetry.py`).
