---
name: photon-pt
description: >-
  Develop, debug, optimize and validate Photon PT/RT Minecraft Iris shaders,
  settings and profiles. Diagnose from the active pass first, verify cheaply,
  and run targeted runtime measurements only when code inspection cannot decide.
---

# Photon PT/RT Shader Project

## Diagnose fast, don't spin

Avoid both blind guessing and measurement loops. Preserve the working tree baseline and any staged changes.

1. **Triage before running tools.**
   - **Code-verifiable** (compile errors, option wiring, color-space/unit/sign/invariant bugs): read the active pass and only the direct producer/consumer functions it calls, fix the root cause, and compile-check. Do not add probes, benchmarks, or eval runs unless requested.
   - **Runtime/perf/visual-ambiguous** (math looks valid, artifact appears in motion, or GPU cost is unknown): read the suspect pass enough to state **1–2 concrete hypotheses**, then run the cheapest discriminating signal.
   - **Major visual/optics overhaul or parameter tuning** (scattering, clouds, atmosphere, stepping, denoisers): use an existing local GPU offline eval/oracle (e.g. `tools/cloud_eval/eval.py`, `tools/offline/run.sh`) as the inner loop instead of live `viewfinder` screenshots. Fix structural flaws before tuning parameters, and evaluate across multiple scenes/weather states (avoid single-metric/single-frame overfitting). **Never** launch PT reference bakes, optimizers, or build new eval harnesses for routine bug fixes.
2. **Follow the signal ladder (cheapest first).**
   1. Static read + `check.py` on touched wrappers.
   2. Existing diagnostics, debug views, `profile_frames`, or an *applicable* offline GPU suite/eval (prefer numeric offline evals over live `capture_frame` loops).
   3. Minimal temporary GLSL probe — **last resort**, only when steps 1–2 cannot distinguish between 2 specific hypotheses. It must answer a yes/no split; remove it as soon as you read the result. Never reimplement shader math in scripts or parse live game screenshots (use real GLSL offline harnesses when numeric validation is warranted).
3. **Bisect, don't spin (hard stop rules).**
   - Every test must narrow the search (bad input → move upstream; good output → move downstream).
   - **Few attempts** without narrowing the search on the same hypothesis or failing tool, and **several temporary-probe or live-reload cycles** per issue before stopping to summarize measured facts and ask/replan.
   - **Noise rule:** if a before/after delta is within noise after **1 repeat** under identical fixed conditions, stop chasing it—treat the effect as negligible/unmeasurable or the probe as unsuitable.
   - **Never reload live before `check.py` passes** on the edited wrapper.
4. **Right-size verification & reporting.** Remove any temporary probes, re-check the failing signal, and verify affected dimensions/defines statically before live checks. Stop once verified; do not re-run checks that already passed. For perf/runtime checks, report conditions, before/after values with units, and any unverified gaps.

| When code inspection cannot decide | Cheapest reliable measurement |
|---|---|
| Which pass costs GPU time? | Compare median GPU ms (`profile_frames`, warmed up, frozen ticks, fixed camera/res) with one feature toggled. Ignore FPS under VSync. |
| Where does lighting diverge? | Inspect linear radiance/transmittance before and after the suspect pass (before exposure/tonemap) via debug view or one temporary probe. |
| Does camera motion alter a world field? | Freeze time, move camera, sample the same world points through the actual cache/filter; for temporal smear also check reprojection/history rejection. |
| Does a visual/optics/stepping change actually improve quality? | Run an existing multi-scene offline GPU eval/oracle (`tools/cloud_eval/eval.py` or `tools/offline/run.sh`) first; reserve live `capture_frame` for final sign-off. |
| Does an option break a shader? | Compile the affected wrapper with `check.py` (`NAME=1` / `!NAME`); fix the first error first. |

## Goal
A **gameplay-first, physically based path-traced fork of Photon Shader** for Minecraft + Iris (`CUSTOM_IMAGES`, `COMPUTE_SHADERS`, `SSBO`):
- Preserve Photon's signature atmosphere, clouds, and playability while driving lighting and optics with physically grounded transport (voxel diffuse PT/RTGI, ReSTIR DI/GI, world cache, voxel RT contact AO, GGX SSR).
- Keep `low`–`ultra` tuned for real-time gameplay and `screenshot` for still-frame convergence; keep near PT seamless with distant fallback, shadows, fog, and LOD mods.

## Architecture & Pipeline
- **Shared code:** Edit `shaders/program/` and `shaders/include/`; `world0`/`world-1`/`world1` are thin dimension wrappers. Leading `/` in `#include` resolves under `shaders/`.
- **RTGI passes:** `deferred_a`+ (emitter index & occupancy) → `deferred1_a` primary path trace (`rtgi_trace.csh`) → `_b` ReSTIR GI temporal → `_c` ReSTIR DI temporal → `_d` ReSTIR DI spatial → `_e` ReSTIR GI spatial & cache deposit → `_f` world-cache resolve → `deferred2_a` temporal → `deferred3_a`–`_d` filters (`deferred3.fsh` runs contact AO separately) → `deferred4` shading.
- **Voxel volume:** `RT_CLIPMAP_SIZE` controls one grid-snapped 1-block/voxel volume (Y capped at 128). `voxel_img` is rebuilt each frame from shadow and G-buffer draws—keep shadow passes active and `shadow.culling=false` in all dimensions (including Nether before shadow vertex discard).
- **Reference docs (open on demand only—do not preload):** `.github/instructions/photon-shaders.instructions.md`, `docs/style_guide.md` (style/options), `docs/PERFORMANCE_BENCHMARK.md` (benchmarking), `docs/research/lighting-redesign.md` (lighting architecture). Live code overrides docs on drift.

## Development Rules & Traps
- **Fix root causes, not symptoms:** Prefer physical/mathematical fixes (energy conservation, color-space accuracy, float32 depth precision, proper biases) over ad-hoc hacks. Cheap physically plausible approximations are fine when they meaningfully save GPU time.
- **Cover all dimensions & modes:** Keep Overworld, Nether, End, `TAA`/`TAAU`, `VL` on/off, and `DISTANT_HORIZONS`/`VOXY` compiling and consistent.
- **Color & energy invariants:** Working radiance is linear Rec.2020; packed voxel fallback albedo is linear Rec.709 until `voxel_palette.glsl` converts it (never double-convert). Voxel albedo encodes reflectance; emitter radiance comes from the ID palette (`emitter_shape.glsl` bounds). Never multiply traced indirect GI by contact AO.
- **GPU & Iris constraints:** Avoid inflating VGPRs or adding divergent loops in hot passes (`deferred1_*`, `deferred2_c`, `deferred4`, `composite1`). Keep `allowConcurrentCompute=false` and ≤ 16 active `image.*` per tier. `image.*` syntax is `sampler format internalFormat pixelType clear relative width height [depth]` (2nd bool is `relative`, not mipmaps; single-space separators). Iris stops loading lettered compute passes (`stage_a..z`) at the first disabled suffix—never place always-on passes after conditionally disabled ones (clouds live in `deferred2_b/c.csh` after always-on `deferred2_a.csh`). Respect `.clang-format-ignore` (`shaders/program/voxy.json` is preprocessed config, not plain JSON).
- **Volumetric cloud invariants:** Never divide world coordinates (`adv`) by spatially or temporally varying scale/stretch (phase shear)—evaluate archetypes at constant scale and blend outputs. Drive cloud weather from `rainStrength`/`thunderStrength`, never real-time `wetness`. Avoid `noisetex.b` (white noise) and dynamically indexed local arrays on RDNA2 (scratch spill); use `noisetex.rga` and branchless bit-hash. Keep `lv_beam` reuse strictly fine-cascade-only on primary view and 4-tap bilinear `cloud_profile_lut` on primary view. Keep `CLOUDS_DEBUG_DAY_ANCHORS` disabled in gameplay (auto-enabled in `tools/offline/clouds.py` and `tools/cloud_eval/bench.py`).
- **Screenshot review rule:** Never open, read, visually evaluate, or scrape metrics from rendered PNG screenshots yourself—save them to scratch/artifacts and present them directly to the user; rely on `check.py`, `Suite.verify()`, 3D audits, `find_nan_source`, linear HDR buffers, ACO stats, and GPU ms + TDP.
- **Options & style:** Follow `docs/style_guide.md` (`snake_case`, `PascalCase` structs, `SCREAMING_SNAKE_CASE` macros). Keep `settings.glsl`, `shaders.properties`, `shaders/lang/en_US.lang`, and `tools/shadercheck/properties_lint.py` synchronized. Iris only discovers boolean options from bare `#ifdef`/`#ifndef` (not `#if defined` alone)—preserve `#ifdef` decoys in `settings.glsl`.

## Agent Workflow & Validation
- **Protect context & git state:** Check `git branch`/`git status` before editing. Never read `shaders/settings.glsl` whole (huge inline slider comments)—locate symbols via `grep`/script and read only the small target line range. Redirect verbose check/build logs to `/tmp` and read only summary counts and the first failing errors.
- **Static checks (Linux, `export SHADER_ROOT="$PWD/shaders"`):**
  - Check existing `$GLSLANG` / `glslangValidator` before running `tools/shadercheck/bootstrap_glslang.sh` (builds 15.0.0 from source); if a build is needed, log to `/tmp` and stop on failure.
  - During diagnosis, compile only the 1–2 directly relevant wrappers with `check.py` (e.g. `NO_INJECT=shadowtex0 python3 tools/shadercheck/check.py /world0/deferred1_a.csh comp`, supporting `NAME=val`, `!NAME`, `+DISTANT_HORIZONS`). Run `check.py` **sequentially**—parallel calls with the same basename/defines collide on `/tmp/check_*`.
  - Leave broad cross-dimension/mode coverage to one final `bash tools/shadercheck/run_checks.sh` run when shaders or properties changed (includes voxel packing, properties lint, PT state, RT boundaries). Always read `matrix.py`'s reported failure count—its exit code does not fail on shader errors.
- **Offline GLSL tests & evals (only when relevant):** Open [docs/testing/offline.md](../../../docs/testing/offline.md) only when using/editing the harness. Prefer the repo-local `./venv/bin/python` (`moderngl`, `glcontext`, `pypng`, `numpy`, `scipy`, `pillow`, `matplotlib`, `pytest`), falling back to `$HOME/.cache/photon-offline/bin/python`. Run `python3 tests/offline/smoke.py` only after changing the headless harness. Run an offline suite only for passes it covers (e.g. `bash tools/offline/run.sh clouds --only base --verify --size 128 72 --samples 2 --output "$(mktemp -d)/check"`, reading `max_drift`/`max_cache_drift`).
- **Testing & script hygiene (no inline `python -c` blobs):** Never stuff multi-line test/probe code into `python -c "..."` or inline heredoc commands. First use the named subcommands in `tools/cloud_eval/bench.py` (`PHOTON_GPU=1 ./venv/bin/python tools/cloud_eval/bench.py ...`):
  - `bench.py pt_cmp [--ref <sha>] [--out <png>]` (cached Clean PT vs RT: `l1`, `p50`, `miss`, `phan`, `B/R`, `chrE`, `SH30`, `FAR >20km` + `hf%` + optional 2/3-col comparison PNG),
  - `bench.py diag_zones [--terminator]` (distance-zone `Fine/Coarse/Horiz/Far` & RGB/weight component breakdown vs cached PT + curved-Earth twilight terminator),
  - `bench.py aco` (Mesa ACO `cs,stats` summary: VGPR, Max Waves, Scratch, Spills),
  - `bench.py gpu` (Wave32 GPU ms + TDP across scenes), `bench.py ablate --scene <name>` (per-feature toggle), `bench.py audit` (`Suite.verify()` + 3D column audit), `bench.py live --reload --nan` (live Minecraft wall ms/FPS + pass breakdown + `find_nan_source`), `bench.py ab_git --ref <sha> --out <png>` (linear HDR diff + side-by-side A/B PNG vs any commit), `bench.py render <preset> --out <png>`.
  - Whenever a one-off probe/experiment or helper tool is needed beyond `bench.py`, **keep it locally in the repository** (reusable Vulkan/RADV/Viewfinder scripts & C helpers under `tools/vulkan/`, cloud probes promoted into `tools/cloud_eval/bench.py`, temporary probes in a clean local path inside `tools/` and removed when obsolete, ephemeral `.spv`/logs in `/tmp`)—**never** bury reusable (in the new sessions) scripts or binaries.
  - For Mesa ACO fragment shader stats (Iris runs `d1_clouds.fsh` as **PS Wave64**, not CS Wave32!), compile with `AMD_DEBUG=ps,stats` and `NO_INJECT=shadowtex0,colortex6,colortex7`.
  - Reserve `tools/cloud_eval/eval.py` (cached GPU PT reference) / `optimize.py` for major optics overhauls—skip on routine fixes. Do not build new suites/oracles unless asked; keep repeatable cases in `tests/offline/<suite>.json` and test selectors outside the pack.
- **Live verification & profiling (`minecraft-viewfinder`):** Use only for what offline/static checks cannot verify (Iris integration, TAA, terrain composition, final visual sign-off, GPU ms). Prefer `bench.py live` / `profile_frames` / `find_nan_source` over screenshots; use `capture_frame` sparingly for final sign-off (high token cost), never as an iterative tuning loop. Note that Viewfinder MCP tool calls may return short text summaries in chat while full `structuredContent` (pass timings, SSBO previews, exact errors) is accessible via `tools/viewfinder_benchmark.py`'s `Viewfinder` JSON-RPC client (`http://127.0.0.1:7150/mcp`), and Iris fullscreen fragment passes (`deferred`, `deferred1`, `prepare`, `prepare1`) are not individually timed by `profile_frames` (their cost appears in `wall_ms - sum(recorded_passes)` and must be bisected via `wall_ms` deltas). Pass `check.py` before any reload; keep the current pack loaded for time/weather/camera changes; respect user reload rules; verify zero Iris errors on a new build. Freeze ticks (`control_ticks`) and avoid concurrent CPU load during `profile_frames`. If the tool is unavailable or fails twice, stop retrying and report live verification as skipped.
