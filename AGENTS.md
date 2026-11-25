# Photon PT/RT fork

## Read first

- For shader work, use `minecraft-shaders` and read
  `.github/instructions/photon-shaders.instructions.md` plus `docs/style_guide.md`.
  Known drift in those instructions: final polish is 3×3, and generic ID 111
  still reaches geometric shape heuristics after remapping.
- Read `docs/PERFORMANCE_BENCHMARK.md` for current GPU benchmarks,
  zero-quality-loss optimizations, and `low`–`screenshot` tier budgets, plus
  `docs/research/lighting-redesign.md` for live architecture status and
  acceptance criteria. Historical `5f0a3e6`/`63ac95c` audits live under
  `docs/research/archive/`; resolve any doc conflicts against code.

## Live pipeline

- Iris `CUSTOM_IMAGES`, `COMPUTE_SHADERS`, and `SSBO` are required. Voxel
  diffuse PT coexists with raster direct lighting, voxel contact AO, and SSR.
  The five `low`–`screenshot` profiles are quality tiers, not separate RT/PT
  modes (`screenshot` is tuned for still-frame convergence, not gameplay).
- `shaders/world0`, `world-1`, and `world1` are Overworld/Nether/End wrappers;
  edit shared `shaders/program/` and `shaders/include/` implementations.
  Leading `/` in shader includes resolves under `shaders/`, not the OS root.
- With `RTGI_EMITTER_SAMPLING`, `deferred_a` and the following lettered
  passes build the current voxel emitter index (culling 6-face buried box
  emitters) and 4-level occupancy flags in `rtgi_emitter_marks_img` before
  tracing (`VOXEL_DDA_USE_OCCUPANCY` is enabled on `INFO >= 4` / `Screenshot`).
  Keep `allowConcurrentCompute=false` so dependent passes see earlier writes.
- RTGI runs 6 specialized compute passes in `deferred1` to avoid static VGPR
  occupancy collapse: `deferred1_a` primary path trace (`rtgi_trace.csh`) →
  `deferred1_b` ReSTIR GI temporal (`rtgi_restir_gi_temporal.csh`) →
  `deferred1_c` ReSTIR DI temporal (`rtgi_restir_di_temporal.csh`) →
  `deferred1_d` ReSTIR DI spatial (`rtgi_restir_spatial.csh`, `DI` stage) →
  `deferred1_e` ReSTIR GI spatial & cache deposit (`GI` stage) → `deferred1_f`
  world-cache resolve (`rtgi_world_cache_resolve.csh`), followed by
  `deferred2_a` temporal → `deferred3_a`–`_d` four filter passes → `deferred4`
  lighting. `rtgi_frame_state_img` is `5×2` (cols `0..2` frame/grid, col `3`
  active-DI stamp, col `4` bounce-witness stamp). `deferred3.fsh` separately
  runs contact AO. Do not multiply traced indirect lighting by AO again.
- Despite its name, `RT_CLIPMAP_SIZE` controls one grid-snapped, 1-block/voxel
  volume, not nested/toroidal clipmaps. Y is capped at 128; coverage and ray
  distances differ. See `shaders/include/lighting/voxel/voxel_constants.glsl`.
- `voxel_img` is cleared/rebuilt each frame from shadow and G-buffer draws.
  Keep shadow programs enabled and `shadow.culling=false` even without visual
  shadows; the Nether must update voxels before discarding shadow vertices.

## Editing traps

- Working radiance is linear Rec.2020, but packed voxel fallback albedo is
  linear Rec.709 until `voxel_palette.glsl` converts it. Do not double-convert.
- Voxel albedo encodes reflectance. Emitter radiance comes from the ID palette.
  `emitter_shape.glsl` defines the common bounds for the sampler and traversal.
- RTGI uses point-loaded FP32 mean/statistics banks and integer guide banks.
  `rtgi_surface.glsl` defines the raster anchors and `pt_state.glsl` defines
  history state. `deferred1_a` publishes jitter and guides, `deferred2_a`
  writes the statistics, and the filters write only display buffers.
- Options span `shaders/settings.glsl`, shader consumers, menus/profiles in
  `shaders/shaders.properties`, and `shaders/lang/`. Preserve settings' empty
  `#ifdef` decoys: Iris does not discover booleans from `#if defined` alone.
- Custom `image.*` fields are `sampler format internalFormat pixelType clear
  relative width height [depth]`: the second boolean is **relative**, not
  mipmaps. Keep single-space separators and at most 16 active images; RTGI
  allocations must match pass resolution.
- Respect `.clang-format-ignore`; `shaders/program/voxy.json` is intentionally
  preprocessed configuration, not plain JSON.

## Validation

- See `tools/shadercheck/README.md`. Checks need a POSIX environment with Bash,
  `python3`, `cpp`, writable `/tmp`, and NumPy—not unchanged PowerShell.
- Export `GLSLANG` as a validator path; if needed,
  `bash tools/shadercheck/bootstrap_glslang.sh` builds 15.0.0 and prints the export.
  Use `export SHADER_ROOT="$PWD/shaders"` in renamed checkouts; some checks
  otherwise assume the repository is named `photon`.
- From the repository root:

  ```sh
  bash tools/shadercheck/run_checks.sh
  NO_INJECT=shadowtex0 python3 tools/shadercheck/check.py /world0/deferred1_a.csh comp
  python3 tools/shadercheck/voxel_packing_test.py
  ```

- Compile world wrappers in all three dimensions, not bare shared programs.
  `check.py` accepts `NAME=value` settings overrides, `!NAME` to undefine,
  and `+NAME` for environment defines before settings (`+DISTANT_HORIZONS`).
- Read `matrix.py`'s reported failure count: it does not return a failing
  exit code for shader failures. Do not run same-basename/defines checks
  concurrently across worlds; their `/tmp/check_*` filenames collide.
- `pt_state_test.py` checks registered anchors, temporal state and the image
  layouts at all three RTGI scales. Use `cpp` for property validation so that
  inactive branches are excluded from the image count.
- Static compilation does not validate bindings, image hazards, driver behavior,
  or lighting. Verify in-game with Iris; use `docs/testing/reference_scenes.md`
  for scene ideas, but ignore its removed mode/multi-clipmap settings.
