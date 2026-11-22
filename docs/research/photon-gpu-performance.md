# Photon GPU performance research

This document tracks active GPU profiling methodology, raster/media attribution, the Iris reload WDDM slowdown, the PTGISM glass follow-up, and remaining open performance experiments.

- **Current post-optimization timings & preset budgets:** See [../PERFORMANCE_BENCHMARK.md](../PERFORMANCE_BENCHMARK.md) (Coast `15.20 ms`, Canopy `19.78 ms`, Beach `16.36 ms`, Sky & leaves `7.41 ms`, Lava cave `10.69 ms`, Coast Native `46.99 ms`; `Low` `3.08 ms` / `Medium` `6.02 ms` / `High` `~12.6 ms` / `Ultra` `~15.8 ms`).
- **Pre-optimization `63ac95c` baseline survey & completed spatial/occupancy experiments:** Archived in [archive/photon-gpu-performance-63ac95c-baseline.md](archive/photon-gpu-performance-63ac95c-baseline.md).

## Camera views and controls

- [The Python harness](../../tools/viewfinder_benchmark.py) drives Viewfinder's Streamable HTTP MCP server, reuses shader reloads across selected camera views, verifies effective options and `IrisRenderingPipeline`, records image/SSBO layouts and WDDM counters, and restores live options, render distance, FOV, pose, and ticks on exit.
- Standard capture settings: `1920×1009` framebuffer, FOV `63°`, `14` effective chunks (`10` on PTGISM), clear noon, server ticks frozen, `120` warmup frames (`240` on render-distance change), four `24`-frame GPU timestamp windows per condition (`<= 50` sample ring capacity preserves double draws).
- **Covered GPU ms** is the median of the capture means over uncapped Iris render-leaf intervals (counting each enclosing leaf once, with named compute dispatches attributed inside inclusive `deferred/deferred*` intervals).

| View | Camera feet (`x`, `y`, `z`) | Yaw, pitch | Workload |
| --- | --- | --- | --- |
| Coast | −472.857923, 67.928502, −164.881785 | 72.16024°, −1.91667° | Sand, jungle, open sky, water and lava-lit terrain |
| Canopy | Same as Coast | 24°, 14° | Foliage and nearby terrain |
| Sky and leaves | Same as Coast | 72.16024°, −78° | Cloud-heavy view with foliage along the left side |
| Beach | Same as Coast | 127°, 17° | Mostly sand with a visible band of reflective water |
| Lava cave | −480.5, 24.1, −207.5 | 61.2°, 14.3° | Enclosed stone with a nearby lava pool |
| Open sky | −472.857923, 205, −164.881785 | 72.16024°, −90° | Clouds, with no visible terrain receivers |
| Water surface | −503.5, 66, −185.5 | 127°, 31° | Reflective water occupying nearly the entire view |

## Raster and media attribution

Measured isolated cost of non-GI shader options on RX 6800 XT (`1920×1009`, `14` chunks):

| Variant | Owning scope and measured change | Interpretation |
| --- | --- | --- |
| 4096² instead of 2048² shadow map | Coast shadow draws 1.21 → 1.88 ms, fog 0.13 → 0.25 ms, covered +0.95 ms | Shadow and fog paths scale together with shadow map size. |
| Shadow distance 128 → 192 blocks | Coast shadow draws 1.15 → 1.86 ms, trace unchanged | Cost is primarily shadow geometry rasterization. |
| Colored light shafts enabled | Beach fog leaf 0.117 → 0.229 ms, covered +0.12 ms | Modest volumetric fog cost. |
| Volumetrics off | Coast fog leaf 0.13 → 0.014 ms, Beach 0.12 → 0.015 ms | Fog pass drops near zero. |
| Environment reflections off at water surface | Covered −0.21 ms, deferred lighting 1.55 → 1.52 ms | Sky-reflection fallback remains enabled. |
| Water caustics on | Water surface covered +0.19 ms, translucent shadow terrain 0.054 → 0.187 ms | Shadow/transmission path owns the delta. |
| Water parallax off | Water surface covered −0.13 ms | Small whole-frame delta even on water-heavy views. |
| Cloud temporal upscale divisor 4 → 2 | Coast `deferred1` residual 0.25 → 0.51 ms, sky-and-leaves 0.27 → 0.78 ms, open sky 0.31 → 0.70 ms | Scales cleanly with cloud render area. |
| Contact AO off | Coast covered −0.48 ms (`deferred3` residual 0.218 → 0.028 ms, `deferred4` 1.183 → 0.938 ms) | Saves both AO ray tracing and `deferred4` bilateral AO upsample. |
| 14 → 21 effective render chunks | Coast covered +0.15 ms, main solid terrain 0.275 → 0.457 ms | Voxel volume and shadow distance stayed fixed. |

## Reload-related shadow and terrain slowdown

Repeated shader reloads inside one Minecraft/Iris session increase Java-process WDDM shared memory. Once shared usage crosses `~0.30 GiB`, raster shadow and main terrain draws spike sharply (`0.8–1.2 ms → 10–24 ms`) while large RTGI compute dispatches stay within `~0.07 ms` of their fresh-client values.

| Run and sequence | Covered GPU ms | Solid shadow terrain p50/p95 ms | Solid main terrain p50 ms | Trace / reuse ms | Local / shared / committed GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Survey 1 | 22.81 | 1.12 / 1.14 | 0.27 | 6.03 / 11.87 | 8.68 / 0.08 / 8.90 |
| Survey 7 | 22.76 | 1.07 / 1.11 | 0.27 | 6.03 / 11.88 | 11.16 / 0.08 / 11.43 |
| Survey 13 | 37.68 | 12.84 / 12.98 | 2.98 | 6.03 / 11.92 | 13.10 / 0.86 / 14.20 |
| Survey 19 | 41.48 | 15.12 / 15.63 | 3.88 | 6.02 / 11.93 | 13.27 / 3.15 / 16.70 |
| Confirmation 1 | 23.04 | 0.81 / 1.08 | 0.27 | 6.04 / 12.04 | 1.97 / 0.01 / 2.02 |
| Confirmation 22 | 22.96 | 0.86 / 1.13 | 0.28 | 6.04 / 12.00 | 11.69 / 0.08 / 11.96 |
| Confirmation 26 | 34.35 | 9.77 / 10.16 | 2.37 | 6.04 / 11.98 | 13.07 / 0.38 / 13.68 |

Use `--pid <javaw_pid> --max-shared-gib 0.30` with `tools/viewfinder_benchmark.py` and restart Minecraft before measuring raster/total frame time after heavy reload sessions.

## Allocation and capture integrity

- **Custom images + SSBOs (`256` volume, `1920×1009`):** `0.25×` Quarter (`120,960` texels) uses `16.61 MiB` RTGI images + `7.38 MiB` GI SSBO (`59.13 MiB` total with volume); `0.5×` Half (`483,840` texels) uses `66.45 MiB` + `29.53 MiB` (`131.11 MiB` total); `1.0×` Native (`1,937,280` texels) uses `266.04 MiB` + `118.24 MiB` (`419.42 MiB` total). See [../pt_image_budget.md](../pt_image_budget.md) for per-tier custom-image budgets.
- **Viewfinder texture inspection quirk:** In Viewfinder `2.1.4+26.3`, `TextureDumper.detectTarget()` binds 3D custom images as 2D before probing, accumulating 6 benign GL errors per `get_diagnostics` call without affecting shader execution.
- **Effective distance updates asynchronously:** Validate `effectiveRenderDistance` after warmup frames rather than immediately after `set_render_settings`.
- **Profiler footprint:** Viewfinder's compute hook issues `GL_ALL_BARRIER_BITS` around timed compute dispatches. Confirm absolute play-time FPS independently with profiling disabled.

## PTGISM glass follow-up

Profiled three locations in `PTGISM by wrenchie48` at `1920×1009`, FOV `63°`, `10` effective chunks, half-scale reference (measured on `63ac95c` before the spatial/occupancy optimization pass):

| Location | Glass-view camera (`x`, `y`, `z`) | Yaw / pitch | Comparison |
| --- | --- | --- | --- |
| Rainbow room, next to Time Machine sign | −242.88, 0.02, 139.86 | −171.21° / 1.32° | Same position facing side wall at −90° / 12°. |
| Clear display hall | −215.5, 7.5, 137.0 | 0° / 89° | Look down through clear glass vs. adjoining opaque roof at −196.5, 7.5, 137.0. |
| Stained canopy | −40.5, 8.5, 140.0 | 0° / 89° | Look down through colored stripes vs. opaque roof control at −58.5, 7.5, 140.0. |

| Location | Reference covered (glass / control) | GI reuse off | Colored shadows off | Reference trace / spatial-reuse change |
| --- | ---: | ---: | ---: | ---: |
| Rainbow room | 21.98 / 24.90 | 10.02 / 10.84 | 20.99 / 24.00 | −0.71 / −2.31 |
| Clear display hall | 31.55 / 26.88 | 16.46 / 12.24 | 31.35 / 26.85 | +1.43 / +2.46 |
| Stained canopy | 26.44 / 26.89 | 12.24 / 12.59 | 25.99 / 26.51 | +0.72 / −2.55 |

### Controlled same-roof test (`x = −215.5, z = 137`, yaw `0°`, pitch `89°`)

| Position | Covered GPU ms | Trace ms | Spatial reuse ms | `composite1` ms | Profile wall ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Above, looking through clear glass (Y 6.0, FOV 55°) | 31.46 | 7.30 | 19.90 | 0.071 | 34.21 |
| Below, looking directly at display floor (Y 2.13, FOV 93°) | 31.17 | 7.44 | 19.80 | 0.065 | 33.40 |

Clear glass itself added only **0.29 ms** of covered GPU work; clear glass (voxel ID 80) is treated as empty in voxel DDA, while stained glass (IDs 81–96) multiplies ray transmittance and runs `composite1` layer blending.

## Open engineering experiments

1. **Measure estimator return on reuse budgets.** Compare time-to-error (linear Rec.2020 mean, spatial RMSE, temporal RMS) across near emitter, distant emissive wall, blocked source, bright doorway, and foliage scenes for `High` (2 rays + ReSTIR DI, `!RTGI_RESTIR_GI`) vs. `Ultra` (1 ray + ReSTIR DI + ReSTIR GI), and test shorter spatial neighbor counts or cheaper proposals at matched GPU budgets. [Numerical and motion gates](lighting-redesign.md#proposed-acceptance-criteria)
2. **Isolate Iris reload WDDM resource lifetime.** Run repeated fresh-client A/B reloads with identical options while logging WDDM local/shared/committed bytes and Iris texture/buffer/program lifecycles (with Viewfinder enabled vs. disabled) to determine whether the reload shadow cliff stems from Iris/OpenGL pipeline retention or driver residency thresholds.

## Reproduction

```powershell
python tools/viewfinder_benchmark.py --list-cases
python tools/viewfinder_benchmark.py --scenes C:/bench/scenes.json --output C:/bench/photon-run --warmup 120 --windows 4 --pid 12345 --max-shared-gib 0.30 --capture
```

Omit `--scenes` to benchmark the current camera pose. Pass `--leave-frozen` to preserve a previously frozen tick state. [Harness source](../../tools/viewfinder_benchmark.py)
