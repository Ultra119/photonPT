# Photon GPU performance research

**Spatial ReSTIR reuse was the largest shader cost outdoors.** On the fresh
client the coastal reference spent **12.04 ms** in `deferred1_b` and **6.04 ms**
in `deferred1_a` out of **23.04 ms** of covered GPU time. Disabling GI reuse
reduced the coastal total by **10.32 ms**. Disabling DI reduced it by **6.47 ms**.
DI had the larger effect in the lava cave. Visibility work inside spatial reuse
is the first engineering target, with outdoor GI and indoor DI measured separately.

**Repeated reloads exposed a separate shadow and terrain slowdown.** The
same coastal reference rose to **41.48 ms** as shared GPU memory grew from
**0.08 to 3.15 GiB**. Trace and reuse remained within **0.07 ms** of their
initial values. At native GI on the fresh client, the same configuration
took **75.47 ms**, compared with **90.13 ms** in the pressured run. Shadow
draws dropped from **13.72 to 0.89 ms**. After all confirmation variants, the
slowdown returned on an equivalent half-scale reference reload. The clearest
signal was the shadow and main terrain draws rising together while the large
GI dispatches stayed steady.

The survey and confirmation captured **all 28 planned variants** across
seven camera views. Repeated references bring the total to **87 successful
conditions and 10,032 profiled frames**, with 288 more preparatory frames.

## Measurement setup

| Item | Value |
| --- | --- |
| Date and shader checkout | 2026-11-22, `63ac95c210b015ea3300c89778d29ae209d938c4` |
| Hardware | Radeon RX 6800 XT, Ryzen 7 3700X |
| Driver | AMD OpenGL `26.11.2.261112`, Windows driver `32.0.21045.29003` |
| Game | Minecraft Java `26.3`, Iris `1.11.7+mc26.3`, Sodium `0.9.3-beta.1+mc26.3`, Viewfinder `2.1.4+26.3` |
| Rendering | 1920×1009 framebuffer, FOV 63°, effective render distance 14 chunks unless indicated, VSync off, 260 FPS cap |
| World | Existing singleplayer Overworld save `Новый мир`, clear noon during the survey and confirmation, server ticks frozen during capture, shader frame counter and jitter live |
| Reference options | Half-width/height GI, 1 ray, 2 bounces, 256×128×256 voxel volume, emitter index, ReSTIR DI/GI and world cache enabled, 4 contact AO rays, 2048² shadow map at 128 blocks, SSR and volumetrics enabled, TAAU off |

The old review's setting sweep predates the live emitter index, ReSTIR DI/GI,
the world-space radiance cache, and the current temporal buffers. Its `d1`
included clouds, and its `d3` included contact AO. The new capture measures the
named dispatches inside those passes. The historical speedups and FPS estimates
used different transport work and have no matched-quality or matched-scene
comparison here. [Old review](../PERFORMANCE_BENCHMARK.md) · [Redesign measurement gates](lighting-redesign.md#proposed-acceptance-criteria)

### Timing and controls

- [The Python harness](../../tools/viewfinder_benchmark.py) uses the running Viewfinder Streamable HTTP MCP server. It selects a seeded order of major ablations, reuses a shader reload across selected camera views, verifies effective shader settings and Iris pipeline, records live image/SSBO sizes, and saves each raw window before proceeding. The reference configuration returns after every five variants to track reload, clock and residency drift.
- Each condition warms for 120 rendered frames after reload or camera change, or 240 on a render-distance change. The survey uses four 24-frame GPU timestamp captures per condition. The fresh-client confirmation uses eleven windows (264 frames) for the coastal reference, native GI, and the individual and combined reuse ablations. Other confirmation conditions use four windows. Viewfinder retains up to 50 samples per pass per capture. A 24-frame window keeps passes drawn twice per frame inside that ring.
- **Covered GPU ms** is the median of the capture means. Within a capture, the harness sums the timed Iris render-leaf intervals and divides by the frame count. Viewfinder records named compute dispatches separately, inside inclusive `deferred/deferred*` intervals. The covered total counts the enclosing render leaf once. GPU work outside labelled regions and CPU, present and tick intervals are outside this measure. Per-stage p95s use that stage's samples, since Viewfinder has no per-sample frame identifiers for a full-frame percentile.
- Direct toggles alter the estimator, its support, or image quality. The values measure where time goes. An implementation change needs a matched-quality comparison before claiming a speedup. [Transport and reconstruction checks](../testing/reference_scenes.md)

| View | Camera feet (`x`, `y`, `z`) | Yaw, pitch | Workload |
| --- | --- | --- | --- |
| Coast | −472.857923, 67.928502, −164.881785 | 72.16024°, −1.91667° | Sand, jungle, open sky, water and lava-lit terrain |
| Canopy | Same as Coast | 24°, 14° | Foliage and nearby terrain |
| Sky and leaves | Same as Coast | 72.16024°, −78° | Cloud-heavy view with foliage along the left side |
| Beach | Same as Coast | 127°, 17° | Mostly sand with a visible band of reflective water |
| Lava cave | −480.5, 24.1, −207.5 | 61.2°, 14.3° | Enclosed stone with a nearby lava pool |
| Open sky | −472.857923, 205, −164.881785 | 72.16024°, −90° | Clouds, with no visible terrain receivers |
| Water surface | −503.5, 66, −185.5 | 127°, 31° | Reflective water occupying nearly the entire view |

The four survey views rotate around the same voxel origin. The root count was
2,054 indexed emitter voxels in each. The confirmation added three separate
positions. The same reference volume contained 1,508 indexed emitters in the
lava cave, zero in the open-sky view and 1,961 at the water surface. Root counts
include out-of-view sources. The number visible from a receiver depends on its
position, orientation and occlusion. [Emitter tree layout](../../shaders/include/lighting/voxel/emitter_index_layout.glsl)

## Results

### Reference workloads before the shadow slowdown

All values are milliseconds per frame. `Reuse` includes spatial DI/GI and
cache deposition when those features are active. `Temporal + filters` includes
`deferred2_a` and all four `deferred3_a`–`_d` compute passes. The GL scopes for
the raster shadow draws are summed in `Shadow draws`.

| View | Covered GPU | Trace | Reuse | Temporal + filters | Shadow draws | Deferred lighting |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coast | 22.81 | 6.03 | 11.87 | 0.43 | 1.21 | 1.18 |
| Canopy | 28.17 | 7.44 | 15.70 | 0.52 | 1.21 | 1.36 |
| Sky and leaves | 10.92 | 2.33 | 4.78 | 0.23 | 0.96 | 0.65 |
| Beach | 24.56 | 6.11 | 13.67 | 0.44 | 1.21 | 1.19 |

On the coast, the first reference's four window means ranged from 22.77 to
22.85 ms. The next reference was 22.76 ms. Draw timestamps for the initial
reference had p95s of 6.05 ms for trace, 11.94 ms for reuse and 1.14 ms for solid
shadow terrain. The reference and its repeats varied more between views than
between normal reloads. At the same emitter root count, the canopy's spatial
reuse was over 3× the sky-and-leaves cost. The sky-and-leaves frame retains
visible foliage, so it includes a real receiver workload.

### Fresh-client reuse ablations

Each cell reports covered GPU time with the trace and spatial-reuse dispatches
in parentheses, all in ms. The coastal reference before and after the first
ablation block was 23.04 and 23.00 ms. The lava-cave reference was 10.98 and
10.98 ms. Values in the table use the first reference of the resumed session.

| Condition | Coast, total (trace / reuse) | Lava cave, total (trace / reuse) |
| --- | ---: | ---: |
| Reference | 23.04 (6.04 / 12.04) | 10.98 (3.61 / 3.09) |
| GI spatial and temporal reuse off | 12.72 (4.61 / 3.26) | 9.19 (3.38 / 1.53) |
| DI spatial and temporal reuse off | 16.58 (4.38 / 7.24) | 7.94 (2.31 / 1.38) |
| World cache off | 22.92 (5.99 / 11.98) | 10.84 (3.55 / 3.00) |
| All three off, emitter NEE kept | 7.19 (2.40 / —) | 5.89 (1.65 / —) |

The coast's largest isolated change came from GI reuse, which removed 8.79 ms
from `deferred1_b` and 1.44 ms from `deferred1_a`. In the lava cave, DI removal
reduced the total by 3.04 ms, compared with 1.80 ms for GI removal. The DI
toggle still uses direct emitter sampling through the non-reservoir NEE
path. Both toggles affect work in both dispatches, and the deltas need not
add up. In the open-sky view the half-scale reference was 2.57 ms covered,
with 0.04 ms trace and 0.03 ms reuse. At native GI this became 3.17 ms covered,
with 0.16 ms in each of those dispatches. This separates empty-receiver dispatch
cost from the expensive work seen over outdoor geometry. [Trace-side reuse](../../shaders/program/rtgi/rtgi_trace.csh#L459-L592) · [Spatial reuse](../../shaders/program/rtgi/rtgi_restir_spatial.csh#L253-L568)

### Transport, scale and coverage

| Coast condition | Covered GPU | Trace | Reuse | Index build | Clear textures | Shadow draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference, ½ scale, one ray | 22.81 | 6.03 | 11.87 | 0.023 | 0.066 | 1.21 |
| ¼ scale, one ray, earlier pilot | 9.85 | 1.71 | 3.62 | 0.024 | 0.068 | 0.95 |
| ¼ scale, one ray, pressured | 28.33 | 1.69 | 3.63 | 0.023 | 0.078 | 15.77 |
| ½ scale, two rays, pressured | 43.78 | 8.11 | 11.98 | 0.024 | 0.068 | 15.86 |
| ½ scale, four rays, fresh client | 29.45 | 12.29 | 12.19 | 0.023 | 0.066 | 1.03 |
| Native, one ray, fresh client | 75.47 | 23.91 | 45.42 | 0.023 | 0.067 | 0.89 |
| Native, one ray, pressured | 90.13 | 23.87 | 44.96 | 0.023 | 0.068 | 13.72 |
| Native, two rays, earlier in survey | 83.34 | 32.29 | 45.01 | 0.024 | 0.064 | 1.31 |
| ½ scale with 0.75× TAAU, one ray | 14.58 | 3.59 | 6.76 | 0.023 | 0.076 | 0.96 |
| Native with 0.75× TAAU, one ray | 43.18 | 14.12 | 24.33 | 0.024 | 0.066 | 1.17 |
| 96×96×96 voxel volume, fresh client | 13.98 | 3.37 | 5.96 | 0.016 | 0.012 | 0.93 |
| 128×128×128 voxel volume | 17.77 | 4.36 | 8.76 | 0.017 | 0.014 | 1.18 |
| 384×128×384 voxel volume | 23.62 | 6.45 | 12.11 | 0.034 | 0.152 | 1.20 |
| 512×128×512 voxel volume, fresh client | 24.22 | 6.52 | 12.37 | 0.041 | 0.271 | 1.13 |
| DI, GI reuse and cache off, emitter NEE kept, pressured | 25.48 | 2.38 | — | 0.023 | 0.067 | 15.68 |
| DI, GI reuse, cache and emitter NEE off | 6.01 | 1.29 | — | — | 0.070 | 0.96 |

- **Reuse scales with the number of GI receivers more than with the requested primary rays.** Half-scale four-ray and native one-ray offer 1,935,360 and 1,937,280 primary samples if every allocated texel traces. They took 29.45 and 75.47 ms covered. Spatial reuse accounted for 33.24 ms of the 46.02 ms gap, and trace accounted for another 11.62 ms. Native executes per-receiver work on about 4× as many texels. Actual ray counts depend on eligible receivers and termination. At native GI, raising the ray count from one to two added about 8.38 ms to trace across the clean-memory sessions, while spatial reuse stayed near 45 ms. [Trace loop and per-receiver setup](../../shaders/program/rtgi/rtgi_trace.csh#L449-L592)
- **Large volume settings increase clear cost.** The measured clear scope rose from 0.014 to 0.271 ms over 128–512 as the voxel image grew from 8 to 128 MiB. The index dispatches remained approximately 0.02–0.04 ms. The 512 open-sky run retained the larger clear cost with zero indexed emitters and effectively no receiver work. At the coast the tree root held 107 emitter voxels at 96, 2,054 at 256 and 4,058 at 512. Primary reach is 48 blocks at 96, 64 at 128 and 72 at 256–512. The continuation cap stays at 24 blocks. Coverage and reach change alongside memory at the smaller sizes, so their large timing deltas include a change in lighting support. [Voxel coverage and trace limits](../../shaders/include/lighting/voxel/voxel_constants.glsl#L60-L68) · [Index build](../../shaders/program/rtgi/rtgi_emitter_index.csh#L11-L91)
- **The combined reuse ablation removes work in both large passes.** Against the adjacent pressured reference, keeping emitter NEE with all three reuse features off removed 11.93 ms of spatial work and reduced trace by about 3.64 ms. The corresponding sum was about 20.3 ms at the canopy. In the fresh client the cache resolve itself was typically about 0.12–0.22 ms at half scale on the coastal reference, and 0.41 ms at native. With cache query and deposition also changed, the separate coastal cache-off result saved about 0.12 ms overall. That makes cache tuning secondary to DI/GI visibility on these scenes. [Primary emitter, DI and GI work](../../shaders/program/rtgi/rtgi_trace.csh#L459-L592) · [Spatial reuse and cache deposition](../../shaders/program/rtgi/rtgi_restir_spatial.csh#L253-L568)
- **TAAU reduces active work while native allocations persist.** Both native cases allocated 1,937,280 GI texels. The 0.75× active rectangle is 1,440×757, about 56% of the allocation. Trace and reuse were 14.12 and 24.33 ms with TAAU. Those are about 59% and 54% of the native non-TAAU dispatch costs. A packed active-size allocation would require explicit validation of Iris resizing, previous-frame coordinates, parity, and border behavior. [Active extent](../../shaders/include/lighting/rt/rtgi_surface.glsl#L17-L25) · [Relative image sizes](../../shaders/shaders.properties#L525-L585)
- **Bounce count and emitter NEE have separate trace costs.** One, two and three bounces took about 5.10, 6.04 and 6.78 ms in coastal trace, and 2.54, 3.61 and 4.65 ms in lava-cave trace. With DI, GI reuse and the cache already turned off, ordinary emitter NEE accounted for about 1.12 ms of coastal trace and 1.23 ms of lava-cave trace. The index build was only about 0.02 ms. This points to sampling and visibility inside trace for emitter optimization. [Path continuation](../../shaders/include/lighting/rt/path_trace.glsl#L103-L278) · [Direct emitter sampling](../../shaders/include/lighting/rt/rtgi_emitters.glsl#L229-L294)

The pilot and survey ¼-scale passes agreed despite the large difference in
shadow cost. The pilot used shorter windows during overcast conditions, so
the covered GPU totals also reflect a different weather state. Native temporal
and filter compute together cost 1.68–1.70 ms on the coast. Deferred lighting
actually dropped from 1.18 to about 0.90 ms at native on that view, consistent
with the native point-load path bypassing the low-resolution bilateral gather.
[Native and low-resolution reconstruction paths](../../shaders/include/lighting/diffuse_lighting.glsl#L128-L211)

### Raster and media attribution

| Variant | Owning scope and measured change | Interpretation |
| --- | --- | --- |
| 4096² instead of 2048² shadow map | Coast shadow draws 1.21 → 1.88 ms, fog 0.13 → 0.25 ms, covered 22.81 → 23.76 ms | The shadow and fog paths changed together in the pre-slowdown captures. |
| Shadow distance 128 → 192 blocks | Coast shadow draws 1.15 → 1.86 ms versus the preceding reference, trace 6.03 → 6.01 ms | Most of the cost was in shadow rasterization for this view. |
| Colored light shafts enabled | Beach fog leaf 0.117 → 0.229 ms, covered 24.56 → 24.68 ms | Iris applied the option and the targeted fog pass responded. |
| Volumetrics off | Coast fog leaf about 0.13 → 0.014 ms and Beach about 0.12 → 0.015 ms | The fog scope got cheaper. Residency-related shadow drift overwhelmed that change in covered GPU time. |
| Environment reflections off at the water surface | Covered 25.89–25.97 → 25.72 ms, deferred lighting 1.55 → 1.52 ms | The water-heavy view confirmed a small change on this scene. The sky-reflection fallback remained enabled. |
| Water caustics on | Water surface covered 25.93 → 26.12 ms, translucent shadow terrain median 0.054 → 0.187 ms | The shadow/transmission path accounted for most of the observed difference. |
| Water parallax off | Water surface covered 25.93 → 25.80 ms | Foreground water covered most of the view. The small whole-frame change includes a 0.03 ms shadow-draw change. |
| Cloud temporal upscale divisor 4 → 2 | Coast `deferred1` residual 0.25 → 0.51 ms, sky-and-leaves 0.27 → 0.78 ms | The residual subtracts named GI dispatches and includes the raster cloud pass and any timing gaps or barriers. |
| Divisor 4 → 2 in open sky | Covered 2.58 → 3.02 ms, `deferred1` residual 0.31 → 0.70 ms | The cloud attribution survives with nearly zero GI receiver work. |
| Contact AO off | Coast covered 22.96 → 22.48 ms, `deferred3` residual 0.218 → 0.028 ms, deferred lighting 1.183 → 0.938 ms | Trace and reuse were essentially stable. The raster pass still writes the cloud depth input. |
| 14 → 21 effective render chunks | Coast covered 23.01 → 23.16 ms, main solid terrain median 0.275 → 0.457 ms | The extra draw cost was visible in solid terrain. The voxel volume and shadow range stayed fixed. |

The direct-light and media variations were smaller than spatial reuse in these
views. To isolate a water optimization, keep the water-heavy fixture and time
the specific translucent stage. The available Viewfinder scopes cover the
shadow, deferred lighting and fog work more directly than the water parallax
work. [AO and depth writes](../../shaders/program/d3_ao.fsh#L103-L158) · [Caustics shadow path](../../shaders/program/shadow.fsh#L107-L133) · [Water parallax path](../../shaders/program/gbuffers_all_translucent.fsh#L462-L488)

### Reload-related shadow and terrain slowdown

These are equivalent coastal reference settings at the same camera pose. Local,
shared and committed figures are Java-process WDDM counters, in GiB. They
include the full process graphics allocation.

| Run and sequence | Covered GPU ms | Solid shadow terrain p50/p95 ms | Solid main terrain p50 ms | Trace / reuse ms | Local / shared / committed GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 22.81 | 1.12 / 1.14 | 0.27 | 6.03 / 11.87 | 8.68 / 0.08 / 8.90 |
| 7 | 22.76 | 1.07 / 1.11 | 0.27 | 6.03 / 11.88 | 11.16 / 0.08 / 11.43 |
| 13 | 37.68 | 12.84 / 12.98 | 2.98 | 6.03 / 11.92 | 13.10 / 0.86 / 14.20 |
| 19 | 41.48 | 15.12 / 15.63 | 3.88 | 6.02 / 11.93 | 13.27 / 3.15 / 16.70 |
| Confirmation 1 | 23.04 | 0.81 / 1.08 | 0.27 | 6.04 / 12.04 | 1.97 / 0.01 / 2.02 |
| Confirmation 22 | 22.96 | 0.86 / 1.13 | 0.28 | 6.04 / 12.00 | 11.69 / 0.08 / 11.96 |
| Confirmation 26 | 34.35 | 9.77 / 10.16 | 2.37 | 6.04 / 11.98 | 13.07 / 0.38 / 13.68 |

The shift first appeared at the one-ray native reload, where it recurred across
all three camera views tested at that configuration. It remained after
returning to half scale and even at quarter scale. The same-camera reference
gained 18.67 ms while the large GI dispatches changed little. This is consistent
with increasing residency pressure affecting geometry draws. The allocating
subsystem and whether it has a resource leak remain unverified. The survey
stopped after the last successful samples reached 17.10 GiB committed and
3.53 GiB shared. The native retest ran early on the restarted client at just
0.01 GiB shared and had normal shadow timing. The slowdown recurred in that
client on the final reference reload, with solid shadow terrain rising from
0.86 to 9.77 ms as shared memory passed the chosen 0.30 GiB stop point. All
variants had completed before the harness skipped the three remaining end
reference views. The original shader options and 21-chunk render distance
were verified after restoration. The live context still reported 1.27 GiB
shared at that point. [Iris instance render configuration](../../shaders/shaders.properties#L125-L144)

### Allocation and capture integrity

The normal reference has 14 custom images. At this viewport, the eight
screen-proportional RTGI image classes use 112 bytes per GI texel, plus two
16-byte DI reservoirs and 64 bytes in the GI reservoir SSBO. Cache storage adds
2 MiB. Summing the declared voxel and index images, RTGI images and both SSBOs
gives these nominal production sizes. Raster attachments, driver allocation
granularity and the rest of Minecraft are outside this calculation.

| GI allocation | GI texels | RTGI images | GI reservoir SSBO | Custom images plus SSBOs at 256 volume |
| --- | ---: | ---: | ---: | ---: |
| 480×252 | 120,960 | 16.61 MiB | 7.38 MiB | 59.13 MiB |
| 960×504 | 483,840 | 66.45 MiB | 29.53 MiB | 131.11 MiB |
| 1920×1009 | 1,937,280 | 266.04 MiB | 118.24 MiB | 419.42 MiB |

With all reuse off, live inspection showed 12 custom images and zero shader
storage buffers. With native GI and TAAU, Viewfinder reported the same native
reservoir SSBO sizes as without TAAU. The old image-only budget should be read
alongside the live SSBO declarations when evaluating memory. [Custom image layout and SSBOs](../../shaders/shaders.properties#L465-L590)

- **Viewfinder texture inspection has a target-detection problem.** After restoring the original settings, three `get_diagnostics` calls alone reported 0, 6 and 12 accumulated generic GL errors. A later sample of 4,096 filtered-GI pixels contained zero NaN or infinite values in all channels. The survey also saw one `voxel_img` snapshot reported as 256×256×1 `RGBA8` despite a declared 256×128×256 `R32UI` image. In the inspected Viewfinder source, `TextureResolver` has the target and internal format from Iris, then calls `TextureDumper.detectTarget()` indirectly. That helper first attempts to bind the object as 2D. For an existing 3D texture this generates an OpenGL error, and the width check can read a different 2D object already bound on the active unit. Carry Iris's known target through metadata and readback, and use `glGetTextureLevelParameteriv` by object ID where available. Recheck using a nonzero 2D binding and a 3D voxel image in the same context. [Khronos texture binding reference](https://registry.khronos.org/OpenGL-Refpages/gl4/html/glBindTexture.xhtml) · [Khronos texture metadata reference](https://registry.khronos.org/OpenGL-Refpages/gl4/html/glGetTexLevelParameter.xhtml)
- **Effective distance updates asynchronously.** The first 21-chunk attempt saw 14 effective chunks when checked immediately at setup. After moving that check past warmup, the confirmation measured 21 effective chunks and verified them again after capture.
- **Profiler footprint.** Viewfinder's compute hook timestamps dispatches and the installed implementation has an unconditional `GL_ALL_BARRIER_BITS` after dispatch. Absolute play-time confirmation needs an independent capture with the profiler disabled or removed. Keep `allowConcurrentCompute = false` for Photon when validating the current dependent image and SSBO stages. [Compute dependency declaration](../../shaders/shaders.properties#L128)
- **Static checks.** `tools/shadercheck/run_checks.sh` completed in WSL on a clean snapshot of `63ac95c`, using glslang 16.2.0. The compute/fragment matrix reported `1122` total with `0` failures, and the wrapper/option matrix reported `1092` total with `0` failures. Voxel, emitter, ReSTIR, world-cache, temporal and cross-stage tests passed. The live timing measurements were Overworld only.

## PTGISM glass follow-up

The follow-up profiled three locations in the `PTGISM by wrenchie48` Overworld save at
1920×1009, FOV 63°, 10 effective chunks and the same half-scale, one-ray,
two-bounce shader reference. The world clock was already paused at noon.
Viewfinder froze ticks and warmed each pose for 120 frames before four
24-frame windows. The script bracketed `RTGI_RESTIR_GI=false` and
`SHADOW_COLOR=false` with two rounds at the reference settings.

| Location | Glass-view camera (`x`, `y`, `z`) | Yaw / pitch | Comparison |
| --- | --- | --- | --- |
| Rainbow room, next to the Time Machine sign | −242.88, 0.02, 139.86 | −171.21° / 1.32° | Same position facing the side wall at −90° / 12°. The control still receives stained light. |
| Clear display hall | −215.5, 7.5, 137.0 | 0° / 89° | Look down through the glass into the display floor, then onto the adjoining mostly opaque roof at −196.5, 7.5, 137.0. |
| Stained canopy | −40.5, 8.5, 140.0 | 0° / 89° | Look down through the colored stripes over the barrier layer. The nearby opaque roof control is at −58.5, 7.5, 140.0. |

The poses are natural scene comparisons. Turning the camera changes which
opaque receivers are visible, and the separate roofs have different backing
geometry. The shader-option comparisons keep each pose fixed. The profile
contains a labelled translucent **shadow** draw and `composite1` for layer
blending. The forward translucent terrain draw has no separate timing label
in these captures.

### Location results

Each reference value is the midpoint of the two bracket captures. The three
columns for covered GPU work show **glass view / control** in ms. The last
column gives glass-minus-control differences inside the two named GI passes.

| Location | Reference covered | GI reuse off | Colored shadows off | Reference trace / spatial-reuse change |
| --- | ---: | ---: | ---: | ---: |
| Rainbow room | 21.98 / 24.90 | 10.02 / 10.84 | 20.99 / 24.00 | −0.71 / −2.31 |
| Clear display hall | 31.55 / 26.88 | 16.46 / 12.24 | 31.35 / 26.85 | +1.43 / +2.46 |
| Stained canopy | 26.44 / 26.89 | 12.24 / 12.59 | 25.99 / 26.51 | +0.72 / −2.55 |

- **Clear display hall.** The view through glass was 4.68 ms slower than the adjacent opaque roof, and 3.89 ms of that difference fell in trace and spatial reuse. The central opaque receiver was at 9.12 blocks of view depth through the roof and 4.12 blocks on the adjacent roof. With GI reuse disabled, the covered difference was still 4.22 ms. That comparison changes the opaque receivers, including the detailed floor and item displays visible through the glass.
- **Stained canopy.** The central opaque receiver was at 10.12 blocks through the canopy and 4.12 blocks on the control. The stained view spent 0.109 ms in `composite1`, compared with 0.065 ms for the control, and traced about 0.72 ms longer. Spatial reuse took 2.55 ms less, leaving the covered total within 0.45 ms of the control. The control's two references differed by 0.73 ms, so the small total difference warrants less weight than the individual pass timings.
- **Rainbow room.** Turning to the opaque side wall increased covered GPU time by 2.93 ms at the same position. Disabling colored shadows saved 0.99 ms facing the glass and 0.90 ms facing the wall. Both views see receivers lit through the same stained roof, and both respond to the global colored-shadow option.

### Same clear roof, above and below

The sharper comparison kept `x = −215.5`, `z = 137`, yaw 0° and pitch 89°.
It used feet Y 6.0 with FOV 55° above the roof, and Y 2.13 with FOV 93°
underneath. The adjusted FOV kept the floor footprint close across the two
screenshots. Perspective on raised displays and the exact center receiver
still differed. The original Iris options were fixed across the pair, with
half-scale GI and four SSR rays. Three 24-frame windows were captured per
pose in above/below/below/above order, with 120 warmup frames each time.

| Position | Covered GPU ms | Trace ms | Spatial reuse ms | `composite1` ms | Profile wall ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Above, looking through clear glass | 31.46 | 7.30 | 19.90 | 0.071 | 34.21 |
| Below, looking directly at the same display floor | 31.17 | 7.44 | 19.80 | 0.065 | 33.40 |

Looking through the clear roof added **0.29 ms of covered GPU work** in this
closer comparison. The coarse wall rate rose by **0.81 ms/frame** and includes
CPU and profiler overhead. The roughly 4.7 ms gap against the adjacent opaque
roof mostly reflects the different scene work. For Photon, clear glass uses
voxel ID 80, which the DDA advances through as empty. Stained glass applies tint
inside path and visibility marches and has a separate screen-space blend. The
useful next measurement for a glass optimization is to time the forward
translucent draw and count glass crossings and visibility steps over the same
backing geometry. [Glass material IDs](../../shaders/block.properties#L354-L397) · [Voxel transmission](../../shaders/include/lighting/rt/voxel_dda.glsl#L146-L217) · [Glass filter blend](../../shaders/program/c1_blend_layers.fsh#L151-L206)

The follow-up recorded 24 matrix conditions and four same-roof conditions,
covering 2,592 frames. Shared GPU memory stayed around 0.01 GiB. The original
camera, shader options, 10-chunk render distance and FOV 63° were restored.
`photon-ptgism-glass-evidence.zip` contains the scene JSON, timestamps,
guide-depth probes, screenshots and the above/below runner.

## Engineering experiments

1. **Reduce visibility work in spatial reuse.** `deferred1_b` validates a
   shared four-neighbor geometry list, then evaluates the canonical-to-neighbor
   and neighbor-to-canonical terms for each reservoir. DI can evaluate up to
   three neighbors and GI up to four. Center winners can incur a further live
   visibility test. Instrument calls and DDA steps by direction, DI/GI, surface
   hit versus environment, rejection reason and hit distance. Count equivalent
   center-origin queries to see whether exact, per-receiver memoization would
   replace duplicate traversals while retaining all MIS terms and candidate
   counts. Check whether the live center target and geometry calculations can
   share their intermediate results. Evaluate a split DI/GI dispatch only if
   a compiler or counter shows private-array spills or occupancy loss that can
   pay for another dispatch and its data traffic. [Spatial DI and GI pairwise loops](../../shaders/program/rtgi/rtgi_restir_spatial.csh#L200-L546)
2. **Accelerate empty-space visibility across both large passes.** The direct
   and indirect reuse paths call the same voxel segment marcher. A GI
   environment recheck can march to the primary distance limit even though it
   has no finite hit endpoint. Prototype an 8³ conservative occupancy mask and
   measure the cost to rebuild it against the saved steps. Preserve traversal
   status, endpoint rules, shaped-block hits, translucent tint, and every cell
   that can change a path result. Build the mask from traversal-affecting
   voxel metadata, since the current bitmap tracks only emitter membership. Replay empty,
   partially enclosed and colored-glass segments against the original DDA
   before measuring the full passes. [GI visibility](../../shaders/include/lighting/rt/rtgi_restir_gi.glsl#L300-L333) · [Voxel traversal](../../shaders/include/lighting/rt/voxel_dda.glsl#L151) · [Emitter membership](../../shaders/include/lighting/voxel/emitter_index_layout.glsl)
3. **Measure the estimator return on expensive reuse.** Run reference captures
   of a near emitter, distant emissive wall, blocked source, bright doorway and
   foliage. Compare time-to-error for each estimator using the same linear
   Rec.2020 mean, spatial RMSE and temporal RMS on covered surfaces. Keep
   visibility and MIS weights coherent when testing sample deduplication,
   shorter candidate lists, or a cheaper proposal. Include cold history,
   a camera cut, emitter removal and thin geometry at equal GPU budgets. The
   combined ablation measures the time available to recover by changing that
   workload, with estimator quality evaluated separately. [Numerical and motion gates](lighting-redesign.md#proposed-acceptance-criteria)
4. **Track resource lifetime before comparing large configurations.** Use
   repeated fresh-client A/B runs with identical shadow resources, swap the
   run order, then reload identical options in a loop. Capture draw timings
   and WDDM committed/local/shared bytes on each reload. Instrument Iris
   texture, buffer and program creation/deletion, and compare Viewfinder
   enabled versus disabled with an independent frame timing check. That
   experiment can distinguish cumulative pipeline/resource retention from a
   footprint or residency threshold, and instrumented behavior from ordinary
   play. The shader's 16-image limit addresses binding capacity. Monitor SSBO
   bytes and shadow attachments separately. [Live allocation declarations](../../shaders/shaders.properties#L465-L590)

## Reproduction

From this checkout, with Iris running `photon` from the checkout's directory
or junction and Viewfinder available on loopback, run the standard-library
Python harness. The output directory is created by the harness. It contains a
manifest, one line per condition with raw timestamp windows, a CSV summary and
a state restoration record.

```powershell
python tools/viewfinder_benchmark.py --list-cases
python tools/viewfinder_benchmark.py --scenes C:/bench/scenes.json --output C:/bench/photon-survey --warmup 120 --windows 4 --pid 12345 --capture
```

Use the `scenes.json` in the capture archive to reproduce the four rotations.
The original live camera was already at the coastal coordinates above. Scene
files can specify an absolute `x`, `y`, `z`, `yaw`, and `pitch` for other poses.
`restore` takes the starting yaw and pitch from the current save setup, and
the harness records the initial position from Viewfinder before changing
cameras. The harness restores live options and render settings after the run.
Omit `--scenes` to test at the current pose. `--pid` enables WDDM metrics on
Windows, with an optional `--max-shared-gib` stop point for reload-heavy runs.
`--leave-frozen` preserves a previously frozen game.

The `confirmation-scenes.json` in the evidence archive reproduces the fresh
client test with seed 7244, six variants between references and 120 warmup
frames. Its `windows_by_case` overrides set the coastal reference and reuse
comparisons to eleven windows. The 0.30 GiB stop point was chosen after the
first survey showed the shadow slowdown near that shared-memory range.

```powershell
python tools/viewfinder_benchmark.py --scenes C:/bench/confirmation-scenes.json --output C:/bench/photon-confirmation --seed 7244 --anchor-every 6 --warmup 120 --pid 12345 --max-shared-gib 0.30 --capture
```

`photon-viewfinder-evidence.zip` retains the pilot, survey, fresh-client
confirmation, scene screenshots and post-run texture probe. It includes raw
nanosecond timing samples, per-condition WDDM snapshots and restoration
records. [Harness case definitions](../../tools/viewfinder_benchmark.py)

The PTGISM matrix uses the scene file from its separate evidence archive.

```powershell
python tools/viewfinder_benchmark.py --scenes C:/bench/ptgism-glass-scenes.json --output C:/bench/ptgism-glass --distance 10 --anchor-every 2 --warmup 120 --pid 12345 --max-shared-gib 0.30 --capture
```
