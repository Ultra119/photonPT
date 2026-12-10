# GI debug views

How to look at what the GI pipeline is actually doing, instead of guessing from
the shaded image.

## Enabling

Two settings, both under **Settings → Developer** (also listed in `sliders`, so
they can be driven from Iris's slider list):

| Setting | Value |
|---|---|
| `DEBUG_VIEW` | `GI Buffers` |
| `GI_DEBUG` | the view you want |

`DEBUG_VIEW` already existed and selects between the generic sampler view, the
histogram, the weather debug overlay and this one. `GI_DEBUG` is new and picks
which GI buffer is displayed.

The views always have buffers to read: the PT-only fork has no GI-off mode, so
there is no "nothing to display" case. (The magenta screen that used to signal
a disabled GI path is gone with it.)

## Registered RTGI

`Raw` displays the current demodulated diffuse observation. `History` displays
the FP32 temporal mean, and `Filtered` displays the result after the four
spatial passes. The filters write their own images, so comparing the last two
views isolates display reconstruction.

`Variance` shows the estimated variance of the temporal mean. `Accumulated
Samples` displays history support in ray equivalents. `History Rejected`
point-samples the rejected and surviving footprint weight in red and green.
`Reset Reason` uses blue for hand receivers, teal for uncovered receivers,
magenta for invalid observations, and orange for confirmed lighting changes.
Its underlying `rtgi_state_img` also holds accepted footprint weight in G,
current observation validity in B, and current blend weight in A.

## Finite-emitter retest

Place one torch or emissive cube opposite a matte wall in a dark room. Keep
exposure and the camera fixed while comparing source distances of roughly
5, 10 and 20 blocks. In **Ray Tracing**, set **GI Radiance Cap** to **Reference**
for the comparison. Toggle **Sample Block Lights** to compare the two
estimators over the same voxel geometry. Restore the production cap afterward.
Use **GI Buffers → Raw** for the per-frame result and **Filtered** for the
stabilized result.

**Direct Emitter Sample** shows the weighted explicit light contribution
before the GI cap. Dark red marks a sampled candidate rejected by geometry,
reach or visibility. Black marks no candidate. Place a solid block and then
stained glass between the source and the wall to check blockage and tint.
Remove the emitter while displaying the direct sample to check the index
rebuild independently of the slower lighting history.

**Hit Source** shows opaque hits in green, exits from the represented volume
in blue, distance caps in amber and invalid observations in red.

## Camera-motion retest

Use the same preset and TAA mode as the reported trail. In a matte room with a
block column and a bright wall behind it, let the view settle, then strafe
past the column and turn until a new strip of wall enters the frame. Exposed
surfaces start with little or no history and can show temporary sampling noise.
Look for old color or contact shadow persisting over the newly visible wall.

If a trail remains, repeat with **GI Buffers → Filtered**. This view reads the
RTGI filter output directly and bypasses scene TAA and contact AO. Use
**History Rejected** to compare support on the newly exposed strip with the
already visible wall. If Filtered is clean, repeat the shaded view with contact
AO strength at zero, then with scene TAA off. Turning off scene TAA also turns
off temporal upscaling, so record the render scale for each comparison.

Scene TAA stores a resolved per-pixel depth and surface class in the green
channel of the RG32F `colortex15` pair. Its red channel holds LoD combined
depth. Deferred2 preserves the previous TAA guide across the full display,
including outside the TAAU raster rectangle, while updating LoD depth.
The only exposure texel is display pixel `(0, 0)` in
`colortex5`. AO stores its registered depth and flat normal alongside visibility
in the half-size `colortex6` pair. `colortex14.r` still supplies the reversed
depth occluder hint for clouds and `.g` carries AO age.

## Stage-contract retest

To verify the independent stage fixes without mixing in GI changes:

- **Visible emission (I4):** Compare dark-albedo emissive blocks (crying
  obsidian, sculk catalysts, Nether/End portals, LabPBR/OldPBR emissives) with
  `EMISSION_STRENGTH` at default; emission no longer squares albedo or dims on
  emissive metals.
- **Forward translucents (I5, I9):** Inspect stained glass, water, and DH/Voxy
  translucents indoors, underwater, and in the Nether/End; translucents receive
  deterministic diffuse fallback and premultiplied fog without double-fogging.
- **Volumetric fog and refraction (I8, I13):** Test volumetric light shafts
  (including colored shafts and underwater VL) and water refraction under TAAU
  (`0.75` and `0.50`) and with LoD mods; verify no foreground bleed across
  water edges and no driver warnings on `shadowtex1`.
- **Rough SSR and direct shadows (I10, I11, I14):** Check rough reflections on
  ceilings (`-Y` normals), grazing metals, and `SSR_REFINEMENT_STEPS = 0`;
  check colored-glass penumbra edges and distant SSRT shadows; check histogram
  auto-exposure (`AUTO_EXPOSURE = Histogram`) at bright sky and dark interiors.

## Original field runs

| | |
|---|---|
| Implemented | all 10 values of `GI_DEBUG` |
| Statically verified | `tools/shadercheck/gi_debug_test.py` — 34 assertions: each view reads exactly its documented buffers, `GI_DEBUG_OFF` reads none, each debug image is written only by its owning pass, and neither image is allocated when off |
| Verified in game | `VOXEL_ID` renders the voxel volume correctly — stone terrain appears as palette index 4 (0.25, 0.45, 0.95), air is black. First screenshot pass |
| **Not verified** | that the remaining views read correctly. Screenshots are still needed for Raw/History/Filtered/Hit/Reject/Convergence and for `VOXEL_LIGHT` / `VOXEL_ALBEDO` |

### First field run: the pack failed to load

The first attempt to load this in game did not reach the shaders at all. The
`image.rtgi_hit_img` / `image.rtgi_reject_img` declarations were missing their
pixel-type field, so Iris read the following fields one position to the left,
tried to parse `1.0` as an integer width, and aborted the whole pack:

```
Failed to find pixel type FALSE
java.lang.NumberFormatException: For input string: "1.0"
```

### Second field run: the voxel views flickered

`VOXEL_ID`, `VOXEL_LIGHT` and `VOXEL_ALBEDO` flickered and were hard to tell
apart. Two separate causes:

**1. The flicker was a real bug, and it was mine.** These views reconstruct the
surface position from depth and look up the voxel cell containing it. That
reconstruction passed `handle_jitter = true`, but `final.fsh` runs *after* TAA
has resolved, so its pixel centres are no longer jittered — passing `true`
subtracted the current frame's jitter offset, moving the reconstructed point by
a fraction of a pixel every frame. Harmless for a smooth quantity; fatal for
`floor()`-quantised cell coordinates, where the sample flips between two cells
on alternate frames. All three views shared that path, which is why all three
failed identically. Fixed: `handle_jitter = false`, and the depth fetch and
projection now go through `taau_framebuffer_uv` / `taau_projection_uv` so the
views also stay correct under TAAU.

**2. "Similar across modes" had a mundane explanation.** `VOXEL_ID` paints stone
as palette index 4, which is `(0.25, 0.45, 0.95)` — and the voxelizer remaps
unassigned terrain to stone, so most of a landscape is that one blue. The black
regions are air. `VOXEL_LIGHT` writes `(block_light, sky_light, 0)` and can
therefore **never contain blue**; if you see blue in what should be the light
view, the option has not switched. To make that unambiguous, each view now
stamps a solid 24×24 swatch in the bottom-left corner in a colour unique to that
view, so a screenshot identifies itself:

| View | Swatch |
|---|---|
| Raw | orange |
| History | cyan-blue |
| Filtered | green |
| Hit Source | magenta |
| Direct Emitter Sample | warm gold |
| History Rejected | white |
| Voxel ID | cyan |
| Voxel Light | yellow |
| Voxel Albedo | grey |
| Variance | red-orange |
| Voxel Coverage | light green |
| Accumulated Samples | aqua |
| Reset Reason | bright yellow |
| Filter Convergence | royal blue |

`gi_debug_test.py` asserts all 14 active swatch colours are distinct, since
adding a view by copying an existing branch would otherwise silently give two
views the same identity.

### Third field run: walls still flicker — undiagnosed

Reported after the `handle_jitter` change: flicker *changed* but did not stop;
walls flicker, the carpet floor reads black.

What was checked and ruled out:

| Hypothesis | Verdict |
|---|---|
| `final.vsh` jitters `uv` | **No** — `uv = gl_MultiTexCoord0.xy`, unjittered |
| Something clears the voxel image each frame | **Yes**, but by design: `image.voxel_img` has `clear = true` (field 5), so the volume is rebuilt every frame from the shadow pass |
| My lookup coordinate is the only problem | **No** — both `handle_jitter` values flicker |

The `handle_jitter = false` change has been **reverted**. It was made on
reasoning I had not verified, it contradicted every other depth reconstruction
in the pack (`rtgi_trace`, `rtgi_temporal`, `d3_ao`, and the `DISTANCE_VIEW`
block in `final.fsh` itself all pass `true`), and it did not fix anything.

The remaining likely cause is structural rather than a bug in these views: the
voxel image is cleared every frame and repopulated only by whatever geometry the
shadow pass draws that frame. A view that samples it directly is therefore
showing unfiltered per-frame data, and any frame-to-frame variation in
shadow-pass coverage appears as flicker with nothing to smooth it. That is plan
item B3 (voxel coverage = shadow-pass draws only) and B10 (vertex-stage
voxelization race), both scheduled for Stage 4. **This is a hypothesis, not a
diagnosis** — it has not been confirmed.

Cheap test that would distinguish the two candidates, if you have a moment:

1. Stand perfectly still, don't touch the mouse, and watch one wall for ~10s.
   *Stable* ⇒ the content is fine and something view-dependent is at play
   (B3). *Still flickering* ⇒ content varies per frame with no camera motion
   (B10, the unsynchronised occlusion test in `voxel_update.glsl`).
2. Then rotate the camera slowly. New flicker/streaming ⇒ B3 confirmed.

**Also fixed:** the Hit and Reject views were unreadable binary noise at
`RTGI_RAY_COUNT=2` (each texel is 0/0.5/1 per channel). They are now box-filtered
3×3 for display only. The buffer itself is untouched — this is a viewing aid,
not a change to the data.

Fixed. `properties_lint.py` now validates every `image.*` directive against
Iris's real grammar, so this class of error fails the checks instead of failing
at load.

A second, quieter bug was found in the same review and fixed before re-testing:
the debug images were declared at full resolution while the trace pass only
writes the lower `RTGI_RESOLUTION` fraction of them (`workGroupsRender` is
0.25 / 0.5 / 1.0). Nothing would have failed to load -- the unwritten region
would simply have displayed uninitialised memory. The declarations now sit
inside each `RTGI_RESOLUTION` branch, and the lint re-preprocesses the property
file once per `GI_DEBUG` value specifically so that a size declared only in a
non-default branch is still checked. Worth stating plainly because of how it was missed: **1,287 compiling
cases said nothing about it** — none of them look at `shaders.properties`.

If you hit a load error again, run `python3 tools/shadercheck/properties_lint.py`
first; it reports the offending line number and which field is wrong.

This matters: a view that compiles, reads the correct buffer, and still renders
something unreadable would pass every automated check in this repository.

## The views

### Raw · `GI_DEBUG_RAW`

This frame's traced radiance, before temporal accumulation. Tone-mapped
(Reinhard in linear space, then sRGB).

**Healthy:** visibly noisy at low ray counts. That noise is the input the
temporal and spatial filters exist to remove; a smooth "raw" view means
something upstream is already filtering and the filter chain is doing less work
than you think.

### History · `GI_DEBUG_HISTORY`

The temporally accumulated radiance — whatever the temporal pass wrote this
frame. The pass ping-pongs between two images, so this view reads `rtgi_accum`
on even frames and `rtgi_history` on odd ones, which is exactly what the next
frame will read back.

**Healthy:** markedly smoother than `Raw` while the camera is still. If it looks
identical to `Raw`, accumulation is not happening (check `history_available` in
the History Rejected view).

### Filtered · `GI_DEBUG_FILTERED`

The buffer `deferred4` actually lights surfaces with. This is the view to
compare against `History`: the difference between them is everything the
à-trous filter is doing.

### Hit Source · `GI_DEBUG_HIT`

Per-ray outcome proportions written by `rtgi_trace.csh` (3×3 box-smoothed for readability):

- **Green** — opaque voxel hit
- **Blue** — ray exited the represented voxel volume
- **Amber** — ray hit the per-bounce distance cap
- **Red** — invalid observation (non-finite, step limit, or ray started trapped inside solid geometry)

### Direct Emitter Sample · `GI_DEBUG_EMITTER`

Weighted explicit block-light proposal from the GPU emitter index before `RTGI_MAX_RADIANCE`:

- **Tone-mapped RGB** — visible direct emitter contribution
- **Dark red** — sampled candidate rejected by geometry, reach, or occlusion
- **Black** — no emitter candidate in volume

### History Rejected · `GI_DEBUG_REJECT`

Point-sampled temporal footprint acceptance written by `rtgi_temporal.csh`:

- **Green** — surviving compatible history footprint weight
- **Red** — discarded history footprint weight on visible surfaces
- **Yellow** — partial support (mix of surviving and discarded taps)
- **Black** — sky or uncovered surface

**Healthy:** solid green on a still camera. Panning shows red/yellow bands on newly exposed surfaces tracking disocclusion. Persistent red on static geometry indicates a registration or geometry-gate failure.

### Voxel Coverage · `GI_DEBUG_COVERAGE`

Single-volume voxel coverage at the visible opaque surface:

- **Bright red** — inside volume bounds with a populated voxel record
- **Dark red** — inside volume bounds with no voxel record (air / excluded block)
- **Yellow tint** — within 2 blocks of the horizontal or vertical volume boundary
- **Magenta** — outside the grid-snapped voxel volume (`RT_CLIPMAP_SIZE × min(RT_CLIPMAP_SIZE, 128) × RT_CLIPMAP_SIZE`)

### Voxel ID · `GI_DEBUG_VOXEL_ID`

The voxel at the surface the camera sees, coloured from a 16-entry palette keyed
by block ID, with a fixed palette rather than a hash so that adjacent IDs are
always distinguishable.

- **Black** — air (the volume has no geometry there)
- **Dim white** — a light-only voxel (`block_id == 0`, `block_light > 0`)
- **Magenta** — outside the voxel volume

**Healthy:** solid surfaces are solid colour; there are no black holes inside a
wall. Holes reveal exclusions in `should_voxelize` directly (for example water,
which is deliberately not voxelized).

### Voxel Light · `GI_DEBUG_VOXEL_LIGHT`

- **Tone-mapped emission** — emissive block
- **Red** — block light (0–15 quantised to 0–1)
- **Green** — sky light (0–15 quantised to 0–1)

### Voxel Albedo · `GI_DEBUG_VOXEL_ALBEDO`

The colour the voxel stores, decoded from RGB555 and gamma-encoded.

### Variance · `GI_DEBUG_VARIANCE`

Heatmap of the relative standard error of the temporal mean, computed from the FP32 statistics bank (`rtgi_mean_variance(stats) = V * Q / (1 - Q)`):

- **Blue → Green** — low relative standard error (converged)
- **Yellow → Red** — high relative standard error (fresh or noisy regions)

### Accumulated Samples · `GI_DEBUG_SPP`

History support in ray equivalents (`age * RTGI_RAY_COUNT / RTGI_SPP_CAP`), ramping from dark blue (fresh) to warm gold (at `RTGI_SPP_CAP`).

### Reset Reason · `GI_DEBUG_RESET`

Point-sampled per-texel temporal state diagnostic from `rtgi_state_img` (allocated only when selected):

- **Dark slate** — normal accumulation (`rtgi_reset_none`)
- **Dark grey** — sky
- **Purple** — reprojected off-screen
- **Red** — geometry/material mismatch (disocclusion)
- **Blue** — first-person hand
- **Teal** — uncovered / LoD surface
- **Magenta** — invalid raw observation
- **Light grey** — first frame / incompatible frame epoch
- **Orange** — sustained lighting change confirmed (`rtgi_reset_adaptive`)

### Filter Convergence · `GI_DEBUG_BYPASS`

Visualizes the combined sample-count ramp and relative standard-error gate from the FP32 temporal statistics:

- **Blue** — converged (high sample count and low standard error)
- **Red** — high standard error despite accumulated samples (remaining variance)
- **Grey** — fresh or recently disoccluded surface (low sample count)

## What is not implemented

- **Per-pass GPU timings.** GL timer queries are not exposed to shader packs, so
  use Iris's built-in profiler / RenderDoc / AMD Radeon GPU Profiler instead.

## Capturing reference images

Once per release, with the scenes in [reference_scenes.md](reference_scenes.md):

1. Load the scene, stand still, and let the pack settle for ~128 frames.
2. Set `DEBUG_VIEW = GI Buffers`, then step through the relevant `GI_DEBUG` views.
3. Repeat `History Rejected`, `Reset Reason`, and `Filtered` while panning and strafing.
