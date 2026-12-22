# Offscreen shader checks

Run from the project root on Linux. No running game, Viewfinder,
screen capture or shader reload is needed. The runner uses EGL, OpenGL 4.3
compute shaders and the pack assets from the current checkout. It starts
one GL context per run. The default renderer is Mesa software rendering.
Check the actual renderer in `results.json`.

## Quick start

```sh
bash tools/offline/run.sh clouds --list
run=$(mktemp -d)
bash tools/offline/run.sh clouds --only tops base shelf --size 384 216 --samples 6 --output "$run/before"
# Edit the shader and repeat with the same views.
bash tools/offline/run.sh clouds --only tops base shelf --size 384 216 --samples 6 --verify --compare "$run/before" --output "$run/after"
```

Open `after/index.html` locally for an interactive comparison.
The gallery copies the reference images and works without a server.
An existing output directory is rejected. For final review use
`--size 960 540 --samples 32` on both runs. A handful of samples is useful
for silhouettes but can leave bright speckle on distant clouds.

With `--verify`, the cloud suite checks 16,384 world points under four
weather states from four camera/biome configurations, including an Iris
origin shift. It checks the cloud-base bounds and fails on any change in
coverage, growth, relative base height or local rain weight at a fixed point.
The second check bakes the coverage cache again for each of five camera
positions during a frozen thunderstorm. It reads the same world points via
`troposphere_column` in the finest grid. A maximum coverage or growth change
above 0.00002 fails the check. The surrounding grids blend with distance.
Use `python3 tests/offline/smoke.py` for a small end-to-end replay test.
It also checks that a comparison with a different camera is rejected.

## Setup on a new machine

Fetch the Git LFS assets under `shaders/image`. Use Python 3.10+ with
Mesa EGL and the DRI software driver. On Arch Linux the packages are
`python` and `mesa` (on Debian/Ubuntu: `python3-venv libegl1 libegl-mesa0 libgl1-mesa-dri`).
If the system Python lacks the required modules, create an isolated environment.

```sh
python3 -m venv "$HOME/.cache/photon-offline"
"$HOME/.cache/photon-offline/bin/python" -m pip install -r tools/offline/requirements.txt
```

The launcher uses `PHOTON_PYTHON` when set, then this environment, then
`python3`. It never installs packages. Set `LP_NUM_THREADS` to bound CPU
load. Avoid running a software render alongside GPU profiling.

## Reproducible cases

The [cloud scenes](../../tests/offline/clouds.json) specify absolute ticks,
weather and camera XYZ **at eye level**, followed by Minecraft yaw and pitch
in degrees. FOV is horizontal. Use `--only` to select cases, or omit it to
render all. A named scene supplies defaults for overrides.

```sh
# Track one moving front in 5-second steps at normal tick speed.
bash tools/offline/run.sh clouds --only shelf --frames 6 --step 100 --output "$run/sequence"
# Fly past a shadowed tower at fixed world time. Move in blocks per frame.
bash tools/offline/run.sh clouds --only shadow-flight --step 0 --move -0.5 0 -0.09 --frames 48 --size 448 252 --samples 32 --exposure 0.8 --fov 64 --output "$run/flight"
# A custom daylight cross-section and a pack option override.
bash tools/offline/run.sh clouds --only base --time 53400 --weather thunder --camera 0 175 0 100 -12 --fov 100 --define '!CLOUD_SHADOWS' --output "$run/no-shadow"
```

Open the flight gallery and press **Воспроизвести** for a loop at 16 fps.
Scrub to pause on a frame. Repeat with `--compare "$run/flight"` and a
new output directory to inspect the same motion with the comparison slider.
For movement tests, keep `--step 0` to separate camera motion from advection.

Use `--define` repeatedly for shadercheck overrides. To render a saved
checkout, point `SHADER_ROOT` at its `shaders` directory. Both the GLSL and
textures come from that root. Retain `results.json` with the PNGs. It
records the source hash, overrides, renderer, camera, timing, dimensions,
sample count and exposure. Mean opacity is the mean of 1 − transmission
over the frame. RGB deltas compare display values in the range 0–255.
The comparison rejects mismatched scene inputs. Differences are diagnostic,
with no universal pass threshold. Compare the same renderer and review the
actual frames before judging a change.

## Scope and extensions

The cloud adapter resolves the pack with `tools/shadercheck/check.py` and
reuses the daytime lighting setup from `deferred1.vsh`, coverage map, shadow
march, filter and `draw_clouds` in a compute shader. It binds noise.png,
the two cloud volumes, STBN slice zero and the atmosphere LUT. The adapter
matches the pack's RGBA8 or RGBA16 UNORM cache precision. Each image starts
the same per-pixel sample sequence and averages it without history. The camera, celestial
directions, local biome values, wetness and lighting uniforms are synthetic.
Wetness follows the selected precipitation immediately. Fixed exposure and
a simple display transform make comparisons repeatable. There is no terrain,
rain geometry, view history, TAA, crepuscular ray pass or final game grading.
Use live captures for those effects, Iris compatibility and performance.

To add a pass, create a module alongside [clouds.py](../../tools/offline/clouds.py)
and register its name in `SUITES` in [__main__.py](../../tools/offline/__main__.py).
Provide `source(defines)` returning a GLSL 430 compute program,
`Suite(renderer).verify()` returning a JSON-compatible summary, and
`Suite(renderer).render(scene)` returning a finite H×W×4 array in top-down
order. RGB is display color and alpha is opacity in [0, 1]. Reuse
[runtime.py](../../tools/offline/runtime.py) for texture units, matrices
and SSBO readback. `dispatch` rounds up to 64 invocations, so guard extra
indices. Add `tests/offline/<suite>.json` with unique names, weather, time
and camera. Keep pass-specific inputs in the adapter. Reuse the pack's GLSL
instead of copying shader algorithms into tests. Run the suite twice on
the same checkout to confirm identical frames, then test a known change.

## Cloud calibration and live comparisons

Run the eight fixed views in [scenes.py](../../tools/cloud_eval/scenes.py)
on a hardware EGL context. Keep the image size and RT sample count fixed
when comparing slopes. The PT reference uses HG+Draine single scattering
and a similarity approximation for multiple scattering. It shares the
density and aerial perspective code with the pack. The 256-step render
measures sensitivity to the view and light marches. Both omit terrain
and temporal reconstruction.

```sh
export PHOTON_GPU=1 SHADER_ROOT="$PWD/shaders" NO_INJECT=shadowtex0
py="${PHOTON_PYTHON:-$HOME/.cache/photon-offline/bin/python}"
"$py" tools/cloud_eval/eval.py --tag current --pt-spp 384 --rt-spp 16 --hs-spp 4
```

The two precipitation views use at least 512 PT samples. The cache key
covers resolved PT code, assets and scene parameters. Use `--force-pt`
to refresh the cache even with an unchanged key. For an explicit tuning
run, the following command performs 96 evaluations and updates
`best_params.json` and `optimize_summary.json`.

```sh
"$py" tools/cloud_eval/optimize.py --phase AB --pt-spp 384 --rt-spp 12 \
    --budget-a 48 --budget-b 26 --budget-polish 22
```

AB operates on an in-memory shader. Apply accepted `opt_*` values to the
corresponding `cloud_*` constants in `clouds/common.glsl`, then run the
evaluation again on the pack. The report includes these diagnostic views.

* `base_chroma` compares the darkest 35% of solid cloud pixels in the
  three daytime views. Negative shifts in Lab b* indicate bluer shadows.
  The views provide a distance proxy, not a per-pixel depth segmentation.
* `base_texture` measures the mean absolute difference in display luma
  from the four axial neighbours at 1, 4 and 10 pixels. All five pixels
  must exceed 98.5% opacity. Correlations at an offset of 64 pixels in X
  and Y reveal repetition of the noise tile. Missing correlations mean
  insufficient pairs or constant shading. Keep resolution and samples
  fixed, and inspect the silhouettes separately. The offline cloud
  suite includes `overhead`, `zenith` and `storm-ridge` for this check.
* `rain_horizon` looks toward the sun in thunder. The open fraction counts
  rays with opacity below 0.70 from 0 to 3 degrees above the horizon.
* `fly_at_base` uses eye altitude in blocks. Stage 8 reads the current
  weather-dependent shell and mean LCL from GLSL. At the default scale
  40 atmospheric metres correspond to four blocks. Also check the LCL
  itself in-game, since the numerical shell begins well below the vapour.

For live performance, freeze ticks and keep time, weather, position,
orientation, FOV and render target fixed. Let the checkerboard history
settle before sampling. Check which passes Viewfinder reports. A sum of
per-pass medians excludes any unreported work. An isolated GPU timer
around stage 3 measures just the offscreen cloud dispatch with cached
coverage and shadows.

### Checking cloud march changes

Keep a copy of the current `shaders/` tree before tuning, including any
uncommitted changes. Use `SHADER_ROOT` to render both versions. For direct
comparisons use identical scene inputs and sample counts. Measure SSIM and
Lab ΔE on the union of cloud pixels (opacity above 0.15 in either image).
Also check `base_texture` in `zenith` and `overhead` for noise in the solid
underside. A small full-frame error can hide a change on the sunlit rim.

The horizon step slider also selects the fine march budget. The standard
profiles use the following values. Override the cloud defines from the
profile together when testing the offline renderer. Changing `--size`
alone only changes the number of rays.

| Profile | Horizon steps | Fine steps per ray | Second detail octave |
| --- | ---: | ---: | --- |
| Low | 22 | 14 | Off |
| Medium | 24 | 14 | Fades from 2 to 4 km |
| High / Ultra | 28 | 14–18 | Reference falloff, attenuated inside opaque clouds |
| Screenshot | 48 | 48 | Original reference field |

High and Ultra use up to four additional fine steps when the light is low
and the weather is clear. The reference falloff starts at 2.8 km and ends
at 7 km from the local shell origin.

The offline PT and 256-step oracle retain the original detail field,
independent of the view ray's accumulated transmission. This makes the
error from the cheaper real-time detail selection visible to both checks.
Time stage 3 with the full pack defaults, one sample per pixel and no
readback inside the GPU query. Warm up each compiled version, alternate
their order within each scene, then average the per-scene medians.
