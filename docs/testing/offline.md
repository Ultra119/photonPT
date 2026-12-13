# Offscreen shader checks

Run from the project root in Linux or WSL. No running game, Viewfinder,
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

Open `after/index.html` locally for an interactive comparison. In WSL use a
fresh output directory under `/mnt/c/` for a gallery to share in Windows.
The gallery copies the reference images and works without a server.
An existing output directory is rejected. For final review use
`--size 960 540 --samples 32` on both runs. A handful of samples is useful
for silhouettes but can leave bright speckle on distant clouds.

With `--verify`, the cloud suite checks 16,384 world points under four
weather states from four camera/biome configurations, including an Iris
origin shift. It checks the cloud-base bounds and fails on any change in
coverage, growth, relative base height or local rain weight at a fixed point.
Use `python3 tests/offline/smoke.py` for a small end-to-end replay test.
It also checks that a comparison with a different camera is rejected.

## Setup on a new machine

Fetch the Git LFS assets under `shaders/image`. Use Python 3.10+ with
Mesa EGL and the DRI software driver. On Ubuntu the packages
are `python3-venv libegl1 libegl-mesa0 libgl1-mesa-dri`.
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
# A custom daylight cross-section and a pack option override.
bash tools/offline/run.sh clouds --only base --time 53400 --weather thunder --camera 0 175 0 100 -12 --fov 100 --define '!CLOUD_SHADOWS' --output "$run/no-shadow"
```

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
the two cloud volumes and the atmosphere LUT. The camera, celestial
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
