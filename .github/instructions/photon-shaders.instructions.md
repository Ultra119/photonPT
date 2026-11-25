---
description: Architectural invariants, Rec.2020 color-space rules, TAAU/LoD/hand coordinate contracts, voxel bit-packing rules, and SVGF reconstruction guidelines for Photon Shader and its Path Tracing pipeline.
applyTo: 'shaders/**'
---

# Photon Path-Tracing Shader Architecture & Pitfalls

Follow [docs/style_guide.md](../../docs/style_guide.md) (`snake_case` functions/variables/files, `PascalCase` structs, `SCREAMING_SNAKE_CASE` macros, 4-space indent) and the invariants below whenever modifying `shaders/**`.

## 1. Working Color Space Is Linear Rec.2020

Photon's entire lighting, atmosphere, sky map (`colortex4`), and post-processing pipeline operates in **linear Rec.2020** (`luminance_weights` aliases `luminance_weights_rec2020` in `shaders/include/utility/color.glsl`). Minecraft textures, vertex tints, and lookup tables are authored in **sRGB (Rec.709 primaries)**.

- Always convert sRGB inputs to linear Rec.2020 before mixing with `light_color`, `sky_map`, or `rtgi` radiance, and always use `luminance_weights` (`luminance_weights_rec2020`) on working-space radiance.
- Never invent ad-hoc saturation sliders or white diffuse floors to fix "neon" bounce colors caused by missing gamut conversion.

```glsl
// WRONG: Linearizes sRGB into Rec.709, then treats it as Rec.2020 laser primaries
vec3 albedo = srgb_eotf_inv(albedo_srgb);
float lum = dot(albedo, vec3(0.2126, 0.7152, 0.0722));

// RIGHT: Linearize sRGB and transform primaries into Rec.2020 working space
vec3 albedo = srgb_eotf_inv(clamp01(albedo_srgb)) * rec709_to_rec2020;
float lum = dot(albedo, luminance_weights);
```

## 2. TAAU & Viewport Coordinate Spaces

Under Temporal Anti-Aliasing & Upscaling (`TAAU`), only the lower-left `[0, taau_render_scale]` subregion of full-res G-buffers and scaled RTGI buffers contains rendered scene data; texels outside that subregion hold zero/stale values.

RTGI uses `rtgi_surface.glsl` for its active rectangles and raster anchors. Point-load guide texels inside the active rectangle and reconstruct from the recorded full pixel center. Reject out-of-range taps so edge samples keep their original weight. Raw raster history uses the exact previous raster jitter recorded by `deferred1_a`.

- **Projection UV** (`[0, 1]` across the rendered camera frustum): pass to `screen_to_view_space(...)`.
- **Framebuffer UV** (`[0, taau_render_scale]`): pass to `uv * view_res` or `uv * target_res`. Convert projection UV -> framebuffer UV via `taau_framebuffer_uv(proj_uv)` and framebuffer UV -> projection UV via `taau_projection_uv(fb_uv)`.
- Never apply `taau_framebuffer_uv` to a UV derived from `texel / target_res` (which is already in framebuffer UV space), and always clamp spatial neighbor texels to `active_res - 1` rather than `target_res - 1`.

```glsl
// WRONG: Double-scales by taau_render_scale and clamps into zeroed border texels
ivec2 n_coord = clamp(texel + offset, ivec2(0), target_res - 1);
vec2 n_uv = (vec2(n_coord) + 0.5) / vec2(target_res);
ivec2 n_full = ivec2(taau_framebuffer_uv(n_uv) * view_res);

// RIGHT: n_uv is already framebuffer UV; clamp to active TAAU region
ivec2 active_res = max(ivec2(1), ivec2(vec2(target_res) * taau_render_scale));
ivec2 n_coord = clamp(texel + offset, ivec2(0), active_res - 1);
vec2 n_uv = (vec2(n_coord) + 0.5) / vec2(target_res);
ivec2 n_full = ivec2(n_uv * view_res);
vec3 n_view = screen_to_view_space(vec3(taau_projection_uv(n_uv), depth), true);
```

## 3. G-Buffer Depth Contracts (`combined_depth_tex` & `fix_hand_depth`)

- **Distant Horizons / Voxy (`LOD_MOD_ACTIVE`):** Vanilla `depthtex1` is `1.0` on all LoD chunks while `combined_depth_tex` (`colortex15`) holds the merged terrain depth. Any lighting pass that treats `depthtex1 >= 1.0` as sky without handling LoD terrain will black out distant shadowed LoD landscapes.
- **First-person hand (`MC_HAND_DEPTH`):** Held items compress depth toward the camera near plane. `rtgi_opaque_depth.glsl` compares Iris's pre-hand `depthtex2` snapshot with `depthtex1`, undoes the depth compression for local shading and gives the hand its own receiver class. Use the real `depthtex2` in these deferred passes. Blocky clouds have a separate named texture.

## 4. Voxel Packing (`imageAtomicMax`) & `block.properties` Alignment

- `voxel_img` is a single-channel `r32ui` 3D image populated via `imageAtomicMax`. Higher bit positions strictly win write races:
  - Keep priority flags (`is_emitter`) above `block_id` so generic terrain (`111u`) or stairs/slabs (`98u..113u`) never overwrite light emitters (`32u..79u`).
  - Within a single block's 6 faces, tie-breaking falls through to the lowest bits; avoid letting bottom/side dirt faces overwrite top biome-tinted grass/nylium faces solely because dirt has a larger blue channel.
- Keep `shaders/block.properties` (`block.10001`..`block.10113`), `voxel_palette.glsl`, and `voxel_update.glsl` strictly synchronized. Generic ID `111u` must continue through `at_midBlock` geometric shape heuristics after the unassigned-ID remap, or unlisted slabs will become full cubes.
- Do not add user options to `settings.glsl` / `shaders.properties` without reading them in shader code and keeping `shaders/lang/` and `tools/shadercheck/properties_lint.py` consistent.

## 5. Physical Path Tracing & ReBLUR Spatio-Temporal Denoising Discipline

- **Fix root causes, never symptoms:** Do not add non-physical bounce multipliers (`pow(albedo, 0.8) * 1.35` clamping >0.69 albedos to `1.0`), screen-space unoccluded bleed passes that duplicate bounce light, or 15-block vanilla `receiver_skylight` gates that zero out world-space rays inside rooms and caves.
- **RNG independence:** Never reuse the same random component `u.x` for both discrete lobe selection (`u.x < p`) and continuous angle sampling without rescaling, and always wrap `frameCounter & 4095` before converting to `float` so quasirandom `r1`/`r2` sequences keep `fp32` mantissa precision over multi-hour sessions.
- **RTGI temporal and display reconstruction (`rtgi_temporal.csh` and `rtgi_filter.csh`)**
  - Temporal owns both FP32 mean and statistics banks. The filters write only their ping-pong display targets. On a frozen guide and history the displayed signal should be invariant over frame parity.
  - Filter A bootstraps uncertainty for young history with a 3×3 kernel. B and C use bounded tangent-plane disks with a fixed orientation. D uses a 3×3 polish. All gathers use the shared symmetric plane and chord tests.
  - Use the centered luminance dispersion and squared weight sum to estimate the variance of the temporal mean. The input observation is the ray-averaged frame, so ray count measures the trace budget while temporal weight describes the estimator's history.
  - Point-load integer guides and read the metric hit distance as a separate field. A path without an opaque hit has a negative distance sentinel.

## 6. Compiling & Validating Shaders Locally

Use `tools/shadercheck/check.py`'s `build(shader_path, stage, defs)` helper to expand `#include`s and Iris uniforms, then validate across `world0` (Overworld), `world-1` (Nether), and `world1` (End). On Windows without `glslang`, `ctypes.windll.opengl32` (`wglCreateContext` + `glCompileShader` for `GL_COMPUTE_SHADER=0x91B9`, `GL_FRAGMENT_SHADER=0x8B30`, `GL_VERTEX_SHADER=0x8B31`) compiles assembled shaders directly against the GPU driver in milliseconds.

## Learnings

- Iris parses compute dispatch directives independently of GLSL constant folding:
  `const ivec3 workGroups = ivec3(16, 8, 16);` works, while
  `const ivec3 workGroups = (level_size + 3) / 4;` does not, even if it compiles.
  After preprocessing, the constructor must contain three integer literals;
  keep each directive on one line. For volume passes, verify the parsed dispatch
  covers all three dimensions, as in `tools/shadercheck/rtgi_emitter_test.py`.
- Temporal change detection compares persistent, spatially supported changes with
  measured frame noise. Replay both an isolated impulse and a continuing change
  when modifying it.
- Camera reprojection handles static receivers. A future terrain motion buffer
  needs previous-minus-current world displacement evaluated at both frame times.
  Apply it to both reprojection and previous-camera geometry validation.
- **Avoid monolithic compute uber-kernels on Wave32/RDNA2 GPUs:** AMD RDNA2
  allocates static VGPRs for the worst-case branch in a compiled binary even
  when that branch is skipped at runtime (`run_di == false` still cost `+0.41 ms`
  until DI and GI spatial passes were compiled separately). Keep `deferred1_a`–
  `deferred1_f` split into focused passes with `local_size_x = 8, local_size_y = 4`
  (32 threads = 1 Wave32 / Warp32).
- **Never duplicate `trace_voxel_segment` across per-lane branches:** Calling
  the DDA loop on both sides of `if (kind == env)` / `else (surface)` serializes
  mixed sky/surface Wave32s back-to-back and starves CU power (`-0.44 ms` and
  `+2.8 W` once unified into one lockstep call in `restir_gi_trace_visibility`).
- **Profile GPU power (W) and VRAM alongside pass ms:** Use
  `tests/gpu_telemetry.py` and `tests/record_bottleneck_run.py` to separate
  memory/L3 bandwidth limits from CU stall / divergence / VGPR occupancy drops.
  The 32 MB `r32ui` voxel grid (`256×128×256`) already fits in RDNA2's 128 MB
  Infinity Cache (`r16ui` gave ~0 ms gain); forest stalls come from static VGPR
  occupancy, SIMT ray divergence, and buried underground emitters triggering
  full-screen octree walks.
