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
- **First-person hand (`MC_HAND_DEPTH`):** Held items compress depth toward the camera near plane. Reconstructing world/scene positions or motion vectors without `fix_hand_depth(depth, is_hand)` places the hand ~5 cm inside the player's head voxel and breaks temporal reprojection while walking.

## 4. Voxel Packing (`imageAtomicMax`) & `block.properties` Alignment

- `voxel_img` is a single-channel `r32ui` 3D image populated via `imageAtomicMax`. Higher bit positions strictly win write races:
  - Keep priority flags (`is_emitter`) above `block_id` so generic terrain (`111u`) or stairs/slabs (`98u..113u`) never overwrite light emitters (`32u..79u`).
  - Within a single block's 6 faces, tie-breaking falls through to the lowest bits; avoid letting bottom/side dirt faces overwrite top biome-tinted grass/nylium faces solely because dirt has a larger blue channel.
- Keep `shaders/block.properties` (`block.10001`..`block.10113`), `voxel_palette.glsl`, and `voxel_update.glsl` strictly synchronized. Run `at_midBlock` geometry shape classification *before* remapping unassigned `block_id == 0u` to generic cube `111u`, or unlisted slabs will become full cubes.
- Do not add user options to `settings.glsl` / `shaders.properties` without reading them in shader code and keeping `shaders/lang/` and `tools/shadercheck/properties_lint.py` consistent.

## 5. Physical Path Tracing & SVGF Denoising Discipline

- **Fix root causes, never symptoms:** Do not add non-physical bounce multipliers (`pow(albedo, 0.8) * 1.35` clamping >0.69 albedos to `1.0`), screen-space unoccluded bleed passes that duplicate bounce light, or 15-block vanilla `receiver_skylight` gates that zero out world-space rays inside rooms and caves.
- **RNG independence:** Never reuse the same random component `u.x` for both discrete lobe selection (`u.x < p`) and continuous angle sampling without rescaling (`u.x / p` vs `(u.x - p) / (1.0 - p)`).
- **SVGF wavelet filtering (`rtgi_filter.csh`):**
  - À-trous passes must progress narrow-to-wide (`1 -> 2 -> 4 -> 8`) while propagating spatially filtered variance across passes.
  - Reject depth discontinuities using tangent-plane distance (`abs(dot(n_view_pos - center_view_pos, center_view_normal))`), never a raw view-space `n_view_pos.z - center_view_pos.z` cutoff (which slices off half the filter kernel on every obliquely viewed flat wall or floor).
  - Clamp bicubic (Catmull-Rom) temporal history taps to bilateral 2x2 neighborhood bounds so negative lobes and zeroed sky texels cannot ring or halo across silhouettes.

## 6. Compiling & Validating Shaders Locally

Use `tools/shadercheck/check.py`'s `build(shader_path, stage, defs)` helper to expand `#include`s and Iris uniforms, then validate across `world0` (Overworld), `world-1` (Nether), and `world1` (End). On Windows without `glslang`, `ctypes.windll.opengl32` (`wglCreateContext` + `glCompileShader` for `GL_COMPUTE_SHADER=0x91B9`, `GL_FRAGMENT_SHADER=0x8B30`, `GL_VERTEX_SHADER=0x8B31`) compiles assembled shaders directly against the GPU driver in milliseconds.
