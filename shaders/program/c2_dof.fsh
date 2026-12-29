/*
--------------------------------------------------------------------------------

  Photon Shader — Physical 2-Layer Thin-Lens DoF (Pass C / composite2)

  Full-resolution final composite:
    - Preserves 100% razor-sharp full-res detail everywhere inside the focus plane
    - Smoothly blends Far-field polygonal bokeh behind the focus plane
    - Overlays Near-field foreground bokeh (including hand) with smooth alpha

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 scene_color;

/* RENDERTARGETS: 0 */

in vec2 uv;

uniform sampler2D colortex0;  // Sharp full-res HDR scene color
uniform sampler2D colortex13; // BR: Far bokeh, TL: Near bokeh
uniform sampler2D depthtex0;

uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/utility/space_conversion.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);
    ivec2 full_res = textureSize(colortex0, 0);
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));

    vec3 sharp = texelFetch(colortex0, texel, 0).rgb;
    if (any(greaterThanEqual(texel, act_res))) {
        scene_color = sharp;
        return;
    }

    vec2 uv_act = (vec2(texel) + 0.5) / vec2(act_res);
    bool is_sky;
    float z_m = dof_linear_depth_m(depthtex0, texel, uv_act, is_sky);
    float coc = dof_signed_coc_uv(z_m);

    ivec2 half_max, half_res;
    dof_quadrant_sizes(full_res, half_max, half_res);

    vec2 inv_full = vec2(rcp(float(full_res.x)), rcp(float(full_res.y)));
    vec2 sub_min = vec2(0.5) * inv_full;
    vec2 sub_size = vec2(half_res) * inv_full;
    vec2 local_uv = clamp(uv_act * sub_size, sub_min, sub_size - sub_min);

    vec2 far_origin = vec2(float(half_max.x), 0.0) * inv_full;
    vec2 near_origin = vec2(0.0, float(half_max.y)) * inv_full;

    vec4 far_layer = textureLod(colortex13, far_origin + local_uv, 0.0);
    vec4 near_layer = textureLod(colortex13, near_origin + local_uv, 0.0);

    // 1. Blend sharp in-focus image with Far-field polygonal bokeh
    float px_coc = 1.0 / float(max(act_res.y, 1));
    float far_blend = smoothstep(0.45 * px_coc, 2.2 * px_coc, max0(coc)) * clamp01(far_layer.a);
    vec3 color = mix(sharp, far_layer.rgb, far_blend);

    // 2. Composite Near-field foreground bokeh smoothly OVER sharp & far layers
    float near_alpha = clamp01(near_layer.a);
    // Boost near blend cleanly when the center pixel itself is out-of-focus foreground
    float self_near = smoothstep(0.45 * px_coc, 2.2 * px_coc, max0(-coc));
    near_alpha = max(near_alpha, self_near * step(1e-4, near_layer.a));
    color = mix(color, near_layer.rgb, near_alpha);

    scene_color = (any(isnan(color)) || any(isinf(color))) ? sharp : max0(color);
}

#if POSTFX_MODE != POSTFX_MODE_MOVIE
#ifndef DOF
#error "This program should be disabled if Depth of Field is disabled"
#endif
#else
#ifndef CAMERA_DOF
#error "This program should be disabled if Camera DoF is disabled"
#endif
#endif
