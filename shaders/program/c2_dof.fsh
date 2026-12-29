/*
--------------------------------------------------------------------------------

  Photon Shader — Physical 2-Layer Thin-Lens DoF (Pass E / composite2)

  Full-resolution final optical DoF composite:
    - Preserves 100% razor-sharp full-res detail everywhere inside the focus plane
    - Applies Petzval field curvature to full-res CoC blending
    - Smoothly blends Far-field polygonal bokeh & Near-field foreground bokeh
    - On Vulkan Movie mode: composites energy-conserving Full-Res Hybrid Highlight
      Bokeh Splatting (colortex7) cleanly on top
    - Adds subtle wide-open corner MTF softness & asymmetric in-focus Comatic
      Aberration wings on bright corner point lights (night stars, distant lamps)

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 scene_color;

/* RENDERTARGETS: 0 */

in vec2 uv;

uniform sampler2D colortex0;  // Sharp full-res HDR scene color
uniform sampler2D colortex13; // BR: Far bokeh, TL: Near bokeh
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
uniform sampler2D colortex7;  // Full-res Hybrid Highlight Bokeh Splatting
#endif
uniform sampler2D depthtex0;

uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform float aspectRatio;
uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/utility/color.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"

#if POSTFX_MODE == POSTFX_MODE_MOVIE
// Lightweight in-focus corner Comatic Aberration ("seagull/comet" wings on
// bright corner point sources like night stars & distant torches at f/1.4..f/2.8).
vec3 eval_infocus_corner_coma(
    ivec2 texel,
    ivec2 act_res,
    vec2 uv_act,
    vec3 center_rgb,
    float f_stop,
    float coma_str
) {
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    if (coma_str <= 1e-4 || wide_open <= 1e-4) {
        return vec3(0.0);
    }

    vec2 scr_d = (uv_act - 0.5) * 2.0;
    float r_scr = length(scr_d);
    float corner_w = smoothstep(0.40, 1.32, r_scr) * coma_str * wide_open;
    if (corner_w <= 1e-4) {
        return vec3(0.0);
    }

    vec2 r_hat = scr_d / max(r_scr, 1e-4);
    vec2 t_hat = vec2(-r_hat.y, r_hat.x);
    float exposure = camera_get_exposure();
    float center_ev = dot(max0(center_rgb), luminance_weights_rec2020) * exposure;

    // Sample slightly inward (-r_hat) along two symmetric V-wings (+/-24 deg):
    // if a bright star/torch sits just closer to optical center, it throws an
    // asymmetric comatic wing outward onto this corner pixel!
    vec2 d1 = -r_hat * 1.6 + t_hat * 0.72;
    vec2 d2 = -r_hat * 1.6 - t_hat * 0.72;
    vec2 d3 = -r_hat * 3.4 + t_hat * 1.45;
    vec2 d4 = -r_hat * 3.4 - t_hat * 1.45;

    ivec2 max_p = act_res - 1;
    vec3 s1 = max0(texelFetch(colortex0, clamp(texel + ivec2(round(d1)), ivec2(0), max_p), 0).rgb);
    vec3 s2 = max0(texelFetch(colortex0, clamp(texel + ivec2(round(d2)), ivec2(0), max_p), 0).rgb);
    vec3 s3 = max0(texelFetch(colortex0, clamp(texel + ivec2(round(d3)), ivec2(0), max_p), 0).rgb);
    vec3 s4 = max0(texelFetch(colortex0, clamp(texel + ivec2(round(d4)), ivec2(0), max_p), 0).rgb);

    float e1 = max0(dot(s1, luminance_weights_rec2020) * exposure - max(1.65, center_ev * 1.35));
    float e2 = max0(dot(s2, luminance_weights_rec2020) * exposure - max(1.65, center_ev * 1.35));
    float e3 = max0(dot(s3, luminance_weights_rec2020) * exposure - max(1.85, center_ev * 1.45));
    float e4 = max0(dot(s4, luminance_weights_rec2020) * exposure - max(1.85, center_ev * 1.45));

    float cap = 12.0 / max(exposure, 0.05);
    vec3 w_inner = (s1 * clamp01(e1 * 0.35) + s2 * clamp01(e2 * 0.35)) * 0.5;
    vec3 w_outer = (s3 * clamp01(e3 * 0.30) + s4 * clamp01(e4 * 0.30)) * 0.5;
    w_inner = min(w_inner, vec3(cap));
    w_outer = min(w_outer, vec3(cap));

    // Chromatic coma dispersion: warmer inner throat, slightly cooler blue outer tip
    vec3 coma_wing = w_inner * vec3(1.06, 1.00, 0.92) * 0.16
                   + w_outer * vec3(0.86, 0.98, 1.18) * 0.11;
    return coma_wing * corner_w;
}
#endif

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
    float coc = dof_signed_coc_uv_at(z_m, uv_act);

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

    float px_coc = 1.0 / float(max(act_res.y, 1));

    // CoC-safe 3x3 tent post-filter on defocused Far layer (Jimenez SIGGRAPH 2014):
    // combines 9 IGN-rotated prefiltered half-res neighborhoods (9x40 = 360 effective
    // samples!) while tap.a == 0 on sharp/near pixels guarantees ZERO foreground bleed!
    if (coc > 1.2 * px_coc) {
        ivec2 hcenter = clamp(ivec2(uv_act * vec2(half_res)), ivec2(0), half_res - 1);
        ivec2 hmax_c = half_res - 1;
        vec3 f_sum = vec3(0.0);
        float f_wsum = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            float wy = (dy == 0) ? 2.0 : 1.0;
            for (int dx = -1; dx <= 1; ++dx) {
                float w_tent = wy * ((dx == 0) ? 2.0 : 1.0);
                ivec2 hc = clamp(hcenter + ivec2(dx, dy), ivec2(0), hmax_c);
                vec4 ft = texelFetch(colortex13, ivec2(half_max.x + hc.x, hc.y), 0);
                float wt = w_tent * clamp01(ft.a);
                f_sum += ft.rgb * wt;
                f_wsum += wt;
            }
        }
        if (f_wsum > 1e-4) {
            float tent_mix = smoothstep(1.2 * px_coc, 3.5 * px_coc, coc);
            far_layer.rgb = mix(far_layer.rgb, f_sum / f_wsum, tent_mix);
            far_layer.a = max(far_layer.a, clamp01(f_wsum * 0.25));
        }
    }

    // 4-tap bilinear tent (4x4 half-res footprint) on Near layer eliminates Vogel grain
    if (near_layer.a > 1e-3 || coc < -0.5 * px_coc) {
        vec2 duv_h = 0.55 * inv_full;
        vec2 n_min = near_origin + sub_min;
        vec2 n_max = near_origin + sub_size - sub_min;
        vec2 n_uv = near_origin + local_uv;
        vec4 n0 = textureLod(colortex13, clamp(n_uv + vec2(-duv_h.x, -duv_h.y), n_min, n_max), 0.0);
        vec4 n1 = textureLod(colortex13, clamp(n_uv + vec2( duv_h.x, -duv_h.y), n_min, n_max), 0.0);
        vec4 n2 = textureLod(colortex13, clamp(n_uv + vec2(-duv_h.x,  duv_h.y), n_min, n_max), 0.0);
        vec4 n3 = textureLod(colortex13, clamp(n_uv + vec2( duv_h.x,  duv_h.y), n_min, n_max), 0.0);
        vec4 near_tent = 0.25 * (n0 + n1 + n2 + n3);
        near_layer = mix(near_layer, near_tent, 0.85);
    }

    // Subtle wide-open optical MTF corner softness on in-focus detail
    vec3 sharp_opt = sharp;
#if POSTFX_MODE == POSTFX_MODE_MOVIE
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float mtf_str = clamp01(camera_state.eff_mtf_softness);
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    vec2 scr_d = (uv_act - 0.5) * 2.0;
    float r_scr = length(scr_d);
    float mtf_w = mtf_str * wide_open * smoothstep(0.45, 1.35, r_scr) * 0.42;
    if (mtf_w > 1e-3) {
        vec2 inv_act = vec2(rcp(float(act_res.x)), rcp(float(act_res.y)));
        vec2 soft_r = (0.75 + 0.65 * mtf_str) * inv_act * taau_render_scale;
        vec2 uv_tex = (vec2(texel) + 0.5) * inv_full;
        vec2 uv_max = (vec2(act_res) - 0.5) * inv_full;
        vec3 blur_mtf = 0.25 * (
            textureLod(colortex0, clamp(uv_tex + vec2( soft_r.x,  soft_r.y), sub_min, uv_max), 0.0).rgb +
            textureLod(colortex0, clamp(uv_tex + vec2(-soft_r.x,  soft_r.y), sub_min, uv_max), 0.0).rgb +
            textureLod(colortex0, clamp(uv_tex + vec2( soft_r.x, -soft_r.y), sub_min, uv_max), 0.0).rgb +
            textureLod(colortex0, clamp(uv_tex + vec2(-soft_r.x, -soft_r.y), sub_min, uv_max), 0.0).rgb
        );
        sharp_opt = mix(sharp, max0(blur_mtf), mtf_w);
    }
#endif

    // 1. Blend sharp in-focus image with Far-field polygonal bokeh
    float far_blend = smoothstep(0.45 * px_coc, 2.2 * px_coc, max0(coc)) * clamp01(far_layer.a);
    vec3 color = mix(sharp_opt, far_layer.rgb, far_blend);

    // 2. Composite Near-field foreground bokeh smoothly OVER sharp & far layers
    float near_alpha = clamp01(near_layer.a);
    float self_near = smoothstep(0.45 * px_coc, 2.2 * px_coc, max0(-coc));
    near_alpha = max(near_alpha, self_near * step(1e-4, near_layer.a));
    color = mix(color, near_layer.rgb, near_alpha);

#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
    // 3. Add full-resolution energy-conserving Hybrid Highlight Bokeh Splatting
    vec3 splat_rgb = max0(texelFetch(colortex7, texel, 0).rgb);
    color += splat_rgb;
#endif

#if POSTFX_MODE == POSTFX_MODE_MOVIE
    // 4. Add subtle asymmetric in-focus Comatic Aberration on corner stars/lights
    float infocus_gate = 1.0 - smoothstep(0.8 * px_coc, 3.0 * px_coc, abs(coc));
    if (infocus_gate > 1e-3) {
        color += eval_infocus_corner_coma(
            texel, act_res, uv_act, sharp, f_stop, clamp01(camera_state.eff_coma)
        ) * infocus_gate;
    }
#endif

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
