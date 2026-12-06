// 2-pass variance-guided joint-bilateral À-Trous spatial shadow denoiser.
//   SHADOW_FILTER_PASS == 1 (deferred3_f): stride 2, reads temporal history -> writes spatial_a
//   SHADOW_FILTER_PASS == 2 (deferred3_g): stride 1, reads spatial_a -> writes final output

#include "/include/global.glsl"

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 8) in;

#ifndef SHADOW_FILTER_PASS
#define SHADOW_FILTER_PASS 1
#endif

uniform sampler2D depthtex1;
uniform mat4 gbufferModelView;
uniform mat4 gbufferProjectionInverse;
uniform int frameCounter;
uniform vec2 taa_offset;

#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/shadows/shadow_denoise.glsl"

const float gauss3_kernel[3] = float[3](0.25, 0.5, 0.25);

vec3 shadow_filter_view_pos(ivec2 tap, ivec2 full_size, vec2 jitter, float linear_z) {
    vec2 screen_xy = (vec2(tap) + 0.5) / vec2(full_size);
    vec2 ndc_xy = screen_xy * 2.0 - 1.0 - jitter;
    return vec3(
        ndc_xy.x * gbufferProjectionInverse[0].x + gbufferProjectionInverse[3].x,
        ndc_xy.y * gbufferProjectionInverse[1].y + gbufferProjectionInverse[3].y,
        -1.0
    ) * linear_z;
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = rtgi_active_size(full_size);
    if (!rtgi_in_bounds(texel, full_active)) {
        return;
    }

    int bank = frameCounter & 1;
    ShadowHistorySample center_hist = shadow_load_history(texel, full_size, bank);

#if SHADOW_FILTER_PASS == 1
    vec3 center_shadow = center_hist.shadow;
    float center_luma = shadow_luma(center_shadow);
    float center_var = max0(center_hist.m2 - center_luma * center_luma);
#else
    vec4 center_a = shadow_load_spatial_a(texel, full_size);
    vec3 center_shadow = center_a.rgb;
    float center_luma = shadow_luma(center_shadow);
    float center_var = max0(center_a.a);
#endif

    // Early-out for sky, hand, deep umbra, open sunlight, and crisp contact
    // corners with negligible variance (0 neighbor reads).
    if (center_hist.age <= 0.0 || center_hist.linear_z <= 0.0 || center_var < 1e-4) {
#if SHADOW_FILTER_PASS == 1
        shadow_store_spatial_a(texel, full_size, center_shadow, center_var);
#else
        shadow_store_output(texel, full_size, center_shadow, center_hist.sss_depth);
#endif
        return;
    }

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 center_normal = decode_unit_vector(unpack_unorm_2x8(center_hist.normal_code));
    vec3 center_normal_view = mat3(gbufferModelView) * center_normal;
    vec3 center_view = shadow_filter_view_pos(texel, full_size, jitter, center_hist.linear_z);

#if SHADOW_FILTER_PASS == 1
    const int stride = 3;
    const float phi_luma = 4.0;
#else
    const int stride = 1;
    const float phi_luma = 2.5;
#endif

    float pixel_footprint = max(
        center_hist.linear_z * 2.0 * abs(gbufferProjectionInverse[1].y)
            / float(max(full_active.y, 1)),
        0.005
    );
    float plane_tol = max(0.03, 1.75 * pixel_footprint * float(stride));
    float sigma_l = sqrt(max(center_var, 1e-5));
    float luma_denom = rcp(max(phi_luma * sigma_l, 0.015));

    vec3 shadow_sum = vec3(0.0);
    float var_sum = 0.0;
    float w_sum = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        float ky = gauss3_kernel[dy + 1];
        for (int dx = -1; dx <= 1; ++dx) {
            float k = ky * gauss3_kernel[dx + 1];
            ivec2 tap = texel + ivec2(dx, dy) * stride;
            if (!rtgi_in_bounds(tap, full_active)) {
                continue;
            }

            if (dx == 0 && dy == 0) {
                shadow_sum += k * center_shadow;
                var_sum += (k * k) * center_var;
                w_sum += k;
                continue;
            }

            ShadowHistorySample tap_hist = shadow_load_history(tap, full_size, bank);
            if (tap_hist.age <= 0.0 || tap_hist.linear_z <= 0.0) {
                continue;
            }

            vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_hist.normal_code));
            float n_dot = dot(center_normal, tap_normal);
            if (n_dot < 0.85) {
                continue;
            }
            float w_n = pow(n_dot, 32.0);

            vec3 tap_view = shadow_filter_view_pos(tap, full_size, jitter, tap_hist.linear_z);
            float plane_dist = abs(dot(tap_view - center_view, center_normal_view));
            float w_z = exp(-plane_dist / plane_tol);

#if SHADOW_FILTER_PASS == 1
            vec3 tap_shadow = tap_hist.shadow;
            float tap_luma = shadow_luma(tap_shadow);
            float tap_var = max0(tap_hist.m2 - tap_luma * tap_luma);
#else
            vec4 tap_a = shadow_load_spatial_a(tap, full_size);
            vec3 tap_shadow = tap_a.rgb;
            float tap_luma = shadow_luma(tap_shadow);
            float tap_var = max0(tap_a.a);
#endif

            float w_l = exp(-abs(tap_luma - center_luma) * luma_denom);
            float w = k * w_n * w_z * w_l;

            shadow_sum += w * tap_shadow;
            var_sum += (w * w) * tap_var;
            w_sum += w;
        }
    }

    float inv_w = rcp(max(w_sum, eps));
    vec3 out_shadow = shadow_sum * inv_w;
    float out_var = var_sum * (inv_w * inv_w);

#if SHADOW_FILTER_PASS == 1
    shadow_store_spatial_a(texel, full_size, out_shadow, out_var);
#else
    shadow_store_output(texel, full_size, out_shadow, center_hist.sss_depth);
#endif
}
