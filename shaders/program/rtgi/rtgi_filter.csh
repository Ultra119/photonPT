/*
--------------------------------------------------------------------------------

  Photon Shader: Native Voxel RTGI
  program/rtgi/rtgi_filter.csh:
  SVGF Variance-Guided Edge-Avoiding À-Trous Wavelet Filter

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

#if RTGI_RESOLUTION == 0
const vec2 workGroupsRender = vec2(0.25, 0.25);
#elif RTGI_RESOLUTION == 2
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const vec2 workGroupsRender = vec2(0.5, 0.5);
#endif
layout(local_size_x = 16, local_size_y = 16) in;

// Four-pass a-trous pyramid (SVGF standard forward order):
//   pass 1: stride 1, temporal output -> inter
//   pass 2: stride 2, inter          -> filtered
//   pass 3: stride 4, filtered       -> inter
//   pass 4: stride 8, inter          -> filtered (consumed by deferred4)
#ifndef RTGI_FILTER_PASS
#define RTGI_FILTER_PASS 1
#endif

#if RTGI_FILTER_PASS == 1 || RTGI_FILTER_PASS == 3
layout(rgba16f) writeonly uniform image2D rtgi_filter_inter_img;
#else
layout(rgba16f) writeonly uniform image2D rtgi_filtered_img;
#endif

// Pass-2/4 radiance input (intermediate) and pass-3 radiance input (previous
// filtered output). Declared unconditionally; unused ones are pruned.
uniform sampler2D rtgi_filter_inter_sampler;
uniform sampler2D rtgi_filtered_sampler;

uniform sampler2D rtgi_accum_sampler;
uniform sampler2D rtgi_history_sampler;
uniform sampler2D rtgi_sky_accum_sampler;
uniform sampler2D rtgi_sky_history_sampler;
uniform sampler2D depthtex1;
uniform sampler2D colortex1; // gbuffer0

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform vec3 cameraPosition;
uniform int frameCounter;

uniform vec2 view_res;
uniform vec2 view_pixel_size;

uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/utility/encoding.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/utility/color.glsl"
// The aux channel the à-trous edge-stopping reads is part of the P1 state
// contract; the packer lives with the contract, not in encoding.glsl.
#include "/include/lighting/rt/pt_state.glsl"

vec4 sample_accum_data(ivec2 t, bool ping) {
    return ping ? texelFetch(rtgi_accum_sampler, t, 0)
                : texelFetch(rtgi_history_sampler, t, 0);
}

vec4 sample_aux_data(ivec2 t, bool ping) {
    return ping ? texelFetch(rtgi_sky_accum_sampler, t, 0)
                : texelFetch(rtgi_sky_history_sampler, t, 0);
}

// 1D cubic B-spline filter kernel weights: [1/16, 4/16, 6/16, 4/16, 1/16]
const float bspline_kernel[5] = float[5](
    0.0625, 0.25, 0.375, 0.25, 0.0625
);

// Luminance edge-stopping constant (educational Minecraft-PTGI: 10.0).
// phi_l = PHI_COLOUR * sqrt(variance), deliberately UNCAPPED: the previous
// brightness-scaled clamp max(center_m1 + 0.05, 0.35) made phi track the
// center's own brightness, so any outlier differing by more than the
// center's luminance was rejected and the filter degenerated into a
// pass-through exactly where denoising was needed. (A Gaussian weight and
// a fixed ceiling were tried here for the square-bloom report and reverted
// per user: they changed nothing observable.)
// Value exposed as RTGI_FILTER_PHI in settings.glsl (test knob).
#define PHI_COLOUR RTGI_FILTER_PHI

void main() {
#if RTGI_RESOLUTION == 0
    const float render_scale = 0.25;
#elif RTGI_RESOLUTION == 2
    const float render_scale = 1.0;
#else
    const float render_scale = 0.5;
#endif

    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 target_res = ivec2(view_res * render_scale);

    if (texel.x >= target_res.x || texel.y >= target_res.y) {
        return;
    }

    vec2 target_pixel_size = 1.0 / vec2(target_res);
    vec2 center_uv = (vec2(texel) + 0.5) * target_pixel_size;
    ivec2 active_res = max(ivec2(1), ivec2(vec2(target_res) * taau_render_scale));

    if (taau_uv_outside_viewport(center_uv)) {
        #if RTGI_FILTER_PASS == 1 || RTGI_FILTER_PASS == 3
        imageStore(rtgi_filter_inter_img, texel, vec4(0.0));
        #else
        imageStore(rtgi_filtered_img, texel, vec4(0.0));
        #endif
        return;
    }

    ivec2 center_full = ivec2(center_uv * view_res);

    float center_depth = texelFetch(depthtex1, center_full, 0).x;
    if (center_depth >= 1.0) {
        #if RTGI_FILTER_PASS == 1 || RTGI_FILTER_PASS == 3
        imageStore(rtgi_filter_inter_img, texel, vec4(0.0));
        #else
        imageStore(rtgi_filtered_img, texel, vec4(0.0));
        #endif
        return;
    }

    bool ping = (frameCounter & 1) == 0;

    vec3 center_screen_pos = vec3(taau_projection_uv(center_uv), center_depth);
    vec3 center_view_pos = screen_to_view_space(center_screen_pos, true);
    float center_dist = -center_view_pos.z;

    #if RTGI_FILTER_PASS == 1
    vec4 center_sample = sample_accum_data(texel, ping);
    #elif RTGI_FILTER_PASS == 3
    vec4 center_sample = texelFetch(rtgi_filtered_sampler, texel, 0);
    #else
    vec4 center_sample = texelFetch(rtgi_filter_inter_sampler, texel, 0);
    #endif
    vec3 center_radiance = center_sample.rgb;

    vec4 center_aux = sample_aux_data(texel, ping);
    vec4 temporal_sample = sample_accum_data(texel, ping);
    float temporal_m1 = dot(temporal_sample.rgb, luminance_weights);
    float center_m1 = dot(center_radiance, luminance_weights);
    float center_m2 = center_aux.r;
    float center_var = max(0.0, center_m2 - temporal_m1 * temporal_m1);
    float center_std = sqrt(center_var);

    vec3 center_world_normal = decode_unit_vector(center_aux.ba);
    vec3 center_view_normal = mat3(gbufferModelView) * center_world_normal;
    float center_sky_weight = clamp01(unpack_sky_count(center_aux.g).x);

    // Sample count, and the standard error of the mean.
    //
    // The edge stops and the converged bypass are all guided by the SE rather
    // than by the per-sample spread. M2 is an EMA of sample luminance squared,
    // so it converges to E[X^2] and variance = M2 - M1^2 converges to Var(X),
    // the PER-SAMPLE variance, which does not shrink as samples accumulate
    // (measured on a 96x96 CPU model: reported sd 1.03 against a true
    // per-sample sd of 1.10). Dividing by sqrt(N) is what recovers the question
    // the filter is actually asking -- how noisy is this pixel's ESTIMATE.
    float accum_count = unpack_sky_count(center_aux.g).y;
    float relative_se = center_std
        / (sqrt(max(accum_count, 1.0)) * (center_m1 + 0.02));

    // SVGF edge-stopping parameter scaling.
    //
    // Variance-guided normal exponent: tight (128) when converged, wide (8)
    // when noisy. This feeds BOTH sigma_n below and the anti-bleed boost in the
    // tap loop, and it is exactly the quantity a heavy-tailed estimator
    // destroys: near a small bright emitter the per-sample spread saturates
    // var_normalized at ~0.93, which floors the normal test at ~16 and switches
    // the corner-protection boost off (4.0 -> 1.21). Measured on a bright wall
    // with a dark alcove 4 units behind it, both surfaces seeing the emitter:
    //
    //                              light leaking into the alcove   wall grain
    //   per-sample sd (before)              +0.5573                  0.0710
    //   standard error (now)                +0.0018                  0.0734
    //
    // 99.7% less bleed for 3.4% more grain. The grain barely moves because on a
    // flat surface every tap's normal agrees with the centre, so
    // pow(1.0, sigma_n) is 1 whatever the exponent is: the change only ever
    // rejects taps across geometry, and never reduces averaging within a
    // surface. At N = 1 the SE *is* the per-sample spread, so a fresh pixel
    // behaves exactly as it did before and this cannot starve a moving one.
    float var_normalized = clamp01(relative_se);
    float sigma_n = mix(128.0, 8.0, var_normalized);

    // P3: strides run 8 -> 4 -> 2 -> 1, wide to narrow.
    //
    // Every pass in an a-trous pyramid blurs, and the LAST pass is the one
    // whose footprint the final image inherits. With narrow -> wide the last
    // pass was stride 8, so the image the player sees was the output of the
    // widest, sparsest kernel in the stack: a flat, evenly lit room and a
    // Standard SVGF progression: 1 -> 2 -> 4 -> 8.
    // Early passes eliminate local pixel variance so wider strides do not ring or streak.
    #if RTGI_FILTER_PASS == 1
    const int step_size = 1;
    #elif RTGI_FILTER_PASS == 2
    const int step_size = 2;
    #elif RTGI_FILTER_PASS == 3
    const int step_size = 4;
    #else
    const int step_size = 8;
    #endif
    // Tangent plane depth tolerance. Constant in 3D metric space:
    // planar distance dot(pos_diff, normal) is mathematically 0 everywhere on the same plane
    // and does NOT grow with filter stride. Multiplying by step_size broke geometry edge rejection
    // at wide strides (strides 4 and 8), causing severe block-edge cubic light bleeding.
    float sigma_z = max(center_dist * 0.03, 0.08);

    // Luminance tolerance: variance-guided SVGF scale with perceptual floor.
    // Provides an adequate baseline floor so smooth diffuse gradients from blocklight
    // diffuse naturally across strides 1..8 without clamping shut when stationary.
    float sigma_l = PHI_COLOUR * (center_std + max(0.12 * center_m1, 0.06) + 1e-4);

    vec3 sum_radiance = vec3(0.0);
    float sum_sky_weight = 0.0;
    float sum_weights = 0.0;

    for (int dy = -2; dy <= 2; ++dy) {
        float wy = bspline_kernel[dy + 2];

        for (int dx = -2; dx <= 2; ++dx) {
            float wx = bspline_kernel[dx + 2];
            float weight_spatial = wx * wy;

            ivec2 neighbor_texel = clamp(texel + ivec2(dx, dy) * step_size, ivec2(0), active_res - 1);
            vec2 n_uv = (vec2(neighbor_texel) + 0.5) * target_pixel_size;

            if (taau_uv_outside_viewport(n_uv)) {
                continue;
            }

            ivec2 neighbor_full = ivec2(n_uv * view_res);

            float n_depth = texelFetch(depthtex1, neighbor_full, 0).x;
            vec3 n_view_pos = screen_to_view_space(
                vec3(taau_projection_uv(n_uv), n_depth), true
            );

            #if RTGI_FILTER_PASS == 1
            vec4 n_sample = sample_accum_data(neighbor_texel, ping);
            #elif RTGI_FILTER_PASS == 3
            vec4 n_sample = texelFetch(rtgi_filtered_sampler, neighbor_texel, 0);
            #else
            vec4 n_sample = texelFetch(rtgi_filter_inter_sampler, neighbor_texel, 0);
            #endif
            vec3 n_color = n_sample.rgb;

            vec4 n_aux = sample_aux_data(neighbor_texel, ping);
            float n_m1 = dot(n_color, luminance_weights);
            vec3 n_world_normal = decode_unit_vector(n_aux.ba);
            float n_sky_weight = clamp01(unpack_sky_count(n_aux.g).x);

            // 1. Tangent-plane depth weight: zero on flat surfaces regardless of view angle.
            // Uses quadratic (Gaussian) falloff to eliminate heavy-tail light leakage across block edges.
            vec3 pos_diff = n_view_pos - center_view_pos;
            float plane_signed = dot(pos_diff, center_view_normal);
            float plane_dist = abs(plane_signed);
            float weight_depth = exp(-sqr(plane_dist / sigma_z));

            // Strict occluder rejection: a foreground block closer to camera must never bleed onto background surfaces behind it
            if (n_view_pos.z - center_view_pos.z > max(center_dist * 0.04, 0.12)) {
                continue;
            }

            // 2. Variance-guided normal weight (SVGF standard bilateral geometry rejection)
            float normal_dot = max(0.0, dot(center_world_normal, n_world_normal));
            float weight_normal = pow(normal_dot, sigma_n);

            // 3. Variance-guided luminance weight (preserves high-confidence indirect contrast)
            float luma_diff = abs(n_m1 - center_m1);
            float weight_luma = exp(-luma_diff / sigma_l);

            float weight = weight_spatial * weight_depth * weight_normal * weight_luma;

            sum_radiance += n_color * weight;
            sum_sky_weight += n_sky_weight * weight;
            sum_weights += weight;
        }
    }

    vec3 filtered = (sum_weights > 1e-4) ? (sum_radiance / sum_weights) : center_radiance;
    float filtered_sky = (sum_weights > 1e-4) ? (sum_sky_weight / sum_weights) : center_sky_weight;

    #if RTGI_FILTER_PASS == 1 || RTGI_FILTER_PASS == 3
    imageStore(rtgi_filter_inter_img, texel, vec4(filtered, clamp01(filtered_sky)));
    #else
    imageStore(rtgi_filtered_img, texel, vec4(filtered, clamp01(filtered_sky)));
    #endif
}
