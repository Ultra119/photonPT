// Display-only RTGI reconstruction via 4-pass variance-guided multi-scale
// à-trous wavelet filtering. Temporal history is read-only here.

#include "/include/global.glsl"

#if RTGI_RESOLUTION == 0
const vec2 workGroupsRender = vec2(0.25, 0.25);
#elif RTGI_RESOLUTION == 2
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const vec2 workGroupsRender = vec2(0.5, 0.5);
#endif
layout(local_size_x = 8, local_size_y = 4) in;

#ifndef RTGI_FILTER_PASS
#define RTGI_FILTER_PASS 1
#endif

#if RTGI_FILTER_PASS == 1 || RTGI_FILTER_PASS == 3
#if GI_DEBUG == GI_DEBUG_RAW
layout(rgba16f) writeonly uniform image2D rtgi_filter_inter_img;
#define filter_output rtgi_filter_inter_img
#else
layout(rgba16f) writeonly uniform image2D rtgi_raw_img;
#define filter_output rtgi_raw_img
#endif
#else
layout(rgba16f) writeonly uniform image2D rtgi_filtered_img;
#define filter_output rtgi_filtered_img
#endif

#if RTGI_FILTER_PASS == 1
uniform sampler2D rtgi_accum_sampler;
uniform sampler2D rtgi_history_sampler;
uniform sampler2D rtgi_stats_even_sampler;
uniform sampler2D rtgi_stats_odd_sampler;
#elif RTGI_FILTER_PASS == 3
uniform sampler2D rtgi_filtered_sampler;
#else
#if GI_DEBUG == GI_DEBUG_RAW
uniform sampler2D rtgi_filter_inter_sampler;
#define filter_inter_sampler rtgi_filter_inter_sampler
#else
uniform sampler2D rtgi_raw_sampler;
#define filter_inter_sampler rtgi_raw_sampler
#endif
#endif

uniform usampler2D rtgi_frame_state_sampler;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;

uniform mat4 gbufferModelView;
uniform mat4 gbufferProjection;
uniform int frameCounter;

#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/utility/color.glsl"

const vec4 no_filter_sample = vec4(0.0, 0.0, 0.0, -1.0);

float rtgi_gauss3_weight(ivec2 offset) {
    // Center (1,1) is excluded; cardinal neighbors have 0.5*0.25 = 0.125, corners 0.25*0.25 = 0.0625.
    return (offset.x == 1 || offset.y == 1) ? 0.125 : 0.0625;
}

vec4 read_filter_input(ivec2 texel, bool even, out float age) {
#if RTGI_FILTER_PASS == 1
    vec4 stats = even ? texelFetch(rtgi_stats_even_sampler, texel, 0)
                      : texelFetch(rtgi_stats_odd_sampler, texel, 0);
    age = stats.z;
    if (age < 1.0) {
        return no_filter_sample;
    }
    vec3 mean = even ? texelFetch(rtgi_accum_sampler, texel, 0).rgb
                     : texelFetch(rtgi_history_sampler, texel, 0).rgb;
    return vec4(mean, sqrt(rtgi_mean_variance(stats)));
#else
    age = 0.0;
#if RTGI_FILTER_PASS == 3
    return texelFetch(rtgi_filtered_sampler, texel, 0);
#else
    return texelFetch(filter_inter_sampler, texel, 0);
#endif
#endif
}

// Wide-to-narrow à-trous strides (8 -> 4 -> 2 -> 1): dense stride-1 polish last
// removes 8-texel corner stepping bands and wide-pass footprint seams.
int rtgi_atrous_step() {
#if RTGI_FILTER_PASS == 1
    #if RTGI_RESOLUTION == 0
    return 4;
    #else
    return 8;
    #endif
#elif RTGI_FILTER_PASS == 2
    return 4;
#elif RTGI_FILTER_PASS == 3
    return 2;
#else
    return 1;
#endif
}

float rtgi_tap_geom_weight(
    ivec2 tap,
    bool even,
    uint material,
    RtgiGrid grid,
    vec2 jitter,
    vec3 center_view,
    vec3 normal,
    float footprint,
    float max_chord,
    float inv_world_sigma_sq,
    bool is_foliage,
    float foliage_max_dist
) {
    uvec4 tap_guide = even ? texelFetch(rtgi_guide_even_sampler, tap, 0)
                           : texelFetch(rtgi_guide_odd_sampler, tap, 0);
    vec3 tap_view = vec3(0.0);
    if (!rtgi_guide_matches(tap_guide, material)
        || !rtgi_view_from_guide(tap_guide, grid.full_size, jitter, gbufferProjection, tap_view)) {
        return 0.0;
    }
    vec3 tap_normal = mat3(gbufferModelView) * rtgi_guide_normal(tap_guide);
    vec3 delta_view = tap_view - center_view;
    return is_foliage
        ? rtgi_foliage_weight(delta_view, normal, tap_normal, material, foliage_max_dist)
        : rtgi_geometry_weight(delta_view, normal, tap_normal, footprint, max_chord)
            * exp(-dot(delta_view, delta_view) * inv_world_sigma_sq);
}

float rtgi_get_tg(vec4 tg03, vec4 tg47, int k) {
    return (k < 4)
        ? ((k < 2) ? ((k == 0) ? tg03.x : tg03.y) : ((k == 2) ? tg03.z : tg03.w))
        : ((k < 6) ? ((k == 4) ? tg47.x : tg47.y) : ((k == 6) ? tg47.z : tg47.w));
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(filter_output);
    if (!rtgi_in_bounds(texel, size)) {
        return;
    }

    int bank = frameCounter & 1;
    bool even = bank == 0;
    uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, bank), 0);
    uvec4 gi_layout = texelFetch(rtgi_frame_state_sampler, ivec2(2, bank), 0);
    ivec2 active_size = (gi_layout.z > 0u && gi_layout.w > 0u)
        ? min(ivec2(gi_layout.zw), size)
        : rtgi_gi_active_size(ivec2(full_layout.xy), size);
    if (!rtgi_in_bounds(texel, active_size)) {
        imageStore(filter_output, texel, no_filter_sample);
        return;
    }

    float age;
    vec4 center = read_filter_input(texel, even, age);
    bool missing_center = center.a < 0.0;
    float center_y = missing_center ? 0.0 : dot(center.rgb, luminance_weights);
#if RTGI_FILTER_PASS != 1
    if (missing_center) {
        imageStore(filter_output, texel, no_filter_sample);
        return;
    }
#endif

    uvec4 guide = even ? texelFetch(rtgi_guide_even_sampler, texel, 0)
                       : texelFetch(rtgi_guide_odd_sampler, texel, 0);
    uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, bank), 0);
    RtgiGrid grid = RtgiGrid(ivec2(full_layout.xy), ivec2(full_layout.zw), active_size);
    vec2 jitter = uintBitsToFloat(frame.zw);
    vec3 center_view;
    if (!rtgi_view_from_guide(guide, grid.full_size, jitter, gbufferProjection, center_view)) {
        imageStore(filter_output, texel, no_filter_sample);
        return;
    }
    uint material = rtgi_guide_material(guide);
    bool is_foliage = rtgi_is_foliage(material);
    vec3 normal = mat3(gbufferModelView) * rtgi_guide_normal(guide);
    float footprint = rtgi_view_footprint(-center_view.z, grid.gi_active, gbufferProjection);
    float grazing = max(abs(dot(normal, normalize(center_view))), 0.02);

    int base_step = rtgi_atrous_step();
    // Bound wide strides in world blocks for sharp close corners, scaling gently
    // with distance and squashing along foreshortened oblique axes so grazing
    // slopes keep isotropic world-space support without 1D streaking or wide blobs.
    float depth_m = max(-center_view.z, 0.0);
    vec2 axis_scale = inversesqrt(vec2(1.0) + sqr(normal.xy / grazing));
#if RTGI_FILTER_PASS == 1
    float young_hint = missing_center ? 1.0 : (1.0 - smoothstep(2.0, 12.0, age));
    float max_world_step = min(mix(0.22, 0.35, young_hint) + 0.012 * depth_m, 0.75);
    ivec2 step_px = is_foliage
        ? ivec2(base_step)
        : clamp(ivec2(round((max_world_step / max(footprint, 1e-4)) * axis_scale)),
                ivec2(1), ivec2(base_step));
#elif RTGI_FILTER_PASS == 2
    float max_world_step = min(0.12 + 0.006 * depth_m, 0.42);
    ivec2 step_px = is_foliage
        ? ivec2(base_step)
        : clamp(ivec2(round((max_world_step / max(footprint, 1e-4)) * axis_scale)),
                ivec2(1), ivec2(base_step));
#elif RTGI_FILTER_PASS == 3
    float max_world_step = min(0.06 + 0.003 * depth_m, 0.22);
    ivec2 step_px = is_foliage
        ? ivec2(base_step)
        : clamp(ivec2(round((max_world_step / max(footprint, 1e-4)) * axis_scale)),
                ivec2(1), ivec2(base_step));
#else
    float max_world_step = min(0.04 + 0.002 * depth_m, 0.14);
    ivec2 step_px = ivec2(1);
#endif
    float world_sigma = max(0.24, 1.8 * max_world_step);
    float inv_world_sigma_sq = 1.0 / sqr(world_sigma);
    float max_chord = min(1.5, 0.25 + 2.5 * max_world_step);
    float foliage_max_dist = min(1.5, 0.40 + 0.35 * float(base_step) * footprint);

#if RTGI_FILTER_PASS == 1
    // Pass 1 computes 3x3 same-surface spatial variance using scalar registers
    // so passes 2-4 avoid underestimated temporal variance.
    f16vec4 tv0 = f16vec4(no_filter_sample), tv1 = f16vec4(no_filter_sample);
    f16vec4 tv2 = f16vec4(no_filter_sample), tv3 = f16vec4(no_filter_sample);
    f16vec4 tv4 = f16vec4(no_filter_sample), tv5 = f16vec4(no_filter_sample);
    f16vec4 tv6 = f16vec4(no_filter_sample), tv7 = f16vec4(no_filter_sample);
    vec4 tg03 = vec4(0.0);
    vec4 tg47 = vec4(0.0);
    float mom_w = missing_center ? 0.0 : 0.25;
    float mom_y = missing_center ? 0.0 : 0.25 * center_y;
    float mom_y2 = missing_center ? 0.0 : 0.25 * sqr(center_y);
    float nbr_se_sum = missing_center ? 0.0 : 0.25 * center.a;
    float nbr_w_sum = 0.0;
    float nbr_y_sum = 0.0;
    float nbr_max1_y = 0.0;
    float nbr_max2_y = 0.0;
    int nbr_valid_cnt = 0;
    uint oob_mask = 0u;

    for (int k = 0; k < 8; ++k) {
        int index = k + int(k >= 4);
        ivec2 offset = ivec2(index % 3, index / 3);
        ivec2 tap = texel + (offset - 1) * step_px;
        if (!rtgi_in_bounds(tap, active_size)) {
            oob_mask |= (1u << uint(k));
            continue;
        }
        float geom_w = rtgi_tap_geom_weight(
            tap, even, material, grid, jitter, center_view, normal,
            footprint, max_chord, inv_world_sigma_sq, is_foliage, foliage_max_dist
        );
        float gw = rtgi_gauss3_weight(offset) * geom_w;
        if (gw <= 0.0) {
            continue;
        }
        float tap_age = 0.0;
        vec4 sv = read_filter_input(tap, even, tap_age);
        if (sv.a < 0.0) {
            continue;
        }
        float sy = dot(sv.rgb, luminance_weights);
        f16vec4 sv16 = f16vec4(min(sv.rgb, vec3(65504.0)), min(sv.a, 65504.0));
        if (k == 0) { tv0 = sv16; tg03.x = gw; }
        else if (k == 1) { tv1 = sv16; tg03.y = gw; }
        else if (k == 2) { tv2 = sv16; tg03.z = gw; }
        else if (k == 3) { tv3 = sv16; tg03.w = gw; }
        else if (k == 4) { tv4 = sv16; tg47.x = gw; }
        else if (k == 5) { tv5 = sv16; tg47.y = gw; }
        else if (k == 6) { tv6 = sv16; tg47.z = gw; }
        else { tv7 = sv16; tg47.w = gw; }
        nbr_w_sum += gw;
        nbr_y_sum += gw * sy;
        ++nbr_valid_cnt;
        if (sy > nbr_max1_y) {
            nbr_max2_y = nbr_max1_y;
            nbr_max1_y = sy;
        } else if (sy > nbr_max2_y) {
            nbr_max2_y = sy;
        }
        mom_w += gw;
        mom_y += gw * sy;
        mom_y2 += gw * sqr(sy);
        nbr_se_sum += gw * sv.a;
    }

    if (mom_w <= 0.0) {
        imageStore(filter_output, texel, no_filter_sample);
        return;
    }

    // 3x3 coplanar despeckle via 2nd-largest neighbor (when >= 3 exist) so paired
    // speckles cannot protect each other while real edges stay intact.
    float nbr_mean_y = nbr_w_sum > 1e-4 ? (nbr_y_sum / nbr_w_sum) : center_y;
    float ref_max_y = nbr_valid_cnt >= 3 ? nbr_max2_y : nbr_max1_y;
    if (!missing_center && nbr_w_sum > 0.10) {
#if (defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI) || defined RTGI_RESTIR_GI
        float ff_cap = max(ref_max_y * 1.25, nbr_mean_y * 1.85) + 0.004;
#else
        float ff_cap = max(ref_max_y * 2.0, nbr_mean_y * 3.0) + 0.04;
#endif
        if (center_y > ff_cap) {
            float old_y = center_y;
            center.rgb *= ff_cap / max(old_y, 1e-5);
            center_y = ff_cap;
            mom_y += 0.25 * (center_y - old_y);
            mom_y2 += 0.25 * (sqr(center_y) - sqr(old_y));
        }
    }

    float local_mean = mom_y / mom_w;
    float local_var = max(0.0, mom_y2 / mom_w - sqr(local_mean));
    float spatial_se = sqrt(local_var / max(age, 1.0));
    float young_factor = missing_center ? 1.0 : (1.0 - smoothstep(2.0, 12.0, age));
    float young_prior = (0.22 * local_mean + 0.003) * inversesqrt(max(age, 1.0)) * young_factor;
    // Gate wide spatial variance to young/disoccluded texels to preserve sharp
    // shadow edges, keeping a small SE floor so zero-variance corners stay smooth.
    float spatial_se_gate = (0.85 * young_factor) * spatial_se;
    float nbr_se_avg = nbr_se_sum / mom_w;
    float smooth_center_se = missing_center
        ? max(nbr_se_avg, 0.25 * local_mean + 0.05)
        : max(max(center.a, max(mix(0.15, 0.55, young_factor) * nbr_se_avg, young_prior)),
              spatial_se_gate);

    vec3 sum_rgb = missing_center ? vec3(0.0) : 0.25 * center.rgb;
    float sum_w = missing_center ? 0.0 : 0.25;
    float sum_w2_var = missing_center ? 0.0 : sqr(0.25) * sqr(smooth_center_se);
    float sum_w_var = missing_center ? 0.0 : 0.25 * sqr(smooth_center_se);

#if (defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI) || defined RTGI_RESTIR_GI
    float tap_ff_cap = max(max(center_y, ref_max_y) * 1.65, nbr_mean_y * 2.0) + 0.010;
#else
    float tap_ff_cap = max(max(center_y, ref_max_y) * 2.5, nbr_mean_y * 3.5) + 0.08;
#endif
    for (int k = 0; k < 8; ++k) {
        float gw = rtgi_get_tg(tg03, tg47, k);
        if (gw <= 0.0) {
            continue;
        }
        vec4 sv = vec4(
            (k == 0) ? tv0 : ((k == 1) ? tv1 : ((k == 2) ? tv2 : ((k == 3) ? tv3
          : ((k == 4) ? tv4 : ((k == 5) ? tv5 : ((k == 6) ? tv6 : tv7))))))
        );
        float sy = dot(sv.rgb, luminance_weights);
        if (!missing_center && nbr_w_sum > 0.20 && sy > tap_ff_cap) {
            sv.rgb *= tap_ff_cap / max(sy, 1e-5);
            sy = tap_ff_cap;
        }
        float w = gw;
        if (!missing_center && !is_foliage) {
            int opp = 7 - k;
            if (((oob_mask >> uint(opp)) & 1u) == 0u) {
                float sym = clamp01(rtgi_get_tg(tg03, tg47, opp) / max(gw, 1e-4));
                // Gently damp one-sided wide-stride pulls perpendicular to 90-degree
                // inner corners without starving the corner band down to 0 or
                // toggling 0<->1 when TAA jitter flips an adjacent corner anchor.
                w *= mix(mix(0.20, 0.45, young_factor), 1.0, sym);
            }
        }
        float sv_se = max(sv.a, spatial_se_gate);
        if (!missing_center) {
            float delta = abs(sy - center_y);
            float edge_se = mix(smooth_center_se,
                                0.5 * (smooth_center_se + sv_se),
                                0.15 + 0.50 * young_factor);
            float phi_wide = mix(0.55, 1.0, young_factor) * RTGI_FILTER_PHI;
            float luma_scale = phi_wide * edge_se
                + 0.002 + 0.045 * min(center_y, sy)
                + 1.5 * young_factor * spatial_se;
            w *= exp(-delta / max(luma_scale, 1e-5));
        }
        sum_rgb += w * sv.rgb;
        sum_w += w;
        sum_w2_var += sqr(w) * sqr(sv_se);
        sum_w_var += w * sqr(sv_se);
    }

    if (sum_w <= 0.0) {
        imageStore(filter_output, texel, no_filter_sample);
        return;
    }
    vec3 out_rgb = sum_rgb / sum_w;
    // Conservative variance propagation accounting for correlated ReSTIR taps,
    // floored by the young/spatial uncertainty bootstrap for passes 2-4.
    float prop_var = mix(sum_w2_var / sqr(sum_w), sum_w_var / sum_w, 0.70);
    float out_se = max(sqrt(max(prop_var, 0.0)), max(young_prior, spatial_se_gate));
    vec4 result = vec4(out_rgb, out_se);
#else
#if RTGI_FILTER_PASS == 4
    // Final dense 3x3 polish pass: clamp any isolated 1-texel bright outlier
    f16vec4 tv0 = f16vec4(no_filter_sample), tv1 = f16vec4(no_filter_sample);
    f16vec4 tv2 = f16vec4(no_filter_sample), tv3 = f16vec4(no_filter_sample);
    f16vec4 tv4 = f16vec4(no_filter_sample), tv5 = f16vec4(no_filter_sample);
    f16vec4 tv6 = f16vec4(no_filter_sample), tv7 = f16vec4(no_filter_sample);
    vec4 tg03 = vec4(0.0);
    vec4 tg47 = vec4(0.0);
    float nbr_w_sum = 0.0;
    float nbr_y_sum = 0.0;
    float nbr_max1_y = 0.0;
    float nbr_max2_y = 0.0;
    int nbr_valid_cnt = 0;

    for (int k = 0; k < 8; ++k) {
        int index = k + int(k >= 4);
        ivec2 offset = ivec2(index % 3, index / 3);
        ivec2 tap = texel + (offset - 1);
        if (!rtgi_in_bounds(tap, active_size)) {
            continue;
        }
        float kernel = rtgi_gauss3_weight(offset);
        float geom_w = rtgi_tap_geom_weight(
            tap, even, material, grid, jitter, center_view, normal,
            footprint, max_chord, inv_world_sigma_sq, is_foliage, foliage_max_dist
        );
        float gw = kernel * geom_w;
        if (gw <= 0.0) {
            continue;
        }
        float tap_age = 0.0;
        vec4 sv = read_filter_input(tap, even, tap_age);
        if (sv.a < 0.0) {
            continue;
        }
        float sy = dot(sv.rgb, luminance_weights);
        f16vec4 sv16 = f16vec4(min(sv.rgb, vec3(65504.0)), min(sv.a, 65504.0));
        if (k == 0) { tv0 = sv16; tg03.x = gw; }
        else if (k == 1) { tv1 = sv16; tg03.y = gw; }
        else if (k == 2) { tv2 = sv16; tg03.z = gw; }
        else if (k == 3) { tv3 = sv16; tg03.w = gw; }
        else if (k == 4) { tv4 = sv16; tg47.x = gw; }
        else if (k == 5) { tv5 = sv16; tg47.y = gw; }
        else if (k == 6) { tv6 = sv16; tg47.z = gw; }
        else { tv7 = sv16; tg47.w = gw; }
        nbr_w_sum += gw;
        nbr_y_sum += gw * sy;
        ++nbr_valid_cnt;
        if (sy > nbr_max1_y) {
            nbr_max2_y = nbr_max1_y;
            nbr_max1_y = sy;
        } else if (sy > nbr_max2_y) {
            nbr_max2_y = sy;
        }
    }

    float nbr_mean_y = nbr_w_sum > 1e-4 ? (nbr_y_sum / nbr_w_sum) : center_y;
    float ref_max_y = nbr_valid_cnt >= 3 ? nbr_max2_y : nbr_max1_y;
    if (nbr_w_sum > 0.08) {
#if (defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI) || defined RTGI_RESTIR_GI
        float ff_cap = max(ref_max_y * 1.25, nbr_mean_y * 1.75) + 0.003;
#else
        float ff_cap = max(ref_max_y * 2.0, nbr_mean_y * 3.0) + 0.03;
#endif
        if (center_y > ff_cap) {
            center.rgb *= ff_cap / max(center_y, 1e-5);
            center_y = ff_cap;
        }
    }

    const float center_k = 0.25;
    vec3 sum_rgb = center_k * center.rgb;
    float sum_w = center_k;
    float center_var = sqr(center.a);
    float sum_w2_var = sqr(center_k) * center_var;
    float sum_w_var = center_k * center_var;
#if (defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI) || defined RTGI_RESTIR_GI
    float tap_ff_cap = max(max(center_y, ref_max_y) * 1.55, nbr_mean_y * 1.9) + 0.008;
#else
    float tap_ff_cap = max(max(center_y, ref_max_y) * 2.4, nbr_mean_y * 3.2) + 0.06;
#endif

    for (int k = 0; k < 8; ++k) {
        float weight = rtgi_get_tg(tg03, tg47, k);
        if (weight <= 0.0) {
            continue;
        }
        vec4 sample_value = vec4(
            (k == 0) ? tv0 : ((k == 1) ? tv1 : ((k == 2) ? tv2 : ((k == 3) ? tv3
          : ((k == 4) ? tv4 : ((k == 5) ? tv5 : ((k == 6) ? tv6 : tv7))))))
        );
        float sample_y = dot(sample_value.rgb, luminance_weights);
        if (nbr_w_sum > 0.15 && sample_y > tap_ff_cap) {
            sample_value.rgb *= tap_ff_cap / max(sample_y, 1e-5);
            sample_y = tap_ff_cap;
        }
        float delta = abs(sample_y - center_y);
        float sym_se = 0.5 * (center.a + sample_value.a);
        float luminance_scale = RTGI_FILTER_PHI * sym_se
            + 0.002 + 0.05 * min(center_y, sample_y);
        weight *= exp(-delta / max(luminance_scale, 1e-5));
        float sample_var = sqr(sample_value.a);
        sum_rgb += weight * sample_value.rgb;
        sum_w += weight;
        sum_w2_var += sqr(weight) * sample_var;
        sum_w_var += weight * sample_var;
    }
#else
    const float center_k = 0.25;
    vec3 sum_rgb = center_k * center.rgb;
    float sum_w = center_k;
    float center_var = sqr(center.a);
    float sum_w2_var = sqr(center_k) * center_var;
    float sum_w_var = center_k * center_var;

#if RTGI_FILTER_PASS == 2
    const float phi_pass = 0.70 * RTGI_FILTER_PHI;
    const float sym_floor = 0.35;
#else
    const float phi_pass = 0.85 * RTGI_FILTER_PHI;
    const float sym_floor = 0.65;
#endif

    // Process the 4 opposite pairs so unpaired taps perpendicular to a 90-degree
    // inner corner do not bias the crease toward brighter open-wall neighbors.
    for (int p = 0; p < 4; ++p) {
        ivec2 d = (p == 0) ? ivec2(-1, -1)
            : ((p == 1) ? ivec2(0, -1) : ((p == 2) ? ivec2(1, -1) : ivec2(-1, 0)));
        float kernel = (p == 1 || p == 3) ? 0.125 : 0.0625;
        ivec2 tap_a = texel + d * step_px;
        ivec2 tap_b = texel - d * step_px;
        bool in_a = rtgi_in_bounds(tap_a, active_size);
        bool in_b = rtgi_in_bounds(tap_b, active_size);
        float gw_a = in_a ? (kernel * rtgi_tap_geom_weight(
            tap_a, even, material, grid, jitter, center_view, normal,
            footprint, max_chord, inv_world_sigma_sq, is_foliage, foliage_max_dist
        )) : 0.0;
        float gw_b = in_b ? (kernel * rtgi_tap_geom_weight(
            tap_b, even, material, grid, jitter, center_view, normal,
            footprint, max_chord, inv_world_sigma_sq, is_foliage, foliage_max_dist
        )) : 0.0;

        for (int side = 0; side < 2; ++side) {
            float weight = (side == 0) ? gw_a : gw_b;
            if (weight <= 0.0) {
                continue;
            }
            bool opp_in = (side == 0) ? in_b : in_a;
            if (!is_foliage && opp_in) {
                float opp_w = (side == 0) ? gw_b : gw_a;
                weight *= mix(sym_floor, 1.0, clamp01(opp_w / max(weight, 1e-4)));
            }
            ivec2 tap = (side == 0) ? tap_a : tap_b;
            float tap_age = 0.0;
            vec4 sample_value = read_filter_input(tap, even, tap_age);
            if (sample_value.a < 0.0) {
                continue;
            }
            float sample_y = dot(sample_value.rgb, luminance_weights);
            float delta = abs(sample_y - center_y);
#if RTGI_FILTER_PASS == 2
            float edge_se = mix(center.a, 0.5 * (center.a + sample_value.a), 0.25);
#else
            float edge_se = 0.5 * (center.a + sample_value.a);
#endif
            float luminance_scale = phi_pass * edge_se
                + 0.002 + 0.045 * min(center_y, sample_y);
            weight *= exp(-delta / max(luminance_scale, 1e-5));
            float sample_var = sqr(sample_value.a);
            sum_rgb += weight * sample_value.rgb;
            sum_w += weight;
            sum_w2_var += sqr(weight) * sample_var;
            sum_w_var += weight * sample_var;
        }
    }
#endif

    if (sum_w <= 0.0) {
        imageStore(filter_output, texel, no_filter_sample);
        return;
    }
    float prop_var = mix(sum_w2_var / sqr(sum_w), sum_w_var / sum_w, 0.70);
    vec4 result = vec4(sum_rgb / sum_w, sqrt(max(prop_var, 0.0)));
#endif

    if (!rtgi_finite(result)) {
        result = no_filter_sample;
    } else if (result.a >= 0.0) {
        result = vec4(min(max0(result.rgb), vec3(65504.0)), min(result.a, 65504.0));
    }
    imageStore(filter_output, texel, result);
}
