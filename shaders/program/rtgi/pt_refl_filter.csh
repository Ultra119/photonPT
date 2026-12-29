// Full-Res Wave32 2-Pass Cascaded SVGF Spatial Filter for PT Reflections
// (deferred4_c = pass 0, deferred4_d = pass 1; 0 extra VRAM).
//
// - Smooth deterministic mirrors (<= 0.095): instant zero-blur copy bypass.
// - Rough surfaces (0.095..0.85): Pass 0 (stride=1 dense 3x3) -> Pass 1
//   (history-length & roughness-adaptive stride 2..4, contact-hardened).

#include "/include/global.glsl"

#if defined PT_REFLECTIONS

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

#ifndef PT_REFL_FILTER_PASS
#define PT_REFL_FILTER_PASS 0
#endif

uniform sampler2D depthtex1;
uniform int frameCounter;
uniform vec3 cameraPosition;

#include "/include/lighting/rt/pt_refl_storage.glsl"

void main() {
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 active_dims = pt_refl_active_dims(full_size);
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(texel, full_size))) {
        return;
    }

    int cur_bank = 1 + (frameCounter & 1);
    int prev_bank = 2 - (frameCounter & 1);
#if PT_REFL_FILTER_PASS == 0
    int src_bank = cur_bank;
    int dst_bank = prev_bank;
#else
    int src_bank = prev_bank;
    int dst_bank = 0;
#endif

    if (any(greaterThanEqual(texel, active_dims))) {
#if PT_REFL_FILTER_PASS == 0
        pt_refl_store(dst_bank, texel, full_size, pt_refl_pack(
            vec3(0.0), pt_refl_invalid, vec3(0.0, 1.0, 0.0), 1.0, 0.0, 0.0, false
        ));
#endif
        return;
    }

    PtReflSample c = pt_refl_load(src_bank, texel, full_size);

    // Zero-blur bypass for matte/distant sentinels AND deterministic mirrors (<= 0.095).
    // On pass 1 (dst_bank == 0), Bank 0 already holds the exact deferred4_a result,
    // so matte/sky/smooth-mirror pixels skip the redundant store completely.
    if (c.hit_dist <= 0.0 || c.roughness <= (pt_refl_smooth_cutoff + 0.005)) {
#if PT_REFL_FILTER_PASS == 0
        pt_refl_store(dst_bank, texel, full_size, pt_refl_pack(
            c.radiance, c.hit_dist, c.normal, c.roughness, c.history_len, c.view_z, c.is_hand
        ));
#endif
        return;
    }

#if PT_REFL_FILTER_PASS == 0
    int stride = (c.roughness >= 0.25) ? 2 : 1;
#else
    float contact_scale = clamp(c.hit_dist * 0.30, 0.45, 1.0);
    float hist_boost = mix(1.5, 1.0, clamp01((c.history_len - 2.0) * 0.08));
    float raw_stride = mix(2.0, 5.0, smoothstep(0.06, 0.45, c.roughness)) * contact_scale * hist_boost;
    int stride = max(int(round(raw_stride)), 1);
#endif

    float norm_exp = mix(48.0, 6.0, clamp01(c.roughness * 1.15));
    float depth_sigma = max(0.035 * c.view_z, 0.10);
    // Keep rough_sigma wide enough that per-texel Minecraft roughness detail on
    // the same flat block face blends cleanly instead of trapping 1-SPP dither.
    float rough_sigma = mix(0.20, 0.38, c.roughness);

    // Filter in tone-mapped Reinhard space so bright sky/emitter fireflies
    // average smoothly without salt-and-pepper blotches. Lower center weight
    // when history_len is low (camera motion / disocclusion) washes out 1-SPP noise.
    float hist_conf = clamp01((c.history_len - 2.0) * 0.10);
    float w_center = mix(0.45, mix(0.95, 0.40, smoothstep(0.04, 0.25, c.roughness)), hist_conf);
    float c_lum = dot(c.radiance, luminance_weights);
    vec3 sum_rad = (c.radiance * rcp(1.0 + c_lum)) * w_center;
    float sum_dist = c.hit_dist * w_center;
    float sum_w = w_center;

#if PT_REFL_FILTER_PASS == 0
    int n_taps = 9 + int(frameCounter < -1);
#else
    // Pass 1 adds 4 outer orthogonal ring-2 taps (+/- 2*stride) -> 2x wider
    // smooth blur radius on glossy/rough surfaces at minimal cost.
    int n_taps = 13 + int(frameCounter < -1);
#endif
    for (int k = 0; k < n_taps; ++k) {
        if (k == 4) {
            continue;
        }
        int dx, dy;
        float w_spatial;
        if (k < 9) {
            dx = (k % 3) - 1;
            dy = (k / 3) - 1;
            w_spatial = (dx == 0 || dy == 0) ? 0.65 : 0.38;
        } else {
            int o = k - 9;
            dx = (o == 0) ? -2 : ((o == 1) ? 2 : 0);
            dy = (o == 2) ? -2 : ((o == 3) ? 2 : 0);
            w_spatial = 0.28;
        }
        ivec2 nb_px = texel + ivec2(dx, dy) * stride;
        if (any(lessThan(nb_px, ivec2(0))) || any(greaterThanEqual(nb_px, active_dims))) {
            continue;
        }
        PtReflSample nb = pt_refl_load(src_bank, nb_px, full_size);
        if (nb.hit_dist <= 0.0 || nb.is_hand != c.is_hand) {
            continue;
        }
        float nd = max0(dot(c.normal, nb.normal));
        if (nd < 0.65) {
            continue;
        }
        float w_norm = pow(nd, norm_exp);
        float w_depth = c.is_hand ? 1.0 : exp(-abs(nb.view_z - c.view_z) / depth_sigma);
        float w_rough = exp(-abs(nb.roughness - c.roughness) / rough_sigma);
        float w = w_spatial * w_norm * w_depth * w_rough;
        if (w <= 1e-4) {
            continue;
        }
        float nb_lum = dot(nb.radiance, luminance_weights);
        sum_rad += w * (nb.radiance * rcp(1.0 + nb_lum));
        sum_dist += w * nb.hit_dist;
        sum_w += w;
    }

    float inv_w = rcp(sum_w);
    vec3 avg_tm = sum_rad * inv_w;
    float avg_y = dot(avg_tm, luminance_weights);
    vec3 out_rad = avg_tm * rcp(max(1.0 - avg_y, 1e-3));
    pt_refl_store(dst_bank, texel, full_size, pt_refl_pack(
        out_rad, sum_dist * inv_w, c.normal, c.roughness, c.history_len, c.view_z, c.is_hand
    ));
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
