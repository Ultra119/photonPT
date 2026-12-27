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
    int stride = 1;
#else
    float contact_scale = clamp(c.hit_dist * 0.35, 0.35, 1.0);
    float hist_boost = mix(1.4, 1.0, clamp01((c.history_len - 2.0) * 0.12));
    float raw_stride = mix(2.0, 4.0, smoothstep(0.10, 0.65, c.roughness)) * contact_scale * hist_boost;
    int stride = max(int(round(raw_stride)), 1);
#endif

    float norm_exp = mix(40.0, 6.0, clamp01(c.roughness * 1.15));
    float depth_sigma = max(0.035 * c.view_z, 0.10);
    float rough_sigma = mix(0.08, 0.22, c.roughness);

    float w_center = mix(1.5, 0.8, smoothstep(0.10, 0.45, c.roughness));
    vec3 sum_rad = c.radiance * w_center;
    float sum_dist = c.hit_dist * w_center;
    float sum_w = w_center;

    int n_taps = 9 + int(frameCounter < -1);
    for (int k = 0; k < n_taps; ++k) {
        if (k == 4) {
            continue;
        }
        int dx = (k % 3) - 1;
        int dy = (k / 3) - 1;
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
        float w_spatial = (dx == 0 || dy == 0) ? 0.5 : 0.25;
        float w = w_spatial * w_norm * w_depth * w_rough;
        if (w <= 1e-4) {
            continue;
        }
        sum_rad += w * nb.radiance;
        sum_dist += w * nb.hit_dist;
        sum_w += w;
    }

    float inv_w = rcp(sum_w);
    pt_refl_store(dst_bank, texel, full_size, pt_refl_pack(
        sum_rad * inv_w, sum_dist * inv_w, c.normal, c.roughness, c.history_len, c.view_z, c.is_hand
    ));
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
