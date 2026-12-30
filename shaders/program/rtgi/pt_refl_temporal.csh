// Full-Res Wave32 Dual-History Spatiotemporal PT Reflection Reprojection (deferred4_b).
//
// - Native 1.0x1.0 full-res grid: exact 1:1 pixel centers (0.000 px drift).
// - Workgroup-level rough gate (`wg_has_rough`): matte & smooth-mirror tiles
//   skip the 60-load 10x6 LDS halo completely!
// - Smooth deterministic mirrors (<= 0.095): instantaneous pass-through (0 lag).
// - Rough surfaces (0.095..0.85): Dual-History fast/slow adaptation + tone-mapped
//   YCoCg variance clamping + exact stationary fast path.

#include "/include/global.glsl"

#if defined PT_REFLECTIONS

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

uniform sampler2D depthtex1;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

#include "/include/utility/camera_motion.glsl"

uniform int frameCounter;
uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/lighting/rt/rtgi_opaque_depth.glsl"
#include "/include/lighting/rt/pt_refl_storage.glsl"

shared uint wg_has_rough;
shared vec4 lds_ycocg[6][10];
shared vec4 lds_guide[6][10]; // .xyz = normal, .w = signed_view_z

vec3 pt_refl_tm(vec3 c) {
    float y = dot(c, luminance_weights);
    return c * rcp(1.0 + y);
}

vec3 pt_refl_inv_tm(vec3 c) {
    float y = dot(c, luminance_weights);
    return c * rcp(max(1.0 - y, 1e-3));
}

bool reproject_to_prev_pixel(vec3 scene_pos, ivec2 full_size, out vec2 prev_pixel) {
    vec3 prev_scene = scene_pos + (cameraPosition - previousCameraPosition);
    vec3 prev_view = (gbufferPreviousModelView * vec4(prev_scene, 1.0)).xyz;
    if (prev_view.z >= -1e-4) {
        prev_pixel = vec2(-1.0);
        return false;
    }
    vec4 prev_clip = gbufferPreviousProjection * vec4(prev_view, 1.0);
    if (prev_clip.w <= 1e-5) {
        prev_pixel = vec2(-1.0);
        return false;
    }
    vec2 prev_ndc = prev_clip.xy / prev_clip.w;
    if (any(greaterThan(abs(prev_ndc), vec2(1.0)))) {
        prev_pixel = vec2(-1.0);
        return false;
    }
    prev_pixel = rtgi_raster_position(prev_ndc, full_size, vec2(0.0));
    return true;
}

bool gather_history_exact(
    int prev_bank,
    ivec2 texel,
    ivec2 full_size,
    PtReflSample cur,
    out vec3 hist_rad,
    out float hist_dist,
    out float hist_len
) {
    hist_rad = vec3(0.0);
    hist_dist = 0.0;
    hist_len = 0.0;
    PtReflSample h = pt_refl_load(prev_bank, texel, full_size);
    if (h.hit_dist <= 0.0 || h.is_hand != cur.is_hand) {
        return false;
    }
    if (dot(cur.normal, h.normal) < 0.88 || abs(h.roughness - cur.roughness) > 0.22) {
        return false;
    }
    if (!cur.is_hand && abs(h.view_z - cur.view_z) > max(0.06 * cur.view_z, 0.20)) {
        return false;
    }
    hist_rad = h.radiance;
    hist_dist = h.hit_dist;
    hist_len = h.history_len;
    return true;
}

bool gather_history_bilinear_full(
    int prev_bank,
    vec2 prev_pixel,
    ivec2 active_dims,
    ivec2 full_size,
    PtReflSample cur,
    out vec3 hist_rad,
    out float hist_dist,
    out float hist_len
) {
    hist_rad = vec3(0.0);
    hist_dist = 0.0;
    hist_len = 0.0;

    vec2 fpos = prev_pixel - 0.5;
    ivec2 base = ivec2(floor(fpos));
    vec2 frac = fract(fpos);

    float w_sum = 0.0;
    float depth_tol = max(0.10 * cur.view_z, 0.30);

    for (int k = 0; k < 4; ++k) {
        ivec2 off = ivec2(k & 1, k >> 1);
        ivec2 tap = base + off;
        if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, active_dims))) {
            continue;
        }
        PtReflSample h = pt_refl_load(prev_bank, tap, full_size);
        if (h.hit_dist <= 0.0 || h.is_hand != cur.is_hand) {
            continue;
        }
        if (dot(cur.normal, h.normal) < 0.80 || abs(h.roughness - cur.roughness) > 0.30) {
            continue;
        }
        if (!cur.is_hand && abs(h.view_z - cur.view_z) > depth_tol) {
            continue;
        }

        float bw = (off.x == 0 ? (1.0 - frac.x) : frac.x)
                 * (off.y == 0 ? (1.0 - frac.y) : frac.y);
        if (bw <= 1e-4) {
            continue;
        }
        hist_rad += bw * h.radiance;
        hist_dist += bw * h.hit_dist;
        hist_len += bw * h.history_len;
        w_sum += bw;
    }

    if (w_sum <= 1e-4) {
        return false;
    }
    float inv_w = rcp(w_sum);
    hist_rad *= inv_w;
    hist_dist *= inv_w;
    hist_len *= inv_w;
    return true;
}

void main() {
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 active_dims = pt_refl_active_dims(full_size);
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    int lane = int(gl_LocalInvocationIndex);

    int cur_bank = 1 + (frameCounter & 1);
    int prev_bank = 2 - (frameCounter & 1);

    bool in_active = all(lessThan(texel, active_dims));
    uvec4 raw_cur = uvec4(0u, packHalf2x16(vec2(0.0, pt_refl_invalid)), 0x00FF0000u, 0u);
    bool is_untraced = false;
    bool needs_temporal = false;
    if (in_active) {
        raw_cur = pt_refl_load_raw(0, texel, full_size);
        float raw_hd = unpackHalf2x16(raw_cur.y).y;
        float raw_rough = float((raw_cur.z >> 16u) & 0xFFu) * (1.0 / 255.0);
        bool hd_valid = !isnan(raw_hd) && !isinf(raw_hd);
        is_untraced = hd_valid && (raw_hd > -0.75 && raw_hd <= 0.0);
        needs_temporal = is_untraced
            || (hd_valid && raw_hd > 0.0 && raw_rough > (pt_refl_smooth_cutoff + 0.005));
    }

    bool any_rough;
#ifdef HAS_SUBGROUP
    if (gl_SubgroupSize == 32u) {
        any_rough = subgroupAny(needs_temporal);
    } else
#endif
    {
        if (lane == 0) {
            wg_has_rough = 0u;
        }
        barrier();
        if (needs_temporal) {
            atomicOr(wg_has_rough, 1u);
        }
        barrier();
        any_rough = (wg_has_rough != 0u);
    }

    // Fast path for matte, distant, and smooth-mirror tiles: skip LDS halo AND
    // full unpack/repack completely (set history_len = 1.0 -> byte 8 in .z MSB).
    if (!any_rough) {
        if (all(lessThan(texel, full_size))) {
            uvec4 out_raw = in_active
                ? uvec4(raw_cur.x, raw_cur.y, (raw_cur.z & 0x00FFFFFFu) | (8u << 24u), raw_cur.w)
                : uvec4(0u, packHalf2x16(vec2(0.0, pt_refl_invalid)), 0x00FF0000u, 0u);
            pt_refl_store(cur_bank, texel, full_size, out_raw);
        }
        return;
    }

    // Populate 10x6 LDS halo only for workgroups containing rough glossy pixels.
    ivec2 wg_origin = ivec2(gl_WorkGroupID.xy) * ivec2(8, 4) - ivec2(1, 1);
    for (int i = lane; i < 60; i += 32) {
        int lx = i % 10;
        int ly = i / 10;
        ivec2 p = clamp(wg_origin + ivec2(lx, ly), ivec2(0), max(active_dims - 1, ivec2(0)));
        PtReflSample s = pt_refl_load(0, p, full_size);
        bool valid = s.hit_dist > 0.0;
        lds_ycocg[ly][lx] = vec4(valid ? rgb_to_ycocg(pt_refl_tm(s.radiance)) : vec3(0.0), valid ? 1.0 : 0.0);
        lds_guide[ly][lx] = vec4(s.normal, s.is_hand ? -s.view_z : s.view_z);
    }
    barrier();

    if (any(greaterThanEqual(texel, full_size))) {
        return;
    }
    if (!in_active) {
        pt_refl_store(cur_bank, texel, full_size,
            uvec4(0u, packHalf2x16(vec2(0.0, pt_refl_invalid)), 0x00FF0000u, 0u));
        return;
    }
    if (!needs_temporal) {
        pt_refl_store(cur_bank, texel, full_size,
            uvec4(raw_cur.x, raw_cur.y, (raw_cur.z & 0x00FFFFFFu) | (8u << 24u), raw_cur.w));
        return;
    }

    PtReflSample cur = pt_refl_unpack(raw_cur);

    // Continuous camera motion metric (avoids sudden binary noise spikes when
    // starting to move or rotate the camera).
    float cam_trans = length(cameraPosition - previousCameraPosition);
    vec3 d_fwd = abs(gbufferModelView[2].xyz - gbufferPreviousModelView[2].xyz);
    vec3 d_up  = abs(gbufferModelView[1].xyz - gbufferPreviousModelView[1].xyz);
    float cam_rot = max(max_of(d_fwd), max_of(d_up));
    float cam_motion = clamp01(max(cam_trans * 6.0, cam_rot * 35.0));
    bool cam_exact_static = (cam_trans <= 1e-4) && (cam_rot <= 1e-4);

    // 3x3 LDS tone-mapped YCoCg moments for variance clamp & Dual-History trigger.
    int cx = int(gl_LocalInvocationID.x) + 1;
    int cy = int(gl_LocalInvocationID.y) + 1;
    vec3 m1 = vec3(0.0);
    vec3 m2 = vec3(0.0);
    float m_w = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            vec4 yc = lds_ycocg[cy + dy][cx + dx];
            if (yc.w < 0.5) {
                continue;
            }
            vec4 g = lds_guide[cy + dy][cx + dx];
            if ((g.w < 0.0) != cur.is_hand || dot(cur.normal, g.xyz) < 0.72) {
                continue;
            }
            if (!cur.is_hand && abs(abs(g.w) - cur.view_z) > max(0.15 * cur.view_z, 0.40)) {
                continue;
            }
            float w = (dx == 0 && dy == 0) ? 1.5 : 1.0;
            m1 += w * yc.xyz;
            m2 += w * (yc.xyz * yc.xyz);
            m_w += w;
        }
    }
    vec3 cur_rad = cur.radiance;
    float cur_dist = cur.hit_dist;
    if (is_untraced) {
        if (m_w > 1e-4) {
            cur_rad = pt_refl_inv_tm(ycocg_to_rgb(m1 / m_w));
            cur_dist = 8.0;
        } else {
            cur_rad = vec3(0.0);
            cur_dist = pt_refl_invalid;
        }
    }
    vec3 cur_yc = rgb_to_ycocg(pt_refl_tm(cur_rad));
    vec3 mean_yc = m_w > 1e-4 ? (m1 / m_w) : cur_yc;
    vec3 var_yc = m_w > 1e-4 ? max0(m2 / m_w - mean_yc * mean_yc) : vec3(0.0);
    vec3 sigma_yc = sqrt(var_yc);
    if (is_untraced && m_w < 2.5) {
        sigma_yc = max(sigma_yc, vec3(0.05));
    }

    vec3 hist_rad = cur_rad;
    float hist_dist = cur_dist;
    float hist_len = 0.0;
    bool has_hist = false;

    if (cam_exact_static || cur.is_hand) {
        has_hist = gather_history_exact(
            prev_bank, texel, full_size, cur, hist_rad, hist_dist, hist_len
        );
    } else {
        RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
        vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
        vec3 pos_view = rtgi_opaque_view_pos(surface, vec2(texel) + 0.5, full_size, jitter);
        vec3 pos_scene = (gbufferModelViewInverse * vec4(pos_view, 1.0)).xyz;

        // First reproject on the surface point to obtain a stable, temporally
        // smoothed hit distance (using raw noisy 1-SPP cur_dist for virtual
        // parallax makes history jump wildly across walls during motion!).
        vec2 surf_px;
        if (reproject_to_prev_pixel(pos_scene, full_size, surf_px)) {
            has_hist = gather_history_bilinear_full(
                prev_bank, surf_px, active_dims, full_size, cur,
                hist_rad, hist_dist, hist_len
            );
        }

        // Refine with virtual reflection parallax ONLY on crisp low-roughness
        // surfaces using the temporally smoothed hit_dist.
        float parallax_w = 1.0 - smoothstep(0.06, 0.22, cur.roughness);
        float stable_dist = has_hist ? hist_dist : cur_dist;
        if (parallax_w > 0.05 && stable_dist > 0.25 && stable_dist < 96.0) {
            vec3 eye_scene = gbufferModelViewInverse[3].xyz;
            vec3 view_dir = normalize(pos_scene - eye_scene);
            vec3 virt_scene = pos_scene + view_dir * (stable_dist * parallax_w);
            vec2 virt_px;
            vec3 v_rad;
            float v_dist, v_len;
            if (reproject_to_prev_pixel(virt_scene, full_size, virt_px)
                && gather_history_bilinear_full(
                    prev_bank, virt_px, active_dims, full_size, cur,
                    v_rad, v_dist, v_len
                )) {
                hist_rad = v_rad;
                hist_dist = v_dist;
                hist_len = v_len;
                has_hist = true;
            }
        }
    }

    vec3 out_rad = cur_rad;
    float out_dist = cur_dist;
    float out_len = (cur_dist > 0.0) ? 1.0 : 0.0;

    if (has_hist) {
        if (is_untraced && m_w <= 1e-4) {
            out_rad = hist_rad;
            out_dist = hist_dist;
            out_len = max(hist_len, 1.0);
        } else {
            // Smooth motion-scaled variance box: stays wide enough under motion
            // that clean history isn't snapped to the flickering 3x3 raw 1-SPP mean.
            float gamma_static = mix(2.5, 4.8, smoothstep(0.04, 0.45, cur.roughness));
            float gamma_move   = mix(1.9, 3.6, smoothstep(0.04, 0.45, cur.roughness));
            float gamma = mix(gamma_static, gamma_move, cam_motion);
            vec3 clamp_lo = mean_yc - gamma * sigma_yc;
            vec3 clamp_hi = mean_yc + gamma * sigma_yc;
            vec3 hist_tm = ycocg_to_rgb(clamp(rgb_to_ycocg(pt_refl_tm(hist_rad)), clamp_lo, clamp_hi));
            vec3 cur_tm = pt_refl_tm(cur_rad);

            // Dual-History fast-adapt trigger only on genuine lighting changes,
            // never normal 1-SPP VNDF variance.
            float mean_y = mean_yc.x;
            float hist_y = rgb_to_ycocg(pt_refl_tm(hist_rad)).x;
            float y_diff = abs(mean_y - hist_y);
            float rel_tol = mix(0.60, 1.00, smoothstep(0.10, 0.55, cur.roughness));
            float sig_tol = mix(2.2, 3.4, smoothstep(0.10, 0.55, cur.roughness));
            bool fast_change = y_diff > max(0.10, rel_tol * max(mean_y, hist_y)) + sig_tol * sigma_yc.x;

            if (is_untraced) {
                float u_alpha = fast_change ? 0.30 : (cam_exact_static ? 0.0 : 0.06 * cam_motion);
                out_rad = pt_refl_inv_tm(mix(hist_tm, cur_tm, u_alpha));
                out_dist = hist_dist;
                out_len = fast_change ? min(hist_len * 0.5 + 1.0, 6.0) : max(hist_len, 1.0);
            } else {
                float max_hist_static = mix(18.0, 30.0, smoothstep(0.04, 0.45, cur.roughness));
                float max_hist_move   = mix(12.0, 22.0, smoothstep(0.04, 0.45, cur.roughness));
                float max_hist = mix(max_hist_static, max_hist_move, cam_motion);
                out_len = fast_change ? min(hist_len * 0.5 + 1.0, 6.0) : min(hist_len + 1.0, max_hist);

                float min_alpha_static = mix(0.055, 0.033, smoothstep(0.04, 0.45, cur.roughness));
                float min_alpha_move   = mix(0.095, 0.055, smoothstep(0.04, 0.45, cur.roughness));
                float min_alpha = mix(min_alpha_static, min_alpha_move, cam_motion);
                float alpha = max(rcp(out_len), min_alpha);
                if (fast_change) {
                    alpha = max(alpha, 0.28);
                }

                out_rad = pt_refl_inv_tm(mix(hist_tm, cur_tm, alpha));
                out_dist = mix(hist_dist, cur_dist, max(alpha, 0.15));
            }
        }
    }

    pt_refl_store(cur_bank, texel, full_size, pt_refl_pack(
        out_rad, out_dist, cur.normal, cur.roughness, out_len, cur.view_z, cur.is_hand
    ));
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
