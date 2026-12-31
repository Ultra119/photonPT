// 2-pass Wave32 SIGMA anisotropic elliptical joint-bilateral denoiser for
// Full-Res 3-Channel PT Direct Blocklight + Entity/Foliage Shadows
// (bufferObject.2 Region [6*N .. 10*N)).
//   BLOCKLIGHT_FILTER_PASS == 1: reads cur_bank -> writes prev_bank.slot0 (spatial_a)
//   BLOCKLIGHT_FILTER_PASS == 2: reads prev_bank.slot0 -> writes prev_bank.slot1 (final)

#include "/include/global.glsl"

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#define PT_BLOCKLIGHT_ACTIVE
#endif

#ifdef PT_BLOCKLIGHT_ACTIVE

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

#ifndef BLOCKLIGHT_FILTER_PASS
#define BLOCKLIGHT_FILTER_PASS 1
#endif

uniform sampler2D depthtex1;
#if BLOCKLIGHT_FILTER_PASS == 1
uniform sampler2D depthtex2;
uniform sampler2D colortex1;
#endif
uniform usampler2D rtgi_frame_state_sampler;
uniform mat4 gbufferModelView;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform int frameCounter;
uniform vec2 taa_offset;

#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#if BLOCKLIGHT_FILTER_PASS == 1
#include "/include/utility/stbn.glsl"
#endif
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/rt/pt_state.glsl"

#include "/include/lighting/shadows/shadow_denoise.glsl"
#include "/include/lighting/shadows/blocklight_denoise.glsl"

#if BLOCKLIGHT_FILTER_PASS == 1
// Short-range foliage-only screen-space contact shadow (grass, flowers, crops,
// vines) folded into 16-W/S Pass 1 so deferred3_h drops 24 SGPR spills -> 0!
float blocklight_foliage_contact_shadow(
    vec3 center_view,
    vec3 view_normal,
    vec3 view_light_dir,
    ivec2 full_size,
    ivec2 full_active,
    vec2 jitter,
    float dither
) {
    float view_depth = -center_view.z;
    if (view_depth > 22.0) {
        return 1.0;
    }
    const float max_dist = 1.8;
    vec3 ray_start = center_view + view_normal * (0.015 + 0.002 * view_depth);

    const int steps = 6;
    const float inv_steps = 1.0 / float(steps);
    float px_scale = gbufferProjection[0].x;
    float py_scale = gbufferProjection[1].y;
    float px_off = gbufferProjection[2].x;
    float py_off = gbufferProjection[2].y;
    float proj_z = gbufferProjection[2].z;
    float proj_w = gbufferProjection[3].z;

    int dyn_steps = steps + int(frameCounter < -1);
    for (int i = 0; i < dyn_steps; ++i) {
        float u = (float(i) + dither) * inv_steps;
        float frac = u * u;
        vec3 ray_pos = ray_start + view_light_dir * (frac * max_dist);
        if (ray_pos.z >= -0.05) {
            break;
        }
        float inv_neg_z = rcp(-ray_pos.z);
        vec2 ndc = vec2(ray_pos.x * px_scale, ray_pos.y * py_scale) * inv_neg_z - vec2(px_off, py_off);
        vec2 screen_px = rtgi_raster_position(ndc, full_size, jitter);
        ivec2 sample_px = ivec2(floor(screen_px));
        if (!rtgi_in_bounds(sample_px, full_active)) {
            break;
        }
        float depth_sample = texelFetch(depthtex2, sample_px, 0).x;
        if (depth_sample >= 1.0) {
            continue;
        }
        float sample_z = -proj_w / (depth_sample * 2.0 - 1.0 + proj_z);
        float ray_depth = -ray_pos.z;
        float dz = sample_z - ray_pos.z;
        float z_bias = 0.015 + 0.003 * ray_depth;
        float step_len = (2.0 * u * inv_steps) * max_dist;
        float z_thick = clamp(max(0.18 + 0.025 * ray_depth, step_len * 1.1), 0.18, 0.55);
        if (dz > z_bias && dz < z_thick) {
            uint tap_mat = uint(round(255.0 * unpack_unorm_2x8(texelFetch(colortex1, sample_px, 0).y).y));
            if (rtgi_is_foliage(tap_mat)) {
                float dist_fade = 1.0 - smoothstep(0.70, 1.0, frac);
                vec2 edge = min(screen_px, vec2(full_active) - screen_px);
                float edge_fade = smoothstep(0.0, 24.0, min(edge.x, edge.y));
                return 1.0 - dist_fade * edge_fade;
            }
        }
    }
    return 1.0;
}
#endif

void main() {
    int bank = frameCounter & 1;
    uvec4 di_stamp = texelFetch(rtgi_frame_state_sampler, ivec2(3, bank), 0);
    bool run_di = di_stamp.x == uint(frameCounter)
        && di_stamp.y == rtgi_frame_tag;
    if (!run_di) {
        return;
    }

    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = rtgi_active_size(full_size);
    if (!rtgi_in_bounds(texel, full_active)) {
        return;
    }

    int prev_bank = 1 - bank;
    uvec2 hist_s0, hist_s1;
    bl_load_history_header(texel, full_size, bank, hist_s0, hist_s1);

    float hist_sigma_rel, hist_age, hist_penumbra;
    bool hist_valid, hist_ent_zone;
    bl_unpack_stats(hist_s1.x, hist_sigma_rel, hist_age, hist_penumbra, hist_valid, hist_ent_zone);

    // Sky/hand pixels (!hist_valid) are never read by Pass 2 (guide_z == 0) or
    // deferred4 (surface.kind == rtgi_world), so skip SSBO writes completely!
    if (!hist_valid || hist_age <= 0.0) {
        return;
    }

    vec2 hist_bf = unpackHalf2x16(hist_s0.y);
    float hist_fast_luma = max0(hist_bf.y);

#if BLOCKLIGHT_FILTER_PASS == 1
    vec3 center_rad = max0(vec3(unpackHalf2x16(hist_s0.x), hist_bf.x));
    float center_luma = sigma_luma(center_rad);
    float scale_y_init = max(max(center_luma, hist_fast_luma), 0.01);
    float center_sigma_abs = hist_sigma_rel * scale_y_init;
#else
    uvec2 raw_a = bl_load_spatial_a_raw(texel, full_size, prev_bank);
    vec2 a_rg = unpackHalf2x16(raw_a.x);
    vec2 a_bs = unpackHalf2x16(raw_a.y);
    vec3 center_rad = max0(vec3(a_rg, a_bs.x));
    float center_luma = sigma_luma(center_rad);
    float scale_y_init = max(max(center_luma, hist_fast_luma), 0.01);
    float center_sigma_abs = max0(a_bs.y);
#endif

    // Instant early-out on unlit dark pixels (outside emitter range) BEFORE
    // touching the shared full-res guide in bufferObject.2.
    bool has_signal = (center_luma > 1e-4) || (hist_fast_luma > 1e-4) || (hist_penumbra > 1e-3);
    if (!has_signal) {
#if BLOCKLIGHT_FILTER_PASS == 1
        bl_store_spatial_a(texel, full_size, prev_bank, vec3(0.0), 0.0);
#else
        bl_store_output_raw(texel, full_size, prev_bank, uvec2(0u));
#endif
        return;
    }

    uint center_g = shadow_load_guide_raw(texel, full_size, bank);
    float center_z, center_nc;
    sigma_unpack_guide(center_g, center_z, center_nc);
    float center_sigma_rel = center_sigma_abs * rcp(scale_y_init);

    float pixel_footprint = max(
        center_z * 2.0 * abs(gbufferProjectionInverse[1].y) / float(max(full_active.y, 1)),
        0.005
    );
    float penumbra_px = hist_penumbra * rcp(pixel_footprint);

    // Converged zero-variance open lit surfaces skip spatial filtering cleanly.
    float sig_thresh = mix(0.03, 0.08, smoothstep(6.0, 14.0, hist_age));
#if BLOCKLIGHT_FILTER_PASS == 2
    sig_thresh = max(sig_thresh, 0.05);
#endif
    bool needs_filter = center_z > 0.0
        && ((center_sigma_rel >= sig_thresh && center_sigma_abs >= 0.001) || penumbra_px >= 0.85 || hist_age < 5.0);

#if BLOCKLIGHT_FILTER_PASS == 1
    bool fol_hint = ((hist_s1.x >> 26u) & 1u) != 0u && center_z > 0.0 && center_z < 22.0;
    if (!needs_filter && !fol_hint) {
        bl_store_spatial_a(texel, full_size, prev_bank, center_rad, center_sigma_abs);
        return;
    }
#else
    if (!needs_filter) {
        bl_store_output_raw(texel, full_size, prev_bank, uvec2(raw_a.x, raw_a.y & 0xFFFFu));
        return;
    }
#endif

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 center_normal = decode_unit_vector(unpack_unorm_2x8(center_nc));
    vec3 center_normal_view = mat3(gbufferModelView) * center_normal;
    vec3 center_view = sigma_filter_view_pos(
        texel, full_size, jitter, center_z, gbufferProjectionInverse
    );
    vec3 view_dom_light = mat3(gbufferModelView) * decode_unit_vector(unpackUnorm2x16(hist_s1.y));

#if BLOCKLIGHT_FILTER_PASS == 1
    float fol_vis = 1.0;
    if (fol_hint) {
        fol_vis = blocklight_foliage_contact_shadow(
            center_view, center_normal_view, view_dom_light, full_size, full_active, jitter,
            sample_stbn(texel, frameCounter).r
        );
    }
    if (!needs_filter) {
        bl_store_spatial_a(texel, full_size, prev_bank, center_rad * fol_vis, center_sigma_abs);
        return;
    }
#endif

    float young_edge_w = (1.0 - smoothstep(1.0, 4.0, hist_age))
        * smoothstep(0.06, 0.25, center_sigma_rel);
    float noise_blur_w = smoothstep(0.10, 0.42, center_sigma_rel);

#if BLOCKLIGHT_FILTER_PASS == 1
    const float pass_scale = 0.45;
    float min_axis_px = mix(1.0, 2.5, max(young_edge_w, noise_blur_w));
    const float max_axis_px = 8.5;
    const float phi_luma = 3.0;
#else
    const float pass_scale = 0.22;
    float min_axis_px = mix(1.0, 1.5, noise_blur_w);
    const float max_axis_px = 4.5;
    const float phi_luma = 2.4;
#endif

    vec4 axes = sigma_project_tangent_ellipse(
        center_view,
        center_normal_view,
        view_dom_light,
        hist_penumbra,
        pixel_footprint,
        full_active,
        gbufferProjection,
        pass_scale,
        min_axis_px,
        max_axis_px
    );
    vec2 axis_major = axes.xy;
    vec2 axis_minor = axes.zw;

    float max_step_px = max(length(axis_major), length(axis_minor));
    float plane_tol = max(0.03, 1.75 * pixel_footprint * max_step_px);
    float neg_inv_plane_tol_l2 = -1.44269504 * rcp(plane_tol);
    float penumbra_blur_w = max(smoothstep(1.2, 5.5, penumbra_px), 0.75 * noise_blur_w);
    float scale_y = (hist_penumbra > 1e-3) ? max(scale_y_init, 0.05) : scale_y_init;
    float luma_floor = scale_y * mix(0.08, 0.50, penumbra_blur_w);
    luma_floor = max(luma_floor, 2.5 * scale_y * young_edge_w);
    float neg_luma_denom_l2 = -1.44269504 * rcp(max(phi_luma * min(center_sigma_abs, 1.25 * scale_y), luma_floor));

    // Linearized exact plane-distance projection: replaces 8x sigma_filter_view_pos
    // + 3D dot products with 2 FMAs per opposite pair (100% mathematically identical).
    vec2 ray_step_xy = (2.0 * rcp(vec2(full_size)))
        * vec2(gbufferProjectionInverse[0].x, gbufferProjectionInverse[1].y);
    vec2 step_dot_n = ray_step_xy * center_normal_view.xy;
    float center_view_dot_n = dot(center_view, center_normal_view);
    float center_ray_dot_n = center_view_dot_n * rcp(center_z);

    float cvar = center_sigma_abs * center_sigma_abs;
    vec3 rad_sum = 0.25 * center_rad;
    float var_sum = (0.25 * 0.25) * cvar;
    float var_w_sum = 0.25 * cvar;
    float w_sum = 0.25;

#if BLOCKLIGHT_FILTER_PASS == 1
    const float sym_floor = 0.08;
#else
    const float sym_floor = 0.20;
#endif

    // Process the 4 opposite elliptical pairs so unpaired taps perpendicular to
    // a 90-degree inner corner do not pull bright direct light into the crease.
    int pair_n = 4 + int(frameCounter < -1);
    for (int p = 0; p < pair_n; ++p) {
        int dx = (p == 0) ? -1 : ((p == 1) ? 0 : ((p == 2) ? 1 : -1));
        int dy = (p == 3) ? 0 : -1;
        float k = (p == 1 || p == 3) ? 0.125 : 0.0625;

        ivec2 off_a = ivec2(round(float(dx) * axis_major + float(dy) * axis_minor));
        if (off_a == ivec2(0)) {
            off_a = ivec2(dx, dy);
        }
        ivec2 tap_a = texel + off_a;
        ivec2 tap_b = texel - off_a;
        bool in_a = rtgi_in_bounds(tap_a, full_active);
        bool in_b = rtgi_in_bounds(tap_b, full_active);
        float pair_d_dot_n = dot(vec2(off_a), step_dot_n);

        float g_a = 0.0;
        if (in_a) {
            uint tap_g = shadow_load_guide_raw(tap_a, full_size, bank);
            float tap_z, tap_nc;
            sigma_unpack_guide(tap_g, tap_z, tap_nc);
            if (tap_z > 0.0) {
                vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_nc));
                float n_dot = dot(center_normal, tap_normal);
                if (n_dot >= 0.85) {
                    float plane_dist = abs(tap_z * (center_ray_dot_n + pair_d_dot_n) - center_view_dot_n);
                    g_a = pow32(n_dot) * exp2(plane_dist * neg_inv_plane_tol_l2);
                }
            }
        }

        float g_b = 0.0;
        if (in_b) {
            uint tap_g = shadow_load_guide_raw(tap_b, full_size, bank);
            float tap_z, tap_nc;
            sigma_unpack_guide(tap_g, tap_z, tap_nc);
            if (tap_z > 0.0) {
                vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_nc));
                float n_dot = dot(center_normal, tap_normal);
                if (n_dot >= 0.85) {
                    float plane_dist = abs(tap_z * (center_ray_dot_n - pair_d_dot_n) - center_view_dot_n);
                    g_b = pow32(n_dot) * exp2(plane_dist * neg_inv_plane_tol_l2);
                }
            }
        }

        for (int side = 0; side < 2; ++side) {
            float g_cur = (side == 0) ? g_a : g_b;
            if (g_cur <= 0.0) {
                continue;
            }
            bool opp_in = (side == 0) ? in_b : in_a;
            float sym_w = 1.0;
            if (opp_in) {
                float g_opp = (side == 0) ? g_b : g_a;
                sym_w = mix(sym_floor, 1.0, clamp01(g_opp * rcp(max(g_cur, 1e-4))));
            }
            ivec2 tap = (side == 0) ? tap_a : tap_b;

#if BLOCKLIGHT_FILTER_PASS == 1
            vec4 th = bl_load_history_tap(tap, full_size, bank);
            if (th.a < 0.0) {
                continue;
            }
            vec3 tap_rad = th.rgb;
            float tap_luma = sigma_luma(tap_rad);
            float tap_sig = th.a * max(tap_luma, 0.01);
#else
            vec4 tap_a_val = bl_load_spatial_a(tap, full_size, prev_bank);
            vec3 tap_rad = max0(tap_a_val.rgb);
            float tap_luma = sigma_luma(tap_rad);
            float tap_sig = max0(tap_a_val.a);
#endif
            float diff_c = max(abs(tap_luma - center_luma), 0.5 * length(tap_rad - center_rad));
            float w_l = exp2(diff_c * neg_luma_denom_l2);
            float w = k * g_cur * sym_w * w_l;

            float tap_var = tap_sig * tap_sig;
            rad_sum += w * tap_rad;
            var_sum += (w * w) * tap_var;
            var_w_sum += w * tap_var;
            w_sum += w;
        }
    }

    float inv_w = rcp(max(w_sum, eps));
    vec3 out_rad = rad_sum * inv_w;
    float out_var = mix(var_sum * (inv_w * inv_w), var_w_sum * inv_w, 0.35);

#if BLOCKLIGHT_FILTER_PASS == 1
    bl_store_spatial_a(texel, full_size, prev_bank, out_rad * fol_vis, sqrt(max0(out_var)));
#else
    bl_store_output(texel, full_size, prev_bank, out_rad);
#endif
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
