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
uniform usampler2D rtgi_frame_state_sampler;
uniform mat4 gbufferModelView;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform int frameCounter;
uniform vec2 taa_offset;

#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/rt/pt_state.glsl"

#include "/include/lighting/shadows/shadow_denoise.glsl"
#include "/include/lighting/shadows/blocklight_denoise.glsl"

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
    BlocklightHistorySample center_hist = bl_load_history(texel, full_size, bank);

#if BLOCKLIGHT_FILTER_PASS == 1
    vec3 center_rad = center_hist.radiance;
    float center_luma = sigma_luma(center_rad);
    float scale_y_init = max(max(center_luma, center_hist.fast_luma), 0.01);
    float center_sigma_abs = center_hist.sigma_rel * scale_y_init;
#else
    vec4 center_a = bl_load_spatial_a(texel, full_size, prev_bank);
    vec3 center_rad = max0(center_a.rgb);
    float center_luma = sigma_luma(center_rad);
    float scale_y_init = max(max(center_luma, center_hist.fast_luma), 0.01);
    float center_sigma_abs = max0(center_a.a);
#endif

    // Instant early-out on unlit dark pixels (outside emitter range) BEFORE
    // touching the shared full-res guide in bufferObject.2.
    bool has_signal = (center_luma > 1e-4) || (center_hist.fast_luma > 1e-4) || (center_hist.penumbra_world > 1e-3);
    if (!center_hist.valid || center_hist.age <= 0.0 || !has_signal) {
#if BLOCKLIGHT_FILTER_PASS == 1
        bl_store_spatial_a(texel, full_size, prev_bank, center_rad, center_sigma_abs);
#else
        bl_store_output(texel, full_size, prev_bank, center_rad);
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
    float penumbra_px = center_hist.penumbra_world * rcp(pixel_footprint);

    // Converged zero-variance open lit surfaces skip spatial filtering cleanly.
    float sig_thresh = mix(0.03, 0.08, smoothstep(6.0, 14.0, center_hist.age));
#if BLOCKLIGHT_FILTER_PASS == 2
    sig_thresh = max(sig_thresh, 0.05);
#endif
    bool needs_filter = center_z > 0.0
        && (center_sigma_rel >= sig_thresh || penumbra_px >= 0.85 || center_hist.age < 5.0);

    if (!needs_filter) {
#if BLOCKLIGHT_FILTER_PASS == 1
        bl_store_spatial_a(texel, full_size, prev_bank, center_rad, center_sigma_abs);
#else
        bl_store_output(texel, full_size, prev_bank, center_rad);
#endif
        return;
    }

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 center_normal = decode_unit_vector(unpack_unorm_2x8(center_nc));
    vec3 center_normal_view = mat3(gbufferModelView) * center_normal;
    vec3 center_view = sigma_filter_view_pos(
        texel, full_size, jitter, center_z, gbufferProjectionInverse
    );
    vec3 view_dom_light = mat3(gbufferModelView) * center_hist.light_dir;

    float young_edge_w = (1.0 - smoothstep(1.0, 4.0, center_hist.age))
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
        center_hist.penumbra_world,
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
    float penumbra_blur_w = max(smoothstep(1.2, 5.5, penumbra_px), 0.75 * noise_blur_w);
    float scale_y = (center_hist.penumbra_world > 1e-3) ? max(scale_y_init, 0.05) : scale_y_init;
    float luma_floor = scale_y * mix(0.08, 0.50, penumbra_blur_w);
    luma_floor = max(luma_floor, 2.5 * scale_y * young_edge_w);
    float luma_denom = rcp(max(phi_luma * min(center_sigma_abs, 1.25 * scale_y), luma_floor));

    vec3 rad_sum = vec3(0.0);
    float var_sum = 0.0;
    float var_w_sum = 0.0;
    float w_sum = 0.0;

    int nb_n = 9 + int(frameCounter < -1);
    for (int ni = 0; ni < nb_n; ++ni) {
        int dx = (ni % 3) - 1;
        int dy = (ni / 3) - 1;
        float k = sigma_gauss3_weight(dx, dy);

        if (dx == 0 && dy == 0) {
            float cvar = center_sigma_abs * center_sigma_abs;
            rad_sum += k * center_rad;
            var_sum += (k * k) * cvar;
            var_w_sum += k * cvar;
            w_sum += k;
            continue;
        }

        ivec2 offset = ivec2(round(float(dx) * axis_major + float(dy) * axis_minor));
        if (offset == ivec2(0)) {
            offset = ivec2(dx, dy);
        }
        ivec2 tap = texel + offset;
        if (!rtgi_in_bounds(tap, full_active)) {
            continue;
        }

        uint tap_g = shadow_load_guide_raw(tap, full_size, bank);
        float tap_z, tap_nc;
        sigma_unpack_guide(tap_g, tap_z, tap_nc);
        if (tap_z <= 0.0) {
            continue;
        }

        vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_nc));
        float n_dot = dot(center_normal, tap_normal);
        if (n_dot < 0.85) {
            continue;
        }
        float w_n = pow32(n_dot);

        vec3 tap_view = sigma_filter_view_pos(
            tap, full_size, jitter, tap_z, gbufferProjectionInverse
        );
        float plane_dist = abs(dot(tap_view - center_view, center_normal_view));
        float w_z = exp(-plane_dist / plane_tol);

#if BLOCKLIGHT_FILTER_PASS == 1
        bool tap_ok;
        vec4 th = bl_load_history_tap(tap, full_size, bank, tap_ok);
        if (!tap_ok) {
            continue;
        }
        vec3 tap_rad = th.rgb;
        float tap_luma = sigma_luma(tap_rad);
        float tap_sig = th.a * max(tap_luma, 0.01);
#else
        vec4 tap_a = bl_load_spatial_a(tap, full_size, prev_bank);
        vec3 tap_rad = max0(tap_a.rgb);
        float tap_luma = sigma_luma(tap_rad);
        float tap_sig = max0(tap_a.a);
#endif
        float diff_c = max(abs(tap_luma - center_luma), 0.5 * length(tap_rad - center_rad));
        float w_l = exp(-diff_c * luma_denom);
        float w = k * w_n * w_z * w_l;

        float tap_var = tap_sig * tap_sig;
        rad_sum += w * tap_rad;
        var_sum += (w * w) * tap_var;
        var_w_sum += w * tap_var;
        w_sum += w;
    }

    float inv_w = rcp(max(w_sum, eps));
    vec3 out_rad = rad_sum * inv_w;
    float out_var = mix(var_sum * (inv_w * inv_w), var_w_sum * inv_w, 0.35);

#if BLOCKLIGHT_FILTER_PASS == 1
    bl_store_spatial_a(texel, full_size, prev_bank, out_rad, sqrt(max0(out_var)));
#else
    bl_store_output(texel, full_size, prev_bank, out_rad);
#endif
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
