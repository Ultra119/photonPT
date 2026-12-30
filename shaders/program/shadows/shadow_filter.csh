// 2-pass Wave32 SIGMA anisotropic elliptical joint-bilateral shadow denoiser.
// Projects the circular sun cone onto the receiver's 3D tangent plane into a
// screen-space ellipse (major axis elongated along light_dir by 1/max(NoL,0.20),
// minor axis perpendicular) so grazing sunset penumbras denoise smoothly without
// bleeding perpendicular to shadow edges.
//   SHADOW_FILTER_PASS == 1 (deferred3_f): wide ellipse, reads temporal history -> writes spatial_a
//   SHADOW_FILTER_PASS == 2 (deferred3_g): fine ellipse (half radius, min 1px), reads spatial_a -> writes final output

#include "/include/global.glsl"

#ifdef SHADOW_PCF

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

#ifndef SHADOW_FILTER_PASS
#define SHADOW_FILTER_PASS 1
#endif

uniform sampler2D depthtex1;
uniform mat4 gbufferModelView;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform vec3 view_light_dir;
uniform int frameCounter;
uniform vec2 taa_offset;

#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/shadows/shadow_denoise.glsl"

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
    float center_sigma = center_hist.sigma;
#else
    vec4 center_a = shadow_load_spatial_a(texel, full_size);
    vec3 center_shadow = center_a.rgb;
    float center_sigma = max0(center_a.a);
#endif
    float center_luma = shadow_luma(center_shadow);

    float pixel_footprint = max(
        center_hist.linear_z * 2.0 * abs(gbufferProjectionInverse[1].y)
            / float(max(full_active.y, 1)),
        0.005
    );
    float penumbra_px = center_hist.penumbra_world * rcp(pixel_footprint);

    // Only filter pixels with temporal noise or inside a soft penumbra transition
    // (deep umbra & pure sunlight early-out cleanly without pulling light across edges).
    bool in_transition = center_luma > 0.015 && center_luma < 0.985;
    bool needs_filter = center_hist.age > 0.0
        && center_hist.linear_z > 0.0
        && (center_sigma >= 0.035 || (in_transition && penumbra_px >= 1.15));

    if (!needs_filter) {
#if SHADOW_FILTER_PASS == 1
        shadow_store_spatial_a(texel, full_size, center_shadow, center_sigma);
#else
        shadow_store_output(texel, full_size, center_shadow, center_hist.sss_depth);
#endif
        return;
    }

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 center_normal = decode_unit_vector(unpack_unorm_2x8(center_hist.normal_code));
    vec3 center_normal_view = mat3(gbufferModelView) * center_normal;
    vec3 center_view = sigma_filter_view_pos(
        texel, full_size, jitter, center_hist.linear_z, gbufferProjectionInverse
    );

    // Young/moving 1-SPP silhouette edges (age < 4, noisy binary 0/1 samples)
    // have edge_zone == 0 and need a wider 2.5px -> 1px a-trous cascade to
    // smooth STBN edge dithering on frame 1 without affecting static shadows
    // (where young_edge_w == 0) or solid interior/sunlit ground (sigma ~ 0).
    float young_edge_w = (1.0 - smoothstep(1.0, 4.0, center_hist.age))
        * smoothstep(0.06, 0.22, center_sigma);

#if SHADOW_FILTER_PASS == 1
    // PT_SHADOWS already traces the full physical cone penumbra; keep spatial
    // filtering scaled to STBN blue-noise removal (max 6 + 3 px) so edges stay
    // smooth on frame 1 without inflating beam width.
    const float pass_scale = 0.35;
    float min_axis_px = mix(1.0, 2.5, young_edge_w);
    const float max_axis_px = 6.0;
    const float phi_luma = 2.2;
#else
    const float pass_scale = 0.18;
    const float min_axis_px = 1.0;
    const float max_axis_px = 3.0;
    const float phi_luma = 1.8;
#endif

    vec4 axes = sigma_project_tangent_ellipse(
        center_view,
        center_normal_view,
        view_light_dir,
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
    float penumbra_blur_w = smoothstep(1.5, 6.0, penumbra_px);
    float edge_zone = clamp01(4.0 * center_luma * (1.0 - center_luma));
    float luma_floor = mix(0.025, 0.32, penumbra_blur_w * edge_zone);
    luma_floor = max(luma_floor, 3.0 * young_edge_w);
    float luma_denom = rcp(max(phi_luma * min(center_sigma, 0.25), luma_floor));

    vec3 shadow_sum = vec3(0.0);
    float var_sum = 0.0;
    float var_w_sum = 0.0;
    float w_sum = 0.0;

    int nb_n = 9 + int(frameCounter < -1);
    for (int ni = 0; ni < nb_n; ++ni) {
        int dx = (ni % 3) - 1;
        int dy = (ni / 3) - 1;
        float k = sigma_gauss3_weight(dx, dy);

        if (dx == 0 && dy == 0) {
            float cvar = center_sigma * center_sigma;
            shadow_sum += k * center_shadow;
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

        ShadowHistorySample tap_hist = shadow_load_history(tap, full_size, bank);
        if (tap_hist.age <= 0.0 || tap_hist.linear_z <= 0.0) {
            continue;
        }

        vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_hist.normal_code));
        float n_dot = dot(center_normal, tap_normal);
        if (n_dot < 0.85) {
            continue;
        }
        float w_n = pow32(n_dot);

        vec3 tap_view = sigma_filter_view_pos(
            tap, full_size, jitter, tap_hist.linear_z, gbufferProjectionInverse
        );
        float plane_dist = abs(dot(tap_view - center_view, center_normal_view));
        float w_z = exp(-plane_dist / plane_tol);

#if SHADOW_FILTER_PASS == 1
        vec3 tap_shadow = tap_hist.shadow;
        float tap_var = tap_hist.sigma * tap_hist.sigma;
#else
        vec4 tap_a = shadow_load_spatial_a(tap, full_size);
        vec3 tap_shadow = tap_a.rgb;
        float tap_var = max0(tap_a.a) * max0(tap_a.a);
#endif
        float tap_luma = shadow_luma(tap_shadow);
        float w_l = exp(-abs(tap_luma - center_luma) * luma_denom);
        float w = k * w_n * w_z * w_l;

        shadow_sum += w * tap_shadow;
        var_sum += (w * w) * tap_var;
        var_w_sum += w * tap_var;
        w_sum += w;
    }

    float inv_w = rcp(max(w_sum, eps));
    vec3 out_shadow = shadow_sum * inv_w;
    float out_var = mix(var_sum * (inv_w * inv_w), var_w_sum * inv_w, 0.35);

#if SHADOW_FILTER_PASS == 1
    shadow_store_spatial_a(texel, full_size, out_shadow, sqrt(max0(out_var)));
#else
    shadow_store_output(texel, full_size, out_shadow, center_hist.sss_depth);
#endif
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
