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

#if SHADOW_FILTER_PASS == 2
// Shared 10x10 tile cache for stride=1 pass: cuts penumbra SSBO reads by 5.7x
// while zero-overhead early-outing tiles where all 64 pixels are converged.
shared vec4 tile_shadow_var[10][10];
shared vec3 tile_guide[10][10]; // (linear_z, normal_code, valid_flag)
shared uint tile_needs_filter;
#endif

vec3 shadow_filter_view_pos(ivec2 tap, ivec2 full_size, vec2 jitter, float linear_z) {
    vec2 ndc_xy = rtgi_raster_ndc(vec2(tap) + 0.5, full_size, jitter);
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
    bool in_active = rtgi_in_bounds(texel, full_active);
#if SHADOW_FILTER_PASS == 1
    if (!in_active) {
        return;
    }
#endif

    int bank = frameCounter & 1;
    ShadowHistorySample center_hist;
    vec3 center_shadow = vec3(1.0);
    float center_luma = 1.0;
    float center_var = 0.0;

    if (in_active) {
        center_hist = shadow_load_history(texel, full_size, bank);
#if SHADOW_FILTER_PASS == 1
        center_shadow = center_hist.shadow;
        center_luma = shadow_luma(center_shadow);
        center_var = max0(center_hist.m2 - center_luma * center_luma);
#else
        vec4 center_a = shadow_load_spatial_a(texel, full_size);
        center_shadow = center_a.rgb;
        center_luma = shadow_luma(center_shadow);
        center_var = max0(center_a.a);
#endif
    } else {
        center_hist.age = 0.0;
        center_hist.penumbra_world = 0.0;
        center_hist.linear_z = 0.0;
        center_hist.normal_code = 0.0;
        center_hist.sss_depth = 0.0;
    }

    float pixel_footprint = max(
        center_hist.linear_z * 2.0 * abs(gbufferProjectionInverse[1].y)
            / float(max(full_active.y, 1)),
        0.005
    );
    float penumbra_px = center_hist.penumbra_world * rcp(pixel_footprint);

    bool needs_filter = in_active
        && center_hist.age > 0.0
        && center_hist.linear_z > 0.0
        && (center_var >= 1e-4 || penumbra_px >= 1.25);

#if SHADOW_FILTER_PASS == 2
    ivec2 local_id = ivec2(gl_LocalInvocationID.xy);
    if (gl_LocalInvocationIndex == 0u) {
        tile_needs_filter = 0u;
    }
    tile_shadow_var[local_id.y + 1][local_id.x + 1] = vec4(center_shadow, center_var);
    tile_guide[local_id.y + 1][local_id.x + 1] = vec3(
        center_hist.linear_z,
        center_hist.normal_code,
        (in_active && center_hist.age > 0.0 && center_hist.linear_z > 0.0) ? 1.0 : 0.0
    );
    barrier();
    if (needs_filter) {
        tile_needs_filter = 1u;
    }
    barrier();

    if (tile_needs_filter == 0u) {
        if (in_active) {
            shadow_store_output(texel, full_size, center_shadow, center_hist.sss_depth);
        }
        return;
    }

    // Collaboratively load the 36 border pixels of the 10x10 halo (indices 0..35).
    uint tid = gl_LocalInvocationIndex;
    if (tid < 36u) {
        int hx, hy;
        if (tid < 10u) {
            hx = int(tid);
            hy = 0;
        } else if (tid < 20u) {
            hx = int(tid - 10u);
            hy = 9;
        } else if (tid < 28u) {
            hx = 0;
            hy = int(tid - 20u) + 1;
        } else {
            hx = 9;
            hy = int(tid - 28u) + 1;
        }
        ivec2 halo_texel = ivec2(gl_WorkGroupID.xy) * 8 + ivec2(hx - 1, hy - 1);
        if (rtgi_in_bounds(halo_texel, full_active)) {
            ShadowHistorySample hh = shadow_load_history(halo_texel, full_size, bank);
            vec4 ha = shadow_load_spatial_a(halo_texel, full_size);
            tile_shadow_var[hy][hx] = vec4(ha.rgb, max0(ha.a));
            tile_guide[hy][hx] = vec3(
                hh.linear_z,
                hh.normal_code,
                (hh.age > 0.0 && hh.linear_z > 0.0) ? 1.0 : 0.0
            );
        } else {
            tile_shadow_var[hy][hx] = vec4(1.0, 1.0, 1.0, 0.0);
            tile_guide[hy][hx] = vec3(0.0);
        }
    }
    barrier();

    if (!in_active) {
        return;
    }
    if (!needs_filter) {
        shadow_store_output(texel, full_size, center_shadow, center_hist.sss_depth);
        return;
    }
#else
    // Early-out for sky, hand, deep umbra, open sunlight, and crisp contact
    // corners with negligible variance (0 neighbor reads).
    if (!needs_filter) {
        shadow_store_spatial_a(texel, full_size, center_shadow, center_var);
        return;
    }
#endif

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 center_normal = decode_unit_vector(unpack_unorm_2x8(center_hist.normal_code));
    vec3 center_normal_view = mat3(gbufferModelView) * center_normal;
    vec3 center_view = shadow_filter_view_pos(texel, full_size, jitter, center_hist.linear_z);

#if SHADOW_FILTER_PASS == 1
    int stride = clamp(int(round(0.35 * penumbra_px)), 2, 6);
    const float phi_luma = 4.0;
#else
    const int stride = 1;
    const float phi_luma = 3.5;
#endif

    float plane_tol = max(0.03, 1.75 * pixel_footprint * float(stride));
    float sigma_l = sqrt(max(center_var, 1e-5));
    // Geometry weights (w_n * w_z) strictly block bleed across 90-degree walls
    // and depth jumps; on coplanar surfaces, relax luma edge-stopping smoothly
    // with penumbra_px so wide soft/cloud-scattered shadows blur cleanly.
    float penumbra_blur_w = smoothstep(1.25, 6.0, penumbra_px);
    float luma_floor = mix(0.015, 0.75, penumbra_blur_w);
    float luma_denom = rcp(max(phi_luma * sigma_l, luma_floor));

    vec3 shadow_sum = vec3(0.0);
    float var_sum = 0.0;
    float var_w_sum = 0.0;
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
                var_w_sum += k * center_var;
                w_sum += k;
                continue;
            }

#if SHADOW_FILTER_PASS == 1
            ShadowHistorySample tap_hist = shadow_load_history(tap, full_size, bank);
            if (tap_hist.age <= 0.0 || tap_hist.linear_z <= 0.0) {
                continue;
            }
            float tap_linear_z = tap_hist.linear_z;
            float tap_normal_code = tap_hist.normal_code;
            vec3 tap_shadow = tap_hist.shadow;
            float tap_luma = shadow_luma(tap_shadow);
            float tap_var = max0(tap_hist.m2 - tap_luma * tap_luma);
#else
            vec3 tg = tile_guide[local_id.y + 1 + dy][local_id.x + 1 + dx];
            if (tg.z < 0.5) {
                continue;
            }
            float tap_linear_z = tg.x;
            float tap_normal_code = tg.y;
            vec4 tap_a = tile_shadow_var[local_id.y + 1 + dy][local_id.x + 1 + dx];
            vec3 tap_shadow = tap_a.rgb;
            float tap_luma = shadow_luma(tap_shadow);
            float tap_var = tap_a.a;
#endif

            vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_normal_code));
            float n_dot = dot(center_normal, tap_normal);
            if (n_dot < 0.85) {
                continue;
            }
            float w_n = pow32(n_dot);

            vec3 tap_view = shadow_filter_view_pos(tap, full_size, jitter, tap_linear_z);
            float plane_dist = abs(dot(tap_view - center_view, center_normal_view));
            float w_z = exp(-plane_dist / plane_tol);

            float w_l = exp(-abs(tap_luma - center_luma) * luma_denom);
            float w = k * w_n * w_z * w_l;

            shadow_sum += w * tap_shadow;
            var_sum += (w * w) * tap_var;
            var_w_sum += w * tap_var;
            w_sum += w;
        }
    }

    float inv_w = rcp(max(w_sum, eps));
    vec3 out_shadow = shadow_sum * inv_w;
    float out_var = mix(var_sum * (inv_w * inv_w), var_w_sum * inv_w, 0.35);

#if SHADOW_FILTER_PASS == 1
    shadow_store_spatial_a(texel, full_size, out_shadow, out_var);
#else
    shadow_store_output(texel, full_size, out_shadow, center_hist.sss_depth);
#endif
}
