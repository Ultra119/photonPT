// Deferred direct shadow trace + STBN low-sample PCSS + screen-space contact
// shadows + variance-guided temporal accumulation into bufferObject.2.

#include "/include/global.glsl"

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;
uniform sampler2D colortex1; // gbuffer 0
uniform sampler2D colortex2; // gbuffer 1
uniform sampler2D colortex8; // cloud shadow map
uniform usampler2D rtgi_frame_state_sampler;

uniform sampler2D depthtex1;

uniform sampler2D shadowtex0;
uniform sampler2DShadow shadowtex1;
uniform sampler2D shadowcolor0;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;
uniform mat4 gbufferPreviousProjectionInverse;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;
uniform mat4 shadowProjection;
uniform mat4 shadowProjectionInverse;

uniform float near;
uniform float far;
uniform float eyeAltitude;
uniform float frameTimeCounter;
uniform float sunAngle;
uniform int frameCounter;
uniform bool world_age_changed;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;
uniform vec3 light_dir;
uniform vec3 view_light_dir;

// ------------
//   Includes
// ------------

#include "/include/utility/camera_motion.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/utility/stbn.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/rt/rtgi_opaque_depth.glsl"

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
#define RTGI_CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

#include "/include/lighting/shadows/pcss.glsl"
#include "/include/lighting/shadows/ssrt.glsl"
#include "/include/lighting/shadows/shadow_denoise.glsl"

shared vec4 tile_raw[4][8];

bool shadow_material_is_thin_plant(uint material_mask) {
    return material_mask == 2u || material_mask == 3u || material_mask == 4u
        || material_mask == 14u || material_mask == 15u
        || material_mask == 37u || material_mask == 59u;
}

bool shadow_material_has_sss(uint material_mask, vec4 gbuffer_data_1, bool is_lod) {
    bool has_sss = false;
#ifdef HARDCODED_SSS
    if (material_mask == 2u || material_mask == 3u || material_mask == 4u
        || material_mask == 5u || material_mask == 6u || material_mask == 8u
        || material_mask == 14u || material_mask == 15u || material_mask == 31u
        || material_mask == 37u || material_mask == 59u
        || (material_mask >= 64u && material_mask <= 96u && material_mask != 80u)) {
        has_sss = true;
    }
#endif
#if defined SPECULAR_MAPPING && TEXTURE_FORMAT == TEXTURE_FORMAT_LAB
    if (!is_lod) {
        vec2 spec_zw = unpack_unorm_2x8(gbuffer_data_1.w);
        vec2 spec_xy = unpack_unorm_2x8(gbuffer_data_1.z);
        if (spec_xy.y < 229.5 / 255.0 && spec_zw.x >= 64.5 / 255.0) {
            has_sss = true;
        }
    }
#endif
    return has_sss;
}

vec3 shadow_reconstruct_view(ivec2 tap, ivec2 full_size, vec2 jitter, mat4 proj_inv, float linear_z) {
    vec2 ndc_xy = rtgi_raster_ndc(vec2(tap) + 0.5, full_size, jitter);
    vec3 ray = vec3(
        ndc_xy.x * proj_inv[0].x + proj_inv[3].x,
        ndc_xy.y * proj_inv[1].y + proj_inv[3].y,
        -1.0
    );
    return ray * linear_z;
}

bool gather_shadow_history(
    ivec2 full_size,
    ivec2 full_active,
    int prev_bank,
    vec3 scene_pos,
    vec3 world_normal,
    out vec3 hist_shadow,
    out float hist_sss,
    out float hist_m2,
    out float hist_age,
    out float hist_penumbra
) {
    hist_shadow = vec3(0.0);
    hist_sss = 0.0;
    hist_m2 = 0.0;
    hist_age = 0.0;
    hist_penumbra = 0.0;

    if (world_age_changed) {
        return false;
    }

    uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, prev_bank), 0);
    uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, prev_bank), 0);
    vec3 displacement = camera_delta();
    if (frame.y != rtgi_frame_tag || !rtgi_previous_frame(frame.x, uint(frameCounter))
        || full_layout != uvec4(full_size, full_active)
        || dot(displacement, displacement) >= 256.0) {
        return false;
    }

    vec3 prev_view = transform(gbufferPreviousModelView, scene_pos + displacement);
    vec4 clip = gbufferPreviousProjection * vec4(prev_view, 1.0);
    if (!rtgi_finite(clip) || clip.w <= 0.0 || abs(clip.z) > clip.w || prev_view.z >= 0.0) {
        return false;
    }

    vec2 prev_jitter = uintBitsToFloat(frame.zw);
    vec2 prev_pixel = rtgi_raster_position(clip.xy / clip.w, full_size, prev_jitter);
    if (any(lessThan(prev_pixel, vec2(0.0)))
        || any(greaterThanEqual(prev_pixel, vec2(full_active)))) {
        return false;
    }

    vec2 sample_pos = prev_pixel - 0.5;
    ivec2 base = ivec2(floor(sample_pos));
    vec2 frac = clamp01(sample_pos - vec2(base));

    mat3 prev_rot = mat3(gbufferPreviousModelView);
    vec3 prev_normal = prev_rot * world_normal;
    float prev_z = max(-prev_view.z, near);
    float pixel_footprint = max(
        prev_z * 2.0 * abs(gbufferPreviousProjectionInverse[1].y) / float(max(full_active.y, 1)),
        0.005
    );
    float plane_tol = max(0.05, 2.5 * pixel_footprint);

    float w_sum = 0.0;
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            ivec2 tap = base + ivec2(x, y);
            if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, full_active))) {
                continue;
            }
            float bw = (x == 0 ? 1.0 - frac.x : frac.x) * (y == 0 ? 1.0 - frac.y : frac.y);
            if (bw <= 0.0) {
                continue;
            }

            ShadowHistorySample h = shadow_load_history(tap, full_size, prev_bank);
            if (h.age < 1.0 || h.linear_z <= 0.0) {
                continue;
            }

            vec3 tap_world_normal = decode_unit_vector(unpack_unorm_2x8(h.normal_code));
            if (dot(world_normal, tap_world_normal) < 0.90) {
                continue;
            }

            vec3 tap_view = shadow_reconstruct_view(
                tap, full_size, prev_jitter, gbufferPreviousProjectionInverse, h.linear_z
            );
            float plane_dist = abs(dot(tap_view - prev_view, prev_normal));
            if (plane_dist > plane_tol) {
                continue;
            }

            float w = bw * (1.0 - plane_dist / plane_tol);
            hist_shadow += w * h.shadow;
            hist_sss += w * h.sss_depth;
            hist_m2 += w * h.m2;
            hist_age += w * h.age;
            hist_penumbra += w * h.penumbra_world;
            w_sum += w;
        }
    }

    if (w_sum <= 1e-5) {
        return false;
    }

    float inv_w = rcp(w_sum);
    hist_shadow *= inv_w;
    hist_sss *= inv_w;
    hist_m2 *= inv_w;
    hist_age *= inv_w;
    hist_penumbra *= inv_w;
    return true;
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = rtgi_active_size(full_size);
    bool in_active = rtgi_in_bounds(texel, full_active);

    vec3 raw_shadow = vec3(1.0);
    float raw_sss_depth = 0.0;
    float penumbra_world = 0.0;
    float linear_z = 0.0;
    float normal_code = 0.0;
    vec3 flat_normal = vec3(0.0, 1.0, 0.0);
    vec3 position_scene = vec3(0.0);
    bool is_terrain = false;
    bool is_hand = false;

    if (in_active) {
        RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
        is_hand = surface.kind == rtgi_hand;
        is_terrain = surface.kind != rtgi_sky;

        if (is_terrain) {
            vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
            vec3 position_view = rtgi_opaque_view_pos(
                surface, vec2(texel) + 0.5, full_size, jitter
            );
            position_scene = view_to_scene_space(position_view);
            linear_z = max(-position_view.z, near);

            vec4 gbuffer_data_0 = texelFetch(colortex1, texel, 0);
            vec4 gbuffer_data_1 = texelFetch(colortex2, texel, 0);
            uint material_mask = uint(round(255.0 * unpack_unorm_2x8(gbuffer_data_0.y).y));
            normal_code = gbuffer_data_0.z;
            flat_normal = decode_unit_vector(unpack_unorm_2x8(normal_code));
            vec2 light_levels = unpack_unorm_2x8(gbuffer_data_0.w);

            bool is_lod = surface.kind == rtgi_lod;
            bool has_sss = shadow_material_has_sss(material_mask, gbuffer_data_1, is_lod);
            float sss_amount = has_sss ? 1.0 : 0.0;

            float NoL_flat = dot(flat_normal, light_dir);
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
            float cloud_shadows = get_cloud_shadows_fast(colortex8, position_scene);
#else
            const float cloud_shadows = 1.0;
#endif

            bool lit_candidate = cloud_shadows > 1e-4 && (NoL_flat > 1e-3 || has_sss);
            if (!lit_candidate) {
                raw_shadow = vec3(0.0);
            } else {
                vec4 stbn = sample_stbn(texel, frameCounter);
                float shadow_distance_fade = 1.0;
                float sss_depth_near = 0.0;
                float sss_depth_distant = 0.0;

#if INFO >= 3
                const int blocker_steps = 4;
                const int pcf_steps = 4;
#elif INFO == 2
                const int blocker_steps = 4;
                const int pcf_steps = 3;
#else
                const int blocker_steps = 3;
                const int pcf_steps = 3;
#endif
                vec3 shadow_near = get_filtered_shadows_core(
                    position_scene,
                    flat_normal,
                    light_levels.y,
                    cloud_shadows,
                    sss_amount,
                    stbn.rg,
                    blocker_steps,
                    pcf_steps,
                    shadow_distance_fade,
                    sss_depth_near,
                    penumbra_world
                );

                float shadow_distant = 0.0;
                if (shadow_distance_fade >= eps && (NoL_flat > 1e-3 || has_sss)) {
#ifdef SHADOW_SSRT
                    vec2 uv_screen = (vec2(texel) + 0.5) * view_pixel_size * rcp(taau_render_scale);
#ifdef LOD_MOD_ACTIVE
                    float depth_lod = rtgi_lod_depth(texel);
#endif
                    bool is_thin_plant = shadow_material_is_thin_plant(material_mask);
                    shadow_distant = get_screen_space_shadows_dithered(
                        uv_screen,
                        position_view,
                        surface.depth,
#ifdef LOD_MOD_ACTIVE
                        depth_lod,
#endif
                        light_levels.y,
                        NoL_flat,
                        has_sss,
                        is_thin_plant,
                        stbn.b,
                        stbn.rg,
                        sss_depth_distant
                    );
#else
                    shadow_distant = get_lightmap_shadows(light_levels.y);
#endif
                    if (NoL_flat < 1e-3) {
                        shadow_distant = 0.0;
                    }
                }

                float fade = clamp01(shadow_distance_fade);
                raw_shadow = mix(
                    shadow_near,
                    vec3(shadow_distant),
                    fade
                );
                raw_sss_depth = mix(
                    sss_depth_near,
                    sss_depth_distant,
                    fade
                );
                penumbra_world = mix(penumbra_world, 0.12, fade);

#if INFO >= 1
                if (NoL_flat > 1e-3 && max_of(raw_shadow) > eps && !is_hand
                    && !is_lod && shadow_distance_fade < 1.0
                    && (linear_z <= 12.0 || !shadow_material_is_thin_plant(material_mask))) {
                    vec3 flat_normal_view = mat3(gbufferModelView) * flat_normal;
                    raw_shadow *= get_contact_shadow_dithered(
                        position_view, flat_normal_view, stbn.a
                    );
                }
#endif
#ifdef WORLD_OVERWORLD
                // Single unified voxel visibility call site (0 SGPR spills):
                // full cave check when skylight < 2/15, or short 1.25-block
                // solid contact seal on lit non-foliage surfaces (never hits
                // distant occluders or foliage, seals wall-floor creases even
                // under wide cloud-scattered penumbras).
                if (surface.kind == rtgi_world && shadow_distance_fade < 1.0
                    && max_of(raw_shadow) > eps) {
                    float contact_reach = (!has_sss && NoL_flat > 1e-3) ? 1.25 : 0.0;
                    raw_shadow = resolve_cave_shadow(
                        raw_shadow, position_scene, flat_normal, light_levels.y, contact_reach
                    );
                }
#endif
            }
        }
    }

    tile_raw[gl_LocalInvocationID.y][gl_LocalInvocationID.x]
        = vec4(raw_shadow, (in_active && is_terrain && !is_hand) ? 1.0 : 0.0);
    barrier();

    if (!in_active) {
        return;
    }

    int bank = frameCounter & 1;
    if (!is_terrain) {
        shadow_store_history(texel, full_size, bank, vec3(1.0), 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
        return;
    }

    if (is_hand) {
        float l = shadow_luma(raw_shadow);
        shadow_store_history(
            texel, full_size, bank, raw_shadow, raw_sss_depth, l * l, 1.0, 0.0, linear_z, normal_code
        );
        return;
    }

    // 3x3 workgroup-local neighborhood moments for variance-guided anti-ghosting
    // clamping and disocclusion variance initialization.
    ivec2 local_id = ivec2(gl_LocalInvocationID.xy);
    vec3 m1_rgb = vec3(0.0);
    vec3 m2_rgb = vec3(0.0);
    float m1_l = 0.0;
    float m2_l = 0.0;
    float n_count = 0.0;

    for (int dy = -1; dy <= 1; ++dy) {
        int py = local_id.y + dy;
        if (py < 0 || py > 3) {
            continue;
        }
        for (int dx = -1; dx <= 1; ++dx) {
            int px = local_id.x + dx;
            if (px < 0 || px > 7) {
                continue;
            }
            vec4 s = tile_raw[py][px];
            if (s.a > 0.5) {
                m1_rgb += s.rgb;
                m2_rgb += s.rgb * s.rgb;
                float sl = shadow_luma(s.rgb);
                m1_l += sl;
                m2_l += sl * sl;
                n_count += 1.0;
            }
        }
    }

    float inv_n = rcp(max(n_count, 1.0));
    float bessel = n_count > 1.5 ? n_count * rcp(n_count - 1.0) : 1.0;
    vec3 mean_rgb = m1_rgb * inv_n;
    vec3 sigma_rgb = sqrt(max0(m2_rgb * inv_n - mean_rgb * mean_rgb) * bessel);
    float spatial_var = max0(m2_l * inv_n - sqr(m1_l * inv_n)) * bessel;

    vec3 hist_shadow;
    float hist_sss;
    float hist_m2;
    float hist_age;
    float hist_penumbra;
    bool has_history = gather_shadow_history(
        full_size,
        full_active,
        1 - bank,
        position_scene,
        flat_normal,
        hist_shadow,
        hist_sss,
        hist_m2,
        hist_age,
        hist_penumbra
    );

    float raw_l = shadow_luma(raw_shadow);
    vec3 accum_shadow = raw_shadow;
    float accum_sss = raw_sss_depth;
    float accum_m2 = raw_l * raw_l + spatial_var;
    float accum_penumbra = penumbra_world;
    float new_age = 1.0;

    if (has_history) {
        // Tighter clamping on sharp shadows stops moving-door/mob ghosting in
        // 1 frame; wider clamping and deeper history in soft scattered penumbras
        // let 3-4 tap 3D STBN converge smoothly along light-beam edges.
        float penumbra_soft = smoothstep(0.015, 0.22, max(penumbra_world, hist_penumbra));
        float clamp_k = mix(1.35, 2.75, penumbra_soft);
        vec3 clamp_min = max0(mean_rgb - clamp_k * sigma_rgb);
        vec3 clamp_max = mean_rgb + clamp_k * sigma_rgb;
        vec3 clamped_hist = clamp(hist_shadow, clamp_min, clamp_max);

        float clamp_delta = max_of(abs(hist_shadow - clamped_hist));
        float reset_thresh = mix(0.15, 0.35, penumbra_soft);
        if (clamp_delta > reset_thresh) {
            hist_age = min(hist_age, mix(2.0, 4.0, penumbra_soft));
        }

        // Keep animated underwater caustics crisp by capping temporal lag when
        // caustic brightening (> 1.05) is present.
        float soft_max_age = mix(shadow_denoise_max_age, 20.0, penumbra_soft);
        float max_age = max_of(raw_shadow) > 1.05 ? 2.0 : soft_max_age;
        new_age = min(hist_age + 1.0, max_age);
        float alpha = rcp(new_age);

        accum_shadow = mix(clamped_hist, raw_shadow, alpha);
        accum_sss = mix(hist_sss, raw_sss_depth, alpha);
        accum_m2 = mix(hist_m2, raw_l * raw_l, alpha);
        accum_penumbra = mix(hist_penumbra, penumbra_world, max(alpha, 0.15));

        // Seed spatial variance on young disoccluded pixels so the spatial
        // filter cleans frame-1 edges without waiting for temporal build-up.
        if (new_age < 4.0) {
            float accum_l = shadow_luma(accum_shadow);
            float temp_var = max0(accum_m2 - accum_l * accum_l);
            float boosted_var = max(temp_var, spatial_var * (1.0 - new_age * 0.25));
            accum_m2 = accum_l * accum_l + boosted_var;
        }
    }

    shadow_store_history(
        texel,
        full_size,
        bank,
        accum_shadow,
        accum_sss,
        accum_m2,
        new_age,
        accum_penumbra,
        linear_z,
        normal_code
    );
}
