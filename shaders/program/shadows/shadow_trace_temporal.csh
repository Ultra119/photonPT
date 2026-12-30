// Deferred direct shadow trace + Hybrid Voxel-First Cone PT Shadows (PT_SHADOWS)
// with Cone-Projected Shadow-Map Residual, U5 Cloud-to-Ground Coupling, and
// Wave32 SIGMA Dual-History temporal accumulation into bufferObject.2.

#include "/include/global.glsl"

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

// ------------
//   Uniforms
// ------------

uniform sampler2D colortex1; // gbuffer 0
uniform sampler2D colortex2; // gbuffer 1
uniform sampler2D colortex4; // sky map (ambient/sun colors for U5 cloud-edge tint)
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

uniform mat4 shadowModelView;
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

#include "/include/sky/projection.glsl"
#include "/include/utility/camera_motion.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/utility/stbn.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/rt/rtgi_opaque_depth.glsl"

#if defined WORLD_OVERWORLD || defined WORLD_END
#ifndef VOXEL_DDA_AIR_PREFETCH
#define VOXEL_DDA_AIR_PREFETCH 4
#endif
#include "/include/lighting/rt/voxel_samplers.glsl"
#include "/include/lighting/rt/voxel_dda.glsl"
#include "/include/lighting/shadows/common.glsl"
#include "/include/lighting/shadows/distortion.glsl"
#include "/include/surface/water_caustics.glsl"
#endif

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
#define RTGI_CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

#include "/include/lighting/shadows/ssrt.glsl"
#include "/include/lighting/shadows/shadow_denoise.glsl"

shared vec4 tile_raw[4][8];
shared vec2 tile_aux[4][8]; // x: penumbra_world, y: raw_sss_depth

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

#if defined WORLD_OVERWORLD || defined WORLD_END
vec3 sample_sun_cone(vec3 dir, float tan_radius, vec2 u) {
    if (tan_radius <= 1e-5) {
        return dir;
    }
    float r = sqrt(clamp01(u.x)) * tan_radius;
    float phi = tau * u.y;
    vec3 up = abs(dir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_u = normalize(cross(up, dir));
    vec3 t_v = cross(dir, t_u);
    return normalize(dir + r * (cos(phi) * t_u + sin(phi) * t_v));
}

// 2-tap antithetic STBN-jittered shadowtex0 thickness estimator for foliage/SSS.
// Eliminates the static diagonal shadow-map texel grid and flickering cutout
// hole boundaries on backlit leaves (NoL_flat <= 0) while preserving physical
// multi-block canopy depth and staying 0-VGPR-overhead via temporal SIGMA EMA.
float sample_pt_sss_depth(
    vec3 scene_pos,
    float shadow_texel_world,
    float depth_to_world,
    vec2 stbn_rg
) {
    vec3 up = abs(light_dir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_u = normalize(cross(up, light_dir));
    vec3 t_v = cross(light_dir, t_u);

    float sss_r = clamp(0.16 + 2.2 * shadow_texel_world, 0.16, 0.42);
    float r = sqrt(clamp01(stbn_rg.x)) * sss_r;
    float phi = tau * stbn_rg.y;
    vec3 jitter_off = r * (cos(phi) * t_u + sin(phi) * t_v);

    // Sample around unbiased scene_pos (nudged 0.02m sunward to clear own face)
    // so backlit leaves never inherit -light_dir normal-bias texel stepping.
    vec3 base_pos = scene_pos + light_dir * 0.02;
    float depth_sum = 0.0;
    float w_sum = 0.0;
    int sss_n = 2 + int(frameCounter < -1);
    for (int si = 0; si < sss_n; ++si) {
        vec3 p = base_pos + ((si == 0) ? jitter_off : -jitter_off);
        vec3 s_clip = project_ortho(shadowProjection, transform(shadowModelView, p));
        vec3 s_scr = distort_shadow_space(s_clip) * 0.5 + 0.5;
        if (clamp01(s_scr.xy) != s_scr.xy) {
            continue;
        }
        ivec2 tx = clamp(
            ivec2(s_scr.xy * float(shadow_map_res)),
            ivec2(0),
            ivec2(shadow_map_res - 1)
        );
        float d0 = texelFetch(shadowtex0, tx, 0).x;
        depth_sum += max0(s_scr.z - d0) * (0.5 * depth_to_world);
        w_sum += 1.0;
    }
    return w_sum > 0.0 ? (depth_sum * rcp(w_sum)) : 0.0;
}

// Cone-Projected Shadow-Map Residual with 1-fetch Voxel Disambiguation:
// Captures waving leaves, grass, fences, bars, doors, mobs, player, and distant
// mountains beyond the voxel clipmap while rejecting distorted shadow-map texels
// originating from exact-shape solid voxels already cleared by trace_sun_voxel_cone().
vec3 evaluate_pt_shadow_residual(
    vec3 scene_pos,
    vec3 flat_normal,
    vec3 sun_ray,
    float eff_sun_tan,
    float NoL_flat,
    bool has_sss,
    bool is_receiver_exact_voxel,
    bool voxel_has_glass,
    float probe_rand,
    vec2 sss_stbn,
    out float distance_fade,
    out float sss_depth,
    inout float hit_dist
) {
    sss_depth = 0.0;

    vec3 shadow_view_unbiased = transform(shadowModelView, scene_pos);
    vec2 shadow_clip_xy_unbiased
        = project_ortho(shadowProjection, shadow_view_unbiased).xy;
    float bias_distortion = get_distortion_factor(shadow_clip_xy_unbiased);
    float shadow_texel_world
        = (2.0 * abs(shadowProjectionInverse[0].x) * shadow_map_pixel_size)
        * (sqr(bias_distortion) * rcp(1.0 - SHADOW_DISTORTION));
    vec3 bias = get_shadow_bias(flat_normal, NoL_flat, shadow_texel_world);

    vec3 shadow_view_pos = transform(shadowModelView, scene_pos + bias);
    vec3 shadow_clip_pos = project_ortho(shadowProjection, shadow_view_pos);
    vec3 shadow_screen_pos = distort_shadow_space(shadow_clip_pos) * 0.5 + 0.5;

    distance_fade = get_shadow_distance_fade(scene_pos, shadow_screen_pos);
    if (distance_fade >= 1.0) {
        return vec3(1.0);
    }

    bool center_in_bounds = clamp01(shadow_screen_pos.xy) == shadow_screen_pos.xy;
    float depth_to_world
        = 2.0 * abs(shadowProjectionInverse[2].z) * rcp(SHADOW_DEPTH_SCALE);

    if (has_sss && center_in_bounds) {
        sss_depth = sample_pt_sss_depth(
            scene_pos, shadow_texel_world, depth_to_world, sss_stbn
        );
    }

    if (NoL_flat <= 1e-3) {
        return vec3(0.0);
    }

    float center_d0 = 1.0;
    if (center_in_bounds) {
        ivec2 c_texel = clamp(
            ivec2(shadow_screen_pos.xy * float(shadow_map_res)),
            ivec2(0),
            ivec2(shadow_map_res - 1)
        );
        center_d0 = texelFetch(shadowtex0, c_texel, 0).x;
    }

    // Project cone offset strictly onto the receiver's 3D tangent plane so
    // tap_scene NEVER dips below flat ground/walls (dot(delta_tang, N) == 0),
    // while preserving the exact ortho shadow_clip.xy of (scene_pos + d_cone * sun_ray).
    float d_center = (center_in_bounds && center_d0 < shadow_screen_pos.z)
        ? max0(shadow_screen_pos.z - center_d0) * depth_to_world
        : 0.0;
    float d_cone = (d_center > 0.05)
        ? min(d_center, 32.0)
        : mix(0.5, 6.0, probe_rand);

    float NoS = dot(sun_ray, flat_normal);
    vec3 delta_tang = sun_ray - light_dir * (NoS * rcp(max(NoL_flat, 0.25)));
    float tang_len = length(delta_tang);
    float max_tang = max(eff_sun_tan * 2.5, 1e-4);
    if (tang_len > max_tang) {
        delta_tang *= max_tang * rcp(tang_len);
    }

    // Enforce a bounded tangent-plane STBN radius [aa_world, 0.26m] for
    // single-layer shadowtex1 residual shadows:
    // - lower bound (aa_world) anti-aliases square shadowtex1 texels on static
    //   player/mob silhouettes without affecting voxel geometry;
    // - upper bound (0.26m) prevents a distant tree's shadowtex0 depth (25m)
    //   from overshooting sideways off a near player/mob (2m) into tree gaps!
    float aa_world = clamp(0.90 * shadow_texel_world, 0.015, 0.14);
    float raw_radius = d_cone * eff_sun_tan;
    float target_radius = clamp(raw_radius, aa_world, 0.26);
    float radius_scale = target_radius * rcp(max(raw_radius, 1e-4));
    vec3 tap_scene = scene_pos + bias + delta_tang * (d_cone * radius_scale);
    vec3 tap_clip = project_ortho(shadowProjection, transform(shadowModelView, tap_scene));
    vec3 tap_screen = distort_shadow_space(tap_clip) * 0.5 + 0.5;
    if (clamp01(tap_screen.xy) != tap_screen.xy) {
        return vec3(1.0);
    }

    float vis = texture(shadowtex1, tap_screen);
    ivec2 tap_texel = clamp(
        ivec2(tap_screen.xy * float(shadow_map_res)),
        ivec2(0),
        ivec2(shadow_map_res - 1)
    );
    float tap_d0 = texelFetch(shadowtex0, tap_texel, 0).x;

    // 1-fetch Voxel Disambiguation (strictly local acne/corner range):
    // reject distorted shadow-map self-shadowing & wall-corner aliases near
    // the receiver, NEVER rejecting distant (2..56m) hits where a near entity
    // (player/mob) can stand in front of a distant solid tree trunk or wall!
    if (vis < 0.99) {
        float d_occ = max0(tap_screen.z - tap_d0) * depth_to_world;
        bool reject_voxel_alias = false;
        float alias_max_dist = max(1.0, 2.5 * shadow_texel_world);
        if (d_occ < alias_max_dist) {
            if (is_receiver_exact_voxel && d_occ < min(0.24, 0.85 * shadow_texel_world)) {
                reject_voxel_alias = true;
            } else {
                vec3 p_blocker_vox = scene_to_voxel_space(
                    tap_scene + light_dir * max(d_occ - 0.10, 0.0)
                );
                ivec3 b_cell = ivec3(floor(p_blocker_vox));
                if (is_inside_voxel_grid(b_cell)) {
                    uint bp = texelFetch(voxel_sampler, b_cell, 0).r;
                    reject_voxel_alias = voxel_is_exact_sun_occluder(bp);
                }
            }
        }
        if (reject_voxel_alias) {
            vis = 1.0;
        } else {
            hit_dist = min(hit_dist, max(d_occ, 0.15));
        }
    }

    if (vis <= eps) {
        return vec3(0.0);
    }

    vec3 res = vec3(vis);

#if defined SHADOW_COLOR || defined WATER_CAUSTICS
    float scene_dist_sq = dot(scene_pos, scene_pos);
    float color_caustics_weight
        = 1.0 - smoothstep(sqr(80.0), sqr(128.0), scene_dist_sq);
    if (color_caustics_weight > eps && tap_d0 < tap_screen.z) {
        vec4 sc = texelFetch(shadowcolor0, tap_texel, 0);
        if (sc.a > 0.5) {
            float water_depth = max0(tap_screen.z - tap_d0) * depth_to_world;
            vec3 water_ext = sc.rgb * 2.0 + vec3(WATER_SCATTERING);
            vec3 water_trans = exp(-water_ext * water_depth);
#ifdef WATER_CAUSTICS
            vec3 caustics = get_projected_water_caustics(
                scene_pos + cameraPosition,
                light_dir,
                water_depth
            );
            vec3 water_mod = water_trans * mix(vec3(1.0), caustics, color_caustics_weight);
#else
            vec3 water_mod = water_trans;
#endif
            res *= mix(vec3(1.0), water_mod, color_caustics_weight);
        }
#ifdef SHADOW_COLOR
        else if (!voxel_has_glass && max_of(sc.rgb) > eps) {
            // Distant or non-voxel stained-glass fallback: skip near-field
            // shadow-map texels already resolved with exact 3D voxel geometry
            // by trace_sun_voxel_cone() so rotated shadow-map edges never paint
            // sawtooth colored fringes alongside nearby stained glass.
            float d_glass = max0(tap_screen.z - tap_d0) * depth_to_world;
            bool near_voxel_resolved = is_receiver_exact_voxel
                && d_glass < (rt_primary_max_distance - 2.0)
                && is_inside_voxel_grid(ivec3(floor(
                    scene_to_voxel_space(scene_pos + light_dir * d_glass)
                )));
            if (!near_voxel_resolved) {
                res *= mix(vec3(1.0), clamp01(sc.rgb * 4.0), color_caustics_weight);
            }
        }
#endif
    }
#endif

    return res;
}
#endif

// Reconstruct previous view-space position directly from gbufferPreviousProjection
// (Iris does not expose gbufferPreviousProjectionInverse). Exact even across FOV changes.
vec3 shadow_reconstruct_prev_view(
    ivec2 tap, ivec2 full_size, vec2 jitter, vec2 inv_proj_xy, vec2 proj_off_xy, float linear_z
) {
    vec2 ndc_xy = rtgi_raster_ndc(vec2(tap) + 0.5, full_size, jitter);
    vec3 ray = vec3(
        ndc_xy.x * inv_proj_xy.x + proj_off_xy.x,
        ndc_xy.y * inv_proj_xy.y + proj_off_xy.y,
        -1.0
    );
    return ray * linear_z;
}

bool gather_shadow_history(
    ivec2 texel,
    ivec2 full_size,
    ivec2 full_active,
    int prev_bank,
    vec3 world_normal,
    float cur_linear_z,
    out vec3 hist_shadow,
    out float hist_sss,
    out float hist_fast_luma,
    out float hist_sigma,
    out float hist_age,
    out float hist_penumbra
) {
    hist_shadow = vec3(0.0);
    hist_sss = 0.0;
    hist_fast_luma = 0.0;
    hist_sigma = 0.0;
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

    // Exact stationary-camera 1-tap path: under TAA, subpixel jitter shifts
    // prev_pixel by +/-0.5 px every frame even when the camera is completely
    // still; running 2x2 bilinear reprojection every frame causes repeated
    // temporal diffusion and asymmetric dark erosion of sunbeam edges.
    bool cam_exact_static = dot(displacement, displacement) < 1e-8
        && max_of(abs(gbufferModelView[0].xyz - gbufferPreviousModelView[0].xyz)) < 1e-5
        && max_of(abs(gbufferModelView[1].xyz - gbufferPreviousModelView[1].xyz)) < 1e-5
        && max_of(abs(gbufferModelView[2].xyz - gbufferPreviousModelView[2].xyz)) < 1e-5;
    if (cam_exact_static) {
        ShadowHistorySample h = shadow_load_history(texel, full_size, prev_bank);
        if (h.age >= 1.0 && h.linear_z > 0.0) {
            vec3 tap_world_normal = decode_unit_vector(unpack_unorm_2x8(h.normal_code));
            float z_tol = max(0.05, 0.03 * cur_linear_z);
            if (dot(world_normal, tap_world_normal) >= 0.90
                && abs(h.linear_z - cur_linear_z) <= z_tol) {
                hist_shadow = h.shadow;
                hist_sss = h.sss_depth;
                hist_fast_luma = h.fast_luma;
                hist_sigma = h.sigma;
                hist_age = h.age;
                hist_penumbra = h.penumbra_world;
                return true;
            }
        }
        return false;
    }

    // Reconstruct scene position from linear_z only when the camera moved,
    // avoiding 3 VGPRs held across the LDS barrier and 3x3 neighborhood loop.
    vec2 cur_jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec2 cur_ndc_xy = rtgi_raster_ndc(vec2(texel) + 0.5, full_size, cur_jitter);
    vec2 cur_inv_proj = vec2(
        rcp(gbufferProjection[0].x),
        rcp(gbufferProjection[1].y)
    );
    vec2 cur_proj_off = vec2(
        gbufferProjection[2].x * cur_inv_proj.x,
        gbufferProjection[2].y * cur_inv_proj.y
    );
    vec3 cur_view = vec3(
        cur_ndc_xy.x * cur_inv_proj.x + cur_proj_off.x,
        cur_ndc_xy.y * cur_inv_proj.y + cur_proj_off.y,
        -1.0
    ) * cur_linear_z;
    vec3 scene_pos = view_to_scene_space(cur_view);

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

    vec2 prev_inv_proj = vec2(
        rcp(gbufferPreviousProjection[0].x),
        rcp(gbufferPreviousProjection[1].y)
    );
    vec2 prev_proj_off = vec2(
        gbufferPreviousProjection[2].x * prev_inv_proj.x,
        gbufferPreviousProjection[2].y * prev_inv_proj.y
    );

    mat3 prev_rot = mat3(gbufferPreviousModelView);
    vec3 prev_normal = prev_rot * world_normal;
    float prev_z = max(-prev_view.z, near);
    float pixel_footprint = max(
        prev_z * 2.0 * abs(prev_inv_proj.y) / float(max(full_active.y, 1)),
        0.005
    );
    float plane_tol = max(0.05, 2.5 * pixel_footprint);

    vec2 sample_pos = prev_pixel - 0.5;
    ivec2 base = ivec2(floor(sample_pos));
    vec2 frac = clamp01(sample_pos - vec2(base));

    float w_sum = 0.0;
    int tap_count = 4 + int(frameCounter < -1);
    for (int ti = 0; ti < tap_count; ++ti) {
        int x = ti & 1;
        int y = ti >> 1;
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

        vec3 tap_view = shadow_reconstruct_prev_view(
            tap, full_size, prev_jitter, prev_inv_proj, prev_proj_off, h.linear_z
        );
        float plane_dist = abs(dot(tap_view - prev_view, prev_normal));
        if (plane_dist > plane_tol) {
            continue;
        }

        float w = bw * (1.0 - plane_dist / plane_tol);
        hist_shadow += w * h.shadow;
        hist_sss += w * h.sss_depth;
        hist_fast_luma += w * h.fast_luma;
        hist_sigma += w * h.sigma;
        hist_age += w * h.age;
        hist_penumbra += w * h.penumbra_world;
        w_sum += w;
    }

    if (w_sum <= 1e-5) {
        return false;
    }

    float inv_w = rcp(w_sum);
    hist_shadow *= inv_w;
    hist_sss *= inv_w;
    hist_fast_luma *= inv_w;
    hist_sigma *= inv_w;
    hist_age *= inv_w;
    hist_penumbra *= inv_w;
    return true;
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = rtgi_active_size(full_size);

    vec3 raw_shadow = vec3(1.0);
    float raw_sss_depth = 0.0;
    float penumbra_world = 0.0;
    float linear_z = 0.0;
    float normal_code = 0.0;
    // Bit 0: is_terrain, Bit 1: is_hand, Bit 2: is_lod, Bit 3: is_thin_plant,
    // Bit 4: has_sss, Bit 5: in_active, Bits 8..15: U5 cloud_edge (0..255)
    uint surf_state = 0u;

    if (rtgi_in_bounds(texel, full_active)) {
        RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
        surf_state = 32u
            | ((surface.kind != rtgi_sky) ? 1u : 0u)
            | ((surface.kind == rtgi_hand) ? 2u : 0u)
            | ((surface.kind == rtgi_lod) ? 4u : 0u);

        if ((surf_state & 1u) != 0u) {
            vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
            vec3 position_view = rtgi_opaque_view_pos(
                surface, vec2(texel) + 0.5, full_size, jitter
            );
            vec3 position_scene = view_to_scene_space(position_view);
            linear_z = max(-position_view.z, near);

            vec4 gbuffer_data_0 = texelFetch(colortex1, texel, 0);
            vec4 gbuffer_data_1 = texelFetch(colortex2, texel, 0);
            uint material_mask = uint(round(255.0 * unpack_unorm_2x8(gbuffer_data_0.y).y));
            normal_code = gbuffer_data_0.z;
            vec3 flat_normal = decode_unit_vector(unpack_unorm_2x8(normal_code));

            if (shadow_material_is_thin_plant(material_mask)) {
                surf_state |= 8u;
            }
            if (shadow_material_has_sss(material_mask, gbuffer_data_1, (surf_state & 4u) != 0u)) {
                surf_state |= 16u;
            }

            float NoL_flat = dot(flat_normal, light_dir);
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
            vec2 cloud_raw = textureLod(
                colortex8, project_cloud_shadow_map(position_scene), 0.0
            ).xy;
            float cloud_shadows = cloud_visibility(cloud_raw, position_scene);
            float cloud_edge_init = clamp01(1.0 - cloud_shadows)
                * smoothstep(0.02, 0.35, cloud_shadows);
            surf_state |= uint(round(clamp01(cloud_edge_init) * 255.0)) << 8u;
#else
            const vec2 cloud_raw = vec2(1.0, 0.0);
            const float cloud_shadows = 1.0;
#endif

            bool lit_candidate = cloud_shadows > 1e-4 && (NoL_flat > 1e-3 || (surf_state & 16u) != 0u);
            if (!lit_candidate) {
                raw_shadow = vec3(0.0);
            } else {
                vec3 stbn_rgb = sample_stbn(texel, frameCounter).rgb;
                surf_state |= uint(round(clamp01(stbn_rgb.b) * 255.0)) << 16u;
                float shadow_distance_fade = 1.0;
                float sss_depth_near = 0.0;
                float sss_depth_distant = 0.0;

#if defined WORLD_OVERWORLD || defined WORLD_END
                // U5 Cloud-to-Ground PT Cone Coupling (0 extra fetches):
                // widen solar/lunar cone smoothly when sunlight filters through clouds.
#if defined WORLD_OVERWORLD
                float base_ang_rad = (sunAngle < 0.5)
                    ? (SUN_ANGULAR_RADIUS * degree)
                    : (MOON_ANGULAR_RADIUS * degree);
                float cloud_scatter = clamp01(1.0 - cloud_shadows);
                float cloud_h_norm = clamp01(cloud_raw.y);
                float cloud_cone = (0.015 + 0.125 * sqr(cloud_scatter))
                    * mix(1.15, 0.70, cloud_h_norm) * step(1e-3, cloud_scatter);
                float eff_sun_tan = clamp(
                    (tan(base_ang_rad) + cloud_cone) * SHADOW_PENUMBRA_SCALE,
                    0.0,
                    0.35
                );
#else
                float eff_sun_tan = clamp(
                    tan(SUN_ANGULAR_RADIUS * degree) * SHADOW_PENUMBRA_SCALE,
                    0.0,
                    0.35
                );
#endif
                bool is_hand_px = (surf_state & 2u) != 0u;
                vec3 sun_ray = is_hand_px
                    ? light_dir
                    : sample_sun_cone(light_dir, eff_sun_tan, stbn_rgb.rg);

                vec3 vox_trans = vec3(1.0);
                float vox_hit_dist = rt_primary_max_distance;
                bool vox_hit_opaque = false;
                if (NoL_flat > 1e-3 && (surf_state & 4u) == 0u) {
                    // Anchor held-item sun shadows at the eye (not the orbiting
                    // 0.65m hand mesh) so turning yaw never snaps a face across
                    // nearby shadow edges or the player's own 3rd-person body.
                    vec3 vox_origin = is_hand_px
                        ? scene_to_voxel_space(gbufferModelViewInverse[3].xyz + light_dir * 0.08)
                        : (scene_to_voxel_space(position_scene)
                            + (((surf_state & 8u) != 0u) ? light_dir * 0.02 : flat_normal * voxel_receiver_bias));
                    trace_sun_voxel_cone(
                        voxel_sampler,
                        vox_origin,
                        sun_ray,
                        rt_primary_max_distance,
                        vox_trans,
                        vox_hit_dist,
                        vox_hit_opaque
                    );
                }

                // Re-decode flat_normal & NoL_flat after DDA so neither stays live across trace_sun_voxel_cone.
                vec3 fn_post = decode_unit_vector(unpack_unorm_2x8(normal_code));
                float NoL_post = dot(fn_post, light_dir);
                float probe_rand = float((surf_state >> 16u) & 255u) * (1.0 / 255.0);
                bool vox_has_glass = any(lessThan(vox_trans, vec3(0.999)));
                float hit_dist = (vox_hit_opaque || vox_has_glass) ? vox_hit_dist : 1e6;
                vec3 shadow_near = vec3(0.0);
                if (!vox_hit_opaque) {
                    bool receiver_exact = (surf_state & (2u | 4u | 8u | 16u)) == 0u;
                    vec2 sss_stbn = ((surf_state & 16u) != 0u)
                        ? sample_stbn(texel, frameCounter).rg
                        : vec2(0.0);
                    // For held items, nudge residual shadowtex1 origin 0.55m sunward
                    // from the eye to clear the player's own shadowPlayer head/torso
                    // while preserving overhead trees, clouds, and overhangs.
                    vec3 res_scene_pos = is_hand_px
                        ? (gbufferModelViewInverse[3].xyz + light_dir * 0.55)
                        : position_scene;
                    vec3 res_normal = is_hand_px ? light_dir : fn_post;
                    float res_NoL = is_hand_px ? 1.0 : NoL_post;
                    vec3 residual = evaluate_pt_shadow_residual(
                        res_scene_pos,
                        res_normal,
                        sun_ray,
                        eff_sun_tan,
                        res_NoL,
                        (surf_state & 16u) != 0u,
                        receiver_exact,
                        vox_has_glass,
                        probe_rand,
                        sss_stbn,
                        shadow_distance_fade,
                        sss_depth_near,
                        hit_dist
                    );
                    shadow_near = vox_trans * residual;
                } else {
                    shadow_distance_fade = 0.0;
                    if ((surf_state & 16u) != 0u) {
                        // Opaque voxel blocker still needs jittered shadowtex0 thickness for SSS.
                        vec2 sh_clip_xy = project_ortho(
                            shadowProjection, transform(shadowModelView, position_scene)
                        ).xy;
                        float bd = get_distortion_factor(sh_clip_xy);
                        float tw = (2.0 * abs(shadowProjectionInverse[0].x) * shadow_map_pixel_size)
                            * (sqr(bd) * rcp(1.0 - SHADOW_DISTORTION));
                        float d2w = 2.0 * abs(shadowProjectionInverse[2].z)
                            * rcp(SHADOW_DEPTH_SCALE);
                        sss_depth_near = sample_pt_sss_depth(
                            position_scene, tw, d2w, sample_stbn(texel, frameCounter).rg
                        );
                    }
                }

                // Exact metric penumbra width from hit distance (including distant
                // trees/mountains beyond rt_primary_max_distance via residual!).
                bool hit_any = hit_dist < 1e5;
                penumbra_world = hit_any ? clamp(hit_dist * eff_sun_tan, 0.0, 2.4) : 0.0;

                // U5 Analytical Cloud-Edge Spectral Tint (luma-preserving, 0 extra textures,
                // 0 VGPR impact on deferred4.fsh).
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
                float cloud_edge = float((surf_state >> 8u) & 255u) * (1.0 / 255.0);
                if (cloud_edge > 1e-3 && max_of(shadow_near) > eps) {
                    vec3 sky_amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb);
                    float sky_l = shadow_luma(sky_amb);
                    if (sky_l > 1e-4) {
                        vec3 sky_chr = clamp(sky_amb * rcp(sky_l), vec3(0.65), vec3(1.45));
                        float sunset_w = 1.0 - smoothstep(0.02, 0.28, light_dir.y);
                        float tint_amt = 0.22 * cloud_edge * (0.45 + 0.55 * sunset_w);
                        vec3 ct = mix(vec3(1.0), sky_chr, tint_amt);
                        shadow_near *= ct * rcp(max(shadow_luma(ct), 1e-3));
                    }
                }
#endif
#else
                vec3 shadow_near = vec3(1.0);
#endif

                float shadow_distant = 0.0;
#if !(defined WORLD_OVERWORLD || defined WORLD_END)
                float NoL_post = NoL_flat;
#endif
                if (shadow_distance_fade >= eps && (NoL_post > 1e-3 || (surf_state & 16u) != 0u)) {
                    float sky_light = unpack_unorm_2x8(texelFetch(colortex1, texel, 0).w).y;
#ifdef SHADOW_SSRT
                    vec2 uv_screen = (vec2(texel) + 0.5) * view_pixel_size * rcp(taau_render_scale);
                    vec3 pos_view_dist = transform(gbufferModelView, position_scene);
                    vec3 stbn_dist = sample_stbn(texel, frameCounter).rgb;
                    float dist_depth = rtgi_opaque_depth(texel).depth;
#ifdef LOD_MOD_ACTIVE
                    float depth_lod = rtgi_lod_depth(texel);
#endif
                    shadow_distant = get_screen_space_shadows_dithered(
                        uv_screen,
                        pos_view_dist,
                        dist_depth,
#ifdef LOD_MOD_ACTIVE
                        depth_lod,
#endif
                        sky_light,
                        NoL_post,
                        (surf_state & 16u) != 0u,
                        (surf_state & 8u) != 0u,
                        stbn_dist.b,
                        stbn_dist.rg,
                        sss_depth_distant
                    );
#else
                    shadow_distant = get_lightmap_shadows(sky_light);
#endif
                    if (NoL_post < 1e-3) {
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
            }
        }
    }

    float tile_kind = ((surf_state & 33u) != 33u) ? 0.0
        : (((surf_state & 2u) != 0u) ? -1.0 : 1.0);
    tile_raw[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = vec4(raw_shadow, tile_kind);
    tile_aux[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = vec2(penumbra_world, raw_sss_depth);
    barrier();

    if ((surf_state & 32u) == 0u) {
        return;
    }

    ivec2 local_id = ivec2(gl_LocalInvocationID.xy);
    vec4 center_raw = tile_raw[local_id.y][local_id.x];
    vec2 center_aux = tile_aux[local_id.y][local_id.x];
    int bank = frameCounter & 1;

    if (center_raw.a == 0.0) {
        shadow_store_history(
            texel, full_size, bank, vec3(1.0), 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        );
        return;
    }

    if (center_raw.a < 0.0) {
        float l = shadow_luma(center_raw.rgb);
        shadow_store_history(
            texel, full_size, bank, center_raw.rgb, center_aux.y, l, 0.0, 1.0, 0.0, linear_z, normal_code
        );
        return;
    }

    // Gather temporal history BEFORE the 3x3 LDS loop so reprojection VGPRs do
    // not overlap with mean_rgb / sigma_rgb / spatial moments.
    vec3 hist_shadow;
    float hist_sss;
    float hist_fast_luma;
    float hist_sigma;
    float hist_age;
    float hist_penumbra;
    bool has_history = gather_shadow_history(
        texel,
        full_size,
        full_active,
        1 - bank,
        decode_unit_vector(unpack_unorm_2x8(normal_code)),
        linear_z,
        hist_shadow,
        hist_sss,
        hist_fast_luma,
        hist_sigma,
        hist_age,
        hist_penumbra
    );

    // Reload center values from LDS after history reprojection (0 live VGPRs across gather).
    vec3 raw_shadow_c = tile_raw[local_id.y][local_id.x].rgb;
    vec2 raw_aux_c = tile_aux[local_id.y][local_id.x];
    float penumbra_c = raw_aux_c.x;
    float raw_sss_c = raw_aux_c.y;

    // 3x3 workgroup-local LDS moments + pre-filtered penumbra_world so penumbra
    // radius spreads smoothly across both hit and miss sides of 1-SPP PT edges.
    vec3 m1_rgb = vec3(0.0);
    vec3 m2_rgb = vec3(0.0);
    float m1_l = 0.0;
    float m2_l = 0.0;
    float pen_sum = 0.0;
    float pen_max = penumbra_c;
    float n_count = 0.0;

    int nb_n = 9 + int(frameCounter < -1);
    for (int ni = 0; ni < nb_n; ++ni) {
        int dx = (ni % 3) - 1;
        int dy = (ni / 3) - 1;
        int px = local_id.x + dx;
        int py = local_id.y + dy;
        if (px < 0 || px > 7 || py < 0 || py > 3) {
            continue;
        }
        vec4 s = tile_raw[py][px];
        if (s.a > 0.5) {
            m1_rgb += s.rgb;
            m2_rgb += s.rgb * s.rgb;
            float sl = shadow_luma(s.rgb);
            m1_l += sl;
            m2_l += sl * sl;
            float tp = tile_aux[py][px].x;
            pen_sum += tp;
            pen_max = max(pen_max, tp);
            n_count += 1.0;
        }
    }

    float inv_n = rcp(max(n_count, 1.0));
    float bessel = n_count > 1.5 ? n_count * rcp(n_count - 1.0) : 1.0;
    vec3 mean_rgb = m1_rgb * inv_n;
    vec3 sigma_rgb = sqrt(max0(m2_rgb * inv_n - mean_rgb * mean_rgb) * bessel);
    float spatial_var = max0(m2_l * inv_n - sqr(m1_l * inv_n)) * bessel;
    float spatial_sigma = sqrt(spatial_var);
    float prefilt_penumbra = mix(pen_sum * inv_n, pen_max, 0.20);

    float raw_l = shadow_luma(raw_shadow_c);
    vec3 accum_shadow = raw_shadow_c;
    float accum_sss = raw_sss_c;
    float accum_fast_luma = raw_l;
    float accum_sigma = spatial_sigma;
    float accum_penumbra = prefilt_penumbra;
    float new_age = 1.0;

    if (has_history) {
        // SIGMA Dual-History (Fast ~2-frame spatial EMA vs Slow 16..24-frame EMA):
        // - On sharp/near shadows (player, mobs, opening doors: penumbra_soft ~ 0),
        //   unanimous 3x3 changes snap immediately (alpha -> 1.0, 0 ghosting and
        //   100% solid opacity while sprinting).
        // - On wide soft PT penumbras (penumbra_soft -> 1), neighborhood clamping
        //   fades out so 1-SPP Monte Carlo penumbra ramps stay unbiased, while
        //   fast_luma (fed by 3x3 mean) vs slow_luma uses current spatial_sigma
        //   (never poisoned by a previous-frame transition spike) so moving
        //   shadows never stall halfway on frame 2.
        float penumbra_soft = smoothstep(0.025, 0.16, max(prefilt_penumbra, hist_penumbra));
        float sharp_w = 1.0 - penumbra_soft;
        float slow_l_prev = shadow_luma(hist_shadow);
        float mean_l = m1_l * inv_n;

        // Fast EMA (~2.2 frames) driven by 3x3 spatial mean (3x lower variance
        // than single-pixel raw_l -> sensitive to real motion, immune to STBN).
        float fast_input = mix(raw_l, mean_l, 0.55);
        accum_fast_luma = mix(hist_fast_luma, fast_input, 0.45);

        float fast_diff = max(
            abs(accum_fast_luma - slow_l_prev),
            abs(mean_l - slow_l_prev) * mix(1.0, 0.45, penumbra_soft)
        );
        // Base noise floor on current-frame spatial_sigma (immune to transition
        // spikes in hist_sigma that otherwise stall adaptation on frame 2).
        float noise_floor = max(
            mix(0.04, 0.08, penumbra_soft),
            mix(0.95, 1.45, penumbra_soft) * spatial_sigma
        );
        float adapt = clamp01((fast_diff - noise_floor) * rcp(max(noise_floor, 0.06)));

        // Unbiased soft penumbras (no hard 3x3 clamp when penumbra_soft -> 1),
        // instant anti-ghosting clamp on sharp moving shadows (sharp_w -> 1).
        vec3 clamp_min = max0(mean_rgb - 1.15 * sigma_rgb);
        vec3 clamp_max = mean_rgb + 1.15 * sigma_rgb;
        vec3 clamped_hist = mix(
            hist_shadow,
            clamp(hist_shadow, clamp_min, clamp_max),
            sharp_w * adapt
        );

        // Allow sharp moving shadows (player/mobs) to reset all the way to
        // new_age = 1.0 (alpha = 1.0 -> 100% opaque on frame 1, zero trail!).
        float reset_age = mix(0.0, 1.5, penumbra_soft);
        float target_age = mix(hist_age, reset_age, adapt);

        // Keep animated underwater caustics crisp by capping temporal lag when
        // caustic brightening (> 1.05) is present.
        float soft_max_age = mix(shadow_denoise_max_age, shadow_denoise_soft_max_age, penumbra_soft);
        float max_age = max_of(raw_shadow_c) > 1.05 ? 2.0 : soft_max_age;
        new_age = min(target_age + 1.0, max_age);
        float alpha = rcp(new_age);

        accum_shadow = mix(clamped_hist, raw_shadow_c, alpha);
        accum_sss = mix(hist_sss, raw_sss_c, alpha);
        accum_penumbra = mix(hist_penumbra, prefilt_penumbra, max(alpha, 0.25));

        // Reset fast_luma alongside a full sharp snap so frame 2 starts clean.
        if (adapt > 0.90 && sharp_w > 0.5) {
            accum_fast_luma = mean_l;
        }

        // Centered online temporal standard deviation (clamped to Bernoulli max 0.50).
        float delta_l = raw_l - shadow_luma(clamped_hist);
        float temp_var = mix(hist_sigma * hist_sigma, min(delta_l * delta_l, 0.25), max(alpha, 0.20));
        if (new_age < 4.0) {
            temp_var = mix(min(spatial_var, 0.25), temp_var, new_age * 0.25);
        }
        accum_sigma = min(sqrt(max0(temp_var)), 0.50);
    }

    shadow_store_history(
        texel,
        full_size,
        bank,
        accum_shadow,
        accum_sss,
        accum_fast_luma,
        accum_sigma,
        new_age,
        accum_penumbra,
        linear_z,
        normal_code
    );
}
