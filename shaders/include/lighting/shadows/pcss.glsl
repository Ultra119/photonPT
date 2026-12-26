#if !defined INCLUDE_LIGHTING_SHADOWS
#define INCLUDE_LIGHTING_SHADOWS

#if !defined NO_SHADOW_MAP && (defined WORLD_OVERWORLD || defined WORLD_END)

#include "/include/lighting/shadows/common.glsl"
#include "/include/lighting/shadows/distortion.glsl"
#include "/include/surface/water_caustics.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/dithering.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/rotation.glsl"
#include "/include/utility/sampling.glsl"

#if defined WORLD_OVERWORLD && (defined csh || defined PROGRAM_DEFERRED4)
#include "/include/lighting/rt/voxel_samplers.glsl"
#include "/include/lighting/rt/voxel_dda.glsl"

vec3 resolve_cave_shadow(
    vec3 shadow, vec3 scene_pos, vec3 flat_normal, float skylight,
    float contact_reach
) {
    if (max_of(shadow) <= eps) {
        return shadow;
    }
    bool is_cave = skylight < 2.0 / 15.0;
    if (!is_cave && contact_reach <= 0.0) {
        return shadow;
    }

    vec3 origin = scene_to_voxel_space(scene_pos) + flat_normal * voxel_receiver_bias;
    if (!is_inside_voxel_grid(ivec3(floor(origin)))) {
        return is_cave ? shadow * get_lightmap_light_leak_prevention(skylight) : shadow;
    }

    float reach = is_cave ? rt_primary_max_distance : contact_reach;
    VoxelHit blocker = trace_voxel_visibility_compact(
        voxel_sampler, origin, light_dir, reach
    );
    return (blocker.status == voxel_hit_surface || blocker.status == voxel_inside_solid)
        ? vec3(0.0)
        : shadow;
}

vec3 resolve_cave_shadow(
    vec3 shadow, vec3 scene_pos, vec3 flat_normal, float skylight
) {
    return resolve_cave_shadow(shadow, scene_pos, flat_normal, skylight, 0.0);
}
#endif

const ivec2[9] blur_kernel_offsets_3x3 = ivec2[9](
    ivec2(-1, -1),
    ivec2(0, -1),
    ivec2(1, -1),
    ivec2(-1, 0),
    ivec2(0, 0),
    ivec2(1, 0),
    ivec2(-1, 1),
    ivec2(0, 1),
    ivec2(1, 1)
);

const int shadow_map_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
const float shadow_map_pixel_size = rcp(float(shadow_map_res));

void build_shadow_tangent_basis(
    vec3 flat_normal,
    out vec3 clip_du,
    out vec3 clip_dv
) {
    vec3 up = abs(flat_normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t_u = normalize(cross(up, flat_normal));
    vec3 t_v = cross(flat_normal, t_u);
    mat3 world_to_shadow_clip = mat3(shadowProjection) * mat3(shadowModelView);
    clip_du = world_to_shadow_clip * t_u;
    clip_dv = world_to_shadow_clip * t_v;
}

// 3D tangent-plane blocker search: offsetting directly along the receiver's 3D
// tangent plane supplies exact receiver depth per tap without 2D slope hacks.
vec2 blocker_search_3d(
    vec3 base_clip,
    vec3 clip_du,
    vec3 clip_dv,
    float center_depth,
    bool center_occluded,
    float search_radius_world,
    float sss_radius_world,
    float dither,
    bool has_sss,
    int steps_override
) {
#if INFO <= 1
    const int base_blocker_steps = 3;
#elif INFO == 2
    const int base_blocker_steps = 4;
#else
    const int base_blocker_steps = 5;
#endif
    int step_count = has_sss
        ? (steps_override > 0 ? min(SSS_STEPS, steps_override + 1) : SSS_STEPS)
        : (steps_override > 0 ? steps_override : base_blocker_steps);

    float ref_z_center = base_clip.z * (SHADOW_DEPTH_SCALE * 0.5) + 0.5;
    float radius_world = has_sss
        ? min(search_radius_world, sss_radius_world)
        : search_radius_world;

    float depth_sum = 0.0;
    float weight_sum = 0.0;
    float depth_sum_sss = 0.0;

    for (int i = 0; i < step_count; ++i) {
        vec2 disc = vogel_disc_sample(i, step_count, dither * tau) * radius_world;
        vec3 tap_clip = base_clip + disc.x * clip_du + disc.y * clip_dv;
        vec3 tap_screen = distort_shadow_space(tap_clip) * 0.5 + 0.5;
        if (clamp01(tap_screen.xy) != tap_screen.xy) {
            continue;
        }

        ivec2 texel = clamp(
            ivec2(tap_screen.xy * shadow_map_res),
            ivec2(0),
            ivec2(shadow_map_res - 1)
        );
        float depth = texelFetch(shadowtex0, texel, 0).x;
        float weight = step(depth, tap_screen.z);

        depth_sum += weight * depth;
        weight_sum += weight;
        depth_sum_sss += max0(ref_z_center - depth);
    }

    if (weight_sum <= 0.0 && center_occluded) {
        depth_sum = center_depth;
        weight_sum = 1.0;
    }

    float blocker_depth = weight_sum > 0.0 ? depth_sum / weight_sum : 0.0;
    float sss_depth = -shadowProjectionInverse[2].z * depth_sum_sss
        * rcp(SHADOW_DEPTH_SCALE * float(step_count));

    return vec2(blocker_depth, sss_depth);
}

vec3 shadow_basic(
    vec3 shadow_screen_pos,
    vec3 world_pos,
    float depth_to_world
) {
    if (clamp01(shadow_screen_pos.xy) != shadow_screen_pos.xy) {
        return vec3(1.0);
    }

    float shadow = texture(shadowtex1, shadow_screen_pos);

#if defined SHADOW_COLOR || defined WATER_CAUSTICS
    ivec2 max_texel = ivec2(shadow_map_res - 1);
    ivec2 texel = clamp(
        ivec2(shadow_screen_pos.xy * shadow_map_res),
        ivec2(0),
        max_texel
    );

    float depth = texelFetch(shadowtex0, texel, 0).x;
    if (shadow > eps && depth < shadow_screen_pos.z) {
        vec4 sc = texelFetch(shadowcolor0, texel, 0);
        if (sc.a > 0.5) {
            float water_depth
                = max0(shadow_screen_pos.z - depth) * depth_to_world;
            vec3 water_ext = sc.rgb * 2.0 + vec3(WATER_SCATTERING);
            vec3 water_trans = exp(-water_ext * water_depth);
            vec3 caustics = get_projected_water_caustics(
                world_pos,
                light_dir,
                water_depth
            );
            return shadow * water_trans * caustics;
        }
#ifdef SHADOW_COLOR
        vec3 color = sc.rgb * 4.0;
        vec3 averageColor = vec3(0.0);
        for (int i = 0; i < 9; ++i) {
            ivec2 neighbor = clamp(
                texel + blur_kernel_offsets_3x3[i],
                ivec2(0),
                max_texel
            );
            averageColor += texelFetch(shadowcolor0, neighbor, 0).rgb;
        }
        float weight = step(eps, max_of(averageColor));
        color = color * weight + (1.0 - weight);
        return shadow * color;
#endif
    }
#endif
    return vec3(shadow);
}

// Tight 3D tangent-plane shadow filter: samples stay strictly on the receiver's
// 3D plane within a bounded anti-aliasing / micro-penumbra radius while wider
// penumbras and cloud scatter are smoothed leak-free in screen space (deferred3_f/g).
vec3 shadow_pcf_3d(
    vec3 base_clip,
    vec3 clip_du,
    vec3 clip_dv,
    vec3 world_pos,
    float filter_radius_world,
    float max_back_dz,
    float bias_light_dz,
    bool center_occluded,
    float depth_to_world,
    float dither,
    int steps_override,
    float color_caustics_weight
) {
#if INFO >= 3
    const int default_pcf_steps = 4;
#else
    const int default_pcf_steps = 3;
#endif
    int step_count = steps_override > 0 ? steps_override : default_pcf_steps;

    float opaque_sum = 0.0;
#if defined SHADOW_COLOR || defined WATER_CAUSTICS
    vec2 color_uv = vec2(0.0);
    float color_tap_z = 0.0;
    bool has_color_tap = false;
    int color_pick = min(int(dither * float(step_count)), step_count - 1);
#endif

    for (int i = 0; i < step_count; ++i) {
        vec2 disc = vogel_disc_sample(i, step_count, dither * tau) * filter_radius_world;
        vec3 tap_clip = base_clip + disc.x * clip_du + disc.y * clip_dv;
        vec3 tap_screen = distort_shadow_space(tap_clip) * 0.5 + 0.5;
        bool in_bounds = clamp01(tap_screen.xy) == tap_screen.xy;
        float vis = in_bounds ? texture(shadowtex1, tap_screen) : 1.0;

        // When the receiver center is occluded, reject 2x2 bilinear texels that
        // stepped past a concave block corner onto deeper background geometry.
        if (center_occluded && vis > eps && in_bounds) {
            float expected_z = tap_screen.z + bias_light_dz;
            vec4 g = textureGather(shadowtex0, tap_screen.xy, 0);
            vec4 is_leak = vec4(greaterThanEqual(g, vec4(tap_screen.z)))
                * vec4(greaterThan(abs(g - vec4(expected_z)), vec4(max_back_dz)));
            vec2 f = fract(tap_screen.xy * float(shadow_map_res) - 0.5);
            vec4 bw = vec4(
                (1.0 - f.x) * f.y,
                f.x * f.y,
                f.x * (1.0 - f.y),
                (1.0 - f.x) * (1.0 - f.y)
            );
            vis = max0(vis - dot(is_leak, bw));
        }

        opaque_sum += vis;

#if defined SHADOW_COLOR || defined WATER_CAUSTICS
        if (color_caustics_weight > eps && vis > eps && in_bounds
            && (!has_color_tap || i == color_pick)) {
            color_uv = tap_screen.xy;
            color_tap_z = tap_screen.z;
            has_color_tap = true;
        }
#endif
    }

    float avg_opaque = opaque_sum * rcp(float(step_count));
    if (avg_opaque <= eps) {
        return vec3(0.0);
    }

    vec3 avg_shadow = vec3(avg_opaque);

#if defined SHADOW_COLOR || defined WATER_CAUSTICS
    if (color_caustics_weight > eps && has_color_tap) {
        ivec2 texel = clamp(
            ivec2(color_uv * shadow_map_res),
            ivec2(0),
            ivec2(shadow_map_res - 1)
        );
        float depth = texelFetch(shadowtex0, texel, 0).x;
        if (depth < color_tap_z) {
            vec4 sc = texelFetch(shadowcolor0, texel, 0);
            if (sc.a > 0.5) {
                float water_depth = max0(color_tap_z - depth) * depth_to_world;
                vec3 water_ext = sc.rgb * 2.0 + vec3(WATER_SCATTERING);
                vec3 water_trans = exp(-water_ext * water_depth);
#ifdef WATER_CAUSTICS
                vec3 caustics = get_projected_water_caustics(
                    world_pos,
                    light_dir,
                    water_depth
                );
                vec3 water_mod = water_trans * mix(vec3(1.0), caustics, color_caustics_weight);
#else
                vec3 water_mod = water_trans;
#endif
                avg_shadow *= mix(vec3(1.0), water_mod, color_caustics_weight);
            }
#ifdef SHADOW_COLOR
            else {
                avg_shadow *= mix(vec3(1.0), 4.0 * sc.rgb, color_caustics_weight);
            }
#endif
        }
    }
#endif

    return avg_shadow;
}

vec3 get_filtered_shadows_core(
    vec3 scene_pos,
    vec3 flat_normal,
    float skylight,
    float cloud_shadows,
    float sss_amount,
    vec2 dither_pair,
    int blocker_steps_override,
    int pcf_steps_override,
    inout float distance_fade,
    inout float sss_depth,
    out float penumbra_world_out
) {
    sss_depth = 0.0;
    penumbra_world_out = 0.0;

    float NoL = dot(flat_normal, light_dir);

    vec3 shadow_view_unbiased = transform(shadowModelView, scene_pos);
    vec2 shadow_clip_xy_unbiased
        = project_ortho(shadowProjection, shadow_view_unbiased).xy;
    float bias_distortion = get_distortion_factor(shadow_clip_xy_unbiased);
    float shadow_texel_world
        = (2.0 * abs(shadowProjectionInverse[0].x) * shadow_map_pixel_size)
        * (sqr(bias_distortion) * rcp(1.0 - SHADOW_DISTORTION));
    vec3 bias = get_shadow_bias(flat_normal, NoL, shadow_texel_world);

    vec3 shadow_view_pos = transform(shadowModelView, scene_pos + bias);
    vec3 shadow_clip_pos = project_ortho(shadowProjection, shadow_view_pos);
    vec3 shadow_screen_pos = distort_shadow_space(shadow_clip_pos) * 0.5 + 0.5;

    distance_fade = get_shadow_distance_fade(scene_pos, shadow_screen_pos);

    if (distance_fade >= 1.0) {
        return vec3(1.0);
    }

    float scene_dist_sq = dot(scene_pos, scene_pos);

    // Far shadow-map tier (>= 144 blocks): single hardware 2x2 PCF tap.
    if (scene_dist_sq >= sqr(144.0)) {
        bool in_bounds = clamp01(shadow_screen_pos.xy) == shadow_screen_pos.xy;
        if (sss_amount > eps && in_bounds) {
            ivec2 texel = clamp(
                ivec2(shadow_screen_pos.xy * shadow_map_res),
                ivec2(0),
                ivec2(shadow_map_res - 1)
            );
            float depth0 = texelFetch(shadowtex0, texel, 0).x;
            float far_sss_scale
                = abs(shadowProjectionInverse[2].z) * rcp(SHADOW_DEPTH_SCALE);
            sss_depth = max0(shadow_screen_pos.z - depth0) * far_sss_scale;
        }
        if (NoL < 1e-3) {
            return vec3(0.0);
        }
        if (!in_bounds) {
            return vec3(1.0);
        }
        return vec3(texture(shadowtex1, shadow_screen_pos));
    }

    bool is_mid_tier = scene_dist_sq >= sqr(64.0);
    float color_caustics_weight
        = 1.0 - smoothstep(sqr(80.0), sqr(128.0), scene_dist_sq);

    float depth_to_world
        = 2.0 * abs(shadowProjectionInverse[2].z) * rcp(SHADOW_DEPTH_SCALE);

    float center_depth = 1.0;
    bool center_occluded = false;
    if (clamp01(shadow_screen_pos.xy) == shadow_screen_pos.xy) {
        ivec2 center_texel = clamp(
            ivec2(shadow_screen_pos.xy * shadow_map_res),
            ivec2(0),
            ivec2(shadow_map_res - 1)
        );
        center_depth = texelFetch(shadowtex0, center_texel, 0).x;
        center_occluded = center_depth < shadow_screen_pos.z;
    }

    vec3 clip_du, clip_dv;
    build_shadow_tangent_basis(flat_normal, clip_du, clip_dv);

    float cloud_scatter = clamp01(1.0 - cloud_shadows);

#ifdef SHADOW_VPS
#if INFO <= 1
    const float cloud_search_mult = 1.8;
#elif INFO == 2
    const float cloud_search_mult = 2.6;
#else
    const float cloud_search_mult = 3.2;
#endif
    float elevation_scale = 0.5 + 0.5 * linear_step(0.2, 0.4, light_dir.y);
    float max_penumbra_world
        = SHADOW_BLOCKER_SEARCH_RADIUS * mix(1.0, cloud_search_mult, cloud_scatter);
    float search_radius_world = max_penumbra_world * elevation_scale;
    float sss_radius_world = SHADOW_BLOCKER_SEARCH_RADIUS * 1.5 * elevation_scale;

    float penumbra_world;
    if (!is_mid_tier || (sss_amount > eps && scene_dist_sq < sqr(96.0))) {
        vec2 blocker_search_result = blocker_search_3d(
            shadow_clip_pos,
            clip_du,
            clip_dv,
            center_depth,
            center_occluded,
            search_radius_world,
            sss_radius_world,
            dither_pair.x,
            sss_amount > eps,
            blocker_steps_override
        );

        sss_depth = blocker_search_result.y;

        if (NoL < 1e-3) {
            return vec3(0.0);
        }
        if (blocker_search_result.x < eps) {
            // Keep a modest scatter penumbra hint on blocker-miss frames so
            // screen-space filtering smoothly feathers wide cloud-scattered beams.
            penumbra_world_out = max_penumbra_world * (0.20 * cloud_scatter);
            return vec3(1.0);
        }

        float blocker_distance
            = max0(shadow_screen_pos.z - blocker_search_result.x) * depth_to_world;
#if defined WORLD_OVERWORLD
        float light_angular_radius
            = (sunAngle < 0.5) ? (SUN_ANGULAR_RADIUS * degree)
                               : (MOON_ANGULAR_RADIUS * degree);
#else
        const float light_angular_radius = SUN_ANGULAR_RADIUS * degree;
#endif
        float tan_angle = (tan(light_angular_radius) + 0.14 * sqr(cloud_scatter))
            * SHADOW_PENUMBRA_SCALE;
        penumbra_world = min(blocker_distance * tan_angle, max_penumbra_world);
    } else {
        if (sss_amount > eps && clamp01(shadow_screen_pos.xy) == shadow_screen_pos.xy) {
            ivec2 texel = clamp(
                ivec2(shadow_screen_pos.xy * shadow_map_res),
                ivec2(0),
                ivec2(shadow_map_res - 1)
            );
            float depth0 = texelFetch(shadowtex0, texel, 0).x;
            sss_depth = max0(shadow_screen_pos.z - depth0) * (0.5 * depth_to_world);
        }
        if (NoL < 1e-3) {
            return vec3(0.0);
        }
        penumbra_world = min(
            0.32 * SHADOW_PENUMBRA_SCALE * (1.0 + 1.5 * sqr(cloud_scatter)),
            max_penumbra_world
        );
    }
    penumbra_world_out = penumbra_world;
#else
    if (NoL < 1e-3) {
        return vec3(0.0);
    }
    float penumbra_world
        = clamp(shadow_texel_world * 1.4 * SHADOW_PENUMBRA_SCALE * (1.0 + 3.0 * sqr(cloud_scatter)),
                0.03, 0.85);
    penumbra_world_out = penumbra_world;
#endif

    vec3 world_pos = scene_pos + cameraPosition;

#ifdef SHADOW_PCF
    // Keep 3D shadow-map PCF tight (anti-aliasing + local micro-penumbra);
    // wider penumbras are smoothed leak-free in screen space (deferred3_f/g).
    float aa_world = clamp(1.10 * shadow_texel_world, 0.02, 0.22);
#ifdef csh
    float filter_radius_world = clamp(penumbra_world, aa_world, 0.26);
#else
    // Forward translucent callers (water/glass) do not run deferred3_f/g, so
    // allow a slightly wider tangent-plane radius directly.
    float filter_radius_world = clamp(penumbra_world, aa_world, 0.55);
#endif
    float bias_light_dz = (length(bias) * clamp01(NoL)) / max(depth_to_world, 1.0);
    float max_back_world = clamp(0.16 + 0.45 * shadow_texel_world, 0.18, 0.50);
    float max_back_dz = max_back_world / max(depth_to_world, 1.0);
    int effective_pcf_steps = is_mid_tier ? 2 : pcf_steps_override;
    vec3 shadow = shadow_pcf_3d(
        shadow_clip_pos,
        clip_du,
        clip_dv,
        world_pos,
        filter_radius_world,
        max_back_dz,
        bias_light_dz,
        center_occluded,
        depth_to_world,
        dither_pair.y,
        effective_pcf_steps,
        color_caustics_weight
    );
#else
    vec3 shadow = shadow_basic(shadow_screen_pos, world_pos, depth_to_world);
#endif

    return shadow;
}

#ifndef csh
vec3 get_filtered_shadows(
    vec3 scene_pos,
    vec3 flat_normal,
    float skylight,
    float cloud_shadows,
    float sss_amount,
    inout float distance_fade,
    inout float sss_depth
) {
    float dither = texelFetch(noisetex, ivec2(gl_FragCoord.xy) & 511, 0).b;
    dither = r1(frameCounter, dither);
    float unused_penumbra_world;
    return get_filtered_shadows_core(
        scene_pos,
        flat_normal,
        skylight,
        cloud_shadows,
        sss_amount,
        vec2(dither),
        0,
        0,
        distance_fade,
        sss_depth,
        unused_penumbra_world
    );
}
#endif
#endif

#endif // INCLUDE_LIGHTING_SHADOWS
