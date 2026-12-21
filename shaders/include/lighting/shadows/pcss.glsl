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
    vec3 shadow, vec3 scene_pos, vec3 flat_normal, float skylight
) {
    if (max_of(shadow) <= eps || skylight >= 2.0 / 15.0
        || dot(scene_pos, scene_pos) >= sqr(0.5 * float(RT_CLIPMAP_SIZE))) {
        return shadow;
    }

    vec3 origin = scene_to_voxel_space(scene_pos) + flat_normal * voxel_receiver_bias;
    VoxelHit blocker = trace_voxel_segment(
        voxel_sampler, origin, light_dir, rt_primary_max_distance, voxel_ray_visibility
    );
    return blocker.status == voxel_hit_surface ? vec3(0.0) : shadow;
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

vec2 blocker_search(
    vec3 shadow_clip_pos,
    vec2 receiver_plane_slope,
    vec2 floor_plane_slope,
    vec2 slope_dir,
    float slope_compress,
    float max_slope_dz,
    float concave_slope_coeff,
    float max_concave_dz,
    float search_radius_world,
    float sss_radius_world,
    float dither,
    bool has_sss,
    int steps_override
) {
#if INFO <= 1
    const int base_blocker_steps = 5;
#elif INFO == 2
    const int base_blocker_steps = 6;
#else
    const int base_blocker_steps = 8;
#endif
    int step_count = has_sss
        ? (steps_override > 0 ? min(SSS_STEPS, steps_override + 1) : SSS_STEPS)
        : (steps_override > 0 ? steps_override : base_blocker_steps);

    float ref_z = shadow_clip_pos.z * (SHADOW_DEPTH_SCALE * 0.5) + 0.5;

    float radius = (has_sss ? min(search_radius_world, sss_radius_world) : search_radius_world)
        * shadowProjection[0].x;

    float depth_sum = 0.0;
    float weight_sum = 0.0;
    float depth_sum_sss = 0.0;

    for (int i = 0; i < step_count; ++i) {
        vec2 offset = vogel_disc_sample(i, step_count, dither * tau) * radius;
        // Compress along the receiver's uphill gradient so grazing walls sample
        // a world-isotropic disc instead of stretching 1/NoL across 1-block roofs.
        offset -= slope_dir * (dot(offset, slope_dir) * (1.0 - slope_compress));
        vec2 uv = shadow_clip_pos.xy + offset;
        uv /= get_distortion_factor(uv);
        uv = uv * 0.5 + 0.5;
        if (clamp01(uv) != uv) {
            continue;
        }

        ivec2 texel = clamp(
            ivec2(uv * shadow_map_res),
            ivec2(0),
            ivec2(shadow_map_res - 1)
        );
        float depth = texelFetch(shadowtex0, texel, 0).x;
        float plane_dz = dot(receiver_plane_slope, offset);
        float tap_dz = plane_dz < 0.0
            ? max(plane_dz, -max_slope_dz)
            : -min(dot(offset, slope_dir) * concave_slope_coeff, max_concave_dz);
        float floor_dz = clamp(dot(floor_plane_slope, offset), -max_concave_dz, 0.0);
        float ref_z_tap = ref_z + min(tap_dz, floor_dz);
        float weight = step(depth, ref_z_tap);

        depth_sum += weight * depth;
        weight_sum += weight;
        depth_sum_sss += max0(ref_z - depth);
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
        // hide sunlight seams between colored shadow and opaque shadows
        float weight = step(eps, max_of(averageColor));
        color = color * weight + (1.0 - weight);
        return shadow * color;
#endif
    }
#endif
    return vec3(shadow);
}

vec3 shadow_pcf(
    vec3 shadow_screen_pos,
    vec3 shadow_clip_pos,
    vec3 world_pos,
    vec2 receiver_plane_slope,
    vec2 floor_plane_slope,
    vec2 slope_dir,
    float slope_compress,
    float max_slope_dz,
    float concave_slope_coeff,
    float max_concave_dz,
    float depth_to_world,
    float penumbra_size,
    float dither,
    int steps_override,
    float color_caustics_weight
) {
    // Match the shadow distortion Jacobian so the anti-aliasing floor spans
    // ~1.4 shadow texels in both radial and tangential directions at all
    // distances without over-blurring distant shadows tangentially.
    float distortion_factor = get_distortion_factor(shadow_clip_pos.xy);
    float texel_tan = 2.0 * shadow_map_pixel_size * distortion_factor;
    float aa_tan = 1.4 * texel_tan;
    float aa_rad = aa_tan * (distortion_factor * rcp(1.0 - SHADOW_DISTORTION));
    float r_tan = max(penumbra_size, aa_tan);
    float r_rad = max(penumbra_size, aa_rad);

    float rad_len_sq = dot(shadow_clip_pos.xy, shadow_clip_pos.xy);
    vec2 rad_dir = rad_len_sq > 1e-12
        ? shadow_clip_pos.xy * inversesqrt(rad_len_sq)
        : vec2(1.0, 0.0);
    mat2 kernel_basis = mat2(r_tan, 0.0, 0.0, r_tan)
        + (r_rad - r_tan) * outerProduct(rad_dir, rad_dir);

    // Only compress wide penumbras (e.g. overcast cloud scatter) when their
    // projection onto a grazing receiver would exceed 0.75 blocks; never crush
    // the shadow-map anti-aliasing kernel below the local texel floor.
    if (dot(slope_dir, slope_dir) > 0.5) {
        float r_along_slope = length(kernel_basis * slope_dir);
        float s_rad_sq = sqr(dot(slope_dir, rad_dir));
        float aa_along_slope = sqrt(mix(sqr(aa_tan), sqr(aa_rad), s_rad_sq));
        float max_slope_clip = (0.75 * slope_compress) * shadowProjection[0].x;
        float slope_target
            = min(r_along_slope, max(aa_along_slope, max_slope_clip));
        float pcf_slope_compress = slope_target * rcp(max(r_along_slope, eps));
        if (pcf_slope_compress < 1.0 - eps) {
            mat2 compress_mat = mat2(1.0)
                - (1.0 - pcf_slope_compress) * outerProduct(slope_dir, slope_dir);
            kernel_basis = compress_mat * kernel_basis;
        }
    }

#if INFO >= 3
    const int default_pcf_steps = 6;
#else
    const int default_pcf_steps = 4;
#endif
    int step_count = steps_override > 0 ? steps_override : default_pcf_steps;

    float opaque_sum = 0.0;
#if defined SHADOW_COLOR || defined WATER_CAUSTICS
    vec2 color_uv = vec2(0.0);
    float color_tap_z = 0.0;
    bool has_color_tap = false;
    int color_pick = min(int(dither * float(step_count)), step_count - 1);
#endif

    // Keep the PCF inner loop purely on hardware-compared shadowtex1; cap
    // uphill slope bias strictly below 1-block roof/wall thickness.
    for (int i = 0; i < step_count; ++i) {
        vec2 offset
            = kernel_basis * vogel_disc_sample(i, step_count, dither * tau);

        vec2 uv = shadow_clip_pos.xy + offset;
        uv /= get_distortion_factor(uv);
        uv = uv * 0.5 + 0.5;

        bool in_bounds = clamp01(uv) == uv;
        float plane_dz = dot(receiver_plane_slope, offset);
        float tap_dz = plane_dz < 0.0
            ? max(plane_dz, -max_slope_dz)
            : -min(dot(offset, slope_dir) * concave_slope_coeff, max_concave_dz);
        float floor_dz = clamp(dot(floor_plane_slope, offset), -max_concave_dz, 0.0);
        float tap_z = shadow_screen_pos.z + min(tap_dz, floor_dz);
        float vis = in_bounds ? texture(shadowtex1, vec3(uv, tap_z)) : 1.0;
        opaque_sum += vis;

#if defined SHADOW_COLOR || defined WATER_CAUSTICS
        if (color_caustics_weight > eps && vis > eps && in_bounds
            && (!has_color_tap || i == color_pick)) {
            color_uv = uv;
            color_tap_z = tap_z;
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
    // Single STBN-selected translucent/water check per lit pixel (guaranteed
    // non-opaque tap), avoiding 4..6x shadowtex0 fetches on dry opaque terrain.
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

    vec3 shadow_view_pos
        = transform(shadowModelView, scene_pos + bias);
    vec3 shadow_clip_pos = project_ortho(shadowProjection, shadow_view_pos);
    vec3 shadow_screen_pos = distort_shadow_space(shadow_clip_pos) * 0.5 + 0.5;

    distance_fade = get_shadow_distance_fade(scene_pos, shadow_screen_pos);

    if (distance_fade >= 1.0) {
        return vec3(1.0);
    }

    float scene_dist_sq = dot(scene_pos, scene_pos);

    // Far shadow-map tier (>= 144 blocks): single hardware 2x2 PCF tap.
    // Distorted outer texels are already ~0.65..1.65 blocks wide, so hardware
    // bilinear filtering naturally softens far shadows with zero stochastic
    // noise (allowing shadow_filter.csh to early-out with 0 neighbor reads).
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

    // Exact shadow-screen depth slope dz/d(shadow_clip_xy) along the receiver
    // plane so uphill PCF / blocker taps never self-shadow grazing walls.
    vec3 shadow_normal = mat3(shadowModelView) * flat_normal;
    float nz_safe = shadow_normal.z >= 0.0
        ? max(shadow_normal.z, 0.05)
        : min(shadow_normal.z, -0.05);
    vec2 receiver_plane_slope
        = -(shadowProjection[2].z * (SHADOW_DEPTH_SCALE * 0.5) / nz_safe)
        * vec2(shadow_normal.x / shadowProjection[0].x,
               shadow_normal.y / shadowProjection[1].y);
    float slope_len_sq = dot(receiver_plane_slope, receiver_plane_slope);
    vec2 slope_dir = slope_len_sq > 1e-12
        ? receiver_plane_slope * inversesqrt(slope_len_sq)
        : vec2(0.0);
    // Pre-compress PCF/blocker discs along the uphill gradient by |shadow_normal.z|
    // so grazing walls project a world-isotropic disc instead of stretching by 1/NoL.
    float slope_compress = clamp(abs(shadow_normal.z), 0.15, 1.0);
    // Hard world-space cap on uphill depth bias (< 0.85 blocks along receiver
    // plane) so wide cloud penumbras never push PCF tap_z past a 1-block-thick
    // roof or wall, while covering the full receiver slope for clear-sky taps.
    float depth_to_world
        = 2.0 * abs(shadowProjectionInverse[2].z) * rcp(SHADOW_DEPTH_SCALE);
    float sin_theta = sqrt(max0(1.0 - sqr(clamp01(NoL))));
    float pcf_max_slope_dz = (0.85 * sin_theta) / max(depth_to_world, 1.0);
    // On sunlit concave 90-degree corners (wall-floor seams), downhill taps
    // cross onto the perpendicular sunlit face rising toward the sun at slope
    // NoL / sin_theta. Following this orthogonal slope on downhill taps stops
    // concave-crease self-shadowing while keeping shadowed faces occluded.
    float concave_slope_coeff
        = abs(shadowProjectionInverse[0].x)
        * (clamp01(NoL) / max(sin_theta, 0.2))
        / max(depth_to_world, 1.0);
    float max_concave_dz = 0.35 / max(depth_to_world, 1.0);
    // For vertical walls, downward taps crossing onto a sunlit horizontal floor
    // follow the floor's 3D shadow-depth slope (never upward toward roofs).
    vec2 floor_plane_slope = vec2(0.0);
    if (abs(flat_normal.y) < 0.5 && light_dir.y > 0.05) {
        vec3 shadow_up = mat3(shadowModelView) * vec3(0.0, 1.0, 0.0);
        float up_z = max(shadow_up.z, 0.1);
        floor_plane_slope
            = -(shadowProjection[2].z * (SHADOW_DEPTH_SCALE * 0.5) / up_z)
            * vec2(shadow_up.x / shadowProjection[0].x,
                   shadow_up.y / shadowProjection[1].y);
    }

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
    // Allow blocker_search to follow the receiver plane across its full disc
    // so open sunlit floors and walls never self-occlude under wide searches.
    float blocker_slope_ratio = slope_compress * rcp(abs(nz_safe));
    float blocker_max_slope_dz
        = (max(search_radius_world, 0.85) * 1.15 * blocker_slope_ratio * sin_theta)
        / max(depth_to_world, 1.0);

    // Bias blocker search so grazing walls do not self-occlude into penumbra
    // strings along narrow skylight beams. Skip blocker search in the mid tier
    // (64..144 blocks) unless nearby foliage needs SSS depth.
    float penumbra_world;
    if (!is_mid_tier || (sss_amount > eps && scene_dist_sq < sqr(96.0))) {
        vec2 blocker_search_result = blocker_search(
            shadow_clip_pos,
            receiver_plane_slope,
            floor_plane_slope,
            slope_dir,
            slope_compress,
            blocker_max_slope_dz,
            concave_slope_coeff,
            max_concave_dz,
            search_radius_world,
            sss_radius_world,
            dither_pair.x,
            sss_amount > eps,
            blocker_steps_override
        );

        sss_depth = blocker_search_result.y;

        if (NoL < 1e-3) {
            return vec3(0.0); // now we can exit early for SSS blocks
        }
        if (blocker_search_result.x < eps) {
            return vec3(1.0); // blocker search empty handed => no occluders
        }

        // Exact orthographic world-space blocker distance and physical sun/moon
        // angular penumbra, widened by forward scattering through cloud droplets.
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
    float penumbra_size = penumbra_world * shadowProjection[0].x;
#else
    if (NoL < 1e-3) {
        return vec3(0.0);
    }
    float penumbra_size
        = sqrt(0.5) * shadow_map_pixel_size * SHADOW_PENUMBRA_SCALE;
    penumbra_size *= 1.0 + 3.0 * sqr(cloud_scatter);

    // Increase blur radius to approximate subsurface scattering
    penumbra_size *= 1.0 + 7.0 * sss_amount;
    penumbra_world_out = penumbra_size * abs(shadowProjectionInverse[0].x);
#endif

    vec3 world_pos = scene_pos + cameraPosition;

#ifdef SHADOW_PCF
    int effective_pcf_steps = is_mid_tier ? 2 : pcf_steps_override;
    vec3 shadow = shadow_pcf(
        shadow_screen_pos,
        shadow_clip_pos,
        world_pos,
        receiver_plane_slope,
        floor_plane_slope,
        slope_dir,
        slope_compress,
        pcf_max_slope_dz,
        concave_slope_coeff,
        max_concave_dz,
        depth_to_world,
        penumbra_size,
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
