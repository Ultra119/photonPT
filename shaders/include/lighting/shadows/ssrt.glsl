#if !defined INCLUDE_LIGHTING_SHADOWS_SSRT_SHADOWS
#define INCLUDE_LIGHTING_SHADOWS_SSRT_SHADOWS

#include "/include/lighting/shadows/common.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/sampling.glsl"
#include "/include/utility/space_conversion.glsl"

bool raymarch_shadow(
    sampler2D depth_sampler,
    mat4 projection_matrix,
    mat4 projection_matrix_inverse,
    vec3 ray_origin_screen,
    vec3 ray_origin_view,
    vec3 ray_dir_view,
    bool has_sss,
    bool is_thin_plant,
    float dither,
    out float sss_depth
) {
    const uint step_count = uint(SHADOW_SSRT_STEPS);

    // Project a distance-scaled endpoint and interpolate 1/z linearly in screen
    // space to avoid float32 catastrophic cancellation near depth = 1.0.
    float z0 = max(-ray_origin_view.z, eps);
    float max_probe = ray_dir_view.z > eps
        ? max(0.05, (z0 - max(2.0 * near, 0.05)) * rcp(ray_dir_view.z))
        : 1e6;
    float probe_dist = min(max(4.0, 0.5 * z0), max_probe);
    vec3 ray_end_view = ray_origin_view + probe_dist * ray_dir_view;
    float z1 = max(-ray_end_view.z, eps);

    vec2 ray_end_xy
        = view_to_screen_space(projection_matrix, ray_end_view, true).xy;
    vec2 delta_xy = ray_end_xy - ray_origin_screen.xy;
    float delta_xy_len = length(delta_xy);
    if (delta_xy_len < eps) {
        sss_depth = 0.0;
        return false;
    }

    vec2 dir_xy = delta_xy * rcp(delta_xy_len);
    float inv_z0 = rcp(z0);
    float inv_z1 = rcp(z1);
    float d_inv_z_per_xy = (inv_z1 - inv_z0) * rcp(delta_xy_len);

    // Parametric exit distance in screen XY [0, 1]^2, bounded by a generous
    // world-space reach rather than a short screen-UV cap so tall mountains
    // cast complete shadows across valleys without camera-locked cutoffs.
    vec2 box_target = step(vec2(0.0), dir_xy);
    bvec2 active_axis = greaterThan(abs(dir_xy), vec2(eps));
    vec2 safe_dir = mix(vec2(1.0), dir_xy, active_axis);
    vec2 box_dist
        = mix(vec2(1e6), (box_target - ray_origin_screen.xy) / safe_dir, active_axis);
    float ray_length = max0(min_of(box_dist));

    float max_world_dist = min(max(256.0, 2.0 * z0), max_probe);
    float z_at_max_world = max(z0 - max_world_dist * ray_dir_view.z, max(near, 0.01));
    float s_world_max
        = delta_xy_len * (max_world_dist * rcp(probe_dist)) * (z1 * rcp(z_at_max_world));
    ray_length = min(ray_length, s_world_max);

    if (d_inv_z_per_xy < -eps) {
        ray_length = min(ray_length, (inv_z0 * 0.999) * rcp(-d_inv_z_per_xy));
    } else if (d_inv_z_per_xy > eps) {
        float inv_z_near = rcp(max(near, 0.01));
        ray_length = min(
            ray_length,
            max0(inv_z_near - inv_z0) * rcp(d_inv_z_per_xy)
        );
    }

    ivec2 depth_size = textureSize(depth_sampler, 0);
    ivec2 max_texel = clamp(
        ivec2(ceil(vec2(depth_size) * taau_render_scale - 0.5)),
        ivec2(1),
        depth_size
    ) - 1;
    vec2 active_extent = vec2(depth_size) * taau_render_scale;

    // Exact 1-pixel step along dir_xy (aspect-ratio and TAAU invariant).
    float pixel_step = rcp(max(length(dir_xy * active_extent), 1.0));
    float s_start = 1.5 * pixel_step;
    if (ray_length <= s_start) {
        sss_depth = 0.0;
        return false;
    }
    float ray_span = ray_length - s_start;
    float rcp_steps = rcp(float(step_count));

    bool hit = false;
    float sss_max_hit_dist = 0.0;
    // Match blocker_search()'s 0.5 * world_blocks scale so near PCSS, distant
    // shadow-map taps, and SSRT share the same SSS transmittance curve.
    const float sss_opaque_depth = 8.0;
    float sss_hit_thickness_pad = is_thin_plant ? 0.0 : 0.75;
    float sss_opaque_world_dist
        = 2.0 * sss_opaque_depth - sss_hit_thickness_pad;

    for (int i = 0; i < step_count; ++i) {
        // Quadratic step distribution concentrates fine taps near the receiver
        // (trees, ledges, 1-block ridges) while capping far step width to 2/N.
        float u = (float(i) + dither) * rcp_steps;
        float s_dithered = s_start + ray_span * (u * u);

        vec2 sample_xy = ray_origin_screen.xy + s_dithered * dir_xy;
        if (clamp01(sample_xy) != sample_xy) {
            break;
        }

        float inv_z_ray = inv_z0 + s_dithered * d_inv_z_per_xy;
        if (inv_z_ray <= eps) {
            break;
        }
        float z_ray = rcp(inv_z_ray);

        ivec2 sample_texel = clamp(
            ivec2(sample_xy * active_extent),
            ivec2(0),
            max_texel
        );
        float depth = texelFetch(depth_sampler, sample_texel, 0).x;

        float t_world = 0.0;
        bool inside = false;
        if (depth > 0.0 && depth < 1.0) {
            float z_sample
                = screen_to_view_space_depth(projection_matrix_inverse, depth);

            float dz = z_ray - z_sample;
            // Cover 24-bit depth quantization and 1-pixel slope steps on
            // distant terrain so surfaces never self-shadow in depth bands.
            float z_bias = 0.04 + 0.0025 * z_ray;
            // Scale assumed occluder thickness by world distance traveled along
            // the ray: thin near floating tree canopies (t < 6 blocks), then
            // expanding smoothly to full ridge/mountain thickness while
            // rejecting unrelated foreground geometry close to the camera.
            t_world = probe_dist * (s_dithered * rcp(delta_xy_len)) * (z_ray * inv_z1);
            float mountain_ramp = smoothstep(5.0, 18.0, t_world);
            float z_tol = 1.4 + 0.25 * t_world
                + 1.35 * max0(t_world - 5.0) * mountain_ramp;
            float min_valid_z_away = z0 - min(36.0, 0.28 * z0);
            float min_valid_z_toward = 0.45 * z_ray;
            float away_weight = smoothstep(-0.08 * z0, 0.08 * z0, z_ray - z0);
            float min_valid_z = mix(min_valid_z_toward, min_valid_z_away, away_weight);
            z_tol = min(z_tol, max0(z_ray - min_valid_z));
            // Paper-thin cross-quad grass/flowers should not self-shadow on
            // adjacent blades inside the same tuft; real canopies/walls lie >= 1.2m away.
            inside = dz > z_bias && dz < z_tol && (!is_thin_plant || t_world >= 1.2);
        }

        if (inside) {
            hit = true;
            if (!has_sss) {
                break;
            }
            sss_max_hit_dist = max(sss_max_hit_dist, t_world);
            if (sss_max_hit_dist >= sss_opaque_world_dist) {
                break;
            }
        }
    }

    sss_depth = hit
        ? min((sss_max_hit_dist + sss_hit_thickness_pad) * 0.5, sss_opaque_depth)
        : 0.0;

    return hit;
}

float get_screen_space_shadows_dithered(
    vec2 position_screen_xy,
    vec3 position_view,
    float depth,
#ifdef LOD_MOD_ACTIVE
    float depth_lod,
#endif
    float skylight,
    float NoL_flat,
    bool has_sss,
    bool is_thin_plant,
    float dither,
    vec2 hash,
    inout float sss_depth
) {
    // Slightly randomise ray direction to create soft shadows
    vec3 ray_dir
        = normalize(view_light_dir + 0.015 * uniform_sphere_sample(hash));

#ifdef LOD_MOD_ACTIVE
    // Which depth map to raymarch depends on distance
    // Closer fragments: use combined depth texture (so MC terrain can cast)
    // Further fragments: use LoD depth texture (maximise precision)

    bool raymarch_combined_depth = length_squared(position_view)
        < sqr(far + 64.0); // heuristic of 4 chunks overlap
    bool hit;

    if (raymarch_combined_depth) {
        hit = raymarch_shadow(
            combined_depth_tex,
            combined_projection_matrix,
            combined_projection_matrix_inverse,
            vec3(position_screen_xy, depth),
            position_view,
            ray_dir,
            has_sss,
            is_thin_plant,
            dither,
            sss_depth
        );
    } else {
        hit = raymarch_shadow(
            lod_depth_tex_shading,
            lod_projection_matrix,
            lod_projection_matrix_inverse,
            vec3(position_screen_xy, depth_lod),
            screen_to_view_space(
                lod_projection_matrix_inverse,
                vec3(position_screen_xy, depth_lod),
                true
            ),
            ray_dir,
            has_sss,
            is_thin_plant,
            dither,
            sss_depth
        );
    }
#else
    bool hit = raymarch_shadow(
        depthtex1,
        gbufferProjection,
        gbufferProjectionInverse,
        vec3(position_screen_xy, depth),
        position_view,
        ray_dir,
        has_sss,
        is_thin_plant,
        dither,
        sss_depth
    );
#endif

    if (has_sss) {
        // Solid 1-block SSS foliage (leaves, ice, mushrooms) must transmit
        // through at least its own block on back faces, whereas paper-thin
        // cross-quad grass/flowers have ~0 self-thickness in open sunlight.
        float back_floor = 0.0;
        if (!is_thin_plant) {
            float back_weight = smoothstep(0.15, -0.15, NoL_flat);
            float back_self_depth = (0.50 + 0.35 * clamp01(-NoL_flat))
                + max0(14.5 / 15.0 - skylight) * 3.0;
            back_floor = back_weight * back_self_depth;
        }
        float indoor_floor = max0(10.0 / 15.0 - skylight) * 8.0;
        sss_depth = max(sss_depth, max(back_floor, indoor_floor));
    }

    return float(!hit) * get_lightmap_light_leak_prevention(skylight);
}

#ifndef csh
float get_screen_space_shadows(
    vec2 position_screen_xy,
    vec3 position_view,
    float depth,
#ifdef LOD_MOD_ACTIVE
    float depth_lod,
#endif
    float skylight,
    float NoL_flat,
    bool has_sss,
    bool is_thin_plant,
    inout float sss_depth
) {
    float dither = texelFetch(noisetex, ivec2(gl_FragCoord.xy) & 511, 0).b;
    dither = r1(frameCounter, dither);
    vec2 hash = hash2(gl_FragCoord.xy);
    return get_screen_space_shadows_dithered(
        position_screen_xy,
        position_view,
        depth,
#ifdef LOD_MOD_ACTIVE
        depth_lod,
#endif
        skylight,
        NoL_flat,
        has_sss,
        is_thin_plant,
        dither,
        hash,
        sss_depth
    );
}
#endif

// Short-range screen-space contact shadow to close sub-texel shadow-map gaps,
// backface-culled staircase creases, and PCF corner rounding across the full
// shadow distance without disturbing soft PCSS penumbras from distant occluders.
float get_contact_shadow_dithered(
    vec3 position_view,
    vec3 flat_normal_view,
    float dither
) {
    float z0 = -position_view.z;
    float max_range = min(shadowDistance, far);
    if (z0 > max_range || z0 <= near) {
        return 1.0;
    }

    const int step_count = 4;
    float max_dist = clamp(0.48 + 0.008 * max0(z0 - 12.0), 0.48, 1.35);

    // Small normal offset prevents self-intersection on flat grazing faces
    // while keeping tight contact at 90-degree corners.
    vec3 ray_origin = position_view + flat_normal_view * (0.004 + 0.0014 * z0);
    float effective_max_dist = max_dist;
    if (view_light_dir.z > eps) {
        float t_clip = max0((-ray_origin.z - near * 1.05) * rcp(view_light_dir.z));
        effective_max_dist = min(max_dist, t_clip);
        if (effective_max_dist < 0.02) {
            return 1.0;
        }
    }
    vec3 ray_end = ray_origin + view_light_dir * effective_max_dist;

    vec2 p0 = view_to_screen_space(gbufferProjection, ray_origin, true).xy;
    vec2 p1 = view_to_screen_space(gbufferProjection, ray_end, true).xy;
    vec2 dp = p1 - p0;
    float dp_px = length(dp * view_res);
    if (dp_px < 1.0) {
        return 1.0;
    }

    float inv_z0 = rcp(max(-ray_origin.z, eps));
    float inv_z1 = rcp(max(-ray_end.z, eps));

    ivec2 depth_size = textureSize(depthtex1, 0);
    vec2 active_extent = vec2(depth_size) * taau_render_scale;
    ivec2 max_texel = clamp(
        ivec2(ceil(active_extent - 0.5)),
        ivec2(1),
        depth_size
    ) - 1;

    float dist_fade = 1.0 - linear_step(max(max_range - 16.0, 12.0), max_range, z0);
    float t_min = min(1.25 * rcp(dp_px), 0.25);

    for (int i = 0; i < step_count; ++i) {
        // Quadratic spacing concentrates taps near corners while skipping pixel 0.
        float u = (float(i) + dither) * rcp(float(step_count));
        float t = mix(t_min, 1.0, u * u);
        vec2 sample_xy = p0 + dp * t;
        if (clamp01(sample_xy) != sample_xy) {
            break;
        }

        float inv_z_ray = mix(inv_z0, inv_z1, t);
        if (inv_z_ray <= eps) {
            break;
        }
        float z_ray = rcp(inv_z_ray);

        ivec2 sample_texel = clamp(
            ivec2(sample_xy * active_extent),
            ivec2(0),
            max_texel
        );
        float depth = texelFetch(depthtex1, sample_texel, 0).x;
        if (depth <= 0.0 || depth >= 1.0) {
            continue;
        }

        float z_sample
            = screen_to_view_space_depth(gbufferProjectionInverse, depth);
        float dz = z_ray - z_sample;
        float z_bias = 0.005 + 0.0022 * z_ray;
        float z_tol = 0.14 + 0.03 * z_ray;

        if (dz > z_bias && dz < z_tol) {
            float hit_dist = (t * z_ray * inv_z1) * effective_max_dist;
            float hit_fade = 1.0 - smoothstep(0.45 * max_dist, max_dist, hit_dist);
            return 1.0 - hit_fade * dist_fade;
        }
    }

    return 1.0;
}

#ifndef csh
float get_contact_shadow(
    vec3 position_view,
    vec3 flat_normal_view
) {
    float dither = texelFetch(noisetex, ivec2(gl_FragCoord.xy) & 511, 0).b;
    dither = r1(frameCounter, dither);
    return get_contact_shadow_dithered(position_view, flat_normal_view, dither);
}
#endif

#endif // INCLUDE_LIGHTING_SHADOWS_SSRT_SHADOWS
