#if !defined INCLUDE_LIGHTING_RT_CONTACT_BLEED
#define INCLUDE_LIGHTING_RT_CONTACT_BLEED

// Screen-space short-range contact GI (corner bounce) + tight coplanar subsurface scatter.

#include "/include/utility/encoding.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/utility/color.glsl"

vec4 gather_contact_diffuse_bleed(
    vec2 uv,
    float depth,
    vec3 scene_pos,
    vec3 world_normal,
    float receiver_skylight,
    vec3 direct_sun_color,
    vec3 l_dir,
    vec2 dither,
    usampler3D voxel_grid
) {
#if !defined WORLD_OVERWORLD || !defined COPLANAR_CONTACT_BLEED
    return vec4(0.0);
#else
    if ((direct_sun_color.r + direct_sun_color.g + direct_sun_color.b) <= 0.0) {
        return vec4(0.0);
    }

    vec3 screen_pos = vec3(taau_projection_uv(uv), depth);
    vec3 view_pos = screen_to_view_space(screen_pos, true);
    float dist_cam = max(-view_pos.z, 0.5);

#ifndef COPLANAR_BLEED_RADIUS
#define COPLANAR_BLEED_RADIUS 1.2
#endif
#define COPLANAR_SSS_RADIUS 0.22 // Tight physical radius for flat coplanar subsurface bleed

    float search_radius_uv = clamp(
        (COPLANAR_BLEED_RADIUS / dist_cam) * (gbufferProjection[1][1] * 0.5),
        view_pixel_size.y * 3.0,
        view_pixel_size.y * 48.0
    );

    // 6-tap Vogel spiral disc (covers inner, mid, and outer radii instead of a hollow ring)
    const vec2 disc_samples[6] = vec2[6](
        vec2( 0.2887,  0.0000),
        vec2(-0.3755,  0.3436),
        vec2( 0.0706, -0.6388),
        vec2( 0.5250,  0.5621),
        vec2(-0.8407, -0.1753),
        vec2( 0.3396, -0.8965)
    );

    float rot_angle = dither.x * 6.28318530718;
    vec2 rot_cs = vec2(cos(rot_angle), sin(rot_angle));
    mat2 rot = mat2(rot_cs.x, -rot_cs.y, rot_cs.y, rot_cs.x);
    vec2 aspect = vec2(view_res.y / view_res.x, 1.0);

    // Check if receiver itself is already in direct sun to prevent double-lighting flat sunlit surfaces
    float recv_NoL = max(0.0, dot(world_normal, l_dir));
    float recv_sun_vis = 0.0;
    if (recv_NoL > 0.0) {
        vec3 recv_shadow_start = scene_pos + world_normal * 0.05 + l_dir * 0.02;
        recv_sun_vis = trace_sun_visibility(voxel_grid, recv_shadow_start, l_dir);
    }

    vec3 accum_bleed = vec3(0.0);
    float total_weight = 0.0;

    for (int i = 0; i < 6; ++i) {
        vec2 tap_uv = uv + (rot * disc_samples[i]) * search_radius_uv * aspect;
        if (taau_uv_outside_viewport(tap_uv)) {
            continue;
        }

        ivec2 tap_texel = ivec2(tap_uv * view_res);
        float tap_depth = texelFetch(depthtex1, tap_texel, 0).x;
        if (tap_depth >= 1.0) {
            continue;
        }

        vec4 tap_gbuf0 = texelFetch(colortex1, tap_texel, 0);
        vec3 tap_normal = decode_unit_vector(unpack_unorm_2x8(tap_gbuf0.z));

        // Neighbor must face the sun to reflect direct sunlight
        float tap_NoL = max(0.0, dot(tap_normal, l_dir));
        if (tap_NoL <= 0.0) {
            continue;
        }

        vec3 tap_screen = vec3(taau_projection_uv(tap_uv), tap_depth);
        vec3 tap_view = screen_to_view_space(tap_screen, true);
        vec3 tap_scene = view_to_scene_space(tap_view);

        vec3 delta = tap_scene - scene_pos;
        float dist_sq = dot(delta, delta);
        if (dist_sq < 0.001 || dist_sq > (COPLANAR_BLEED_RADIUS * COPLANAR_BLEED_RADIUS)) {
            continue;
        }

        float dist = sqrt(dist_sq);
        vec3 dir_to_tap = delta / dist;

        // 1. Physical Corner Bounce View Factor (Non-coplanar: floor -> wall, block -> ground)
        float cos_recv = max(0.0, dot(world_normal, dir_to_tap));
        float cos_tap  = max(0.0, dot(tap_normal, -dir_to_tap));
        float corner_transfer = cos_recv * cos_tap;

        // 2. Tight Coplanar Subsurface Bleed (Only into shadowed pixels within COPLANAR_SSS_RADIUS)
        float coplanar_align = max(0.0, dot(world_normal, tap_normal));
        float plane_dist = abs(dot(world_normal, delta));
        float sss_transfer = 0.0;
        if (coplanar_align > 0.85 && plane_dist < 0.12 && dist < COPLANAR_SSS_RADIUS) {
            float sss_falloff = 1.0 - (dist / COPLANAR_SSS_RADIUS);
            // Only bleed into shadowed edges (1.0 - recv_sun_vis) so sunlit blocks don't double-brighten
            sss_transfer = sss_falloff * sss_falloff * (1.0 - recv_sun_vis) * 0.35;
        }

        float geom_weight = max(corner_transfer, sss_transfer);
        if (geom_weight <= 0.001) {
            continue;
        }

        // Check direct sunlight visibility at neighbor tap
        vec3 shadow_start = tap_scene + tap_normal * 0.05 + l_dir * 0.02;
        float tap_sun_vis = trace_sun_visibility(voxel_grid, shadow_start, l_dir);
        if (tap_sun_vis <= 0.0) {
            continue;
        }

        // Extract and sanitize neighbor albedo
        vec2 tap_albedo_rg = unpack_unorm_2x8(tap_gbuf0.x);
        float tap_albedo_b = unpack_unorm_2x8(tap_gbuf0.y).x;
        vec3 tap_albedo = vec3(tap_albedo_rg, tap_albedo_b);
        tap_albedo = srgb_eotf_inv(tap_albedo) * rec709_to_rec2020;
        tap_albedo = clamp(tap_albedo, vec3(0.02), vec3(0.82));

#ifndef GI_BOUNCE_SATURATION
#define GI_BOUNCE_SATURATION 0.75
#endif
        float tap_lum = dot(tap_albedo, luminance_weights);
        tap_albedo = mix(vec3(tap_lum), tap_albedo, GI_BOUNCE_SATURATION);
        tap_albedo = mix(tap_albedo, vec3(1.0), 0.04);

        vec3 tap_radiance = tap_albedo * (direct_sun_color * (tap_sun_vis * tap_NoL)) * voxel_bounce_rcp_pi;

        float dist_norm = clamp01(dist / COPLANAR_BLEED_RADIUS);
        float atten = (1.0 - dist_norm * dist_norm);
        float weight = geom_weight * atten * atten;

        accum_bleed += tap_radiance * weight;
        total_weight += weight;
    }

#ifndef COPLANAR_BLEED_STRENGTH
#define COPLANAR_BLEED_STRENGTH 0.40
#endif

    if (total_weight > 0.0) {
        vec3 bleed_result = (accum_bleed / (total_weight + 1.0)) * COPLANAR_BLEED_STRENGTH;
        return vec4(bleed_result, 1.0);
    }

    return vec4(0.0);
#endif
}

#endif // INCLUDE_LIGHTING_RT_CONTACT_BLEED
