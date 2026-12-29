#if !defined INCLUDE_SKY_CLOUDS_CIRRUS
#define INCLUDE_SKY_CLOUDS_CIRRUS

// High-tropospheric (~8.5 km) cirrus, cirrostratus (with 22-deg ice halo), and
// cirrocumulus layer powered by the unified upper-layer engine (zero curl2D
// hash loops, zero implicit texture() derivatives in compute shaders).

#include "upper_common.glsl"

CloudsResult draw_cirrus_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither
) {
    vec4 high_amt = upper_clouds_high_amounts();
    if (!upper_clouds_high_active(high_amt)) {
        return clouds_not_hit;
    }

    float r = length(air_viewer_pos);
    vec2 dists = intersect_sphere(air_viewer_pos, ray_dir, clouds_cirrus_radius);
    bool planet_hit = intersect_sphere(
        air_viewer_pos, ray_dir, min(r - 10.0, planet_radius)
    ).y >= 0.0;
    bool terrain_hit = distance_to_terrain >= 0.0
        && r < clouds_cirrus_radius && distance_to_terrain < dists.y;
    if (dists.y < 0.0 || (planet_hit && r < clouds_cirrus_radius) || terrain_hit) {
        return clouds_not_hit;
    }

    float dist_to_sphere = (r < clouds_cirrus_radius) ? dists.y : dists.x;
    // Smooth grazing roll-off near the planetary tangent so distant cirrus never aliases/sparkles
    float horizon_fade = 1.0 - smoothstep(75e3, 210e3, dist_to_sphere);
    if (horizon_fade <= 1e-3) {
        return clouds_not_hit;
    }

    vec3 sphere_pos = air_viewer_pos + ray_dir * dist_to_sphere;
    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    vec2 world_xz = sphere_pos.xz + cam_xz;

    float veil_share;
    float tau_v = upper_high_tau_vert(world_xz, high_amt, veil_share) * horizon_fade;
    if (tau_v <= eps) {
        return clouds_not_hit;
    }

    float mu_v = abs(dot(sphere_pos, ray_dir) / max(length(sphere_pos), 1.0));
    float slant_v = min(rcp(mu_v + 0.08), 8.5);
    float tau_view = tau_v * slant_v;

    bool moonlit = sun_dir.y < -0.045;
    vec3 to_light = moonlit ? moon_dir : sun_dir;
    float mu_l = dot(sphere_pos, to_light) / max(length(sphere_pos), 1.0);
    float slant_l = min(rcp(max(mu_l, 0.0) + 0.09), 7.5);

    // Fast 2-tap sun self-shadowing across the high ice filaments & veil
    vec2 sun_horiz = to_light.xz / max(abs(mu_l) + 0.14, 0.14);
    float d_v1, d_v2;
    float t1 = upper_high_tau_vert(world_xz + sun_horiz * (240.0 + 140.0 * dither), high_amt, d_v1);
    float t2 = upper_high_tau_vert(world_xz + sun_horiz * (680.0 + 260.0 * dither), high_amt, d_v2);
    float tau_sun = (0.40 * tau_v + 0.35 * t1 + 0.35 * t2) * slant_l;

    // 22-deg hexagonal ice-crystal halo driven primarily by cirrostratus veil
    float halo_22_w = high_amt.w * (0.15 + 0.85 * veil_share);

    return upper_cloud_shade_layer(
        air_viewer_pos,
        sphere_pos,
        ray_dir,
        clear_sky,
        dist_to_sphere,
        tau_view,
        tau_sun,
        1.0,       // topmost tropospheric deck
        18.0,      // high ice crystals (~18 um)
        0.24,      // ice similarity transport scale
        halo_22_w, // 22-deg hexagonal-plate halo
        0.0        // no liquid corona
    );
}

#endif // INCLUDE_SKY_CLOUDS_CIRRUS
