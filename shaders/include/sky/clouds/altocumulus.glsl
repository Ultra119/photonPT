#if !defined INCLUDE_SKY_CLOUDS_ALTOCUMULUS
#define INCLUDE_SKY_CLOUDS_ALTOCUMULUS

// Mid-tropospheric (~5 km) altocumulus & altostratus layer powered by the
// unified upper-layer density + optical shading engine. Receives top-down
// shadows from the ~8.5 km cirrus/cirrostratus layer above it.

#include "upper_common.glsl"

CloudsResult draw_altocumulus_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither
) {
    vec2 mid_amt = upper_clouds_mid_amounts();
    if (!upper_clouds_mid_active(mid_amt)) {
        return clouds_not_hit;
    }

    float r = length(air_viewer_pos);
    vec2 dists = intersect_sphere(air_viewer_pos, ray_dir, clouds_altocumulus_radius);
    bool planet_hit = intersect_sphere(
        air_viewer_pos, ray_dir, min(r - 10.0, planet_radius)
    ).y >= 0.0;
    bool terrain_hit = distance_to_terrain >= 0.0
        && r < clouds_altocumulus_radius && distance_to_terrain < dists.y;
    if (dists.y < 0.0 || (planet_hit && r < clouds_altocumulus_radius) || terrain_hit) {
        return clouds_not_hit;
    }

    float dist_to_layer = (r < clouds_altocumulus_radius) ? dists.y : dists.x;
    // Smooth grazing/horizon roll-off (eliminates abrupt 60 km cutoff & horizon zebra striping)
    float horizon_fade = 1.0 - smoothstep(32e3, 105e3, dist_to_layer);
    if (horizon_fade <= 1e-3) {
        return clouds_not_hit;
    }

    vec3 layer_pos = air_viewer_pos + ray_dir * dist_to_layer;
    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    vec2 world_xz = layer_pos.xz + cam_xz;

    float as_share;
    float tau_v = upper_mid_tau_vert(world_xz, mid_amt, as_share) * horizon_fade;
    if (tau_v <= eps) {
        return clouds_not_hit;
    }

    // Bounded spherical-shell slant path
    float mu_v = abs(dot(layer_pos, ray_dir) / max(length(layer_pos), 1.0));
    float slant_v = min(rcp(mu_v + 0.14), 5.5);
    float tau_view = tau_v * slant_v;

    bool moonlit = sun_dir.y < -0.045;
    vec3 to_light = moonlit ? moon_dir : sun_dir;
    float mu_l = dot(layer_pos, to_light) / max(length(layer_pos), 1.0);
    float slant_l = min(rcp(max(mu_l, 0.0) + 0.12), 6.5);

    // 2-tap sun self-shadowing across the mid-level wavelets/sheet
    vec2 sun_horiz = to_light.xz / max(abs(mu_l) + 0.14, 0.14);
    float d_as1, d_as2;
    float t1 = upper_mid_tau_vert(world_xz + sun_horiz * (160.0 + 90.0 * dither), mid_amt, d_as1);
    float t2 = upper_mid_tau_vert(world_xz + sun_horiz * (460.0 + 180.0 * dither), mid_amt, d_as2);
    float tau_sun = (0.35 * tau_v + 0.40 * t1 + 0.45 * t2) * slant_l;

    // Top-down shadow cast onto altocumulus/altostratus by ~8.5 km cirrus/cirrostratus
    float above_trans = upper_high_sun_transmittance(layer_pos, to_light);

    return upper_cloud_shade_layer(
        air_viewer_pos,
        layer_pos,
        ray_dir,
        clear_sky,
        dist_to_layer,
        tau_view,
        tau_sun,
        above_trans,
        10.0,    // mid-level water droplets (~10 um)
        0.28,    // similarity transport scale
        0.0,     // no 22-deg ice halo on liquid altocumulus
        as_share // soft milky solar corona on altostratus veil
    );
}

#endif // INCLUDE_SKY_CLOUDS_ALTOCUMULUS
