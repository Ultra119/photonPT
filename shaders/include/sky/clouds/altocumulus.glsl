#if !defined INCLUDE_SKY_CLOUDS_ALTOCUMULUS
#define INCLUDE_SKY_CLOUDS_ALTOCUMULUS

// Mid-tropospheric (~5 km) planar altocumulus / altostratus layer driven by
// the already-packed profile.layers.xy (mid_wave.xy) flags with zero extra
// vertex varyings and zero cost when inactive.

#include "common.glsl"

float clouds_altocumulus_density(vec2 coord, float ac_amt, float as_amt) {
    const float wind_angle = (CLOUDS_CIRRUS_WIND_ANGLE - 18.0) * degree;
    const vec2 wind_dir = vec2(cos(wind_angle), sin(wind_angle));
    const vec2 wind_vel = (0.65 * CLOUDS_CIRRUS_WIND_SPEED) * wind_dir;

    coord = coord + camera_world_xz() * CLOUDS_SCALE + wind_vel * world_age;
    vec2 along = wind_dir * dot(coord, wind_dir);
    vec2 across = coord - along;

    // Regional patch mask (~30-45 km) so altocumulus decks form distinct
    // drifting wave sheets with wide clear-sky gaps between them.
    vec3 macro = textureLod(noisetex, coord * 0.0000018 + 0.19, 0.0).xyw;
    vec2 warp = macro.xy - vec2(0.5, 0.43);

    float density_ac = 0.0;
    if (ac_amt > eps) {
        float patch_mask = smoothstep(0.28, 0.72, macro.z + 0.30 * (ac_amt - 0.35));
        if (patch_mask > eps) {
            // Distinct mid-altitude mackerel puffs ("barashki", photo B4):
            // Crisp cellular pufflets (~450-850 m) with clear blue seams between most puffs
            // while allowing subtle organic clustering in denser wave cores (macro.z > 0.65).
            vec2 wave_uv = (0.55 * across + 1.25 * along) * 0.000018 + 0.040 * warp;
            vec3 w1 = textureLod(noisetex, wave_uv, 0.0).xyw;
            vec2 cell_uv = (0.85 * across + 1.15 * along) * 0.000058 + 0.024 * (w1.xy - vec2(0.5, 0.43));
            vec3 w2 = textureLod(noisetex, cell_uv, 0.0).xyw;
            const mat2 rot41 = mat2(0.7547, -0.6561, 0.6561, 0.7547);
            vec2 fine_uv = (rot41 * coord) * 0.000095 + 0.018 * (w2.xy - vec2(0.5, 0.43));
            float w3 = textureLod(noisetex, fine_uv, 0.0).w;

            // Cellular puff ridges: emphasize medium+fine mackerel globules over broad solid slabs
            float puffs = 0.48 * w2.z + 0.32 * w3 + 0.20 * w1.z;
            // Carve crisp blue sky seams between adjacent globules, relaxing slightly in dense cores
            float core_cluster = smoothstep(0.62, 0.90, macro.z) * ac_amt;
            float seam = abs(w2.x - 0.5) * 0.26 + abs(w2.y - 0.43) * 0.18;
            float cells = puffs - seam * mix(1.0, 0.42, core_cluster);

            float thresh = mix(0.64, 0.47, ac_amt) - 0.04 * core_cluster;
            density_ac = smoothstep(thresh, thresh + 0.22, cells)
                * patch_mask * (0.50 + 0.50 * ac_amt);
        }
    }

    float density_as = 0.0;
    if (as_amt > eps) {
        // Silky translucent mid-level altostratus veil (peak vertical tau ~0.45)
        vec2 veil_uv = (0.65 * across + 1.15 * along) * 0.0000055 + 0.06 * warp;
        float v1 = textureLod(noisetex, veil_uv + 0.37, 0.0).x;
        float v2 = textureLod(noisetex, veil_uv * 2.7 + 0.11, 0.0).y;
        float sheet = smoothstep(0.28, 0.82, 0.70 * v1 + 0.30 * v2);
        density_as = 0.28 * as_amt * sheet * smoothstep(0.22, 0.72, macro.z + 0.22 * as_amt);
    }

    return clamp01(density_ac + density_as * (1.0 - 0.5 * density_ac));
}

CloudsResult draw_altocumulus_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither
) {
    vec2 mid = clouds_unpack_mid_wave(clouds_params).xy;
    float ac_amt = mid.x * CLOUDS_CIRROCUMULUS_COVERAGE;
    float as_amt = mid.y * CLOUDS_CIRRUS_COVERAGE;
    if (ac_amt < eps && as_amt < eps) {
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
    vec3 layer_pos = air_viewer_pos + ray_dir * dist_to_layer;

    float density = clouds_altocumulus_density(layer_pos.xz, ac_amt, as_amt);
    // Smooth distance fade prevents busy horizontal zebra striping near horizon
    density *= 1.0 - smoothstep(24e3, 60e3, dist_to_layer);
    if (density < eps) {
        return clouds_not_hit;
    }

    // Smooth bounded slant path through the spherical shell
    float slant = min(rcp(abs(ray_dir.y) + 0.14), 5.5);
    float view_tau = density * clouds_altocumulus_extinction_coeff
        * clouds_altocumulus_thickness * slant;
    float view_transmittance = exp(-view_tau);

    bool moonlit = sun_dir.y < -0.049;
    vec3 to_light = moonlit ? moon_dir : sun_dir;
    float cos_theta = dot(ray_dir, to_light);

    // 2-tap sun self-shadowing across the thin mid-level wavelets
    vec2 sun_horiz = to_light.xz / max(abs(to_light.y) + 0.14, 0.14);
    float s1 = clouds_altocumulus_density(
        layer_pos.xz + sun_horiz * (140.0 + 90.0 * dither), ac_amt, as_amt
    );
    float s2 = clouds_altocumulus_density(
        layer_pos.xz + sun_horiz * (420.0 + 180.0 * dither), ac_amt, as_amt
    );
    float light_tau = (0.35 * density + 0.45 * s1 + 0.55 * s2)
        * clouds_altocumulus_extinction_coeff * clouds_altocumulus_thickness
        * min(rcp(max(to_light.y, 0.0) + 0.12), 7.0);

    vec4 phase_octaves = clouds_phase_octaves(cos_theta, 10.0);
    float albedo = mix(1.0, 0.96, rainStrength);
    float powder = mix(1.0 - 0.35 * exp(-2.0 * max(light_tau, 0.05)), 1.0, smoothstep(-0.15, 0.50, cos_theta));
    vec2 dir_sc = clouds_scattering_direct(light_tau, phase_octaves, albedo, powder);

    float sun_elev_w = mix(0.28, 1.0, smoothstep(0.0, 0.28, to_light.y));
    float direct_weight = dir_sc.x + dir_sc.y * sun_elev_w;
    float sky_tau = 0.35 * density * clouds_altocumulus_extinction_coeff * clouds_altocumulus_thickness;
    float sky_weight = clouds_ambient_transfer(sky_tau, albedo) * 2.0
        + dir_sc.y * (1.0 - sun_elev_w) * 0.50;

    vec3 light_color = sunlight_color
        * atmosphere_transmittance(layer_pos, to_light)
        * (moonlit ? moon_color : sun_color);

    float scatter_integral = 1.0 - view_transmittance;
    vec3 clouds_scattering = (direct_weight * light_color + sky_weight * sky_color) * scatter_integral;
    clouds_scattering = clouds_aerial_perspective(
        clouds_scattering,
        view_transmittance,
        air_viewer_pos,
        layer_pos,
        ray_dir,
        clear_sky
    );

    return CloudsResult(
        vec4(clouds_scattering, sky_weight * scatter_integral),
        view_transmittance,
        dist_to_layer,
        false
    );
}

#endif // INCLUDE_SKY_CLOUDS_ALTOCUMULUS
