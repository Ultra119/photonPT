#if !defined INCLUDE_SKY_CLOUDS_CIRRUS
#define INCLUDE_SKY_CLOUDS_CIRRUS

// 3rd layer: planar cirrus/cirrocumulus clouds

#include "common.glsl"

float clouds_cirrus_density(vec2 coord, float altitude_fraction) {
    const float wind_angle = CLOUDS_CIRRUS_WIND_ANGLE * degree;
    const vec2 wind_velocity
        = CLOUDS_CIRRUS_WIND_SPEED * vec2(cos(wind_angle), sin(wind_angle));

    coord = coord + camera_world_xz() * CLOUDS_SCALE;
    coord = coord + wind_velocity * world_age;

    vec2 curl = curl2D(0.00002 * coord) * 0.5 + curl2D(0.00004 * coord) * 0.25
        + curl2D(0.00008 * coord) * 0.125;

    float height_shaping = 1.0 - abs(1.0 - 2.0 * altitude_fraction);

    // Cirrus & Cirrus uncinus (hooked wind-shear mares'-tails filaments)
    vec2 ice_flags = clouds_unpack_org_ice(clouds_params).zw;
    float uncinus = ice_flags.x;
    float veil_amt = ice_flags.y * CLOUDS_CIRRUS_COVERAGE;

    float density_cirrus = 0.0;
    if (clouds_params.high_and_rays.x > eps || veil_amt > eps) {
        const vec2 ci_along = vec2(cos(wind_angle), sin(wind_angle));
        vec2 streak_coord = coord - (0.48 * uncinus) * ci_along * dot(coord, ci_along);
        float curl_mul = CLOUDS_CIRRUS_CURL_STRENGTH * (1.0 + 0.65 * uncinus);

        density_cirrus = 0.7
                * texture(
                      noisetex,
                      (0.000001 / CLOUDS_CIRRUS_SIZE) * streak_coord
                          + (0.004 * curl_mul) * curl
                )
                      .x
            + 0.3
                * texture(
                      noisetex,
                      (0.000008 / CLOUDS_CIRRUS_SIZE) * streak_coord
                          + (0.008 * curl_mul) * curl
                )
                      .x;
        density_cirrus
            = linear_step(0.68 - clouds_params.high_and_rays.x, 1.0, density_cirrus);

        vec2 detail_coord = streak_coord;

        float detail_amplitude = 0.2;
        float detail_frequency = 0.00002;
        float curl_strength = 0.1 * curl_mul;

        for (int i = 0; i < 4; ++i) {
            float detail
                = texture(
                      noisetex,
                      detail_coord * detail_frequency + curl * curl_strength
                )
                      .x;

            density_cirrus -= detail * detail_amplitude;

            detail_amplitude *= 0.6;
            detail_frequency *= 2.0;
            curl_strength *= 4.0;

            detail_coord += 0.3 * wind_velocity * world_age;
        }

        density_cirrus = mix(1.0, 0.78, day_factor) * cube(max0(density_cirrus))
            * sqr(height_shaping) * smoothstep(0.0, 0.08, clouds_params.high_and_rays.x)
            * CLOUDS_CIRRUS_DENSITY;

        // High silky cirrostratus veil (Nubis Evolved p.65): calibrated to
        // cirrus density units (~0.005-0.015 -> translucent tau ~ 0.15-0.45).
        if (veil_amt > eps) {
            float v_macro = textureLod(
                noisetex, (0.0000008 / CLOUDS_CIRRUS_SIZE) * coord + 0.31, 0.0
            ).y;
            float v_fibre = textureLod(
                noisetex, (0.000007 / CLOUDS_CIRRUS_SIZE) * streak_coord + 0.006 * curl, 0.0
            ).x;
            float veil = veil_amt * 0.0085 * smoothstep(0.28, 0.80, v_macro)
                * (0.70 + 0.60 * v_fibre) * height_shaping * CLOUDS_CIRRUS_DENSITY;
            density_cirrus += veil;
        }
    }

    // Cirrocumulus. Stretch ice patches along the wind, then use each
    // scale to bend the next. The coarse field leaves clear sky between
    // patches even when individual filaments are optically thick.
    vec2 p = coord / CLOUDS_CIRROCUMULUS_SIZE;
    vec3 ice = textureLod(noisetex, 0.0000026 * p + 0.25, 0.0).xyw;
    float coverage = linear_step(0.245, 0.415, clouds_params.high_and_rays.y * ice.z);
    if (coverage <= 0.0) {
        return density_cirrus;
    }

    const vec2 along = vec2(cos(wind_angle), sin(wind_angle));
    vec2 trail = p - 0.61 * along * dot(p, along);
    vec2 flow = (0.11 * (ice.xy - vec2(0.5, 0.43)) + 0.026 * curl)
        * CLOUDS_CIRROCUMULUS_CURL_STRENGTH;
    vec3 band = textureLod(noisetex, 0.000022 * trail + flow, 0.0).xyw;
    vec2 bend = flow * 2.7 + 0.075 * CLOUDS_CIRROCUMULUS_CURL_STRENGTH
        * (band.xy - vec2(0.5, 0.43));
    vec3 tufts = textureLod(noisetex, 0.000079 * trail + bend, 0.0).xyw;
    float fine = textureLod(noisetex, 0.00019 * trail + 2.1 * bend, 0.0).y;
    float body = coverage * 0.66 - 0.28 + 0.85 * (band.x - 0.5)
        + 0.70 * (band.z - 0.535);
    float texture_detail = 0.64 * (tufts.z - 0.535) + 0.39 * (tufts.y - 0.43)
        + 0.21 * (fine - 0.43);
    float ice_content = max0(body + CLOUDS_CIRROCUMULUS_DETAIL_STRENGTH * texture_detail);
    float density_cirrocumulus = 0.055 * coverage * sqr(ice_content)
        * height_shaping * CLOUDS_CIRROCUMULUS_DENSITY;

    return density_cirrus + density_cirrocumulus;
}

float clouds_cirrus_optical_depth(vec3 ray_origin, vec3 ray_dir, float dither) {
    const uint step_count = CLOUDS_CIRRUS_LIGHTING_STEPS;
    const float max_ray_length = 1e3;
    const float step_growth = 1.5;

    // Assuming ray_origin is between inner and outer boundary, find distance to
    // closest layer boundary
    vec2 inner_sphere = intersect_sphere(
        ray_origin,
        ray_dir,
        clouds_cirrus_radius - 0.5 * CLOUDS_CIRRUS_THICKNESS
    );
    vec2 outer_sphere = intersect_sphere(
        ray_origin,
        ray_dir,
        clouds_cirrus_radius + 0.5 * CLOUDS_CIRRUS_THICKNESS
    );

    float ray_length
        = (inner_sphere.y >= 0.0) ? inner_sphere.x : outer_sphere.y;
    ray_length = min(ray_length, max_ray_length);

    // Find initial step length a so that Σ(ar^i) = rayLength
    float step_coeff = (step_growth - 1.0)
        / (pow(step_growth, float(step_count)) - 1.0) / step_growth;
    float step_length = ray_length * step_coeff;

    vec3 ray_pos = ray_origin;
    vec4 ray_step = vec4(ray_dir, 1.0) * step_length;

    float optical_depth = 0.0;

    for (uint i = 0u; i < step_count; ++i, ray_pos += ray_step.xyz) {
        ray_step *= step_growth;

        vec3 dithered_pos = ray_pos + ray_step.xyz * dither;

        float r = length(dithered_pos);
        float altitude_fraction
            = (r - clouds_cirrus_radius) * rcp(CLOUDS_CIRRUS_THICKNESS) + 0.5;
        if (clamp01(altitude_fraction) != altitude_fraction) {
            continue;
        }

        vec3 sphere_pos = dithered_pos * (clouds_cirrus_radius / r);

        optical_depth += clouds_cirrus_density(sphere_pos.xz, altitude_fraction)
            * ray_step.w;
    }

    return optical_depth;
}

vec2 clouds_cirrus_scattering(
    float density,
    float view_transmittance,
    float light_optical_depth,
    float cos_theta,
    float halo_strength
) {
    float extinct_scale = 1.0
        + 0.45
            * max0(
                smoothstep(0.0, 0.15, abs(sun_dir.y))
                - smoothstep(0.5, 0.7, clouds_params.high_and_rays.x)
            );
    float light_tau = clouds_cirrus_extinction_coeff * extinct_scale * light_optical_depth;
    vec4 phase_octaves = clouds_phase_ice_octaves(cos_theta, halo_strength);

    // Physical Wrenninge 4-octave ice scattering (replaces ad-hoc powder=8x)
    float powder = mix(1.0 - 0.30 * exp(-2.5 * max(light_tau, 0.04)), 1.0, smoothstep(-0.10, 0.50, cos_theta));
    vec2 dir_sc = clouds_scattering_direct(light_tau, phase_octaves, 1.0, powder);

    float sky_tau = 0.33 * CLOUDS_CIRRUS_THICKNESS * clouds_cirrus_extinction_coeff * density;
    float sky_sc = clouds_ambient_transfer(sky_tau, 1.0) * 2.0;

    float scattering_integral = 1.0 - view_transmittance;
    return vec2(dir_sc.x + dir_sc.y, sky_sc) * scattering_integral;
}

CloudsResult draw_cirrus_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither
) {
    float veil_amt = clouds_unpack_org_ice(clouds_params).w * CLOUDS_CIRRUS_COVERAGE;
    // Early exit if coverage is 0
    if (clouds_params.high_and_rays.x < eps
        && clouds_params.high_and_rays.y < eps
        && veil_amt < eps) {
        return clouds_not_hit;
    }

    // ---------------
    //   Ray Casting
    // ---------------

    float r = length(air_viewer_pos);

    vec2 dists
        = intersect_sphere(air_viewer_pos, ray_dir, clouds_cirrus_radius);
    bool planet_intersected
        = intersect_sphere(
              air_viewer_pos,
              ray_dir,
              min(r - 10.0, planet_radius)
          )
              .y
        >= 0.0;
    bool terrain_intersected = distance_to_terrain >= 0.0
        && r < clouds_cirrus_radius && distance_to_terrain < dists.y;

    if (dists.y < 0.0 // sphere not intersected
        || planet_intersected
            && r < clouds_cirrus_radius // planet blocking clouds
        || terrain_intersected) {
        return clouds_not_hit;
    }

    float distance_to_sphere = (r < clouds_cirrus_radius) ? dists.y : dists.x;
    vec3 sphere_pos = air_viewer_pos + ray_dir * distance_to_sphere;

    // ------------------
    //   Cloud Lighting
    // ------------------

    bool moonlit = sun_dir.y < -0.049;
    vec3 light_dir = moonlit ? moon_dir : sun_dir;
    float cos_theta = dot(ray_dir, light_dir);

    float density = clouds_cirrus_density(sphere_pos.xz, 0.5);
    if (density < eps) {
        return clouds_not_hit;
    }

    float light_optical_depth
        = clouds_cirrus_optical_depth(sphere_pos, light_dir, dither);
    float slant = min(rcp(abs(ray_dir.y) + 0.06), 12.0);
    float view_optical_depth = 0.5 * density * clouds_cirrus_extinction_coeff
        * CLOUDS_CIRRUS_THICKNESS * slant;
    float view_transmittance = exp(-view_optical_depth);

    vec2 scattering = clouds_cirrus_scattering(
        density,
        view_transmittance,
        light_optical_depth,
        cos_theta,
        veil_amt
    );

    vec3 light_color
        = sunlight_color * atmosphere_transmittance(sphere_pos, light_dir)
        * (moonlit ? moon_color : sun_color);

    vec3 clouds_scattering
        = scattering.x * light_color + scattering.y * sky_color;
    clouds_scattering = clouds_aerial_perspective(
        clouds_scattering,
        view_transmittance,
        air_viewer_pos,
        sphere_pos,
        ray_dir,
        clear_sky
    );

    return CloudsResult(
        vec4(clouds_scattering, scattering.y),
        view_transmittance,
        distance_to_sphere,
        false
    );
}

#endif
