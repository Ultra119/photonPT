#if !defined INCLUDE_SKY_CREPUSCULAR_RAYS
#define INCLUDE_SKY_CREPUSCULAR_RAYS

#include "/include/lighting/cloud_shadows.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/sky/clouds/common.glsl"

vec3 draw_crepuscular_rays(
    sampler2D cloud_shadow_map,
    vec3 ray_direction_world,
    float max_distance_blocks,
    float dither
) {
#ifndef CLOUD_SHADOWS
    return vec3(0.0);
#else
    if (clouds_params.high_and_rays.w <= eps || light_dir.y <= 0.005) {
        return vec3(0.0);
    }

    const uint step_count_horizon = CREPUSCULAR_RAYS_STEPS_HORIZON;
    const uint step_count_zenith = CREPUSCULAR_RAYS_STEPS_ZENITH;
    const float max_ray_length = 4096.0 / (CLOUDS_SCALE / 10.0);
    // Shafts live below the cloud base and in front of clouds/terrain.
    const float volume_inner_radius = planet_radius - 100.0;
    float volume_outer_radius = clouds_params.geometry.x;
    const float underground_light_fade_distance = 100.0;

    uint step_count = max(
        1u,
        uint(mix(
            float(step_count_horizon),
            float(step_count_zenith),
            dampen(abs(ray_direction_world.y))
        ))
    );
    float inv_steps = rcp(float(step_count));

    // Calculate ray start and ray end in world blocks

    float r = planet_radius + (eyeAltitude - SEA_LEVEL) * CLOUDS_SCALE;
    vec2 dists = intersect_spherical_shell(
                     ray_direction_world.y,
                     r,
                     volume_inner_radius,
                     volume_outer_radius
                 )
        * rcp(CLOUDS_SCALE);
    dists.y = min(dists.y, max_distance_blocks);
    if (dists.y <= dists.x) {
        return vec3(0.0);
    }

    float ray_length = clamp(dists.y - dists.x, 0.0, max_ray_length);
    vec3 camera_origin_scene = gbufferModelViewInverse[3].xyz;
    vec3 ray_origin_planet = vec3(0.0, r, 0.0);

    float scattering_integral = 0.0;

    for (uint i = 0u; i < step_count; ++i) {
        float u0 = float(i) * inv_steps;
        float u1 = float(i + 1u) * inv_steps;
        float t0 = ray_length * (0.25 * u0 + 0.75 * u0 * u0);
        float t1 = ray_length * (0.25 * u1 + 0.75 * u1 * u1);
        float step_length = t1 - t0;
        float dist = dists.x + mix(t0, t1, dither);

        vec3 ray_position_planet
            = ray_origin_planet + ray_direction_world * (dist * CLOUDS_SCALE);
        vec3 ray_position_scene
            = camera_origin_scene + ray_direction_world * dist;

        float cloud_shadow
            = get_cloud_shadows_fast(cloud_shadow_map, ray_position_scene);
        float a = linear_step(
            sqr(planet_radius - underground_light_fade_distance),
            sqr(planet_radius),
            length_squared(ray_position_planet)
        );
        float b = smoothstep(16.0, 120.0, dist) * exp(-0.00055 * dist);

        scattering_integral += cloud_shadow * a * b * step_length;
    }

    // Focused forward Mie lobe

    vec3 light_color
        = sunlight_color * atmosphere_transmittance(light_dir.y, planet_radius)
        * (sunAngle > 0.5 ? moon_color : sun_color);

    float LoV = dot(ray_direction_world, light_dir);
    float phase = min(henyey_greenstein_phase(LoV, 0.84), 3.0);

    vec3 scattering_coeff = dampen(clouds_params.high_and_rays.w)
        * (12.0 * air_rayleigh_coefficient + 110.0 * air_mie_coefficient)
        * (CLOUDS_SCALE / 10.0);

    return scattering_integral * scattering_coeff * light_color * phase
        * clouds_params.high_and_rays.w * (0.35 * CREPUSCULAR_RAYS_INTENSITY);
#endif
}

#endif // INCLUDE_SKY_CREPUSCULAR_RAYS
