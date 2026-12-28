#if !defined INCLUDE_SKY_CLOUDS_NOCTILUCENT
#define INCLUDE_SKY_CLOUDS_NOCTILUCENT

// Mesospheric (~80 km) noctilucent clouds illuminated above Earth's ozone shadow in twilight.

#include "common.glsl"

float clouds_noctilucent_density(vec2 world_xz) {
    const float wind_angle = (CLOUDS_CIRRUS_WIND_ANGLE + 22.0) * degree;
    const vec2 wd = vec2(cos(wind_angle), sin(wind_angle));
    const vec2 sd = vec2(wd.y, -wd.x);

    vec2 p = (world_xz + wd * (28.0 * world_age)) * 0.25;
    vec2 along = wd * dot(p, wd);
    vec2 across = sd * dot(p, sd);

    // Flow warp (noisetex.rga)
    vec3 f0 = textureLod(noisetex, p * 0.0000011 + vec2(0.13, 0.61), 0.0).rga;
    vec2 warp = (f0.rg - vec2(0.5, 0.43)) * 0.085;

    vec2 veil_uv = (0.45 * along + 1.35 * across) * 0.0000024 + warp;
    vec3 v1 = textureLod(noisetex, veil_uv, 0.0).rga;
    vec2 wave_uv = (1.55 * along + 0.55 * across) * 0.0000085 + 0.055 * (v1.rg - 0.5);
    vec3 v2 = textureLod(noisetex, wave_uv, 0.0).rga;
    float fine = textureLod(noisetex, wave_uv * 2.4 + 0.04 * (v2.rg - 0.5), 0.0).g;

    float macro_env = smoothstep(0.30, 0.80, f0.z);
    float veil = smoothstep(0.28, 0.82, 0.60 * v1.r + 0.40 * v2.r);
    float ripples = smoothstep(0.42, 0.86, 0.65 * v2.z + 0.35 * fine);
    float ridge = pow(max0(1.0 - abs(v2.r * 2.0 - 1.0)), 3.0) * smoothstep(0.35, 0.78, v1.z);

    float d = macro_env * (0.42 * veil + 0.48 * ripples * veil + 0.75 * ridge);
    return sqr(max0(d)) * clouds_params.high_and_rays.z * CLOUDS_NOCTILUCENT_INTENSITY;
}

vec4 draw_noctilucent_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky
) {
    // Twilight window: sun elevation in [-17, -2.5] deg.
    float twilight_win = smoothstep(-0.30, -0.17, sun_dir.y) * (1.0 - smoothstep(-0.07, -0.02, sun_dir.y));
    if (twilight_win <= 1e-4 || clouds_params.high_and_rays.z <= eps || CLOUDS_NOCTILUCENT_INTENSITY <= eps) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    float r = length(air_viewer_pos);
    vec2 dists = intersect_sphere(air_viewer_pos, ray_dir, clouds_noctilucent_radius);
    bool planet_hit = intersect_sphere(
        air_viewer_pos, ray_dir, min(r - 10.0, planet_radius)
    ).y >= 0.0;
    if (dists.y < 0.0 || (planet_hit && r < clouds_noctilucent_radius)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    float distance_to_sphere = (r < clouds_noctilucent_radius) ? dists.y : dists.x;
    float horizon_fade = 1.0 - smoothstep(260e3, 820e3, distance_to_sphere);
    if (horizon_fade <= 1e-3) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    vec3 sphere_pos = air_viewer_pos + ray_dir * distance_to_sphere;

    // Curved-Earth shadow test above ~25 km ozone shadow height.
    float proj = dot(sphere_pos, sun_dir);
    float min_r = (proj >= 0.0)
        ? length(sphere_pos)
        : sqrt(max0(dot(sphere_pos, sphere_pos) - proj * proj));
    float tangent_alt = min_r - planet_radius;
    float earth_sunlit = smoothstep(18000.0, 38000.0, tangent_alt);
    if (earth_sunlit <= 1e-3) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    vec2 world_xz = sphere_pos.xz + camera_world_xz() * CLOUDS_SCALE;
    float density = clouds_noctilucent_density(world_xz) * horizon_fade;
    if (density <= 1e-4) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }

    float mu_v = abs(dot(sphere_pos, ray_dir) / max(length(sphere_pos), 1.0));
    float slant = min(rcp(mu_v + 0.06), 10.0);
    float tau_nlc = 0.032 * density * slant;
    float transmittance = exp(-tau_nlc);

    // Ozone-filtered twilight sun and forward Mie scatter.
    float cos_vl = dot(ray_dir, sun_dir);
    float phase = 0.65 * henyey_greenstein_phase_safe(cos_vl, 0.72) + 0.35 * isotropic_phase;
    vec3 solar_at_nlc = sunlight_color * atmosphere_transmittance(sphere_pos, sun_dir);
    // Blue spectral weighting for small mesospheric ice crystals.
    const vec3 nlc_spectral = vec3(0.42, 0.88, 2.35);
    vec3 scattering = (twilight_win * earth_sunlit) * solar_at_nlc * nlc_spectral
        * phase * (1.0 - transmittance) * 1.35;

    scattering = clouds_aerial_perspective(
        scattering,
        transmittance,
        air_viewer_pos,
        sphere_pos,
        ray_dir,
        clear_sky
    );

    return vec4(scattering, transmittance);
}

#endif // INCLUDE_SKY_CLOUDS_NOCTILUCENT
