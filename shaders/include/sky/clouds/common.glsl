#if !defined INCLUDE_SKY_CLOUDS_COMMON
#define INCLUDE_SKY_CLOUDS_COMMON

#include "/include/sky/atmosphere.glsl"
#include "/include/sky/clouds/constants.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/geometry.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/sampling.glsl"

uniform float day_factor;

// ----

struct CloudsResult {
    vec4 scattering; // w = ambient scattering, for lightning flashes
    float transmittance;
    float apparent_distance;
    bool volumetric_front;
};

const CloudsResult clouds_not_hit = CloudsResult(vec4(0.0), 1.0, 1e6, false);

// Keep neighbouring pixels on the same blue-noise slice but vary its phase
// between tiles. The offset stays fixed over the temporal R1/R2 sequence.
ivec2 cloud_seed_texel(ivec2 pixel) {
    ivec2 tile = pixel >> 6;
    ivec2 shift = tile.x * ivec2(17, 11) + tile.y * ivec2(29, -18);
    return (pixel + shift) & 63;
}

float clouds_overcast_factor() {
    float l0_cover = 0.0;
#ifdef CLOUDS_VOLUMETRIC
    l0_cover = clamp01(
        dot(clouds_params.low_shape.xy, vec2(0.55, 0.45))
        * (1.0 + 0.30 * clouds_params.low_shape.z)
    );
#endif
    float dry_overcast = smoothstep(0.50, 0.90, l0_cover);
    return clamp01(max(dry_overcast * 0.85, rainStrength));
}

vec3 cloud_air_background(vec3 ray_dir, vec3 clear_sky) {
#if defined PROGRAM_DEFERRED1 && defined ATMOSPHERE_SCATTERING_LUT
    vec3 aerial_sky = atmosphere_scattering(
        ray_dir,
        sun_color,
        sun_dir,
        moon_color,
        moon_dir,
        /* use_klein_nishina_phase */ false
    );
#else
    vec3 aerial_sky = clear_sky;
#endif
    return aerial_sky;
}

// Realistic lower-troposphere boundary-layer aerosol haze (H = 1.25 km, ~70-80 km visibility)
// layered onto the ultra-clean sky LUT extinction so distant horizon clouds (30-90 km)
// recede smoothly into the exact camera_sky airlight without screen-space blur halos.
const float cloud_boundary_haze_mie_mul = 8.0;

vec3 cloud_air_transmission(vec3 ray_origin, vec3 ray_dir, float distance_to_entry) {
    if (distance_to_entry < 1.0) return vec3(1.0);
    float min_altitude;
    vec2 airmass = atmosphere_segment_airmass(
        ray_origin, ray_dir, distance_to_entry, min_altitude
    );
    vec3 tau = air_extinction_coefficients * airmass.xyx
        + (cloud_boundary_haze_mie_mul * airmass.y) * air_mie_coefficient;
    vec3 air_transmittance = clamp01(exp(-tau));

    return air_transmittance;
}

// The sky LUT has angular axes only. Reorient it at the endpoint and
// approximate the shorter air column with an exponential density profile.
// Normalize the integrated source by (1 - exp(-tau)) / tau so thick
// horizon paths do not lose radiance in proportion to density alone.
vec3 cloud_endpoint_sky(vec3 eye, vec3 dir, float dist, vec3 camera_sky) {
#ifdef ATMOSPHERE_SCATTERING_LUT
    vec3 hit = eye + dir * dist;
    vec3 up = normalize(hit);
    float rise = max0(length(hit) - length(eye));
    vec2 density = exp(-rise / air_scale_heights);
    float mu = max0(dot(up, dir));
    vec2 c = sqrt(half_pi * planet_radius / air_scale_heights);
    vec2 column = air_scale_heights * c / (1.0 + (c - 1.0) * mu);
    vec2 remaining = column * density;
    vec3 tau0 = air_extinction_coefficients * column.xyx;
    vec3 tau1 = air_extinction_coefficients * remaining.xyx;
    vec3 norm = (tau0 / (1.0 - exp(-tau0)))
        * mix((1.0 - exp(-tau1)) / max(tau1, vec3(1e-5)),
              1.0 - 0.5 * tau1, lessThan(tau1, vec3(0.001)));
    return atmosphere_scattering_scaled(
        dir, sun_color, sun_dir, moon_color, moon_dir, false,
        up, density.x * norm, density.y * norm
    );
#else
    return camera_sky;
#endif
}

vec3 clouds_aerial_perspective(
    vec3 clouds_scattering,
    float clouds_transmittance,
    vec3 ray_origin,
    vec3 ray_end,
    vec3 ray_dir,
    vec3 clear_sky
) {
    vec3 sky = cloud_air_background(ray_dir, clear_sky);
    float dist = length(ray_end - ray_origin);
    vec3 tr = cloud_air_transmission(ray_origin, ray_dir, dist);
    vec3 behind = cloud_endpoint_sky(ray_origin, ray_dir, dist, sky);
    return clouds_scattering * tr + (1.0 - clouds_transmittance) * max0(sky - tr * behind);
}

CloudsResult blend_layers(CloudsResult old, CloudsResult new) {
    bool new_in_front = new.apparent_distance < old.apparent_distance;

    vec4 scattering_behind = new_in_front ? old.scattering : new.scattering;
    vec4 scattering_in_front = new_in_front ? new.scattering : old.scattering;
    float transmittance_in_front
        = new_in_front ? new.transmittance : old.transmittance;

    return CloudsResult(
        scattering_in_front + transmittance_in_front * scattering_behind,
        old.transmittance * new.transmittance,
        min(old.apparent_distance, new.apparent_distance),
        new_in_front ? new.volumetric_front : old.volumetric_front
    );
}

#endif
