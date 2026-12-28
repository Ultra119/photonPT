#if !defined INCLUDE_SKY_CLOUDS_COMMON
#define INCLUDE_SKY_CLOUDS_COMMON

#include "/include/sky/atmosphere.glsl"
#include "/include/sky/horizon.glsl"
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

// Analytic under-cloud horizon mist fallback (used on frame 0 and offline
// renders without colortex4). Attenuates direct sun scatter strongly through
// thick overcast decks so rainy sunsets stay naturally neutral instead of orange.
vec3 overcast_horizon_mist(
    vec3 sky_col,
    vec3 sun_col,
    vec3 moon_col,
    vec3 ray_dir
) {
    bool moonlit = sun_dir.y < -0.04;
    vec3 active_light_dir = moonlit ? moon_dir : sun_dir;
    vec3 active_light_col = moonlit ? moon_col : sun_col;

    vec3 cloud_direct = sunlight_color
        * atmosphere_transmittance(
            max(active_light_dir.y, 0.02),
            clouds_params.geometry.x
        ) * active_light_col;

    float overcast = clouds_overcast_factor();
    float deck_direct_trans = exp(-4.5 * overcast);
    float day_blend = smoothstep(-0.04, 0.04, sun_dir.y);
    float dir_scatter = mix(0.03, 0.06, day_blend) * deck_direct_trans
        * mix(0.85, 1.25, 0.5 + 0.5 * dot(ray_dir, active_light_dir))
        * smoothstep(-0.02, 0.15, active_light_dir.y);

    float sky_trans = mix(0.65, 0.35, rainStrength);
    return max0(
        sky_col * (rcp(tau) * sky_trans)
        + cloud_direct * (dir_scatter * rcp(tau))
    );
}

vec3 clouds_aerial_perspective_ex(
    vec3 clouds_scattering,
    float clouds_transmittance,
    vec3 ray_origin,
    vec3 ray_end,
    vec3 ray_dir,
    vec3 clear_sky,
    out vec3 out_air_transmittance,
    out vec3 out_aerial_sky
) {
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
    vec3 segment = ray_end - ray_origin;
    float distance_to_entry = length(segment);
    if (distance_to_entry < 1.0) {
        out_air_transmittance = vec3(1.0);
        out_aerial_sky = aerial_sky;
        return clouds_scattering;
    }

    float min_altitude;
    vec2 airmass = atmosphere_segment_airmass(
        ray_origin, ray_dir, distance_to_entry, min_altitude
    );
    vec3 air_transmittance = clamp01(
        exp(-air_extinction_coefficients * airmass.xyx)
    );

    float tangent = smoothstep(4.0e4, 1.0e5, distance_to_entry);

    float overcast = clouds_overcast_factor();
    // Above the cloud base the intervening air is clear Rayleigh atmosphere,
    // not under-cloud rain mist.
    float below_clouds = 1.0 - smoothstep(
        clouds_params.geometry.x - 150.0,
        clouds_params.geometry.x + 250.0,
        length(ray_origin)
    );
    float overcast_haze = clamp01(
        max(smoothstep(0.50, 0.85, overcast), rainStrength)
    ) * below_clouds;
#if defined CLOUDS_USE_SKY_MAP_HORIZON
    vec3 overcast_mist = texelFetch(colortex4, ivec2(191, 3), 0).rgb;
    if (any(isnan(overcast_mist)) || any(isinf(overcast_mist))
        || max_of(overcast_mist) <= 1e-6) {
        overcast_mist = overcast_horizon_mist(sky_color, sun_color, moon_color, ray_dir);
    }
#else
    vec3 overcast_mist
        = overcast_horizon_mist(sky_color, sun_color, moon_color, ray_dir);
#endif
    aerial_sky = mix(aerial_sky, overcast_mist, overcast_haze);
    air_transmittance
        = mix(air_transmittance, vec3(air_transmittance.x), 0.8 * overcast_haze);

    // Moist air below a deck loses contrast faster than clear Rayleigh air.
    air_transmittance *= exp(-distance_to_entry * (0.000046 * overcast_haze));
    // At the planetary tangent the ground test rejects the entire shell.
    air_transmittance *= 1.0 - tangent;
    out_air_transmittance = air_transmittance;
    out_aerial_sky = aerial_sky;
    vec3 airlight = (1.0 - air_transmittance) * aerial_sky;
    return (1.0 - clouds_transmittance) * airlight + clouds_scattering * air_transmittance;
}

vec3 clouds_aerial_perspective(
    vec3 clouds_scattering,
    float clouds_transmittance,
    vec3 ray_origin,
    vec3 ray_end,
    vec3 ray_dir,
    vec3 clear_sky
) {
    vec3 unused_tr, unused_sky;
    return clouds_aerial_perspective_ex(
        clouds_scattering,
        clouds_transmittance,
        ray_origin,
        ray_end,
        ray_dir,
        clear_sky,
        unused_tr,
        unused_sky
    );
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
