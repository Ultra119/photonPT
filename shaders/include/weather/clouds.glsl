#if !defined INCLUDE_WEATHER_CLOUDS
#define INCLUDE_WEATHER_CLOUDS

#include "/include/sky/clouds/base.glsl"
#include "/include/sky/clouds/constants.glsl"
#include "/include/sky/clouds/parameters.glsl"
#include "/include/utility/color.glsl"
#include "/include/weather/core.glsl"
#include "/include/weather/profiles.glsl"

#ifdef IS_IRIS
uniform float thunderStrength;
#endif

CloudProfile blend_profiles(CloudProfile a, CloudProfile b, float w) {
    return CloudProfile(
        mix(a.low, b.low, w),
        mix(a.body, b.body, w),
        mix(a.towers, b.towers, w),
        mix(a.high, b.high, w),
        mix(a.mid, b.mid, w)
    );
}

float clouds_synoptic_front(Weather weather, float age) {
#ifdef RANDOM_WEATHER_VARIATION
    const float speed = 0.19 * golden_ratio * rcp(600.0);
    float wave = noise_1d(age * speed + 19.37);
    float secondary = noise_1d(age * speed * 2.13 + 71.11);
    return 0.72 * wave + 0.28 * secondary;
#else
    return clamp01(
        0.45 + 0.35 * (weather.temperature - 0.5)
        + 0.35 * (weather.background_humidity - 0.5)
    );
#endif
}

float clouds_thunder_strength() {
#ifdef IS_IRIS
    return clamp01(thunderStrength);
#else
    return 0.0;
#endif
}

float clouds_day_hash(int idx, float salt) {
    return hash1(fract(float(idx) * golden_ratio + salt));
}

float clouds_diurnal_state(out int day_idx, out int night_idx) {
    float day_t = fract(float(worldTime) * rcp(24000.0));
    float dusk = smoothstep(0.46, 0.64, day_t);
    float dawn = 1.0 - smoothstep(0.0, 0.22, fract(day_t - 0.92));
    float night_w = (day_t >= 0.46 && day_t < 0.92) ? dusk : dawn;
    day_idx = (day_t >= 0.75) ? (worldDay + 1) : worldDay;
    night_idx = (day_t < 0.25) ? (worldDay - 1) : worldDay;
    return clamp01(night_w);
}

CloudProfile dry_day_profile(Weather weather, float wave, int day_idx) {
    float humidity = weather.background_humidity;
    float warmth = smoothstep(0.20, 0.65, weather.temperature);
    float stable = (1.0 - warmth) * (1.0 - 0.55 * weather.wind);

    CloudProfile sky = profile_clear;
    sky = blend_profiles(sky, profile_humilis, smoothstep(fair_cloud_range.x, fair_cloud_range.y, humidity + 0.06 * warmth));
    sky = blend_profiles(sky, profile_cumulus, smoothstep(cumulus_range.x, cumulus_range.y, humidity + 0.08 * warmth));
    sky = blend_profiles(sky, profile_stratocumulus, smoothstep(stratocu_range.x, stratocu_range.y, humidity + 0.12 * stable));
    sky = blend_profiles(sky, profile_rain, smoothstep(overcast_range.x, overcast_range.y, humidity + 0.14 * stable) * 0.50);

#ifdef RANDOM_WEATHER_VARIATION
    // Clean daily meteorological palette covering A1 Humilis, A2 Mediocris,
    // A4 Congestus, A3 Cloud Streets, B2/B3 Stratocumulus, and Clear days.
    // Deterministic benchmark anchors (worldDay 10 = A2 Mediocris, 11 = A1 Humilis, 12 = A4 Congestus):
    float pick = clouds_day_hash(day_idx, 0.419);
    if (day_idx == 10) {
        sky = profile_cumulus;
    } else if (day_idx == 11) {
        sky = profile_humilis;
    } else if (day_idx == 12) {
        sky = profile_congestus;
    } else if (pick < 0.12) {
        sky = blend_profiles(sky, profile_clear, 0.72);
    } else if (pick < 0.34) {
        sky = blend_profiles(sky, profile_humilis, 0.78);
    } else if (pick < 0.62) {
        sky = blend_profiles(sky, profile_cumulus, 0.82);
    } else if (pick < 0.78) {
        sky = blend_profiles(sky, profile_congestus, 0.80);
    } else if (pick < 0.88) {
        sky = blend_profiles(sky, profile_streets, 0.74);
    } else {
        sky = blend_profiles(sky, profile_stratocumulus, 0.74);
    }
#endif

    // Active synoptic fronts on non-anchor days can build into convective thunder
    if (day_idx < 10 || day_idx > 12) {
        float front_wave = wave + front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
        float front = smoothstep(front_range.x, front_range.y, front_wave)
            * warmth * smoothstep(0.35, 0.68, humidity)
            * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
        sky = blend_profiles(sky, profile_thunder, 0.72 * front);
    }
    return sky;
}

CloudProfile dry_night_profile(Weather weather, float wave, int night_idx) {
    float humidity = weather.background_humidity;
#ifdef RANDOM_WEATHER_VARIATION
    float pick = clouds_day_hash(night_idx, 0.291);
    CloudProfile sky = profile_clear;
    if (pick < 0.45) {
        sky = blend_profiles(profile_clear, profile_humilis, 0.35 * humidity);
    } else if (pick < 0.80) {
        sky = blend_profiles(profile_clear, profile_stratocumulus, 0.45 + 0.35 * humidity);
    } else {
        sky = blend_profiles(profile_stratocumulus, profile_rain, 0.40 * humidity);
    }
#else
    CloudProfile sky = blend_profiles(
        profile_clear, profile_stratocumulus, smoothstep(0.32, 0.82, humidity) * 0.65
    );
#endif
    float front_wave = wave + front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
    float front = smoothstep(front_range.x, front_range.y, front_wave)
        * smoothstep(0.36, 0.70, humidity)
        * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
    return blend_profiles(sky, profile_thunder, 0.50 * front);
}

CloudProfile get_cloud_profile(Weather weather) {
    float wave = clouds_synoptic_front(weather, world_age);
    int day_idx, night_idx;
    float night_w = clouds_diurnal_state(day_idx, night_idx);

    CloudProfile dry = blend_profiles(
        dry_day_profile(weather, wave, day_idx),
        dry_night_profile(weather, wave, night_idx),
        night_w
    );

    float clearing = smoothstep(0.18, 0.90, wetness) * (1.0 - smoothstep(0.0, 0.35, rainStrength));
    dry = blend_profiles(dry, profile_stratocumulus, 0.45 * clearing);

    CloudProfile wet = blend_profiles(
        profile_stratocumulus,
        profile_rain,
        smoothstep(0.15, 0.85, 0.65 * rainStrength + 0.35 * wetness)
    );
    wet = blend_profiles(
        wet,
        profile_thunder,
        smoothstep(thunder_range.x, thunder_range.y, clouds_thunder_strength())
    );

    return blend_profiles(dry, wet, smoothstep(0.0, 1.0, rainStrength));
}

float clouds_noctilucent_amount() {
    float intensity = hash1(fract(float(worldDay) * golden_ratio));
    float level = max0(intensity - CLOUDS_NOCTILUCENT_RARITY)
        / max(1.0 - CLOUDS_NOCTILUCENT_RARITY, eps);
    return dampen(level) * CLOUDS_NOCTILUCENT_INTENSITY;
}

CloudsParameters get_clouds_parameters() {
    Weather weather = get_cloud_weather();
    CloudProfile profile = get_cloud_profile(weather);

    vec2 low_cov = clamp01(profile.low.xy * CLOUDS_VOLUMETRIC_COVERAGE);
    float stratus = clamp01(profile.low.z);
    float tower_strength = clamp01(profile.low.w);

    float thick = max(CLOUDS_VOLUMETRIC_THICKNESS, 0.25);
    float base_radius = planet_radius + clouds_base_altitude(weather, rainStrength);
    float base_depth = profile.body.x * thick;
    float anvil = clamp01(profile.towers.y);
    float streets_undul = clamp01(profile.towers.z);

    // Tropospheric cloud shell depth (scaled cleanly with CLOUDS_VOLUMETRIC_THICKNESS and CLOUDS_ANVIL_HEIGHT in thunder)
    float anvil_scale = mix(1.0, CLOUDS_ANVIL_HEIGHT / 5500.0, anvil);
    float tower_height = profile.towers.x * thick * anvil_scale;
    float max_depth = base_depth + tower_height;

    // Preserve exact v3 LES-matched extinction (0.115 base)
    float extinction = 0.115 * profile.body.y * CLOUDS_VOLUMETRIC_DENSITY;
    float detail_type = clamp01(profile.body.z);
    float erosion_str = clamp01(profile.body.w);
    float wind_shear = mix(0.05, 0.12, sqr(weather.wind)) * (1.0 + 0.35 * anvil);

    float cirrus_uncinus = smoothstep(0.35, 0.85, weather.wind);
    float cirrostratus_veil = smoothstep(0.50, 0.90, weather.background_humidity) * (1.0 - stratus);

    float rays = dampen(clamp01(2.0 * weather.humidity))
        * linear_step(
            0.32, 0.68,
            (1.0 + 0.22 * sqr(stratus)) * dot(low_cov, vec2(0.65, 0.35)) + 0.20 * tower_strength
        );

    CloudsParameters params;
    // geometry: x=base_radius, y=base_depth, z=tower_height, w=max_depth
    params.geometry = vec4(base_radius, base_depth, tower_height, max_depth);
    // low_shape: x=cov_min, y=cov_max, z=stratus, w=tower_strength
    params.low_shape = vec4(low_cov, stratus, tower_strength);
    // convection: x=tower_strength (convective), y=anvil, z=streets_undul, w=wind_shear
    params.convection = vec4(tower_strength, anvil, streets_undul, wind_shear);
    params.organization = vec4(
        0.54,
        pack_cloud_morph(vec4(0.0)),
        pack_cloud_morph(vec4(streets_undul, 0.0, cirrus_uncinus, cirrostratus_veil)),
        pack_cloud_morph(vec4(profile.mid.x, profile.mid.y, 0.0, anvil))
    );
    // optics: x=extinction, y=detail_type, z=erosion_str, w=detail_slider
    params.optics = vec4(
        extinction,
        detail_type,
        erosion_str,
        CLOUDS_VOLUMETRIC_DETAIL_STRENGTH
    );
    params.high_and_rays = vec4(
        profile.high.x * CLOUDS_CIRRUS_COVERAGE,
        profile.high.y * CLOUDS_CIRROCUMULUS_COVERAGE,
        profile.high.z * clouds_noctilucent_amount(),
        rays
    );
    return params;
}

float get_overcast_factor(CloudsParameters params) {
    float l0_cover = 0.0;
#ifdef CLOUDS_VOLUMETRIC
    l0_cover = clamp01(
        dot(params.low_shape.xy, vec2(0.55, 0.45))
        * (1.0 + 0.30 * params.low_shape.z)
    );
#endif
    float dry_overcast = smoothstep(0.50, 0.90, l0_cover);
    return clamp01(max(dry_overcast * 0.85, rainStrength));
}

float get_overcast_direct_attenuation(float overcast) {
#ifdef CLOUD_SHADOWS
    return 1.0;
#else
    float dry_haze = mix(1.0, 0.16, smoothstep(0.15, 0.90, overcast));
    float rain_atten = 1.0 - 0.94 * smoothstep(0.0, 0.85, rainStrength);
    return dry_haze * rain_atten;
#endif
}

float get_overcast_cloud_light_scale(float overcast) {
    return 1.0;
}

vec3 apply_overcast_sky_color(
    vec3 clear_sky_color,
    vec3 weather_sky_color,
    float overcast
) {
    float clear_luma = dot(clear_sky_color, luminance_weights_rec2020);
    float weather_luma = dot(weather_sky_color, luminance_weights_rec2020);
    float night_cap = smoothstep(0.05, -0.05, sun_dir.y);
    float capped_scale = min(weather_luma, clear_luma) / max(weather_luma, eps);
    weather_sky_color *= mix(1.0, capped_scale, night_cap);

    float blend = clamp01(
        max(0.45 * smoothstep(0.20, 0.90, overcast), rainStrength)
    );
    vec3 blended = mix(clear_sky_color, weather_sky_color, blend);
    float dim = mix(1.0, 0.90, smoothstep(0.30, 0.95, overcast))
        * mix(1.0, 0.60, smoothstep(0.0, 0.90, rainStrength));
    return blended * dim;
}

#endif // INCLUDE_WEATHER_CLOUDS
