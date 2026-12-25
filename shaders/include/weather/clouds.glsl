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
        mix(a.mid, b.mid, w),
        mix(a.hzd_ndf, b.hzd_ndf, w),
        mix(a.hzd_shape, b.hzd_shape, w),
        mix(a.cirrus_veil, b.cirrus_veil, w),
        mix(a.bank_scale, b.bank_scale, w),
        mix(a.custom, b.custom, w),
        mix(a.spatial_mix, b.spatial_mix, w)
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

    // Humidity-driven baseline (also serves as the clean fallback when RANDOM_WEATHER_VARIATION is off):
    // smoothly traverses clear -> cumulus -> stratocumulus -> overcast.
    CloudProfile sky = profile_clear;
    sky = blend_profiles(sky, profile_cumulus, smoothstep(fair_cloud_range.x, fair_cloud_range.y, humidity + 0.06 * warmth));
    sky = blend_profiles(sky, profile_stratocumulus, smoothstep(stratocu_range.x, stratocu_range.y, humidity + 0.12 * stable));
    sky = blend_profiles(sky, profile_overcast, smoothstep(overcast_range.x, overcast_range.y, humidity + 0.14 * stable));

#ifdef RANDOM_WEATHER_VARIATION
#ifdef CLOUDS_DEBUG_DAY_ANCHORS
    // Deterministic benchmark anchors (worldDay 10..20, enabled by offline eval/bench tools):
    //   10 = cumulus, 11 = clear (0% lower + trace cirrus), 12 = scattered,
    //   13 = towering, 14 = stratocumulus, 15 = overcast, 16 = storm,
    //   17 = A3 cloud streets, 18 = B2/B3 stratocumulus undulatus,
    //   19 = upper layers only (0% lower + cirrus & altocumulus),
    //   20 = multi-zone mesoscale sky showcase (~24 km spatial cells + clear windows)
    if (day_idx >= 10 && day_idx <= 19) {
        CloudProfile anchor = profile_cumulus;
        if (day_idx == 11) anchor = profile_clear;
        else if (day_idx == 12) anchor = profile_scattered;
        else if (day_idx == 13) anchor = profile_towering;
        else if (day_idx == 14) anchor = profile_stratocumulus;
        else if (day_idx == 15) anchor = profile_overcast;
        else if (day_idx == 16) anchor = profile_storm;
        else if (day_idx == 17) anchor = profile_streets;
        else if (day_idx == 18) anchor = profile_undulatus;
        else if (day_idx == 19) anchor = profile_upper_only;
        // Pure homogeneous preset on anchors Day 10..19 for clean reference verification
        anchor.spatial_mix = 0.0;
        return anchor;
    } else if (day_idx == 20) {
        return profile_multizone;
    }
#endif

    // Distinct daily dominant weather regime:
    //   ~12% completely clear (0% lower + ~5% trace cirrus)
    //   ~15% upper layers only (0% lower + expressive cirrus/cirrocumulus/altocumulus)
    //   ~73% volumetric lower regimes with ~24 km mesoscale spatial zones & clear windows
    float pick = clouds_day_hash(day_idx, 0.419);
    if (pick < 0.12) {
        return profile_clear;
    } else if (pick < 0.27) {
        return profile_upper_only;
    } else if (pick < 0.49) {
        sky = blend_profiles(sky, profile_cumulus, 0.88);
    } else if (pick < 0.59) {
        sky = blend_profiles(sky, profile_scattered, 0.88);
    } else if (pick < 0.71) {
        sky = blend_profiles(sky, profile_towering, 0.88);
    } else if (pick < 0.80) {
        sky = blend_profiles(sky, profile_stratocumulus, 0.88);
    } else if (pick < 0.87) {
        sky = blend_profiles(sky, profile_streets, 0.88);
    } else if (pick < 0.92) {
        sky = blend_profiles(sky, profile_undulatus, 0.88);
    } else if (pick < 0.97) {
        sky = blend_profiles(sky, profile_broken_overcast, 0.88);
    } else {
        sky = blend_profiles(sky, profile_overcast, 0.88);
    }
#endif

    // Active synoptic fronts build convective cumulus congestus, and only strong warm-humid
    // fronts spawn rare isolated distant Cb incus cells without turning sunny skies into overcast.
#ifdef CLOUDS_DEBUG_DAY_ANCHORS
    if (day_idx < 10 || day_idx > 20)
#endif
    {
        float front_wave = wave + front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
        float front = smoothstep(front_range.x, front_range.y, front_wave)
            * warmth * smoothstep(0.35, 0.68, humidity)
            * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
        sky = blend_profiles(sky, profile_towering, 0.55 * front);
        float cb_front = smoothstep(0.48, 0.96, front);
        sky.towers.y = max(sky.towers.y, 0.52 * cb_front);
        sky.towers.x = max(sky.towers.x, 1800.0 * cb_front);
    }
    return sky;
}

CloudProfile dry_night_profile(Weather weather, float wave, int night_idx) {
    float humidity = weather.background_humidity;
#ifdef RANDOM_WEATHER_VARIATION
    float pick = clouds_day_hash(night_idx, 0.291);
    CloudProfile sky = profile_clear;
    if (pick < 0.24) {
        return profile_clear;
    } else if (pick < 0.44) {
        return profile_upper_only;
    } else if (pick < 0.66) {
        sky = blend_profiles(profile_clear, profile_cumulus, 0.45 + 0.35 * humidity);
    } else if (pick < 0.86) {
        sky = blend_profiles(profile_stratocumulus, profile_undulatus, 0.45);
    } else {
        sky = blend_profiles(profile_stratocumulus, profile_overcast, 0.55 * humidity);
    }
#else
    CloudProfile sky = blend_profiles(
        profile_clear, profile_stratocumulus, smoothstep(0.32, 0.82, humidity) * 0.70
    );
#endif
    float front_wave = wave + front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
    float front = smoothstep(front_range.x, front_range.y, front_wave)
        * smoothstep(0.36, 0.70, humidity)
        * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
    return blend_profiles(sky, profile_broken_overcast, 0.45 * front);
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

    // Drive cloud weather strictly from rainStrength & thunderStrength (NEVER real-time wetness,
    // which keeps exponentially decaying via wetnessHalfLife even when Minecraft ticks are frozen!).
    CloudProfile wet = blend_profiles(
        profile_stratocumulus,
        profile_overcast,
        smoothstep(0.10, 0.70, rainStrength)
    );
    wet = blend_profiles(
        wet,
        profile_storm,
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
    // Unified HZD 3500 m base troposphere span so WEATHER_STATES maxHeight works 1:1
    float base_depth = profile.body.x * thick;
#ifdef CLOUDS_CUMULONIMBUS_ANVILS
    float anvil = clamp01(profile.towers.y);
#else
    float anvil = 0.0;
#endif
    float bank_elong = clamp01(profile.towers.z);
    float streets_a3 = clamp01(profile.custom.x);
    float undulatus_b2 = clamp01(profile.custom.y);
    // Rain and strong thunderstorms form continuous fronts without clear-sky spatial holes,
    // while rare isolated dry-afternoon Cb cells preserve surrounding mesoscale sky variety.
    float wet_lock = smoothstep(0.0, 0.35, max(rainStrength, clouds_thunder_strength()));
    float spatial_mix = clamp01(profile.spatial_mix * CLOUDS_SPATIAL_VARIETY)
        * (1.0 - wet_lock) * (1.0 - smoothstep(0.42, 0.85, anvil));

    // Storm ceiling expands smoothly to CLOUDS_ANVIL_HEIGHT while surrounding clouds stay in base_depth
    float storm_extra = max(CLOUDS_ANVIL_HEIGHT - 3500.0, profile.towers.x);
    float tower_height = storm_extra * anvil * thick;
    float max_depth = base_depth + tower_height;

    // Preserve exact v3 UCLA-LES extinction (0.115 base)
    float extinction = 0.115 * profile.body.y * CLOUDS_VOLUMETRIC_DENSITY;
    float detail_type = clamp01(profile.body.z);
    float erosion_str = clamp01(profile.body.w);
    float wind_shear = mix(0.05, 0.12, sqr(weather.wind)) * (1.0 + 0.35 * anvil);

    // HZD NDF & shaper preset parameters packed cleanly into organization.xy
    float cov_slider_bias = (CLOUDS_VOLUMETRIC_COVERAGE - 1.0) * 0.45;
    float cov_bias = clamp(profile.hzd_ndf.y + cov_slider_bias, -0.60, 0.60);
    if (CLOUDS_VOLUMETRIC_COVERAGE <= 0.01) {
        cov_bias = -0.60;
    }
    vec4 hzd_ndf_packed = vec4(
        clamp01(profile.hzd_ndf.x),
        clamp01(cov_bias / 1.2 + 0.5),
        clamp01(profile.hzd_ndf.z * 0.5 + 0.5),
        clamp01(profile.hzd_ndf.w)
    );
    vec4 hzd_shape_packed = vec4(
        clamp01(profile.hzd_shape.x),
        clamp01(profile.hzd_shape.y / 0.4),
        clamp01(profile.hzd_shape.z),
        clamp01(profile.hzd_shape.w)
    );

    float cirrus_uncinus = smoothstep(0.35, 0.85, weather.wind);
    float cirrostratus_veil = clamp01(profile.cirrus_veil);
    float bank_scale_01 = clamp01((profile.bank_scale - 1.0) / 1.2);

    float rays = dampen(clamp01(2.0 * weather.humidity))
        * linear_step(
            0.32, 0.68,
            (1.0 + 0.22 * sqr(stratus)) * dot(low_cov, vec2(0.65, 0.35)) + 0.20 * tower_strength
        );

    CloudsParameters params;
    // geometry: x=base_radius, y=base_depth (3500m), z=storm_extra_height, w=max_depth
    params.geometry = vec4(base_radius, base_depth, tower_height, max_depth);
    // low_shape: x=approx_cov_min, y=approx_cov_max, z=stratus, w=tower_strength
    params.low_shape = vec4(low_cov, stratus, tower_strength);
    // convection: x=tower_strength, y=anvil, z=spatial_zone_mix, w=wind_shear
    params.convection = vec4(tower_strength, anvil, spatial_mix, wind_shear);
    params.organization = vec4(
        pack_cloud_morph(hzd_ndf_packed),
        pack_cloud_morph(hzd_shape_packed),
        pack_cloud_morph(vec4(bank_elong, bank_scale_01, cirrus_uncinus, cirrostratus_veil)),
        pack_cloud_morph(vec4(profile.mid.x, profile.mid.y, streets_a3, undulatus_b2))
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
