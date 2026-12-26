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
        mix(a.spatial_mix, b.spatial_mix, w),
        mix(a.high_style, b.high_style, w),
        mix(a.morph, b.morph, w),
        mix(a.fractus_boost, b.fractus_boost, w)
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

// Baseline humidity-driven sky (also used when RANDOM_WEATHER_VARIATION is off)
CloudProfile dry_humidity_baseline(Weather weather) {
    float humidity = weather.background_humidity;
    float warmth = smoothstep(0.20, 0.65, weather.temperature);
    float stable = (1.0 - warmth) * (1.0 - 0.55 * weather.wind);

    CloudProfile sky = profile_clear;
    sky = blend_profiles(sky, profile_cumulus, smoothstep(fair_cloud_range.x, fair_cloud_range.y, humidity + 0.06 * warmth));
    sky = blend_profiles(sky, profile_stratocumulus, smoothstep(stratocu_range.x, stratocu_range.y, humidity + 0.12 * stable));
    sky = blend_profiles(sky, profile_overcast, smoothstep(overcast_range.x, overcast_range.y, humidity + 0.14 * stable));
    return sky;
}

#ifdef CLOUDS_DEBUG_DAY_ANCHORS
// Deterministic benchmark anchors (worldDay 10..30, enabled by offline eval/bench tools):
//   10 = cumulus, 11 = clear, 12 = scattered, 13 = towering, 14 = stratocumulus,
//   15 = overcast, 16 = storm, 17 = A3 streets, 18 = B2/B3 undulatus,
//   19 = upper_only, 20 = multizone,
//   21 = cirrostratus (22-deg halo), 22 = altocumulus (B4), 23 = altostratus,
//   24 = fractocumulus, 25 = stratus (C3), 26 = asperitas, 27 = isolated_cb (D1/C4),
//   28 = cumulonimbus massive (D2), 29 = showers (E4), 30 = supercell (D5)
CloudProfile clouds_debug_anchor_profile(int idx) {
    CloudProfile anchor = profile_cumulus;
    if (idx == 11) anchor = profile_clear;
    else if (idx == 12) anchor = profile_scattered;
    else if (idx == 13) anchor = profile_towering;
    else if (idx == 14) anchor = profile_stratocumulus;
    else if (idx == 15) anchor = profile_overcast;
    else if (idx == 16) anchor = profile_storm;
    else if (idx == 17) anchor = profile_streets;
    else if (idx == 18) anchor = profile_undulatus;
    else if (idx == 19) anchor = profile_upper_only;
    else if (idx == 20) return profile_multizone;
    else if (idx == 21) anchor = profile_cirrostratus;
    else if (idx == 22) anchor = profile_altocumulus;
    else if (idx == 23) anchor = profile_altostratus;
    else if (idx == 24) anchor = profile_fractocumulus;
    else if (idx == 25) anchor = profile_stratus;
    else if (idx == 26) anchor = profile_asperitas;
    else if (idx == 27) anchor = profile_isolated_cb;
    else if (idx == 28) anchor = profile_cumulonimbus;
    else if (idx == 29) anchor = profile_showers;
    else if (idx == 30) anchor = profile_supercell;
    anchor.spatial_mix = 0.0;
    return anchor;
}

float clouds_diurnal_state_legacy(out int day_idx, out int night_idx) {
    float day_t = fract(float(worldTime) * rcp(24000.0));
    float dusk = smoothstep(0.46, 0.64, day_t);
    float dawn = 1.0 - smoothstep(0.0, 0.22, fract(day_t - 0.92));
    float night_w = (day_t >= 0.46 && day_t < 0.92) ? dusk : dawn;
    day_idx = (day_t >= 0.75) ? (worldDay + 1) : worldDay;
    night_idx = (day_t < 0.25) ? (worldDay - 1) : worldDay;
    return clamp01(night_w);
}
#endif

// Phase 1: Morning (~05:30 - 10:00) — stable boundary layer, crisp fair-weather & morning decks
CloudProfile dry_morning_profile(Weather weather, int morn_idx) {
    CloudProfile sky = dry_humidity_baseline(weather);
#ifdef RANDOM_WEATHER_VARIATION
    float pick = clouds_day_hash(morn_idx, 0.137);
    if (pick < 0.14) {
        return profile_clear;
    } else if (pick < 0.25) {
        return profile_upper_only;
    } else if (pick < 0.39) {
        return profile_altocumulus;
    } else if (pick < 0.46) {
        return profile_cirrostratus;
    } else if (pick < 0.52) {
        return profile_altostratus;
    } else if (pick < 0.72) {
        sky = blend_profiles(sky, profile_cumulus, 0.84);
    } else if (pick < 0.88) {
        sky = blend_profiles(sky, profile_stratocumulus, 0.86);
    } else {
        sky = blend_profiles(sky, profile_stratus, 0.90);
    }
#endif
    return sky;
}

// Phase 2: Midday / Afternoon (~10:00 - 16:00) — active thermal convection & full daytime catalog
CloudProfile dry_afternoon_profile(Weather weather, float wave, int day_idx) {
    float humidity = weather.background_humidity;
    float warmth = smoothstep(0.20, 0.65, weather.temperature);
    CloudProfile sky = dry_humidity_baseline(weather);

#ifdef RANDOM_WEATHER_VARIATION
    float pick = clouds_day_hash(day_idx, 0.419);
    if (pick < 0.07) {
        return profile_clear;
    } else if (pick < 0.13) {
        return profile_upper_only;
    } else if (pick < 0.19) {
        return profile_altocumulus;
    } else if (pick < 0.39) {
        sky = blend_profiles(sky, profile_cumulus, 0.88);
    } else if (pick < 0.51) {
        sky = blend_profiles(sky, profile_scattered, 0.88);
    } else if (pick < 0.63) {
        sky = blend_profiles(sky, profile_towering, 0.88);
    } else if (pick < 0.72) {
        sky = blend_profiles(sky, profile_streets, 0.88);
    } else if (pick < 0.80) {
        sky = blend_profiles(sky, profile_stratocumulus, 0.88);
    } else if (pick < 0.86) {
        sky = blend_profiles(sky, profile_fractocumulus, 0.88);
    } else if (pick < 0.91) {
        sky = blend_profiles(sky, profile_undulatus, 0.88);
    } else if (pick < 0.94) {
        sky = blend_profiles(sky, profile_broken_overcast, 0.88);
    } else if (pick < 0.962) {
        return profile_isolated_cb;
    } else if (pick < 0.980) {
        return profile_cumulonimbus;
    } else if (pick < 0.990) {
        sky = blend_profiles(sky, profile_asperitas, 0.92);
    } else {
        sky = blend_profiles(sky, profile_stratus, 0.90);
    }
#endif

    // Active synoptic fronts build convective cumulus congestus, and strong warm-humid
    // fronts spawn rare isolated distant Cb incus cells.
    float front_wave = wave + front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
    float front = smoothstep(front_range.x, front_range.y, front_wave)
        * warmth * smoothstep(0.35, 0.68, humidity)
        * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
    sky = blend_profiles(sky, profile_towering, 0.50 * front);
    float cb_front = smoothstep(0.48, 0.96, front);
    sky.towers.y = max(sky.towers.y, 0.52 * cb_front);
    sky.towers.x = max(sky.towers.x, 1800.0 * cb_front);
    return sky;
}

// Phase 3: Evening / Golden Hour (~16:00 - 20:00) — glowing high/mid layers, wave rolls & dramatic sunset skies
CloudProfile dry_evening_profile(Weather weather, int eve_idx) {
    CloudProfile sky = dry_humidity_baseline(weather);
#ifdef RANDOM_WEATHER_VARIATION
    float pick = clouds_day_hash(eve_idx, 0.683);
    if (pick < 0.11) {
        return profile_upper_only;
    } else if (pick < 0.20) {
        return profile_cirrostratus;
    } else if (pick < 0.35) {
        return profile_altocumulus;
    } else if (pick < 0.42) {
        return profile_altostratus;
    } else if (pick < 0.58) {
        sky = blend_profiles(sky, profile_stratocumulus, 0.88);
    } else if (pick < 0.72) {
        sky = blend_profiles(sky, profile_undulatus, 0.88);
    } else if (pick < 0.85) {
        sky = blend_profiles(sky, profile_cumulus, 0.86);
    } else if (pick < 0.90) {
        sky = blend_profiles(sky, profile_broken_overcast, 0.86);
    } else if (pick < 0.945) {
        return profile_isolated_cb;
    } else if (pick < 0.975) {
        return profile_cumulonimbus;
    } else {
        sky = blend_profiles(sky, profile_asperitas, 0.92);
    }
#endif
    return sky;
}

// Phase 4: Night (~20:00 - 05:30) — crisp starry/noctilucent skies & gentle nocturnal decks
CloudProfile dry_night_profile(Weather weather, float wave, int night_idx) {
    float humidity = weather.background_humidity;
#ifdef RANDOM_WEATHER_VARIATION
    float pick = clouds_day_hash(night_idx, 0.291);
    CloudProfile sky = profile_clear;
    if (pick < 0.30) {
        return profile_clear;
    } else if (pick < 0.52) {
        return profile_upper_only;
    } else if (pick < 0.64) {
        return profile_altocumulus;
    } else if (pick < 0.76) {
        sky = blend_profiles(profile_clear, profile_cumulus, 0.45 + 0.35 * humidity);
    } else if (pick < 0.86) {
        sky = blend_profiles(profile_stratocumulus, profile_undulatus, 0.45);
    } else if (pick < 0.92) {
        sky = profile_undulatus;
    } else if (pick < 0.97) {
        sky = blend_profiles(profile_stratocumulus, profile_stratus, 0.60);
    } else {
        sky = blend_profiles(profile_stratocumulus, profile_broken_overcast, 0.55 * humidity);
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

// Smooth C1 4-phase diurnal weather cycle (Morning -> Afternoon -> Evening -> Night).
// Every phase index flips strictly while its weight is 0.0 -> zero pops across worldDay rollover!
CloudProfile get_dry_diurnal_profile(Weather weather, float wave) {
    float t = fract(float(worldTime) * rcp(24000.0));
    int night_idx = (t < 0.30) ? (worldDay - 1) : worldDay;
    int morn_idx = (t >= 0.60) ? (worldDay + 1) : worldDay;
    int day_idx = worldDay;

    if (t >= 0.90 || t < 0.04) {
        float a = smoothstep(0.0, 0.14, fract(t - 0.90));
        return blend_profiles(
            dry_night_profile(weather, wave, night_idx),
            dry_morning_profile(weather, morn_idx),
            a
        );
    }
    if (t < 0.14) {
        return dry_morning_profile(weather, morn_idx);
    }
    if (t < 0.26) {
        float a = smoothstep(0.14, 0.26, t);
        return blend_profiles(
            dry_morning_profile(weather, morn_idx),
            dry_afternoon_profile(weather, wave, day_idx),
            a
        );
    }
    if (t < 0.38) {
        return dry_afternoon_profile(weather, wave, day_idx);
    }
    if (t < 0.50) {
        float a = smoothstep(0.38, 0.50, t);
        return blend_profiles(
            dry_afternoon_profile(weather, wave, day_idx),
            dry_evening_profile(weather, day_idx),
            a
        );
    }
    if (t < 0.56) {
        return dry_evening_profile(weather, day_idx);
    }
    if (t < 0.68) {
        float a = smoothstep(0.56, 0.68, t);
        return blend_profiles(
            dry_evening_profile(weather, day_idx),
            dry_night_profile(weather, wave, night_idx),
            a
        );
    }
    return dry_night_profile(weather, wave, night_idx);
}

CloudProfile get_cloud_profile(Weather weather) {
    float wave = clouds_synoptic_front(weather, world_age);

#ifdef CLOUDS_DEBUG_DAY_ANCHORS
    // Preserve exact Day 10..20 legacy benchmark parity; return pure all-day anchors for Day 21..30
    int legacy_day, legacy_night;
    float legacy_night_w = clouds_diurnal_state_legacy(legacy_day, legacy_night);
    if (worldDay >= 21 && worldDay <= 30) {
        return clouds_debug_anchor_profile(worldDay);
    }
    if (legacy_day >= 10 && legacy_day <= 20) {
        CloudProfile dry_a = clouds_debug_anchor_profile(legacy_day);
        CloudProfile dry_n = dry_night_profile(weather, wave, legacy_night);
        CloudProfile dry = blend_profiles(dry_a, dry_n, legacy_night_w);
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
#endif

    CloudProfile dry = get_dry_diurnal_profile(weather, wave);

    // Drive cloud weather strictly from rainStrength & thunderStrength (NEVER real-time wetness,
    // which keeps exponentially decaying via wetnessHalfLife even when Minecraft ticks are frozen!).
    // Rain coherently picks between solid nimbostratus overcast (E1), broken convective showers
    // with sunlit breaks (E4), and low smooth stratus drizzle (C3).
    CloudProfile rain_target = profile_overcast;
    CloudProfile storm_target = profile_storm;
#ifdef RANDOM_WEATHER_VARIATION
    float rain_pick = clouds_day_hash(worldDay, 0.731);
    if (rain_pick < 0.58) {
        rain_target = profile_overcast;
    } else if (rain_pick < 0.86) {
        rain_target = profile_showers;
    } else {
        rain_target = profile_stratus;
    }

    float storm_pick = clouds_day_hash(worldDay, 0.863);
    if (storm_pick < 0.64) {
        storm_target = profile_storm;
    } else if (storm_pick < 0.82) {
        storm_target = profile_cumulonimbus;
    } else {
        storm_target = profile_supercell;
    }
#endif

    CloudProfile wet = blend_profiles(
        profile_stratocumulus,
        rain_target,
        smoothstep(0.10, 0.70, rainStrength)
    );
    wet = blend_profiles(
        wet,
        storm_target,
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
    float rain_open = clamp01(profile.high_style.y);
    float asperitas = clamp01(profile.morph.x);
    float cb_massive = clamp01(profile.morph.y);
    float supercell = clamp01(profile.morph.z);
    float fractus_boost = clamp01(profile.fractus_boost);

    // Rain and strong thunderstorms form continuous fronts without clear-sky spatial holes
    // (except broken convective showers which preserve dramatic sunlit breaks).
    float wet_lock = smoothstep(
        0.0, 0.35, max(rainStrength * (1.0 - 0.65 * rain_open), clouds_thunder_strength())
    );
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

    float profile_uncinus = clamp01(profile.high_style.x);
    float wind_uncinus = smoothstep(0.35, 0.85, weather.wind);
    float cirrus_uncinus = max(
        profile_uncinus,
        wind_uncinus * (1.0 - smoothstep(0.0, 0.05, profile_uncinus))
    );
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
    // optics: x=extinction, y=packed(detail_type, erosion_str, 0.0, rain_open),
    //         z=packed(asperitas, cb_massive, supercell, fractus_boost), w=detail_slider
    params.optics = vec4(
        extinction,
        pack_cloud_morph(vec4(detail_type, erosion_str, 0.0, rain_open)),
        pack_cloud_morph(vec4(asperitas, cb_massive, supercell, fractus_boost)),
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
    float rain_open = clouds_unpack_optics_detail(params).w;
    return clamp01(max(dry_overcast * 0.85, rainStrength * mix(1.0, 0.65, rain_open)));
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
