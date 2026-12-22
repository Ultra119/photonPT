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

CloudProfile blend_profiles(CloudProfile a, CloudProfile b, float weight) {
    return CloudProfile(
        mix(a.low, b.low, weight),
        mix(a.body, b.body, weight),
        mix(a.towers, b.towers, weight),
        mix(a.high, b.high, weight),
        mix(a.form, b.form, weight),
        mix(a.pattern, b.pattern, weight),
        mix(a.special, b.special, weight),
        mix(a.layers, b.layers, weight),
        mix(a.extra, b.extra, weight)
    );
}

float clouds_synoptic_front(Weather weather, float age) {
#ifdef RANDOM_WEATHER_VARIATION
    const float speed = 0.19 * golden_ratio * rcp(600.0);
    float wave = noise_1d(age * speed + 19.37);
    float secondary = noise_1d(age * speed * 2.13 + 71.11);
    return 0.72 * wave + 0.28 * secondary;
#else
    return clamp01(0.45 + 0.35 * (weather.temperature - 0.5)
                   + 0.35 * (weather.background_humidity - 0.5));
#endif
}

float clouds_thunder_strength() {
#ifdef IS_IRIS
    return clamp01(thunderStrength);
#else
    return 0.0;
#endif
}

float weather_blend(vec2 edges, float value) {
    return smoothstep(edges.x, edges.y, value);
}

float clouds_day_hash(int idx, float salt) {
    return hash1(fract(float(idx) * golden_ratio + salt));
}

// Smooth diurnal day <-> night weight with C1-continuous integer indices:
// night_w = 0 at midday [0.14..0.46], rises smoothly across dusk [0.46..0.64],
// holds 1.0 all night [0.64..0.92] (NO midnight crossfade!), and eases across
// dawn [0.92..1.0] -> [0.0..0.14]. day_idx switches only at midnight (day_w=0)
// and night_idx switches only at noon (night_w=0), so 23999->0 has zero jump.
float clouds_diurnal_state(out int day_idx, out int night_idx) {
    float day_t = fract(float(worldTime) * rcp(24000.0));
    float dusk = smoothstep(0.46, 0.64, day_t);
    float dawn = 1.0 - smoothstep(0.0, 0.22, fract(day_t - 0.92));
    float night_w = (day_t >= 0.46 && day_t < 0.92) ? dusk : dawn;
    day_idx = (day_t >= 0.75) ? (worldDay + 1) : worldDay;
    night_idx = (day_t < 0.25) ? (worldDay - 1) : worldDay;
    return clamp01(night_w);
}

CloudProfile dry_cloud_profile(
    Weather weather, float mixing, float wave, int day_idx, float upper
) {
    float humidity = weather.background_humidity;
    float warmth = weather_blend(warm_range, weather.temperature);
    float moisture = weather_blend(moist_range, humidity);
    float breeze = smoothstep(0.42, 0.90, weather.wind);

    // Ice can arrive ahead of the low deck, and can linger above gaps in it.
    // Its moisture cycle is independent of the surface humidity cycle.
    float ice_cover = smoothstep(0.12, 0.78, 0.72 * upper + 0.28 * wave);
#ifdef RANDOM_WEATHER_VARIATION
    float ice_pick = clouds_day_hash(day_idx, 0.173);
    CloudProfile base_cirrus = blend_profiles(
        profile_cirrus, profile_cirrus_uncinus,
        smoothstep(0.32, 0.74, ice_pick + 0.22 * breeze)
    );
    base_cirrus = blend_profiles(
        base_cirrus, profile_cirrostratus,
        smoothstep(0.66, 0.92, ice_pick) * smoothstep(0.30, 0.75, upper)
    );
#else
    CloudProfile base_cirrus = profile_cirrus;
#endif
    CloudProfile ice = blend_profiles(
        base_cirrus, profile_cirrocumulus,
        smoothstep(0.34, 0.84, 0.62 * breeze + 0.38 * mixing)
    );
    CloudProfile sky = blend_profiles(profile_clear, ice, ice_cover);

    // A shallow inversion favours flat fair-weather puffs. Mixing lifts
    // the cap, while cool, calm and moist air closes the gaps in the deck.
    float stable = (1.0 - warmth) * (1.0 - 0.65 * breeze);
    float growth = humidity + 0.10 * (mixing - 0.5) + 0.08 * (warmth - 0.5);
    float puffs = weather_blend(fair_cloud_range, growth);
    sky = blend_profiles(sky, profile_humilis, puffs);
    sky = blend_profiles(sky, profile_cumulus, weather_blend(inversion_range, growth));
    float deck = weather_blend(broken_deck_range, humidity + 0.12 * stable);
    sky = blend_profiles(sky, profile_stratocumulus, deck);
    float sheet = weather_blend(overcast_range, humidity + 0.16 * stable);
    sky = blend_profiles(sky, profile_stratus, sheet * (0.35 + 0.65 * stable));
    sky.high.xy = mix(sky.high.xy, ice.high.xy * ice_cover, 0.76 * (1.0 - sky.low.z));
    sky.layers.zw = mix(sky.layers.zw, ice.layers.zw * ice_cover, 0.76 * (1.0 - sky.low.z));

#ifdef RANDOM_WEATHER_VARIATION
    // Daily daytime meteorological character (~95% everyday regimes, ~5% rare).
    float regime = clouds_day_hash(day_idx, 0.419);
    float rare_roll = clouds_day_hash(day_idx, 0.827);
    if (rare_roll > 0.95) {
        // Ultra-rare (~5%) dramatic dry-day phenomena:
        // Lenticularis (cool/windy), Asperitas (moist/overcast), or Isolated Cb (warm).
        float rare_pick = clouds_day_hash(day_idx, 0.613);
        CloudProfile rare_p = (rare_pick < 0.34)
            ? profile_lenticularis
            : ((rare_pick < 0.67) ? profile_asperitas : profile_isolated_cb);
        sky = blend_profiles(sky, rare_p, 0.88);
    } else if (regime < 0.16) {
        // Classic synoptic baseline (preserves Photon's everyday fair/overcast mix)
    } else if (regime < 0.31) {
        sky = blend_profiles(sky, profile_cloud_streets, 0.58 + 0.32 * breeze);
    } else if (regime < 0.43) {
        sky = blend_profiles(sky, profile_fractocumulus, 0.50 + 0.35 * breeze);
    } else if (regime < 0.58) {
        sky = blend_profiles(sky, profile_undulatus, 0.64 + 0.24 * moisture);
    } else if (regime < 0.71) {
        sky = blend_profiles(sky, profile_altocumulus, 0.76);
    } else if (regime < 0.82) {
        sky = blend_profiles(sky, profile_altostratus, 0.72 + 0.18 * upper);
    } else if (regime < 0.92) {
        sky = blend_profiles(sky, profile_castellanus, 0.62 + 0.26 * warmth);
    } else {
        // High-ice dominant day with sparse lower fair-weather puffs
        sky = blend_profiles(sky, base_cirrus, 0.72);
    }
#endif

    // Only warm, moist fronts can mature into deep convection.
    wave += front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
    float front = weather_blend(front_range, wave) * warmth * moisture
        * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
    CloudProfile storms = blend_profiles(
        profile_congestus, profile_cumulonimbus, weather_blend(storm_range, wave)
    );
    sky = blend_profiles(sky, storms, front);
    return sky;
}

// Dedicated nocturnal weather (dusk -> dawn): radiative cooling suppresses
// daytime thermal puffs in favour of starry high-ice skies, calm stratified
// decks, moonlit altocumulus/altostratus, and occasional synoptic fronts.
CloudProfile night_cloud_profile(
    Weather weather, float mixing, float wave, int night_idx, float upper
) {
    float humidity = weather.background_humidity;
    float breeze = smoothstep(0.42, 0.90, weather.wind);
    float ice_cover = smoothstep(0.10, 0.76, 0.70 * upper + 0.30 * wave);

#ifdef RANDOM_WEATHER_VARIATION
    float n_regime = clouds_day_hash(night_idx, 0.291);
    float n_rare = clouds_day_hash(night_idx, 0.917);
    CloudProfile sky = profile_clear;
    if (n_rare > 0.95) {
        // Rare dramatic nocturnal wave underside
        sky = blend_profiles(profile_stratocumulus, profile_asperitas, 0.78);
    } else if (n_regime < 0.32) {
        // Crisp starry night with thin high cirrus/uncinus & noctilucent visibility
        CloudProfile hi = blend_profiles(profile_cirrus, profile_cirrus_uncinus, breeze);
        sky = blend_profiles(profile_clear, hi, 0.45 + 0.45 * ice_cover);
    } else if (n_regime < 0.54) {
        // Moonlit mid-level altocumulus / cirrocumulus over clear lower air
        CloudProfile ac = profile_altocumulus;
        ac.low.xy *= 0.35;
        sky = blend_profiles(ac, profile_cirrocumulus, 0.30 * breeze);
    } else if (n_regime < 0.74) {
        // Calm nocturnal stratocumulus / undulatus roll deck
        sky = blend_profiles(
            profile_stratocumulus, profile_undulatus,
            0.35 + 0.50 * breeze
        );
        sky.low.xy *= mix(0.68, 1.0, humidity);
    } else if (n_regime < 0.88) {
        // Ethereal moonlit cirrostratus / altostratus veil
        CloudProfile veil = blend_profiles(profile_cirrostratus, profile_altostratus, 0.42 * humidity);
        veil.low.xy *= 0.35;
        sky = veil;
    } else {
        // Quiet nocturnal stratus blanket modulated by air-mass humidity
        sky = blend_profiles(profile_stratocumulus, profile_stratus, smoothstep(0.30, 0.78, humidity));
    }
#else
    CloudProfile sky = blend_profiles(
        profile_clear, profile_stratocumulus,
        smoothstep(0.32, 0.82, humidity) * 0.75
    );
#endif

    // Active synoptic fronts still roll through at night
    wave += front_frequency_shift * (CLOUDS_FRONT_FREQUENCY - 1.0);
    float front = weather_blend(front_range, wave)
        * weather_blend(moist_range, humidity)
        * smoothstep(0.0, 0.25, CLOUDS_FRONT_FREQUENCY);
    sky = blend_profiles(sky, profile_cumulonimbus, 0.65 * front);
    return sky;
}

CloudProfile get_cloud_profile(Weather weather, float mixing) {
    float wave = clouds_synoptic_front(weather, world_age);
#ifdef RANDOM_WEATHER_VARIATION
    float upper = noise_1d(world_age * upper_moisture_speed + 31.43);
#else
    float upper = weather.background_humidity;
#endif
    int day_idx, night_idx;
    float night_w = clouds_diurnal_state(day_idx, night_idx);

    CloudProfile dry_day = dry_cloud_profile(weather, mixing, wave, day_idx, upper);
    CloudProfile dry_night = night_cloud_profile(weather, mixing, wave, night_idx, upper);
    CloudProfile dry = blend_profiles(dry_day, dry_night, night_w);

    float clearing = weather_blend(clearing_range, wetness);
    CloudProfile post_day = profile_clearing;
    CloudProfile post_night = profile_clearing;
#ifdef RANDOM_WEATHER_VARIATION
    // Ultra-rare (~5%) post-storm mammatus on the trailing clearing deck
    if (clouds_day_hash(day_idx, 0.743) > 0.95) {
        post_day = blend_profiles(post_day, profile_mammatus, 0.75);
    }
    if (clouds_day_hash(night_idx, 0.743) > 0.95) {
        post_night = blend_profiles(post_night, profile_mammatus, 0.75);
    }
#endif
    dry = blend_profiles(dry, blend_profiles(post_day, post_night, night_w), clearing);

    // The first showers break through a patchy deck. Persistent rain favours
    // nimbostratus or rain shafts/virga. Thunder picks a coherent storm archetype.
    float steady = smoothstep(0.25, 0.95, 0.56 * rainStrength + 0.28 * wetness + 0.16 * wave);
#ifdef RANDOM_WEATHER_VARIATION
    CloudProfile rain_day = (clouds_day_hash(day_idx, 0.531) < 0.60)
        ? profile_rain : profile_rain_shafts;
    CloudProfile rain_night = (clouds_day_hash(night_idx, 0.531) < 0.60)
        ? profile_rain : profile_rain_shafts;
    CloudProfile rain_core = blend_profiles(rain_day, rain_night, night_w);

    float td = clouds_day_hash(day_idx, 0.689);
    float tn = clouds_day_hash(night_idx, 0.689);
    CloudProfile thunder_day = (td < 0.45)
        ? profile_thunder
        : ((td < 0.90) ? profile_squall_arcus
            : ((td < 0.95) ? profile_supercell : profile_mammatus));
    CloudProfile thunder_night = (tn < 0.45)
        ? profile_thunder
        : ((tn < 0.90) ? profile_squall_arcus
            : ((tn < 0.95) ? profile_supercell : profile_mammatus));
    CloudProfile thunder_core = blend_profiles(thunder_day, thunder_night, night_w);
#else
    CloudProfile rain_core = profile_rain;
    CloudProfile thunder_core = profile_thunder;
#endif
    CloudProfile storm = blend_profiles(profile_showers, rain_core, steady);
    storm = blend_profiles(
        storm, thunder_core, weather_blend(thunder_range, clouds_thunder_strength())
    );

    // The world rain and thunder clocks apply everywhere. Regional changes
    // to this deck are evaluated per column in the coverage and base fields.
    return blend_profiles(dry, storm, smoothstep(0.0, 1.0, rainStrength));
}

float clouds_noctilucent_amount() {
    float intensity = hash1(fract(float(worldDay) * golden_ratio));
    float level = max0(intensity - CLOUDS_NOCTILUCENT_RARITY)
        / max(1.0 - CLOUDS_NOCTILUCENT_RARITY, eps);
    return dampen(level) * CLOUDS_NOCTILUCENT_INTENSITY;
}

CloudsParameters get_clouds_parameters() {
    Weather weather = get_cloud_weather();
    CloudsParameters params;
#ifdef RANDOM_WEATHER_VARIATION
    float mixing = noise_1d(world_age * mixing_speed + 113.17);
#else
    float mixing = 0.5;
#endif
    CloudProfile profile = get_cloud_profile(weather, mixing);
    vec2 low_cov = clamp01(profile.low.xy * CLOUDS_VOLUMETRIC_COVERAGE);
    float stratus = profile.low.z;
    float development = profile.low.w;
    float base_radius = planet_radius + clouds_base_altitude(weather, rainStrength);
    float base_depth = clouds_volumetric_thickness * profile.body.x;

    float convective = profile.towers.x;
    float anvil = profile.towers.y;
    float threshold = profile.towers.z;
    // Gentle vertical wind shear so cumulus rise calmly upward rather than
    // collapsing into diagonal sheared ridges.
    float wind_shear = (0.09 + 0.11 * anvil) * mix(0.25, 1.0, sqr(weather.wind));

    // A single conservative bound for camera, sky map and shadow marches.
    float tower_height = CLOUDS_ANVIL_HEIGHT * convective;
    float peak_base = base_depth * mix(1.85 + 0.95 * development, 1.08, stratus);
    float max_depth = peak_base * 1.06 + tower_height * (1.06 + 0.08 * anvil)
        + 2.0 * clouds_base_relief;

    params.geometry = vec4(base_radius, base_depth, tower_height, max_depth);
    params.low_shape = vec4(low_cov, stratus, development);
    params.convection = vec4(convective, anvil, profile.body.z, wind_shear);
    float streets = clamp01(
        max(
            0.35 * smoothstep(0.58, 0.94, weather.wind) * development,
            profile.pattern.z * (0.45 + 0.55 * development)
        )
    );
    float open_cells = max(mixing, wetness) * (1.0 - rainStrength) * (1.0 - stratus);
    params.organization = vec4(
        threshold,
        pack_cloud_morph(profile.special),
        pack_cloud_morph(vec4(streets, open_cells, profile.layers.zw)),
        pack_cloud_morph(vec4(profile.layers.xy, profile.extra))
    );

    // Physical extinction (~0.054-0.058 m^-1 for daytime cumulus cores,
    // ~0.056-0.068 m^-1 for thick nimbostratus/storm decks) paired with fine
    // adaptive initial steps (12-18 m) gives crisp optical surfaces and realistic
    // multi-scattered whiteness (tau ~ 35-70 in cumulus, tau ~ 80-120 in rain).
    float extinction = mix(0.055, 0.050, stratus) * profile.body.y
        * CLOUDS_VOLUMETRIC_DENSITY;
    float wind_torn = linear_step(0.62, 0.90, weather.wind) * (1.0 - stratus);
    float detail = profile.body.w * CLOUDS_VOLUMETRIC_DETAIL_STRENGTH;
    // Surface smoothness in profile.form.z now drives the smooth-vs-crisp detail
    // balance universally across all weather types instead of tying it to stratus.
    // Keep a fine erosion band even in the low-detail rain profiles.
    float micro_detail = 0.44 * (1.0 + 0.22 * wind_torn)
        * max(detail, 0.62 * stratus * CLOUDS_VOLUMETRIC_DETAIL_STRENGTH);
    params.optics = vec4(
        extinction,
        pack_cloud_morph(profile.form),
        pack_cloud_morph(profile.pattern),
        micro_detail
    );

    float rays = dampen(clamp01(2.0 * weather.humidity))
        * linear_step(
            0.38, 0.68,
            (1.0 + 0.22 * sqr(stratus)) * dot(low_cov, vec2(0.66, 0.34))
                + 0.20 * convective
        );
    params.high_and_rays = vec4(
        profile.high.x * CLOUDS_CIRRUS_COVERAGE,
        profile.high.y * CLOUDS_CIRROCUMULUS_COVERAGE,
        profile.high.z * clouds_noctilucent_amount(),
        rays
    );
    return params;
}

// Macro sky overcast factor in [0, 1] driven by dynamic cloud deck coverage
// and rainStrength.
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
    // Real volumetric cloud optical depth in colortex8 attenuates direct
    // sunlight down to the horizon, preserving clear sunlit breaks in storms.
    return 1.0;
#else
    float dry_haze = mix(1.0, 0.16, smoothstep(0.15, 0.90, overcast));
    float rain_atten = 1.0 - 0.94 * smoothstep(0.0, 0.85, rainStrength);
    return dry_haze * rain_atten;
#endif
}

float get_overcast_cloud_light_scale(float overcast) {
    // Cloud tops receive full upper-atmosphere sunlight; cloud undersides
    // darken physically through volumetric optical depth.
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
