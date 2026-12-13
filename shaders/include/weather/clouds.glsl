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
        mix(a.high, b.high, weight)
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

CloudProfile dry_cloud_profile(Weather weather, float mixing, float wave) {
    float humidity = weather.background_humidity;
    float warmth = weather_blend(warm_range, weather.temperature);
    float moisture = weather_blend(moist_range, humidity);
    float breeze = smoothstep(0.42, 0.90, weather.wind);

    // Ice can arrive ahead of the low deck, and can linger above gaps in it.
    // Its moisture cycle is independent of the surface humidity cycle.
#ifdef RANDOM_WEATHER_VARIATION
    float upper = noise_1d(world_age * upper_moisture_speed + 31.43);
#else
    float upper = humidity;
#endif
    float ice_cover = smoothstep(0.12, 0.78, 0.72 * upper + 0.28 * wave);
    CloudProfile ice = blend_profiles(
        profile_cirrus, profile_cirrocumulus,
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

CloudProfile get_cloud_profile(Weather weather, float mixing) {
    float wave = clouds_synoptic_front(weather, world_age);
    CloudProfile dry = dry_cloud_profile(weather, mixing, wave);
    float clearing = weather_blend(clearing_range, wetness);
    dry = blend_profiles(dry, profile_clearing, clearing);

    // The first showers break through a patchy deck. Persistent rain
    // favours nimbostratus. A thunder signal can grow cores within it.
    float steady = smoothstep(0.25, 0.95, 0.56 * rainStrength + 0.28 * wetness + 0.16 * wave);
    CloudProfile storm = blend_profiles(profile_showers, profile_rain, steady);
    storm = blend_profiles(
        storm, profile_thunder, weather_blend(thunder_range, clouds_thunder_strength())
    );

    // Iris smooths the two precipitation weights independently at biome
    // boundaries. Use the remainder for regions without local precipitation.
    float snow = clamp01(biome_may_snow);
    float rain = clamp01(biome_may_rain);
    CloudProfile local = blend_profiles(storm, profile_snow, snow / max(rain + snow, eps));
    local = blend_profiles(profile_arid, local, clamp01(rain + snow));
    return blend_profiles(dry, local, smoothstep(0.0, 1.0, rainStrength));
}

float clouds_noctilucent_amount() {
    float intensity = hash1(fract(float(worldDay) * golden_ratio));
    float level = max0(intensity - CLOUDS_NOCTILUCENT_RARITY)
        / max(1.0 - CLOUDS_NOCTILUCENT_RARITY, eps);
    return dampen(level) * CLOUDS_NOCTILUCENT_INTENSITY;
}

CloudsParameters get_clouds_parameters(Weather weather) {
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
    float wind_shear = (0.14 + 0.12 * anvil) * sqr(weather.wind);

    // A single conservative bound for camera, sky map and shadow marches.
    float tower_height = CLOUDS_ANVIL_HEIGHT * convective;
    float peak_base = base_depth * mix(1.85 + 0.95 * development, 1.08, stratus);
    float max_depth = peak_base * 1.06 + tower_height * (1.06 + 0.08 * anvil)
        + 2.0 * clouds_base_relief;

    params.geometry = vec4(base_radius, base_depth, tower_height, max_depth);
    params.low_shape = vec4(low_cov, stratus, development);
    params.convection = vec4(convective, anvil, profile.body.z, wind_shear);
    float streets = smoothstep(0.28, 0.82, weather.wind) * development;
    float open_cells = max(mixing, wetness) * (1.0 - rainStrength) * (1.0 - stratus);
    params.organization = vec4(threshold, threshold + tower_threshold_width, streets, open_cells);

    float extinction = mix(0.072, 0.044, stratus) * profile.body.y
        * CLOUDS_VOLUMETRIC_DENSITY;
    float scattering = extinction * mix(1.0, 0.965, rainStrength);
    float wind_torn = linear_step(0.62, 0.90, weather.wind) * (1.0 - stratus);
    float detail = profile.body.w * CLOUDS_VOLUMETRIC_DETAIL_STRENGTH;
    float macro_detail = mix(0.36 * (1.0 + 0.35 * wind_torn), 0.18, sqr(stratus));
    float micro_detail = mix(0.36 * (1.0 + 0.40 * wind_torn), 0.22, stratus);
    params.optics = vec4(extinction, scattering, macro_detail * detail, micro_detail * detail);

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
    float dry_haze = mix(1.0, 0.70, smoothstep(0.30, 0.95, overcast));
#else
    float dry_haze = mix(1.0, 0.16, smoothstep(0.15, 0.90, overcast));
#endif
    float rain_atten = 1.0 - 0.94 * smoothstep(0.0, 0.85, rainStrength);
    return dry_haze * rain_atten;
}

float get_overcast_cloud_light_scale(float overcast) {
    // Cloud tops remain bathed in near-full clear-sky sunlight even during rain;
    // storm undersides darken naturally from volumetric optical depth.
    return mix(1.0, 0.94, smoothstep(0.25, 0.95, overcast))
        * mix(1.0, 0.86, smoothstep(0.0, 0.90, rainStrength));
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
