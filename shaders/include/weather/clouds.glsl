#if !defined INCLUDE_WEATHER_CLOUDS
#define INCLUDE_WEATHER_CLOUDS

#include "/include/sky/clouds/constants.glsl"
#include "/include/sky/clouds/parameters.glsl"
#include "/include/utility/color.glsl"
#include "/include/weather/core.glsl"

// Smooth slow synoptic wave driven by world_age so dramatic fronts and
// cumulonimbus anvils arrive naturally (~15-20% of dry weather) and then give
// way to calm fair-weather cumulus, layered decks, or clear skies.
float clouds_synoptic_front(Weather weather) {
#ifdef RANDOM_WEATHER_VARIATION
    const float front_speed = 0.19 * golden_ratio * rcp(600.0);
    float wave = noise_1d(world_age * front_speed + 19.37);
    float secondary = noise_1d(world_age * front_speed * 2.13 + 71.11);
    return clamp01(0.72 * wave + 0.28 * secondary);
#else
    return clamp01(0.45 + 0.35 * (weather.temperature - 0.5)
                   + 0.35 * (weather.humidity - 0.5));
#endif
}

float clouds_stratus_blend(Weather weather) {
    float cool = dampen(linear_step(0.48, 0.96, 1.0 - weather.temperature));
    float calm = dampen(1.0 - 0.85 * weather.wind);
    float rain_sheet = smoothstep(0.25, 0.85, rainStrength);
    return clamp01(max(cool * calm, 0.72 * rain_sheet));
}

vec2 clouds_low_coverage(Weather weather, float stratus_blend) {
    float temp_w = 1.0 - 0.16 * linear_step(0.62, 1.0, weather.temperature);
    float humid_w = 0.34 * weather.humidity + 0.56 * sqr(weather.humidity);
    float stratus_sheet = sqr(stratus_blend);
    vec2 local_var = vec2(-0.12, 0.95) * (0.10 + 0.10 * weather.wind);

    vec2 cov = clamp01(
        temp_w * humid_w + local_var + 0.34 * stratus_sheet
        + 0.22 * rainStrength
    );
    return cov * CLOUDS_VOLUMETRIC_COVERAGE;
}

float clouds_base_radius(Weather weather) {
    // Lifting condensation level lowers in humid/rainy air and rises in dry heat.
    float humidity = smoothstep(0.22, 0.96, weather.humidity);
    float level = mix(1.22, 0.78, humidity)
        + 0.08 * (weather.temperature - 0.5) - 0.12 * rainStrength;
    return planet_radius + CLOUDS_VOLUMETRIC_ALTITUDE * level;
}

float clouds_cirrus_amount(Weather weather) {
    float temp_w = 0.60
        - 0.38 * sqr(linear_step(0.50, 0.90, weather.temperature))
        + 0.38 * (1.0 - linear_step(0.0, 0.20, weather.temperature));
    float humid_w = 1.0 - 0.45 * linear_step(0.50, 0.78, weather.humidity);
    // Clear high-altitude planar cirrus out during rain/thunderstorms so deep
    // sky and volumetric storm anvils read cleanly without noisy upper bands.
    float dry_sky = 1.0 - smoothstep(0.15, 0.75, rainStrength);

    return clamp01(0.52 * temp_w * humid_w) * dry_sky * CLOUDS_CIRRUS_COVERAGE;
}

float clouds_cirrocumulus_amount(Weather weather) {
    float temp_w = 1.0 - 0.30 * linear_step(0.50, 1.0, weather.temperature);
    float humid_w = 0.50 + 0.50 * linear_step(0.40, 1.0, weather.humidity);
    float wind_w = pow1d5(weather.wind);
    float dry_sky = 1.0 - smoothstep(0.10, 0.65, rainStrength);

    return 0.78 * dampen(temp_w * humid_w * wind_w) * dry_sky
        * CLOUDS_CIRROCUMULUS_COVERAGE;
}

float clouds_noctilucent_amount() {
    float intensity = hash1(fract(float(worldDay) * golden_ratio));
    intensity = linear_step(CLOUDS_NOCTILUCENT_RARITY, 1.0, intensity);

    return dampen(intensity) * CLOUDS_NOCTILUCENT_INTENSITY;
}

CloudsParameters get_clouds_parameters(Weather weather) {
    CloudsParameters params;

    float front_wave = clouds_synoptic_front(weather);
    float stratus = clouds_stratus_blend(weather);
    vec2 low_cov = clouds_low_coverage(weather, stratus);
    float base_radius = clouds_base_radius(weather);
    float base_depth = clouds_volumetric_thickness
        * mix(0.72, 1.08, smoothstep(0.30, 0.72, low_cov.y));

    // Broken-sky convective freedom (high in fair/front skies, zero in solid stratus)
    float development = (1.0 - stratus)
        * (1.0 - smoothstep(0.54, 0.78, low_cov.x));

    // Dramatic convective fronts, towering cumulus congestus & cumulonimbus anvils:
    // - Dry weather smoothly cycles between calm fair-weather cumulus and
    //   towering convective fronts (~35% active at default frequency=1.0).
    // - Rain/storms spawn embedded thunderheads bursting up through the deck.
    float freq = CLOUDS_FRONT_FREQUENCY;
    float freq_shift = (freq - 1.0) * 0.28;
    float front_gate = smoothstep(
        0.38 - freq_shift, 0.78 - 0.45 * freq_shift,
        front_wave + 0.20 * wetness
    );
    float air_instability = smoothstep(0.22, 0.72, weather.temperature)
        * smoothstep(0.22, 0.58, weather.humidity);
    float open_deck = 1.0 - smoothstep(0.62, 0.92, dot(low_cov, vec2(0.6, 0.4)));
    float dry_convective = mix(0.20 * air_instability, 1.0, front_gate)
        * (0.45 + 0.55 * air_instability)
        * open_deck;
    float storm_convective = 0.85 * smoothstep(0.15, 0.85, rainStrength)
        * (0.55 + 0.45 * front_wave);
    float convective = clamp01(
        max(dry_convective, storm_convective) * smoothstep(0.0, 0.25, freq)
    );
    float anvil = clamp01(smoothstep(0.35, 0.82, convective));

    // Mesoscale front contrast: sweeps open blue corridors alongside dense ridges
    float front_contrast = development * mix(0.35, 0.90, front_gate);
    float wind_shear = (0.14 + 0.12 * anvil) * sqr(weather.wind);

    // Single unified tropospheric shell bounded to active cloud tops with
    // headroom so neither cumulus peaks nor anvil caps ever clip against the
    // outer spherical shell boundary.
    float tower_height = CLOUDS_ANVIL_HEIGHT * convective;
    float peak_base = base_depth * mix(1.85 + 0.95 * development, 1.08, stratus);
    float max_depth = peak_base * 1.06 + tower_height * (1.06 + 0.08 * anvil);

    params.geometry = vec4(base_radius, base_depth, tower_height, max_depth);
    params.low_shape = vec4(low_cov, stratus, development);
    params.convection = vec4(convective, anvil, front_contrast, wind_shear);
    params.mid_layer = vec4(0.0);

    // Optical & detail parameters:
    // Real cloud droplets are nearly conservative scatterers even in storms
    // (omega ~ 0.96-0.99); overly low albedo (<0.9) turns thick undersides
    // into pitch-black smoke under multi-scattering.
    float extinction = mix(0.072, 0.044, stratus) * CLOUDS_VOLUMETRIC_DENSITY;
    float scattering = extinction * mix(1.0, 0.965, rainStrength);
    float wind_torn = linear_step(0.62, 0.90, weather.wind) * (1.0 - stratus);
    float macro_detail = mix(0.36 * (1.0 + 0.35 * wind_torn), 0.18, sqr(stratus))
        * CLOUDS_VOLUMETRIC_DETAIL_STRENGTH;
    float micro_detail = mix(0.36 * (1.0 + 0.40 * wind_torn), 0.22, stratus)
        * CLOUDS_VOLUMETRIC_DETAIL_STRENGTH;
    params.optics = vec4(extinction, scattering, macro_detail, micro_detail);

    // High-altitude planar clouds & crepuscular rays
    float cirrus_amt = clouds_cirrus_amount(weather);
    float cc_amt = clouds_cirrocumulus_amount(weather);
    float nlc_amt = clouds_noctilucent_amount();
    float rays_amt = dampen(clamp01(2.0 * weather.humidity))
        * linear_step(
            0.38,
            0.68,
            (1.0 + 0.22 * sqr(stratus)) * dot(low_cov, vec2(0.66, 0.34))
                + 0.20 * convective
        );
    params.high_and_rays = vec4(cirrus_amt, cc_amt, nlc_amt, rays_amt);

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
