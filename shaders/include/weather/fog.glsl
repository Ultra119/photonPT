#if !defined INCLUDE_WEATHER_FOG
#define INCLUDE_WEATHER_FOG

#include "/include/fog/overworld/constants.glsl"
#include "/include/fog/overworld/parameters.glsl"
#include "/include/sky/rayleigh.glsl"
#include "/include/utility/color.glsl"
#include "/include/weather/clouds.glsl"
#include "/include/weather/core.glsl"

uniform float biome_pale_garden;

OverworldFogParameters get_fog_parameters(Weather weather) {
    OverworldFogParameters params;

    // Couple atmospheric haze and low valley mist directly to the active cloud
    // weather profile, air humidity, wind speed, and precipitation.
    CloudProfile cloud_profile = get_cloud_profile(get_cloud_weather());
    float cloud_cov = clamp01(dot(cloud_profile.low.xy, vec2(0.55, 0.45)));
    float cloud_stratus = clamp01(cloud_profile.low.z);
    float cloud_tower = clamp01(cloud_profile.low.w);
    float cloud_anvil = clamp01(cloud_profile.towers.y);
    float cloud_veil = clamp01(cloud_profile.cirrus_veil);
    float cloud_rain_open = clamp01(cloud_profile.high_style.y);
    float cloud_storm = clamp01(
        max(max(cloud_profile.morph.x, cloud_profile.morph.y), 0.65 * cloud_anvil)
    );

    float thunder = clouds_thunder_strength();
    float weather_scale = clamp(WEATHER_FOG_INTENSITY, 0.0, 2.0);
    float rain_w = rainStrength * max(biome_may_rain, biome_may_snow);

    // -------------------------------------------------------------------------
    // 1. Physical Rayleigh Air (Channel .x — true molecular scattering only)
    //    Identical spectral law across all biomes (no legacy fake biome tints).
    // -------------------------------------------------------------------------
    const vec3 rayleigh_air = air_rayleigh_coefficient
        * (0.000185 / dot(air_rayleigh_coefficient, luminance_weights));

    float hum_01 = clamp01((weather.humidity - 0.15) * rcp(0.75));
    float dry_rayleigh_raw = mix(0.86, 1.18, smoothstep(0.10, 0.85, cloud_cov))
        * (0.90 + 0.30 * hum_01)
        + 0.12 * cloud_stratus
        + 0.10 * cloud_veil;
    float dry_rayleigh = clamp(mix(1.0, dry_rayleigh_raw, weather_scale), 0.72, 1.55);
    float rain_rayleigh = clamp(
        mix(1.0, 0.95 + 0.25 * thunder, weather_scale),
        0.75,
        1.45
    );
    params.rayleigh_scattering_coeff = rayleigh_air
        * mix(dry_rayleigh, rain_rayleigh, rain_w);

    // -------------------------------------------------------------------------
    // 2. Weather-Driven Mie Haze + Dew-Point / Calm-Wind Valley Mist (Channel .y)
    //    Preserves Photon's expressive "thick air" vibe when weather/humidity
    //    supports it, while staying crisp on dry, breezy clear days.
    // -------------------------------------------------------------------------

    // 2a. Broad boundary-layer weather haze (active at midday too in humid/overcast days)
    float haze_clear_cu = mix(
        0.00022,
        0.00105,
        smoothstep(0.02, 0.62, cloud_cov) * (0.45 + 0.55 * hum_01)
    );
    float haze_overcast = (0.00175 * cloud_stratus
        + 0.00130 * cloud_storm
        + 0.00045 * cloud_tower) * (0.65 + 0.55 * hum_01);
    float haze_raw = haze_clear_cu + haze_overcast;
    float mie_haze = mix(0.00055, haze_raw, clamp(weather_scale, 0.0, 1.75));

    // 2b. Radiation / valley mist: forms when air is humid and wind is calm
    //     during cool hours (sunrise, twilight, night) or damp stratus weather.
    float blue_hour
        = linear_step(0.05, 1.0, exp(-190.0 * sqr(sun_dir.y + 0.07283)));
    float calm_wind = 1.0 - smoothstep(0.18, 0.78, weather.wind);
    float local_moisture = clamp01(
        weather.humidity
        + 0.18 * biome_swamp
        + 0.14 * biome_jungle
        - 0.28 * biome_arid
    );
    float dew_cond = smoothstep(0.24, 0.78, local_moisture);
    float cool_hour = clamp01(
        1.00 * time_sunrise
        + 0.68 * time_sunset
        + 0.52 * time_midnight
        + 0.45 * blue_hour
        + 0.20 * cloud_stratus * dew_cond
    );
    float mist_drive = calm_wind * dew_cond * cool_hour;
    float mie_mist = 0.0074 * mist_drive * mix(0.55, 1.35, clamp01(weather_scale * 0.75));

    // 2c. Physical biome aerosols (wind-blown desert dust, humid swamp/jungle mist,
    //     alpine snow haze, tasteful Pale Garden silver mist — strictly in Mie).
    float desert_dust = biome_arid
        * (0.00035 + 0.0022 * smoothstep(0.22, 0.85, weather.wind));
    float humid_biome_mist = (0.0014 * biome_swamp + 0.00085 * biome_jungle)
        * (0.35 + 0.65 * dew_cond);
    float cold_biome_haze = (0.00055 * biome_snowy + 0.00035 * biome_taiga)
        * (0.50 + 0.50 * weather.wind);
    float pale_mist = 0.0052 * biome_pale_garden;

    float mie_dry = mie_haze + mie_mist + desert_dust + humid_biome_mist
        + cold_biome_haze + pale_mist;

    // 2d. Precipitation haze (showers preserve sunlit breaks; storms thicken)
    float rain_profile_raw = mix(1.0, 0.70, cloud_rain_open)
        * (1.0 + 0.15 * cloud_stratus + 0.22 * cloud_storm + 0.38 * thunder);
    float rain_profile_mod = clamp(
        mix(1.0, rain_profile_raw, weather_scale),
        0.65,
        1.70
    );
    float mie_rain = 0.015 * rain_profile_mod;
    float mie_snow = 0.012 * rain_profile_mod;

    float mie = mix(mie_dry, mie_rain, rainStrength * biome_may_rain);
    mie = mix(mie, mie_snow, rainStrength * biome_may_snow);

    // Subtle physical aerosol spectral tint (neutral air + warm dust + cool snow/pale)
    vec3 biome_tint = vec3(1.0);
    biome_tint = mix(biome_tint, vec3(1.00, 0.90, 0.76), clamp01(desert_dust * 320.0));
    biome_tint = mix(biome_tint, vec3(0.95, 1.00, 0.96), clamp01(biome_swamp * 0.65 + biome_jungle * 0.45));
    biome_tint = mix(biome_tint, vec3(0.94, 0.97, 1.00), clamp01(biome_snowy * 0.55 + biome_taiga * 0.30));
    biome_tint = mix(biome_tint, vec3(0.93, 0.90, 0.98), clamp01(biome_pale_garden * 0.85));
    biome_tint = mix(biome_tint, vec3(1.0), rain_w);

    // Energy-conserving droplet single-scattering albedo (< 1.0)
    float dry_albedo = mix(0.90, 0.80, clamp01(0.55 * cloud_stratus + 0.65 * cloud_storm));
    dry_albedo = mix(dry_albedo, 0.82, clamp01(desert_dust * 300.0));
    float rain_albedo = mix(0.84, 0.74, max(0.5 * cloud_storm, thunder));
    float snow_albedo = 0.90;
    float mie_albedo = mix(dry_albedo, rain_albedo, rainStrength * biome_may_rain);
    mie_albedo = mix(mie_albedo, snow_albedo, rainStrength * biome_may_snow);

    params.mie_scattering_coeff = biome_tint * (mie_albedo * mie);
    params.mie_extinction_coeff = vec3(mie);

    // -------------------------------------------------------------------------
    // 3. Two-Scale World-Anchored Vertical Profile (camera-altitude independent)
    //    - High Rayleigh/haze layer (.x) wraps hills & mountain peaks (H=52..140 m)
    //    - Low valley mist (.y) hugs water & lowlands (H=12..18 m) when radiation
    //      mist dominates, rising cleanly to H=45..115 m in overcast/rain/storm.
    // -------------------------------------------------------------------------
    float overcast_lift = clamp01(0.70 * cloud_stratus + 0.55 * cloud_storm)
        * clamp(weather_scale, 0.0, 1.4);
    float mist_share = clamp01(
        (mie_mist + humid_biome_mist + pale_mist) / max(mie_dry, 1e-4)
    );

    float high_start = SEA_LEVEL + mix(32.0, 56.0, clamp01(max(overcast_lift, rain_w)));
    float high_half_life = mix(
        52.0,
        140.0,
        clamp01(0.50 * overcast_lift + 0.65 * rain_w + 0.35 * thunder)
    );

    float dry_mie_start = mix(
        22.0 + 18.0 * overcast_lift,
        10.0 + 8.0 * biome_pale_garden,
        mist_share
    );
    float dry_mie_half_life = mix(
        38.0 + 44.0 * overcast_lift,
        13.0 + 12.0 * biome_pale_garden,
        mist_share
    );

    float mie_start_offset = mix(
        dry_mie_start,
        mix(32.0, 54.0, thunder),
        rain_w
    );
    float mie_half_life = mix(
        dry_mie_half_life,
        mix(52.0, 110.0, thunder),
        rain_w
    );

    params.falloff_start = vec2(high_start, SEA_LEVEL + mie_start_offset);
    params.falloff_half_life = vec2(high_half_life, max(mie_half_life, 10.0));

#ifdef DESERT_SANDSTORM
    const float desert_sandstorm_density = 0.2;
    const float desert_sandstorm_scattering = desert_sandstorm_density * 0.5;
    const vec3 desert_sandstorm_extinction
        = desert_sandstorm_density * vec3(0.2, 0.27, 0.45);

    params.mie_scattering_coeff
        += desert_sandstorm * desert_sandstorm_scattering;
    params.mie_extinction_coeff
        += desert_sandstorm * desert_sandstorm_extinction;
#endif

    return params;
}

#endif // INCLUDE_WEATHER_FOG
