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

    // Couple atmospheric haze and mist smoothly to the active cloud weather profile
    CloudProfile cloud_profile = get_cloud_profile(get_cloud_weather());
    float cloud_cov = clamp01(dot(cloud_profile.low.xy, vec2(0.55, 0.45)));
    float cloud_stratus = clamp01(cloud_profile.low.z);
    float cloud_tower = clamp01(cloud_profile.low.w);
    float cloud_anvil = clamp01(cloud_profile.towers.y);
    float cloud_veil = clamp01(cloud_profile.cirrus_veil);
    float cloud_rain_open = clamp01(cloud_profile.high_style.y);
    float cloud_storm = clamp01(
        max(
            max(cloud_profile.morph.x, cloud_profile.morph.y),
            max(cloud_profile.morph.z, 0.65 * cloud_anvil)
        )
    );

    float thunder = clouds_thunder_strength();
    float dry_mie_raw = mix(0.70, 1.05, smoothstep(0.05, 0.55, cloud_cov))
        + 0.14 * cloud_tower
        + 0.72 * cloud_stratus
        + 0.55 * cloud_storm;
    float dry_rayleigh_raw = mix(0.92, 1.18, smoothstep(0.15, 0.90, cloud_cov))
        + 0.14 * cloud_stratus
        + 0.12 * cloud_veil;
    float rain_profile_raw = mix(1.0, 0.72, cloud_rain_open)
        * (1.0 + 0.15 * cloud_stratus + 0.20 * cloud_storm + 0.35 * thunder);

    // Apply user WEATHER_FOG_INTENSITY within verified gameplay visibility bounds
    // (dry Mie [0.55..2.20], dry Rayleigh [0.75..1.55], rain/storm [0.65..1.65]).
    float dry_mie_profile = clamp(
        mix(1.0, dry_mie_raw, WEATHER_FOG_INTENSITY),
        0.55,
        2.20
    );
    float dry_rayleigh_profile = clamp(
        mix(1.0, dry_rayleigh_raw, WEATHER_FOG_INTENSITY),
        0.75,
        1.55
    );
    float rain_profile_mod = clamp(
        mix(1.0, rain_profile_raw, WEATHER_FOG_INTENSITY),
        0.65,
        1.65
    );

    // Use the atmosphere's linear Rayleigh spectrum for background air. The
    // stock sRGB blue swatch suppresses red/green before multiplying an already
    // blue sky. Normalize to its old luminance to retain the optical-depth scale.
    const vec3 rayleigh_normal = air_rayleigh_coefficient
        * (0.00019235 / dot(air_rayleigh_coefficient, luminance_weights));
    const vec3 rayleigh_rain = rayleigh_normal;

    // Retain the distinct dust/mist palettes of specialized biomes.
    const vec3 rayleigh_arid = from_srgb(vec3(0.65, 0.80, 1.00)) * 0.0003;
    const vec3 rayleigh_snowy = from_srgb(vec3(0.50, 0.81, 1.00)) * 0.0010;
    const vec3 rayleigh_taiga = from_srgb(vec3(0.31, 0.85, 1.00)) * 0.0006;
    const vec3 rayleigh_jungle = from_srgb(vec3(0.40, 0.95, 1.00)) * 0.0013;
    const vec3 rayleigh_swamp = from_srgb(vec3(0.67, 1.00, 0.94)) * 0.0014;
    const vec3 rayleigh_pale_garden = from_srgb(vec3(0.90, 0.80, 1.00)) * 0.03;

    params.rayleigh_scattering_coeff = rayleigh_normal * biome_temperate
        + rayleigh_arid * biome_arid + rayleigh_snowy * biome_snowy
        + rayleigh_taiga * biome_taiga + rayleigh_jungle * biome_jungle
        + rayleigh_swamp * biome_swamp
        + rayleigh_pale_garden * biome_pale_garden;

    // rain
    params.rayleigh_scattering_coeff = mix(
        params.rayleigh_scattering_coeff
            * (1.0 + weather.humidity * weather.temperature)
            * dry_rayleigh_profile,
        rayleigh_rain * rain_profile_mod,
        rainStrength * biome_may_rain
    );
    params.rayleigh_scattering_coeff *= AIR_FOG_RAYLEIGH_INTENSITY;

    // Mie coefficient (tuned time-of-day & weather defaults scaled by AIR_FOG_MIE_INTENSITY)

    // Increased mie density and scattering strength during late sunset / blue
    // hour
    float blue_hour
        = linear_step(0.05, 1.0, exp(-190.0 * sqr(sun_dir.y + 0.07283)));

    const float mie_morning = 0.0070;
    const float mie_noon = 0.0001;
    const float mie_evening = 0.0050;
    const float mie_midnight = 0.0050;
    const float mie_rain = 0.018;
    const float mie_snow = 0.014;
    const float mie_blue_hour = 0.0020;

    float mie = mie_morning * time_sunrise
        + mie_noon * time_noon
        + mie_evening * time_sunset
        + mie_midnight * time_midnight
        + mie_blue_hour * blue_hour;

    // Weather & cloud-profile influence
    float mie_dry = (mie + 8.0 * mie_noon * sqr(clamp01(weather.humidity * rcp(0.8))))
        * dry_mie_profile;
    // Keep cloudy/storm noon air crisp (gentle boost scaled by WEATHER_FOG_INTENSITY)
    mie_dry += (0.00025 * cloud_stratus + 0.00020 * cloud_storm)
        * min(WEATHER_FOG_INTENSITY, 1.5);

    mie = mix(mie_dry, mie_rain * rain_profile_mod, rainStrength * biome_may_rain);
    mie = mix(mie, mie_snow * rain_profile_mod, rainStrength * biome_may_snow);
    mie *= AIR_FOG_MIE_INTENSITY;

    // Water droplets in rain/storm have high single-scattering albedo (~0.74-0.84)
    // and strictly < 1.0 so 2.0*isotropic_phase*(tau*L_sky) = albedo*L_sky stays
    // energy-conserving (never black soot, never white runaway feedback).
    float dry_albedo = mix(0.90, 0.80, clamp01(0.55 * cloud_stratus + 0.65 * cloud_storm));
    float rain_albedo = mix(0.84, 0.74, max(0.5 * cloud_storm, thunder));
    float mie_albedo = mix(dry_albedo, rain_albedo, rainStrength * biome_may_rain);
    params.mie_scattering_coeff = vec3(mie_albedo * mie);
    params.mie_extinction_coeff = vec3(mie);

    // Lift Mie vertical ceiling moderately in overcast/rain/thunderstorm so
    // storm mist wraps mountain peaks without turning zenith sky opaque.
    float weather_lift_scale = clamp(WEATHER_FOG_INTENSITY, 0.0, 1.5);
    float rain_w = rainStrength * max(biome_may_rain, biome_may_snow);
    float dry_overcast_lift = clamp01(0.65 * cloud_stratus + 0.50 * cloud_storm)
        * weather_lift_scale;
    float mie_start_offset = mix(
        7.0 + 14.0 * dry_overcast_lift,
        mix(26.0, 44.0, thunder) * mix(0.5, 1.0, clamp01(weather_lift_scale)),
        rain_w
    );
    float mie_half_life = mix(
        7.0 + 14.0 * dry_overcast_lift,
        mix(28.0, 48.0, thunder) * mix(0.5, 1.0, clamp01(weather_lift_scale)),
        rain_w
    );
    params.falloff_start = vec2(air_fog_falloff_start.x, SEA_LEVEL + mie_start_offset);
    params.falloff_half_life = vec2(air_fog_falloff_half_life.x, max(mie_half_life, 7.0));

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
