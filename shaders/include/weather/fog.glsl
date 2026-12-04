#if !defined INCLUDE_WEATHER_FOG
#define INCLUDE_WEATHER_FOG

#include "/include/fog/overworld/parameters.glsl"
#include "/include/sky/rayleigh.glsl"
#include "/include/utility/color.glsl"
#include "/include/weather/core.glsl"

uniform float biome_pale_garden;

OverworldFogParameters get_fog_parameters(Weather weather) {
    OverworldFogParameters params;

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
            * (1.0 + weather.humidity * weather.temperature),
        rayleigh_rain,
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
    const float mie_rain = 0.030;
    const float mie_snow = 0.015;
    const float mie_blue_hour = 0.0020;

    float mie = mie_morning * time_sunrise
        + mie_noon * time_noon
        + mie_evening * time_sunset
        + mie_midnight * time_midnight
        + mie_blue_hour * blue_hour;

    // Weather influence
    mie = mix(
        mie + 8.0 * mie_noon * sqr(clamp01(weather.humidity * rcp(0.8))),
        mie_rain,
        rainStrength * biome_may_rain
    );
    mie = mix(mie, mie_snow, rainStrength * biome_may_snow);
    mie *= AIR_FOG_MIE_INTENSITY;

    float mie_albedo = mix(0.9, 0.5, rainStrength * biome_may_rain);
    params.mie_scattering_coeff = vec3(mie_albedo * mie);
    params.mie_extinction_coeff = vec3(mie);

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
