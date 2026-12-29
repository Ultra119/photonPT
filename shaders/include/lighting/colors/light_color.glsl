#if !defined INCLUDE_LIGHTING_COLORS_LIGHT_COLOR
#define INCLUDE_LIGHTING_COLORS_LIGHT_COLOR

#include "/include/sky/atmosphere.glsl"
#include "/include/utility/color.glsl"

uniform float moon_phase_brightness;

// Solar irradiance scale. With auto exposure enabled, use a 4x higher physical
// daytime solar/sky irradiance scale so sunlit multi-bounce GI fills interiors
// and cave openings naturally at SUN_INDIRECT_BOOST = 1.00 and properly
// dominates over torches in daylight, while auto exposure keeps midday output
// 1:1 and opens up indoors/at night.
float get_sun_exposure() {
#if POSTFX_MODE != POSTFX_MODE_MOVIE && AUTO_EXPOSURE == AUTO_EXPOSURE_OFF
    const float base_scale = 7.0 * SUN_I;

    float blue_hour
        = linear_step(0.05, 1.0, exp(-190.0 * sqr(sun_dir.y + 0.09604)));

    float daytime_mul
        = 1.0 + 0.5 * (time_sunset + time_sunrise) + 40.0 * blue_hour;

    return base_scale * daytime_mul;
#else
    const float base_scale = 28.0 * SUN_I;

    float twilight = smoothstep(-0.01, -0.09, sun_dir.y)
        * smoothstep(-0.24, -0.10, sun_dir.y);
    return base_scale * (1.0 + 1.0 * twilight);
#endif
}

vec3 get_sun_tint() {
    return vec3(1.0);
}

float get_moon_exposure() {
    const float base_scale = 0.66 * MOON_I;

    float time_boost = 1.0 + 0.33 * rcp(clamp01(1.25 * max(-sun_dir.y, 0.1)));

    return base_scale * moon_phase_brightness * time_boost;
}

vec3 get_moon_tint() {
    const vec3 base_tint = from_srgb(vec3(MOON_R, MOON_G, MOON_B));

    return base_tint;
}

vec3 get_light_color() {
    vec3 light_color
        = sunlight_color * atmosphere_transmittance(light_dir.y, planet_radius);
    light_color *= mix(
        get_sun_exposure() * get_sun_tint(),
        get_moon_exposure() * get_moon_tint(),
        step(0.5, sunAngle)
    );
    light_color *= clamp01(
        rcp(0.02) * light_dir.y
    ); // fade away during day/night transition

    return max0(light_color);
}

float get_skylight_boost() {
    float early_night
        = linear_step(0.05, 1.0, exp(-25.0 * sqr(sun_dir.y + 0.3)));
    return 1.0 + 0.5 * early_night;
}

#endif // INCLUDE_LIGHTING_COLORS_LIGHT_COLOR
