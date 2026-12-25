#if !defined INCLUDE_SKY_CLOUDS_BASE
#define INCLUDE_SKY_CLOUDS_BASE

#include "/include/weather/profiles.glsl"

const float clouds_wind_angle = CLOUDS_VOLUMETRIC_WIND_ANGLE * degree;
const vec2 clouds_wind_dir = vec2(cos(clouds_wind_angle), sin(clouds_wind_angle));
const vec2 clouds_wind = CLOUDS_VOLUMETRIC_WIND_SPEED * clouds_wind_dir;

// Stationary climate in Minecraft blocks (continuous regional humidity & temp).
vec2 cloud_region(sampler2D noise_tex, vec2 world_xz) {
    return textureLod(noise_tex, world_xz * cloud_region_frequency + 0.17, 0.0).xy;
}

// Dry and cold fractions. The remainder supports liquid precipitation.
vec2 cloud_region_weights(vec2 climate) {
    float dry = 1.0 - smoothstep(region_dry_range.x, region_dry_range.y, climate.x);
    float cold = 1.0 - smoothstep(region_cold_range.x, region_cold_range.y, climate.y);
    return vec2(dry * (1.0 - cold), cold);
}

#endif // INCLUDE_SKY_CLOUDS_BASE
