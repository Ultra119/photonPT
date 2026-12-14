#if !defined INCLUDE_SKY_CLOUDS_BASE
#define INCLUDE_SKY_CLOUDS_BASE

#include "/include/weather/profiles.glsl"

const float clouds_wind_angle = CLOUDS_VOLUMETRIC_WIND_ANGLE * degree;
const vec2 clouds_wind_dir = vec2(cos(clouds_wind_angle), sin(clouds_wind_angle));
const vec2 clouds_wind = CLOUDS_VOLUMETRIC_WIND_SPEED * clouds_wind_dir;

// The shell starts one half-range below the mean condensation level.
// Keep relief small for unusually thin layers.
const float clouds_base_relief = CLOUDS_VOLUMETRIC_ALTITUDE
    * min(0.22, 0.35 * CLOUDS_VOLUMETRIC_THICKNESS);

// Stationary climate in Minecraft blocks. Iris has no biome texture at the
// cloud sample, so use continuous regional humidity and temperature instead.
// Wind, layer height and cloud size must not move these boundaries.
vec2 cloud_region(sampler2D noise_tex, vec2 world_xz) {
    return textureLod(noise_tex, world_xz * cloud_region_frequency + 0.17, 0.0).xy;
}

// Dry and cold fractions. The remainder supports liquid precipitation.
vec2 cloud_region_weights(vec2 climate) {
    float dry = 1.0 - smoothstep(region_dry_range.x, region_dry_range.y, climate.x);
    float cold = 1.0 - smoothstep(region_cold_range.x, region_cold_range.y, climate.y);
    return vec2(dry * (1.0 - cold), cold);
}

// The narrow lip magnifies even a single 8-bit step into a visible stripe.
// Center the gather on the exact 2x2 texel quad so hardware fixed-point UV
// snapping never disagrees with fract(tc) and creates 1-pixel seams.
float clouds_gust_field(sampler2D noise_tex, vec2 uv) {
    vec2 size = vec2(textureSize(noise_tex, 0));
    vec2 tc = uv * size - 0.5;
    vec2 cell = floor(tc);
    vec2 f = tc - cell;
    vec4 gust = textureGather(noise_tex, (cell + 1.0) / size, 0);
    vec2 rows = mix(gust.wx, gust.zy, f.x);
    return mix(rows.x, rows.y, f.y);
}

// Stationary regional moisture shift and local rain weight. At ~3.25 km per
// texel, this varies slowly enough to evaluate once per solar optical-depth march.
vec2 clouds_base_region(sampler2D noise_tex, vec2 world_xz, float age, float rain) {
#ifdef BIOME_WEATHER_VARIATION
    vec2 air = cloud_region(noise_tex, world_xz);
    vec2 weights = cloud_region_weights(air);
    rain *= max(0.0, 1.0 - weights.x - weights.y);
    float moisture = 0.5 + 0.76 * (air.x - 0.5) - 0.24 * (air.y - 0.43);
#else
    vec2 p = (world_xz * CLOUDS_SCALE + clouds_wind * age) / CLOUDS_VOLUMETRIC_SIZE;
    vec2 air = textureLod(noise_tex, p * 0.00000048 + 0.37, 0.0).xy;
    float moisture = dot(air, vec2(0.64, 0.36));
#endif
    float shift = 1.0 - 2.0 * smoothstep(0.28, 0.67, moisture);
    return vec2(shift, rain);
}

vec4 clouds_base_field_from_region(
    sampler2D noise_tex,
    vec2 world_xz,
    float age,
    vec2 region,
    bool smooth_gust
) {
    float shift = region.x;
    float rain = region.y;
    if (rain <= 0.0) {
        return vec4(clouds_base_relief * shift, 0.0, 0.0, 0.0);
    }

    // A single coherent boundary across the wind. Keep the fine shreds
    // in a separate frequency band so they cannot pull the whole deck
    // down into a row of cones. Both fields advect with the cloud volume.
    vec2 p = (world_xz * CLOUDS_SCALE + clouds_wind * age) / CLOUDS_VOLUMETRIC_SIZE;
    vec2 along = dot(p, clouds_wind_dir) * clouds_wind_dir;
    vec2 gust_uv = (0.26 * p + 0.74 * along) * 0.0000046 + 0.17;
    float gust = smooth_gust
        ? clouds_gust_field(noise_tex, gust_uv)
        : textureLod(noise_tex, gust_uv, 0.0).r;
    vec2 shreds = textureLod(noise_tex, (p - 0.49 * along) * 0.000044 + 0.74, 0.0).xy;
    float edge = (gust - 0.5) * 6.0;
    float scud = smoothstep(0.40, 0.73, 0.58 * shreds.x + 0.42 * shreds.y);
    float lip = 1.0 - smoothstep(0.0, 0.45, abs(edge));
    float base = 0.54 * shift + 0.36 - 0.65 * lip - 0.33 * scud;
    shift = mix(shift, clamp(base, -1.0, 1.0), rain);
    return vec4(clouds_base_relief * shift, edge, scud, rain);
}

// x: base displacement in metres, y: gust-front coordinate, z: ragged
// scud, w: rain shaping in this column. Snow retains a quieter underside.
vec4 clouds_base_field(sampler2D noise_tex, vec2 world_xz, float age, float rain) {
    vec2 region = clouds_base_region(noise_tex, world_xz, age, rain);
    return clouds_base_field_from_region(noise_tex, world_xz, age, region, true);
}

#endif // INCLUDE_SKY_CLOUDS_BASE
