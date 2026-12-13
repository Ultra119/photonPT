#if !defined INCLUDE_SKY_CLOUDS_BASE
#define INCLUDE_SKY_CLOUDS_BASE

const float clouds_wind_angle = CLOUDS_VOLUMETRIC_WIND_ANGLE * degree;
const vec2 clouds_wind_dir = vec2(cos(clouds_wind_angle), sin(clouds_wind_angle));
const vec2 clouds_wind = CLOUDS_VOLUMETRIC_WIND_SPEED * clouds_wind_dir;

// The shell starts one half-range below the mean condensation level.
// Keep relief small for unusually thin layers.
const float clouds_base_relief = CLOUDS_VOLUMETRIC_ALTITUDE
    * min(0.22, 0.35 * CLOUDS_VOLUMETRIC_THICKNESS);

// A broad moisture field moves with the cloud banks. Neighbouring puffs
// share a base, while separate air masses can condense at different levels.
// x: displacement in metres, y: gust-front coordinate, z: ragged scud.
vec3 clouds_base_field(sampler2D noise_tex, vec2 world_xz, float age, float rain) {
    vec2 p = (world_xz * CLOUDS_SCALE + clouds_wind * age) / CLOUDS_VOLUMETRIC_SIZE;
    vec2 air = textureLod(noise_tex, p * 0.00000048 + 0.37, 0.0).xy;
    float moisture = dot(air, vec2(0.64, 0.36));
    float shift = 1.0 - 2.0 * smoothstep(0.28, 0.67, moisture);
    if (rain <= 0.0) {
        return vec3(clouds_base_relief * shift, 0.0, 0.0);
    }

    // Outflow spreads across the wind. Ragged fragments below the deck
    // stretch along it. Keep both within the existing shell bounds.
    vec2 along = dot(p, clouds_wind_dir) * clouds_wind_dir;
    vec2 gust = textureLod(noise_tex, (0.32 * p + 0.68 * along) * 0.000018 + 0.17, 0.0).xy;
    vec2 shreds = textureLod(noise_tex, (p - 0.40 * along) * 0.000052 + 0.74, 0.0).xy;
    float edge = (gust.x - 0.5) * 5.2 + 0.9 * (gust.y - 0.43);
    float scud = smoothstep(0.46, 0.70, 0.65 * shreds.x + 0.35 * shreds.y);
    float lip = 1.0 - smoothstep(0.0, 0.62, abs(edge));
    float base = 0.42 * shift + 0.53 - 0.86 * lip - 0.72 * scud;
    shift = mix(shift, clamp(base, -1.0, 1.0), rain);
    return vec3(clouds_base_relief * shift, edge, scud);
}

#endif // INCLUDE_SKY_CLOUDS_BASE
