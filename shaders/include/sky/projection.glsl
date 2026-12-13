#if !defined INCLUDE_SKY_PROJECTION
#define INCLUDE_SKY_PROJECTION

#include "/include/utility/fast_math.glsl"

// Sky map projection from https://sebh.github.io/publications/egsr2020.pdf

const ivec2 sky_map_res = ivec2(191, 108);
const vec2 sky_map_pixel_size = rcp(vec2(sky_map_res));

// The final column is reserved for frame data. The clock row stores
// elapsed seconds with identical camera, projection, time and weather.
const int sky_clock_row = 4;
bool sky_is_stationary(sampler2D sky_map) {
#if defined WORLD_OVERWORLD
    return texelFetch(sky_map, ivec2(sky_map_res.x, sky_clock_row), 0).z > 0.125;
#else
    return false;
#endif
}

vec2 project_sky(vec3 direction) {
    float azimuth_angle = pi;
    if (direction.z != 0.0) {
        azimuth_angle += atan(direction.x, -direction.z);
    } else if (direction.x != 0.0) {
        azimuth_angle += sign(direction.x) * half_pi;
    }
    float altitude_angle = half_pi - fast_acos(clamp(direction.y, -1.0, 1.0));

    vec2 coord;
    coord.x = azimuth_angle * (1.0 / tau);
    coord.y = 0.5
        + 0.5 * sign(altitude_angle)
            * sqrt(2.0 * rcp_pi * abs(altitude_angle)); // Section 5.3

    // Padding
    const float pad_amount = 2.0;
    const float mul = 1.0 - 2.0 * pad_amount * sky_map_pixel_size.x;
    const float add = pad_amount * sky_map_pixel_size.x;
    coord.x = coord.x * mul + add;

    coord.x *= 191.0 / 192.0;

    return coord;
}

vec3 unproject_sky(vec2 coord) {
    coord.x *= 192.0 / 191.0;

    // Padding
    const float pad_amount = 2.0;
    const float mul = rcp(1.0 - 2.0 * pad_amount * sky_map_pixel_size.x);
    const float add = (pad_amount * sky_map_pixel_size.x) * -mul;
    coord.x = fract(coord.x * mul + add);

    // Non-linear mapping of altitude angle (See section 5.3 of the paper)
    coord.y = (coord.y < 0.5) ? -sqr(1.0 - 2.0 * coord.y)
                              : sqr(2.0 * coord.y - 1.0);

    float azimuth_angle = coord.x * tau - pi;
    float altitude_angle = coord.y * half_pi;

    float altitude_cos = cos(altitude_angle);
    float altitude_sin = sin(altitude_angle);
    float azimuth_cos = cos(azimuth_angle);
    float azimuth_sin = sin(azimuth_angle);

    return vec3(
        altitude_cos * azimuth_sin,
        altitude_sin,
        -altitude_cos * azimuth_cos
    );
}

#endif // INCLUDE_SKY_PROJECTION
