#if !defined INCLUDE_SKY_PROJECTION
#define INCLUDE_SKY_PROJECTION

#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"

// Sky map projection from https://sebh.github.io/publications/egsr2020.pdf
// Single source of truth for colortex4 dimensions and metadata column
// (must match size.buffer.colortex4 in shaders.properties).

const int sky_map_width  = 384;
const int sky_map_height = 216;
const ivec2 sky_map_res  = ivec2(sky_map_width - 1, sky_map_height);
const int sky_meta_x     = sky_map_res.x;
const vec2 sky_map_pixel_size = rcp(vec2(sky_map_res));

// Reserved column (x = sky_meta_x) row indices in colortex4:
//   0: light_color, 1: ambient_color, 2: sky_sh_up (E_up/pi),
//   4..6: sky_clock_row (stationarity/weather/deck), 8..10: L1 sky SH,
//   101: air_fog_ambient_color.
const int sky_sh_up_row = 2;
const int sky_clock_row = 4;
const int sky_sh_side_row = 8;
const int sky_sh_x_row = 9;
const int sky_sh_z_row = 10;

bool sky_is_stationary(sampler2D sky_map) {
#if defined WORLD_OVERWORLD
    return texelFetch(sky_map, ivec2(sky_map_res.x, sky_clock_row), 0).z > 0.125;
#else
    return false;
#endif
}

// Single source of truth for night sky-dome grading shared by traced PT
// (voxel_environment) and colortex4 hemisphere/SH integration (d0_sky_map).
// Linear in `sky`, so applying it to hemisphere sums equals per-sample grading.
vec3 apply_night_sky_grade(vec3 sky, float midnight) {
    float night = clamp01(midnight);
    if (night > 0.0) {
        float sky_luma = dot(sky, luminance_weights_rec2020);
        vec3 night_sky = mix(sky, vec3(sky_luma), 0.30) * 0.72;
        sky = mix(sky, night_sky, night);
    }
    return sky;
}

// Evaluate upper-hemisphere diffuse sky irradiance (E/pi) from the 4-texel
// hemisphere-split L1 basis:
//   e_up   = (2/N) * sum(L(w) * w.y)             [exact at +Y]
//   e_side = (2/(pi*N)) * sum(L(w) * r_xz)       [exact azimuthal mean at y=0]
//   e_x,z  = (1/N) * sum(L(w) * w.xz)            [first-harmonic XZ gradient]
// Exact for uniform skies at all normals (0 at -Y, 0.5 at walls, 1.0 at +Y)
// and non-negative under sharp horizon sunset peaks.
vec3 eval_sky_irradiance_sh(
    vec3 e_up, vec3 e_side, vec3 e_x, vec3 e_z, vec3 normal
) {
    vec3 safe_up = max0(e_up);
    vec3 safe_side = max0(e_side);
    float ny = clamp(normal.y, -1.0, 1.0);
    vec3 base = (1.0 - abs(ny)) * safe_side + max0(ny) * safe_up;
    float dir_scale = ny >= 0.0 ? 1.0 : (1.0 + ny);

    vec3 horiz_len = sqrt(e_x * e_x + e_z * e_z);
    vec3 max_len = 0.85 * safe_side;
    vec3 scale = min(vec3(1.0), max_len / max(horiz_len, vec3(1e-6)));
    vec3 dir = (e_x * normal.x + e_z * normal.z) * (scale * dir_scale);
    return max0(base + dir);
}

vec3 sample_sky_irradiance_sh(
    sampler2D sky_map, vec3 normal, out vec3 sky_up_out
) {
    vec3 e_up = texelFetch(sky_map, ivec2(sky_map_res.x, sky_sh_up_row), 0).rgb;
    vec3 e_side = texelFetch(sky_map, ivec2(sky_map_res.x, sky_sh_side_row), 0).rgb;
    vec3 e_x = texelFetch(sky_map, ivec2(sky_map_res.x, sky_sh_x_row), 0).rgb;
    vec3 e_z = texelFetch(sky_map, ivec2(sky_map_res.x, sky_sh_z_row), 0).rgb;

    e_up = (!any(isnan(e_up)) && !any(isinf(e_up))) ? max0(e_up) : vec3(0.0);
    e_side = (!any(isnan(e_side)) && !any(isinf(e_side))) ? max0(e_side) : (0.5 * e_up);
    e_x = (!any(isnan(e_x)) && !any(isinf(e_x))) ? e_x : vec3(0.0);
    e_z = (!any(isnan(e_z)) && !any(isinf(e_z))) ? e_z : vec3(0.0);

    // On first-frame cold start before rows 8..10 are populated, derive e_side
    // cleanly from e_up so surfaces never go dark.
    if (max_of(e_side) <= 1e-6 && max_of(e_up) > 1e-6) {
        e_side = 0.5 * e_up;
        e_x = vec3(0.0);
        e_z = vec3(0.0);
    }

    sky_up_out = e_up;
    return eval_sky_irradiance_sh(e_up, e_side, e_x, e_z, normal);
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

    coord.x *= float(sky_map_res.x) / float(sky_map_width);

    return coord;
}

vec3 unproject_sky(vec2 coord) {
    coord.x *= float(sky_map_width) / float(sky_map_res.x);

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
