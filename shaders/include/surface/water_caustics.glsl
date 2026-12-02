#if !defined INCLUDE_SURFACE_WATER_CAUSTICS
#define INCLUDE_SURFACE_WATER_CAUSTICS

#include "/include/utility/fast_math.glsl"

vec2 caustic_grad2(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    vec2 h = fract((p3.xx + p3.yz) * p3.zy) * 2.0 - 1.0;
    return normalize(h + vec2(1e-4));
}

// 2D Simplex gradient noise in ~[-1, 1].
float caustic_snoise(vec2 p) {
    const float K1 = 0.366025404; // (sqrt(3) - 1) / 2
    const float K2 = 0.211324865; // (3 - sqrt(3)) / 6

    vec2 i = floor(p + (p.x + p.y) * K1);
    vec2 a = p - i + (i.x + i.y) * K2;
    float m = step(a.y, a.x);
    vec2 o = vec2(m, 1.0 - m);
    vec2 b = a - o + K2;
    vec2 c = a - 1.0 + 2.0 * K2;

    vec3 h = max(0.5 - vec3(dot(a, a), dot(b, b), dot(c, c)), 0.0);
    vec3 h2 = h * h;
    vec3 h4 = h2 * h2;

    vec3 n = vec3(
        dot(a, caustic_grad2(i)),
        dot(b, caustic_grad2(i + o)),
        dot(c, caustic_grad2(i + 1.0))
    );

    return dot(h4, n) * 52.0;
}

float eval_water_caustic_channel(
    vec2 p_wind,
    float sharpness,
    float t
) {
    vec2 p0 = p_wind * vec2(1.25, 0.92) - vec2(t * 0.85, t * 0.18);
    vec2 p1 = vec2(
        0.86603 * p_wind.x - 0.5 * p_wind.y,
        0.5 * p_wind.x + 0.86603 * p_wind.y
    ) * vec2(1.75, 1.35) - vec2(t * 1.15, -t * 0.26) + vec2(19.3, 31.7);

    float w0 = 1.0 - min(abs(caustic_snoise(p0)), 1.0);
    float w1 = 1.0 - min(abs(caustic_snoise(p1)), 1.0);

    float filaments = pow(w0, sharpness) * 0.62
        + pow(w1, sharpness) * 0.38
        + pow(w0 * w1, sharpness * 0.65) * 0.75;

    return 0.66 + 1.85 * filaments;
}

// Depth-accurate projected Simplex caustics with Snell RGB dispersion.
vec3 get_projected_water_caustics(
    vec3 world_pos,
    vec3 light_dir_in,
    float water_ray_depth
) {
#ifndef WATER_CAUSTICS
    return vec3(1.0);
#else
    if (WATER_CAUSTICS_INTENSITY <= eps || water_ray_depth <= 0.01) {
        return vec3(1.0);
    }

    float shallow_fade = smoothstep(0.03, 0.50, water_ray_depth);
    float deep_fade = exp(-0.10 * max0(water_ray_depth - 2.5));
    float strength = shallow_fade * deep_fade;
    if (strength <= 0.002) {
        return vec3(1.0);
    }

    // NaN-safe Snell refraction of sunlight into water.
    const float air_over_water = 1.000293 / 1.333;
    vec2 refr_xz = light_dir_in.xz * air_over_water;
    float refr_y = sqrt(max(1.0 - dot(refr_xz, refr_xz), 0.04));
    vec3 uw_light = vec3(refr_xz.x, refr_y, refr_xz.y);

    float vertical_depth = water_ray_depth * max(light_dir_in.y, 0.12);
    vec2 proj_offset = uw_light.xz * (vertical_depth * rcp(uw_light.y));
    vec2 surface_xz = -(world_pos.xz + proj_offset);

    const vec2 wind = vec2(0.86603, 0.5);
    vec2 p_wind = vec2(
        wind.x * surface_xz.x + wind.y * surface_xz.y,
        -wind.y * surface_xz.x + wind.x * surface_xz.y
    ) * (0.62 * WATER_WAVE_FREQUENCY);

    float t = frameTimeCounter * (0.55 * WATER_WAVE_SPEED_STILL);
    float sharpness = mix(5.2, 2.4, smoothstep(1.2, 7.5, water_ray_depth));

    vec2 disp_dir = length(uw_light.xz) > 1e-3
        ? normalize(uw_light.xz)
        : wind;
    vec2 disp_wind = vec2(
        wind.x * disp_dir.x + wind.y * disp_dir.y,
        -wind.y * disp_dir.x + wind.x * disp_dir.y
    ) * (min(water_ray_depth, 5.5) * 0.0065);

    float c_r = eval_water_caustic_channel(p_wind - disp_wind, sharpness, t);
    float c_g = eval_water_caustic_channel(p_wind, sharpness, t);
    float c_b = eval_water_caustic_channel(p_wind + disp_wind, sharpness, t);

    vec3 caustics = vec3(c_r, c_g, c_b);
    return max0(mix(vec3(1.0), caustics, strength * WATER_CAUSTICS_INTENSITY));
#endif
}

#endif // INCLUDE_SURFACE_WATER_CAUSTICS
