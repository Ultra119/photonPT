#if !defined INCLUDE_MISC_WATER_NORMAL
#define INCLUDE_MISC_WATER_NORMAL

#include "/include/utility/space_conversion.glsl"

vec2 water_grad2(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    vec2 h = fract((p3.xx + p3.yz) * p3.zy) * 2.0 - 1.0;
    return normalize(h + vec2(1e-4));
}

// Analytical 2D Simplex gradient noise: vec3(value, dv/dx, dv/dy).
vec3 water_snoise_grad(vec2 p) {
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

    vec2 ga = water_grad2(i);
    vec2 gb = water_grad2(i + o);
    vec2 gc = water_grad2(i + 1.0);

    vec3 n = vec3(dot(a, ga), dot(b, gb), dot(c, gc));

    vec3 temp = -8.0 * h2 * h * n;
    vec2 grad = temp.x * a + temp.y * b + temp.z * c
              + h4.x * ga + h4.y * gb + h4.z * gc;

    const float scale = 42.0;
    return vec3(dot(h4, n), grad) * scale;
}

// Per-octave (cos, sin) wind rotations.
const vec2[8] water_fbm_rot_still = vec2[8](
    vec2( 1.00000,  0.00000), //  0.00 rad
    vec2( 0.92866,  0.37092), // +0.38 rad
    vec2( 0.90475, -0.42594), // -0.44 rad
    vec2( 0.75181,  0.65938), // +0.72 rad
    vec2( 0.77757, -0.62879), // -0.68 rad
    vec2( 0.57352,  0.81919), // +0.96 rad
    vec2( 0.61375, -0.78950), // -0.91 rad
    vec2( 0.38092,  0.92461)  // +1.18 rad
);

const vec2[8] water_fbm_rot_flow = vec2[8](
    vec2( 1.00000,  0.00000),
    vec2( 0.99838,  0.05697),
    vec2( 0.99782, -0.06595),
    vec2( 0.99417,  0.10779),
    vec2( 0.99480, -0.10182),
    vec2( 0.98965,  0.14350),
    vec2( 0.99070, -0.13608),
    vec2( 0.98438,  0.17608)
);

void water_waves_setup(
    bool flowing_water,
    vec2 flow_dir,
    out vec2 wave_dir,
    out mat2 wave_rot,
    out float t
) {
    const float wave_speed_still = 0.55 * WATER_WAVE_SPEED_STILL;
    const float wave_speed_flowing = 1.05 * WATER_WAVE_SPEED_FLOWING;
    const float wave_angle = 30.0 * degree;

    t = (flowing_water ? wave_speed_flowing : wave_speed_still)
        * frameTimeCounter;

    wave_dir
        = flowing_water ? flow_dir : vec2(cos(wave_angle), sin(wave_angle));
    wave_rot = mat2(wave_dir.x, wave_dir.y, -wave_dir.y, wave_dir.x);
}

float get_water_height_swell(
    vec2 coord,
    vec2 wave_dir,
    mat2 wind_basis,
    bool flowing_water,
    float t
) {
    vec2 p = transpose(wind_basis) * coord * (0.42 * WATER_WAVE_FREQUENCY);
    vec2 aniso = flowing_water ? vec2(0.75, 1.65) : vec2(1.45, 0.90);

    float h0 = water_snoise_grad(p * aniso - vec2(t * 0.85, 0.0)).x;
    float h1 = water_snoise_grad(p * (aniso * 1.90) - vec2(t * 1.30, t * 0.25) + 17.3).x;
    return clamp01(0.5 + 0.35 * h0 + 0.18 * h1);
}

// Analytical 2D Simplex wind-FBM water normal with fetch damping and Toksvig variance.
vec3 get_water_normal_and_roughness(
    vec3 world_pos,
    vec3 flat_normal,
    vec2 coord,
    vec2 flow_dir,
    float skylight,
    bool flowing_water,
    float view_dist,
    float water_depth,
    out float subpixel_variance
) {
    vec2 wave_dir;
    mat2 wind_basis;
    float t;
    water_waves_setup(flowing_water, flow_dir, wave_dir, wind_basis, t);

    float height_variation = 1.0;
#ifdef WATER_WAVES_HEIGHT_VARIATION
    float gust = texture(
        noisetex,
        (coord + wave_dir * (0.12 * t)) * 0.0025
    ).y;
    height_variation = mix(0.62, 1.32, gust);
#endif

    vec3 to_surface = world_pos - cameraPosition;
    float inv_dist = rcp(max(view_dist, 1e-3));
    float flat_ndotv = abs(dot(flat_normal, to_surface * inv_dist));

    float footprint = view_dist * 0.0012 * rcp(max(flat_ndotv, 0.09));
    float fetch_scale = flowing_water
        ? 1.0
        : mix(0.60, 1.0, smoothstep(0.6, 5.5, water_depth));

#if defined WORLD_OVERWORLD
    float slope_scale = flowing_water
        ? 0.095
        : mix(0.018, 0.058 + 0.145 * rainStrength, dampen(skylight));
#else
    float slope_scale = flowing_water ? 0.085 : 0.045;
#endif
    slope_scale *= fetch_scale * height_variation * WATER_WAVE_STRENGTH;
    float grazing_guard = smoothstep(0.0, 0.035, flat_ndotv);

    const float base_freq = 0.42 * WATER_WAVE_FREQUENCY;
    const float lacunarity = 1.90 * WATER_WAVE_LACUNARITY;
    const float persistence = 0.44 * WATER_WAVE_PERSISTENCE;

    int octave_count = clamp(WATER_WAVE_ITERATIONS, 1, 8);
    float amp_norm = (1.0 - persistence)
        / max(1.0 - pow(persistence, float(octave_count)), 1e-4);

    vec2 aniso = flowing_water ? vec2(0.70, 1.75) : vec2(1.45, 0.90);
    vec2 coord_wind = transpose(wind_basis) * coord;

    vec2 total_grad_wind = vec2(0.0);
    float filtered_var = 0.0;

    float freq = base_freq;
    float amp = amp_norm;

    int oct_loop = octave_count + int(frameTimeCounter < -1.0);
    for (int i = 0; i < oct_loop; ++i) {
        float wavelength = rcp(max(freq * 1.15, 1e-4));
        float lod_weight
            = smoothstep(footprint * 1.25, footprint * 3.5, wavelength);

        float octave_slope_rms = amp * freq * slope_scale * 1.05;
        if (lod_weight <= 0.001) {
            filtered_var += sqr(octave_slope_rms);
            freq *= lacunarity;
            amp *= persistence;
            continue;
        }

        vec2 cs = flowing_water ? water_fbm_rot_flow[i] : water_fbm_rot_still[i];
        mat2 oct_rot = mat2(cs.x, cs.y, -cs.y, cs.x);

        vec2 freq_aniso = freq * aniso;
        vec2 p = (oct_rot * coord_wind) * freq_aniso;

        float speed = sqrt(freq) * 1.25;
        float cross_drift = ((i & 1) == 0 ? 0.20 : -0.20) * speed;
        vec2 scroll = vec2(speed * t, cross_drift * t)
            + vec2(float(i) * 19.37, float(i) * 31.73);

        vec3 n = water_snoise_grad(p - scroll);
        float crest_weight = 0.76 + 0.24 * clamp(n.x, -1.0, 1.0);
        vec2 grad_oct = (crest_weight * n.yz) * freq_aniso;

        vec2 grad_wind = vec2(
            cs.x * grad_oct.x + cs.y * grad_oct.y,
            -cs.y * grad_oct.x + cs.x * grad_oct.y
        );

        total_grad_wind += grad_wind * (amp * lod_weight);
        filtered_var += sqr(octave_slope_rms) * (1.0 - sqr(lod_weight));

        freq *= lacunarity;
        amp *= persistence;
    }

    vec2 total_grad = (wind_basis * total_grad_wind) * (slope_scale * grazing_guard);

    float grazing_loss = 1.0 - sqr(grazing_guard);
    subpixel_variance = filtered_var + grazing_loss * sqr(slope_scale * 0.85);

    return normalize(vec3(total_grad.x, total_grad.y, 1.0));
}

vec3 get_water_normal_and_roughness(
    vec3 world_pos,
    vec3 flat_normal,
    vec2 coord,
    vec2 flow_dir,
    float skylight,
    bool flowing_water,
    float view_dist,
    out float subpixel_variance
) {
    return get_water_normal_and_roughness(
        world_pos,
        flat_normal,
        coord,
        flow_dir,
        skylight,
        flowing_water,
        view_dist,
        6.0,
        subpixel_variance
    );
}

vec3 get_water_normal(
    vec3 world_pos,
    vec3 flat_normal,
    vec2 coord,
    vec2 flow_dir,
    float skylight,
    bool flowing_water
) {
    float unused_var;
    float view_dist = length(world_pos - cameraPosition);
    return get_water_normal_and_roughness(
        world_pos,
        flat_normal,
        coord,
        flow_dir,
        skylight,
        flowing_water,
        view_dist,
        6.0,
        unused_var
    );
}

// Single-step parallax offset (used only when WATER_PARALLAX is enabled).
vec2 get_water_parallax_coord(
    vec3 tangent_dir,
    vec2 coord,
    vec2 flow_dir,
    bool flowing_water,
    float view_dist
) {
    float dist_fade = 1.0 - smoothstep(10.0, 22.0, view_dist);
    if (dist_fade <= 0.001) {
        return coord;
    }

    vec2 wave_dir;
    mat2 wind_basis;
    float t;
    water_waves_setup(flowing_water, flow_dir, wave_dir, wind_basis, t);

    float h
        = get_water_height_swell(coord, wave_dir, wind_basis, flowing_water, t);
    float safe_z = max(-tangent_dir.z, 0.35);
    float offset_scale
        = 0.055 * dist_fade * clamp(WATER_WAVE_STRENGTH, 0.0, 2.0);

    return coord + tangent_dir.xy * rcp(safe_z) * ((h - 0.5) * offset_scale);
}

vec2 get_water_parallax_coord(
    vec3 tangent_dir,
    vec2 coord,
    vec2 flow_dir,
    bool flowing_water
) {
    return get_water_parallax_coord(
        tangent_dir,
        coord,
        flow_dir,
        flowing_water,
        0.0
    );
}

#endif // INCLUDE_MISC_WATER_NORMAL
