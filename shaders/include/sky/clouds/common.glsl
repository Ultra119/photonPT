#if !defined INCLUDE_SKY_CLOUDS_COMMON
#define INCLUDE_SKY_CLOUDS_COMMON

#include "/include/sky/atmosphere.glsl"
#include "/include/sky/clouds/constants.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/geometry.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/sampling.glsl"

uniform float day_factor;

// ----

struct CloudsResult {
    vec4 scattering; // w = ambient scattering, for lightning flashes
    float transmittance;
    float apparent_distance;
    bool volumetric_front;
};

const CloudsResult clouds_not_hit = CloudsResult(vec4(0.0), 1.0, 1e6, false);

// ----

// from https://iquilezles.org/articles/gradientnoise/
vec2 perlin_gradient(vec2 coord) {
    vec2 i = floor(coord);
    vec2 f = fract(coord);

    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    vec2 g0 = hash2(i + vec2(0.0, 0.0));
    vec2 g1 = hash2(i + vec2(1.0, 0.0));
    vec2 g2 = hash2(i + vec2(0.0, 1.0));
    vec2 g3 = hash2(i + vec2(1.0, 1.0));

    float v0 = dot(g0, f - vec2(0.0, 0.0));
    float v1 = dot(g1, f - vec2(1.0, 0.0));
    float v2 = dot(g2, f - vec2(0.0, 1.0));
    float v3 = dot(g3, f - vec2(1.0, 1.0));

    return vec2(
        g0 + u.x * (g1 - g0) + u.y * (g2 - g0) + u.x * u.y * (g0 - g1 - g2 + g3)
        + du * (u.yx * (v0 - v1 - v2 + v3) + vec2(v1, v2) - v0)
    );
}

vec2 curl2D(vec2 coord) {
    vec2 gradient = perlin_gradient(coord);
    return vec2(gradient.y, -gradient.x);
}

// Normalized Mie-inspired phase mixture: broad forward lobe, crisp solar
// silver-lining diffraction peak, and gentle backscatter.
float clouds_phase_single(float cos_theta) {
    return 0.72 * henyey_greenstein_phase(cos_theta, 0.74)
        + 0.05 * henyey_greenstein_phase(cos_theta, 0.92)
        + 0.23 * henyey_greenstein_phase(cos_theta, -0.22);
}

float clouds_phase_multi(float cos_theta, vec3 g) {
    return 0.65 * henyey_greenstein_phase(cos_theta, g.x)
        + 0.10 * henyey_greenstein_phase(cos_theta, g.y)
        + 0.25 * henyey_greenstein_phase(cos_theta, -g.z);
}

// Energy-conserving multi-octave scattering (Wrenninge / Nubis style):
// Crisp bright sunlit slopes and silver lining with luminous multi-scattered
// interiors so fair-weather cumulus stay bright white while deep storm bases
// naturally darken into cool slate-blue.
float clouds_scattering_orders(
    float optical_depth,
    vec3 phase,
    float albedo,
    float powder
) {
    float a2 = albedo * albedo;
    // Sharp near-surface single/low-order scattering (sculpts bright sunlit
    // tops, crisp silver lining, and cauliflower micro-shadows)
    float oct0 = 1.25 * exp(-optical_depth) * phase.x * powder;
    float oct1 = 0.72 * exp(-0.48 * optical_depth) * phase.y * mix(1.0, powder, 0.55);
    float top_albedo = 0.38 * exp(-0.85 * optical_depth) * isotropic_phase * powder;
    // Conservative diffusive radiative transport through liquid water droplets
    // (Eddington two-stream ~ 1 / (1 + 0.11 * tau)): fair-weather cumulus cores
    // stay luminous airy blue-grey instead of collapsing to black smoke, while
    // 5+ km storm cores still darken naturally.
    float oct2 = 0.28 * exp(-0.14 * optical_depth) * phase.z;
    float diffuse = 0.44 * exp(-(1.0 - albedo) * optical_depth)
        / (1.0 + 0.11 * optical_depth) * isotropic_phase;
    return albedo * (oct0 + albedo * (oct1 + top_albedo + a2 * (oct2 + diffuse)));
}

// Returns vec2(direct_sun_and_ground_bounce, sky_ambient)
vec2 clouds_scattering_source(
    vec3 optical_depth,
    vec3 phase,
    float albedo,
    float ground_bounce,
    float powder
) {
    vec3 iso = vec3(isotropic_phase);
    float sun = clouds_scattering_orders(optical_depth.x, phase, albedo, powder);
    float sky = clouds_scattering_orders(optical_depth.y, iso, albedo, 1.0);
    float ground = clouds_scattering_orders(optical_depth.z, iso, albedo, 1.0);
    return vec2(sun + ground_bounce * ground, sky);
}

float clouds_overcast_factor() {
    // Pure single-layer volumetric overcast (no separate flat mid-layer pancake)
    float l0_cover = 0.0;
#ifdef CLOUDS_VOLUMETRIC
    l0_cover = clamp01(
        dot(clouds_params.low_shape.xy, vec2(0.55, 0.45))
        * (1.0 + 0.30 * clouds_params.low_shape.z)
    );
#endif
    float dry_overcast = smoothstep(0.50, 0.90, l0_cover);
    return clamp01(max(dry_overcast * 0.85, rainStrength));
}

// Physical overcast horizon mist driven by both diffuse skylight and
// cloud-transmitted direct sun/moon light, desaturated like thick multi-scattered
// stratus so dawn/sunset stays warm-taupe, midday stays silver-grey, and night
// stays dark slate without a blue band.
vec3 overcast_horizon_mist(
    vec3 sky_col,
    vec3 sun_col,
    vec3 moon_col,
    vec3 ray_dir
) {
    bool moonlit = sun_dir.y < -0.04;
    vec3 active_light_dir = moonlit ? moon_dir : sun_dir;
    vec3 active_light_col = moonlit ? moon_col : sun_col;

    vec3 cloud_direct = sunlight_color
        * atmosphere_transmittance(
            max(active_light_dir.y, 0.02),
            clouds_params.geometry.x
        );
    cloud_direct = atmosphere_post_processing(cloud_direct) * active_light_col;

    float day_blend = smoothstep(-0.04, 0.04, sun_dir.y);
    float base_dir_scatter = mix(
        mix(0.04, 0.085, day_blend),
        0.025,
        rainStrength
    );
    float dir_scatter = base_dir_scatter
        * mix(0.85, 1.25, 0.5 + 0.5 * dot(ray_dir, active_light_dir))
        * smoothstep(-0.02, 0.15, active_light_dir.y);

    vec3 mist = sky_col * (rcp(tau) * mix(0.50, 0.85, rainStrength))
        + cloud_direct * (dir_scatter * rcp(tau));
    float mist_luma = dot(mist, luminance_weights_rec2020);
    return mix(vec3(mist_luma), mist, 0.45);
}

vec3 clouds_aerial_perspective(
    vec3 clouds_scattering,
    float clouds_transmittance,
    vec3 ray_origin,
    vec3 ray_end,
    vec3 ray_dir,
    vec3 clear_sky
) {
    vec3 segment = ray_end - ray_origin;
    float distance_to_entry = length(segment);
    if (distance_to_entry < 1.0) {
        return clouds_scattering;
    }

    bool outward = dot(ray_dir, ray_origin + ray_end) >= 0.0;
    vec3 start = outward ? ray_origin : ray_end;
    vec3 end = outward ? ray_end : ray_origin;
    vec3 dir = outward ? ray_dir : -ray_dir;
    vec3 t_start = atmosphere_transmittance(start, dir);
    vec3 t_end = atmosphere_transmittance(end, dir);
    vec3 air_transmittance = clamp01(t_start / max(t_end, vec3(1e-20)));

    float overcast = clouds_overcast_factor();
    // Above the cloud base the intervening air is clear Rayleigh atmosphere,
    // not under-cloud rain mist.
    float below_clouds = 1.0 - smoothstep(
        clouds_params.geometry.x - 150.0,
        clouds_params.geometry.x + 250.0,
        length(ray_origin)
    );
    float overcast_haze = clamp01(
        max(0.55 * smoothstep(0.55, 0.95, overcast), rainStrength)
    ) * below_clouds;
    vec3 overcast_mist
        = overcast_horizon_mist(sky_color, sun_color, moon_color, ray_dir);
    clear_sky = mix(
        clear_sky,
        overcast_mist,
        overcast_haze * mix(1.0, 0.9, time_sunrise + time_sunset)
    );
    air_transmittance
        = mix(air_transmittance, vec3(air_transmittance.x), 0.8 * overcast_haze);

    return mix(
        (1.0 - clouds_transmittance) * clear_sky,
        clouds_scattering,
        air_transmittance
    );
}

CloudsResult blend_layers(CloudsResult old, CloudsResult new) {
    bool new_in_front = new.apparent_distance < old.apparent_distance;

    vec4 scattering_behind = new_in_front ? old.scattering : new.scattering;
    vec4 scattering_in_front = new_in_front ? new.scattering : old.scattering;
    float transmittance_in_front
        = new_in_front ? new.transmittance : old.transmittance;

    return CloudsResult(
        scattering_in_front + transmittance_in_front * scattering_behind,
        old.transmittance * new.transmittance,
        min(old.apparent_distance, new.apparent_distance),
        new_in_front ? new.volumetric_front : old.volumetric_front
    );
}

#endif
