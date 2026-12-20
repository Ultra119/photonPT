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
    return 0.68 * henyey_greenstein_phase(cos_theta, 0.74)
        + 0.09 * henyey_greenstein_phase(cos_theta, 0.92)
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
    // tops, crisp silver lining, and directional cauliflower lobe contrast)
    float oct0 = 1.48 * exp(-optical_depth) * phase.x * powder;
    float oct1 = 0.78 * exp(-0.50 * optical_depth) * phase.y * mix(1.0, powder, 0.50);
    float top_albedo = 0.42 * exp(-0.92 * optical_depth) * isotropic_phase * powder;
    // Luminous liquid-water multi-scattering: keeps shadowed cloud interiors
    // clean and airy instead of dark charcoal soot while preserving strong
    // sunlit-vs-shadow separation across every cauliflower dome.
    float oct2 = 0.25 * exp(-0.16 * optical_depth) * phase.z;
    float diffuse = 0.34 * exp(-(1.0 - albedo) * optical_depth)
        / (1.0 + 0.16 * optical_depth) * isotropic_phase;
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

// Analytic under-cloud horizon mist fallback (used on frame 0 and offline
// renders without colortex4). Attenuates direct sun scatter strongly through
// thick overcast decks so rainy sunsets stay naturally neutral instead of orange.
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
        ) * active_light_col;

    float overcast = clouds_overcast_factor();
    float deck_direct_trans = exp(-4.5 * overcast);
    float day_blend = smoothstep(-0.04, 0.04, sun_dir.y);
    float dir_scatter = mix(0.03, 0.06, day_blend) * deck_direct_trans
        * mix(0.85, 1.25, 0.5 + 0.5 * dot(ray_dir, active_light_dir))
        * smoothstep(-0.02, 0.15, active_light_dir.y);

    float sky_trans = mix(0.65, 0.35, rainStrength);
    return max0(
        sky_col * (rcp(tau) * sky_trans)
        + cloud_direct * (dir_scatter * rcp(tau))
    );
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

    float min_altitude;
    vec2 airmass = atmosphere_segment_airmass(
        ray_origin, ray_dir, distance_to_entry, min_altitude
    );
    vec3 air_transmittance = clamp01(
        exp(-air_extinction_coefficients * airmass.xyx)
    );

    vec3 aerial_sky;
#if defined ATMOSPHERE_SCATTERING_LUT
    // The background sky LUT is precomputed at sea level, where low-altitude
    // Mie haze (H = 1.25 km) and long sea-level horizon paths produce a warm
    // yellow/peach horizon glow. When the entire segment stays above the
    // boundary layer (min_altitude > 0), Mie density drops exponentially with
    // min_altitude and Rayleigh airlight is cleaner than the sea-level horizon.
    if (min_altitude > 50.0) {
        float alt_t = smoothstep(50.0, 400.0, min_altitude);
        float mie_alt = mix(1.0, exp(-min_altitude * rcp(air_scale_heights.y)), alt_t);
        float mu_lift = 0.09 * (1.0 - exp(-min_altitude * rcp(3500.0)))
            * (1.0 - smoothstep(0.05, 0.35, ray_dir.y)) * alt_t;
        aerial_sky = atmosphere_scattering_scaled(
            ray_dir,
            sun_color,
            sun_dir,
            moon_color,
            moon_dir,
            /* use_klein_nishina_phase */ false,
            mie_alt,
            mu_lift
        );
    } else
#endif
    {
#if defined PROGRAM_DEFERRED1 && defined ATMOSPHERE_SCATTERING_LUT
        // Evaluate clear-sky airlight only on cloud hits so d1_clouds does not
        // hold a vec3 clear_sky live across the volumetric raymarch.
        aerial_sky = atmosphere_scattering(
            ray_dir,
            sun_color,
            sun_dir,
            moon_color,
            moon_dir,
            /* use_klein_nishina_phase */ false
        );
#else
        aerial_sky = clear_sky;
#endif
    }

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
#if defined CLOUDS_USE_SKY_MAP_HORIZON
    vec3 overcast_mist = texelFetch(colortex4, ivec2(191, 3), 0).rgb;
    if (any(isnan(overcast_mist)) || any(isinf(overcast_mist))
        || max_of(overcast_mist) <= 1e-6) {
        overcast_mist = overcast_horizon_mist(sky_color, sun_color, moon_color, ray_dir);
    }
#else
    vec3 overcast_mist
        = overcast_horizon_mist(sky_color, sun_color, moon_color, ray_dir);
#endif
    aerial_sky = mix(aerial_sky, overcast_mist, overcast_haze);
    air_transmittance
        = mix(air_transmittance, vec3(air_transmittance.x), 0.8 * overcast_haze);

    return mix(
        (1.0 - clouds_transmittance) * aerial_sky,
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
