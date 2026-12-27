#if !defined INCLUDE_SKY_CLOUDS_COMMON
#define INCLUDE_SKY_CLOUDS_COMMON

#include "/include/sky/atmosphere.glsl"
#include "/include/sky/horizon.glsl"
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

// Keep neighbouring pixels on the same blue-noise slice but vary its phase
// between tiles. The offset stays fixed over the temporal R1/R2 sequence.
ivec2 cloud_seed_texel(ivec2 pixel) {
    ivec2 tile = pixel >> 6;
    ivec2 shift = tile.x * ivec2(17, 11) + tile.y * ivec2(29, -18);
    return (pixel + shift) & 63;
}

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

// Jendersie & d'Eon (2023) HG + Draine Mie phase evaluated across 4 Wrenninge
// scattering octaves (eccentricity decay c = 0.50 per octave). Call once per
// ray outside the march loop.
vec4 clouds_phase_octaves(float cos_theta, float droplet_diameter_um) {
    vec4 p = mie_hg_draine_params(droplet_diameter_um);
    // Clamp forward diffraction spike to emulate solar-disc convolution (~3.6 sr^-1
    // ~ 45x isotropic: crisp glowing silver lining without checkerboard fireflies).
    float ph0 = mie_hg_draine_phase(cos_theta, p, 3.6);
    // Octave 1 (c = 0.52): broad forward/side multiple scattering
    vec4 p1 = vec4(p.x * 0.52, p.y * 0.52, p.z * 0.50, p.w);
    float ph1 = mie_hg_draine_phase(cos_theta, p1, 3.6);
    // Octave 2 (c^2 = 0.26): softer anisotropic fill
    vec4 p2 = vec4(p.x * 0.26, p.y * 0.26, p.z * 0.25, p.w);
    float ph2 = mie_hg_draine_phase(cos_theta, p2, 3.6);
    // Octave 3 (c^3 = 0.11): near-isotropic deep body scattering
    float ph3 = henyey_greenstein_phase_safe(cos_theta, p.x * 0.11);
    return vec4(ph0, ph1, ph2, ph3);
}

// Ice-crystal Mie/HG+Draine phase for high cirrus & cirrostratus, with optional
// sharp-inside 22-degree hexagonal-plate halo (reference: cirrus/render.wgsl.ts).
vec4 clouds_phase_ice_octaves(float cos_theta, float halo_strength) {
    vec4 oct = clouds_phase_octaves(cos_theta, 18.0);
    if (halo_strength > 0.01) {
        float da = fast_acos(clamp(cos_theta, -1.0, 1.0)) - 0.3840; // 22 deg
        float width = da > 0.0 ? 0.00065 : 0.00005;
        oct.x += halo_strength * 0.14 * exp(-(da * da) / width);
    }
    return oct;
}

// Scattering helpers retained for upper planar layers (altocumulus/cirrus).
const float cloud_wren_a = 0.34;
const float cloud_wren_b = 0.72;
const float cloud_ms_w = 0.4;
const float cloud_diff_w = 1.05;
const float cloud_diff_k = 0.05;

#ifdef ATMOSPHERE_SCATTERING_LUT
// Upper-hemisphere mean sky radiance seen by escaping cloud paths (weighted
// toward zenith escape: w = 0.32 + 0.68 * z). Matches GPU Path Tracer sky energy.
vec3 atmosphere_cloud_sky_radiance(
    vec3 sun_col,
    vec3 s_dir,
    vec3 moon_col,
    vec3 m_dir
) {
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    const int N = 128;
    for (int i = 0; i < N; ++i) {
        float z = (float(i) + 0.5) / float(N);
        float a = float(i) * 2.39996323;
        vec3 d = vec3(vec2(cos(a), sin(a)) * sqrt(max(0.0, 1.0 - z * z)), z).xzy;
        vec3 L = atmosphere_scattering(d, sun_col, s_dir, moon_col, m_dir, false);
        float w = 0.32 + 0.68 * z;
        sum += L * w;
        wsum += w;
    }
    return sum / wsum;
}
#endif

// Four scattering orders followed by an approximate diffusion tail.
vec2 clouds_scattering_direct(
    float optical_depth,
    vec4 phase_octaves,
    float albedo,
    float powder
) {
    float a = cloud_wren_a; // contribution attenuation (strictly a <= b)
    float b = cloud_wren_b; // extinction attenuation
    float ms_w = cloud_ms_w;
    float diff_w = cloud_diff_w;

    float a2 = albedo * albedo;
    float a3 = a2 * albedo;
    float a4 = a2 * a2;

    float oct0 = albedo * exp(-optical_depth) * phase_octaves.x * powder;

    float tau1 = optical_depth * b;
    float tau2 = tau1 * b;
    float tau3 = tau2 * b;
    float oct1 = (a * a2) * exp(-tau1) * phase_octaves.y * mix(1.0, powder, 0.30);
    float oct2 = (a * a * a3) * exp(-tau2) * phase_octaves.z;
    float oct3 = (a * a * a * a4) * exp(-tau3) * phase_octaves.w;

    // Two-stream similarity diffusion tail for orders >> 4
    float kappa_abs = sqrt(max0(0.45 * (1.0 - albedo)));
    float diffuse = a4 * diff_w * isotropic_phase
        * exp(-kappa_abs * optical_depth)
        * rcp(1.0 + cloud_diff_k * optical_depth);

    return vec2(oct0, (oct1 + oct2 + oct3) * ms_w + diffuse);
}

// Two-stream diffuse multi-scattered ambient transmittance (lighting.wgsl.ts H3):
// smooth, blotch-free vertical transfer of upper-hemisphere sky light and
// lower-hemisphere ground bounce into cloud bodies.
float clouds_ambient_transfer(float optical_depth, float albedo) {
    float abs_atten = exp(-(1.0 - albedo) * optical_depth * 3.0);
    return albedo * isotropic_phase * abs_atten * rcp(1.0 + 0.52 * optical_depth);
}

float clouds_overcast_factor() {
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

vec3 clouds_aerial_perspective_ex(
    vec3 clouds_scattering,
    float clouds_transmittance,
    vec3 ray_origin,
    vec3 ray_end,
    vec3 ray_dir,
    vec3 clear_sky,
    out vec3 out_air_transmittance,
    out vec3 out_aerial_sky
) {
#if defined PROGRAM_DEFERRED1 && defined ATMOSPHERE_SCATTERING_LUT
    vec3 aerial_sky = atmosphere_scattering(
        ray_dir,
        sun_color,
        sun_dir,
        moon_color,
        moon_dir,
        /* use_klein_nishina_phase */ false
    );
#else
    vec3 aerial_sky = clear_sky;
#endif
    vec3 segment = ray_end - ray_origin;
    float distance_to_entry = length(segment);
    if (distance_to_entry < 1.0) {
        out_air_transmittance = vec3(1.0);
        out_aerial_sky = aerial_sky;
        return clouds_scattering;
    }

    float min_altitude;
    vec2 airmass = atmosphere_segment_airmass(
        ray_origin, ray_dir, distance_to_entry, min_altitude
    );
    vec3 air_transmittance = clamp01(
        exp(-air_extinction_coefficients * airmass.xyx)
    );

    float tangent = smoothstep(4.0e4, 1.0e5, distance_to_entry);

    float overcast = clouds_overcast_factor();
    // Above the cloud base the intervening air is clear Rayleigh atmosphere,
    // not under-cloud rain mist.
    float below_clouds = 1.0 - smoothstep(
        clouds_params.geometry.x - 150.0,
        clouds_params.geometry.x + 250.0,
        length(ray_origin)
    );
    float overcast_haze = clamp01(
        max(smoothstep(0.50, 0.85, overcast), rainStrength)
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

    // Moist air below a deck loses contrast faster than clear Rayleigh air.
    air_transmittance *= exp(-distance_to_entry * (0.000046 * overcast_haze));
    // At the planetary tangent the ground test rejects the entire shell.
    air_transmittance *= 1.0 - tangent;
    out_air_transmittance = air_transmittance;
    out_aerial_sky = aerial_sky;
    vec3 airlight = (1.0 - air_transmittance) * aerial_sky;
    return (1.0 - clouds_transmittance) * airlight + clouds_scattering * air_transmittance;
}

vec3 clouds_aerial_perspective(
    vec3 clouds_scattering,
    float clouds_transmittance,
    vec3 ray_origin,
    vec3 ray_end,
    vec3 ray_dir,
    vec3 clear_sky
) {
    vec3 unused_tr, unused_sky;
    return clouds_aerial_perspective_ex(
        clouds_scattering,
        clouds_transmittance,
        ray_origin,
        ray_end,
        ray_dir,
        clear_sky,
        unused_tr,
        unused_sky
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
