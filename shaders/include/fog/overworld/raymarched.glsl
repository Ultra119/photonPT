#if !defined INCLUDE_FOG_AIR_FOG_VL
#define INCLUDE_FOG_AIR_FOG_VL

#include "/include/fog/overworld/constants.glsl"
#include "/include/fog/overworld/lighting.glsl"
#include "/include/lighting/cloud_shadows.glsl"
#include "/include/lighting/shadows/distortion.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/sky/atmosphere.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"

vec2 air_fog_density(vec3 world_pos) {
    const vec2 mul = -rcp(air_fog_falloff_half_life);
    const vec2 add = -mul * air_fog_falloff_start;

    vec2 density = exp2(min(world_pos.y * mul + add, 0.0));

    // fade away below sea level
    density *= linear_step(air_fog_volume_bottom, SEA_LEVEL, world_pos.y);

#ifdef AIR_FOG_CLOUDY_NOISE
    const vec3 wind = 0.0003 * vec3(1.0, 0.0, 0.7);

    float noise
        = texture(noisetex, 0.001 * world_pos.xz + wind.xz * frameTimeCounter)
              .w;

    density.y *= 4.0 * sqr(noise);
#endif

    return density * (0.5 * OVERWORLD_FOG_INTENSITY);
}

// Exact vertical airmass over [y0, y1] to avoid Mie aliasing on long steps.
vec2 air_fog_segment_airmass(float y0, float y1, float step_len, vec3 world_pos) {
    const vec2 mul = -rcp(air_fog_falloff_half_life);
    const vec2 add = -mul * air_fog_falloff_start;
    const vec2 H = air_fog_falloff_half_life * rcp(log(2.0));

    float y_lo = min(y0, y1);
    float y_hi = max(y0, y1);
    float dy = y_hi - y_lo;

    vec2 avg_density;
    if (dy < 1e-4) {
        avg_density = exp2(min(0.5 * (y0 + y1) * mul + add, 0.0));
    } else {
        vec2 below = clamp(air_fog_falloff_start - y_lo, 0.0, dy);
        vec2 ya = max(vec2(y_lo), air_fog_falloff_start);
        vec2 yb = max(vec2(y_hi), air_fog_falloff_start);
        vec2 above = (exp2(ya * mul + add) - exp2(yb * mul + add)) * H;
        avg_density = clamp((below + above) * rcp(dy), vec2(0.0), vec2(1.0));
    }

    float sea_fade = 0.5 * (
        linear_step(air_fog_volume_bottom, SEA_LEVEL, y0)
        + linear_step(air_fog_volume_bottom, SEA_LEVEL, y1)
    );
    avg_density *= sea_fade;

#ifdef AIR_FOG_CLOUDY_NOISE
    const vec3 wind = 0.0003 * vec3(1.0, 0.0, 0.7);

    float noise
        = texture(noisetex, 0.001 * world_pos.xz + wind.xz * frameTimeCounter)
              .w;

    avg_density.y *= 4.0 * sqr(noise);
#endif

    return avg_density * (0.5 * OVERWORLD_FOG_INTENSITY * step_len);
}

vec2 air_fog_sun_airmass(float y, float mu_light) {
    const vec2 H = air_fog_falloff_half_life * rcp(log(2.0));
    vec2 below = max0(air_fog_falloff_start - y);
    vec2 above = max0(y - air_fog_falloff_start);
    vec2 col = (below + H * exp2(-above * rcp(air_fog_falloff_half_life)))
        * (0.5 * OVERWORLD_FOG_INTENSITY);
    return col * rcp(max(mu_light, 0.04));
}

mat2x3 raymarch_air_fog(
    vec3 world_start_pos,
    vec3 world_end_pos,
    bool sky,
    float skylight,
    float dither
) {
    vec3 world_dir = world_end_pos - world_start_pos;

    float length_sq = length_squared(world_dir);
    float norm = inversesqrt(length_sq);
    float ray_length = length_sq * norm;
    world_dir *= norm;

    vec3 shadow_start_pos
        = transform(shadowModelView, world_start_pos - cameraPosition);
    shadow_start_pos = project_ortho(shadowProjection, shadow_start_pos);

    vec3 shadow_dir = mat3(shadowModelView) * world_dir;
    shadow_dir = diagonal(shadowProjection).xyz * shadow_dir;

    float cloud_base_y = SEA_LEVEL + CLOUDS_VOLUMETRIC_ALTITUDE * rcp(CLOUDS_SCALE);
    float volume_top = max(air_fog_volume_top, cloud_base_y + 24.0);

    float safe_vy = abs(world_dir.y) > 1e-6
        ? world_dir.y
        : (world_dir.y < 0.0 ? -1e-6 : 1e-6);
    float distance_to_lower_plane
        = (air_fog_volume_bottom - eyeAltitude) / safe_vy;
    float distance_to_upper_plane
        = (volume_top - eyeAltitude) / safe_vy;
    float distance_to_volume_start, distance_to_volume_end;

    if (eyeAltitude < air_fog_volume_bottom) {
        // Below volume
        distance_to_volume_start = distance_to_lower_plane;
        distance_to_volume_end
            = world_dir.y < 0.0 ? -1.0 : distance_to_upper_plane;
    } else if (eyeAltitude < volume_top) {
        // Inside volume
        distance_to_volume_start = 0.0;
        distance_to_volume_end = world_dir.y < 0.0
            ? distance_to_lower_plane
            : distance_to_upper_plane;
    } else {
        // Above volume
        distance_to_volume_start = distance_to_upper_plane;
        distance_to_volume_end
            = world_dir.y < 0.0 ? distance_to_lower_plane : -1.0;
    }

#ifdef LOD_MOD_ACTIVE
    float fog_end = float(lod_render_distance);
#else
    float fog_end = far;
#endif

    float max_dist = sky ? fog_end : min(ray_length, fog_end);
    distance_to_volume_start = max0(distance_to_volume_start);
    distance_to_volume_end = min(distance_to_volume_end, max_dist);
    if (distance_to_volume_end <= distance_to_volume_start) {
        return mat2x3(vec3(0.0), vec3(1.0));
    }

    ray_length = distance_to_volume_end - distance_to_volume_start;

    uint step_count = uint(
        float(air_fog_min_step_count) + air_fog_step_count_growth * ray_length
    );
    step_count = min(step_count, air_fog_max_step_count);
    float inv_steps = rcp(float(step_count));

    vec3 transmittance = vec3(1.0);

    mat2x3 light_sun = mat2x3(0.0); // Rayleigh, mie
    mat2x3 light_sky = mat2x3(0.0); // Rayleigh, mie

#if defined CLOUD_SHADOWS && !defined PROGRAM_DEFERRED0
    // Subtle upper-air shafts near sunset and in humid weather.
    float sunset_shaft = linear_step(0.0, 0.9, exp(-110.0 * sqr(sun_dir.y - 0.05)))
        * smoothstep(-0.01, 0.03, sun_dir.y);
    float humid_shaft = clamp01(0.60 * wetness + 0.35 * rainStrength);
    float shaft_amount = clamp01(
        max(sunset_shaft, humid_shaft) + 0.35 * sunset_shaft * humid_shaft
    ) * (1.0 - 0.65 * rainStrength) * smoothstep(0.005, 0.03, light_dir.y);
    vec3 shaft_sun = vec3(0.0);
#endif

    for (uint i = 0u; i < step_count; ++i) {
        // Quadratic step schedule: dense near camera, wider over distant LoD.
        float u0 = float(i) * inv_steps;
        float u1 = float(i + 1u) * inv_steps;
        float t0 = ray_length * (0.30 * u0 + 0.70 * u0 * u0);
        float t1 = ray_length * (0.30 * u1 + 0.70 * u1 * u1);
        float step_length = t1 - t0;
        float t_sample = mix(t0, t1, dither);
        float d_sample = distance_to_volume_start + t_sample;

        vec3 world_pos = world_start_pos + world_dir * d_sample;
        vec3 shadow_pos = shadow_start_pos + shadow_dir * d_sample;
        vec3 shadow_screen_pos = distort_shadow_space(shadow_pos) * 0.5 + 0.5;

#ifndef PROGRAM_DEFERRED0
        bool in_shadow_map = clamp01(shadow_screen_pos) == shadow_screen_pos;
        float opaque_shadow
            = in_shadow_map ? texture(shadowtex1, shadow_screen_pos) : 1.0;

// Colored light shafts need the shadow color buffer
#if defined AIR_FOG_COLORED_LIGHT_SHAFTS && defined SHADOW_COLOR
        vec3 shadow = vec3(opaque_shadow);
        if (in_shadow_map && opaque_shadow > eps) {
            int shadow_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
            ivec2 shadow_texel = clamp(
                ivec2(shadow_screen_pos.xy * float(shadow_res)),
                ivec2(0),
                ivec2(shadow_res - 1)
            );
            float depth0 = texelFetch(shadowtex0, shadow_texel, 0).x;
            vec4 sc = texelFetch(shadowcolor0, shadow_texel, 0);
            vec3 color = clamp01(sc.rgb * 4.0);
            // Ignore water absorption encoding (sc.a > 0.5) in air light shafts.
            float color_weight = step(depth0, shadow_screen_pos.z)
                * step(eps, max_of(color)) * step(sc.a, 0.5);

            color = color * color_weight + (1.0 - color_weight);
            shadow *= color;
        }
#else
        float shadow = opaque_shadow;
#endif
#else
#define shadow 1.0
#endif

        float y0 = world_start_pos.y + world_dir.y * (distance_to_volume_start + t0);
        float y1 = world_start_pos.y + world_dir.y * (distance_to_volume_start + t1);
        vec2 density = air_fog_segment_airmass(y0, y1, step_length, world_pos);

        vec3 step_optical_depth
            = fog_params.rayleigh_scattering_coeff * density.x
            + fog_params.mie_extinction_coeff * density.y;
        vec3 step_transmittance = exp(-step_optical_depth);
        vec3 step_transmitted_fraction
            = (1.0 - step_transmittance) / max(step_optical_depth, eps);

        vec3 visible_scattering = step_transmitted_fraction * transmittance;

#if defined CLOUD_SHADOWS && !defined PROGRAM_DEFERRED0
        // Two stratified taps on wide sky steps to suppress 2x2 shadow grain.
        float step_cloud_shadow;
        if (sky && step_length > 48.0) {
            float d_a = distance_to_volume_start + mix(t0, t1, 0.25 + 0.5 * dither);
            float d_b = distance_to_volume_start + mix(t0, t1, fract(dither + 0.5) * 0.5 + 0.25);
            vec3 pos_a = world_start_pos + world_dir * d_a - cameraPosition;
            vec3 pos_b = world_start_pos + world_dir * d_b - cameraPosition;
            step_cloud_shadow = 0.5 * (
                get_cloud_shadows_fast(colortex8, pos_a)
                + get_cloud_shadows_fast(colortex8, pos_b)
            );
        } else {
            step_cloud_shadow
                = get_cloud_shadows_fast(colortex8, world_pos - cameraPosition);
        }
#else
        const float step_cloud_shadow = 1.0;
#endif
        float y_mid = 0.5 * (y0 + y1);
        vec2 sun_am = air_fog_sun_airmass(y_mid, light_dir.y);
        vec3 sun_fog_trans = exp(
            -0.75 * (fog_params.rayleigh_scattering_coeff * sun_am.x
                     + fog_params.mie_extinction_coeff * sun_am.y)
        );
        vec3 step_sun_vis = visible_scattering * shadow * step_cloud_shadow * sun_fog_trans;

        light_sun[0] += step_sun_vis * density.x;
        light_sun[1] += step_sun_vis * density.y;
        light_sky[0] += visible_scattering * density.x;
        light_sky[1] += visible_scattering * density.y;

#if defined CLOUD_SHADOWS && !defined PROGRAM_DEFERRED0
        if (shaft_amount > eps) {
            float shaft_alt
                = linear_step(SEA_LEVEL + 24.0, SEA_LEVEL + 80.0, y_mid)
                * (1.0 - smoothstep(cloud_base_y - 48.0, cloud_base_y, y_mid));
            float shaft_dist = smoothstep(48.0, 200.0, d_sample)
                * exp(-0.0006 * d_sample);
            shaft_sun += step_sun_vis * (shaft_alt * shaft_dist * step_length);
        }
#endif

        transmittance *= step_transmittance;
    }

    light_sun[0] *= fog_params.rayleigh_scattering_coeff;
    light_sun[1] *= fog_params.mie_scattering_coeff;
    light_sky[0] *= fog_params.rayleigh_scattering_coeff;
    light_sky[1] *= fog_params.mie_scattering_coeff;

    if (!sky) {
        // Skylight falloff
        light_sky[0] *= max(skylight, eye_skylight);
        light_sky[1] *= max(skylight, eye_skylight);
    }

    float LoV = dot(world_dir, light_dir);
    float mie_phase = 0.7 * henyey_greenstein_phase(LoV, 0.5)
        + 0.3 * henyey_greenstein_phase(LoV, -0.2);

    /*
    // Single scattering
    vec3 scattering  = light_color * (light_sun * vec2(isotropic_phase,
    mie_phase)); scattering += ambient_color * (light_sky *
    vec2(isotropic_phase));
    /*/
    // Multiple scattering
    vec3 scattering = vec3(0.0);
    float scatter_amount = 1.0;
    float anisotropy = 1.0;

    scattering += 2.0 * light_sky * vec2(isotropic_phase)
        * air_fog_ambient_color();

    for (int i = 0; i < 4; ++i) {
        float mie_phase = 0.7 * henyey_greenstein_phase(LoV, 0.5 * anisotropy)
            + 0.3 * henyey_greenstein_phase(LoV, -0.2 * anisotropy);

        scattering += scatter_amount
            * (light_sun * vec2(isotropic_phase, mie_phase)) * light_color;

        scatter_amount *= 0.5;
        anisotropy *= 0.7;
    }
    //*/

#if defined CLOUD_SHADOWS && !defined PROGRAM_DEFERRED0
    if (shaft_amount > eps) {
        float shaft_phase = min(henyey_greenstein_phase(LoV, 0.84), 3.0);
        float shaft_coeff = 0.000030 * shaft_amount * OVERWORLD_FOG_INTENSITY
            * AIR_FOG_MIE_INTENSITY;
        scattering += shaft_sun * (shaft_coeff * shaft_phase) * light_color;
    }
#endif

    scattering *= clamp01(1.0 - blindness - darknessFactor);

    // Gently brighten clear-sky twilight fog (disabled in rain)
    float evening_glow
        = 0.75 * (1.0 - rainStrength)
        * linear_step(0.05, 1.0, exp(-300.0 * sqr(sun_dir.y + 0.02)));
    scattering += scattering * evening_glow;

    return mat2x3(scattering, transmittance);
}

#endif // INCLUDE_FOG_AIR_FOG_VL
