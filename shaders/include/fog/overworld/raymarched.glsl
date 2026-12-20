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

    float safe_vy = abs(world_dir.y) > 1e-6
        ? world_dir.y
        : (world_dir.y < 0.0 ? -1e-6 : 1e-6);
    float distance_to_lower_plane
        = (air_fog_volume_bottom - eyeAltitude) / safe_vy;
    float distance_to_upper_plane
        = (air_fog_volume_top - eyeAltitude) / safe_vy;
    float distance_to_volume_start, distance_to_volume_end;

    if (eyeAltitude < air_fog_volume_bottom) {
        // Below volume
        distance_to_volume_start = distance_to_lower_plane;
        distance_to_volume_end
            = world_dir.y < 0.0 ? -1.0 : distance_to_upper_plane;
    } else if (eyeAltitude < air_fog_volume_top) {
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

    float step_length = ray_length * rcp(float(step_count));

    vec3 world_step = world_dir * step_length;
    vec3 world_pos = world_start_pos
        + world_dir * (distance_to_volume_start + step_length * dither);

    vec3 shadow_step = shadow_dir * step_length;
    vec3 shadow_pos = shadow_start_pos
        + shadow_dir * (distance_to_volume_start + step_length * dither);

    vec3 transmittance = vec3(1.0);

    mat2x3 light_sun = mat2x3(0.0); // Rayleigh, mie
    mat2x3 light_sky = mat2x3(0.0); // Rayleigh, mie

    for (int i = 0; i < step_count;
         ++i, world_pos += world_step, shadow_pos += shadow_step) {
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

        vec2 density = air_fog_density(world_pos) * step_length;

        vec3 step_optical_depth
            = fog_params.rayleigh_scattering_coeff * density.x
            + fog_params.mie_extinction_coeff * density.y;
        vec3 step_transmittance = exp(-step_optical_depth);
        vec3 step_transmitted_fraction
            = (1.0 - step_transmittance) / max(step_optical_depth, eps);

        vec3 visible_scattering = step_transmitted_fraction * transmittance;

#if defined CLOUD_SHADOWS && !defined PROGRAM_DEFERRED0
        float step_cloud_shadow
            = get_cloud_shadows_fast(colortex8, world_pos - cameraPosition);
#else
        const float step_cloud_shadow = 1.0;
#endif
        vec2 sun_am = air_fog_sun_airmass(world_pos.y, light_dir.y);
        vec3 sun_fog_trans = exp(
            -0.75 * (fog_params.rayleigh_scattering_coeff * sun_am.x
                     + fog_params.mie_extinction_coeff * sun_am.y)
        );
        vec3 step_sun_vis = visible_scattering * shadow * step_cloud_shadow * sun_fog_trans;

        light_sun[0] += step_sun_vis * density.x;
        light_sun[1] += step_sun_vis * density.y;
        light_sky[0] += visible_scattering * density.x;
        light_sky[1] += visible_scattering * density.y;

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

    scattering *= clamp01(1.0 - blindness - darknessFactor);

    // Gently brighten clear-sky twilight fog (disabled in rain)
    float evening_glow
        = 0.75 * (1.0 - rainStrength)
        * linear_step(0.05, 1.0, exp(-300.0 * sqr(sun_dir.y + 0.02)));
    scattering += scattering * evening_glow;

    return mat2x3(scattering, transmittance);
}

#endif // INCLUDE_FOG_AIR_FOG_VL
