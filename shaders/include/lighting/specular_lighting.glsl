#if !defined INCLUDE_LIGHTING_SPECULAR_LIGHTING
#define INCLUDE_LIGHTING_SPECULAR_LIGHTING

#include "/include/lighting/bsdf.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/raytracer.glsl"
#include "/include/sky/projection.glsl"
#include "/include/surface/material.glsl"
#include "/include/utility/bicubic.glsl"
#include "/include/utility/dithering.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/sampling.glsl"
#include "/include/utility/space_conversion.glsl"

#if defined WORLD_OVERWORLD
#include "/include/fog/overworld/analytic.glsl"
#endif
#if defined VL && !defined FROXEL_NO_SSBO && (__VERSION__ >= 430)
#include "/include/fog/froxel_fog.glsl"
#endif

// ----------------------
//   Specular Highlight
// ----------------------

// GGX spherical area light approximation from Horizon: Zero Dawn
// https://www.guerrilla-games.com/read/decima-engine-advances-in-lighting-and-aa
float get_NoH_squared(float NoL, float NoV, float LoV, float light_radius) {
    float radius_cos = cos(light_radius);
    float radius_tan = tan(light_radius);

    // Early out if R falls within the disc​
    float RoL = 2.0 * NoL * NoV - LoV;
    if (RoL >= radius_cos) {
        return 1.0;
    }

    float r_over_length_t
        = radius_cos * radius_tan * inversesqrt(1.0 - RoL * RoL);
    float not_r = r_over_length_t * (NoV - RoL * NoL);
    float vot_r = r_over_length_t * (2.0 * NoV * NoV - 1.0 - RoL * LoV);

    // Calculate dot(cross(N, L), V). This could already be calculated and
    // available.​
    float triple = sqrt(
        clamp01(1.0 - NoL * NoL - NoV * NoV - LoV * LoV + 2.0 * NoL * NoV * LoV)
    );

    // Do one Newton iteration to improve the bent light Direction​
    float NoB_r = r_over_length_t * triple,
          VoB_r = r_over_length_t * (2.0 * triple * NoV);
    float NoL_vt_r = NoL * radius_cos + NoV + not_r,
          LoV_vt_r = LoV * radius_cos + 1.0 + vot_r;
    float p = NoB_r * LoV_vt_r, q = NoL_vt_r * LoV_vt_r, s = VoB_r * NoL_vt_r;
    float x_num = q * (-0.5 * p + 0.25 * VoB_r * NoL_vt_r);
    float x_denom = p * p + s * ((s - 2.0 * p))
        + NoL_vt_r
            * ((NoL * radius_cos + NoV) * LoV_vt_r * LoV_vt_r
               + q * (-0.5 * (LoV_vt_r + LoV * radius_cos) - 0.5));
    float two_x_1 = 2.0 * x_num / (x_denom * x_denom + x_num * x_num);
    float sin_theta = two_x_1 * x_denom;
    float cos_theta = 1.0 - two_x_1 * x_num;
    not_r
        = cos_theta * not_r + sin_theta * NoB_r; // use new T to update not_r​
    vot_r
        = cos_theta * vot_r + sin_theta * VoB_r; // use new T to update vot_r​

    // Calculate (N.H)^2 based on the bent light direction​
    float new_NoL = NoL * radius_cos + not_r;
    float new_LoV = LoV * radius_cos + vot_r;
    float NoH = NoV + new_NoL;
    float HoH = 2.0 * new_LoV + 2.0;

    return clamp01(NoH * NoH / HoH);
}

vec3 get_specular_highlight(
    Material material,
    float NoL,
    float NoV,
    float NoH,
    float LoV,
    float LoH
) {
    const float specular_max_value
        = 12.0; // Maximum value imposed on specular highlight to prevent it from
                // overloading bloom while preserving crisp realistic sun glints

#if defined WORLD_OVERWORLD
    const float sun_angular_radius = SUN_ANGULAR_RADIUS * degree;
    const float moon_angular_radius = MOON_ANGULAR_RADIUS * degree;
    float light_radius
        = (sunAngle < 0.5) ? sun_angular_radius : moon_angular_radius;

    // No specular highlight on a new moon
    if (sunAngle > 0.5 && moonPhase == 4) {
        return vec3(0.0);
    }
#else
    const float light_radius = SUN_ANGULAR_RADIUS * degree;
#endif

    if (NoL <= eps) {
        return vec3(0.0);
    }

    vec3 fresnel;
    if (material.is_hardcoded_metal) {
        fresnel = fresnel_lazanyi_2019(LoH, material.f0, material.f82);
    } else if (material.metalness > eps) {
        vec3 f_met = fresnel_schlick(LoH, material.f0);
        vec3 f_die = fresnel_dielectric(LoH, material.f0.x);
        fresnel = mix(f_die, f_met, material.metalness);
    } else {
        fresnel = fresnel_dielectric(LoH, material.f0.x);
    }

    if (all(lessThan(fresnel, vec3(1e-2)))) {
        return vec3(0.0);
    }

    vec3 albedo_tint
        = mix(vec3(1.0), material.albedo, float(material.is_hardcoded_metal));

    float NoH_squared = get_NoH_squared(NoL, NoV, LoV, light_radius);
    float alpha_squared = material.roughness * material.roughness;

    float d = distribution_ggx(NoH_squared, alpha_squared);
    float v = v2_smith_ggx(max(NoL, 1e-2), max(NoV, 1e-2), alpha_squared);

    vec3 ms_comp = get_specular_multiscatter_compensation(material.f0, material.roughness, NoV);
    return min((NoL * d * v) * fresnel * albedo_tint * ms_comp, vec3(specular_max_value));
}

// ------------------------
//   Specular Reflections
// ------------------------

vec3 get_sky_reflection(vec3 ray_dir, float skylight) {
#if defined WORLD_OVERWORLD
    float skylight_falloff = pow12(linear_step(0.0, 0.75, skylight));
    return bicubic_filter(colortex4, project_sky(ray_dir)).rgb
        * skylight_falloff;
#else
    return texture(colortex4, project_sky(ray_dir)).rgb;
#endif
}

vec3 get_underwater_reflection_fallback(vec3 ray_dir, float skylight, float cloud_shadows) {
    const vec3 absorption_coeff = vec3(
        WATER_ABSORPTION_R_UNDERWATER,
        WATER_ABSORPTION_G_UNDERWATER,
        WATER_ABSORPTION_B_UNDERWATER
    ) * rec709_to_working_color;
    const vec3 scattering_coeff = vec3(WATER_SCATTERING_UNDERWATER);
    const vec3 extinction_coeff = absorption_coeff + scattering_coeff;

    vec3 scattering_albedo = scattering_coeff / max(extinction_coeff, vec3(eps));
    vec3 ms_factor = 0.84 * scattering_albedo;
    vec3 ms_scale = 1.0 + ms_factor / max(vec3(1.0) - ms_factor, vec3(eps));

#if defined WORLD_OVERWORLD
    vec3 uw_ambient = texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * pi;
#else
    vec3 uw_ambient = ambient_color;
#endif
    vec3 uw_light = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
    uw_light *= cloud_shadows;
#endif

    float LoV = dot(ray_dir, light_dir);
    float phase = 0.7 * henyey_greenstein_phase(LoV, 0.45) + 0.3 * isotropic_phase;
    // Grazing downward rays travel through bright sunlit upper water; steeper
    // downward rays look into darker deep water, giving wave ripples realistic
    // silvery-cyan contrast across the TIR mirror.
    float grazing = clamp01(1.0 + ray_dir.y);
    float depth_gradient = mix(0.28, 1.35, sqr(grazing));
    vec3 sun_atten = exp(-extinction_coeff * mix(16.0, 2.5, grazing));

    vec3 direct = uw_light * sun_atten * phase * smoothstep(0.0, 0.25, skylight);
    vec3 ambient = uw_ambient * (skylight * isotropic_phase);

    return max0((direct + ambient) * scattering_albedo * ms_scale * depth_gradient);
}

vec3 trace_specular_ray(
    vec3 screen_pos,
    vec3 view_pos,
    vec3 world_pos,
    vec3 ray_dir,
    float dither,
    float skylight,
    float cloud_shadows,
    uint intersection_step_count,
    uint refinement_step_count,
    bool underwater_tir
) {
    vec3 view_dir = mat3(gbufferModelView) * ray_dir;

#ifdef ENVIRONMENT_REFLECTIONS
    vec3 hit_pos;
    bool hit = raymarch_depth_buffer(
        screen_pos,
        view_pos,
        view_dir,
        dither,
        intersection_step_count,
        refinement_step_count,
        hit_pos
    );
#else
    const bool hit = false;
    const vec3 hit_pos = vec3(0.0);
#endif

    if (hit) {
        float border_attenuation_factor
            = mix(0.01, eps, pow4(clamp01(1.0 - gbufferModelViewInverse[2].y)));
        float border_attenuation = (hit_pos.x * hit_pos.y - hit_pos.x)
            * (hit_pos.x * hit_pos.y - hit_pos.y);
        border_attenuation = dampen(
            linear_step(0.0, border_attenuation_factor, border_attenuation)
        );

        vec3 hit_pos_view = screen_to_view_space(
            SSRT_PROJECTION_MATRIX_INVERSE,
            hit_pos,
            true
        );
        vec3 hit_pos_scene = view_to_scene_space(hit_pos_view);

        vec2 hit_uv_prev
            = reproject_scene_space(hit_pos_scene, false, false).xy;
        bool valid_hit = (clamp01(hit_uv_prev) == hit_uv_prev);
        vec3 reflection = vec3(0.0);
        if (valid_hit) {
            reflection = textureLod(colortex5, hit_uv_prev, 0.0).rgb;
            if (any(isnan(reflection)) || any(isinf(reflection))) {
                valid_hit = false;
            } else {
                reflection = max0(reflection);
            }
        }

        if (valid_hit) {
            if (underwater_tir) {
                vec3 fallback_reflection = get_underwater_reflection_fallback(ray_dir, skylight, cloud_shadows);
                // Reflected ray stays underwater: keep underwater scene shading
                // from colortex5 (no air analytic fog) and gently attenuate extra
                // reflected water path toward the deep-water fallback.
                const vec3 uw_extinction = vec3(
                    WATER_ABSORPTION_R_UNDERWATER,
                    WATER_ABSORPTION_G_UNDERWATER,
                    WATER_ABSORPTION_B_UNDERWATER
                ) * rec709_to_working_color + vec3(WATER_SCATTERING_UNDERWATER);
                float reflect_dist = distance(world_pos, hit_pos_scene + cameraPosition);
                vec3 extra_trans = exp(-uw_extinction * min(reflect_dist * 0.20, 12.0));
                reflection = mix(fallback_reflection, reflection, extra_trans);
                return mix(fallback_reflection, reflection, border_attenuation);
            }

#if defined VL && !defined FROXEL_NO_SSBO && (__VERSION__ >= 430)
            vec3 hit_pos_prev_view = (
                gbufferPreviousModelView
                * vec4(hit_pos_scene + cameraPosition - previousCameraPosition, 1.0)
            ).xyz;
            vec3 fog_scattering_previous = froxel_sample_previous_scattering(
                hit_uv_prev,
                -hit_pos_prev_view.z
            );
#else
            vec3 fog_scattering_previous = vec3(0.0);
#endif

#if defined WORLD_OVERWORLD
#ifdef VL
            // Intended to make reflected fog better match VL
            // Assumption is that if there is a hit and the hit object is vaguely in
            // the direction of the sun then the fog would be shadowed by the hit
            // object
            float fog_shadow = 1.0 - sqr(max0(dot(light_dir, ray_dir)));
#else
            float fog_shadow = 1.0;
#endif
#ifdef CLOUD_SHADOWS
            fog_shadow *= cloud_shadows;
#endif

            // Apply analytic fog in reflection
            mat2x3 analytic_fog = air_fog_analytic(
                world_pos,
                hit_pos_scene + cameraPosition,
                false,
                eye_skylight,
                fog_shadow
            );

            reflection = max0(reflection - fog_scattering_previous);
            reflection = reflection * analytic_fog[1] + analytic_fog[0];
#endif
            if (border_attenuation >= 1.0 - eps) {
                return reflection;
            }
#ifdef SKY_REFLECTIONS
            vec3 fallback_reflection = get_sky_reflection(ray_dir, skylight);
#else
            vec3 fallback_reflection = vec3(0.0);
#endif
            return mix(fallback_reflection, reflection, border_attenuation);
        }
    }

    if (underwater_tir) {
        return get_underwater_reflection_fallback(ray_dir, skylight, cloud_shadows);
    }
#ifdef SKY_REFLECTIONS
    return get_sky_reflection(ray_dir, skylight);
#else
    return vec3(0.0);
#endif
}

vec3 get_specular_reflections(
    Material material,
    mat3 tbn_matrix,
    vec3 screen_pos,
    vec3 view_pos,
    vec3 world_pos,
    vec3 normal,
    vec3 flat_normal,
    vec3 world_dir,
    vec3 tangent_dir,
    float skylight,
    float cloud_shadows,
    bool is_water,
    bool underwater_tir
) {
    vec3 albedo_tint
        = material.is_hardcoded_metal ? material.albedo : vec3(1.0);

    float dither = r1(
        frameCounter,
        texelFetch(noisetex, ivec2(gl_FragCoord.xy) & 511, 0).b
    );

#ifdef LOD_MOD_ACTIVE
    // Convert screen depth to combined depth
    screen_pos = view_to_screen_space(SSRT_PROJECTION_MATRIX, view_pos, true);
#endif

    // Smooth single-ray SSR + sky fallback (rough glossy reflections are
    // handled at native full-res by PT_REFLECTIONS in deferred4_a..d).
    if (!is_water && material.roughness > 0.05) {
        material.f0 *= 1.0 - sqr(material.roughness);
        material.ssr_multiplier *= sqr(1.0 - material.roughness);
    }
    if (material.ssr_multiplier <= eps) {
        return vec3(0.0);
    }

    vec3 ray_dir = reflect(world_dir, normal);
    if (!underwater_tir && dot(flat_normal, ray_dir) <= 0.0) {
        ray_dir = reflect(world_dir, flat_normal);
    }
    if (dot(normal, ray_dir) < eps) {
        return vec3(0.0);
    }

    float NoV = clamp01(dot(normal, -world_dir));
    vec3 sample_weight;
    if (underwater_tir) {
        sample_weight = fresnel_dielectric_n(NoV, air_n / water_n);
    } else if (material.is_hardcoded_metal) {
        sample_weight = fresnel_lazanyi_2019(NoV, material.f0, material.f82);
    } else if (material.metalness > eps) {
        vec3 f_met = fresnel_schlick(NoV, material.f0);
        vec3 f_die = fresnel_dielectric(NoV, material.f0.x);
        sample_weight = mix(f_die, f_met, material.metalness);
    } else {
        sample_weight = fresnel_dielectric(NoV, material.f0.x);
    }

    vec3 radiance = trace_specular_ray(
        screen_pos,
        view_pos,
        world_pos,
        ray_dir,
        dither,
        skylight,
        cloud_shadows,
        uint(SSR_INTERSECTION_STEPS_SMOOTH),
        uint(SSR_REFINEMENT_STEPS),
        underwater_tir
    );

    vec3 reflection = radiance * sample_weight * albedo_tint;
    if (any(isnan(reflection)) || any(isinf(reflection))) {
        reflection = vec3(0.0); // don't reflect NaNs or Infs
    }
    return reflection * material.ssr_multiplier;
}

vec3 get_specular_reflections(
    Material material,
    mat3 tbn_matrix,
    vec3 screen_pos,
    vec3 view_pos,
    vec3 world_pos,
    vec3 normal,
    vec3 flat_normal,
    vec3 world_dir,
    vec3 tangent_dir,
    float skylight,
    float cloud_shadows,
    bool is_water
) {
    return get_specular_reflections(
        material,
        tbn_matrix,
        screen_pos,
        view_pos,
        world_pos,
        normal,
        flat_normal,
        world_dir,
        tangent_dir,
        skylight,
        cloud_shadows,
        is_water,
        false
    );
}

#endif // INCLUDE_LIGHTING_SPECULAR_LIGHTING
