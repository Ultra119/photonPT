#if !defined INCLUDE_FOG_WATER_FOG_VL
#define INCLUDE_FOG_WATER_FOG_VL

#include "/include/lighting/shadows/distortion.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/phase_functions.glsl"

const float max_ray_length = 56.0;

mat2x3 raymarch_water_fog(
    vec3 world_start_pos,
    vec3 world_end_pos,
    bool sky,
    float dither
) {
    const uint min_step_count = 12u;
    const uint max_step_count = 20u;
    const float step_count_growth = 0.35;

    const vec2 caustics_dir_0 = vec2(cos(0.5), sin(0.5));
    const vec2 caustics_dir_1 = vec2(cos(3.0), sin(3.0));

    vec3 absorption_coeff
        = vec3(
              WATER_ABSORPTION_R_UNDERWATER,
              WATER_ABSORPTION_G_UNDERWATER,
              WATER_ABSORPTION_B_UNDERWATER
          )
        * rec709_to_working_color * 0.85;
    const vec3 scattering_coeff = vec3(WATER_SCATTERING_UNDERWATER) * 0.85;

    const uint multiple_scattering_iterations = 4u;

    vec3 world_dir = world_end_pos - world_start_pos;
    float ray_length;
    length_normalize(world_dir, world_dir, ray_length);
    if (sky || ray_length > max_ray_length) {
        ray_length = max_ray_length;
    }

    // Adjust step count based on ray length
    uint step_count
        = uint(float(min_step_count) + step_count_growth * ray_length);
    step_count = min(step_count, max_step_count);

    float step_length = ray_length * rcp(float(step_count));
    vec3 world_step = world_dir * step_length;

    // Jitter ray origin
    vec3 world_pos = world_start_pos + world_dir * step_length * dither;

    // Space conversions

    vec3 shadow_pos = transform(shadowModelView, world_pos - cameraPosition);
    shadow_pos = project_ortho(shadowProjection, shadow_pos);

    vec3 shadow_step = mat3(shadowModelView) * world_step;
    shadow_step = diagonal(shadowProjection).xyz * shadow_step;

#if defined WORLD_OVERWORLD || defined WORLD_END
    int shadow_res = int(float(shadowMapResolution) * MC_SHADOW_QUALITY);
    float shadow_depth_scale
        = -shadowProjectionInverse[2].z * rcp(SHADOW_DEPTH_SCALE);

#if defined WORLD_OVERWORLD && defined BIOME_WATER_COLOR
    // Sample overhead water absorption from shadowcolor0 once per ray.
    vec3 cam_shadow_pos
        = distort_shadow_space(
              project_ortho(
                  shadowProjection,
                  transform(shadowModelView, world_start_pos - cameraPosition)
              )
          ) * 0.5
        + 0.5;
    if (clamp01(cam_shadow_pos.xy) == cam_shadow_pos.xy) {
        ivec2 cam_texel = clamp(
            ivec2(cam_shadow_pos.xy * float(shadow_res)),
            ivec2(0),
            ivec2(shadow_res - 1)
        );
        vec4 cam_sc = texelFetch(shadowcolor0, cam_texel, 0);
        if (cam_sc.a > 0.5) {
            const vec3 raw_surface_abs
                = vec3(WATER_ABSORPTION_R, WATER_ABSORPTION_G, WATER_ABSORPTION_B)
                * rec709_to_working_color;
            float base_mean = dot(raw_surface_abs, vec3(0.32, 0.42, 0.26));
            vec3 base_surface_abs = mix(vec3(base_mean), raw_surface_abs, 0.42);
            vec3 biome_delta = cam_sc.rgb * 2.0 - base_surface_abs;
            absorption_coeff = max(
                absorption_coeff + biome_delta * 0.45,
                vec3(0.015)
            );
        }
    }
#endif
#endif

    vec3 extinction_coeff = absorption_coeff + scattering_coeff;

    vec3 uw_light_dir = light_dir;
#ifdef SNELLS_WINDOW
    if (light_dir.y > 0.0) {
        const float air_over_water = 1.000293 / 1.333;
        uw_light_dir
            = -refract(-light_dir, vec3(0.0, 1.0, 0.0), air_over_water);
    }
    vec3 caustics_t = abs(uw_light_dir.y) > 0.999
        ? vec3(1.0, 0.0, 0.0)
        : normalize(cross(vec3(0.0, 1.0, 0.0), uw_light_dir));
    vec3 caustics_b = cross(caustics_t, uw_light_dir);
    vec3 wp_mod = mod(world_pos, 512.0);
    vec2 caustics_pos = vec2(dot(wp_mod, caustics_t), dot(wp_mod, caustics_b));
    vec2 caustics_step
        = vec2(dot(world_step, caustics_t), dot(world_step, caustics_b));
#else
    vec2 caustics_pos = (mat3(shadowModelView) * mod(world_pos, 512.0)).xy;
    vec2 caustics_step = (mat3(shadowModelView) * world_step).xy;
#endif

    // Hoist loop-invariant multiple-scattering phase weights.

    float t = frameTimeCounter * 0.25;
    float LoV = dot(world_dir, uw_light_dir);

    float[4] ms_phase;
    float[4] ms_weight;
    {
        float aniso = 1.0;
        float weight = 1.0;
        for (uint m = 0u; m < multiple_scattering_iterations; ++m) {
            ms_phase[m] = (0.7 * henyey_greenstein_phase(LoV, 0.5 * aniso)
                           + 0.3 * isotropic_phase)
                * weight;
            ms_weight[m] = isotropic_phase * weight;
            aniso *= 0.5;
            weight *= 0.5;
        }
    }

    vec3 step_transmittance = exp(-extinction_coeff * step_length);

    vec3 scattering = vec3(0.0);
    vec3 transmittance = vec3(1.0);

    for (uint i = 0u; i < step_count; ++i,
              world_pos += world_step,
              shadow_pos += shadow_step,
              caustics_pos += caustics_step) {
        vec3 shadow_screen_pos = distort_shadow_space(shadow_pos) * 0.5 + 0.5;

#if defined WORLD_OVERWORLD || defined WORLD_END
        bool in_shadow_map = clamp01(shadow_screen_pos) == shadow_screen_pos;
        float shadow
            = in_shadow_map ? texture(shadowtex1, shadow_screen_pos) : 1.0;

        // Calculate sunlight transmittance through the volume
        float distance_traveled = 0.0;
        if (in_shadow_map) {
            ivec2 shadow_texel = clamp(
                ivec2(shadow_screen_pos.xy * float(shadow_res)),
                ivec2(0),
                ivec2(shadow_res - 1)
            );
            float depth0 = texelFetch(shadowtex0, shadow_texel, 0).x;
            distance_traveled
                = abs(depth0 - shadow_screen_pos.z) * shadow_depth_scale;
        }

        // Guess the transmittance to sky using trigonometry
        float distance_traveled_sky = distance_traveled * light_dir.y;
        distance_traveled_sky = min(
            distance_traveled_sky,
            15.0 - 15.0 * eye_skylight + max0(eyeAltitude - world_pos.y)
        );
#else
#define shadow 1.0
#define distance_traveled 0.0
        float distance_traveled_sky
            = 15.0 - 15.0 * eye_skylight + max0(eyeAltitude - world_pos.y);
#endif

        vec3 light_transmittance
            = exp(-extinction_coeff * distance_traveled) * shadow;
        vec3 sky_transmittance = exp(-extinction_coeff * distance_traveled_sky);

        // Caustics pattern to create underwater volumetric light shafts
        float caustics = 0.67
            * texture(noisetex, (caustics_pos + caustics_dir_0 * t) * 0.02).y;
        caustics += 0.33
            * texture(noisetex, (caustics_pos + caustics_dir_1 * t) * 0.04).y;
        caustics = linear_step(0.38, 0.52, caustics) + 0.18;

        vec3 direct_term = light_color * caustics;

        for (uint m = 0u; m < multiple_scattering_iterations; ++m) {
            scattering += (direct_term * ms_phase[m] * light_transmittance
                           + ambient_color * ms_weight[m] * sky_transmittance)
                * transmittance;

            light_transmittance = sqrt(light_transmittance);
            sky_transmittance = sqrt(sky_transmittance);
        }

        transmittance *= step_transmittance;
    }

    scattering
        *= (1.0 - step_transmittance) * scattering_coeff
        / max(extinction_coeff, vec3(eps));

    return mat2x3(scattering, transmittance);
}

#endif // INCLUDE_FOG_WATER_FOG_VL
