#if !defined INCLUDE_MISC_DISTANT_WATER
#define INCLUDE_MISC_DISTANT_WATER

#include "/include/lighting/specular_lighting.glsl"
#include "/include/misc/purkinje_shift.glsl"
#include "/include/surface/water_normal.glsl"

vec3 draw_distant_water(
    vec3 position_screen,
    vec3 position_view,
    vec3 position_world,
    vec3 direction_world,
    vec3 flat_normal,
    vec3 tint,
    vec2 light_levels,
    float view_distance,
    float layer_distance,
    out vec3 water_transmittance
) {
    vec3 water_color = vec3(0.0);

    // Use hardcoded TBN matrix pointing upwards that is the same for LoD water
    // and regular water
    const mat3 tbn
        = mat3(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0));

    // Common fog

    float fog_visibility = common_fog(view_distance, false).a;

    // Cloud shadows

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
    float cloud_shadows
        = get_cloud_shadows(colortex8, position_world - cameraPosition);
#else
    const float cloud_shadows = 1.0;
#endif

    // Get water wave normal & Toksvig roughness variance

    // Account for 1/8 height difference between water and terrain
    vec3 water_surface_pos = position_world - vec3(0.0, rcp(8.0), 0.0);

    vec3 normal = flat_normal;
    float subpixel_variance = 0.0;

#ifdef WATER_WAVES
    if (flat_normal.y > eps) {
        vec2 coord = -(water_surface_pos * tbn).xy;
        normal = tbn
            * get_water_normal_and_roughness(
                     water_surface_pos,
                     flat_normal,
                     coord,
                     vec2(0.0),
                     light_levels.y,
                     false,
                     view_distance,
                     layer_distance,
                     subpixel_variance
            );
    }
#endif

    Material distant_water_mat = water_material;
    distant_water_mat.roughness = clamp(
        sqrt(sqr(0.003) + subpixel_variance * 0.45),
        0.003,
        0.09
    );

    // True RGB Beer-Lambert water absorption (matches gbuffers_water)

#ifdef DISTANT_HORIZONS
    tint.rgb *= 1.45;
#endif

    vec3 biome_water_color = srgb_eotf_inv(tint.rgb) * rec709_to_working_color;
    vec3 absorption_coeff = biome_water_coeff(biome_water_color);

    mat2x3 water_fog = water_fog_simple(
        light_color * cloud_shadows,
        water_ambient_color,
        absorption_coeff,
        light_levels,
        layer_distance,
        dot(light_dir, direction_world),
        0.0
    );

    float NoV = clamp01(dot(normal, -direction_world));
    float water_fresnel = fresnel_dielectric(NoV, distant_water_mat.f0.x).x;
    float transmission
        = (isEyeInWater == 1) ? 1.0 : (1.0 - clamp01(water_fresnel));

    water_color = transmission * water_fog[0] * fog_visibility;
    water_transmittance = transmission * clamp01(water_fog[1]);

    // Specular highlight

#if (defined WORLD_OVERWORLD || defined WORLD_END)
    float NoL = dot(normal, light_dir);
    float LoV = dot(light_dir, -direction_world);
    float halfway_norm = inversesqrt(max(2.0 * LoV + 2.0, 1e-6));
    float NoH = (NoL + NoV) * halfway_norm;
    float LoH = LoV * halfway_norm + halfway_norm;

    water_color
        += get_specular_highlight(distant_water_mat, NoL, NoV, NoH, LoV, LoH)
        * light_color * cloud_shadows * fog_visibility;
#endif

    // Specular reflections

#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS
    mat3 new_tbn = get_tbn_matrix(normal);
    water_color
        += get_specular_reflections(
               distant_water_mat,
               new_tbn,
               position_screen,
               position_view,
               position_world,
               normal,
               flat_normal,
               direction_world,
               direction_world * new_tbn,
               light_levels.y,
               cloud_shadows,
               true
           )
        * fog_visibility;
#endif

    // Purkinje shift

    water_color = purkinje_shift(water_color, light_levels);

    return water_color;
}

#endif // INCLUDE_MISC_DISTANT_WATER
