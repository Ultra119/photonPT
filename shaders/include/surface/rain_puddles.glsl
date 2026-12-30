#if !defined INCLUDE_MISC_RAIN_PUDDLES
#define INCLUDE_MISC_RAIN_PUDDLES

#include "/include/misc/material_masks.glsl"

float get_ripple_height(vec2 coord) {
    const float ripple_frequency = 0.3;
    const float ripple_speed = 0.1;
    const vec2 ripple_dir_0 = vec2(3.0, 4.0) / 5.0;
    const vec2 ripple_dir_1 = vec2(-5.0, -12.0) / 13.0;

    float ripple_noise_1
        = textureLod(
              noisetex,
              coord * ripple_frequency
                  + frameTimeCounter * ripple_speed * ripple_dir_0,
              0.0
        )
              .y;
    float ripple_noise_2
        = textureLod(
              noisetex,
              coord * ripple_frequency
                  + frameTimeCounter * ripple_speed * ripple_dir_1,
              0.0
        )
              .y;

    return mix(ripple_noise_1, ripple_noise_2, 0.5);
}

float get_puddle_noise(vec3 world_pos, vec3 flat_normal, vec2 light_levels) {
    const float puddle_frequency = 0.025;

    float puddle = textureLod(noisetex, world_pos.xz * puddle_frequency, 0.0).w;
    puddle = linear_step(0.45, 0.55, puddle) * wetness * biome_may_rain
        * step(0.99, flat_normal.y);

    // Prevent puddles from appearing indoors
    puddle *= (1.0 - cube(light_levels.x))
        * linear_step(14.0 / 15.0, 1.0, light_levels.y);

    return puddle;
}

bool get_rain_puddles(
    vec3 world_pos,
    vec3 flat_normal,
    vec2 light_levels,
    float porosity,
    uint material_mask,
    inout vec3 normal,
    inout vec3 albedo,
    inout vec3 f0,
    inout float roughness,
    inout float ssr_multiplier
) {
#ifndef RAIN_PUDDLES
    return false;
#endif

    const float puddle_f0 = 0.02;
    const float puddle_roughness = 0.002;
    const float puddle_darkening_factor = 0.33;
    const float puddle_darkening_factor_porous = 0.67;

    if (wetness <= eps || biome_may_rain <= eps
        || material_mask == MATERIAL_LEAVES) {
        return false;
    }

    // Continuous rain moisture film across all sky-exposed tops and walls
    // (roofs/overhangs with flat_normal.y < -0.15 or low skylight stay dry).
    float sky_exposure = linear_step(12.5 / 15.0, 14.8 / 15.0, light_levels.y);
    float rain_facing = smoothstep(-0.15, 0.10, flat_normal.y)
        * mix(0.55, 1.0, smoothstep(0.35, 0.85, flat_normal.y));
    float wet_film = wetness * biome_may_rain * sky_exposure * rain_facing;

    float puddle = get_puddle_noise(world_pos, flat_normal, light_levels);

    if (wet_film < eps && puddle < eps) {
        return false;
    }

    // Unified porous darkening (prevents double-darkening inside puddles).
    float total_porous_wet = max(wet_film * 0.52, puddle);
    albedo *= 1.0 - puddle_darkening_factor_porous * porosity * total_porous_wet;

    // Continuous moisture gloss on non-foliage/non-cloth surfaces proportional
    // to (1 - porosity)^2 so wet walls/roofs gain a damp sheen while porous
    // soil, grass, and wool darken without tracing fake glossy reflections.
    bool is_plant_or_cloth = (material_mask >= 2u && material_mask <= 6u)
        || material_mask == 14u || material_mask == 15u
        || material_mask == 31u || material_mask == 97u;
    if (!is_plant_or_cloth && wet_film > eps) {
        float film_gloss = wet_film * sqr(1.0 - porosity);
        roughness = mix(roughness, min(roughness, 0.08), 0.72 * film_gloss);
        f0 = max(f0, vec3(puddle_f0 * film_gloss));
        ssr_multiplier = max(ssr_multiplier, smoothstep(0.12, 0.45, film_gloss) * 0.85);
    }

    if (puddle < eps) {
        return false;
    }

    // Puddle darkening & smooth standing-water transition
    float puddle_water = puddle * (1.0 - porosity);
    albedo *= 1.0 - puddle_darkening_factor * puddle_water;

    // Replace material with puddle material
    f0 = max(f0, mix(f0, vec3(puddle_f0), puddle_water));
    roughness = mix(roughness, puddle_roughness, smoothstep(0.0, 0.35, puddle_water));
    ssr_multiplier = max(ssr_multiplier, puddle_water);

    // Ripple animation
    const float h = 0.1;
    float ripple0 = get_ripple_height(world_pos.xz);
    float ripple1 = get_ripple_height(world_pos.xz + vec2(h, 0.0));
    float ripple2 = get_ripple_height(world_pos.xz + vec2(0.0, h));

    vec3 ripple_normal = vec3(ripple1 - ripple0, ripple2 - ripple0, h);
    ripple_normal.xy
        *= 0.05
        * smoothstep(
               0.0,
               0.1,
               abs(dot(flat_normal, normalize(world_pos - cameraPosition)))
        );
    ripple_normal = normalize(ripple_normal);
    ripple_normal = ripple_normal.xzy; // convert to world space

    normal = mix(normal, flat_normal, puddle_water);
    normal = mix(normal, ripple_normal, puddle_water * rainStrength);
    normal = normalize_safe(normal);

    return true;
}

#endif // INCLUDE_MISC_RAIN_PUDDLES
