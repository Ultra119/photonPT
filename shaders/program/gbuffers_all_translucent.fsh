/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/gbuffers_all_translucent:
  Handle translucent terrain, translucent entities (Iris), translucent handheld
  items and gbuffers_textured

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

#ifdef PROGRAM_GBUFFERS_WATER
layout(location = 0) out vec4 refraction_data;
layout(location = 1) out vec4 fragment_color;
layout(location = 2) out vec4 glass_filter_data;
#ifdef PT_REFLECTIONS
layout(location = 3) out vec4 water_refl_data;

/* RENDERTARGETS: 3,13,2,7 */
#else
/* RENDERTARGETS: 3,13,2 */
#endif
#else
layout(location = 0) out vec4 fragment_color;

/* RENDERTARGETS: 13 */
#endif

in vec2 uv;
in vec3 position_view;
in vec3 position_scene;
in vec4 tint;

#if defined COLORWHEEL
vec2 light_levels;
#else
in vec2 light_levels;
#endif

flat in uint material_mask;
flat in mat3 tbn;

#if defined PROGRAM_GBUFFERS_WATER
in vec2 atlas_tile_coord;
in vec3 position_tangent;
flat in vec2 atlas_tile_offset;
flat in vec2 atlas_tile_scale;
#endif

#if defined WORLD_OVERWORLD
#include "/include/fog/overworld/parameters.glsl"
flat in OverworldFogParameters fog_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;

uniform sampler2D gtexture;
uniform sampler2D normals;
uniform sampler2D specular;

uniform sampler2D colortex4; // Sky map, lighting colors
uniform sampler2D colortex5; // Previous frame image (for reflections)

#ifdef CLOUD_SHADOWS
uniform sampler2D colortex8; // Cloud shadow map
#endif

uniform sampler2D depthtex1;


#if defined WORLD_OVERWORLD || defined WORLD_END
uniform sampler2D shadowtex0;
uniform sampler2DShadow shadowtex1;
#if defined SHADOW_COLOR || defined WATER_CAUSTICS
uniform sampler2D shadowcolor0;
#endif
#endif

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;
uniform mat4 shadowProjection;
uniform mat4 shadowProjectionInverse;

#include "/include/utility/camera_motion.glsl"

uniform float near;
uniform float far;

uniform float frameTimeCounter;
uniform float sunAngle;
uniform float rainStrength;
uniform float wetness;

uniform int worldTime;
uniform int moonPhase;
uniform int frameCounter;

uniform int isEyeInWater;
uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;
uniform float eyeAltitude;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

uniform float eye_skylight;

uniform float biome_cave;
uniform float biome_may_rain;
uniform float biome_may_snow;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

#if defined PROGRAM_GBUFFERS_ENTITIES_TRANSLUCENT \
    || defined PROGRAM_GBUFFERS_LIGHTNING
uniform int entityId;
uniform vec4 entityColor;
#endif

vec3 light_color = vec3(0.0), ambient_color = vec3(0.0);

// ------------
//   Includes
// ------------

#define TEMPORAL_REPROJECTION

// SHADOW_COLOR supported

#if defined PROGRAM_GBUFFERS_TEXTURED \
    || defined PROGRAM_GBUFFERS_PARTICLES_TRANSLUCENT
#define NO_NORMAL
#endif

#include "/include/fog/simple_fog.glsl"
#include "/include/lighting/diffuse_lighting.glsl"
#include "/include/lighting/shadows/pcss.glsl"
#include "/include/lighting/specular_lighting.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/material_masks.glsl"
#include "/include/misc/purkinje_shift.glsl"
#include "/include/surface/material.glsl"
#include "/include/surface/water_normal.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/space_conversion.glsl"

#ifdef CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

const float lod_bias = log2(taau_render_scale);

#if TEXTURE_FORMAT == TEXTURE_FORMAT_LAB
void decode_normal_map(vec3 normal_map, out vec3 normal, out float ao) {
    normal.xy = normal_map.xy * 2.0 - 1.0;
    normal.z = sqrt(clamp01(1.0 - dot(normal.xy, normal.xy)));
    ao = normal_map.z;
}
#elif TEXTURE_FORMAT == TEXTURE_FORMAT_OLD
void decode_normal_map(vec3 normal_map, out vec3 normal, out float ao) {
    normal = normal_map * 2.0 - 1.0;
    ao = length(normal);
    normal *= rcp(ao);
}
#endif

#if defined PROGRAM_GBUFFERS_WATER
Material get_water_material(
    vec3 direction_world,
    vec3 normal,
    float layer_dist,
    out float alpha
) {
    Material material = water_material;
    alpha = 0.01;
    return material;
}

#if defined WORLD_OVERWORLD || defined WORLD_END
float get_water_surface_shadow(vec3 scene_pos, vec3 flat_normal) {
    vec3 shadow_view_pos
        = transform(shadowModelView, scene_pos + flat_normal * 0.08);
    vec3 shadow_clip_pos = project_ortho(shadowProjection, shadow_view_pos);
    vec3 shadow_screen_pos = distort_shadow_space(shadow_clip_pos) * 0.5 + 0.5;
    float fade = get_shadow_distance_fade(scene_pos, shadow_screen_pos);
    if (fade >= 1.0 || clamp01(shadow_screen_pos.xy) != shadow_screen_pos.xy) {
        return 1.0;
    }
    return mix(texture(shadowtex1, shadow_screen_pos), 1.0, fade);
}
#endif

vec4 water_absorption_approx(
    vec4 color,
    float water_shadow,
    float layer_dist,
    float LoV,
    float flat_NoV,
    float fresnel,
    float cloud_shadows,
    out vec3 water_transmittance
) {
    vec3 biome_water_color = srgb_eotf_inv(tint.rgb) * rec709_to_working_color;
    vec3 absorption_coeff = biome_water_coeff(biome_water_color);
    float dist = layer_dist * float(isEyeInWater != 1 || flat_NoV >= 0.0);

    mat2x3 water_fog = water_fog_simple(
        light_color * cloud_shadows * mix(0.20, 1.0, water_shadow),
        ambient_color,
        absorption_coeff,
        light_levels,
        dist,
        -LoV,
        0.0
    );

    // Conserve energy across the air-water interface; RGB transmittance rides in colortex2.
    float f = clamp01(fresnel);
    float transmission = (isEyeInWater == 1) ? 1.0 : (1.0 - f);
    water_transmittance = clamp01(water_fog[1]);

    return vec4(
        color.rgb + transmission * water_fog[0],
        (isEyeInWater == 1) ? 0.0 : f
    );
}

// Parallax nether portal effect inspired by Complementary Reimagined Shaders by
// EminGT Thanks to Emin for letting me use his idea!

vec2 get_uv_from_local_coord(vec2 local_coord) {
    return atlas_tile_offset + atlas_tile_scale * fract(local_coord);
}

vec2 get_local_coord_from_uv(vec2 uv) {
    return (uv - atlas_tile_offset) * rcp(atlas_tile_scale);
}

vec4 draw_nether_portal(vec3 direction_world, float layer_dist) {
    const int step_count = 20;
    const float parallax_depth = 0.2;
    const float portal_brightness = 4.0;
    const float density_threshold = 0.6;
    const float depth_step = rcp(float(step_count));

    float dither = interleaved_gradient_noise(gl_FragCoord.xy, frameCounter);

    vec3 direction_tangent = -normalize(position_tangent);
    mat2 uv_gradient = mat2(dFdx(uv), dFdy(uv));

    vec3 ray_step
        = vec3(
              direction_tangent.xy * rcp(-direction_tangent.z) * parallax_depth,
              1.0
          )
        * depth_step;
    vec3 pos = vec3(atlas_tile_coord + ray_step.xy * dither, 0.0);

    vec4 result = vec4(0.0);

    uint portal_steps = uint(step_count) + uint(frameCounter < -1);
    for (uint i = 0u; i < portal_steps; ++i) {
        vec4 col = textureGrad(
            gtexture,
            get_uv_from_local_coord(pos.xy),
            uv_gradient[0],
            uv_gradient[1]
        );

        float density = dot(col.rgb, luminance_weights_rec709);
        density = linear_step(0.0, density_threshold, density);
        density = max(density, 0.23);
        density *= 1.0 - depth_step * (i + dither);

        result += col * density;

        pos += ray_step;
    }

    // Edge highlight
    float dist = layer_dist * max_of(abs(direction_world));
    float edge_highlight = cube(max0(1.0 - 2.0 * dist));
    result *= 1.0 + 2.0 * edge_highlight;

    return clamp01(result * portal_brightness * depth_step);
}

#else
vec4 draw_nether_portal(vec3 direction_world, float layer_dist) {
    return vec4(0.0);
}
#endif

void main() {
#ifdef PROGRAM_GBUFFERS_WATER
    // Initialize control buffers. Water uses refraction_data for its packed
    // normal (and water_refl_data in colortex7 for Wave32 composite1_a PT
    // reflections); stained glass uses glass_filter_data for its tint.
    refraction_data = vec4(0.0);
    glass_filter_data = vec4(1.0, 1.0, 1.0, 0.0);
#ifdef PT_REFLECTIONS
    water_refl_data = vec4(0.0);
#endif
#endif

    vec2 coord = gl_FragCoord.xy * view_pixel_size * rcp(taau_render_scale);

    // Clip to TAAU viewport

#if defined TAA && defined TAAU
    if (clamp01(coord) != coord) {
        discard;
    }
#endif

    // Get light colors

    light_color = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
#if defined WORLD_OVERWORLD
    ambient_color = texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * pi;
#else
    ambient_color = texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb;
#endif

    // Space conversions

    float depth0 = gl_FragCoord.z;
    float depth1 = texelFetch(depthtex1, ivec2(gl_FragCoord.xy), 0).x;

    vec3 world_pos = position_scene + cameraPosition;
    vec3 direction_world;
    float view_dist;
    length_normalize(
        position_scene - gbufferModelViewInverse[3].xyz,
        direction_world,
        view_dist
    );

    vec3 view_back_pos = screen_to_view_space(vec3(coord, depth1), true);

#ifdef LOD_MOD_ACTIVE
    float depth1_lod
        = texelFetch(lod_depth_tex_solid, ivec2(gl_FragCoord.xy), 0).x;

    if (is_lod_terrain(depth1, depth1_lod)) {
        view_back_pos
            = screen_to_view_space(vec3(coord, depth1_lod), true, true);
    }
#endif

    vec3 scene_back_pos = view_to_scene_space(view_back_pos);

    float layer_dist = distance(
        position_scene,
        scene_back_pos
    ); // distance to solid layer along view ray

    // Get material and normal

    Material material;
    vec3 normal = tbn[2];
    vec3 normal_tangent = vec3(0.0, 0.0, 1.0);

    bool is_water = material_mask == MATERIAL_WATER;
    bool is_nether_portal = material_mask == MATERIAL_NETHER_PORTAL;
    bool is_clear_glass = material_mask == 80u;
    bool is_tinted_glass = material_mask == 99u;
    bool is_stained_glass = 81u <= material_mask && material_mask <= 96u;
    bool is_glass = is_clear_glass || is_stained_glass || is_tinted_glass;
    bool is_ice = material_mask == 8u;
    bool is_gel = material_mask == 156u;

    float raw_alpha = 1.0;
    vec3 raw_albedo_srgb = vec3(1.0);
    bool has_pbr_normal = false;

    vec2 adjusted_light_levels = light_levels;

#ifdef NO_NORMAL
    // No normal vector => make one from screen-space partial derivatives
    // NB: It is important to do this before the alpha discard, otherwise it
    // creates issues on the outline of things
    normal = normalize(cross(dFdx(position_scene), dFdy(position_scene)));
#endif

    //------------------------------------------------------------------------//
    if (is_water) {
#ifdef PROGRAM_GBUFFERS_WATER
        material = get_water_material(
            direction_world,
            normal,
            layer_dist,
            fragment_color.a
        );

#ifdef WATER_WAVES
        {
            vec3 flat_normal = tbn[2];

#ifdef LOD_MOD_ACTIVE
            mat3 tbn_fixed = tbn;
            if (normal.y > 0.99) {
                // Top surface: Use hardcoded TBN matrix pointing upwards that
                // is the same for LoD water and regular water
                tbn_fixed = mat3(
                    vec3(1.0, 0.0, 0.0),
                    vec3(0.0, 0.0, 1.0),
                    vec3(0.0, 1.0, 0.0)
                );
            }
#else
#define tbn_fixed tbn
#endif

            vec2 coord = -(world_pos * tbn_fixed).xy;

            bool vertical_side = abs(flat_normal.y) < eps;
            bool flowing_water = abs(flat_normal.y) < 0.99 || vertical_side;

            vec2 flow_dir = vec2(0.0);
            if (vertical_side) {
                // Calculate downward direction in tangent space.
                flow_dir = (vec3(0.0, 1.0, 0.0) * tbn_fixed).xy;
            } else {
                flow_dir
                    = flowing_water ? normalize(flat_normal.xz) : vec2(0.0);
            }

#ifdef WATER_PARALLAX
            vec3 direction_tangent = direction_world * tbn_fixed;
            coord = get_water_parallax_coord(
                direction_tangent,
                coord,
                flow_dir,
                flowing_water,
                view_dist
            );
#endif

            float subpixel_variance = 0.0;
            normal_tangent = get_water_normal_and_roughness(
                world_pos,
                flat_normal,
                coord,
                flow_dir,
                light_levels.y,
                flowing_water,
                view_dist,
                layer_dist,
                subpixel_variance
            );
            normal = tbn_fixed * normal_tangent;

            // Toksvig sub-pixel normal-variance roughness (aerated vertical
            // waterfalls carry slightly higher micro-roughness, preventing
            // harsh grazing sky-mirror blowout on flat side walls).
            float min_water_rough = vertical_side ? 0.08 : 0.003;
            material.roughness = clamp(
                sqrt(sqr(min_water_rough) + subpixel_variance * 0.45),
                min_water_rough,
                vertical_side ? 0.16 : 0.09
            );
            if (vertical_side) {
                float side_ndotv = abs(dot(flat_normal, direction_world));
                material.ssr_multiplier *= smoothstep(0.02, 0.28, side_ndotv);
            }
        }
#endif
#endif
        //------------------------------------------------------------------------//
    } else {
        // Sample textures

#if defined COLORWHEEL
        fragment_color = texture(gtexture, uv, lod_bias);

        float ao;
        vec4 overlayColor;

        clrwl_computeFragment(fragment_color, fragment_color, light_levels, ao, overlayColor);
        light_levels = clamp((light_levels - 1.0 / 32.0) * 32.0 / 30.0, 0.0, 1.0);

        adjusted_light_levels = light_levels;
#else
        fragment_color = texture(gtexture, uv, lod_bias) * tint;
#endif

#ifdef NORMAL_MAPPING
        vec3 normal_map = texture(normals, uv, lod_bias).xyz;
#endif
#ifdef SPECULAR_MAPPING
        vec4 specular_map = texture(specular, uv, lod_bias);
#endif

#ifdef FANCY_NETHER_PORTAL
        if (is_nether_portal) {
            fragment_color = draw_nether_portal(direction_world, layer_dist);
        }
#endif

#if defined COLORWHEEL
        fragment_color.rgb =
            mix(fragment_color.rgb, overlayColor.rgb, overlayColor.a);
#elif defined PROGRAM_GBUFFERS_ENTITIES_TRANSLUCENT
        // Lightning (old versions)
        if (material_mask == MATERIAL_LIGHTNING_BOLT) {
            fragment_color = vec4(1.0);
        }

        // Hit mob tint
        fragment_color.rgb
            = mix(fragment_color.rgb, entityColor.rgb, entityColor.a);
#endif

        raw_alpha = fragment_color.a;
        raw_albedo_srgb = fragment_color.rgb;

        if (!is_clear_glass && fragment_color.a < 0.1) {
            discard;
            return;
        }
        if (is_clear_glass && raw_alpha < 0.1) {
            fragment_color.rgb = vec3(1.0);
            raw_albedo_srgb = vec3(1.0);
        }

#if defined IRIS_INLINE_GLINT
        if (mc_hasGlint()) {
            fragment_color.rgb += sqr(mc_sampleGlint());
        }
#endif

        material = material_from(
            fragment_color.rgb,
            material_mask,
            world_pos,
            tbn[2],
            adjusted_light_levels
        );

#if defined PROGRAM_GBUFFERS_LIGHTNING
        if (material_mask == MATERIAL_DRAGON_BEAM) {
            material.albedo *= tint.a;
        } else {
            material.albedo = vec3(1.0);
            material.emission = vec3(1.0);
        }
#endif

        //--//

#if defined NORMAL_MAPPING && !defined NO_NORMAL
        float material_ao;
        decode_normal_map(normal_map, normal_tangent, material_ao);

        has_pbr_normal = dot(normal_tangent.xy, normal_tangent.xy) > 1e-4;
        normal = tbn * normal_tangent;
#endif

#ifdef SPECULAR_MAPPING
        decode_specular_map(specular_map, material);
#endif
    }

    float glass_frost = 0.0;
    if (is_glass) {
        // Glass absorbs/transmits light; only clear-glass frosted rims and
        // white/light-gray milk glass carry a subtle diffuse frost lobe.
        material.sss_amount = 0.0;
        if (is_clear_glass) {
            glass_frost = (raw_alpha >= 0.1) ? raw_alpha * 0.50 : 0.0;
            if (glass_frost > eps) {
                material.roughness = mix(
                    material.roughness,
                    max(material.roughness, 0.14),
                    glass_frost
                );
            }
        } else if (is_stained_glass) {
            glass_frost = smoothstep(0.55, 0.95, min_of(raw_albedo_srgb))
                * raw_alpha * 0.30;
        }
    }

    // Shadows

#ifndef NO_NORMAL
    float NoL = dot(normal, light_dir);
#else
    float NoL = 1.0;
#endif
    float NoV = clamp01(dot(normal, -direction_world));
    float LoV = dot(light_dir, -direction_world);
    float halfway_norm = inversesqrt(max(2.0 * LoV + 2.0, 1e-6));
    float NoH = (NoL + NoV) * halfway_norm;
    float LoH = LoV * halfway_norm + halfway_norm;

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
    float cloud_shadows = get_cloud_shadows_fast(colortex8, position_scene);
#else
#define cloud_shadows 1.0
#endif

#ifdef SNELLS_WINDOW
#ifdef PROGRAM_GBUFFERS_WATER
    bool underwater_tir = is_water && isEyeInWater == 1
        && dot(tbn[2], direction_world) < 0.0;
#else
    const bool underwater_tir = false;
#endif
#else
    const bool underwater_tir = false;
#endif

#if defined WORLD_OVERWORLD || defined WORLD_END
    float sss_depth = 0.0;
    float shadow_distance_fade = 0.0;
    vec3 shadows;
    float water_shadow = 1.0;
#ifdef PROGRAM_GBUFFERS_WATER
    if (is_water) {
        // Single hardware-PCF sun visibility tap for water (albedo == 0).
        water_shadow = underwater_tir
            ? 1.0
            : get_water_surface_shadow(position_scene, tbn[2]);
        shadows = vec3(water_shadow);
    } else
#endif
    {
        shadows = get_filtered_shadows(
            position_scene,
            tbn[2],
            adjusted_light_levels.y,
            cloud_shadows,
            material.sss_amount,
            shadow_distance_fade,
            sss_depth
        );
    }
#else
#define sss_depth 0.0
#define shadow_distance_fade 0.0
    float water_shadow = pow8(adjusted_light_levels.y);
    vec3 shadows = vec3(water_shadow);
#endif

    // Glass tint belongs to transmission, not diffuse surface lighting
    // (only clear-glass frosted borders & milky white glass scatter diffusely).

    float glass_f0 = (isEyeInWater == 1 && !is_water)
        ? material.f0.x * 0.15
        : material.f0.x;
    float glass_fresnel = fresnel_dielectric(NoV, glass_f0).x;

    if (is_water) {
        fragment_color.rgb = material.emission * fragment_color.a;
    } else if (is_glass) {
        fragment_color.rgb = material.emission * raw_alpha;
        if (glass_frost > eps) {
            fragment_color.rgb += get_diffuse_lighting(
                    material,
                    position_scene,
                    normal,
                    tbn[2],
                    tbn[2],
                    shadows,
                    adjusted_light_levels,
                    1.0,
                    sss_depth,
#ifdef CLOUD_SHADOWS
                    cloud_shadows,
#endif
                    shadow_distance_fade,
                    NoL,
                    NoV,
                    NoH,
                    LoV
                )
                * (glass_frost * (1.0 - glass_fresnel));
        }
    } else {
        fragment_color.rgb
            = get_diffuse_lighting(
                  material,
                  position_scene,
                  normal,
                  tbn[2],
                  tbn[2],
                  shadows,
                  adjusted_light_levels,
                  1.0,
                  sss_depth,
#ifdef CLOUD_SHADOWS
                  cloud_shadows,
#endif
                  shadow_distance_fade,
                  NoL,
                  NoV,
                  NoH,
                  LoV
              )
            * fragment_color.a;
    }

    // Specular highlight

#if (defined WORLD_OVERWORLD || defined WORLD_END) && !defined NO_NORMAL
    if (!underwater_tir) {
        fragment_color.rgb
            += get_specular_highlight(material, NoL, NoV, NoH, LoV, LoH)
            * light_color * shadows * cloud_shadows;
    }
#endif

    // Specular reflections
    // When PT_REFLECTIONS is active, reflective gbuffers_water surfaces
    // (water, clear/stained/tinted glass, ice, honey, slime) are deferred to
    // the Wave32 compute pass composite1_a.csh via colortex7 (0 overdraw, 0
    // helper-lane waste, full clipmap PT + distant SSR fallback).

#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS || defined SNELLS_WINDOW || defined PT_REFLECTIONS
#if defined PROGRAM_GBUFFERS_WATER && defined PT_REFLECTIONS
    float eff_pt_rough = clamp(material.roughness * PT_REFL_ROUGHNESS_SCALE, 0.002, 1.0);
    bool defer_translucent_pt_refl = !underwater_tir
        && material.ssr_multiplier > eps
        && (is_water || is_glass || is_ice || is_gel)
        && eff_pt_rough <= PT_REFL_MAX_ROUGHNESS;
#else
    const bool defer_translucent_pt_refl = false;
#endif
#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS
    if (!defer_translucent_pt_refl && material.ssr_multiplier > eps) {
#else
    if (underwater_tir && material.ssr_multiplier > eps) {
#endif
        vec3 position_screen = vec3(
            gl_FragCoord.xy * rcp(taau_render_scale) * view_pixel_size,
            gl_FragCoord.z
        );

        mat3 new_tbn = get_tbn_matrix(normal);

        fragment_color.rgb += get_specular_reflections(
            material,
            new_tbn,
            position_screen,
            position_view,
            world_pos,
            normal,
            tbn[2],
            direction_world,
            direction_world * new_tbn,
            light_levels.y,
            cloud_shadows,
            is_water,
            underwater_tir
        );
    }
#endif

    // Blending

#if defined PROGRAM_GBUFFERS_WATER
    vec3 glass_tint_709 = vec3(1.0);
#endif
    if (is_glass) {
#if defined PROGRAM_GBUFFERS_WATER
        if (is_clear_glass) {
            // 100% clear optical transmittance; alpha 0.25 marks non-water so
            // c1_blend_layers keeps behind-air volumetric fog active while
            // multiplicatively preserving any water/stained glass behind it.
            glass_filter_data = vec4(1.0, 1.0, 1.0, 0.25);
        } else if (is_tinted_glass) {
            // Store linear Rec.709 transmittance in colortex2 so hardware
            // DST_COLOR ZERO multiplies stacked panes without Rec.2020 drift.
            vec3 alb709 = clamp01(srgb_eotf_inv(raw_albedo_srgb));
            vec3 transmittance = pow(alb709, vec3(max(raw_alpha, 0.45) * 1.35)) * 0.45;
            glass_tint_709 = transmittance;
            glass_filter_data = vec4(transmittance, 1.0);
        } else {
            vec3 alb709 = clamp01(srgb_eotf_inv(raw_albedo_srgb));
            vec3 transmittance = pow(alb709, vec3(raw_alpha));
            glass_tint_709 = transmittance;
            glass_filter_data = vec4(transmittance, 1.0);
        }
#endif
        fragment_color.a = glass_fresnel + (1.0 - glass_fresnel) * glass_frost;
    }

#if defined PROGRAM_GBUFFERS_WATER
    vec3 water_transmittance = vec3(1.0);
    float water_filter_alpha = 0.0;
    if (is_water) {
        float flat_NoV = dot(tbn[2], direction_world);
        if (underwater_tir) {
            // Water -> air interface viewed from underwater: no water volume
            // lies behind the surface, so opacity equals the exact water->air
            // TIR Fresnel (clear sky inside the 48.6-deg Snell's window,
            // 100% underwater mirror outside it).
            fragment_color.a = fresnel_dielectric_n(NoV, air_n / water_n).x;
        } else if (isEyeInWater == 1 && flat_NoV < 0.0) {
            fragment_color.a = fresnel_dielectric(NoV, material.f0.x).x;
        } else {
            float water_fresnel = fresnel_dielectric(NoV, material.f0.x).x;
            float water_dist = layer_dist;
            if (isEyeInWater != 1 && tbn[2].y < 0.01) {
                float sheet_cos = abs(tbn[2].y) < 0.01
                    ? length(direction_world.xz)
                    : abs(direction_world.y);
                water_dist = min(layer_dist, rcp(max(sheet_cos, 0.7)));
                // Flag thin vertical/underside waterfall curtains with open air
                // behind them (0.25 < 0.5 glass marker) so c1_blend_layers still
                // applies behind-air volumetric fog to distant scenery behind it.
                if (layer_dist > water_dist + 0.5) {
                    water_filter_alpha = 0.25;
                }
                if (abs(tbn[2].y) < 0.01) {
                    water_fresnel *= smoothstep(0.02, 0.28, abs(flat_NoV));
                }
            }
            fragment_color = water_absorption_approx(
                fragment_color,
                water_shadow,
                water_dist,
                LoV,
                flat_NoV,
                water_fresnel,
                cloud_shadows,
                water_transmittance
            );
        }
    }
#endif

    // Fog (premultiplied by translucent coverage alpha)

    vec4 fog = common_fog(view_dist, false);
    fragment_color.rgb
        = fragment_color.rgb * fog.a + fog.rgb * fragment_color.a;

    // Purkinje shift

    fragment_color.rgb
        = purkinje_shift(fragment_color.rgb, adjusted_light_levels);

    // Refraction & optical transmittance data

#if defined PROGRAM_GBUFFERS_WATER
    if (is_water) {
        refraction_data.xy = split_2x8(normal_tangent.x * 0.5 + 0.5);
        refraction_data.zw = split_2x8(normal_tangent.y * 0.5 + 0.5);
        // Water RGB Beer-Lambert transmittance in linear Rec.709 (matches
        // stained glass colortex2 basis so stacked water + glass multiply
        // cleanly; alpha = 0.0 volume, 0.25 waterfall curtain).
        vec3 wt709 = clamp01(water_transmittance * rec2020_to_rec709);
        glass_filter_data = vec4(wt709, water_filter_alpha);
    } else if (is_ice || is_gel || is_nether_portal) {
        // Non-water translucent: mark alpha = 0.25 so behind-air fog stays
        // active when refraction_data is written under REFRACTION_ALL.
        glass_filter_data = vec4(1.0, 1.0, 1.0, 0.25);
    }

#if REFRACTION == REFRACTION_ALL
    if (!is_water && (is_glass || is_ice || is_gel || is_nether_portal)) {
        // Exact perspective-correct 3D Snell's Law slab displacement (scales as
        // 1 / back_dist so distant ocean/sky never shifts wildly through a close
        // window) + surface-curvature / PBR-normal angular deflection.
        float eta = is_ice ? (1.0 / 1.31)
                  : (is_gel ? (1.0 / 1.49)
                  : (is_nether_portal ? (1.0 / 1.45) : (1.0 / 1.50)));
        float slab_thick = is_ice ? 0.12
                         : (is_gel ? 0.16
                         : (is_nether_portal ? 0.08 : 0.045));

        vec3 flat_n = (dot(direction_world, tbn[2]) > 0.0) ? -tbn[2] : tbn[2];
        vec3 refract_n = normal;
        if (!has_pbr_normal) {
            vec2 face_uv = (abs(tbn[2].y) > 0.5)
                ? world_pos.xz
                : ((abs(tbn[2].x) > 0.5) ? world_pos.zy : world_pos.xy);
            vec2 perturb = vec2(0.0);
            if (is_glass) {
                // Subtle organic float-glass waviness without block-seam jumps.
                vec2 wave = textureLod(noisetex, face_uv * 0.014, 0.0).rg * 2.0 - 1.0;
                perturb = wave * 0.018;
            } else if (is_ice) {
                // Crystalline frozen ice ripples.
                vec2 w0 = textureLod(noisetex, face_uv * 0.055, 0.0).rg * 2.0 - 1.0;
                vec2 w1 = textureLod(noisetex, face_uv * 0.17, 0.0).rg * 2.0 - 1.0;
                perturb = w0 * 0.14 + w1 * 0.06;
            } else if (is_gel) {
                // Viscous honey/slime gel wobble.
                vec2 w0 = textureLod(noisetex, face_uv * 0.045, 0.0).rg * 2.0 - 1.0;
                perturb = w0 * 0.16;
            } else {
                // Animated nether portal vortex distortion.
                vec2 drift = vec2(sin(frameTimeCounter * 0.7), cos(frameTimeCounter * 0.5)) * 0.03;
                vec2 w0 = textureLod(noisetex, face_uv * 0.05 + drift, 0.0).rg * 2.0 - 1.0;
                perturb = w0 * 0.28;
            }
            refract_n = normalize(tbn[2] + tbn[0] * perturb.x + tbn[1] * perturb.y);
        }

        vec3 oriented_n = (dot(direction_world, refract_n) > 0.0) ? -refract_n : refract_n;
        vec3 r_flat = refract(direction_world, flat_n, eta);
        if (dot(r_flat, r_flat) < 1e-4) {
            r_flat = direction_world;
        }
        vec3 r_pert = refract(direction_world, oriented_n, eta);
        if (dot(r_pert, r_pert) < 1e-4) {
            r_pert = r_flat;
        }

        float back_dist = max(length(view_back_pos), view_dist + 0.05);
        float contact_fade = smoothstep(0.0, 0.25, layer_dist);
        vec2 proj_scale = vec2(gbufferProjection[0][0], gbufferProjection[1][1]) * 0.5;

        // Parallel slab shift projects by 1 / back_dist; surface curvature bends
        // the exit ray over min(layer_dist, 6.0) / back_dist.
        vec3 slab_view = mat3(gbufferModelView) * (r_flat - direction_world);
        vec3 curve_view = mat3(gbufferModelView) * (r_pert - r_flat);
        vec2 target_uv_delta = (
            slab_view.xy * min(layer_dist, slab_thick)
            + curve_view.xy * min(layer_dist, 6.0)
        ) * proj_scale * (contact_fade * rcp(back_dist));
        target_uv_delta = clamp(target_uv_delta, vec2(-0.025), vec2(0.025));

        // Match c1_blend_layers.fsh's exact UV reconstruction scale.
        float c1_factor = rcp(max(view_dist, 1.0)) * min(layer_dist, 8.0) * 0.1;
        vec2 packed_refract = (c1_factor > 1e-4)
            ? clamp(target_uv_delta * rcp(c1_factor), vec2(-1.0), vec2(1.0))
            : vec2(0.0);
        refraction_data.xy = split_2x8(packed_refract.x * 0.5 + 0.5);
        refraction_data.zw = split_2x8(packed_refract.y * 0.5 + 0.5);
    }
#endif

#ifdef PT_REFLECTIONS
    if (defer_translucent_pt_refl) {
        float refl_f0 = (isEyeInWater == 1 && !is_water)
            ? material.f0.x * 0.15
            : material.f0.x;
        float rough_env = cube(1.0 - eff_pt_rough);
        float refl_weight = fresnel_dielectric(NoV, refl_f0).x
            * rough_env * material.ssr_multiplier * fog.a;
        vec3 fn_abs = abs(tbn[2]);
        uint face = (fn_abs.x >= fn_abs.y && fn_abs.x >= fn_abs.z)
            ? (tbn[2].x >= 0.0 ? 1u : 0u)
            : ((fn_abs.y >= fn_abs.z)
                ? (tbn[2].y >= 0.0 ? 3u : 2u)
                : (tbn[2].z >= 0.0 ? 5u : 4u));
        uint sl_q = uint(clamp(round(light_levels.y * 15.0), 0.0, 15.0));
        uint r_q = uint(clamp(round(eff_pt_rough * 20.0), 0.0, 7.0));
        uint w_bit = is_water ? 1u : 0u;
        uint meta_bits = (w_bit << 10u) | (r_q << 7u) | (face << 4u) | sl_q;

#ifdef SKY_REFLECTIONS
        // Deposit a quantized 1-tap sky reflection fallback into colortex13 for
        // water so water seen behind glass/ice/gel never loses its reflection
        // when the front pane overwrites colortex7. When water is the front-most
        // surface, composite1_a.csh subtracts this exact fallback before adding
        // the full PT + SSR reflection.
        if (is_water) {
            vec3 q_normal = decode_unit_vector(encode_unit_vector(normal));
            vec3 q_flat = (face == 0u) ? vec3(-1.0, 0.0, 0.0)
                : ((face == 1u) ? vec3(1.0, 0.0, 0.0)
                : ((face == 2u) ? vec3(0.0, -1.0, 0.0)
                : ((face == 3u) ? vec3(0.0, 1.0, 0.0)
                : ((face == 4u) ? vec3(0.0, 0.0, -1.0) : vec3(0.0, 0.0, 1.0)))));
            vec3 q_refl_dir = reflect(direction_world, q_normal);
            if (dot(q_flat, q_refl_dir) <= 0.0) {
                q_refl_dir = reflect(direction_world, q_flat);
            }
            float q_sl = float(sl_q) * (1.0 / 15.0);
            vec3 water_sky_fb = max0(get_sky_reflection(q_refl_dir, q_sl));
            float fb_lum = dot(water_sky_fb, luminance_weights);
            if (fb_lum > 14.0) {
                water_sky_fb *= (14.0 + 4.0 * log2(1.0 + (fb_lum - 14.0) * 0.25)) / fb_lum;
            }
            water_sky_fb = purkinje_shift(
                water_sky_fb * (refl_weight * PT_REFL_INTENSITY),
                vec2(0.0, q_sl)
            );
            if (!any(isnan(water_sky_fb)) && !any(isinf(water_sky_fb))) {
                fragment_color.rgb += max0(water_sky_fb);
            }
        }
#endif

        // 11-bit bitfield (0..2015) is 100% exact in IEEE 754 FP16 (RGBA16F).
        // For flat stained/tinted glass (!has_pbr_normal), normal == flat_normal
        // from `face`, so xy carries linear Rec.709 glass transmittance (R5G5 +
        // full FP16 B) flagged by negative w so composite1_a.csh can tint any
        // behind-glass water/translucent layer before adding the untinted front
        // glass PT reflection.
        if ((is_stained_glass || is_tinted_glass) && !has_pbr_normal) {
            uint tr5 = uint(clamp(round(glass_tint_709.r * 31.0), 0.0, 31.0));
            uint tg5 = uint(clamp(round(glass_tint_709.g * 31.0), 0.0, 31.0));
            water_refl_data = vec4(
                float(tr5 | (tg5 << 5u)),
                glass_tint_709.b,
                refl_weight,
                -(float(meta_bits) + 1.0)
            );
        } else {
            water_refl_data = vec4(
                encode_unit_vector(normal),
                refl_weight,
                float(meta_bits)
            );
        }
    }
#endif
#endif
}
