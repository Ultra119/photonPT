/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/c1_blend_layers
  Combine:
   - Solid layer
   - Translucent layer
   - Fog
   - Clouds in front of translucents
   - LoD water
   - Rainbow

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 fragment_color;

/* RENDERTARGETS: 0 */

#ifdef BLOOMY_FOG
layout(location = 1) out float bloomy_fog;

/* RENDERTARGETS: 0,3 */
#endif

in vec2 uv;

flat in vec3 ambient_color;
flat in vec3 water_ambient_color;
flat in vec3 light_color;

#ifdef WORLD_OVERWORLD
#include "/include/fog/overworld/parameters.glsl"
flat in OverworldFogParameters fog_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;

uniform sampler2D colortex0; // scene color
uniform sampler2D colortex3; // refraction data
uniform sampler2D colortex4; // sky map
uniform sampler2D colortex5; // scene history
uniform sampler2D colortex6; // volumetric fog scattering
uniform sampler2D colortex7; // volumetric fog transmittance
uniform sampler2D colortex11; // clouds history
uniform sampler2D colortex12; // clouds data
uniform sampler2D colortex13; // rendered translucent layer
uniform sampler2D colortex2; // stained glass optical filter data

#ifdef LOD_MOD_ACTIVE
uniform sampler2D colortex1; // distant water gbuffer
#endif

uniform sampler2D depthtex0;
uniform sampler2D depthtex1;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform mat4 shadowModelView;
uniform mat4 shadowProjection;

uniform vec3 cameraPosition;
uniform vec3 previousCameraPosition;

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
uniform float eyeAltitude;
uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;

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

// ------------
//   Includes
// ------------

#define SSRT_LOD
#define TEMPORAL_REPROJECTION

#include "/include/fog/simple_fog.glsl"
#include "/include/misc/lightning_flash.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/material_masks.glsl"
#include "/include/sky/projection.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/space_conversion.glsl"

#ifdef WORLD_OVERWORLD
#include "/include/fog/overworld/analytic.glsl"
#include "/include/sky/clouds/sampling.glsl"

#if defined CLOUD_SHADOWS || defined LOD_MOD_ACTIVE
uniform sampler2D colortex8;
uniform mat4 shadowModelViewInverse;

#include "/include/lighting/cloud_shadows.glsl"
#endif
#endif

#ifdef LOD_MOD_ACTIVE
#include "/include/misc/distant_water.glsl"
#endif

#if defined WORLD_OVERWORLD
// Split the existing air integral at the effective cloud depth. Estimate
// only the extinction in front, preserving the sampled light shafts. Light
// from farther fog crosses the cloud, whereas cloud light traverses only
// the near part of the fog. No inverse of cloud transmission is needed.
vec3 blend_air_and_cloud(
    vec3 scene, vec3 fog_light, vec3 fog_transmission,
    vec4 cloud, float cloud_distance, vec3 direction
) {
    vec3 result = scene * fog_transmission + fog_light;
#ifdef LOD_MOD_ACTIVE
    float fog_range = float(lod_render_distance);
#else
    float fog_range = far;
#endif
    if (cloud.a < 1.0 && cloud_distance < fog_range && isEyeInWater == 0) {
        vec2 mass = air_fog_analytic_airmass(cameraPosition, direction, cloud_distance);
        vec3 front = exp(-fog_params.rayleigh_scattering_coeff * mass.x
                         -fog_params.mie_extinction_coeff * mass.y);
        vec3 difference = max0(front - fog_transmission);
        vec3 behind = difference / max(1.0 - fog_transmission, eps);
        result += cloud.rgb * difference - (1.0 - cloud.a) * behind * fog_light;
    }
    return result;
}
#endif

vec3 apply_glass_filter(vec3 background_color, vec4 glass_filter_data) {
    if (glass_filter_data.a <= 0.5) {
        return background_color;
    }

    return background_color * glass_filter_data.rgb;
}

vec3 blend_layers_with_fog(
    vec3 background_color,
    vec4 translucent_color,
    vec4 glass_filter_data,
    vec3 front_position_world,
    vec3 back_position_world,
    float foreground_transmittance,
    bool is_translucent,
    bool is_water_surface,
    bool is_sky,
    bool front_is_hand,
    bool back_is_hand
) {
    if (back_is_hand) {
        if (is_translucent) {
            background_color
                = apply_glass_filter(background_color, glass_filter_data);
        }

        return background_color * (1.0 - translucent_color.a)
            + translucent_color.rgb;
    }

    // Apply analytic air fog behind translucents (skip when looking into water).

#if defined WORLD_OVERWORLD
    if (is_translucent && !(is_water_surface && isEyeInWater != 1)) {
#ifdef CLOUD_SHADOWS
        vec3 fog_mid_scene = is_sky
            ? (front_position_world - cameraPosition)
            : (0.5 * (front_position_world + back_position_world)
               - cameraPosition);
        float behind_fog_shadow = get_cloud_shadows_fast(colortex8, fog_mid_scene);
#else
        const float behind_fog_shadow = 1.0;
#endif
        mat2x3 analytic_fog = air_fog_analytic(
            front_position_world,
            back_position_world,
            is_sky,
            eye_skylight,
            behind_fog_shadow
        );

        background_color = background_color * analytic_fog[1]
            + foreground_transmittance * analytic_fog[0];
    }
#endif

    if (is_translucent && glass_filter_data.a > 0.5) {
        // Physical optical filter for stained glass. The marker now lives in
        // colortex2, so water refraction data in colortex3 cannot trigger it.
        background_color
            = apply_glass_filter(background_color, glass_filter_data);
        return background_color * (1.0 - translucent_color.a)
            + translucent_color.rgb;
    }

    // Apply RGB Beer-Lambert water transmittance from colortex2 (default 1.0).
    if (is_translucent) {
        background_color *= glass_filter_data.rgb;
    }

    return background_color * (1.0 - translucent_color.a)
        + translucent_color.rgb;
}

#if defined VL
// Depth-aware 3x3 bilateral upsample for half-res VL fog (colortex6/7).
void sample_vl_bilateral(
    vec2 coord,
    float center_guide,
    bool center_is_sky,
    out vec3 out_transmittance,
    out vec3 out_scattering
) {
    ivec2 vl_size = textureSize(colortex6, 0);
    ivec2 vl_max = vl_size - 1;
    vec2 vl_pos = coord * vec2(vl_size) - 0.5;
    ivec2 center = clamp(ivec2(floor(vl_pos + 0.5)), ivec2(0), vl_max);

    vec3 trans_sum = vec3(0.0);
    vec3 scat_sum = vec3(0.0);
    float weight_sum = 0.0;

    float best_diff = 1e6;
    vec3 best_trans = vec3(1.0);
    vec3 best_scat = vec3(0.0);

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            ivec2 tap = clamp(center + ivec2(dx, dy), ivec2(0), vl_max);
            vec4 t6 = texelFetch(colortex6, tap, 0);
            vec3 t7 = texelFetch(colortex7, tap, 0).rgb;
            float tap_guide = t6.a;
            bool tap_is_sky = tap_guide > 0.995;

            float diff = abs(tap_guide - center_guide);
            if (diff < best_diff) {
                best_diff = diff;
                best_trans = t6.rgb;
                best_scat = t7;
            }

            vec2 delta = vec2(tap) - vl_pos;
            float w_spatial = exp(-0.75 * dot(delta, delta));
            float w_depth;
            if (center_is_sky) {
                w_depth = tap_is_sky ? 1.0 : 0.0;
            } else {
                w_depth = tap_is_sky ? 0.0 : exp(-diff * diff * 1600.0);
            }

            float w = w_spatial * w_depth;
            trans_sum += t6.rgb * w;
            scat_sum += t7 * w;
            weight_sum += w;
        }
    }

    if (weight_sum > 1e-4) {
        float inv_w = rcp(weight_sum);
        out_transmittance = trans_sum * inv_w;
        out_scattering = scat_sum * inv_w;
    } else {
        out_transmittance = best_trans;
        out_scattering = best_scat;
    }
}
#endif

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

    // Sample textures

    float front_depth = texelFetch(depthtex0, texel, 0).x;
    float back_depth = texelFetch(depthtex1, texel, 0).x;

    vec4 refraction_data = texelFetch(colortex3, texel, 0);
    vec4 glass_filter_data = texelFetch(colortex2, texel, 0);
    vec4 translucent_color = texelFetch(colortex13, texel, 0);

    // LoD mod support

#ifdef LOD_MOD_ACTIVE
    float front_depth_lod = texelFetch(lod_depth_tex, texel, 0).x;
    float back_depth_lod = texelFetch(lod_depth_tex_solid, texel, 0).x;

    bool front_is_lod_terrain = is_lod_terrain(front_depth, front_depth_lod);
    bool back_is_lod_terrain = is_lod_terrain(back_depth, back_depth_lod);

    bool is_translucent_lod = front_depth_lod != back_depth_lod;
#else
#define front_depth_lod front_depth
#define back_depth_lod back_depth
#define front_is_lod_terrain false
#define back_is_lod_terrain false
#define is_translucent_lod false
#endif

    bool is_translucent = front_depth != back_depth;
    bool is_sky = back_depth == 1.0 && back_depth_lod == 1.0;
    bool is_glass_filter = is_translucent && glass_filter_data.a > 0.5;
    bool is_water_surface
        = is_translucent && !is_glass_filter && refraction_data != vec4(0.0);

    // Space conversions

    bool front_is_hand;
    bool back_is_hand;
    fix_hand_depth(front_depth, front_is_hand);
    fix_hand_depth(back_depth, back_is_hand);

    vec3 front_position_screen
        = vec3(uv, front_is_lod_terrain ? front_depth_lod : front_depth);
    bool still_sky = is_sky && !is_translucent && !is_translucent_lod
        && isEyeInWater == 0 && sky_is_stationary(colortex4);
    vec3 front_position_view = screen_to_view_space(
        front_position_screen,
        !still_sky,
        front_is_lod_terrain
    );
    vec3 front_position_scene = view_to_scene_space(front_position_view);
    vec3 front_position_world = front_position_scene + cameraPosition;

    vec3 back_position_screen
        = vec3(uv, back_is_lod_terrain ? back_depth_lod : back_depth);
    vec3 back_position_view
        = screen_to_view_space(back_position_screen, !still_sky, back_is_lod_terrain);
    vec3 back_position_world
        = view_to_scene_space(back_position_view) + cameraPosition;

    vec3 direction_world;
    float view_distance;
    length_normalize(
        front_position_scene - gbufferModelViewInverse[3].xyz,
        direction_world,
        view_distance
    );

#if defined VL
    bool front_is_sky = front_depth == 1.0 && !front_is_lod_terrain;
    float front_vl_dist = length(front_position_view);
    float front_vl_guide = front_is_sky
        ? 1.0
        : min(front_vl_dist / (front_vl_dist + 64.0), 0.99);
    vec3 fog_transmittance, fog_scattering;
    sample_vl_bilateral(
        uv, front_vl_guide, front_is_sky, fog_transmittance, fog_scattering
    );
#endif

    // Refraction

    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = clamp(
        ivec2(ceil(vec2(full_size) * taau_render_scale - 0.5)),
        ivec2(1),
        full_size
    );
    vec2 fb_min = vec2(0.5) / vec2(full_size);
    vec2 fb_max = (vec2(full_active) - 0.5) / vec2(full_size);

    vec2 refracted_uv = uv;
    float layer_dist = abs(view_distance - length(back_position_view));

#if REFRACTION != REFRACTION_OFF
    if (is_translucent && !is_glass_filter
        && refraction_data != vec4(0.0)) {
        vec2 normal_tangent = vec2(
            unsplit_2x8(refraction_data.xy) * 2.0 - 1.0,
            unsplit_2x8(refraction_data.zw) * 2.0 - 1.0
        );

        vec2 candidate_uv = uv
            + normal_tangent.xy * rcp(max(view_distance, 1.0))
                * min(layer_dist, 8.0) * (0.1 * REFRACTION_INTENSITY);

        // Validate the refracted sample in the scaled framebuffer domain and
        // compare positive linear view depth across vanilla and LoD providers.
        if (clamp01(candidate_uv) == candidate_uv) {
            vec2 candidate_fb
                = clamp(candidate_uv * taau_render_scale, fb_min, fb_max);
            ivec2 refracted_texel = clamp(
                ivec2(candidate_fb * vec2(full_size)),
                ivec2(0),
                full_active - 1
            );
            float depth_refracted = texelFetch(depthtex1, refracted_texel, 0).x;
            float z_refracted;
#ifdef LOD_MOD_ACTIVE
            if (depth_refracted >= 1.0) {
                float depth_lod_ref
                    = texelFetch(lod_depth_tex_solid, refracted_texel, 0).x;
                z_refracted = depth_lod_ref < 1.0
                    ? screen_to_view_space_depth(
                          lod_projection_matrix_inverse,
                          depth_lod_ref
                      )
                    : 1e6;
            } else
#endif
            {
                fix_hand_depth(depth_refracted);
                z_refracted = depth_refracted < 1.0
                    ? screen_to_view_space_depth(
                          gbufferProjectionInverse,
                          depth_refracted
                      )
                    : 1e6;
            }

            if (z_refracted >= -front_position_view.z) {
                refracted_uv = candidate_uv;
            }
        }
    }
#endif

    vec2 refracted_fb_uv
        = clamp(refracted_uv * taau_render_scale, fb_min, fb_max);
    fragment_color = texture(colortex0, refracted_fb_uv).rgb;
    // Deferred shading already integrated clouds over the opaque surface.
    // Keep its background premultiplied by cloud transmission, separating
    // only the foreground source while blending water, glass and fog.
    vec4 foreground = vec4(0.0, 0.0, 0.0, 1.0);
#if defined WORLD_OVERWORLD
    float cloud_distance;
    vec4 cloud = read_clouds_and_aurora(refracted_uv, cloud_distance);
    if (cloud_distance < view_distance && !front_is_hand && !back_is_hand) {
        foreground = cloud;
        fragment_color -= foreground.rgb;
        translucent_color.rgb *= foreground.a;
    }
#endif
    vec3 original_color = fragment_color;

    // Draw LoD water

#if defined LOD_MOD_ACTIVE
    if (front_depth_lod != back_depth_lod) {
        // if there is a layer of LoD water behind the translucent layer, these
        // will store the position of that layer
        vec3 lod_position_screen = front_position_screen;
        vec3 lod_position_view = front_position_view;
        vec3 lod_position_world = front_position_world;

        // detect whether translucent LoD terrain may be behind the translucent
        // layer
        float z_mc
            = screen_to_view_space_depth(gbufferProjectionInverse, front_depth);
        float z_lod = screen_to_view_space_depth(
            lod_projection_matrix_inverse,
            front_depth_lod
        );

        const float error_margin = 1.0;
        bool lod_behind_translucent
            = z_lod > z_mc + error_margin && back_depth == 1.0;

        if (front_is_lod_terrain || lod_behind_translucent) {
            if (lod_behind_translucent) {
                lod_position_screen = vec3(uv, front_depth_lod);
                lod_position_view = screen_to_view_space(
                    lod_projection_matrix_inverse,
                    lod_position_screen,
                    true
                );
                lod_position_world
                    = view_to_scene_space(lod_position_view) + cameraPosition;
            }

            // Unpack gbuffer data

            vec4 gbuffer_data = texelFetch(colortex1, texel, 0);
#ifdef VOXY
            // Opaque LoD pixels still hold their original G-buffer here.
            bool is_water = is_translucent_lod
                && unpack_unorm_2x8(gbuffer_data.y).y > 0.0;
#endif

            mat4x2 data = mat4x2(
                unpack_unorm_2x8(gbuffer_data.x),
                unpack_unorm_2x8(gbuffer_data.y),
                unpack_unorm_2x8(gbuffer_data.z),
                unpack_unorm_2x8(gbuffer_data.w)
            );

            vec3 tint = vec3(data[0], data[1].x);
            vec3 flat_normal = decode_unit_vector(data[2]);
            vec2 light_levels = data[3];

#ifdef DISTANT_HORIZONS
            uint material_mask = uint(255.0 * data[1].y);
            bool is_water = material_mask == MATERIAL_WATER;
#else
            float water_alpha = data[1].y;
#endif

            if (is_water) { // Water
                vec3 water_transmittance;
                vec3 water_color = draw_distant_water(
                    lod_position_screen,
                    lod_position_view,
                    lod_position_world,
                    direction_world,
                    flat_normal,
                    tint,
                    light_levels,
                    length_knowing_direction(
                        cameraPosition - lod_position_world,
                        direction_world
                    ),
                    length_knowing_direction(
                        lod_position_world - back_position_world,
                        direction_world
                    ),
                    water_transmittance
                );

                fragment_color = fragment_color * water_transmittance
                    + foreground.a * water_color;
            }

            back_position_world = lod_behind_translucent
                ? lod_position_world
                : back_position_world;
        }
    }
#endif

    // Blend layers

    fragment_color = blend_layers_with_fog(
        fragment_color,
        translucent_color,
        glass_filter_data,
        front_position_world,
        back_position_world,
        foreground.a,
        is_translucent,
        is_water_surface,
        is_sky,
        front_is_hand,
        back_is_hand
    );

    // Border fog

#ifdef BORDER_FOG
    fragment_color = mix(
        original_color,
        fragment_color,
        border_fog(front_position_scene, direction_world)
    );
#endif

    fragment_color += foreground.rgb;

    // Blend fog

#if defined VL
    // Volumetric fog

#if defined WORLD_OVERWORLD
    fragment_color = blend_air_and_cloud(
        fragment_color, fog_scattering, fog_transmittance,
        foreground, cloud_distance, direction_world
    );
#else
    fragment_color = fragment_color * fog_transmittance + fog_scattering;
#endif

#ifdef BLOOMY_FOG
    bloomy_fog
        = clamp01(dot(fog_transmittance, vec3(luminance_weights_rec2020)));
    bloomy_fog = isEyeInWater == 1.0 ? sqrt(bloomy_fog) : bloomy_fog;
#endif
#endif

#if !defined VL
    // Analytic fog

    if (isEyeInWater == 1) {
        // Underwater fog
        vec3 uw_light_dir = light_dir;
#ifdef SNELLS_WINDOW
        if (light_dir.y > 0.0) {
            const float air_over_water = 1.000293 / 1.333;
            uw_light_dir
                = -refract(-light_dir, vec3(0.0, 1.0, 0.0), air_over_water);
        }
#endif
        float LoV = dot(direction_world, uw_light_dir);
        const vec3 underwater_abs
            = vec3(
                  WATER_ABSORPTION_R_UNDERWATER,
                  WATER_ABSORPTION_G_UNDERWATER,
                  WATER_ABSORPTION_B_UNDERWATER
              )
            * rec709_to_working_color * 0.85;

        mat2x3 analytic_fog = water_fog_simple(
            light_color,
            water_ambient_color,
            underwater_abs,
            vec2(0.0, eye_skylight),
            view_distance,
            LoV,
            15.0 * (1.0 - eye_skylight)
        );

        fragment_color *= analytic_fog[1];
        fragment_color += analytic_fog[0];

#ifdef BLOOMY_FOG
        bloomy_fog = sqrt(clamp01(dot(analytic_fog[1], vec3(0.33))));
#endif
    } else {
#if defined WORLD_OVERWORLD
        // Overworld fog
#ifdef CLOUD_SHADOWS
#ifdef LOD_MOD_ACTIVE
        float fog_end = float(lod_render_distance);
#else
        float fog_end = far;
#endif
        vec3 fog_sample_scene = is_sky
            ? direction_world * (0.5 * fog_end)
            : 0.5 * front_position_scene;
        float analytic_fog_shadow
            = get_cloud_shadows_fast(colortex8, fog_sample_scene);
#else
        const float analytic_fog_shadow = 1.0;
#endif

        mat2x3 analytic_fog = air_fog_analytic(
            cameraPosition,
            front_position_world,
            is_sky,
            eye_skylight,
            analytic_fog_shadow
        );

        fragment_color = blend_air_and_cloud(
            fragment_color, analytic_fog[0], analytic_fog[1],
            foreground, cloud_distance, direction_world
        );

#ifdef BLOOMY_FOG
        bloomy_fog
            = clamp01(dot(analytic_fog[1], vec3(luminance_weights_rec2020)));
        bloomy_fog = isEyeInWater == 1 ? sqrt(bloomy_fog) : bloomy_fog;
#endif
#else
#ifdef BLOOMY_FOG
        bloomy_fog = 1.0;
#endif
#endif
    }
#endif

#ifdef BLOOMY_FOG
#if defined WORLD_NETHER
    bloomy_fog
        = spherical_fog(
              view_distance,
              nether_fog_start,
              nether_bloomy_fog_density
          ) * 0.33
        + 0.67;
#elif defined WORLD_END
    bloomy_fog = bloomy_fog * 0.5 + 0.5;
#endif
#endif
}
