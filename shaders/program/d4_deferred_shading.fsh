/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d4_deferred_shading:
  Shade terrain and entities, draw sky

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 fragment_color;
layout(location = 1) out vec4 colortex3_clear;
layout(location = 2) out vec4 optical_filter_clear;

#ifdef VOXY
layout(location = 3) out vec4 front_surface_data;
/* RENDERTARGETS: 0,3,2,1 */
#else
/* RENDERTARGETS: 0,3,2 */
#endif

in vec2 uv;

flat in vec3 ambient_color;
flat in vec3 light_color;
flat in vec3 sky_fallback_color;
flat in vec3 sky_sh_side;
flat in vec3 sky_sh_x;
flat in vec3 sky_sh_z;

#if defined WORLD_OVERWORLD
flat in vec3 sun_color;
flat in vec3 moon_color;

#include "/include/fog/overworld/parameters.glsl"
flat in OverworldFogParameters fog_params;


flat in float rainbow_amount;
flat in float sky_overcast;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;

uniform sampler2D colortex0; // skytextured output
uniform sampler2D colortex1; // gbuffer 0
uniform sampler2D colortex2; // gbuffer 1
uniform sampler2D colortex3; // OF damage overlay, armor glint
uniform sampler2D colortex4; // sky map
uniform sampler2D colortex5; // previous frame color
uniform sampler2D colortex6; // ambient lighting data
uniform sampler2D colortex7; // previous frame fog scattering
uniform sampler2D colortex11; // clouds history
uniform sampler2D colortex12; // clouds data

#if defined WORLD_OVERWORLD && defined GALAXY
uniform sampler2D colortex13;
#define galaxy_sampler colortex13
#endif

#ifdef CLOUD_SHADOWS
uniform sampler2D colortex8; // cloud shadow map
#endif

uniform sampler3D depthtex0; // atmosphere scattering LUT
uniform sampler2D depthtex1;

#if !defined WORLD_NETHER && !defined SHADOW_PCF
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

uniform float eyeAltitude;
uniform float near;
uniform float far;

uniform int worldTime;
uniform int moonPhase;
uniform float sunAngle;
uniform float rainStrength;
uniform float wetness;

uniform int frameCounter;
uniform float frameTimeCounter;

uniform int isEyeInWater;
uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;
uniform vec3 view_light_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

uniform float biome_cave;
uniform float biome_may_rain;
uniform float biome_may_snow;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

uniform float world_age;
uniform float eye_skylight;

/*
const bool colortex5MipmapEnabled = true;
const bool colortex11MipmapEnabled = true;
*/

// ------------
//   Includes
// ------------

#define ATMOSPHERE_SCATTERING_LUT depthtex0
#define TEMPORAL_REPROJECTION


#include "/include/fog/simple_fog.glsl"
#ifdef RTGI_WORLD_CACHE
#define RTGI_WORLD_CACHE_READONLY
#include "/include/lighting/rt/rtgi_world_cache.glsl"
#endif
#include "/include/lighting/diffuse_lighting.glsl"
#include "/include/lighting/rt/rt_ao_history.glsl"
#include "/include/lighting/rt/rtgi_opaque_depth.glsl"
#include "/include/lighting/shadows/common.glsl"
#include "/include/lighting/shadows/distortion.glsl"
#if (defined WORLD_OVERWORLD || defined WORLD_END) && defined SHADOW_PCF
#define SHADOW_DENOISE_READONLY
#include "/include/lighting/shadows/shadow_denoise.glsl"
#else
#include "/include/lighting/shadows/pcss.glsl"
#include "/include/lighting/shadows/ssrt.glsl"
#endif
#include "/include/lighting/specular_lighting.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/purkinje_shift.glsl"
#include "/include/sky/sky.glsl"
#include "/include/surface/material.glsl"
#include "/include/surface/rain_puddles.glsl"
#include "/include/utility/bicubic.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/space_conversion.glsl"

#if defined WORLD_OVERWORLD
#include "/include/sky/clouds/sampling.glsl"
#include "/include/sky/rainbow.glsl"
#endif

#if defined CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

float sample_rt_ao(
    ivec2 pixel, ivec2 full_size, vec2 jitter, vec3 view_pos, vec3 world_normal,
    uint kind
) {
    if (RT_AO_STRENGTH <= 0.0 || kind != rtgi_world || view_pos.z >= 0.0) {
        return 1.0;
    }

    RtgiGrid grid = rt_ao_grid(full_size, textureSize(colortex6, 0));
    if (!rtgi_in_bounds(pixel, grid.full_active) || any(equal(grid.gi_active, ivec2(0)))) {
        return 1.0;
    }

    ivec2 base;
    vec2 fraction;
    rtgi_footprint(vec2(pixel) + 0.5, grid, base, fraction);
    mat3 rotation = mat3(gbufferModelView);
    vec3 normal = rotation * world_normal;
    float footprint = rtgi_view_footprint(-view_pos.z, grid.gi_active, gbufferProjection);
    float chord = rt_ao_chord(view_pos, normal, footprint);
    float sum = 0.0;
    float weight_sum = 0.0;

    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            ivec2 tap = base + offset;
            float weight = rtgi_bilinear_weight(offset, fraction);
            if (weight <= 0.0 || !rtgi_in_bounds(tap, grid.gi_active)) {
                continue;
            }
            vec4 sample_value = texelFetch(colortex6, tap, 0);
            vec3 tap_view;
            if (!rt_ao_view_pos(sample_value, tap, grid, jitter, gbufferProjection, tap_view)) {
                continue;
            }
            vec3 tap_normal = rotation * decode_unit_vector(unpack_unorm_2x8(sample_value.a));
            weight *= rtgi_geometry_weight(tap_view - view_pos, normal, tap_normal, footprint, chord);
            sum += weight * sample_value.r;
            weight_sum += weight;
        }
    }
    return weight_sum > 1e-4 ? sum / weight_sum : 1.0;
}

void main() {
    colortex3_clear = vec4(0.0);
    // G-buffer 1 is no longer needed after this pass. Initialize its other
    // bank for multiplicative glass/water transmission before translucents.
    optical_filter_clear = vec4(1.0, 1.0, 1.0, 0.0);

    ivec2 texel = ivec2(gl_FragCoord.xy);

    // Sample textures

    float depth = texelFetch(combined_depth_tex, texel, 0).x;
    vec4 gbuffer_data_0 = texelFetch(colortex1, texel, 0);
#if defined NORMAL_MAPPING || defined SPECULAR_MAPPING
    vec4 gbuffer_data_1 = texelFetch(colortex2, texel, 0);
#endif
    vec4 overlays = texelFetch(colortex3, texel, 0);

    RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
    bool is_hand = surface.kind == rtgi_hand;
    bool is_sky = surface.kind == rtgi_sky;
#ifdef LOD_MOD_ACTIVE
    bool is_lod = surface.kind == rtgi_lod;
    float depth_lod = is_lod ? surface.depth : rtgi_lod_depth(texel);
#endif
#ifdef VOXY
    // Voxy draws both layers before deferred. Keep the opaque G-buffer for
    // lighting and pass the front layer to fog and water on the next bank.
    float front_depth_lod = texelFetch(lod_depth_tex, texel, 0).r;
    bool voxy_translucent = (is_lod || is_sky) && front_depth_lod < depth_lod;
    front_surface_data = voxy_translucent ? texelFetch(colortex2, texel, 0) : gbuffer_data_0;
#endif

    // Space conversions

    ivec2 full_size = textureSize(depthtex1, 0);
    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 position_view = rtgi_opaque_view_pos(surface, gl_FragCoord.xy, full_size, jitter);
    vec3 position_scene = view_to_scene_space(position_view);
    vec3 position_world = position_scene + cameraPosition;
    vec3 direction_world
        = normalize(position_scene - gbufferModelViewInverse[3].xyz);

#if defined WORLD_OVERWORLD
    // Read clouds/aurora/crepuscular rays

    float clouds_apparent_distance;
    vec4 clouds_and_aurora
        = read_clouds_and_aurora(uv, clouds_apparent_distance);
#endif

    if (is_sky) {
#if defined WORLD_OVERWORLD
        vec3 sky_dir = direction_world;
#ifdef TAA
        // Match the stable cloud ray, retaining subpixel sampling at the
        // sun and moon discs and for the underwater refraction boundary.
        if (isEyeInWater == 0 && sky_is_stationary(colortex4)
            && dot(sky_dir, sun_dir) < cos(sun_angular_radius + 0.01)
            && dot(sky_dir, moon_dir) < cos(moon_angular_radius + 0.01)) {
            vec3 ray = rtgi_unproject(gl_FragCoord.xy, 0.5, full_size,
                                      vec2(0.0), gbufferProjectionInverse);
            sky_dir = normalize(mat3(gbufferModelViewInverse) * ray);
        }
#endif
#ifdef SNELLS_WINDOW
        if (isEyeInWater == 1 && direction_world.y > 0.0) {
            // Refract underwater sky rays across the water->air interface so
            // the full 180-degree hemisphere (including a low sun) compresses
            // cleanly into the ~97-degree Snell's window cone.
            vec3 refracted = refract(
                direction_world,
                vec3(0.0, -1.0, 0.0),
                water_n / air_n
            );
            sky_dir = dot(refracted, refracted) > 0.0
                ? refracted
                : normalize(vec3(direction_world.x, 0.002, direction_world.z));
        }
#endif
        vec3 atmosphere = atmosphere_scattering(
            sky_dir,
            sun_color,
            sun_dir,
            moon_color,
            moon_dir,
            /* use_klein_nishina_phase */ true
        );
        fragment_color = draw_sky(
            sky_dir,
            atmosphere,
            clouds_and_aurora,
            clouds_apparent_distance,
            sky_overcast
        );
#else
        fragment_color = draw_sky(direction_world);
#endif

        // Apply common fog
        vec4 fog = common_fog(far, true);
        fragment_color = mix(fog.rgb, fragment_color.rgb, fog.a);

        // Apply purkinje shift
        fragment_color = purkinje_shift(fragment_color, vec2(0.0, 1.0));
    } else { // Terrain
        // Unpack gbuffer data

        mat4x2 data = mat4x2(
            unpack_unorm_2x8(gbuffer_data_0.x),
            unpack_unorm_2x8(gbuffer_data_0.y),
            unpack_unorm_2x8(gbuffer_data_0.z),
            unpack_unorm_2x8(gbuffer_data_0.w)
        );

        vec3 albedo = vec3(data[0], data[1].x);
        uint material_mask = uint(round(255.0 * data[1].y));
        vec3 flat_normal = decode_unit_vector(data[2]);
        vec2 light_levels = data[3];

        uint overlay_id = uint(255.0 * overlays.a);
        albedo = overlay_id == 0u ? albedo + overlays.rgb
                                  : albedo; // enchantment glint
        albedo = overlay_id == 1u && !is_hand
            ? 2.0 * albedo * overlays.rgb
            : albedo; // damage overlay

        // Get material and normal

        Material material = material_from(
            albedo,
            material_mask,
            position_world,
            flat_normal,
            light_levels
        );

        vec3 normal = flat_normal;
        bool parallax_shadow = false;

#ifdef LOD_MOD_ACTIVE
        if (!is_lod) {
#endif

#ifdef NORMAL_MAPPING
            normal = decode_unit_vector(gbuffer_data_1.xy);
#endif

#ifdef SPECULAR_MAPPING
            vec4 specular_map = vec4(
                unpack_unorm_2x8(gbuffer_data_1.z),
                unpack_unorm_2x8(gbuffer_data_1.w)
            );
            decode_specular_map(specular_map, material, parallax_shadow);
#elif defined NORMAL_MAPPING
        parallax_shadow = gbuffer_data_1.z >= 0.5;
#endif

#ifdef LOD_MOD_ACTIVE
        }
#endif

        // Rain puddles

#if defined WORLD_OVERWORLD && defined RAIN_PUDDLES
        if (wetness > eps && biome_may_rain > eps) {
            bool puddle = get_rain_puddles(
                position_world,
                flat_normal,
                light_levels,
                material.porosity,
                material_mask,
                normal,
                material.albedo,
                material.f0,
                material.roughness,
                material.ssr_multiplier
            );
        }
#endif

        float ao = sample_rt_ao(texel, full_size, jitter, position_view, flat_normal, surface.kind);

        // Calculate lighting dot products

        float NoL = dot(normal, light_dir);
        float NoV = clamp01(dot(normal, -direction_world));
        float LoV = dot(light_dir, -direction_world);
        float halfway_norm = inversesqrt(max(2.0 * LoV + 2.0, 1e-6));
        float NoH = (NoL + NoV) * halfway_norm;
        float LoH = LoV * halfway_norm + halfway_norm;

        // Cloud shadows

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
        float cloud_shadows = get_cloud_shadows(colortex8, position_scene);
#else
        const float cloud_shadows = 1.0;
#endif

        // Shadows

#if defined WORLD_OVERWORLD || defined WORLD_END
        vec3 shadows = vec3(0.0);
        float shadow_distance_fade = 1.0;
        float sss_depth = 0.0;
        bool has_direct_light = (cloud_shadows * max_of(light_color)) > 1e-4;

        if (has_direct_light && (NoL > 1e-3 || material.sss_amount > 1e-3)) {
#ifdef SHADOW_PCF
            // Read spatiotemporally denoised direct shadow + SSS depth from
            // deferred3_e..g (bufferObject.2).
            vec4 denoised_shadow = shadow_load_output(texel, full_size);
            shadows = denoised_shadow.rgb;
            sss_depth = denoised_shadow.a;
#ifndef SHADOW_SSRT
            vec3 shadow_view_pos = transform(shadowModelView, position_scene);
            vec3 shadow_clip_pos = project_ortho(shadowProjection, shadow_view_pos);
            vec3 shadow_screen_pos = distort_shadow_space(shadow_clip_pos) * 0.5 + 0.5;
            shadow_distance_fade = get_shadow_distance_fade(position_scene, shadow_screen_pos);
#else
            shadow_distance_fade = 0.0;
#endif
#else
            // Calculate near shadows
            vec3 shadow_near = vec3(0.0);
            float shadow_distant = 0.0;
            float sss_depth_near = 0.0;
            float sss_depth_distant = 0.0;

            shadow_near = get_filtered_shadows(
                position_scene,
                flat_normal,
                light_levels.y,
                cloud_shadows,
                material.sss_amount,
                shadow_distance_fade,
                sss_depth_near
            );
#ifdef WORLD_OVERWORLD
            if (surface.kind == rtgi_world && shadow_distance_fade < 1.0) {
                shadow_near = resolve_cave_shadow(
                    shadow_near, position_scene, flat_normal, light_levels.y
                );
            }
#endif

            // Calculate distant shadows
            if (shadow_distance_fade >= eps) {
#ifdef SHADOW_SSRT
                shadow_distant = get_screen_space_shadows(
                    uv,
                    position_view,
                    depth,
#ifdef LOD_MOD_ACTIVE
                    depth_lod,
#endif
                    light_levels.y,
                    material.sss_amount > eps,
                    sss_depth_distant
                );
#else
                shadow_distant = get_lightmap_shadows(light_levels.y);
#endif
            }

            shadows = mix(
                shadow_near,
                vec3(shadow_distant),
                clamp01(shadow_distance_fade)
            );

#ifdef SHADOW_SSRT
            if (NoL > 1e-3 && max_of(shadows) > eps && !is_hand
#ifdef LOD_MOD_ACTIVE
                && !is_lod
#endif
                && shadow_distance_fade < 1.0
            ) {
                vec3 flat_normal_view = mat3(gbufferModelView) * flat_normal;
                shadows *= get_contact_shadow(position_view, flat_normal_view);
            }
#endif

            sss_depth = mix(
                sss_depth_near,
                sss_depth_distant,
                clamp01(shadow_distance_fade)
            );
#endif

            // Apply parallax shadow (kept per-texel outside spatial denoiser)
#if defined POM && defined POM_SHADOW \
    && (defined SPECULAR_MAPPING || defined NORMAL_MAPPING)
            shadows *= float(!parallax_shadow);
#endif
        }
#else
        const vec3 shadows = vec3(1.0);
        const float shadow_distance_fade = 1.0;
        const float sss_depth = 0.0;
#endif

        // Diffuse lighting

        vec3 indirect_radiance = sample_rtgi_diffuse(
            texel, full_size, position_view, position_scene, flat_normal,
            material_mask, surface.kind, light_levels, cloud_shadows,
            max_of(shadows)
        ) * RTGI_INTENSITY;
        fragment_color = get_diffuse_lighting(
            material,
            position_scene,
            normal,
            flat_normal,
            normal, // Deferred RTGI does not use a bent-normal probe offset.
            shadows,
            light_levels,
            ao,
            sss_depth,
#ifdef CLOUD_SHADOWS
            cloud_shadows,
#endif
#ifdef SHADOW_SSRT
            0.0,
#else
            shadow_distance_fade,
#endif
            NoL,
            NoV,
            NoH,
            LoV,
            indirect_radiance
        );

        // Specular highlight

#if defined WORLD_OVERWORLD || defined WORLD_END
        if (has_direct_light && NoL > eps && max_of(shadows) > eps) {
            fragment_color += get_specular_highlight(material, NoL, NoV, NoH, LoV, LoH)
                * light_color * shadows * cloud_shadows;
        }
#endif

        // Specular reflections

#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS
        if (material.ssr_multiplier > eps) {
            mat3 tbn = get_tbn_matrix(normal);

            fragment_color += get_specular_reflections(
                material,
                tbn,
                vec3(uv, depth),
                position_view,
                position_world,
                normal,
                flat_normal,
                direction_world,
                direction_world * tbn,
                light_levels.y,
                false
            );
        }
#endif

        // Apply fog

        float view_distance = length(position_view);

#ifdef BORDER_FOG
        float border_fog = border_fog(position_scene, direction_world);
#if defined WORLD_OVERWORLD
        // Exempt mountain columns and foothills in front of them from border
        // fog using world-space probes so bases never wash out in front of cliffs,
        // while flat ocean and shoreline (<= SEA_LEVEL + 6) keep smooth border fog.
        if (border_fog < 0.9999) {
            float max_col_y = position_world.y;
            if (max_col_y < SEA_LEVEL + 20.0) {
                float base_dist_xz = length(position_scene.xz);
                float max_behind = max(160.0, 0.55 * base_dist_xz);
                vec3 cam_right = gbufferModelViewInverse[0].xyz;
                ivec2 active_max = max(
                    ivec2(vec2(full_size) * taau_render_scale) - 1,
                    ivec2(0)
                );
                const vec2 probe_offsets[6] = vec2[6](
                    vec2(0.0, 20.0),
                    vec2(0.0, 44.0),
                    vec2(0.0, 76.0),
                    vec2(0.0, 116.0),
                    vec2(-28.0, 44.0),
                    vec2(28.0, 44.0)
                );
                for (int pi = 0; pi < 6; ++pi) {
                    vec3 probe_scene = position_scene
                        + vec3(0.0, probe_offsets[pi].y, 0.0)
                        + cam_right * probe_offsets[pi].x;
                    vec3 probe_view = scene_to_view_space(probe_scene);
                    if (probe_view.z >= -0.5) {
                        continue;
                    }
                    vec4 probe_clip = gbufferProjection * vec4(probe_view, 1.0);
                    vec2 probe_uv = probe_clip.xy / probe_clip.w * 0.5 + 0.5;
                    bool clipped_top = probe_uv.y > 1.0;
                    if (probe_uv.y < 0.0 || probe_uv.x < -0.15 || probe_uv.x > 1.15) {
                        continue;
                    }
                    probe_uv = clamp(probe_uv, vec2(0.002), vec2(0.998));
                    ivec2 probe_texel = clamp(
                        ivec2(probe_uv * vec2(full_size) * taau_render_scale),
                        ivec2(0),
                        active_max
                    );
                    RtgiOpaqueDepth hit = rtgi_opaque_depth(probe_texel);
                    if (hit.kind == rtgi_sky || hit.kind == rtgi_hand) {
                        continue;
                    }
                    vec3 hit_view = rtgi_opaque_view_pos(
                        hit, vec2(probe_texel) + 0.5, full_size, jitter
                    );
                    vec3 hit_scene = view_to_scene_space(hit_view);
                    float delta_d = length(hit_scene.xz) - base_dist_xz;
                    if (delta_d >= -48.0 && delta_d <= max_behind) {
                        float hit_world_y = hit_scene.y + cameraPosition.y;
                        // If an upward probe clipped past the top viewport edge
                        // onto elevated terrain (above flat ocean/plains), keep
                        // the mountain column exempt even when the peak is off-screen.
                        if (clipped_top && hit_world_y > SEA_LEVEL + 8.0) {
                            hit_world_y = max(hit_world_y, SEA_LEVEL + 20.0);
                        }
                        max_col_y = max(max_col_y, hit_world_y);
                    }
                }
            }
            float mountain_mask
                = smoothstep(SEA_LEVEL + 6.0, SEA_LEVEL + 20.0, max_col_y);
            border_fog = mix(border_fog, 1.0, mountain_mask);
        }
#endif
        if (border_fog < 0.9999) {
#if defined WORLD_OVERWORLD
            vec3 atmosphere = atmosphere_scattering(
                direction_world,
                sun_color,
                sun_dir,
                moon_color,
                moon_dir,
                /* use_klein_nishina_phase */ true
            );
            vec3 border_fog_color
                = sky_with_horizon_haze(direction_world, atmosphere, sky_overcast)
                * (1.0 - biome_cave);
#else
            vec3 border_fog_color
                = texture(colortex4, project_sky(direction_world)).rgb;
#endif

            fragment_color = mix(border_fog_color, fragment_color, border_fog);
        }
#endif

        vec4 fog = common_fog(view_distance, false);
        fragment_color = fragment_color * fog.a + fog.rgb;

#if defined WORLD_OVERWORLD
        // Apply clouds in front of terrain

        if (sqr(clouds_apparent_distance) < length_squared(position_view)) {
            fragment_color
                = fragment_color * clouds_and_aurora.w + clouds_and_aurora.xyz;
        }

        // Apply rainbows in front of terrain

#ifdef RAINBOWS
        if (rainbow_amount > eps) {
            fragment_color = draw_rainbows(
                fragment_color,
                direction_world,
                min(view_distance,
                    mix(clouds_apparent_distance,
                        1e6,
                        linear_step(1.0, 0.95, clouds_and_aurora.w)))
            );
        }
#endif
#endif

        // Apply purkinje shift

        fragment_color = purkinje_shift(fragment_color, light_levels);
    }
}
