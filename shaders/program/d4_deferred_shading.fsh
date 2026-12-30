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
flat in float min_cloud_dist;

#include "/include/fog/overworld/parameters.glsl"
#define CLOUD_D1_SETUP_SSBO
#include "/include/sky/clouds/scatter_clipmap.glsl"
OverworldFogParameters fog_params;

flat in float rainbow_amount;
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
uniform sampler2D colortex11; // clouds history
uniform sampler2D colortex12; // clouds data
#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
uniform usampler2D rtgi_frame_state_sampler;
#endif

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
#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#ifndef SHADOW_DENOISE_READONLY
#define SHADOW_DENOISE_READONLY
#endif
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/shadows/blocklight_denoise.glsl"
#endif
#include "/include/lighting/specular_lighting.glsl"
#ifdef PT_REFLECTIONS
#define PT_REFL_STORAGE_READONLY
#include "/include/lighting/rt/pt_refl_storage.glsl"
#endif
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

#ifdef PT_REFLECTIONS
vec4 sample_pt_reflections(
    ivec2 pixel,
    ivec2 full_size,
    bool is_hand
) {
    ivec2 active_dims = pt_refl_active_dims(full_size);
    if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, active_dims))) {
        return vec4(0.0);
    }
    PtReflSample s = pt_refl_load(0, pixel, full_size);
    if (s.hit_dist <= 0.0 || s.is_hand != is_hand) {
        return vec4(0.0);
    }
    return vec4(s.radiance, 1.0);
}
#endif

#if RTGI_RESOLUTION != 1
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

    int ao_n = 4 + int(frameCounter < -1);
    for (int k = 0; k < ao_n; ++k) {
        ivec2 offset = ivec2(k & 1, k >> 1);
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
    return weight_sum > 1e-4 ? sum / weight_sum : 1.0;
}
#endif

void main() {
    colortex3_clear = vec4(0.0);
    // G-buffer 1 is no longer needed after this pass. Initialize its other
    // bank for multiplicative glass/water transmission before translucents.
    optical_filter_clear = vec4(1.0, 1.0, 1.0, 0.0);

    ivec2 texel = ivec2(gl_FragCoord.xy);

    // Sample opaque depth (defer colortex1 fetch past sky early-out unless VOXY needs it)

    RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
    bool is_hand = surface.kind == rtgi_hand;
    bool is_sky = surface.kind == rtgi_sky;
#ifdef LOD_MOD_ACTIVE
    bool is_lod = surface.kind == rtgi_lod;
    float depth_lod = is_lod ? surface.depth : rtgi_lod_depth(texel);
#endif
#ifdef VOXY
    vec4 gbuffer_data_0 = texelFetch(colortex1, texel, 0);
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
    vec3 direction_world
        = normalize(position_scene - gbufferModelViewInverse[3].xyz);

    if (is_sky) {
#if defined WORLD_OVERWORLD
        float clouds_apparent_distance;
        vec4 clouds_and_aurora
            = read_clouds_and_aurora(uv, clouds_apparent_distance);

        vec3 sky_dir = direction_world;
#ifdef TAA
        // Keep sky, clouds, and pinpoint stars on an un-jittered ray both when
        // stationary and moving (retaining subpixel sampling at the sun/moon
        // discs and underwater refraction boundary) so TAA-exempt stars never
        // shake by +/-0.33 px per frame during camera rotation.
        if (isEyeInWater == 0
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
            clouds_apparent_distance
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
#ifndef VOXY
        vec4 gbuffer_data_0 = texelFetch(colortex1, texel, 0);
#endif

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

        // Cloud shadows

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
        float cloud_shadows = (light_dir.y > 0.001)
            ? get_cloud_shadows(colortex8, position_scene)
            : 1.0;
#else
        const float cloud_shadows = 1.0;
#endif

        // Run RT AO and RTGI upsample before material decoding, rain puddles,
        // and specular setup so material/normal/gbuffer_data_1/overlays live
        // ranges do not overlap with the AO/RTGI loops.
        // Skip full-res AO upsample on open-sky pixels where cave ambient and
        // night vision are zero (and SHADOW_SSRT sets shadow_distance_fade=0).
#if defined WORLD_OVERWORLD && defined SHADOW_SSRT
        bool need_ao = (light_levels.y < 1.0 - eps || nightVision > eps);
#else
        const bool need_ao = true;
#endif
#if RTGI_RESOLUTION != 1
        float ao = need_ao
            ? sample_rt_ao(texel, full_size, jitter, position_view, flat_normal, surface.kind)
            : 1.0;
#else
        float ao = 1.0;
#endif

#if (defined WORLD_OVERWORLD || defined WORLD_END) && defined SHADOW_PCF
        vec3 shadows = vec3(0.0);
        float shadow_distance_fade = 1.0;
        float sss_depth = 0.0;
        bool has_direct_light = (cloud_shadows * max_of(light_color)) > 1e-4;
        if (has_direct_light) {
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
        }
        float fused_ao = 1.0;
        vec3 indirect_radiance = sample_rtgi_diffuse(
            texel, full_size, position_view, position_scene, flat_normal,
            material_mask, surface.kind, light_levels, cloud_shadows,
            max_of(shadows), need_ao, fused_ao
        ) * RTGI_INTENSITY;
#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
        if (surface.kind == rtgi_world) {
            int di_bank = frameCounter & 1;
            uvec4 di_st = texelFetch(rtgi_frame_state_sampler, ivec2(3, di_bank), 0);
            if (di_st.x == uint(frameCounter) && di_st.y == rtgi_frame_tag) {
                vec3 bl_local = scene_to_voxel_space(position_scene);
                vec3 bl_edge = min(bl_local, rt_voxel_size_f - bl_local);
                float bl_fade_xz = clamp(0.10 * rt_voxel_size_f.x, 12.0, 24.0);
                float bl_fade_y = min(12.0, 0.25 * rt_voxel_size_f.y);
                float bl_cov = smoothstep(0.0, bl_fade_xz, min(bl_edge.x, bl_edge.z))
                    * smoothstep(0.0, bl_fade_y, bl_edge.y);
                if (bl_cov > 0.0) {
                    vec3 direct_blocklight = bl_load_output(texel, full_size, 1 - di_bank);
                    indirect_radiance += direct_blocklight * (bl_cov * RTGI_INTENSITY);
                }
            }
        }
#endif
#if RTGI_RESOLUTION == 1
        ao = fused_ao;
#endif
#endif

        vec4 overlays = texelFetch(colortex3, texel, 0);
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
            position_scene + cameraPosition,
            flat_normal,
            light_levels
        );

        vec3 normal = flat_normal;
        bool parallax_shadow = false;

#ifdef LOD_MOD_ACTIVE
        if (!is_lod) {
#endif

#if defined NORMAL_MAPPING || defined SPECULAR_MAPPING
            vec4 gbuffer_data_1 = texelFetch(colortex2, texel, 0);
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

        // Rain puddles & continuous rain wetness film

#if defined WORLD_OVERWORLD && defined RAIN_PUDDLES
        if (!is_hand && wetness > eps && biome_may_rain > eps) {
            get_rain_puddles(
                position_scene + cameraPosition,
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

#ifdef PT_REFLECTIONS
        material.roughness = clamp(material.roughness * PT_REFL_ROUGHNESS_SCALE, 0.002, 1.0);
#endif

        // Calculate lighting dot products

        float NoL = dot(normal, light_dir);
        float NoV = clamp01(dot(normal, -direction_world));
        float LoV = dot(light_dir, -direction_world);
        float halfway_norm = inversesqrt(max(2.0 * LoV + 2.0, 1e-6));
        float NoH = (NoL + NoV) * halfway_norm;
        float LoH = LoV * halfway_norm + halfway_norm;

        // Shadows

#if defined WORLD_OVERWORLD || defined WORLD_END
#ifdef SHADOW_PCF
        if (!(has_direct_light && (NoL > 1e-3 || material.sss_amount > 1e-3))) {
            shadows = vec3(0.0);
            sss_depth = 0.0;
        }
#if defined POM && defined POM_SHADOW \
    && (defined SPECULAR_MAPPING || defined NORMAL_MAPPING)
        shadows *= float(!parallax_shadow);
#endif
#else
        vec3 shadows = vec3(0.0);
        float shadow_distance_fade = 1.0;
        float sss_depth = 0.0;
        bool has_direct_light = (cloud_shadows * max_of(light_color)) > 1e-4;

        if (has_direct_light && (NoL > 1e-3 || material.sss_amount > 1e-3)) {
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
                float NoL_flat = dot(flat_normal, light_dir);
#ifdef SHADOW_SSRT
                bool is_thin_plant = material_mask == 2u || material_mask == 3u
                    || material_mask == 4u || material_mask == 14u
                    || material_mask == 15u || material_mask == 37u
                    || material_mask == 59u;
                shadow_distant = get_screen_space_shadows(
                    uv,
                    position_view,
                    depth,
#ifdef LOD_MOD_ACTIVE
                    depth_lod,
#endif
                    light_levels.y,
                    NoL_flat,
                    material.sss_amount > eps,
                    is_thin_plant,
                    sss_depth_distant
                );
#else
                shadow_distant = get_lightmap_shadows(light_levels.y);
#endif
                if (NoL_flat < 1e-3) {
                    shadow_distant = 0.0;
                }
            }

            shadows = mix(
                shadow_near,
                vec3(shadow_distant),
                clamp01(shadow_distance_fade)
            );

            sss_depth = mix(
                sss_depth_near,
                sss_depth_distant,
                clamp01(shadow_distance_fade)
            );

            // Apply parallax shadow (kept per-texel outside spatial denoiser)
#if defined POM && defined POM_SHADOW \
    && (defined SPECULAR_MAPPING || defined NORMAL_MAPPING)
            shadows *= float(!parallax_shadow);
#endif
        }
#endif
#else
        const vec3 shadows = vec3(1.0);
        const float shadow_distance_fade = 1.0;
        const float sss_depth = 0.0;
#endif

        // Diffuse lighting

#if !((defined WORLD_OVERWORLD || defined WORLD_END) && defined SHADOW_PCF)
        float fused_ao = 1.0;
        vec3 indirect_radiance = sample_rtgi_diffuse(
            texel, full_size, position_view, position_scene, flat_normal,
            material_mask, surface.kind, light_levels, cloud_shadows,
            max_of(shadows), need_ao, fused_ao
        ) * RTGI_INTENSITY;
#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
        if (surface.kind == rtgi_world) {
            int di_bank = frameCounter & 1;
            uvec4 di_st = texelFetch(rtgi_frame_state_sampler, ivec2(3, di_bank), 0);
            if (di_st.x == uint(frameCounter) && di_st.y == rtgi_frame_tag) {
                vec3 bl_local = scene_to_voxel_space(position_scene);
                vec3 bl_edge = min(bl_local, rt_voxel_size_f - bl_local);
                float bl_fade_xz = clamp(0.10 * rt_voxel_size_f.x, 12.0, 24.0);
                float bl_fade_y = min(12.0, 0.25 * rt_voxel_size_f.y);
                float bl_cov = smoothstep(0.0, bl_fade_xz, min(bl_edge.x, bl_edge.z))
                    * smoothstep(0.0, bl_fade_y, bl_edge.y);
                if (bl_cov > 0.0) {
                    vec3 direct_blocklight = bl_load_output(texel, full_size, 1 - di_bank);
                    indirect_radiance += direct_blocklight * (bl_cov * RTGI_INTENSITY);
                }
            }
        }
#endif
#if RTGI_RESOLUTION == 1
        ao = fused_ao;
#endif
#endif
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

#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS || defined PT_REFLECTIONS
        if (material.ssr_multiplier > eps) {
            float ssr_weight = 1.0;
#ifdef PT_REFLECTIONS
            float refl_view_dist = max(-position_view.z, 1e-4);
            // Smooth 12-block horizon fade (84..96m on 256+ clipmaps):
            // kill near-field SSR completely inside PT range, and keep distant
            // SSR strictly as a far-field fallback for smooth mirrors (< 0.22)
            // so rough surfaces never crossfade into razor-sharp SSR.
            float pt_far_fade = is_hand
                ? 0.0
                : smoothstep(pt_refl_max_distance - 12.0, pt_refl_max_distance, refl_view_dist);
            float far_ssr_allow = 1.0 - smoothstep(0.06, 0.22, material.roughness);
            ssr_weight = pt_far_fade * far_ssr_allow;
            bool pt_refl_eligible = is_hand
                || (refl_view_dist <= pt_refl_max_distance
#ifdef LOD_MOD_ACTIVE
                    && !is_lod
#endif
                );
            if (pt_refl_eligible && material.roughness <= pt_refl_max_roughness) {
                vec4 pt_in = sample_pt_reflections(texel, full_size, is_hand);
                if (pt_in.w > 0.5) {
                    vec3 pt_spec = pt_in.rgb * pt_refl_demodulated_weight(material, NoV);
                    fragment_color += pt_spec * (1.0 - pt_far_fade);
                }
            }
#endif
#if defined ENVIRONMENT_REFLECTIONS || defined SKY_REFLECTIONS
            if (ssr_weight > 1e-3) {
#if defined WORLD_OVERWORLD
                fog_params.rayleigh_scattering_coeff = cloud_d1_fog_rayleigh.rgb;
                fog_params.mie_scattering_coeff = cloud_d1_fog_mie_scat.rgb;
                fog_params.mie_extinction_coeff = cloud_d1_fog_mie_ext.rgb;
                fog_params.falloff_start = cloud_d1_fog_falloff.xy;
                fog_params.falloff_half_life = cloud_d1_fog_falloff.zw;
#endif
                float ssr_depth = surface.depth;
#ifdef LOD_MOD_ACTIVE
                if (is_lod) {
                    ssr_depth = texelFetch(combined_depth_tex, texel, 0).x;
                }
#endif
                fragment_color += get_specular_reflections(
                    material,
                    mat3(1.0),
                    vec3(uv, ssr_depth),
                    position_view,
                    position_scene + cameraPosition,
                    normal,
                    flat_normal,
                    direction_world,
                    vec3(0.0),
                    light_levels.y,
                    cloud_shadows,
                    false
                ) * ssr_weight;
            }
#endif
        }
#endif

        // Apply fog

        float view_distance = length(position_view);

        vec4 fog = common_fog(view_distance, false);
        fragment_color = fragment_color * fog.a + fog.rgb;

#if defined WORLD_OVERWORLD
        // Exact altitude early-out: skip colortex11/12 cloud fetches on near/mid
        // terrain when no cloud can lie in front of the fragment and no rainbow is active.
        bool need_terrain_clouds = (view_distance >= min_cloud_dist);
#ifdef RAINBOWS
        need_terrain_clouds = need_terrain_clouds || (rainbow_amount > eps);
#endif
        if (need_terrain_clouds) {
            float clouds_apparent_distance;
            vec4 clouds_and_aurora
                = read_clouds_and_aurora(uv, clouds_apparent_distance);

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
        }
#endif

        // Apply purkinje shift

        fragment_color = purkinje_shift(fragment_color, light_levels);
    }
}
