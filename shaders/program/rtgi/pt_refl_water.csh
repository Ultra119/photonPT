// Full-Res Wave32 Path-Traced Water Specular Reflections (composite1_a).
//
// Runs immediately after gbuffers_water and before c1_blend_layers:
//   - 0 overdraw & 0 helper-lane waste (front-most visible water pixels only)
//   - Wave32 (8x4) occupancy matching deferred4_a (~112 VGPR / 0 spills)
//   - PT-first across the full voxel clipmap (X-cross plants + alpha-cutout
//     leaves/vines/bamboo + 2-bounce glossy hits), with 1-ray smooth SSR + sky
//     fallback strictly on clipmap exit so distant mountains/trees never clip.
//   - Composites directly into colorimg13 (colortex13, RGBA16F, 0 new images).

#include "/include/global.glsl"

#if defined PT_REFLECTIONS

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

layout(rgba16f) uniform image2D colorimg13;

uniform sampler2D noisetex;
uniform sampler2D block_atlas;
uniform sampler2D colortex2; // stained glass / water optical filter
uniform sampler2D colortex3; // water refraction normal (non-zero = water)
uniform sampler2D colortex4; // sky map & light/ambient colors
uniform sampler2D colortex5; // previous frame scene color (for distant SSR fallback)
uniform sampler2D colortex7; // water reflection G-buffer from gbuffers_water
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
uniform sampler2D colortex8; // cloud shadow map
#endif

uniform sampler2D depthtex0; // front translucent depth
uniform sampler2D depthtex1; // back solid depth

#ifndef WORLD_NETHER
uniform sampler2DShadow shadowtex1;
#ifdef SHADOW_COLOR
uniform sampler2D shadowtex0;
uniform sampler2D shadowcolor0;
#endif
#endif

#include "/include/lighting/rt/voxel_samplers.glsl"

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;
uniform mat4 shadowModelView;
uniform mat4 shadowProjection;

#include "/include/utility/camera_motion.glsl"

uniform float near;
uniform float far;
uniform float eyeAltitude;
uniform float frameTimeCounter;
uniform float sunAngle;
uniform float rainStrength;
uniform float wetness;
uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;
uniform float eye_skylight;
uniform int isEyeInWater;
uniform int frameCounter;
uniform int worldTime;
uniform int worldDay;
uniform int moonPhase;
uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;
uniform vec3 light_dir;
uniform vec3 sun_dir;

#ifdef WORLD_OVERWORLD
uniform float world_age;
uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;
uniform float biome_temperate;
uniform float biome_arid;
uniform float biome_snowy;
uniform float biome_taiga;
uniform float biome_jungle;
uniform float biome_swamp;
uniform float biome_may_rain;
uniform float biome_may_snow;
uniform float biome_temperature;
uniform float biome_humidity;
uniform float desert_sandstorm;
#else
uniform float biome_may_rain;
#endif

#if defined RTGI_EMITTER_SAMPLING && INFO >= 4
#define VOXEL_DDA_USE_OCCUPANCY
#else
#define VOXEL_DDA_AIR_PREFETCH 4
#endif

#define TEMPORAL_REPROJECTION
#define PT_REFL_EXTERNAL_OVERWORLD_FOG
#define PT_REFL_WATER_FAST

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

#include "/include/utility/fast_math.glsl"
#include "/include/utility/dithering.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/purkinje_shift.glsl"
#include "/include/misc/raytracer.glsl"
#ifdef VL
#include "/include/fog/froxel_fog.glsl"
#endif
#ifdef WORLD_OVERWORLD
#include "/include/fog/overworld/parameters.glsl"
OverworldFogParameters fog_params;
vec3 light_color;
#include "/include/weather/fog.glsl"
#include "/include/fog/overworld/analytic.glsl"
#endif
#define VOXEL_FACE_CACHE_READONLY
#include "/include/lighting/rt/pt_reflections.glsl"

// Lightweight 1-ray smooth distant SSR fallback for water PT rays that escape
// the voxel clipmap without hitting a voxel (catches distant mountains/islands/
// bamboo and DH/Voxy horizon, falling back cleanly to colortex4 sky).
// Strips baked camera->hit Froxel fog from colortex5 and applies exact
// reflected-segment analytic fog (water->hit) so PT and SSR match 1:1 with
// zero double-fogged milky sheet.
vec3 water_distant_ssr_fallback(
    vec3 screen_pos,
    vec3 view_pos,
    vec3 scene_pos,
    vec3 ray_dir,
    float skylight,
    ivec2 texel
) {
#ifdef ENVIRONMENT_REFLECTIONS
    vec3 view_dir = mat3(gbufferModelView) * ray_dir;
    float dither = r1(
        frameCounter,
        texelFetch(noisetex, texel & 511, 0).b
    );
#ifdef LOD_MOD_ACTIVE
    vec3 trace_screen = view_to_screen_space(SSRT_PROJECTION_MATRIX, view_pos, true);
#else
    vec3 trace_screen = screen_pos;
#endif
    vec3 hit_pos;
    if (raymarch_depth_buffer(
            trace_screen,
            view_pos,
            view_dir,
            dither,
            uint(SSR_INTERSECTION_STEPS_SMOOTH),
            uint(SSR_REFINEMENT_STEPS),
            hit_pos)) {
        float border_factor
            = mix(0.01, eps, pow4(clamp01(1.0 - gbufferModelViewInverse[2].y)));
        float border = (hit_pos.x * hit_pos.y - hit_pos.x)
            * (hit_pos.x * hit_pos.y - hit_pos.y);
        border = dampen(linear_step(0.0, border_factor, border));

        vec3 hit_view = screen_to_view_space(SSRT_PROJECTION_MATRIX_INVERSE, hit_pos, true);
        vec3 hit_scene = view_to_scene_space(hit_view);
        vec2 hit_uv_prev = reproject_scene_space(hit_scene, false, false).xy;
        if (clamp01(hit_uv_prev) == hit_uv_prev) {
            vec3 ssr_col = textureLod(colortex5, hit_uv_prev, 0.0).rgb;
            if (!any(isnan(ssr_col)) && !any(isinf(ssr_col))) {
                ssr_col = max0(ssr_col);
#ifdef WORLD_OVERWORLD
                if (isEyeInWater == 0) {
#ifdef VL
                    vec3 fog_sc, fog_tr;
                    froxel_sample_integrated(
                        hit_pos.xy,
                        max0(-hit_view.z),
                        froxel_current_max_dist(far, isEyeInWater),
                        0.5,
                        true,
                        fog_sc,
                        fog_tr
                    );
                    // Preserve shaded leaf/cutout texture contrast when coarse
                    // froxels bleed bright sky fog onto dark silhouettes.
                    float col_l = dot(ssr_col, luminance_weights);
                    float fog_l = dot(fog_sc, luminance_weights);
                    float sub_scale = (fog_l > 1e-5)
                        ? min(1.0, (0.78 * col_l) / fog_l)
                        : 1.0;
                    ssr_col = max0(ssr_col - fog_sc * sub_scale)
                        * rcp(max(fog_tr, vec3(0.45)));
#endif
                    fog_params = get_fog_parameters(get_weather());
                    light_color = max0(texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb);
                    float fog_shadow = 1.0 - sqr(max0(dot(light_dir, ray_dir)));
#ifdef CLOUD_SHADOWS
                    fog_shadow *= get_cloud_shadows_fast(colortex8, scene_pos);
#endif
                    vec3 world_origin = scene_pos + cameraPosition;
                    vec3 world_hit = hit_scene + cameraPosition;
                    mat2x3 refl_fog = air_fog_analytic(
                        world_origin,
                        world_hit,
                        false,
                        skylight,
                        fog_shadow
                    );
                    ssr_col = ssr_col * refl_fog[1] + refl_fog[0];
                }
#endif
                if (border >= 1.0 - eps) {
                    return ssr_col;
                }
#ifdef SKY_REFLECTIONS
#if defined WORLD_OVERWORLD
                vec3 sky = bicubic_filter(colortex4, project_sky(ray_dir)).rgb
                    * pow12(linear_step(0.0, 0.75, skylight));
#else
                vec3 sky = texture(colortex4, project_sky(ray_dir)).rgb;
#endif
                sky = (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
                return mix(sky, ssr_col, border);
#else
                return ssr_col * border;
#endif
            }
        }
    }
#endif

#ifdef SKY_REFLECTIONS
#if defined WORLD_OVERWORLD
    vec3 sky = bicubic_filter(colortex4, project_sky(ray_dir)).rgb
        * pow12(linear_step(0.0, 0.75, skylight));
#else
    vec3 sky = texture(colortex4, project_sky(ray_dir)).rgb;
#endif
    return (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
#else
    return vec3(0.0);
#endif
}

void main() {
    ivec2 full_size = textureSize(depthtex0, 0);
    ivec2 active_dims = clamp(
        ivec2(ceil(vec2(full_size) * taau_render_scale - 0.5)),
        ivec2(1),
        full_size
    );
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(texel, active_dims))) {
        return;
    }

    // Fast 2-tap early-out for all opaque terrain and sky pixels.
    float front_depth = texelFetch(depthtex0, texel, 0).x;
    float back_depth = texelFetch(depthtex1, texel, 0).x;
    if (front_depth >= back_depth || front_depth >= 1.0) {
        return;
    }

    // Validate current-frame water surface (colortex3 & colortex2 are cleared in
    // deferred4.fsh; colortex7 holds hardware-depth-tested water reflection data).
    if (texelFetch(colortex3, texel, 0) == vec4(0.0)
        || texelFetch(colortex2, texel, 0).a > 0.5) {
        return;
    }

    vec4 wd = texelFetch(colortex7, texel, 0);
    if (wd.z <= 1e-4) {
        return;
    }

    bool front_is_hand;
    fix_hand_depth(front_depth, front_is_hand);
    if (front_is_hand) {
        return;
    }

    vec2 uv = (vec2(texel) + 0.5) * view_pixel_size * rcp(taau_render_scale);
    vec3 position_screen = vec3(uv, front_depth);
    vec3 position_view = screen_to_view_space(position_screen, true);
    vec3 position_scene = view_to_scene_space(position_view);
    vec3 eye_scene = gbufferModelViewInverse[3].xyz;

    vec3 direction_world;
    float view_dist;
    length_normalize(position_scene - eye_scene, direction_world, view_dist);

    vec3 normal = decode_unit_vector(wd.xy);
    uint packed_fs = uint(round(max0(wd.w)));
    uint face = min(packed_fs >> 4u, 5u);
    float skylight = float(packed_fs & 15u) * (1.0 / 15.0);
    vec3 flat_normal = voxel_face_normal(face);
    float roughness = (face == 2u || face == 3u) ? 0.02 : 0.10;

    vec3 pt_ray_dir = reflect(direction_world, normal);
    if (dot(flat_normal, pt_ray_dir) <= 0.0) {
        pt_ray_dir = reflect(direction_world, flat_normal);
    }

    // Pack metadata before pt_refl_trace() so only 3 uints stay live across DDA
    // (dropping position_screen/position_view/position_scene/pt_ray_dir live ranges).
    uint texel_p = uint(texel.x) | (uint(texel.y) << 16u);
    uint weight_sl_p = packHalf2x16(vec2(wd.z, skylight));
    uint ray_dir_p = packUnorm2x16(clamp01(encode_unit_vector(pt_ray_dir)));

    float water_pt_pixel_dist = min(float(rt_voxel_dim) * 0.5 - 4.0, float(PT_REFL_WATER_DISTANCE));
    float water_pt_ray_dist = min(float(rt_voxel_dim) * 0.5 - 4.0, float(max(PT_REFL_WATER_DISTANCE, PT_REFL_RAY_DISTANCE)));
    vec3 refl_rad = vec3(0.0);
    float pt_hit_dist = pt_refl_sky_distance;
    bool pt_hit_surface = false;

    if (view_dist <= water_pt_pixel_dist) {
        vec3 origin_voxel = scene_to_voxel_space(position_scene) + flat_normal * 0.05;
        refl_rad = pt_refl_trace(
            origin_voxel,
            pt_ray_dir,
            water_pt_ray_dist,
            roughness,
            light_dir,
            skylight,
            texel_p,
            pt_hit_dist
        );
        pt_hit_surface = pt_hit_dist < (pt_refl_sky_distance - 1.0);
    }

    vec2 ws = unpackHalf2x16(weight_sl_p);
    ivec2 out_texel = ivec2(int(texel_p & 0xFFFFu), int(texel_p >> 16u));
    vec3 post_ray_dir = decode_unit_vector(unpackUnorm2x16(ray_dir_p));
    vec2 post_uv = (vec2(out_texel) + 0.5) * view_pixel_size * rcp(taau_render_scale);
    float post_depth = texelFetch(depthtex0, out_texel, 0).x;
    vec3 post_screen = vec3(post_uv, post_depth);
    vec3 post_view = screen_to_view_space(post_screen, true);
    vec3 post_scene = view_to_scene_space(post_view);
    float post_view_dist = length(post_scene - gbufferModelViewInverse[3].xyz);

    if (pt_hit_surface) {
#ifdef WORLD_OVERWORLD
        if (isEyeInWater == 0 && pt_hit_dist > 0.25) {
            fog_params = get_fog_parameters(get_weather());
            light_color = max0(texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb);
            float fog_shadow = 1.0 - sqr(max0(dot(light_dir, post_ray_dir)));
#ifdef CLOUD_SHADOWS
            fog_shadow *= get_cloud_shadows_fast(colortex8, post_scene);
#endif
            vec3 world_origin = post_scene + cameraPosition;
            vec3 world_hit = world_origin + post_ray_dir * pt_hit_dist;
            mat2x3 refl_fog = air_fog_analytic(
                world_origin,
                world_hit,
                false,
                ws.y,
                fog_shadow
            );
            refl_rad = refl_rad * refl_fog[1] + refl_fog[0];
        }
#endif
        // Smooth 8-block crossfade into distant SSR at the edge of the water PT
        // pixel horizon so there is never a hard horizontal seam across a bay.
        float ssr_blend = smoothstep(
            water_pt_pixel_dist - 8.0,
            water_pt_pixel_dist,
            post_view_dist
        );
        if (ssr_blend > 1e-3) {
            vec3 ssr_rad = water_distant_ssr_fallback(
                post_screen,
                post_view,
                post_scene,
                post_ray_dir,
                ws.y,
                out_texel
            );
            refl_rad = mix(refl_rad, ssr_rad, ssr_blend);
        }
    } else {
        refl_rad = water_distant_ssr_fallback(
            post_screen,
            post_view,
            post_scene,
            post_ray_dir,
            ws.y,
            out_texel
        );
    }

    float pt_lum = dot(refl_rad, luminance_weights);
    if (pt_lum > 14.0) {
        refl_rad *= (14.0 + 4.0 * log2(1.0 + (pt_lum - 14.0) * 0.25)) / pt_lum;
    }

    vec3 out_refl = refl_rad * (ws.x * PT_REFL_INTENSITY);
    out_refl = purkinje_shift(out_refl, vec2(0.0, ws.y));
    if (!any(isnan(out_refl)) && !any(isinf(out_refl))) {
        vec4 cur = imageLoad(colorimg13, out_texel);
        cur.rgb += max0(out_refl);
        imageStore(colorimg13, out_texel, cur);
    }
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
