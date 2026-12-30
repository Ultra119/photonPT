// Full-Res Wave32 Path-Traced Translucent Specular Reflections (composite1_a).
//
// Handles ALL reflective gbuffers_water surfaces (water, clear/stained/tinted
// glass, translucent ice, honey, slime) immediately after gbuffers_water and
// before c1_blend_layers:
//   - 0 overdraw & 0 helper-lane waste (front-most visible translucent pixels)
//   - Wave32 (8x4) occupancy (~96 VGPR / 0 spills)
//   - PT-first across the full voxel clipmap (X-cross plants + alpha-cutout
//     leaves/vines/bamboo + U4-B water/glass + U6 godrays/halos), with 1-ray
//     smooth SSR + roof-checked sky fallback strictly on clipmap exit.
//   - Composites directly into colorimg13 (colortex13, RGBA16F, 0 new images).

#include "/include/global.glsl"

#if defined PT_REFLECTIONS

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

layout(rgba16f) uniform image2D colorimg13;

uniform sampler2D noisetex;
uniform sampler2D block_atlas;
uniform sampler2D colortex4; // sky map & light/ambient colors
uniform sampler2D colortex5; // previous frame scene color (for distant SSR fallback)
uniform sampler2D colortex7; // translucent reflection G-buffer from gbuffers_water (cleared at frame start)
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
#define CLOUD_D1_SETUP_SSBO
#include "/include/sky/clouds/scatter_clipmap.glsl"
OverworldFogParameters fog_params;
vec3 light_color;
#include "/include/fog/overworld/analytic.glsl"

OverworldFogParameters pt_refl_load_overworld_fog_params() {
    OverworldFogParameters p;
    p.rayleigh_scattering_coeff = cloud_d1_fog_rayleigh.rgb;
    p.mie_scattering_coeff = cloud_d1_fog_mie_scat.rgb;
    p.mie_extinction_coeff = cloud_d1_fog_mie_ext.rgb;
    p.falloff_start = cloud_d1_fog_falloff.xy;
    p.falloff_half_life = cloud_d1_fog_falloff.zw;
    return p;
}
#endif
#define VOXEL_FACE_CACHE_READONLY
#include "/include/lighting/rt/pt_reflections.glsl"

// Lightweight 1-ray smooth distant SSR fallback for translucent PT rays that
// escape the voxel clipmap or lie beyond the PT pixel horizon. Strips baked
// camera->hit Froxel fog from colortex5 and applies exact reflected-segment
// analytic fog so PT and SSR match 1:1. Uses the physically roof-checked
// `sky_fallback` (from pt_refl_trace when traced, or colortex4 sky beyond PT
// horizon) so indoor windows looking out doorways keep true sky while sealed
// caves stay leak-free.
vec3 translucent_distant_ssr_fallback(
    vec3 screen_pos,
    vec3 view_pos,
    vec3 scene_pos,
    vec3 ray_dir,
    float skylight,
    vec3 sky_fallback,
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
                    fog_params = pt_refl_load_overworld_fog_params();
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
                return mix(sky_fallback, ssr_col, border);
#else
                return ssr_col * border;
#endif
            }
        }
    }
#endif

#ifdef SKY_REFLECTIONS
    return sky_fallback;
#else
    return vec3(0.0);
#endif
}

vec3 translucent_far_sky(vec3 ray_dir, float skylight) {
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

    // colortex7 is hardware-cleared to 0 at frame start and written with blend=off
    // by gbuffers_water (water, glass, tinted glass, ice, honey, slime), so the
    // front-most reflective translucent surface always wins cleanly even when
    // water and stained glass overlap.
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

    bool has_packed_glass_tint = wd.w < -0.5;
    uint packed_meta = has_packed_glass_tint
        ? uint(round(-wd.w - 1.0))
        : uint(round(max0(wd.w)));
    float skylight = float(packed_meta & 15u) * (1.0 / 15.0);
    uint face = min((packed_meta >> 4u) & 7u, 5u);
    float roughness = max(float((packed_meta >> 7u) & 7u) * 0.05, 0.02);
    bool is_water_surf = !has_packed_glass_tint && (((packed_meta >> 10u) & 1u) != 0u);
    vec3 flat_normal = voxel_face_normal(face);
    vec3 normal = has_packed_glass_tint ? flat_normal : decode_unit_vector(wd.xy);

    vec3 pt_ray_dir = reflect(direction_world, normal);
    if (dot(flat_normal, pt_ray_dir) <= 0.0) {
        pt_ray_dir = reflect(direction_world, flat_normal);
    }

    // Pack metadata before pt_refl_trace() so only 3 uints stay live across DDA
    // (dropping position_screen/position_view/position_scene/pt_ray_dir live ranges).
    uint texel_p = uint(texel.x) | (uint(texel.y) << 16u);
    uint weight_sl_p = packHalf2x16(vec2(wd.z, skylight));
    uint ray_dir_p = packUnorm2x16(clamp01(encode_unit_vector(pt_ray_dir)));

    float clipmap_half = float(rt_voxel_dim) * 0.5 - 4.0;
    float pt_pixel_dist = min(
        clipmap_half,
        float(is_water_surf ? PT_REFL_WATER_DISTANCE : PT_REFL_DISTANCE)
    );
    float pt_ray_dist = min(
        clipmap_half,
        float(is_water_surf
            ? max(PT_REFL_WATER_DISTANCE, PT_REFL_RAY_DISTANCE)
            : PT_REFL_RAY_DISTANCE)
    );
    vec3 refl_rad = vec3(0.0);
    float pt_hit_dist = pt_refl_sky_distance;
    bool pt_traced = false;
    bool pt_hit_surface = false;

    if (view_dist <= pt_pixel_dist) {
        pt_traced = true;
        vec3 origin_voxel = scene_to_voxel_space(position_scene) + flat_normal * 0.05;
        vec4 pt_res = pt_refl_trace(
            origin_voxel,
            pt_ray_dir,
            pt_ray_dist,
            roughness,
            light_dir,
            skylight,
            texel_p,
            is_water_surf && isEyeInWater == 0
        );
        refl_rad = pt_res.rgb;
        pt_hit_dist = pt_res.w;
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

    if (pt_traced) {
        // U6: Post-trace reflected volumetric sunbeams & emitter mist halos
        // (reuses reloaded post_scene & post_ray_dir -> 0 extra live VGPRs in DDA)
        refl_rad += pt_refl_volumetric_fog(
            scene_to_voxel_space(post_scene),
            post_ray_dir,
            pt_hit_dist,
            light_dir,
            ws.y,
            texel_p
        );
    }

    if (pt_hit_surface) {
#ifdef WORLD_OVERWORLD
        if (isEyeInWater == 0 && pt_hit_dist > 0.25) {
            fog_params = pt_refl_load_overworld_fog_params();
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
        // Smooth 8-block crossfade into distant SSR at the edge of the PT pixel
        // horizon so there is never a hard seam across a lake or glass facade.
        float ssr_blend = smoothstep(
            pt_pixel_dist - 8.0,
            pt_pixel_dist,
            post_view_dist
        );
        if (ssr_blend > 1e-3) {
            vec3 far_sky = translucent_far_sky(post_ray_dir, ws.y);
            vec3 ssr_rad = translucent_distant_ssr_fallback(
                post_screen,
                post_view,
                post_scene,
                post_ray_dir,
                ws.y,
                far_sky,
                out_texel
            );
            refl_rad = mix(refl_rad, ssr_rad, ssr_blend);
        }
    } else {
        // On PT clipmap escape, refl_rad already contains the physically
        // roof-checked sky + U6 godrays/halos (no indoor skylight-zero clip!).
        vec3 sky_fb = pt_traced ? refl_rad : translucent_far_sky(post_ray_dir, ws.y);
        refl_rad = translucent_distant_ssr_fallback(
            post_screen,
            post_view,
            post_scene,
            post_ray_dir,
            ws.y,
            sky_fb,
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
        vec4 wd_post = texelFetch(colortex7, out_texel, 0);
        if (wd_post.w < -0.5) {
            // Front surface is stained/tinted glass: tint any behind-glass
            // translucent layer (water reflection/scatter, ice, portals) in
            // linear Rec.709 before adding the untinted front glass reflection.
            if (cur.a > ws.x * 1.15 + 0.005) {
                uint rg = uint(round(max0(wd_post.x)));
                vec3 glass_tint_709 = vec3(
                    float(rg & 31u) * (1.0 / 31.0),
                    float((rg >> 5u) & 31u) * (1.0 / 31.0),
                    clamp01(wd_post.y)
                );
                vec3 cur709 = max0(cur.rgb * rec2020_to_rec709);
                cur.rgb = max0((cur709 * glass_tint_709) * rec709_to_rec2020);
            }
        } else if (((uint(round(max0(wd_post.w))) >> 10u) & 1u) != 0u) {
#ifdef SKY_REFLECTIONS
            // Replace the 1-tap behind-glass water sky fallback with the full
            // Wave32 PT + SSR reflection when water is the front-most layer.
            vec3 water_sky_fb = translucent_far_sky(post_ray_dir, ws.y);
            float fb_lum = dot(water_sky_fb, luminance_weights);
            if (fb_lum > 14.0) {
                water_sky_fb *= (14.0 + 4.0 * log2(1.0 + (fb_lum - 14.0) * 0.25)) / fb_lum;
            }
            water_sky_fb = purkinje_shift(
                water_sky_fb * (ws.x * PT_REFL_INTENSITY),
                vec2(0.0, ws.y)
            );
            if (!any(isnan(water_sky_fb)) && !any(isinf(water_sky_fb))) {
                cur.rgb = max0(cur.rgb - max0(water_sky_fb));
            }
#endif
        }
        cur.rgb += max0(out_refl);
        imageStore(colorimg13, out_texel, cur);
    }
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
