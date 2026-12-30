// Full-Res Wave32 Path-Traced Specular Reflection Trace (deferred4_a).
//
// - Native 1.0x1.0 resolution (TAAU active region): pixel-exact textures.
// - Matte pixels (ssr_multiplier <= eps or roughness > 0.85), sky, and distant
//   pixels (> rt_primary_max_distance) early-out at 0 rays.
// - Pure 2-bounce Textured PT inside rt_primary_max_distance + held items
//   (is_hand) using block_atlas, WorldCache, emitter octree NEE, and shadowtex1.

#include "/include/global.glsl"

#if defined PT_REFLECTIONS

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

uniform sampler2D noisetex;
uniform sampler2D block_atlas;
uniform sampler2D colortex1;  // gbuffer 0
uniform sampler2D colortex2;  // gbuffer 1 (normal + specular map)
uniform sampler2D colortex4;  // sky map & light/ambient colors
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
uniform sampler2D colortex8;  // cloud shadow map
#endif
uniform sampler2D depthtex1;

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
uniform mat4 shadowModelView;
uniform mat4 shadowProjection;

#include "/include/utility/camera_motion.glsl"

uniform float near;
uniform float far;
uniform float eyeAltitude;
uniform float frameTimeCounter;
uniform float rainStrength;
uniform float wetness;
uniform float biome_may_rain;
uniform float eye_skylight;
uniform int isEyeInWater;
uniform int frameCounter;
uniform int moonPhase;
uniform vec2 taa_offset;
uniform vec3 light_dir;

#if defined RTGI_EMITTER_SAMPLING && INFO >= 4
#define VOXEL_DDA_USE_OCCUPANCY
#else
#define VOXEL_DDA_AIR_PREFETCH 4
#endif

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

#include "/include/utility/fast_math.glsl"
#include "/include/utility/stbn.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/surface/material.glsl"
#include "/include/surface/rain_puddles.glsl"
#include "/include/lighting/rt/rtgi_opaque_depth.glsl"
#include "/include/lighting/rt/pt_refl_storage.glsl"
#define VOXEL_FACE_CACHE_READONLY
#include "/include/lighting/rt/pt_reflections.glsl"

// Sample GGX VNDF microfacet normal (Heitz 2018 exact routine).
vec3 pt_refl_sample_ggx_vndf(vec3 viewer_dir, vec2 alpha, vec2 hash) {
    viewer_dir.z = max(viewer_dir.z, 1e-4);
    vec3 v = normalize(vec3(alpha * viewer_dir.xy, viewer_dir.z));
    vec3 t1 = (v.z < 0.9999)
        ? normalize(cross(v, vec3(0.0, 0.0, 1.0)))
        : vec3(1.0, 0.0, 0.0);
    vec3 t2 = cross(t1, v);
    float a = 1.0 / (1.0 + v.z);
    float rd = sqrt(clamp01(hash.x));
    float phi = (hash.y < a) ? hash.y / a * pi : pi + (hash.y - a) / (1.0 - a) * pi;
    float p1 = rd * cos(phi);
    float p2 = rd * sin(phi) * ((hash.y < a) ? 1.0 : v.z);
    vec3 h = p1 * t1 + p2 * t2 + sqrt(max0(1.0 - p1 * p1 - p2 * p2)) * v;
    return normalize(vec3(alpha * h.xy, max0(h.z)));
}

void main() {
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 active_dims = pt_refl_active_dims(full_size);
    // True Wave32 (8x4) rotating Bayer mapping across each 2x2 block of
    // workgroups (16x8 px = 4 independent Wave32s):
    //   - Smooth (< 0.28) / hand : all 4 Wave32s trace (1.0x1.0 full-res)
    //   - Satin (0.28..0.52)     : Wave32s 2..3 exit at 0 rays (checkerboard)
    //   - Rough (0.52..0.85)     : Wave32s 1..3 exit at 0 rays (rotating 2x2)
    bool paired = ((gl_WorkGroupID.x | 1u) < gl_NumWorkGroups.x)
        && ((gl_WorkGroupID.y | 1u) < gl_NumWorkGroups.y);
    uint wave = 0u;
    ivec2 texel;
    if (paired) {
        uvec2 wg_sub = gl_WorkGroupID.xy & 1u;
        wave = wg_sub.x | (wg_sub.y << 1u);
        uint lane = gl_LocalInvocationIndex;
        uint bayer = wave ^ ((uint(frameCounter) & 1u) << 1u) ^ ((uint(frameCounter) >> 1u) & 1u);
        uint sx = ((bayer + 1u) >> 1u) & 1u;
        uint sy = bayer & 1u;
        texel = ivec2(gl_WorkGroupID.xy >> 1u) * ivec2(16, 8)
            + ivec2(((lane & 7u) << 1u) | sx, ((lane >> 3u) << 1u) | sy);
    } else {
        texel = ivec2(gl_GlobalInvocationID.xy);
    }
    const uvec4 invalid_slot = uvec4(0u, 0xBC000000u, 0x00FF0000u, 0u);
    if (any(greaterThanEqual(texel, full_size))) {
        return;
    }
    if (any(greaterThanEqual(texel, active_dims))) {
        pt_refl_store(0, texel, full_size, invalid_slot);
        return;
    }

    RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
    bool is_hand = surface.kind == rtgi_hand;
#ifdef LOD_MOD_ACTIVE
    bool skip_surface = (surface.kind == rtgi_sky || surface.kind == rtgi_lod);
#else
    bool skip_surface = (surface.kind == rtgi_sky);
#endif
    if (skip_surface) {
        pt_refl_store(0, texel, full_size, invalid_slot);
        return;
    }

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 position_view = rtgi_opaque_view_pos(surface, vec2(texel) + 0.5, full_size, jitter);
    float view_dist = max(-position_view.z, 1e-4);

    if (!is_hand && view_dist > pt_refl_max_distance) {
        pt_refl_store(0, texel, full_size, invalid_slot);
        return;
    }

    vec4 gbuf0 = texelFetch(colortex1, texel, 0);
    mat4x2 data = mat4x2(
        unpack_unorm_2x8(gbuf0.x),
        unpack_unorm_2x8(gbuf0.y),
        unpack_unorm_2x8(gbuf0.z),
        unpack_unorm_2x8(gbuf0.w)
    );
    uint material_mask = uint(round(255.0 * data[1].y));
    vec2 light_levels = data[3];

#if defined NORMAL_MAPPING || defined SPECULAR_MAPPING
    vec4 gbuf1 = texelFetch(colortex2, texel, 0);
#endif
#ifdef SPECULAR_MAPPING
    vec4 spec_map = vec4(unpack_unorm_2x8(gbuf1.z), unpack_unorm_2x8(gbuf1.w));
#if TEXTURE_FORMAT == TEXTURE_FORMAT_LAB
    bool empty_spec = max_of(spec_map.rgb) < (0.5 / 255.0)
        && (spec_map.a < (0.5 / 255.0) || spec_map.a > (254.5 / 255.0));
#else
    bool empty_spec = max_of(spec_map.rgb) < (0.5 / 255.0);
#endif
#else
    const bool empty_spec = true;
#endif

    // Fast matte early-out BEFORE 900-line material_from() & rain_puddles():
    // default terrain/foliage/dirt/stone/sand (masks 0, 2..7, 103) with no PBR
    // specular map and no active rain wetness at this pixel always have
    // ssr_multiplier == 0.0.
    bool is_matte_vanilla_mask = (material_mask == 0u || material_mask == 103u
        || (material_mask >= 2u && material_mask <= 7u));
#if defined WORLD_OVERWORLD && defined RAIN_PUDDLES
    bool can_rain_wet = !is_hand && wetness > eps && biome_may_rain > eps
        && material_mask != 5u && light_levels.y > (12.5 / 15.0);
#else
    const bool can_rain_wet = false;
#endif
    if (empty_spec && is_matte_vanilla_mask && !can_rain_wet) {
        pt_refl_store(0, texel, full_size, invalid_slot);
        return;
    }

    vec3 albedo = vec3(data[0], data[1].x);
    vec3 flat_normal = decode_unit_vector(data[2]);

    vec3 position_scene = view_to_scene_space(position_view);
    vec3 world_pos = position_scene + cameraPosition;

    Material material = material_from(
        albedo, material_mask, world_pos, flat_normal, light_levels
    );

    vec3 normal = flat_normal;
    bool parallax_shadow = false;
#ifdef NORMAL_MAPPING
    normal = decode_unit_vector(gbuf1.xy);
#endif
#ifdef SPECULAR_MAPPING
    decode_specular_map(spec_map, material, parallax_shadow);
#endif

#if defined WORLD_OVERWORLD && defined RAIN_PUDDLES
    if (!is_hand && wetness > eps && biome_may_rain > eps) {
        get_rain_puddles(
            world_pos, flat_normal, light_levels, material.porosity, material_mask,
            normal, material.albedo, material.f0, material.roughness, material.ssr_multiplier
        );
    }
#endif

    material.roughness = clamp(material.roughness * PT_REFL_ROUGHNESS_SCALE, 0.002, 1.0);

    // Matte early-out: 0 rays on stone, dirt, grass, wood, concrete.
    if (material.ssr_multiplier <= eps || material.roughness > pt_refl_max_roughness) {
        pt_refl_store(0, texel, full_size, invalid_slot);
        return;
    }

    // Wave-coherent adaptive resolution for rough surfaces: entire Wave32s exit
    // at 0 rays on satin (>= 0.28, 1/2 checkerboard) and rough (>= 0.52, 1/4
    // rotating 2x2), while mirrors & held items keep 100% full resolution.
    if (!is_hand
        && ((wave >= 2u && material.roughness >= pt_refl_halfres_roughness)
            || (wave >= 1u && material.roughness >= pt_refl_quarterres_roughness))) {
        pt_refl_store(0, texel, full_size, pt_refl_pack(
            vec3(0.0), pt_refl_untraced, normal, material.roughness, 0.0, view_dist, false
        ));
        return;
    }

    vec3 eye_scene = gbufferModelViewInverse[3].xyz;
    vec3 world_dir = normalize(position_scene - eye_scene);

    // Guard steep PBR normal maps against backfacing view vectors.
    if (dot(normal, -world_dir) < 0.01) {
        normal = flat_normal;
    }

    // Only true mirrors (water, puddles, glass <= 0.025) trace a deterministic
    // delta ray; glossy metals, gems, polished stone, and rough surfaces all
    // trace physically accurate GGX VNDF cones driven directly by roughness.
    vec3 ray_dir;
    float g_weight = 1.0;
    if (material.roughness <= pt_refl_smooth_cutoff) {
        ray_dir = reflect(world_dir, normal);
        if (dot(flat_normal, ray_dir) <= 0.0) {
            ray_dir = reflect(world_dir, flat_normal);
        }
    } else {
        float eff_rough = material.roughness;
        // Sample STBN at the active sub-grid coordinate so 1/2-res and 1/4-res
        // tracing preserves true blue-noise cancellation instead of clumpy dither.
        ivec2 stbn_px = (material.roughness >= pt_refl_quarterres_roughness && !is_hand)
            ? (texel >> 1)
            : ((material.roughness >= pt_refl_halfres_roughness && !is_hand)
                ? ivec2(texel.x >> 1, texel.y)
                : texel);
        vec4 stbn = sample_stbn(stbn_px, frameCounter + 17);
        // Specular VNDF lobe trim removes the long grazing Cauchy tail that
        // causes 1-SPP salt-and-pepper noise while improving Wave32 coherence.
        float vndf_trim = mix(0.52, 0.35, smoothstep(0.05, 0.50, material.roughness));
        vec2 hash = vec2(stbn.x * vndf_trim, stbn.y);

        mat3 tbn = get_tbn_matrix(normal);
        vec3 tangent_dir = world_dir * tbn;
        vec3 micro_n = tbn * pt_refl_sample_ggx_vndf(-tangent_dir, vec2(eff_rough), hash);
        ray_dir = reflect(world_dir, micro_n);

        if (dot(flat_normal, ray_dir) <= 0.02) {
            ray_dir = normalize(ray_dir - flat_normal * (dot(flat_normal, ray_dir) - 0.04));
        }

        float NoL = max(dot(normal, ray_dir), 1e-3);
        float NoV = max(dot(normal, -world_dir), 1e-2);
        float alpha_sq = sqr(material.roughness);
        float v1 = v1_smith_ggx(NoV, alpha_sq);
        float v2 = v2_smith_ggx(NoL, NoV, alpha_sq);
        g_weight = clamp(2.0 * NoL * v2 / max(v1, 1e-4), 0.35, 1.15);
    }

    // Pack receiver surface fields BEFORE pt_refl_trace() so normal (3 VGPRs),
    // roughness, view_dist, is_hand, g_weight, and texel occupy minimal VGPRs
    // across DDA + cold-wall NEE.
    uint packed_nr = packUnorm4x8(vec4(
        clamp01(encode_unit_vector(normal)),
        clamp01(material.roughness),
        1.0 / 32.0
    ));
    uint packed_zw = floatBitsToUint(
        is_hand ? -max(abs(view_dist), 1e-4) : max(abs(view_dist), 1e-4)
    );
    uint texel_p = uint(texel.x) | (uint(texel.y) << 16u);
    uint gw_sl_p = packHalf2x16(vec2(
        g_weight,
        is_hand ? max(light_levels.y, eye_skylight) : light_levels.y
    ));

    vec3 origin_voxel = is_hand
        ? scene_to_voxel_space(eye_scene + world_dir * 0.15)
        : (scene_to_voxel_space(position_scene) + flat_normal * 0.04);
    uint ray_dir_p = packUnorm2x16(clamp01(encode_unit_vector(ray_dir)));
    f16vec3 origin_v16 = f16vec3(origin_voxel);

    vec4 trace_res = pt_refl_trace(
        origin_voxel, ray_dir, pt_refl_ray_distance,
        unpackUnorm4x8(packed_nr).z,
        light_dir, unpackHalf2x16(gw_sl_p).y, texel_p, false
    );
    vec3 final_rad = trace_res.rgb;
    float final_hit_dist = trace_res.w;
    ivec2 out_texel = ivec2(int(texel_p & 0xFFFFu), int(texel_p >> 16u));

    // U6: Post-trace reflected volumetric sunbeams & emitter mist halos
    final_rad += pt_refl_volumetric_fog(
        vec3(origin_v16),
        decode_unit_vector(unpackUnorm2x16(ray_dir_p)),
        final_hit_dist,
        light_dir,
        unpackHalf2x16(gw_sl_p).y,
        texel_p
    );

    final_rad *= unpackHalf2x16(gw_sl_p).x;

    // Soft-compress extreme single-sample specular fireflies (tighter on rough
    // VNDF cones to prevent bright sky/emitter speckle dithering).
    float lum = dot(final_rad, luminance_weights);
    float ff_knee = mix(14.0, 8.0, smoothstep(0.04, 0.25, unpackUnorm4x8(packed_nr).z));
    if (lum > ff_knee) {
        final_rad *= (ff_knee + 3.0 * log2(1.0 + (lum - ff_knee) * 0.25)) / lum;
    }

    vec3 safe_rad = (!any(isnan(final_rad)) && !any(isinf(final_rad)))
        ? clamp(final_rad, vec3(0.0), vec3(65000.0))
        : vec3(0.0);
    float safe_hd = (!isnan(final_hit_dist) && !isinf(final_hit_dist))
        ? clamp(final_hit_dist, -2.0, 512.0)
        : pt_refl_invalid;
    pt_refl_store(0, out_texel, full_size, uvec4(
        packHalf2x16(safe_rad.rg),
        packHalf2x16(vec2(safe_rad.b, safe_hd)),
        packed_nr,
        packed_zw
    ));
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
