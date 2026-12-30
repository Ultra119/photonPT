#ifndef INCLUDE_LIGHTING_PT_REFL_STORAGE
#define INCLUDE_LIGHTING_PT_REFL_STORAGE

// Shared SSBO layout & packing for Full-Res Wave32 Path-Traced Specular
// Reflections stored in Iris bufferObject.8 (3 banks x 16 B/px = 48 B/px at
// native 1.0x1.0 resolution, 0 custom image.* slots):
//   Bank 0 : raw (written by deferred4_a trace) -> overwritten with final
//            output by deferred4_d -> 1-tap direct read in deferred4.fsh.
//   Bank 1 : temporal history (even frames)
//   Bank 2 : temporal history (odd frames)
//
// Each 16-byte uvec4 slot packs:
//   .x : packHalf2x16(radiance.rg)          (demodulated linear Rec.2020)
//   .y : packHalf2x16(vec2(radiance.b, hit_dist))
//          hit_dist >  0.0 : valid PT reflection (metric distance, 256.0 = sky)
//          hit_dist <= 0.0 : invalid / matte / distant pixel
//   .z : packUnorm4x8(vec4(oct_normal.xy, roughness, history_len / 32.0))
//   .w : floatBitsToUint(is_hand ? -view_z : view_z)

#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/lighting/bsdf.glsl"
#include "/include/lighting/voxel/voxel_constants.glsl"
#include "/include/surface/material.glsl"

const float pt_refl_invalid              = -1.0;
const float pt_refl_untraced             = -0.5;
const float pt_refl_smooth_cutoff        = 0.025;
#if PT_REFL_ROUGH_SUBRES == 0
const float pt_refl_halfres_roughness    = 2.0;
const float pt_refl_quarterres_roughness = 2.0;
#elif PT_REFL_ROUGH_SUBRES == 2
const float pt_refl_halfres_roughness    = 0.12;
const float pt_refl_quarterres_roughness = 0.30;
#else
const float pt_refl_halfres_roughness    = 0.22;
const float pt_refl_quarterres_roughness = 0.45;
#endif
const float pt_refl_max_roughness        = float(PT_REFL_MAX_ROUGHNESS);
const float pt_refl_fade_roughness       = max(pt_refl_max_roughness - 0.15, 0.05);
const float pt_refl_max_distance         = min(float(RT_CLIPMAP_SIZE) * 0.5 - 4.0, float(PT_REFL_DISTANCE));
const float pt_refl_ray_distance         = min(float(RT_CLIPMAP_SIZE) * 0.5 - 4.0, float(PT_REFL_RAY_DISTANCE));

struct PtReflSample {
    vec3 radiance;
    float hit_dist;
    vec3 normal;
    float roughness;
    float history_len;
    float view_z;
    bool is_hand;
};

#ifdef PT_REFLECTIONS
#ifdef PT_REFL_STORAGE_READONLY
layout(std430, binding = 8) readonly buffer PtReflBuffer {
    uvec4 pt_refl_buf[];
};
#else
layout(std430, binding = 8) buffer PtReflBuffer {
    uvec4 pt_refl_buf[];
};
#endif

ivec2 pt_refl_active_dims(ivec2 full_size) {
    return clamp(ivec2(ceil(vec2(full_size) * taau_render_scale - 0.5)), ivec2(1), full_size);
}

uint pt_refl_slot_index(int bank, ivec2 texel, ivec2 dims) {
    uint stride = uint(dims.x) * uint(dims.y);
    return uint(bank) * stride + uint(texel.y) * uint(dims.x) + uint(texel.x);
}

uvec4 pt_refl_pack(
    vec3 radiance,
    float hit_dist,
    vec3 normal,
    float roughness,
    float history_len,
    float view_z,
    bool is_hand
) {
    vec3 safe_rad = (!any(isnan(radiance)) && !any(isinf(radiance)))
        ? clamp(radiance, vec3(0.0), vec3(65000.0))
        : vec3(0.0);
    float safe_hd = (!isnan(hit_dist) && !isinf(hit_dist))
        ? clamp(hit_dist, -2.0, 512.0)
        : pt_refl_invalid;
    vec2 oct_n = clamp01(encode_unit_vector(normal));
    float signed_z = is_hand ? -max(abs(view_z), 1e-4) : max(abs(view_z), 1e-4);
    return uvec4(
        packHalf2x16(safe_rad.rg),
        packHalf2x16(vec2(safe_rad.b, safe_hd)),
        packUnorm4x8(vec4(oct_n, clamp01(roughness), clamp01(history_len * (1.0 / 32.0)))),
        floatBitsToUint(signed_z)
    );
}

PtReflSample pt_refl_unpack(uvec4 p) {
    PtReflSample s;
    vec2 rg = unpackHalf2x16(p.x);
    vec2 bd = unpackHalf2x16(p.y);
    vec4 nr = unpackUnorm4x8(p.z);
    float sz = uintBitsToFloat(p.w);
    s.radiance = (!any(isnan(vec3(rg, bd.x))) && !any(isinf(vec3(rg, bd.x))))
        ? max0(vec3(rg, bd.x))
        : vec3(0.0);
    s.hit_dist = (!isnan(bd.y) && !isinf(bd.y)) ? bd.y : pt_refl_invalid;
    s.normal = decode_unit_vector(nr.xy);
    s.roughness = nr.z;
    s.history_len = nr.w * 32.0;
    s.is_hand = sz < 0.0;
    s.view_z = (!isnan(sz) && !isinf(sz)) ? abs(sz) : 0.0;
    return s;
}

uvec4 pt_refl_load_raw(int bank, ivec2 texel, ivec2 dims) {
    uint idx = pt_refl_slot_index(bank, texel, dims);
    if (idx >= pt_refl_buf.length()) {
        return uvec4(0u, packHalf2x16(vec2(0.0, pt_refl_invalid)), 0x00FF0000u, 0u);
    }
    return pt_refl_buf[idx];
}

PtReflSample pt_refl_load(int bank, ivec2 texel, ivec2 dims) {
    uint idx = pt_refl_slot_index(bank, texel, dims);
    if (idx >= pt_refl_buf.length()) {
        PtReflSample empty;
        empty.radiance = vec3(0.0);
        empty.hit_dist = pt_refl_invalid;
        empty.normal = vec3(0.0, 1.0, 0.0);
        empty.roughness = 1.0;
        empty.history_len = 0.0;
        empty.view_z = 0.0;
        empty.is_hand = false;
        return empty;
    }
    return pt_refl_unpack(pt_refl_buf[idx]);
}

#ifndef PT_REFL_STORAGE_READONLY
void pt_refl_store(int bank, ivec2 texel, ivec2 dims, uvec4 packed_val) {
    uint idx = pt_refl_slot_index(bank, texel, dims);
    if (idx < pt_refl_buf.length()) {
        pt_refl_buf[idx] = packed_val;
    }
}
#endif

// Demodulated specular Fresnel + albedo tint + roughness energy fade evaluated
// at native resolution in deferred4.fsh.
vec3 pt_refl_demodulated_weight(Material material, float NoV) {
    vec3 albedo_tint = material.is_hardcoded_metal ? material.albedo : vec3(1.0);
    float r = clamp01(material.roughness);
    float rough_grazing_damp = sqr(1.0 - r);

    // Roughness-attenuated environment Fresnel (Lagarde / Frostbite):
    // strongly suppresses grazing reflection boost on flat rough dielectrics
    // while preserving full physical Fresnel on smooth mirrors, glass, and puddles.
    vec3 fresnel_die = fresnel_dielectric(NoV, material.f0.x);
    fresnel_die = mix(vec3(material.f0.x), fresnel_die, rough_grazing_damp * (1.0 - r));

    vec3 fresnel_met = material.is_hardcoded_metal
        ? fresnel_lazanyi_2019(NoV, material.f0, material.f82)
        : fresnel_schlick(NoV, material.f0);
    fresnel_met = mix(material.f0, fresnel_met, mix(0.35, 1.0, rough_grazing_damp));

    vec3 fresnel = mix(fresnel_die, fresnel_met, material.metalness);
    float rough_fade = 1.0 - smoothstep(pt_refl_fade_roughness, pt_refl_max_roughness, r);
    vec3 ms_comp = get_specular_multiscatter_compensation(material.f0, r, NoV);
    return albedo_tint * fresnel * ms_comp * (material.ssr_multiplier * rough_fade * PT_REFL_INTENSITY);
}

#endif // PT_REFLECTIONS

#endif // INCLUDE_LIGHTING_PT_REFL_STORAGE
