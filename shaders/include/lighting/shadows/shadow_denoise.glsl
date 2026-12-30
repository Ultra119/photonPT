#if !defined INCLUDE_LIGHTING_SHADOWS_DENOISE
#define INCLUDE_LIGHTING_SHADOWS_DENOISE

#include "/include/lighting/shadows/sigma_denoise.glsl"

// Full-resolution spatiotemporal SIGMA shadow denoiser SSBO layout in
// bufferObject.2 (48 bytes/pixel = 6 uvec2 per pixel, 0 custom image slots,
// 0 extra VRAM):
//   Region 0 [0 .. 2*N): Temporal history bank 0 (even frames), 2 uvec2/pixel
//     slot0.x = packHalf2x16(shadow.rg)
//     slot0.y = packHalf2x16(vec2(shadow.b, sss_depth))
//     slot1.x = fast_luma_u8 (0..2.0) [bits 0..7]
//             | sigma_u8 (0..1.0)     [bits 8..15]
//             | age_u8 (0..25.5)      [bits 16..23]
//             | penumbra_u8 (0..2.5m) [bits 24..31]
//     slot1.y = fp16(linear_z) [low 16b] | normal_u16 [high 16b]
//   Region 1 [2*N .. 4*N): Temporal history bank 1 (odd frames), 2 uvec2/pixel
//   Region 2 [4*N .. 5*N): Spatial anisotropic pass 1 scratch, 1 uvec2/pixel
//     slot.x  = packHalf2x16(shadow.rg)
//     slot.y  = packHalf2x16(vec2(shadow.b, sigma))
//   Region 3 [5*N .. 6*N): Spatial anisotropic pass 2 final output (read by d4), 1 uvec2/pixel
//     slot.x  = packHalf2x16(shadow.rg)
//     slot.y  = packHalf2x16(vec2(shadow.b, sss_depth))

struct ShadowHistorySample {
    vec3 shadow;
    float sss_depth;
    float fast_luma;
    float sigma;
    float age;
    float penumbra_world;
    float linear_z;
    float normal_code;
};

const float shadow_denoise_max_age = 16.0;
const float shadow_denoise_soft_max_age = 24.0;

uint shadow_pack_stats(float fast_luma, float sigma, float age, float penumbra_world) {
    uint fast_u8 = uint(clamp(round(fast_luma * (255.0 / 2.0)), 0.0, 255.0));
    uint sig_u8 = uint(clamp(round(sigma * 255.0), 0.0, 255.0));
    uint age_u8 = uint(clamp(round(age * 10.0), 0.0, 255.0));
    uint pen_u8 = uint(clamp(round(penumbra_world * (255.0 / 2.5)), 0.0, 255.0));
    return fast_u8 | (sig_u8 << 8u) | (age_u8 << 16u) | (pen_u8 << 24u);
}

void shadow_unpack_stats(
    uint packed_stats,
    out float fast_luma,
    out float sigma,
    out float age,
    out float penumbra_world
) {
    fast_luma = float(packed_stats & 255u) * (2.0 / 255.0);
    sigma = float((packed_stats >> 8u) & 255u) * (1.0 / 255.0);
    age = float((packed_stats >> 16u) & 255u) * 0.1;
    penumbra_world = float(packed_stats >> 24u) * (2.5 / 255.0);
}

uint shadow_pixel_index(ivec2 texel, ivec2 full_size) {
    return uint(texel.y) * uint(full_size.x) + uint(texel.x);
}

uint shadow_pack_guide(float linear_z, float normal_code) {
    return sigma_pack_guide(linear_z, normal_code);
}

void shadow_unpack_guide(uint packed_guide, out float linear_z, out float normal_code) {
    sigma_unpack_guide(packed_guide, linear_z, normal_code);
}

float shadow_luma(vec3 s) {
    return sigma_luma(s);
}

#ifdef SHADOW_DENOISE_READONLY
layout(std430, binding = 2) readonly buffer ShadowDenoiseBuffer {
    uvec2 shadow_buf[];
};
#else
layout(std430, binding = 2) buffer ShadowDenoiseBuffer {
    uvec2 shadow_buf[];
};
#endif

ShadowHistorySample shadow_load_history(ivec2 texel, ivec2 full_size, int bank) {
    ShadowHistorySample s;
    s.shadow = vec3(1.0);
    s.sss_depth = 0.0;
    s.fast_luma = 1.0;
    s.sigma = 0.0;
    s.age = 0.0;
    s.penumbra_world = 0.0;
    s.linear_z = 0.0;
    s.normal_code = 0.0;

    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint base = uint(bank) * (2u * pixel_count) + shadow_pixel_index(texel, full_size) * 2u;
    if (base + 1u >= shadow_buf.length()) {
        return s;
    }

    uvec2 slot0 = shadow_buf[base];
    uvec2 slot1 = shadow_buf[base + 1u];
    vec2 rg = unpackHalf2x16(slot0.x);
    vec2 bs = unpackHalf2x16(slot0.y);
    s.shadow = vec3(rg, bs.x);
    s.sss_depth = bs.y;
    shadow_unpack_stats(slot1.x, s.fast_luma, s.sigma, s.age, s.penumbra_world);
    shadow_unpack_guide(slot1.y, s.linear_z, s.normal_code);
    return s;
}

#ifndef SHADOW_DENOISE_READONLY
void shadow_store_history(
    ivec2 texel,
    ivec2 full_size,
    int bank,
    vec3 shadow,
    float sss_depth,
    float fast_luma,
    float sigma,
    float age,
    float penumbra_world,
    float linear_z,
    float normal_code
) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint base = uint(bank) * (2u * pixel_count) + shadow_pixel_index(texel, full_size) * 2u;
    if (base + 1u >= shadow_buf.length()) {
        return;
    }

    vec3 clamped = clamp(shadow, vec3(0.0), vec3(65000.0));
    uvec2 slot0 = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, clamp(sss_depth, -65000.0, 65000.0)))
    );
    uvec2 slot1 = uvec2(
        shadow_pack_stats(fast_luma, sigma, age, penumbra_world),
        shadow_pack_guide(linear_z, normal_code)
    );
    shadow_buf[base] = slot0;
    shadow_buf[base + 1u] = slot1;
}

void shadow_store_spatial_a(ivec2 texel, ivec2 full_size, vec3 shadow, float sigma) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint idx = 4u * pixel_count + shadow_pixel_index(texel, full_size);
    if (idx >= shadow_buf.length()) {
        return;
    }
    vec3 clamped = clamp(shadow, vec3(0.0), vec3(65000.0));
    shadow_buf[idx] = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, clamp(sigma, 0.0, 65000.0)))
    );
}

void shadow_store_output(ivec2 texel, ivec2 full_size, vec3 shadow, float sss_depth) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint idx = 5u * pixel_count + shadow_pixel_index(texel, full_size);
    if (idx >= shadow_buf.length()) {
        return;
    }
    vec3 clamped = clamp(shadow, vec3(0.0), vec3(65000.0));
    shadow_buf[idx] = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, clamp(sss_depth, -65000.0, 65000.0)))
    );
}
#endif

vec4 shadow_load_spatial_a(ivec2 texel, ivec2 full_size) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint idx = 4u * pixel_count + shadow_pixel_index(texel, full_size);
    if (idx >= shadow_buf.length()) {
        return vec4(1.0, 1.0, 1.0, 0.0);
    }
    uvec2 slot = shadow_buf[idx];
    return vec4(unpackHalf2x16(slot.x), unpackHalf2x16(slot.y));
}

vec4 shadow_load_output(ivec2 texel, ivec2 full_size) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint idx = 5u * pixel_count + shadow_pixel_index(texel, full_size);
    if (idx >= shadow_buf.length()) {
        return vec4(1.0, 1.0, 1.0, 0.0);
    }
    uvec2 slot = shadow_buf[idx];
    return vec4(unpackHalf2x16(slot.x), unpackHalf2x16(slot.y));
}

// Shared full-res guide accessors for full-res blocklight SIGMA passes
// (avoids duplicating linear_z + normal_code storage in bufferObject.14).
uint shadow_load_guide_raw(ivec2 texel, ivec2 full_size, int bank) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint base = uint(bank) * (2u * pixel_count) + shadow_pixel_index(texel, full_size) * 2u;
    if (base + 1u >= shadow_buf.length()) {
        return 0u;
    }
    return shadow_buf[base + 1u].y;
}

#ifndef SHADOW_DENOISE_READONLY
void shadow_store_guide_only(
    ivec2 texel, ivec2 full_size, int bank, float linear_z, float normal_code
) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint base = uint(bank) * (2u * pixel_count) + shadow_pixel_index(texel, full_size) * 2u;
    if (base + 1u >= shadow_buf.length()) {
        return;
    }
    shadow_buf[base + 1u].y = sigma_pack_guide(linear_z, normal_code);
}
#endif

#endif // INCLUDE_LIGHTING_SHADOWS_DENOISE
