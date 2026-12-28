#if !defined INCLUDE_LIGHTING_SHADOWS_DENOISE
#define INCLUDE_LIGHTING_SHADOWS_DENOISE

// Full-resolution spatiotemporal shadow denoiser SSBO layout in bufferObject.2
// (48 bytes/pixel = 6 uvec2 per pixel, 0 custom image slots):
//   Region 0 [0 .. 2*N): Temporal history bank 0 (even frames), 2 uvec2/pixel
//     slot0.x = packHalf2x16(shadow.rg)
//     slot0.y = packHalf2x16(vec2(shadow.b, sss_depth))
//     slot1.x = fp16(m2) [low 16b] | age_u8 (0..25.5) [bits 16..23] | penumbra_u8 (0..2.0m) [bits 24..31]
//     slot1.y = fp16(linear_z) [low 16b] | normal_u16 [high 16b]
//   Region 1 [2*N .. 4*N): Temporal history bank 1 (odd frames), 2 uvec2/pixel
//   Region 2 [4*N .. 5*N): Spatial À-Trous pass 1 scratch, 1 uvec2/pixel
//     slot.x  = packHalf2x16(shadow.rg)
//     slot.y  = packHalf2x16(vec2(shadow.b, variance))
//   Region 3 [5*N .. 6*N): Spatial À-Trous pass 2 final output (read by d4), 1 uvec2/pixel
//     slot.x  = packHalf2x16(shadow.rg)
//     slot.y  = packHalf2x16(vec2(shadow.b, sss_depth))

struct ShadowHistorySample {
    vec3 shadow;
    float sss_depth;
    float m2;
    float age;
    float penumbra_world;
    float linear_z;
    float normal_code;
};

const float shadow_denoise_max_age = 12.0;

uint shadow_pack_stats(float m2, float age, float penumbra_world) {
    uint m2_h = packHalf2x16(vec2(clamp(m2, 0.0, 65000.0), 0.0)) & 0xFFFFu;
    uint age_u8 = uint(clamp(round(age * 10.0), 0.0, 255.0));
    uint pen_u8 = uint(clamp(round(penumbra_world * (255.0 / 2.0)), 0.0, 255.0));
    return m2_h | (age_u8 << 16u) | (pen_u8 << 24u);
}

void shadow_unpack_stats(uint packed_stats, out float m2, out float age, out float penumbra_world) {
    m2 = unpackHalf2x16(packed_stats & 0xFFFFu).x;
    age = float((packed_stats >> 16u) & 255u) * 0.1;
    penumbra_world = float(packed_stats >> 24u) * (2.0 / 255.0);
}

uint shadow_pixel_index(ivec2 texel, ivec2 full_size) {
    return uint(texel.y) * uint(full_size.x) + uint(texel.x);
}

uint shadow_pack_guide(float linear_z, float normal_code) {
    uint z_half = packHalf2x16(vec2(clamp(linear_z, 0.0, 65000.0), 0.0)) & 0xFFFFu;
    uint n_u16 = uint(clamp(round(normal_code * 65535.0), 0.0, 65535.0));
    return z_half | (n_u16 << 16u);
}

void shadow_unpack_guide(uint packed_guide, out float linear_z, out float normal_code) {
    linear_z = unpackHalf2x16(packed_guide & 0xFFFFu).x;
    normal_code = float(packed_guide >> 16u) * (1.0 / 65535.0);
}

float shadow_luma(vec3 s) {
    return dot(s, vec3(0.2627, 0.6780, 0.0593));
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
    s.m2 = 1.0;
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
    shadow_unpack_stats(slot1.x, s.m2, s.age, s.penumbra_world);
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
    float m2,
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
        shadow_pack_stats(m2, age, penumbra_world),
        shadow_pack_guide(linear_z, normal_code)
    );
    shadow_buf[base] = slot0;
    shadow_buf[base + 1u] = slot1;
}

void shadow_store_spatial_a(ivec2 texel, ivec2 full_size, vec3 shadow, float variance) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    uint idx = 4u * pixel_count + shadow_pixel_index(texel, full_size);
    if (idx >= shadow_buf.length()) {
        return;
    }
    vec3 clamped = clamp(shadow, vec3(0.0), vec3(65000.0));
    shadow_buf[idx] = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, clamp(variance, 0.0, 65000.0)))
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

#endif // INCLUDE_LIGHTING_SHADOWS_DENOISE
