#ifndef INCLUDE_LIGHTING_SHADOWS_BLOCKLIGHT_DENOISE
#define INCLUDE_LIGHTING_SHADOWS_BLOCKLIGHT_DENOISE

#include "/include/lighting/shadows/shadow_denoise.glsl"

// Full-resolution spatiotemporal Direct Blocklight + Entity/Foliage Shadow SVGF
// packed into Region [6*N .. 10*N) of unified bufferObject.2 (`shadow_buf[]`,
// +32 B/px = 4 uvec2/px, 0 extra SSBO slots, 0 custom image slots).
//
// Zero-race bank reuse across the frame:
//   - bank = frameCounter & 1 (cur_bank), prev_bank = 1 - bank:
//     * deferred3_h (temporal): reads prev_bank (history), writes cur_bank (2 uvec2/px):
//         slot0.x = packHalf2x16(di_rgb.rg)
//         slot0.y = packHalf2x16(vec2(di_rgb.b, fast_luma))
//         slot1.x = sigma_rel_u8 (0..2.0) [0..7]
//                 | age_u8 (0..25.5)      [8..15]
//                 | penumbra_u8 (0..2.5m) [16..23]
//                 | flags_u8              [24..31]
//                   (bit 0 = valid world pixel, bit 1 = dynamic entity shadow zone)
//         slot1.y = packUnorm2x16(encode_unit_vector(dominant_light_dir))
//     * deferred3_i (filter pass 1): reads cur_bank -> writes prev_bank.slot0 (spatial_a)
//         prev.slot0.x = packHalf2x16(di_rgb.rg)
//         prev.slot0.y = packHalf2x16(vec2(di_rgb.b, sigma_abs))
//     * deferred3_j (filter pass 2): reads prev_bank.slot0 -> writes prev_bank.slot1 (final)
//         prev.slot1.x = packHalf2x16(di_rgb.rg)
//         prev.slot1.y = packHalf2x16(vec2(di_rgb.b, 0.0))
//     * deferred4 (shading): adds prev_bank.slot1 to pure Indirect GI when di_stamp active.

struct BlocklightHistorySample {
    vec3 radiance;
    float fast_luma;
    float sigma_rel;
    float age;
    float penumbra_world;
    vec3 light_dir;
    bool valid;
    bool ent_zone;
};

const float bl_denoise_max_age = 20.0;
const float bl_denoise_ent_soft_max_age = 24.0;
const float bl_denoise_soft_max_age = 56.0;

uint bl_pack_stats(
    float sigma_rel, float age, float penumbra_world,
    bool valid, bool ent_zone, bool fol_hint, bool all_static_clear,
    bool many_cluster
) {
    uint sig_u8 = uint(clamp(round(sigma_rel * (255.0 / 2.0)), 0.0, 255.0));
    uint age_u8 = uint(clamp(round(age * 4.0), 0.0, 255.0));
    uint pen_u8 = uint(clamp(round(penumbra_world * (255.0 / 2.5)), 0.0, 255.0));
    uint flg_u8 = (valid ? 1u : 0u) | (ent_zone ? 2u : 0u)
        | (fol_hint ? 4u : 0u) | (all_static_clear ? 8u : 0u)
        | (many_cluster ? 16u : 0u);
    return sig_u8 | (age_u8 << 8u) | (pen_u8 << 16u) | (flg_u8 << 24u);
}

void bl_unpack_stats(
    uint packed_stats,
    out float sigma_rel,
    out float age,
    out float penumbra_world,
    out bool valid,
    out bool ent_zone
) {
    sigma_rel = float(packed_stats & 255u) * (2.0 / 255.0);
    age = float((packed_stats >> 8u) & 255u) * 0.25;
    penumbra_world = float((packed_stats >> 16u) & 255u) * (2.5 / 255.0);
    valid = ((packed_stats >> 24u) & 1u) != 0u;
    ent_zone = ((packed_stats >> 25u) & 1u) != 0u;
}

uint bl_bank_base(ivec2 texel, ivec2 full_size, int bank) {
    uint pixel_count = uint(full_size.x) * uint(full_size.y);
    return (6u + uint(bank) * 2u) * pixel_count + shadow_pixel_index(texel, full_size) * 2u;
}

BlocklightHistorySample bl_load_history(ivec2 texel, ivec2 full_size, int bank) {
    BlocklightHistorySample s;
    s.radiance = vec3(0.0);
    s.fast_luma = 0.0;
    s.sigma_rel = 0.0;
    s.age = 0.0;
    s.penumbra_world = 0.0;
    s.light_dir = vec3(0.0, 1.0, 0.0);
    s.valid = false;
    s.ent_zone = false;

    uint base = bl_bank_base(texel, full_size, bank);
    if (base + 1u >= shadow_buf.length()) {
        return s;
    }

    uvec2 slot0 = shadow_buf[base];
    uvec2 slot1 = shadow_buf[base + 1u];
    vec2 rg = unpackHalf2x16(slot0.x);
    vec2 bf = unpackHalf2x16(slot0.y);
    s.radiance = max0(vec3(rg, bf.x));
    s.fast_luma = max0(bf.y);
    bl_unpack_stats(slot1.x, s.sigma_rel, s.age, s.penumbra_world, s.valid, s.ent_zone);
    s.light_dir = decode_unit_vector(unpackUnorm2x16(slot1.y));
    return s;
}

uint bl_load_history_stats(ivec2 texel, ivec2 full_size, int bank) {
    uint base = bl_bank_base(texel, full_size, bank);
    return (base + 1u < shadow_buf.length()) ? shadow_buf[base + 1u].x : 0u;
}

#ifndef SHADOW_DENOISE_READONLY
void bl_store_history(
    ivec2 texel,
    ivec2 full_size,
    int bank,
    vec3 radiance,
    float fast_luma,
    float sigma_rel,
    float age,
    float penumbra_world,
    vec3 light_dir,
    bool valid,
    bool ent_zone,
    bool fol_hint,
    bool all_static_clear,
    bool many_cluster
) {
    uint base = bl_bank_base(texel, full_size, bank);
    if (base + 1u >= shadow_buf.length()) {
        return;
    }

    vec3 clamped = clamp(radiance, vec3(0.0), vec3(65000.0));
    uvec2 slot0 = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, clamp(fast_luma, 0.0, 65000.0)))
    );
    uvec2 slot1 = uvec2(
        bl_pack_stats(sigma_rel, age, penumbra_world, valid, ent_zone, fol_hint, all_static_clear, many_cluster),
        packUnorm2x16(encode_unit_vector(light_dir))
    );
    shadow_buf[base] = slot0;
    shadow_buf[base + 1u] = slot1;
}

void bl_store_spatial_a(ivec2 texel, ivec2 full_size, int prev_bank, vec3 radiance, float sigma_abs) {
    uint base = bl_bank_base(texel, full_size, prev_bank);
    if (base >= shadow_buf.length()) {
        return;
    }
    vec3 clamped = clamp(radiance, vec3(0.0), vec3(65000.0));
    shadow_buf[base] = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, clamp(sigma_abs, 0.0, 65000.0)))
    );
}

void bl_store_output(ivec2 texel, ivec2 full_size, int prev_bank, vec3 radiance) {
    uint base = bl_bank_base(texel, full_size, prev_bank);
    if (base + 1u >= shadow_buf.length()) {
        return;
    }
    vec3 clamped = clamp(radiance, vec3(0.0), vec3(65000.0));
    shadow_buf[base + 1u] = uvec2(
        packHalf2x16(clamped.rg),
        packHalf2x16(vec2(clamped.b, 0.0))
    );
}
#endif

// Returns vec4(radiance.rgb, sigma_rel) on valid aged taps, or w < 0.0 when invalid (0 out params).
vec4 bl_load_history_tap(ivec2 texel, ivec2 full_size, int bank) {
    uint base = bl_bank_base(texel, full_size, bank);
    if (base + 1u >= shadow_buf.length()) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    uint st = shadow_buf[base + 1u].x;
    if (((st >> 24u) & 1u) == 0u || ((st >> 8u) & 255u) == 0u) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    uvec2 slot0 = shadow_buf[base];
    vec3 rad = max0(vec3(unpackHalf2x16(slot0.x), unpackHalf2x16(slot0.y).x));
    float sig_rel = float(st & 255u) * (2.0 / 255.0);
    return vec4(rad, sig_rel);
}

vec4 bl_load_spatial_a(ivec2 texel, ivec2 full_size, int prev_bank) {
    uint base = bl_bank_base(texel, full_size, prev_bank);
    if (base >= shadow_buf.length()) {
        return vec4(0.0);
    }
    uvec2 slot = shadow_buf[base];
    return vec4(unpackHalf2x16(slot.x), unpackHalf2x16(slot.y));
}

uvec2 bl_load_spatial_a_raw(ivec2 texel, ivec2 full_size, int prev_bank) {
    uint base = bl_bank_base(texel, full_size, prev_bank);
    return base < shadow_buf.length() ? shadow_buf[base] : uvec2(0u);
}

#ifndef SHADOW_DENOISE_READONLY
void bl_store_output_raw(ivec2 texel, ivec2 full_size, int prev_bank, uvec2 raw_slot) {
    uint base = bl_bank_base(texel, full_size, prev_bank);
    if (base + 1u >= shadow_buf.length()) {
        return;
    }
    shadow_buf[base + 1u] = raw_slot;
}
#endif

// Lightweight header-only history load (skips light_dir decode & optional radiance unpack).
void bl_load_history_header(
    ivec2 texel,
    ivec2 full_size,
    int bank,
    out uvec2 slot0,
    out uvec2 slot1
) {
    uint base = bl_bank_base(texel, full_size, bank);
    if (base + 1u >= shadow_buf.length()) {
        slot0 = uvec2(0u);
        slot1 = uvec2(0u);
        return;
    }
    slot0 = shadow_buf[base];
    slot1 = shadow_buf[base + 1u];
}

vec3 bl_load_output(ivec2 texel, ivec2 full_size, int prev_bank) {
    uint base = bl_bank_base(texel, full_size, prev_bank);
    if (base + 1u >= shadow_buf.length()) {
        return vec3(0.0);
    }
    uvec2 slot = shadow_buf[base + 1u];
    vec2 rg = unpackHalf2x16(slot.x);
    vec2 b0 = unpackHalf2x16(slot.y);
    return max0(vec3(rg, b0.x));
}

#endif // INCLUDE_LIGHTING_SHADOWS_BLOCKLIGHT_DENOISE
