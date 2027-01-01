#ifndef INCLUDE_LIGHTING_VOXEL_EMITTER_INDEX_LAYOUT
#define INCLUDE_LIGHTING_VOXEL_EMITTER_INDEX_LAYOUT

#include "voxel_storage.glsl"

#if RT_CLIPMAP_SIZE == 64
#define EMITTER_ROOT_LEVEL 3
#elif RT_CLIPMAP_SIZE <= 128
#define EMITTER_ROOT_LEVEL 4
#elif RT_CLIPMAP_SIZE <= 256
#define EMITTER_ROOT_LEVEL 5
#else
#define EMITTER_ROOT_LEVEL 6
#endif

const ivec3 emitter_leaf_size = rt_voxel_size / 8;
const int emitter_leaf_count = emitter_leaf_size.x * emitter_leaf_size.y * emitter_leaf_size.z;
const int emitter_mask_words = 16;

int emitter_flatten(ivec3 coord, ivec3 size) {
    return coord.x + size.x * (coord.y + size.y * coord.z);
}

ivec3 emitter_unflatten(int index, ivec3 size) {
    return ivec3(index % size.x, (index / size.x) % size.y, index / (size.x * size.y));
}

ivec2 emitter_mark_texel(ivec3 leaf) {
    int index = emitter_flatten(leaf, emitter_leaf_size);
    return ivec2(index & 511, index >> 9);
}

ivec3 emitter_level_size(int level) {
    int side = 1 << level;
    return (emitter_leaf_size + side - 1) >> level;
}

int emitter_level_count(int level) {
    ivec3 size = emitter_level_size(level);
    return size.x * size.y * size.z;
}

int emitter_level_offset(int level) {
    int offset = emitter_leaf_count * emitter_mask_words;
    for (int i = 0; i < level; ++i) {
        offset += emitter_level_count(i);
    }
    return offset;
}

bool emitter_index_member(uint payload) {
    return EMISSION_STRENGTH > 0.0 && (payload >> 31u) != 0u
        && voxel_box_emitter(voxel_block_id(payload));
}

// Quantized importance weight in [1..64] proportional to emitter radiant flux
// (L15 lava/glowstone -> 64, L14 torch/campfire -> 49, L10 soul -> 21,
// L5 amethyst -> 2, L1 glow_lichen -> 1). Always >= 1 so every indexed emitter
// retains exact unbiased non-zero sampling probability.
uint emitter_index_flux_weight(uint block_id) {
    uint palette_id = emitter_palette_id(block_id);
    float level = (block_id == voxel_magma_block_id)
        ? 3.0
        : voxel_light_level(palette_id - 32u);
    float resp = voxel_light_response(level) * emitter_coverage_scale(block_id);
    return uint(clamp(round(64.0 * resp), 1.0, 64.0));
}

// Level-0 leaf metadata packs exact member count (0..512, bits 0..9) alongside
// total leaf flux weight (0..32768, bits 10..31). Levels 1..ROOT store pure
// summed flux weights.
uint emitter_pack_leaf_meta(uint count, uint flux) {
    return (flux << 10u) | (count & 0x3FFu);
}

uint emitter_leaf_count_from_word(uint word) {
    return word & 0x3FFu;
}

uint emitter_leaf_flux_from_word(uint word) {
    return word >> 10u;
}

#endif
