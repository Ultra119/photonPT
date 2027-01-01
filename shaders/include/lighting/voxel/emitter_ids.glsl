#ifndef INCLUDE_LIGHTING_VOXEL_EMITTER_IDS
#define INCLUDE_LIGHTING_VOXEL_EMITTER_IDS

// Voxel geometry IDs from block.properties. The palette mapping also keeps
// the corresponding raster material parameters when these IDs are drawn.
const uint voxel_torch_id = 114u;
const uint voxel_lantern_id = 115u;
const uint voxel_soul_torch_id = 116u;
const uint voxel_soul_lantern_id = 117u;
const uint voxel_copper_torch_id = 118u;
const uint voxel_copper_lantern_id = 119u;
const uint voxel_redstone_torch_id = 120u;
const uint voxel_lava_cauldron_id = 121u;
const uint voxel_magma_block_id = 122u;
const uint voxel_furnace_id = 123u;
const uint voxel_crying_obsidian_id = 124u;
const uint voxel_dragon_egg_id = 125u;

uint emitter_palette_id(uint block_id) {
    switch (block_id) {
        case voxel_torch_id: return 36u;
        case voxel_lantern_id: return 35u;
        case voxel_soul_torch_id:
        case voxel_soul_lantern_id: return 43u;
        case voxel_copper_torch_id:
        case voxel_copper_lantern_id: return 60u;
        case voxel_redstone_torch_id: return 38u;
        case voxel_lava_cauldron_id: return 39u;
        case voxel_magma_block_id: return 40u;
        case voxel_furnace_id: return 36u;
        case voxel_crying_obsidian_id: return 47u;
        case voxel_dragon_egg_id: return 54u;
        default: return block_id;
    }
}

bool voxel_emitter_id(uint block_id) {
    return (32u <= block_id && block_id < 80u && block_id != 58u && block_id != 63u)
        || (voxel_torch_id <= block_id && block_id <= voxel_dragon_egg_id);
}

// Wispy non-indexed foliage emitters (Nether fungi, eyeblossoms/torchflowers):
// pass-through in DDA and emit via passed_emission when entered (step > 0).
// Indexed open emitters (glow_lichen 34, cave_vines 37, amethyst 55, fire, etc.)
// are handled by voxel_open_emitter() + Channel 3 ReSTIR DI without double-counting.
bool voxel_thin_plant_emitter(uint block_id) {
    return block_id == 49u || block_id == 59u;
}

// Non-full-cube emitters (torches, lanterns, end rods, glow lichen, cave vines,
// campfires, candles, brewing stands, amethyst clusters, sea pickles, enchanting
// tables, dragon eggs, emissive plants, portals): never promoted to 1x1x1 opaque
// cubes in voxel_update / sun DDA / AO DDA (exact sun shadows come from shadowtex1).
bool voxel_non_full_emitter(uint block_id) {
    return voxel_thin_plant_emitter(block_id)
        || block_id == 33u || block_id == 34u || block_id == 36u || block_id == 37u
        || block_id == 41u || block_id == 43u || block_id == 45u || block_id == 47u
        || block_id == 48u || block_id == 50u || block_id == 54u || block_id == 55u
        || block_id == 56u || block_id == 57u || block_id == 62u
        || (block_id >= voxel_torch_id && block_id <= voxel_redstone_torch_id)
        || block_id == voxel_dragon_egg_id;
}

// Emitters indexed for NEE / ReSTIR DI; excludes ubiquitous dim L1 sculk
// (46, 56, 57), dim L3 magma_block (122), spawners/heads (47), and Nether/
// decorative flora (49, 59).
bool voxel_box_emitter(uint block_id) {
    return voxel_emitter_id(block_id)
        && block_id != 46u && block_id != 47u
        && block_id != 49u && block_id != 56u
        && block_id != 57u && block_id != 59u
        && block_id != voxel_magma_block_id;
}

#endif
