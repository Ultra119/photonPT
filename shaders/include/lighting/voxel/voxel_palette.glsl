#if !defined INCLUDE_LIGHTING_VOXEL_PALETTE
#define INCLUDE_LIGHTING_VOXEL_PALETTE

// global.glsl included by parent program
#include "/include/lighting/voxel/light_colors.glsl"
#include "emitter_shape.glsl"
#include "/include/utility/color.glsl"

struct VoxelMaterial {
    vec3 albedo;
    vec3 emission;
    float roughness;
    float sss_amount;
    bool is_solid;
    bool is_translucent;
};

// Normalized emitter color for light-only voxels.
vec3 get_voxel_light_color(uint block_id) {
    uint idx = clamp(block_id, 32u, 79u) - 32u;
    return voxel_light_color_norm(idx);
}

float emitter_coverage_scale(uint block_id) {
    switch (block_id) {
        case 34u: return 0.41; // glow_lichen (41% opaque lacy wall decal)
        case 37u: return 0.22; // cave_vines lit (berries ~10% of crossed sheets)
        case 41u: return 0.51; // brewing_stand / trial_spawner (51% opaque frame)
        case 47u: return 0.69; // spawner (69% opaque iron cage)
        case 49u: return 0.22; // crimson/warped_fungus (20-23% opaque)
        case 55u: return 0.30; // amethyst cluster/buds (12-55% opaque)
        case 59u: return 0.21; // open_eyeblossom / torchflower (21-38% opaque)
        default:  return 1.0;
    }
}

vec3 get_voxel_emission(uint block_id, EmitterBox box) {
    if (!voxel_emitter_id(block_id)) {
        return vec3(0.0);
    }
    uint palette_id = emitter_palette_id(block_id);
    float level = (block_id == voxel_magma_block_id)
        ? 3.0
        : voxel_light_level(palette_id - 32u);
    vec3 color = max0(get_voxel_light_color(palette_id) * rec709_to_rec2020);
    vec3 areas = emitter_face_areas(box);
    float coverage = emitter_coverage_scale(block_id);
    float area_scale = (max_of(areas) >= 0.85 || coverage < 1.0)
        ? 1.0
        : clamp(3.0 / max(dot(areas, vec3(1.0)), 1e-4), 1.0, 48.0);
    return color * (voxel_emission_anchor * EMISSION_STRENGTH * voxel_light_response(level) * area_scale * coverage);
}

vec3 get_voxel_emission(uint payload) {
    return get_voxel_emission(
        (payload >> 24u) & 0x7Fu,
        voxel_emitter_box_from_payload(payload)
    );
}

// Physically calibrated block albedos & materials
VoxelMaterial get_voxel_material(uint block_id, vec3 fallback_color, EmitterBox emitter_box) {
    VoxelMaterial mat;
    mat.albedo = fallback_color;
    mat.emission = vec3(0.0);
    mat.roughness = 0.85;
    mat.sss_amount = 0.0;
    mat.is_solid = true;
    mat.is_translucent = false;

    if (block_id == 0u) {
        mat.albedo = vec3(0.0);
        mat.is_solid = false;
        return mat;
    }

    if (voxel_emitter_id(block_id)) {
        mat.emission = get_voxel_emission(block_id, emitter_box);
        mat.roughness = 0.5;
    }

    // Base block types according to block.properties
    switch (block_id) {
        // Water
        case 1u:
            mat.albedo = vec3(0.05, 0.15, 0.25);
            mat.roughness = 0.05;
            mat.is_solid = false;
            mat.is_translucent = true;
            break;

        // Small & tall plants (10002-10004)
        case 2u:
        case 3u:
        case 4u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.12, 0.22, 0.06);
            mat.roughness = 0.90;
            mat.is_solid = true;
            mat.is_translucent = true;
            break;

        // Leaves & foliage (10005)
        case 5u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.06, 0.14, 0.03);
            mat.roughness = 0.90;
            mat.sss_amount = 0.0;
            mat.is_solid = true;
            mat.is_translucent = true;
            break;

        // Solid strong SSS (10006: mushroom blocks, azalea)
        case 6u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.45, 0.20, 0.15);
            mat.roughness = 0.80;
            mat.is_solid = true;
            break;

        // Sand, sandstone (10007)
        case 7u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.72, 0.65, 0.46);
            mat.roughness = 0.88;
            mat.is_solid = true;
            break;

        // Ice, packed ice, blue ice (10008)
        case 8u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.55, 0.70, 0.90);
            mat.roughness = 0.20;
            mat.sss_amount = 0.25;
            mat.is_solid = true;
            mat.is_translucent = true;
            break;

        // Red sand, red sandstone, pumpkin (10009)
        case 9u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.68, 0.36, 0.18);
            mat.roughness = 0.88;
            mat.is_solid = true;
            break;

        // Granite, diorite, dirt path, nylium (10010)
        case 10u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.55, 0.48, 0.44);
            mat.roughness = 0.70;
            mat.is_solid = true;
            break;

        // Obsidian, nether bricks (10011)
        case 11u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.14, 0.08, 0.12);
            mat.roughness = 0.45;
            mat.is_solid = true;
            break;

        // Metals: iron, gold, netherite (10012)
        case 12u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.70, 0.70, 0.70);
            mat.roughness = 0.25;
            mat.is_solid = true;
            break;

        // Gems & quartz: diamond, emerald, lapis, quartz, amethyst, redstone block (10013)
        case 13u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.80, 0.80, 0.80);
            mat.roughness = 0.25;
            mat.is_solid = true;
            break;

        // Thin/volumetric strong SSS plants (sugar cane, bamboo, vines, dripleaf)
        case 14u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.10, 0.20, 0.05);
            mat.roughness = 0.85;
            mat.is_solid = true;
            mat.is_translucent = true;
            break;

        // Weak SSS / flat decals
        case 15u:
            mat.albedo = clamp(fallback_color, vec3(0.10), vec3(0.50));
            mat.roughness = 0.70;
            mat.is_solid = false; // Never block rays! Leaf litter & petals are flat decals!
            break;

        // Chorus plant & End stone (10016-10017)
        case 16u:
        case 17u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.75, 0.76, 0.55);
            mat.roughness = 0.80;
            mat.is_solid = true;
            break;

        // Warped stems & hyphae (10019-10022)
        case 19u:
        case 20u:
        case 21u:
        case 22u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.16, 0.36, 0.34);
            mat.roughness = 0.78;
            mat.is_solid = true;
#ifdef HARDCODED_EMISSION
            mat.emission = max0(vec3(0.08, 0.35, 0.32) * rec709_to_rec2020) * EMISSION_STRENGTH;
#endif
            break;

        // Crimson stems & hyphae (10023-10026)
        case 23u:
        case 24u:
        case 25u:
        case 26u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.36, 0.14, 0.20);
            mat.roughness = 0.78;
            mat.is_solid = true;
#ifdef HARDCODED_EMISSION
            mat.emission = max0(vec3(0.35, 0.06, 0.10) * rec709_to_rec2020) * EMISSION_STRENGTH;
#endif
            break;

        // Solid copper blocks & double cut-copper slabs (10027)
        case 27u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.60, 0.35, 0.25);
            mat.roughness = 0.50;
            mat.is_solid = true;
            break;

        // Wood planks, logs, crafting blocks (10029)
        case 29u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.48, 0.32, 0.18);
            mat.roughness = 0.75;
            mat.is_solid = true;
            break;

        // Solid weak SSS (10031: mangrove roots, porous in DDA)
        case 31u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.26, 0.20, 0.14);
            mat.roughness = 0.85;
            mat.is_solid = false;
            mat.is_translucent = true;
            break;

        // Non-solid, non-SSS thin/cross/structural decor (10102: dripstone, scaffolding, pots)
        case 102u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.55);
            mat.roughness = 0.85;
            mat.is_solid = false;
            break;

        // Porous copper grates (10126: pass-through attenuation in DDA)
        case 126u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.60, 0.35, 0.25);
            mat.roughness = 0.50;
            mat.is_solid = false;
            mat.is_translucent = true;
            break;

        // Non-solid sculk vein decal (10127)
        case 127u:
            mat.albedo = clamp(fallback_color, vec3(0.05), vec3(0.35));
            mat.roughness = 0.80;
            mat.is_solid = false;
            break;

        // Redstone logic components and wire
        case 58u:
            mat.albedo = clamp(fallback_color, vec3(0.08), vec3(0.45));
            mat.emission = vec3(0.0);
            mat.roughness = 0.85;
            mat.is_solid = false;
            break;

        // Clear glass, glass panes, rails, thin decor pass-through.
        case 80u:
            mat.albedo = vec3(0.95);
            mat.roughness = 0.04;
            mat.is_solid = false;
            mat.is_translucent = true;
            break;

        // Full-cube tinted/diffuse surfaces (block.10097)
        case 97u:
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : vec3(0.75);
            mat.roughness = 0.85;
            mat.is_solid = true;
            mat.is_translucent = false;
            break;

        // Tinted glass (block.10099): light-blocking dark amethyst glass
        case 99u:
            mat.albedo = vec3(0.06, 0.04, 0.08);
            mat.roughness = 0.04;
            mat.is_solid = true;
            mat.is_translucent = false;
            break;

        // Stained glass / tinted translucent (10081 - 10096)
        case 81u:
        case 82u:
        case 83u:
        case 84u:
        case 85u:
        case 86u:
        case 87u:
        case 88u:
        case 89u:
        case 90u:
        case 91u:
        case 92u:
        case 93u:
        case 94u:
        case 95u:
        case 96u: {
            uint tint_idx = clamp(block_id - 81u, 0u, 15u);
            mat.albedo = voxel_tint_color(tint_idx);
            mat.roughness = 0.04;
            mat.is_solid = false;
            mat.is_translucent = true;
            break;
        }

        default:
            // Fallback to reasonable albedo
            mat.albedo = (max_of(fallback_color) > 0.01) ? fallback_color : clamp(fallback_color, vec3(0.08), vec3(0.45));
            mat.is_solid = true;
            break;
    }

    mat.albedo = max0(mat.albedo * rec709_to_rec2020);
    return mat;
}

#endif // INCLUDE_LIGHTING_VOXEL_PALETTE

