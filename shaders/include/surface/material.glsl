#if !defined INCLUDE_MISC_MATERIAL
#define INCLUDE_MISC_MATERIAL

#include "/include/post_processing/aces/matrices.glsl"
#include "/include/lighting/voxel/emitter_ids.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"

const float air_n = 1.000293; // for 0°C and 1 atm
const float water_n = 1.333; // for 20°C

struct Material {
    vec3 albedo;
    vec3 emission;
    vec3 f0;
    vec3 f82; // hardcoded metals only
    float roughness;
    float metalness;
    float sss_amount;
    float sheen_amount; // SSS "sheen" for tall grass
    float porosity;
    float ssr_multiplier;
    bool is_metal;
    bool is_hardcoded_metal;
};

const Material water_material = Material(
    vec3(0.0),
    vec3(0.0),
    vec3(0.02),
    vec3(0.0),
    0.002,
    0.0,
    1.0,
    0.0,
    0.0,
    1.0,
    false,
    false
);

// Hardcoded LabPBR 1.3 metal F0 / F82 (Jessie LC), converted to working
// Rec.2020 and fetched via compact switch helpers (0 Vulkan const-array spill).
vec3 get_labpbr_metal_f0(uint metal_id) {
    vec3 f0_709;
    switch (metal_id) {
        case 0u: f0_709 = vec3(0.78, 0.77, 0.74); break; // Iron
        case 1u: f0_709 = vec3(1.00, 0.90, 0.61); break; // Gold
        case 2u: f0_709 = vec3(1.00, 0.98, 1.00); break; // Aluminum
        case 3u: f0_709 = vec3(0.77, 0.80, 0.79); break; // Chrome
        case 4u: f0_709 = vec3(1.00, 0.89, 0.73); break; // Copper
        case 5u: f0_709 = vec3(0.79, 0.87, 0.85); break; // Lead
        case 6u: f0_709 = vec3(0.92, 0.90, 0.83); break; // Platinum
        default: f0_709 = vec3(1.00, 1.00, 0.91); break; // Silver
    }
    return clamp01(f0_709 * rec709_to_rec2020);
}

vec3 get_labpbr_metal_f82(uint metal_id) {
    vec3 f82_709;
    switch (metal_id) {
        case 0u: f82_709 = vec3(0.74, 0.76, 0.76); break;
        case 1u: f82_709 = vec3(1.00, 0.93, 0.73); break;
        case 2u: f82_709 = vec3(0.96, 0.97, 0.98); break;
        case 3u: f82_709 = vec3(0.74, 0.79, 0.78); break;
        case 4u: f82_709 = vec3(1.00, 0.90, 0.80); break;
        case 5u: f82_709 = vec3(0.83, 0.80, 0.83); break;
        case 6u: f82_709 = vec3(0.89, 0.87, 0.81); break;
        default: f82_709 = vec3(1.00, 1.00, 0.95); break;
    }
    return clamp01(f82_709 * rec709_to_rec2020);
}

// Smooth reflection eligibility weight for PBR resource packs: covers the full
// GGX roughness range traced by PT Reflections without Kneemund's hard step
// cliff at roughness = 0.375..0.50.
float pbr_reflection_multiplier(float roughness, float f0_max, float metalness) {
    float f0_vis = mix(smoothstep(0.005, 0.025, f0_max), 1.0, metalness);
    float rough_vis = 1.0 - smoothstep(0.72, 0.88, roughness);
    return f0_vis * rough_vis;
}

#if TEXTURE_FORMAT == TEXTURE_FORMAT_LAB
void decode_specular_map(vec4 specular_map, inout Material material) {
    // Detect Iris default unbound fallback _s texture (all zero or (0,0,0,1)):
    // keep balanced vanilla hardcoded properties for unmapped blocks in partial
    // PBR packs rather than stomping them to flat matte.
    bool empty_spec = max_of(specular_map.rgb) < (0.5 / 255.0)
        && (specular_map.a < (0.5 / 255.0) || specular_map.a > (254.5 / 255.0));
#ifdef HARDCODED_SPECULAR
    if (empty_spec) {
        return;
    }
#endif

    material.roughness = max(sqr(1.0 - specular_map.r), 0.002);
    float em_lab = specular_map.a * step(specular_map.a, 254.5 / 255.0);
    material.emission = max(material.emission, material.albedo * em_lab);
    material.is_metal = false;
    material.is_hardcoded_metal = false;
    material.metalness = 0.0;
    material.f82 = vec3(0.0);

    if (specular_map.g < 229.5 / 255.0) {
        // Dielectrics (LabPBR 1.3: 0..229 maps linearly to F0)
        float f0_val = (specular_map.g > 0.5 / 255.0) ? max(specular_map.g, 0.02) : 0.02;
        material.f0 = vec3(f0_val);

        float has_sss = step(64.5 / 255.0, specular_map.b);
        material.sss_amount = max(
            material.sss_amount,
            linear_step(64.0 / 255.0, 1.0, specular_map.b * has_sss)
        );
        material.porosity = linear_step(
            0.0,
            64.0 / 255.0,
            max0(specular_map.b - specular_map.b * has_sss)
        );
    } else if (specular_map.g < 237.5 / 255.0) {
        // Hardcoded metals (230..237)
        uint metal_id = clamp(uint(round(255.0 * specular_map.g)) - 230u, 0u, 7u);
        material.f0 = get_labpbr_metal_f0(metal_id);
        material.f82 = get_labpbr_metal_f82(metal_id);
        material.metalness = 1.0;
        material.is_metal = true;
        material.is_hardcoded_metal = true;
        material.porosity = 0.0;
    } else {
        // Albedo metal (238..255)
        material.f0 = max(material.albedo, vec3(0.04));
        material.metalness = 1.0;
        material.is_metal = true;
        material.porosity = 0.0;
    }

    material.ssr_multiplier = pbr_reflection_multiplier(
        material.roughness, max_of(material.f0), material.metalness
    );
}
#elif TEXTURE_FORMAT == TEXTURE_FORMAT_OLD
void decode_specular_map(vec4 specular_map, inout Material material) {
    bool empty_spec = max_of(specular_map.rgb) < (0.5 / 255.0);
#ifdef HARDCODED_SPECULAR
    if (empty_spec) {
        return;
    }
#endif

    material.roughness = max(sqr(1.0 - specular_map.r), 0.002);
    material.metalness = clamp01(specular_map.g);
    material.is_metal = material.metalness > 0.5;
    material.is_hardcoded_metal = false;
    material.f82 = vec3(0.0);
    material.f0 = mix(vec3(0.04), max(material.albedo, vec3(0.04)), material.metalness);
    material.porosity *= (1.0 - material.metalness);
    material.emission = max(material.emission, material.albedo * specular_map.b);

    material.ssr_multiplier = pbr_reflection_multiplier(
        material.roughness, max_of(material.f0), material.metalness
    );
}
#endif

void decode_specular_map(
    vec4 specular_map,
    inout Material material,
    out bool parallax_shadow
) {
#if defined POM && defined POM_SHADOW
    // Specular map alpha >= 0.5 => parallax shadow
    parallax_shadow = specular_map.a >= 0.5;
    specular_map.a = fract(specular_map.a * 2.0);
#endif

    decode_specular_map(specular_map, material);
}

// Per-pixel copper oxidation blend: clean orange-rose copper stays gleaming
// metallic while green/teal verdigris patina transitions smoothly into matte
// porous dielectric (so exposed & weathered copper show shiny copper islands
// next to matte patina on the same block).
void apply_copper_material(vec3 hsl, float luma, inout Material material) {
    float patina_hue = max(
        isolate_hue(hsl, 130.0, 55.0),
        isolate_hue(hsl, 175.0, 45.0)
    );
    float patina = smoothstep(0.18, 0.55, patina_hue);
    float metal_grain = smoothstep(0.28, 0.68, luma);
    float rough_clean = mix(0.30, 0.15, metal_grain);
    float rough_patina = mix(0.76, 0.58, metal_grain);

    material.metalness = 1.0 - patina;
    material.is_metal = material.metalness > 0.5;
    material.roughness = mix(rough_clean, rough_patina, patina);
    material.f0 = mix(max(material.albedo, vec3(0.20)), vec3(0.035), patina);
    material.porosity = mix(0.0, 0.35, patina);
    material.ssr_multiplier = mix(1.0, 0.60, patina);
}

Material material_from(
    vec3 albedo_srgb,
    uint material_mask,
    vec3 world_pos,
    vec3 normal,
    inout vec2 light_levels
) {
    uint raw_mask = material_mask;
    material_mask = emitter_palette_id(material_mask);
    if (material_mask == 126u) {
        material_mask = 28u; // Copper grates keep copper specular
    } else if (material_mask == 127u) {
        material_mask = 46u; // Sculk veins keep dim sculk glow
    } else if (material_mask == 103u) {
        material_mask = 0u; // Guaranteed full-cube default terrain
    }
    vec3 block_pos = fract(world_pos);

    Material material;
    material.albedo = srgb_eotf_inv(albedo_srgb) * rec709_to_rec2020;
    material.emission = vec3(0.0);
    material.f0 = vec3(0.03);
    material.f82 = vec3(0.0);
    material.roughness = 0.85;
    material.metalness = 0.0;
    material.sss_amount = 0.0;
    material.sheen_amount = 0.0;
    material.porosity = 0.45;
    material.ssr_multiplier = 0.0;
    material.is_metal = false;
    material.is_hardcoded_metal = false;

    vec3 hsl = rgb_to_hsl(albedo_srgb);
    // Note: rgb_to_hsl() returns HSV (hsl.z = max(r,g,b)), which saturates near
    // 1.0 on vivid metals/gems. Use perceptual sRGB luma for roughness detail.
    float luma = dot(albedo_srgb, vec3(0.2126, 0.7152, 0.0722));

    // -------------------------------------------------------------------------
    //   Vanilla hardcoded materials (balanced roughness, F0, metalness, porosity)
    // -------------------------------------------------------------------------
    if ((80u <= material_mask && material_mask <= 96u)
        || material_mask == 99u
        || (64u <= material_mask && material_mask < 80u)) {
        // Clear glass, stained glass, tinted glass
#ifdef HARDCODED_SPECULAR
        material.f0 = vec3(material_mask == 99u ? 0.045 : 0.04);
        material.roughness = (material_mask == 99u) ? 0.025 : 0.02;
        material.porosity = 0.0;
        material.ssr_multiplier = 1.0;
#endif
#ifdef HARDCODED_SSS
        material.sss_amount = (material_mask == 80u || material_mask == 99u) ? 0.0 : 0.2;
#endif
        return material;
    }

    switch (material_mask) {
        case 0u:
#ifdef HARDCODED_SPECULAR
            // Default stone / unclassified partial blocks
            material.roughness = mix(0.88, 0.64, smoothstep(0.20, 0.65, hsl.z));
            material.f0 = vec3(0.03);
            material.porosity = 0.45;
#endif
            break;

        case 1u:
            // Water (handled in translucent / water pass)
            material.porosity = 0.0;
            break;

        case 2u:
        case 3u:
        case 4u:
            // Small & tall plants
            material.porosity = 0.70;
#ifdef HARDCODED_SSS
            material.sss_amount = 0.5;
            material.sheen_amount = 1.0;
#endif
            break;

        case 5u:
            // Leaves (waxy cuticle sun highlight, matte for reflection perf)
            material.porosity = 0.60;
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.78, 0.52, smoothstep(0.16, 0.55, hsl.z));
            material.f0 = vec3(0.025);
            material.sheen_amount = 0.5;
#endif
#ifdef HARDCODED_SSS
            material.sss_amount = 1.0;
#endif
            break;

        case 6u:
            // Solid strong SSS (mushroom blocks)
            material.porosity = 0.65;
#ifdef HARDCODED_SSS
            material.sss_amount = 0.6;
#endif
            break;

        case 7u:
            // Sand & sandstone (subtle quartz sparkle in direct sun, matte refl)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.92, 0.74, linear_step(0.78, 0.96, hsl.z));
            material.f0 = vec3(0.025);
            material.porosity = 0.75;
#endif
            break;

        case 8u:
            // Ice, packed ice, blue ice (IOR 1.31 -> F0 = 0.025)
#ifdef HARDCODED_SPECULAR
        {
            float frost = smoothstep(0.55, 0.88, luma);
            material.roughness = mix(0.22, 0.045, frost);
            material.f0 = vec3(0.025);
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
        }
#endif
#ifdef HARDCODED_SSS
            material.sss_amount = 0.75;
#endif
            break;

        case 9u:
            // Red sand, red sandstone, pumpkin
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.90, 0.74, linear_step(0.45, 0.78, luma));
            material.f0 = vec3(0.025);
            material.porosity = 0.70;
#endif
            break;

        case 10u:
            // Raw granite/diorite and polished granite/diorite walls
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.78, 0.56, smoothstep(0.32, 0.76, luma));
            material.f0 = vec3(0.035);
            material.porosity = 0.40;
#endif
            break;

        case 11u:
            // Obsidian (fractured volcanic glass, IOR ~1.49 -> F0 = 0.038;
            // dark chipped crevices stay matte stone while purple mineral
            // facets catch soft volcanic glints without a black-plastic sheen)
#ifdef HARDCODED_SPECULAR
        {
            float facet = smoothstep(0.06, 0.28, luma);
            material.roughness = mix(0.54, 0.24, facet);
            material.f0 = vec3(0.038);
            material.porosity = 0.05;
            material.ssr_multiplier = mix(0.45, 0.80, facet);
        }
#endif
            break;

        case 12u:
            // Polished solid metals (gold_block, iron_block, netherite_block)
#ifdef HARDCODED_SPECULAR
        {
            float is_netherite = 1.0 - smoothstep(0.32, 0.46, luma);
            float is_iron = (1.0 - smoothstep(0.08, 0.22, hsl.y)) * (1.0 - is_netherite);
            float gold_sheen = smoothstep(0.42, 0.92, luma);
            float iron_sheen = smoothstep(0.55, 0.90, luma);
            float neth_sheen = smoothstep(0.14, 0.34, luma);
            float r_gold = mix(0.25, 0.10, gold_sheen);
            float r_iron = mix(0.28, 0.13, iron_sheen);
            float r_neth = mix(0.38, 0.24, neth_sheen);
            material.roughness = mix(mix(r_gold, r_iron, is_iron), r_neth, is_netherite);
            material.f0 = max(material.albedo, vec3(0.16));
            material.metalness = 1.0;
            material.is_metal = true;
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
        }
#endif
            break;

        case 13u:
            // Gems & crystals (diamond, emerald, amethyst, lapis, redstone block)
#ifdef HARDCODED_SPECULAR
        {
            float facet = smoothstep(0.20, 0.85, luma);
            float is_diamond = isolate_hue(hsl, 180.0, 35.0) * smoothstep(0.50, 0.80, luma);
            float is_redstone = isolate_hue(hsl, 0.0, 22.0) * smoothstep(0.55, 0.85, hsl.y);
            float r_gem = mix(mix(0.20, 0.085, facet), mix(0.14, 0.055, facet), is_diamond);
            float r_red = mix(0.36, 0.20, smoothstep(0.12, 0.42, luma));
            material.roughness = mix(r_gem, r_red, is_redstone);
            material.f0 = vec3(mix(mix(0.075, 0.17, is_diamond), 0.055, is_redstone));
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
        }
#endif
            break;

        case 14u:
            // Thin/volumetric strong SSS plants (sugar cane, bamboo, vines)
            material.porosity = 0.60;
#ifdef HARDCODED_SSS
            material.sss_amount = 0.6;
#endif
            break;

        case 15u:
            // Weak SSS flat decals & corals
            material.porosity = 0.65;
#ifdef HARDCODED_SSS
            material.sss_amount = 0.1;
#endif
            break;

        case 16u:
            // Chorus plant
            material.porosity = 0.40;
#ifdef HARDCODED_EMISSION
            material.emission = 0.25 * material.albedo * pow4(hsl.z);
#endif
            break;

        case 17u:
            // End stone (porous matte rock, no fake gloss)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.90, 0.74, linear_step(0.55, 0.88, hsl.z));
            material.f0 = vec3(0.025);
            material.porosity = 0.55;
#endif
            break;

        case 18u:
            // Forged/structural metals (iron bars/door/trapdoor, anvil, chain,
            // bell, cauldron, hopper, grindstone, weighted pressure plates)
#ifdef HARDCODED_SPECULAR
        {
            float sheen = smoothstep(0.18, 0.82, luma);
            material.roughness = mix(0.36, 0.16, sheen);
            material.f0 = max(material.albedo, vec3(0.15));
            material.metalness = 1.0;
            material.is_metal = true;
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
        }
#endif
            break;

        case 19u:
            // Warped stem (X)
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float emission_amount = mix(
                1.0,
                float(any(lessThan(
                    vec4(block_pos.yz, 1.0 - block_pos.yz),
                    vec4(rcp(16.0) - 1e-3)
                ))),
                step(0.5, abs(normal.x))
            );
            float blue = isolate_hue(hsl, 200.0, 60.0);
            material.emission = material.albedo * hsl.y * blue * emission_amount;
        }
#endif
            break;

        case 20u:
            // Warped stem (Y)
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float emission_amount = mix(
                1.0,
                float(any(lessThan(
                    vec4(block_pos.xz, 1.0 - block_pos.xz),
                    vec4(rcp(16.0) - 1e-3)
                ))),
                step(0.5, abs(normal.y))
            );
            float blue = isolate_hue(hsl, 200.0, 60.0);
            material.emission = material.albedo * hsl.y * blue * emission_amount;
        }
#endif
            break;

        case 21u:
            // Warped stem (Z)
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float emission_amount = mix(
                1.0,
                float(any(lessThan(
                    vec4(block_pos.xy, 1.0 - block_pos.xy),
                    vec4(rcp(16.0) - 1e-3)
                ))),
                step(0.5, abs(normal.z))
            );
            float blue = isolate_hue(hsl, 200.0, 60.0);
            material.emission = material.albedo * hsl.y * blue * emission_amount;
        }
#endif
            break;

        case 22u:
            // Warped hyphae
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float blue = isolate_hue(hsl, 200.0, 60.0);
            material.emission = material.albedo * hsl.y * blue;
        }
#endif
            break;

        case 23u:
            // Crimson stem (X)
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float emission_amount = mix(
                1.0,
                float(any(lessThan(
                    vec4(block_pos.yz, 1.0 - block_pos.yz),
                    vec4(rcp(16.0) - 1e-3)
                ))),
                step(0.5, abs(normal.x))
            );
            material.emission = material.albedo
                * linear_step(0.33, 0.5, hsl.z)
                * emission_amount;
        }
#endif
            break;

        case 24u:
            // Crimson stem (Y)
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float emission_amount = mix(
                1.0,
                float(any(lessThan(
                    vec4(block_pos.xz, 1.0 - block_pos.xz),
                    vec4(rcp(16.0) - 1e-3)
                ))),
                step(0.5, abs(normal.y))
            );
            material.emission = material.albedo
                * linear_step(0.33, 0.5, hsl.z)
                * emission_amount;
        }
#endif
            break;

        case 25u:
            // Crimson stem (Z)
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
        {
            float emission_amount = mix(
                1.0,
                float(any(lessThan(
                    vec4(block_pos.xy, 1.0 - block_pos.xy),
                    vec4(rcp(16.0) - 1e-3)
                ))),
                step(0.5, abs(normal.z))
            );
            material.emission = material.albedo
                * linear_step(0.33, 0.5, hsl.z)
                * emission_amount;
        }
#endif
            break;

        case 26u:
            // Crimson hyphae
            material.porosity = 0.50;
#ifdef HARDCODED_EMISSION
            material.emission = material.albedo * linear_step(0.33, 0.5, hsl.z);
#endif
            break;

        case 27u:
        case 28u:
            // Copper (solid blocks, grates, rods, doors, trapdoors, chests)
#ifdef HARDCODED_SPECULAR
            apply_copper_material(hsl, luma, material);
#endif
            break;

        case 29u:
        case 30u:
            // Wood planks, logs, furniture (warm satin grain sheen; traced at
            // 1/4 res in PT reflections so wood interiors stay crisp and fast)
#ifdef HARDCODED_SPECULAR
        {
            float grain = smoothstep(0.22, 0.68, luma);
            material.roughness = mix(0.68, 0.44, grain);
            material.f0 = vec3(0.035);
            material.porosity = 0.50;
            material.ssr_multiplier = 0.65;
        }
#endif
            break;

        case 31u:
            // Mangrove roots
            material.porosity = 0.65;
#ifdef HARDCODED_SSS
            material.sss_amount = 0.1;
#endif
            break;

        // ---------------------------------------------------------------------
        //   32..63 - Light-emitting blocks (keep exact emission + surface PBR)
        // ---------------------------------------------------------------------
        case 32u:
            // Sea lantern (glossy crystal lantern)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.24, 0.12, smoothstep(0.45, 0.85, hsl.z));
            material.f0 = vec3(0.05);
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 1.00 * material.albedo * (0.1 + 0.9 * cube(hsl.z));
#endif
            break;

        case 33u:
#ifdef HARDCODED_EMISSION
            // Medium white light (end_rod)
            material.emission = 0.66 * material.albedo * linear_step(0.75, 0.9, hsl.z);
#endif
            break;

        case 34u:
#ifdef HARDCODED_EMISSION
            // Glow lichen: only bright spore specks emit softly.
            material.emission = 0.04 * material.albedo * sqr(linear_step(0.42, 0.78, hsl.z));
#endif
            break;

        case 35u:
#ifdef HARDCODED_EMISSION
            // Strong golden light (glowstone, lantern, lit redstone_lamp)
            material.emission = 0.85 * material.albedo * hsl.z
                * linear_step(0.4, 0.6, 0.2 * hsl.y + 0.55 * hsl.z);
#endif
            break;

        case 36u:
#ifdef HARDCODED_EMISSION
            // Medium golden light (torch, campfire, lit furnace)
            material.emission = 0.85 * material.albedo * linear_step(0.78, 0.85, hsl.z);
#endif
            break;

        case 37u:
#ifdef HARDCODED_SSS
            material.sss_amount = 0.6;
#endif
#ifdef HARDCODED_EMISSION
        {
            float blue = isolate_hue(hsl, 200.0, 30.0);
            material.emission = 0.8 * material.albedo
                * linear_step(0.47, 0.50, 0.2 * hsl.y + 0.5 * hsl.z + 0.1 * blue);
        }
#endif
            break;

        case 38u:
#ifdef HARDCODED_EMISSION
        {
            vec3 ap1 = material.albedo * rec2020_to_ap1_unlit;
            float l = 0.5 * (min_of(ap1) + max_of(ap1));
            float redness = ap1.r * rcp(ap1.g + ap1.b);
            material.emission = 0.33 * material.albedo * step(0.45, redness * l);
        }
#endif
            break;

        case 39u:
#ifdef HARDCODED_EMISSION
            // Lava
            material.emission = 2.0 * material.albedo
                * (0.2 + 0.8 * isolate_hue(hsl, 30.0, 15.0))
                * step(0.4, hsl.y) * hsl.z;
#endif
            break;

        case 40u:
#ifdef HARDCODED_EMISSION
            // Medium orange emissives (fire, shroomlight, magma_block)
            material.emission = 0.60 * material.albedo * (0.1 + 0.9 * cube(hsl.z));
#endif
            break;

        case 41u:
#ifdef HARDCODED_EMISSION
            // Brewing stand / trial spawner
            material.emission = 0.85 * material.albedo * linear_step(0.77, 0.85, hsl.z);
#endif
            break;

        case 42u:
#ifdef HARDCODED_EMISSION
            // Jack o' Lantern
            material.emission = 0.80 * material.albedo * step(0.73, 0.8 * hsl.z);
#endif
            break;

        case 43u:
#ifdef HARDCODED_EMISSION
        {
            float blue = isolate_hue(hsl, 200.0, 30.0);
            material.emission = 0.66 * material.albedo * linear_step(0.8, 1.0, blue + hsl.z);
        }
#endif
            break;

        case 44u:
            // Beacon (crystal + glass housing)
#ifdef HARDCODED_SPECULAR
            material.roughness = 0.06;
            material.f0 = vec3(0.045);
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = step(0.2, hsl.z) * material.albedo
                * step(max_of(abs(block_pos - 0.5)), 0.4);
#endif
            break;

        case 45u:
#ifdef HARDCODED_EMISSION
            // End portal frame
            material.emission = 0.33 * material.albedo * isolate_hue(hsl, 120.0, 50.0);
#endif
            break;

        case 46u:
            // Sculk (subtle organic damp sheen)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.42, 0.28, smoothstep(0.15, 0.60, hsl.z));
            material.f0 = vec3(0.04);
            material.porosity = 0.15;
            material.ssr_multiplier = 0.80;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.2 * material.albedo
                * isolate_hue(hsl, 200.0, 40.0)
                * smoothstep(0.5, 0.7, hsl.z)
                * (1.0 - linear_step(0.0, 20.0, distance(world_pos, cameraPosition)));
#endif
            break;

        case 47u:
            // Pink glow (spawner, dragon_head, crying_obsidian, charged respawn_anchor)
#ifdef HARDCODED_SPECULAR
            if (raw_mask == voxel_crying_obsidian_id) {
                float facet = smoothstep(0.06, 0.28, luma);
                material.roughness = mix(0.54, 0.24, facet);
                material.f0 = vec3(0.038);
                material.porosity = 0.05;
                material.ssr_multiplier = mix(0.45, 0.80, facet);
            }
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.75 * material.albedo * isolate_hue(hsl, 310.0, 50.0);
#endif
            break;

        case 48u:
            // Sea pickle
            material.emission = 0.5 * material.albedo * linear_step(0.5, 0.6, hsl.z);
            break;

        case 49u:
#ifdef HARDCODED_EMISSION
            // Nether mushrooms
            material.emission = 0.80 * material.albedo * step(0.73, 0.1 * hsl.y + 0.7 * hsl.z);
#endif
            break;

        case 50u:
#ifdef HARDCODED_EMISSION
            // Candles
            material.emission = 0.2 * material.albedo * pow4(clamp01(block_pos.y * 2.0));
#endif
            break;

        case 51u:
        case 52u:
        case 53u:
            // Froglights (soft pearlescent sheen)
#ifdef HARDCODED_SPECULAR
            material.roughness = 0.30;
            material.f0 = vec3(0.045);
            material.porosity = 0.10;
            material.ssr_multiplier = 0.90;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.40 * material.albedo * (0.1 + 0.9 * cube(hsl.z));
#endif
            break;

        case 54u:
            // Enchanting table / dragon egg (volcanic obsidian base)
#ifdef HARDCODED_SPECULAR
        {
            float facet = smoothstep(0.06, 0.28, luma);
            material.roughness = mix(0.48, 0.24, facet);
            material.f0 = vec3(0.038);
            material.porosity = 0.05;
            material.ssr_multiplier = mix(0.50, 0.82, facet);
        }
#endif
            break;

        case 55u:
            // Amethyst buds/cluster (crystalline facets + soft glow)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.16, 0.06, smoothstep(0.25, 0.80, hsl.z));
            material.f0 = vec3(0.08);
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.07 * material.albedo * sqr(hsl.z);
#endif
            break;

        case 56u:
#ifdef HARDCODED_SPECULAR
            material.roughness = 0.34;
            material.f0 = vec3(0.04);
            material.porosity = 0.15;
            material.ssr_multiplier = 0.80;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.2 * material.albedo
                * isolate_hue(hsl, 200.0, 40.0)
                * smoothstep(0.5, 0.7, hsl.z)
                * (1.0 - linear_step(0.0, 20.0, distance(world_pos, cameraPosition)));
            material.emission += 0.08 * material.albedo
                * sqr(hsl.z)
                * step(0.5, isolate_hue(hsl, 270.0, 50.0) + 0.55 * hsl.z);
#endif
            break;

        case 57u:
#ifdef HARDCODED_SPECULAR
            material.roughness = 0.34;
            material.f0 = vec3(0.04);
            material.porosity = 0.15;
            material.ssr_multiplier = 0.80;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.16 * material.albedo
                * isolate_hue(hsl, 200.0, 50.0)
                * smoothstep(0.35, 0.70, hsl.z);
#endif
            break;

        case 58u:
            // Non-emitting redstone logic/rails
            material.emission = vec3(0.0);
            break;

        case 59u:
#ifdef HARDCODED_SSS
            material.sss_amount = 0.5;
            material.sheen_amount = 1.0;
#endif
#ifdef HARDCODED_EMISSION
            material.emission = 0.9 * material.albedo * step(0.5, hsl.y);
#endif
            break;

        case 60u:
#ifdef HARDCODED_EMISSION
            // Copper torch and lanterns
            material.emission = 0.05 * material.albedo;
#endif
            break;

        case 61u:
            // Lit copper bulbs (metallic copper housing + warm glowing center)
#ifdef HARDCODED_SPECULAR
            apply_copper_material(hsl, luma, material);
#endif
#ifdef HARDCODED_EMISSION
        {
            float orange_yellow = max(
                isolate_hue(hsl, 30.0, 15.0),
                max(isolate_hue(hsl, 45.0, 15.0),
                    isolate_hue(hsl, 60.0, 15.0))
            );
            if (orange_yellow > 0.5 && hsl.z > 0.65) {
                material.emission = 0.85 * material.albedo
                    * linear_step(0.3, 0.7, hsl.z)
                    * orange_yellow;
            }
        }
#endif
            break;

        case 62u:
        case 63u:
            // Nether portal / End portal
            material.emission = material.albedo;
            break;

        case 97u:
            // Wool & matte fabrics (pure matte, high porosity)
            material.roughness = 0.95;
            material.f0 = vec3(0.015);
            material.porosity = 0.90;
            break;

        // ---------------------------------------------------------------------
        //   144..155 - Balanced vanilla architectural & natural block classes
        // ---------------------------------------------------------------------
        case 144u:
            // Glazed terracotta (kiln-fired glossy ceramic tile)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.20, 0.09, smoothstep(0.22, 0.78, luma));
            material.f0 = vec3(0.052);
            material.porosity = 0.0;
            material.ssr_multiplier = 1.0;
#endif
            break;

        case 145u:
            // Polished quartz, calcite, purpur, bone (marble/ivory sheen)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.30, 0.14, smoothstep(0.45, 0.90, luma));
            material.f0 = vec3(0.048);
            material.porosity = 0.05;
            material.ssr_multiplier = 1.0;
#endif
            break;

        case 146u:
            // Polished stones (andesite, granite, diorite, deepslate, blackstone,
            // tuff, basalt, smooth_stone, lodestone)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.34, 0.18, smoothstep(0.18, 0.74, luma));
            material.f0 = vec3(0.045);
            material.porosity = 0.10;
            material.ssr_multiplier = 1.0;
#endif
            break;

        case 147u:
            // Prismarine & dark prismarine (smooth wet sea-temple mineral)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.34, 0.18, smoothstep(0.18, 0.65, luma));
            material.f0 = vec3(0.048);
            material.porosity = 0.15;
            material.ssr_multiplier = 1.0;
#endif
            break;

        case 148u:
            // Cut stone bricks, deepslate bricks/tiles, nether bricks, red/mud
            // bricks (subtle broad architectural sheen at 1/4 res)
#ifdef HARDCODED_SPECULAR
        {
            float brick_face = smoothstep(0.15, 0.62, luma);
            material.roughness = mix(0.64, 0.42, brick_face);
            material.f0 = vec3(0.038);
            material.porosity = 0.35;
            material.ssr_multiplier = 0.75;
        }
#endif
            break;

        case 149u:
            // Concrete, clay, resin_block (smooth troweled satin finish)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.46, 0.30, smoothstep(0.15, 0.85, luma));
            material.f0 = vec3(0.04);
            material.porosity = 0.20;
            material.ssr_multiplier = 0.85;
#endif
            break;

        case 150u:
            // Unglazed terracotta (warm matte fired clay, soft broad bounce)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.70, 0.52, smoothstep(0.20, 0.72, luma));
            material.f0 = vec3(0.035);
            material.porosity = 0.45;
            material.ssr_multiplier = 0.55;
#endif
            break;

        case 151u:
            // Metallic & gem ores, gilded blackstone, raw ore blocks, ancient
            // debris: shiny veins/flecks detected by saturation/value contrast
            // while host stone stays matte!
#ifdef HARDCODED_SPECULAR
        {
            // Host stone/deepslate/blackstone is low-saturation grey; ore veins
            // have higher chroma OR bright quartz/iron highlights.
            float ore_vein = clamp01(max(
                smoothstep(0.16, 0.42, hsl.y),
                smoothstep(0.62, 0.82, hsl.z) * (1.0 - smoothstep(0.0, 0.08, hsl.y) * 0.2)
            ));
            // Warm hues (iron/gold/copper/gilded) -> metallic; cool/bright
            // hues (diamond/emerald/lapis/redstone/quartz) -> gem dielectric.
            float warm_metal = clamp01(
                isolate_hue(hsl, 35.0, 35.0) + 0.65 * (1.0 - smoothstep(0.12, 0.30, hsl.y)) * smoothstep(0.55, 0.78, hsl.z)
            );
            float vein_metal = ore_vein * warm_metal;
            material.roughness = mix(0.82, 0.14, ore_vein);
            material.metalness = vein_metal;
            material.is_metal = vein_metal > 0.5;
            material.f0 = mix(
                mix(vec3(0.03), vec3(0.11), ore_vein),
                max(material.albedo, vec3(0.18)),
                vein_metal
            );
            material.porosity = mix(0.45, 0.0, ore_vein);
            material.ssr_multiplier = smoothstep(0.20, 0.55, ore_vein);
        }
#endif
            break;

        case 152u:
            // Raw stone, deepslate, cobble, basalt, blackstone, coal, bedrock,
            // netherrack (natural matte rock — 0 reflection rays unless wet!)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.86, 0.64, smoothstep(0.20, 0.68, hsl.z));
            material.f0 = vec3(0.032);
            material.porosity = 0.50;
#endif
            break;

        case 153u:
            // Snow & powder snow (subtle icy sparkle + soft SSS)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.62, 0.42, smoothstep(0.82, 0.98, hsl.z));
            material.f0 = vec3(0.025);
            material.porosity = 0.65;
            material.ssr_multiplier = 0.55;
#endif
#ifdef HARDCODED_SSS
            material.sss_amount = 0.25;
#endif
            break;

        case 154u:
            // Wet mud & wet sponge (damp organic sheen)
#ifdef HARDCODED_SPECULAR
            material.roughness = mix(0.42, 0.22, smoothstep(0.12, 0.45, hsl.z));
            material.f0 = vec3(0.038);
            material.porosity = 0.55;
            material.ssr_multiplier = 0.85;
#endif
            break;

        case 155u:
            // Porous soil, grass, moss, gravel, concrete powder, hay, dirt path
            material.roughness = 0.92;
            material.f0 = vec3(0.02);
            material.porosity = 0.82;
            break;

        case 156u:
            // Translucent viscous gels (honey_block, slime_block)
#ifdef HARDCODED_SPECULAR
            material.roughness = 0.16;
            material.f0 = vec3(0.04);
            material.porosity = 0.0;
            material.ssr_multiplier = 0.90;
#endif
#ifdef HARDCODED_SSS
            material.sss_amount = 0.65;
#endif
            break;

        default:
            break;
    }

    return material;
}

// Lightweight PBR summary for bufferObject.7 U1 face-cache capture in
// voxel_face_reinject.csh (keeps deferred_a at 32 VGPR / 16W / 0 spill).
void material_vanilla_pbr_summary(
    uint material_mask, vec3 albedo_srgb, out float out_rough, out bool out_metal
) {
    out_rough = 0.85;
    out_metal = false;
#ifdef HARDCODED_SPECULAR
    if (material_mask == 126u) {
        material_mask = 28u;
    } else if (material_mask == 124u) {
        material_mask = 11u;
    } else {
        material_mask = emitter_palette_id(material_mask);
    }

    if ((80u <= material_mask && material_mask <= 96u)
        || material_mask == 99u
        || (64u <= material_mask && material_mask < 80u)) {
        out_rough = 0.04;
        return;
    }

    switch (material_mask) {
        case 8u:   out_rough = 0.12; break; // Ice
        case 11u:  out_rough = 0.34; break; // Obsidian / crying obsidian
        case 12u:  out_rough = 0.12; out_metal = true; break; // Polished metals
        case 13u:  out_rough = 0.10; break; // Gems & crystals
        case 18u:  out_rough = 0.20; out_metal = true; break; // Forged metals
        case 27u:
        case 28u:
        case 61u: {
            // Clean copper vs oxidized teal verdigris (cheap RGB check, 0 trig)
            bool oxidized = (albedo_srgb.g > albedo_srgb.r * 1.05)
                && (albedo_srgb.b > albedo_srgb.r * 0.85);
            out_rough = oxidized ? 0.70 : 0.18;
            out_metal = !oxidized;
            break;
        }
        case 29u:
        case 30u:  out_rough = 0.62; break; // Wood
        case 32u:  out_rough = 0.18; break; // Sea lantern
        case 44u:  out_rough = 0.06; break; // Beacon
        case 46u:
        case 56u:
        case 57u:  out_rough = 0.35; break; // Sculk
        case 51u:
        case 52u:
        case 53u:  out_rough = 0.30; break; // Froglights
        case 54u:  out_rough = 0.32; break; // Enchanting table
        case 55u:  out_rough = 0.10; break; // Amethyst cluster
        case 144u: out_rough = 0.14; break; // Glazed terracotta
        case 145u: out_rough = 0.20; break; // Polished marble/quartz
        case 146u: out_rough = 0.24; break; // Polished stones
        case 147u: out_rough = 0.26; break; // Prismarine
        case 148u: out_rough = 0.56; break; // Cut stone bricks
        case 149u: out_rough = 0.40; break; // Concrete
        case 150u: out_rough = 0.64; break; // Terracotta
        case 153u: out_rough = 0.52; break; // Snow
        case 154u: out_rough = 0.32; break; // Wet mud
        case 156u: out_rough = 0.16; break; // Honey / slime gel
        default:   break;
    }
#endif
}

#endif // INCLUDE_MISC_MATERIAL
