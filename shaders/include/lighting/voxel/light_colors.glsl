#if !defined INCLUDE_LIGHTING_VOXEL_LIGHT_COLORS
#define INCLUDE_LIGHTING_VOXEL_LIGHT_COLORS

// Branchless / switch lookup helpers replace file-scope `const` arrays so
// SPIR-V (Iris Vulkan / shaderc -> RADV) never clones large `OpVariable Function`
// arrays onto per-thread scratch memory or bloats VGPRs at inlined call sites.

// Peak-normalized Rec.709 emitter chromaticity for palette index 0..47 (block IDs 32..79).
// Packed as r8 | (g8 << 8) | (b8 << 16) in hundredths (0..130); default = neutral white.
vec3 voxel_light_color_norm(uint idx) {
    uint p = 0x646464u;
    switch (idx) {
        case 3u:  p = 0x1B3764u; break; // Strong golden light
        case 4u:
        case 5u:
        case 10u:
        case 18u:
        case 29u: p = 0x1E3964u; break; // Medium/weak golden light, candle, copper bulb
        case 6u:  p = 0x081464u; break; // Redstone torch / lit redstone ore
        case 7u:  p = 0x0A2664u; break; // Lava
        case 8u:
        case 38u: p = 0x0A2D64u; break; // Medium orange light / modded orange
        case 9u:  p = 0x0F3F64u; break; // Brewing stand
        case 11u:
        case 12u: p = 0x64492Du; break; // Soul lights / beacon
        case 13u:
        case 14u:
        case 25u: p = 0x53644Bu; break; // Sculk / end portal frame
        case 15u:
        case 22u:
        case 30u: p = 0x640A3Cu; break; // Pink glow / enchanting table / nether portal
        case 16u: p = 0x32644Bu; break; // Sea pickle
        case 17u:
        case 27u: p = 0x193264u; break; // Nether plants / open eyeblossom
        case 19u: p = 0x1E4164u; break; // Ochre froglight
        case 20u: p = 0x2C6456u; break; // Verdant froglight
        case 21u:
        case 23u:
        case 24u: p = 0x642C4Bu; break; // Pearlescent froglight / amethyst / calibrated sculk
        case 28u: p = 0x648255u; break; // Copper torch and lanterns (0.85, 1.30, 1.00)
        // Modded light sources (block IDs 64-79; 32..34 normalize to white)
        case 35u: p = 0x161414u; break; // Black
        case 36u: p = 0x142337u; break; // Brown
        case 37u: p = 0x0A0A64u; break; // Red
        case 39u: p = 0x145F64u; break; // Yellow
        case 40u: p = 0x146437u; break; // Lime
        case 41u: p = 0x14640Fu; break; // Green
        case 42u: p = 0x645F0Fu; break; // Cyan
        case 43u: p = 0x644B2Du; break; // Light Blue
        case 44u: p = 0x641E0Fu; break; // Blue
        case 45u: p = 0x640F37u; break; // Purple
        case 46u: p = 0x5A1464u; break; // Magenta
        case 47u: p = 0x553764u; break; // Pink
        default:  break;
    }
    vec3 c = vec3(float(p & 255u), float((p >> 8u) & 255u), float((p >> 16u) & 255u));
    return c * rcp(max(c.r, max(c.g, c.b)));
}

// Stained glass tint (Rec.709) for index 0..15 (block IDs 81..96).
// Each RGB channel is an exact tenth (0..10), packed 2 entries per uint (4 bits/channel).
// Calibrated to vanilla dye chromaticities so multi-layer subtractive stacks
// (e.g. yellow+blue->green, yellow+cyan->green, cyan+magenta->blue, red+green->dark)
// behave physically under exact linear Rec.709 Beer-Lambert multiplication.
vec3 voxel_tint_color(uint idx) {
    uint pair = idx >> 1u;
    uint w0 = (pair < 2u)
        ? ((pair == 0u) ? 0x015A011Au : 0x013601AAu)
        : ((pair == 2u) ? 0x01A501A1u : 0x0A730A21u);
    uint w1 = (pair < 6u)
        ? ((pair == 4u) ? 0x0A170AA1u : 0x074A0A1Au)
        : ((pair == 6u) ? 0x09990111u : 0x07770333u);
    uint w = (pair < 4u) ? w0 : w1;
    uint p = w >> ((idx & 1u) * 16u);
    return vec3(float(p & 15u), float((p >> 4u) & 15u), float((p >> 8u) & 15u)) * 0.1;
}

// Vanilla block light level (0..15) for palette index 0..47 (block IDs 32..79).
// Indices 0..31 packed as 4-bit nibbles across 4 uints; 32..47 (modded) are all 15.0.
float voxel_light_level(uint idx) {
    if (idx >= 32u) return 15.0;
    uint w = (idx < 16u)
        ? ((idx < 8u) ? 0xF1EEF1EFu : 0xA11FAF1Fu)
        : ((idx < 24u) ? 0x51FFFE46u : 0x0BFE3011u);
    return float((w >> ((idx & 7u) * 4u)) & 15u);
}

const float voxel_emission_anchor = 16.0;

// Vanilla lightmap response g(f) = f / (4 - 3f) (LightTexture curve):
// L15 -> 1.000, L14 -> 0.767, L11 -> 0.407, L10 -> 0.333, L6 -> 0.143,
// L5 -> 0.111, L3 -> 0.059, L1 -> 0.0175.
float voxel_light_response(float level) {
    float f = clamp(level, 0.0, 15.0) * (1.0 / 15.0);
    return f / max(4.0 - 3.0 * f, 1e-4);
}

#endif // INCLUDE_LIGHTING_VOXEL_LIGHT_COLORS
