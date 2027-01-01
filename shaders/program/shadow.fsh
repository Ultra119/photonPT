/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/shadow:
  Render shadow map

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec4 shadowcolor0_out;

/* RENDERTARGETS: 0 */

#if defined PROGRAM_SHADOW_SOLID && !defined COLORWHEEL
// Solid terrain is strictly opaque (no alpha cutout, no water/stained glass).
// Enabling Early-Z without texture fetch or discard lets the GPU reject
// occluded fragments at hardware Hi-Z rate while keeping shadowcolor0 zeroed.
layout(early_fragment_tests) in;

void main() {
    shadowcolor0_out = vec4(0.0);
}
#else

in vec2 uv;

flat in uint material_mask;
flat in vec3 tint;

// ------------
//   Uniforms
// ------------

uniform sampler2D tex;

#include "/include/utility/color.glsl"

vec3 biome_water_coeff(vec3 biome_water_color) {
    const float density_scale = 0.15;
    const float biome_color_contribution = 0.33;

    const vec3 base_absorption_coeff
        = vec3(WATER_ABSORPTION_R, WATER_ABSORPTION_G, WATER_ABSORPTION_B)
        * rec709_to_working_color;
    const vec3 forest_absorption_coeff
        = -density_scale * log(vec3(0.1245, 0.1797, 0.7108));

#ifdef BIOME_WATER_COLOR
    vec3 biome_absorption_coeff = -density_scale * log(biome_water_color + eps)
        - forest_absorption_coeff;

    vec3 coeff = max0(
        base_absorption_coeff
        + biome_absorption_coeff * biome_color_contribution
    );
#else
    vec3 coeff = base_absorption_coeff;
#endif

    float mean_abs = dot(coeff, vec3(0.32, 0.42, 0.26));
    return mix(vec3(mean_abs), coeff, 0.42);
}

void main() {
#ifndef COLORWHEEL
    if (material_mask == 1) { // Water
#if defined PROGRAM_SHADOW_WATER || defined PROGRAM_SHADOW_FALLBACK
        // Encode biome water absorption in shadowcolor0.rgb with alpha = 1 as water flag.
        vec3 biome_water_color = srgb_eotf_inv(tint) * rec709_to_working_color;
        vec3 absorption_coeff = biome_water_coeff(biome_water_color);

        shadowcolor0_out = vec4(clamp01(absorption_coeff * 0.5), 1.0);
#endif
    } else {
        vec4 base_color = textureLod(tex, uv, 0);
        if (base_color.a < 0.1) {
            discard;
        }

        vec3 out_color;
        if (material_mask >= 81u && material_mask <= 96u) {
            // Stained glass: rich colored transmittance
            vec3 glass_color = base_color.rgb * tint;
            out_color = 0.25 * srgb_eotf_inv(glass_color) * rec709_to_rec2020;
        } else if (material_mask == 80u) {
            // Clear glass: 100% white transmittance
            out_color = 0.25 * vec3(1.0);
        } else if (material_mask == 99u) {
            // Tinted glass blocks direct sunlight in shadowcolor0 (0.002 * 4 = 0.8% floor)
            out_color = vec3(0.002);
        } else {
            out_color = mix(vec3(1.0), base_color.rgb * tint, base_color.a);
            out_color = 0.25 * srgb_eotf_inv(out_color) * rec709_to_rec2020;
            out_color *= step(base_color.a, 1.0 - rcp(255.0));
        }

        shadowcolor0_out = vec4(out_color, 0.0);
    }
#else
    vec4 base_color = textureLod(tex, uv, 0);
    vec2 lmcoord;
    float ao;
    vec4 overlayColor;

    clrwl_computeFragment(base_color, base_color, lmcoord, ao, overlayColor);
    base_color.rgb = mix(base_color.rgb, overlayColor.rgb, overlayColor.a);

    if (base_color.a < 0.1) {
        discard;
    }

    vec3 outColor = mix(vec3(1.0), base_color.rgb, base_color.a);
    outColor = 0.25 * srgb_eotf_inv(outColor) * rec709_to_rec2020;
    outColor *= step(base_color.a, 1.0 - rcp(255.0));

    shadowcolor0_out = vec4(outColor, 0.0);
#endif
}
#endif
