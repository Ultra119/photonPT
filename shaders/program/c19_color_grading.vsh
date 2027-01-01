/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/c19_color_grading:
  Apply bloom, color grading and tone mapping then convert to rec. 709

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

out vec2 uv;

#if GRADE_WHITE_BALANCE != 6500 || defined WORLD_OVERWORLD
flat out mat3 white_balance_matrix;
#endif

#if defined WORLD_OVERWORLD
uniform sampler2D colortex4;
#ifdef CLOUD_SHADOWS
uniform sampler2D colortex8;
#endif
uniform vec3 light_dir;
uniform float eyeAltitude;
uniform float biome_cave;
uniform int isEyeInWater;
#endif

#include "/include/post_processing/aces/utility.glsl"
#include "/include/sky/projection.glsl"
#include "/include/utility/color.glsl"

void main() {
    uv = gl_MultiTexCoord0.xy;

#if GRADE_WHITE_BALANCE != 6500 || defined WORLD_OVERWORLD
    vec3 dst_xyz = vec3(1.0) * rec2020_to_xyz;
    mat3 wb = mat3(1.0);

#if GRADE_WHITE_BALANCE != 6500
    vec3 src_xyz = blackbody(float(GRADE_WHITE_BALANCE)) * rec2020_to_xyz;
    vec3 bb6500_xyz = blackbody(6500.0) * rec2020_to_xyz;
    wb = get_chromatic_adaptation_matrix(src_xyz, bb6500_xyz);
#endif

#if defined WORLD_OVERWORLD
    // Avoid shifting white balance from outdoor sun/clouds while underground or underwater.
    float adapt_strength = clamp01(GRADE_ADAPTIVE_WB)
        * (1.0 - clamp01(biome_cave))
        * float(isEyeInWater == 0);
    if (adapt_strength > 1e-4) {
        vec3 sun_lum = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
        vec3 sky_lum = texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb;
        sun_lum = (any(isnan(sun_lum)) || any(isinf(sun_lum))) ? vec3(0.0) : max0(sun_lum);
        sky_lum = (any(isnan(sky_lum)) || any(isinf(sky_lum))) ? vec3(0.0) : max0(sky_lum);

        float cloud_vis = 1.0;
#ifdef CLOUD_SHADOWS
        // Smooth 5-tap regional cloud visibility around the camera so passing
        // cloud edges do not pop the global white balance.
        float cs = (
            textureLod(colortex8, vec2(0.50, 0.50), 0.0).x
            + textureLod(colortex8, vec2(0.40, 0.50), 0.0).x
            + textureLod(colortex8, vec2(0.60, 0.50), 0.0).x
            + textureLod(colortex8, vec2(0.50, 0.40), 0.0).x
            + textureLod(colortex8, vec2(0.50, 0.60), 0.0).x
        ) * 0.2;
        float fade = smoothstep(0.001, 0.015, light_dir.y);
        cloud_vis = 1.0 - (1.0 - clamp01(cs)) * fade * CLOUD_SHADOWS_INTENSITY;
#endif

        vec3 illuminant = sun_lum * (max0(light_dir.y) * cloud_vis) + sky_lum * pi;
        if (dot(illuminant, luminance_weights_rec2020) > 1e-5) {
            vec2 d65_xy = XYZ_to_xy_y(dst_xyz).xy;
            vec2 illum_xy = XYZ_to_xy_y(illuminant * rec2020_to_xyz).xy;
            // Clamp illuminant chromaticity to a safe ~4800K-7500K corridor so
            // artistic sunset warmth and blue-hour depth are preserved without
            // green/magenta drift.
            vec2 clamped_xy = clamp(illum_xy, vec2(0.299, 0.309), vec2(0.352, 0.357));
            vec2 adapt_xy = mix(d65_xy, clamped_xy, adapt_strength);
            vec3 adapt_src_xyz = xy_y_to_XYZ(vec3(adapt_xy, 1.0));
            wb = get_chromatic_adaptation_matrix(adapt_src_xyz, dst_xyz) * wb;
        }
    }
#endif

    // Pre-bake Rec.2020 -> XYZ -> Bradford WB -> Rec.2020 once per frame.
    white_balance_matrix = (rec2020_to_xyz * wb) * xyz_to_rec2020;
#endif

    gl_Position = vec4(gl_Vertex.xy * 2.0 - 1.0, 0.0, 1.0);
}
