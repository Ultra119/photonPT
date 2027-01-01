#define PROGRAM_VOXY

#include "/include/global.glsl"

#define NO_SHADOW_MAP
#define FROXEL_NO_SSBO

#ifdef HANDHELD_LIGHTING
#undef HANDHELD_LIGHTING
#endif

#ifdef SHADOW_SSRT
#undef SHADOW_SSRT
#endif

vec3 ambient_color = vec3(0.0);
vec3 light_color = vec3(0.0);

#include "/include/fog/simple_fog.glsl"
#include "/include/lighting/diffuse_lighting.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/misc/material_masks.glsl"
#include "/include/surface/material.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/space_conversion.glsl"

#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif

layout(location = 0) out vec4 fragment_color; // colortex13 (premultiplied blend)
layout(location = 1) out vec4 gbuffer_data;   // colortex2  (front translucent data, unblended)

void voxy_emitFragment(VoxyFragmentParameters parameters) {
    // Discard where vanilla opaque geometry is already present so Voxy
    // translucents never overwrite vanilla geometry in colortex13/colortex2.
    if (texelFetch(depthtex1, ivec2(gl_FragCoord.xy), 0).x < 1.0) {
        discard;
        return;
    }

    // Voxy face order: 0=-Y, 1=+Y, 2=-Z, 3=+Z, 4=-X, 5=+X
    uint axis = parameters.face >> 1u;
    float face_sign = float(parameters.face & 1u) * 2.0 - 1.0;
    vec3 normal = vec3(
        float(axis == 2u),
        float(axis == 0u),
        float(axis == 1u)
    ) * face_sign;

    // Decode low 8-bit material class from block.properties decoupled
    // shape+material ID (10000 + (shape_code << 8) + mat).
    uint material_mask = (parameters.customId >= 10000u && parameters.customId < 0x80000000u)
        ? ((parameters.customId - 10000u) & 0xFFu)
        : 0u;

    // Voxy's getLightmapUv() outputs MC lightmap UV in [1/32, 31/32];
    // remap to [0, 1] to match gbuffers_all_translucent.
    vec2 light_levels = clamp01((parameters.lightMap - (1.0 / 32.0)) * (32.0 / 30.0));

    // Fast path for distant water: deferred4 forwards colortex2 -> colortex1
    // and composite1 shades distant water with full waves, Fresnel, absorption,
    // reflections, and fog via draw_distant_water().
    if (material_mask == MATERIAL_WATER) {
        vec3 water_tint = clamp01(parameters.tinting.rgb);
        gbuffer_data.x = pack_unorm_2x8(water_tint.rg);
        // Non-zero high byte in .y explicitly marks Voxy water for composite1.
        gbuffer_data.y = pack_unorm_2x8(water_tint.b, 1.0 / 255.0);
        gbuffer_data.z = pack_unorm_2x8(encode_unit_vector(normal));
        gbuffer_data.w = pack_unorm_2x8(light_levels);
        fragment_color = vec4(0.0);
        return;
    }

    // Non-water Voxy translucents (stained glass, ice, slime, honey, portals):
    // store normal & light levels in colortex2 with water marker (.y) unset.
    // Note: octahedral-encoded cube normals are strictly non-zero in .z, so
    // deferred4 cleanly identifies Voxy translucent pixels from colortex2 alone.
    gbuffer_data = vec4(
        0.0,
        0.0,
        pack_unorm_2x8(encode_unit_vector(normal)),
        pack_unorm_2x8(light_levels)
    );

    vec4 base_color = clamp01(parameters.sampledColour * parameters.tinting);
    float alpha = base_color.a;
    if (alpha < eps) {
        fragment_color = vec4(0.0);
        return;
    }

    vec2 coord = gl_FragCoord.xy * view_pixel_size * rcp(taau_render_scale);
    vec3 pos_screen = vec3(coord, gl_FragCoord.z);
    vec3 pos_view = screen_to_view_space(vxProjInv, pos_screen, true);
    vec3 pos_scene = view_to_scene_space(pos_view);
    vec3 dir_world = normalize_safe(pos_scene - gbufferModelViewInverse[3].xyz);

    vec2 unused_lm = light_levels;
    Material material = material_from(
        base_color.rgb,
        material_mask,
        pos_scene + cameraPosition,
        normal,
        unused_lm
    );

    if (max_of(material.albedo * alpha) < eps
        && max_of(material.emission * alpha) < eps) {
        fragment_color = vec4(0.0);
        return;
    }

    light_color = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
#if defined WORLD_OVERWORLD
    ambient_color = texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * pi;
#else
    ambient_color = texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb;
#endif

    float NoL = dot(normal, light_dir);
    float NoV = clamp01(dot(normal, -dir_world));
    float LoV = dot(light_dir, -dir_world);
    float halfway_norm = inversesqrt(max(2.0 * LoV + 2.0, 1e-6));
    float NoH = (NoL + NoV) * halfway_norm;

    vec3 shadows = vec3(pow8(light_levels.y));
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
    float cloud_shadows = (light_dir.y > 0.001)
        ? get_cloud_shadows(colortex8, pos_scene)
        : 1.0;
#endif

    vec3 shaded = get_diffuse_lighting(
        material,
        pos_scene,
        normal,
        normal,
        normal,
        shadows,
        light_levels,
        1.0, // AO
        0.0, // sss_depth
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
        cloud_shadows,
#endif
        0.0, // shadow_distance_fade
        NoL,
        NoV,
        NoH,
        LoV
    );

    // Apply common fog and premultiply for ONE / ONE_MINUS_SRC_ALPHA blending
    vec4 fog = common_fog(length(pos_scene), false);
    fragment_color.rgb = (shaded * fog.a + fog.rgb) * alpha;
    fragment_color.a = alpha;
}
