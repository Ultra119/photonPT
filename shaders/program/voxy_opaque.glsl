#define PROGRAM_VOXY

#include "/include/global.glsl"
#include "/include/utility/encoding.glsl"

layout(location = 0) out vec4 gbuffer_data_0;

void voxy_emitFragment(VoxyFragmentParameters parameters) {
    vec3 base_color = clamp01(parameters.sampledColour.rgb * parameters.tinting.rgb);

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
    // remap to [0, 1] to match gbuffers_all_solid.
    vec2 light_levels = clamp01((parameters.lightMap - (1.0 / 32.0)) * (32.0 / 30.0));

    // Pack into G-buffer 0 (colortex1), matching gbuffers_all_solid.fsh
    gbuffer_data_0.x = pack_unorm_2x8(base_color.rg);
    gbuffer_data_0.y = pack_unorm_2x8(
        base_color.b,
        clamp01(float(material_mask) * rcp(255.0))
    );
    gbuffer_data_0.z = pack_unorm_2x8(encode_unit_vector(normal));
    gbuffer_data_0.w = pack_unorm_2x8(light_levels);
}
