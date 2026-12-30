/*
--------------------------------------------------------------------------------

  Photon PT

  program/shadow_entities_capture.gsh:
  Capture exact animated entity & block-entity triangles into bufferObject.13
  with 16-micro-triangle (4x4) cutout alpha mask and linear Rec.2020 albedo
  (ready for both full-res blocklight shadows and Phase 2 PT reflections).
  Passes through vertices unchanged to shadow.fsh in Overworld/End and discards
  rasterization in Nether.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

in vec2 v_uv[];
flat in uint v_material_mask[];
flat in vec3 v_tint[];
in vec3 v_scene_pos[];
flat in uint v_ent_flags[];

out vec2 uv;
flat out uint material_mask;
flat out vec3 tint;

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI && defined BLOCKLIGHT_ENTITY_SHADOWS
#define PT_CAPTURE_ACTIVE
#endif

#ifdef PT_CAPTURE_ACTIVE
uniform sampler2D tex;
uniform vec3 cameraPosition;
uniform int frameCounter;

#include "/include/utility/color.glsl"
#include "/include/lighting/rt/entity_grid.glsl"

void capture_entity_triangle() {
    uint eflags = v_ent_flags[0];
    if ((eflags & 1u) != 0u) {
        return;
    }

    vec3 p0 = voxel_to_entity_space(scene_to_voxel_space(v_scene_pos[0]));
    vec3 p1 = voxel_to_entity_space(scene_to_voxel_space(v_scene_pos[1]));
    vec3 p2 = voxel_to_entity_space(scene_to_voxel_space(v_scene_pos[2]));

    vec3 bmin = min(p0, min(p1, p2));
    vec3 bmax = max(p0, max(p1, p2));
    if (any(greaterThanEqual(bmin, ENT_GRID_DIM_F)) || any(lessThanEqual(bmax, vec3(0.0)))) {
        return;
    }

    vec3 e1 = p1 - p0;
    vec3 e2 = p2 - p0;
    vec3 cr = cross(e1, e2);
    float area2_sq = dot(cr, cr);
    if (!(area2_sq > 1e-9) || area2_sq > 256.0) {
        return;
    }

    // Sample the 16 exact congruent micro-triangle centroids while the entity's
    // texture `tex` is bound: rejects blank 2nd-skin-layer boxes, gives pixel-
    // accurate cutout silhouettes (swords, skeletons, armor, banners), and
    // captures average linear Rec.2020 albedo for translucent tint & Phase 2 PT Reflections.
    vec2 uv0 = v_uv[0];
    vec2 duv1 = v_uv[1] - uv0;
    vec2 duv2 = v_uv[2] - uv0;
    vec3 vtint = v_tint[0];

    uint mask16 = 0u;
    vec3 alb_sum = vec3(0.0);
    float alpha_sum = 0.0;
    float alpha_min = 1.0;
    float hit_cnt = 0.0;

    for (uint bi = 0u; bi < 16u; ++bi) {
        uint ix = bi & 3u;
        uint iy = bi >> 2u;
        vec2 bary;
        if (ix + iy <= 3u) {
            bary = (vec2(float(ix), float(iy)) + vec2(1.0 / 3.0)) * 0.25;
        } else {
            bary = (vec2(float(3u - ix), float(3u - iy)) + vec2(2.0 / 3.0)) * 0.25;
        }
        vec2 suv = uv0 + duv1 * bary.x + duv2 * bary.y;
        vec4 s = textureLod(tex, suv, 0.0);
        if (s.a >= 0.12) {
            mask16 |= (1u << bi);
            alb_sum += s.rgb;
            alpha_sum += s.a;
            alpha_min = min(alpha_min, s.a);
            hit_cnt += 1.0;
        }
    }

    if (mask16 == 0u) {
        return;
    }

    float inv_cnt = rcp(max(hit_cnt, 1.0));
    vec3 avg_srgb = clamp01((alb_sum * inv_cnt) * vtint);
    vec3 avg_lin = clamp01(srgb_eotf_inv(avg_srgb) * rec709_to_rec2020);
    float avg_alpha = clamp01(alpha_sum * inv_cnt);

    bool is_slime_or_semi = ((eflags & 2u) != 0u) || (avg_alpha < 0.88 && alpha_min < 0.85);
    uint flags = (is_slime_or_semi ? ENT_FLAG_TRANSLUCENT : 0u)
        | (((eflags & 4u) != 0u) ? ENT_FLAG_BLOCK_ENTITY : 0u);
    uint alpha_u8 = uint(clamp(round(avg_alpha * 255.0), 0.0, 255.0));
    uint meta0 = (mask16 & 0xFFFFu) | (alpha_u8 << 16u) | (flags << 24u);
    uint albedo_u32 = packUnorm4x8(vec4(avg_lin, 0.0));
    uint meta1 = eflags >> 16u;

    uint parity = uint(frameCounter & 1);
    uint idx = atomicAdd(ent_hdr[parity], 1u);
    if (idx >= ENT_MAX_TRIS) {
        return;
    }

    uint tb = idx * 3u;
    ent_tris[tb + 0u] = uvec4(floatBitsToUint(p0), meta0);
    ent_tris[tb + 1u] = uvec4(floatBitsToUint(e1), albedo_u32);
    ent_tris[tb + 2u] = uvec4(floatBitsToUint(e2), meta1);
}
#endif

void main() {
#ifdef PT_CAPTURE_ACTIVE
    capture_entity_triangle();
#endif

#if defined WORLD_NETHER
    EndPrimitive();
    return;
#else
    for (int i = 0; i < 3; ++i) {
        uv = v_uv[i];
        material_mask = v_material_mask[i];
        tint = v_tint[i];
        gl_Position = gl_in[i].gl_Position;
        EmitVertex();
    }
    EndPrimitive();
#endif
}
