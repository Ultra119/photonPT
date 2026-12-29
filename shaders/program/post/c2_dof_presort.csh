/*
--------------------------------------------------------------------------------

  Photon Shader — Physical 2-Layer Thin-Lens DoF (Pass A / composite2_a)

  Half-resolution presort & 16x16 tile max-CoC reduction:
    - Computes exact signed thin-lens CoC (including foreground hand & LoD depth)
    - Stores depth-consistent half-res (HDR rgb, signed CoC) in colortex13 BL
    - Reduces per-tile (max_near_coc, max_far_coc) into colortex6 for exact
      near-field foreground bleed dilation and zero-cost in-focus early-out.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(0.5, 0.5);

layout(rgba16f) writeonly uniform image2D colorimg13;
layout(rgba16)  writeonly uniform image2D colorimg6;

uniform sampler2D colortex0;
uniform sampler2D depthtex0;

uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/utility/space_conversion.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"

shared uint s_max_near_u;
shared uint s_max_far_u;

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) {
        s_max_near_u = 0u;
        s_max_far_u = 0u;
    }
    barrier();

    ivec2 full_res = textureSize(colortex0, 0);
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));
    ivec2 half_max, half_res;
    dof_quadrant_sizes(full_res, half_max, half_res);

    ivec2 hpos = ivec2(gl_GlobalInvocationID.xy);
    if (all(lessThan(hpos, half_res))) {
        ivec2 base = min(hpos * 2, act_res - 1);
        ivec2 p00 = base;
        ivec2 p10 = min(base + ivec2(1, 0), act_res - 1);
        ivec2 p01 = min(base + ivec2(0, 1), act_res - 1);
        ivec2 p11 = min(base + ivec2(1, 1), act_res - 1);

        vec2 inv_act = vec2(rcp(float(act_res.x)), rcp(float(act_res.y)));
        bool sky00, sky10, sky01, sky11;
        float z00 = dof_linear_depth_m(depthtex0, p00, (vec2(p00) + 0.5) * inv_act, sky00);
        float z10 = dof_linear_depth_m(depthtex0, p10, (vec2(p10) + 0.5) * inv_act, sky10);
        float z01 = dof_linear_depth_m(depthtex0, p01, (vec2(p01) + 0.5) * inv_act, sky01);
        float z11 = dof_linear_depth_m(depthtex0, p11, (vec2(p11) + 0.5) * inv_act, sky11);

        float coc00 = dof_signed_coc_uv(z00);
        float coc10 = dof_signed_coc_uv(z10);
        float coc01 = dof_signed_coc_uv(z01);
        float coc11 = dof_signed_coc_uv(z11);

        vec3 c00 = max0(texelFetch(colortex0, p00, 0).rgb);
        vec3 c10 = max0(texelFetch(colortex0, p10, 0).rgb);
        vec3 c01 = max0(texelFetch(colortex0, p01, 0).rgb);
        vec3 c11 = max0(texelFetch(colortex0, p11, 0).rgb);

        // Bilateral CoC-weighted 2x2 downsample: prevents sharp foreground colors
        // from bleeding into blurred background texels across depth edges.
        float c_min = min(min(coc00, coc10), min(coc01, coc11));
        float c_max = max(max(coc00, coc10), max(coc01, coc11));
        float coc_rep = (abs(c_min) > abs(c_max)) ? c_min : c_max;

        float w00 = rcp(0.002 + abs(coc00 - coc_rep));
        float w10 = rcp(0.002 + abs(coc10 - coc_rep));
        float w01 = rcp(0.002 + abs(coc01 - coc_rep));
        float w11 = rcp(0.002 + abs(coc11 - coc_rep));
        float wsum = w00 + w10 + w01 + w11;

        vec3 rgb = (w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11) / wsum;
        float coc_avg = (w00 * coc00 + w10 * coc10 + w01 * coc01 + w11 * coc11) / wsum;

        if (any(isnan(rgb)) || any(isinf(rgb))) {
            rgb = vec3(0.0);
        }

        imageStore(colorimg13, hpos, vec4(min(rgb, vec3(60000.0)), coc_avg));

        // Track tile max Near and Far CoC across the 2x2 full-res footprint
        float near_c = max0(-c_min);
        float far_c = max0(c_max);
        uint near_u = uint(round(clamp01(near_c / DOF_MAX_COC_UV) * 65535.0));
        uint far_u = uint(round(clamp01(far_c / DOF_MAX_COC_UV) * 65535.0));
        if (near_u > 0u) atomicMax(s_max_near_u, near_u);
        if (far_u > 0u)  atomicMax(s_max_far_u, far_u);
    }

    barrier();

    if (lid == 0u) {
        ivec2 tile_coord = ivec2(gl_WorkGroupID.xy);
        ivec2 tile_bounds = imageSize(colorimg6);
        if (all(lessThan(tile_coord, tile_bounds))) {
            float tile_near = float(s_max_near_u) / 65535.0;
            float tile_far = float(s_max_far_u) / 65535.0;
            imageStore(colorimg6, tile_coord, vec4(tile_near, tile_far, 0.0, 1.0));
        }
    }
}
