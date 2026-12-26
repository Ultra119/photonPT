/*
--------------------------------------------------------------------------------

  Photon Shader — 3D Froxel Volumetric Fog (Pass B: Front-to-Back Z-Integrate)

  Marches each (x, y) froxel column from z = 0 .. FROXEL_Z - 1 in Wave32 (8x4),
  performing exact analytical slab integration of (scatter_per_m, ext_per_m)
  into Bank 2 (integrated RGB scattering + RGB transmittance), and publishes
  the frame metadata header for next frame's reprojection and SSR.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;

#ifndef FROXEL_QUALITY
#define FROXEL_QUALITY 2
#endif

#if FROXEL_QUALITY == 0
const ivec3 workGroups = ivec3(12, 14, 1);
#elif FROXEL_QUALITY == 1
const ivec3 workGroups = ivec3(16, 18, 1);
#elif FROXEL_QUALITY == 3
const ivec3 workGroups = ivec3(30, 34, 1);
#else
const ivec3 workGroups = ivec3(20, 23, 1);
#endif

uniform mat4 gbufferProjectionInverse;

uniform float far;
uniform int isEyeInWater;
uniform int frameCounter;

#define FROXEL_FOG_SSBO_RW
#include "/include/fog/froxel_fog.glsl"

void main() {
    ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(xy, ivec2(FROXEL_X, FROXEL_Y)))) {
        return;
    }

    float z_far = froxel_current_max_dist(far, isEyeInWater);
    float z_scale = froxel_z_scale(z_far);

    // Compute exact ray-length factor ds / dz = 1 / (-view_dir.z) for this (x, y) column
    vec2 uv = (vec2(xy) + 0.5) / FROXEL_DIM_F.xy;
    vec4 view_ray_h = gbufferProjectionInverse * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 view_dir = normalize(view_ray_h.xyz / max(abs(view_ray_h.w), 1e-6));
    float inv_neg_vz = rcp(max(-view_dir.z, 1e-4));

    uint curr_bank = froxel_hist_bank_offset(frameCounter & 1);
    float inv_z_count = 1.0 / float(FROXEL_Z);

    vec3 acc_scatter = vec3(0.0);
    vec3 acc_trans = vec3(1.0);
    float z_prev = 0.0;

    for (int z = 0; z < FROXEL_Z; ++z) {
        float z_next = froxel_u_to_z(float(z + 1) * inv_z_count, z_scale);
        float ds = (z_next - z_prev) * inv_neg_vz;
        z_prev = z_next;

        vec3 local_scatter, local_ext;
        froxel_load_local(curr_bank, ivec3(xy, z), local_scatter, local_ext);

        vec3 opt_depth = local_ext * ds;
        vec3 step_trans = exp(-opt_depth);
        vec3 slab_factor = (1.0 - step_trans) / max(opt_depth, vec3(eps));

        acc_scatter += acc_trans * (local_scatter * ds * slab_factor);
        acc_trans *= step_trans;

        froxel_store_integrated(ivec3(xy, z), acc_scatter, acc_trans);
    }

    // Publish frame metadata header once per dispatch (safe: inject already finished)
    if (xy.x == 0 && xy.y == 0) {
        froxel_hdr[0] = uint(frameCounter);
        froxel_hdr[1] = uint(isEyeInWater);
        froxel_hdr[2] = floatBitsToUint(z_far);
        froxel_hdr[3] = FROXEL_DIM_TAG;
        froxel_hdr[4] = floatBitsToUint(taau_render_scale);
        froxel_hdr[5] = uint(FROXEL_QUALITY);
    }
}
