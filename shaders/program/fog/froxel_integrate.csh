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
uniform sampler2D depthtex1;

uniform float far;
uniform int isEyeInWater;
uniform int frameCounter;

#define FROXEL_FOG_SSBO_RW
#include "/include/fog/froxel_fog.glsl"

float froxel_column_max_surface_z(ivec2 xy) {
    vec2 uv = (vec2(xy) + 0.5) / FROXEL_DIM_F.xy;
    vec2 duv = 0.35 / FROXEL_DIM_F.xy;
    vec2 sc = vec2(taau_render_scale);
    float d0 = textureLod(depthtex1, clamp01(uv + vec2(-duv.x, -duv.y)) * sc, 0.0).r;
    float d1 = textureLod(depthtex1, clamp01(uv + vec2( duv.x, -duv.y)) * sc, 0.0).r;
    float d2 = textureLod(depthtex1, clamp01(uv + vec2(-duv.x,  duv.y)) * sc, 0.0).r;
    float d3 = textureLod(depthtex1, clamp01(uv + vec2( duv.x,  duv.y)) * sc, 0.0).r;
    float raw_d = max(max(d0, d1), max(d2, d3));
    if (raw_d >= 0.99999) {
        return 1e6;
    }
    float ndc_z = raw_d * 2.0 - 1.0;
    vec2 zw = ndc_z * gbufferProjectionInverse[2].zw + gbufferProjectionInverse[3].zw;
    return max0(-zw.x / zw.y);
}

void froxel_accum_xy_nb(
    uint curr_bank,
    ivec2 nxy,
    int z,
    float sn,
    float z_prev,
    bool near_surface,
    float surf_c,
    float edge_tol,
    float w,
    inout vec3 sum,
    inout float w_sum
) {
    if (nxy.x >= 0 && nxy.x < FROXEL_X && nxy.y >= 0 && nxy.y < FROXEL_Y) {
        bool nb_hidden = (z_prev > sn + 0.15);
        bool cross_edge = near_surface && (abs(sn - surf_c) > edge_tol);
        if (!nb_hidden && !cross_edge) {
            sum += froxel_load_local_scatter(curr_bank, ivec3(nxy, z)) * w;
            w_sum += w;
        }
    }
}

// Depth-aware 3x3 Gaussian XY bilateral filter on local_scatter at slice z.
// Uses isotropic weights (0 extra depthtex1 fetches for diagonals via
// axial min-depth bounds) and zero SPIR-V Function arrays.
vec3 froxel_filtered_local_scatter(
    uint curr_bank,
    ivec2 xy,
    int z,
    float z_prev,
    float z_next,
    float surf_c,
    float surf_l,
    float surf_r,
    float surf_d,
    float surf_u,
    out vec3 out_ext
) {
    vec3 sc_c;
    froxel_load_local(curr_bank, ivec3(xy, z), sc_c, out_ext);

    // Keep far-behind-surface slices untouched
    if (z_prev > surf_c + 0.15) {
        return sc_c;
    }

    vec3 sum = sc_c * 2.0;
    float w_sum = 2.0;
    bool near_surface = (z_next > surf_c - 0.5);
    float edge_tol = max(1.5, 0.08 * surf_c);

    froxel_accum_xy_nb(curr_bank, xy + ivec2(-1,  0), z, surf_l, z_prev, near_surface, surf_c, edge_tol, 1.5, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2( 1,  0), z, surf_r, z_prev, near_surface, surf_c, edge_tol, 1.5, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2( 0, -1), z, surf_d, z_prev, near_surface, surf_c, edge_tol, 1.5, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2( 0,  1), z, surf_u, z_prev, near_surface, surf_c, edge_tol, 1.5, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2(-1, -1), z, min(surf_l, surf_d), z_prev, near_surface, surf_c, edge_tol, 1.0, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2( 1, -1), z, min(surf_r, surf_d), z_prev, near_surface, surf_c, edge_tol, 1.0, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2(-1,  1), z, min(surf_l, surf_u), z_prev, near_surface, surf_c, edge_tol, 1.0, sum, w_sum);
    froxel_accum_xy_nb(curr_bank, xy + ivec2( 1,  1), z, min(surf_r, surf_u), z_prev, near_surface, surf_c, edge_tol, 1.0, sum, w_sum);

    return sum * rcp(w_sum);
}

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

    // Fetch column + 4-neighbor opaque surface depths once per column (outside Z loop)
    float surf_c = froxel_column_max_surface_z(xy);
    float surf_l = froxel_column_max_surface_z(max(xy + ivec2(-1, 0), ivec2(0)));
    float surf_r = froxel_column_max_surface_z(min(xy + ivec2(1, 0), ivec2(FROXEL_X - 1, FROXEL_Y - 1)));
    float surf_d = froxel_column_max_surface_z(max(xy + ivec2(0, -1), ivec2(0)));
    float surf_u = froxel_column_max_surface_z(min(xy + ivec2(0, 1), ivec2(FROXEL_X - 1, FROXEL_Y - 1)));

    uint curr_bank = froxel_hist_bank_offset(frameCounter & 1);
    float inv_z_count = 1.0 / float(FROXEL_Z);

    vec3 acc_scatter = vec3(0.0);
    vec3 acc_trans = vec3(1.0);
    float z_prev = 0.0;
    vec3 prev_scat = vec3(0.0);
    bool have_prev = false;

    for (int z = 0; z < FROXEL_Z; ++z) {
        float z_next = froxel_u_to_z(float(z + 1) * inv_z_count, z_scale);
        float ds = (z_next - z_prev) * inv_neg_vz;

        vec3 local_ext;
        vec3 local_scatter = froxel_filtered_local_scatter(
            curr_bank, xy, z, z_prev, z_next,
            surf_c, surf_l, surf_r, surf_d, surf_u,
            local_ext
        );

        // Symmetric 3-tap Z smoothing in open air (eliminates Z-slice speckle
        // both up close and on thick distant slices without crossing surfaces).
        vec3 integ_scatter = local_scatter;
        if (z_next < surf_c - 0.5) {
            float z_w = 0.60;
            vec3 z_acc = local_scatter * 0.60;
            if (have_prev) {
                z_acc += prev_scat * 0.20;
                z_w += 0.20;
            }
            if (z + 1 < FROXEL_Z) {
                float z_after = froxel_u_to_z(float(z + 2) * inv_z_count, z_scale);
                if (z_after < surf_c - 0.5) {
                    vec3 next_sc = froxel_load_local_scatter(curr_bank, ivec3(xy, z + 1));
                    z_acc += next_sc * 0.20;
                    z_w += 0.20;
                }
            }
            integ_scatter = z_acc * rcp(z_w);
        }
        prev_scat = local_scatter;
        have_prev = (z_next < surf_c - 0.5);
        z_prev = z_next;

        vec3 opt_depth = local_ext * ds;
        vec3 step_trans = exp(-opt_depth);
        vec3 slab_factor = (1.0 - step_trans) / max(opt_depth, vec3(eps));

        acc_scatter += acc_trans * (integ_scatter * ds * slab_factor);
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
