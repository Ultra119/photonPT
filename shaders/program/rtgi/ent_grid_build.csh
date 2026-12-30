// 3-stage Wave32 compute builder for the structured entity & block-entity 3D grid
// in bufferObject.9 (runs in shadowcomp_a -> shadowcomp1_a -> shadowcomp2_a
// so Iris emits explicit SSBO memory barriers on both OpenGL and Vulkan).
//
//   ENT_GRID_STAGE == 0 (shadowcomp_a)  : publish active_tri_count, reset next
//                                         parity header & ref_cursor, compute
//                                         global AABB, count tris per cell,
//                                         and merge tight 1/16th per-cell sub-AABBs.
//   ENT_GRID_STAGE == 1 (shadowcomp1_a) : allocate contiguous CSR cell offsets,
//                                         build 1-bit cell occupancy bitmask,
//                                         clear cell_counts for next frame.
//   ENT_GRID_STAGE == 2 (shadowcomp2_a) : scatter triangle indices into CSR.

#include "/include/global.glsl"

#ifndef ENT_GRID_STAGE
#define ENT_GRID_STAGE 0
#endif

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI && defined BLOCKLIGHT_ENTITY_SHADOWS
#define PT_ENTITY_GRID_ACTIVE
#endif

#ifdef PT_ENTITY_GRID_ACTIVE

uniform int frameCounter;
uniform vec3 cameraPosition;

#include "/include/lighting/rt/entity_grid.glsl"

#if ENT_GRID_STAGE == 0
const ivec3 workGroups = ivec3(512, 1, 1);
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint tid = gl_GlobalInvocationID.x;
    uint parity = uint(frameCounter & 1);
    uint tri_count = min(ent_hdr[parity], ENT_MAX_TRIS);

    if (tid == 0u) {
        ent_hdr[2u] = tri_count;
        ent_hdr[3u] = 0u;
        uint opp = 1u - parity;
        ent_hdr[opp] = 0u;
        uint opp_aabb = 4u + opp * 6u;
        for (uint i = 0u; i < 6u; ++i) {
            ent_hdr[opp_aabb + i] = 0u;
        }
    }

    if (tid >= tri_count) {
        return;
    }

    uint tb = tid * 3u;
    vec3 v0 = uintBitsToFloat(ent_tris[tb + 0u].xyz);
    vec3 e1 = uintBitsToFloat(ent_tris[tb + 1u].xyz);
    vec3 e2 = uintBitsToFloat(ent_tris[tb + 2u].xyz);

    vec3 v1 = v0 + e1;
    vec3 v2 = v0 + e2;
    vec3 bmin = clamp(min(v0, min(v1, v2)) - vec3(0.01), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));
    vec3 bmax = clamp(max(v0, max(v1, v2)) + vec3(0.01), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));

    uint cur_aabb = 4u + parity * 6u;
    uvec3 qmin = uvec3(clamp(floor(bmin * 256.0), vec3(0.0), vec3(65534.0)));
    uvec3 qmax = uvec3(clamp(ceil(bmax * 256.0), vec3(1.0), vec3(65535.0)));
    atomicMax(ent_hdr[cur_aabb + 0u], 0xFFFFu - qmin.x);
    atomicMax(ent_hdr[cur_aabb + 1u], 0xFFFFu - qmin.y);
    atomicMax(ent_hdr[cur_aabb + 2u], 0xFFFFu - qmin.z);
    atomicMax(ent_hdr[cur_aabb + 3u], qmax.x);
    atomicMax(ent_hdr[cur_aabb + 4u], qmax.y);
    atomicMax(ent_hdr[cur_aabb + 5u], qmax.z);

    ivec3 cmin = clamp(ivec3(floor(bmin)), ivec3(0), ENT_GRID_DIM - 1);
    ivec3 cmax = clamp(ivec3(floor(bmax)), cmin, min(cmin + ivec3(3), ENT_GRID_DIM - 1));

    for (int y = cmin.y; y <= cmax.y; ++y) {
        for (int z = cmin.z; z <= cmax.z; ++z) {
            for (int x = cmin.x; x <= cmax.x; ++x) {
                uint c_idx = entity_cell_index(ivec3(x, y, z));
                atomicAdd(ent_counts[c_idx], 1u);
            }
        }
    }
}

#elif ENT_GRID_STAGE == 1
const ivec3 workGroups = ivec3(1728, 1, 1);
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

#ifndef HAS_SUBGROUP
shared uint s_occ_mask;
#endif

void main() {
    uint c_idx = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationID.x;
    uint word_idx = gl_WorkGroupID.x;

    uint cnt = ent_counts[c_idx];
    if (cnt != 0u) {
        ent_counts[c_idx] = 0u;
    }

    bool non_empty = cnt > 0u;
    uint off = 0u;
    if (non_empty) {
        off = atomicAdd(ent_hdr[3u], cnt);
        if (off >= ENT_MAX_REFS) {
            cnt = 0u;
            non_empty = false;
        } else if (off + cnt > ENT_MAX_REFS) {
            cnt = ENT_MAX_REFS - off;
        }
    }

    if (ent_cell_aabb[c_idx] != 0u) {
        ent_cell_aabb[c_idx] = 0u;
    }
    if (non_empty) {
        ent_offsets[c_idx] = (off & 0xFFFFu) | (min(cnt, 65535u) << 16u);
        ent_cursors[c_idx] = off;
    } else {
        ent_offsets[c_idx] = 0u;
    }

#ifdef HAS_SUBGROUP
    if (gl_SubgroupSize == 32u) {
        uint occ_mask = subgroupBallot(non_empty).x;
        if (lid == 0u) {
            ent_occ[word_idx] = occ_mask;
        }
        return;
    }
#endif
#ifndef HAS_SUBGROUP
    if (lid == 0u) {
        s_occ_mask = 0u;
    }
    barrier();
    if (non_empty) {
        atomicOr(s_occ_mask, 1u << lid);
    }
    barrier();
    if (lid == 0u) {
        ent_occ[word_idx] = s_occ_mask;
    }
#else
    if (lid == 0u) {
        ent_occ[word_idx] = 0u;
    }
    barrier();
    if (non_empty) {
        atomicOr(ent_occ[word_idx], 1u << lid);
    }
#endif
}

#else // ENT_GRID_STAGE == 2
const ivec3 workGroups = ivec3(512, 1, 1);
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint tid = gl_GlobalInvocationID.x;
    uint tri_count = ent_hdr[2u];
    if (tid >= tri_count) {
        return;
    }

    uint tb = tid * 3u;
    vec3 v0 = uintBitsToFloat(ent_tris[tb + 0u].xyz);
    vec3 e1 = uintBitsToFloat(ent_tris[tb + 1u].xyz);
    vec3 e2 = uintBitsToFloat(ent_tris[tb + 2u].xyz);

    vec3 v1 = v0 + e1;
    vec3 v2 = v0 + e2;
    vec3 bmin = clamp(min(v0, min(v1, v2)) - vec3(0.01), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));
    vec3 bmax = clamp(max(v0, max(v1, v2)) + vec3(0.01), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));

    ivec3 cmin = clamp(ivec3(floor(bmin)), ivec3(0), ENT_GRID_DIM - 1);
    ivec3 cmax = clamp(ivec3(floor(bmax)), cmin, min(cmin + ivec3(3), ENT_GRID_DIM - 1));

    for (int y = cmin.y; y <= cmax.y; ++y) {
        for (int z = cmin.z; z <= cmax.z; ++z) {
            for (int x = cmin.x; x <= cmax.x; ++x) {
                ivec3 c = ivec3(x, y, z);
                uint c_idx = entity_cell_index(c);
                uint meta = ent_offsets[c_idx];
                uint start = meta & 0xFFFFu;
                uint cnt = meta >> 16u;
                if (cnt == 0u) {
                    continue;
                }
                uint dst = atomicAdd(ent_cursors[c_idx], 1u);
                if (dst < start + cnt && dst < ENT_MAX_REFS) {
                    ent_refs[dst] = tid;
                }

                // Merge fresh tight 1/16th sub-AABB into this cell (zeroed in stage 1).
                vec3 lo_local = clamp(bmin - vec3(c), vec3(0.0), vec3(1.0)) * 16.0;
                vec3 hi_local = clamp(bmax - vec3(c), vec3(0.0), vec3(1.0)) * 16.0;
                uvec3 v_lo = uvec3(clamp(floor(lo_local), vec3(0.0), vec3(15.0)));
                uvec3 v_hi = max(uvec3(clamp(ceil(hi_local) - 1.0, vec3(0.0), vec3(15.0))), v_lo);

                uint cur = ent_cell_aabb[c_idx];
                for (int it = 0; it < 12; ++it) {
                    uint desired;
                    if ((cur >> 31u) == 0u) {
                        desired = (1u << 31u)
                            | v_lo.x | (v_lo.y << 4u) | (v_lo.z << 8u)
                            | (v_hi.x << 12u) | (v_hi.y << 16u) | (v_hi.z << 20u);
                    } else {
                        uvec3 clo = uvec3(cur & 15u, (cur >> 4u) & 15u, (cur >> 8u) & 15u);
                        uvec3 chi = uvec3((cur >> 12u) & 15u, (cur >> 16u) & 15u, (cur >> 20u) & 15u);
                        uvec3 mlo = min(clo, v_lo);
                        uvec3 mhi = max(chi, v_hi);
                        desired = (1u << 31u)
                            | mlo.x | (mlo.y << 4u) | (mlo.z << 8u)
                            | (mhi.x << 12u) | (mhi.y << 16u) | (mhi.z << 20u);
                    }
                    if (desired == cur) {
                        break;
                    }
                    uint obs = atomicCompSwap(ent_cell_aabb[c_idx], cur, desired);
                    if (obs == cur) {
                        break;
                    }
                    cur = obs;
                }
            }
        }
    }
}
#endif

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
void main() {}
#endif
