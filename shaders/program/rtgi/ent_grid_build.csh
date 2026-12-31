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

// Try to merge two adjacent full-mask triangles (A, B) into a single
// exact parallelogram quad (v0_q + u*e1_q + v*e2_q, u,v in [0,1]).
// For opaque quads, albedo is not used by shadow tracing (we average alb_a/alb_b
// for future PT reflections). Translucent quads still require matching meta+albedo.
bool try_merge_quad_pair(
    vec3 a0, vec3 a1, vec3 a2, uint meta_a, uint alb_a,
    vec3 b0, vec3 b1, vec3 b2, uint meta_b, uint alb_b,
    out vec3 q_v0, out vec3 q_e1, out vec3 q_e2
) {
    q_v0 = a0;
    q_e1 = a1 - a0;
    q_e2 = a2 - a0;
    if (meta_a == 0u || meta_b == 0u) {
        return false;
    }
    uint flags_a = meta_a >> 24u;
    uint flags_b = meta_b >> 24u;
    if (flags_a != flags_b || (flags_a & ENT_FLAG_QUAD) != 0u) {
        return false;
    }
    if ((meta_a & 0xFFFFu) != 0xFFFFu || (meta_b & 0xFFFFu) != 0xFFFFu) {
        return false;
    }
    if ((flags_a & ENT_FLAG_TRANSLUCENT) != 0u && (meta_a != meta_b || alb_a != alb_b)) {
        return false;
    }

    const float eps2 = 1e-5;
    bool a0_m = dot(a0 - b0, a0 - b0) < eps2 || dot(a0 - b1, a0 - b1) < eps2 || dot(a0 - b2, a0 - b2) < eps2;
    bool a1_m = dot(a1 - b0, a1 - b0) < eps2 || dot(a1 - b1, a1 - b1) < eps2 || dot(a1 - b2, a1 - b2) < eps2;
    bool a2_m = dot(a2 - b0, a2 - b0) < eps2 || dot(a2 - b1, a2 - b1) < eps2 || dot(a2 - b2, a2 - b2) < eps2;
    if (int(a0_m) + int(a1_m) + int(a2_m) != 2) {
        return false;
    }

    bool b0_m = dot(b0 - a0, b0 - a0) < eps2 || dot(b0 - a1, b0 - a1) < eps2 || dot(b0 - a2, b0 - a2) < eps2;
    bool b1_m = dot(b1 - a0, b1 - a0) < eps2 || dot(b1 - a1, b1 - a1) < eps2 || dot(b1 - a2, b1 - a2) < eps2;
    bool b2_m = dot(b2 - a0, b2 - a0) < eps2 || dot(b2 - a1, b2 - a1) < eps2 || dot(b2 - a2, b2 - a2) < eps2;
    if (int(b0_m) + int(b1_m) + int(b2_m) != 2) {
        return false;
    }

    vec3 c_a, d0, d1;
    if (!a0_m) { c_a = a0; d0 = a1; d1 = a2; }
    else if (!a1_m) { c_a = a1; d0 = a0; d1 = a2; }
    else { c_a = a2; d0 = a0; d1 = a1; }

    vec3 c_b = (!b0_m) ? b0 : ((!b1_m) ? b1 : b2);
    vec3 diag_err = (d0 + d1) - (c_a + c_b);
    if (dot(diag_err, diag_err) > 4e-6) {
        return false;
    }

    q_v0 = c_a;
    q_e1 = d0 - c_a;
    q_e2 = d1 - c_a;
    return true;
}

void main() {
    uint tid = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationID.x;
    uint parity = uint(frameCounter & 1);
    uint tri_count = min(ent_hdr[parity], ENT_MAX_TRIS);

    if (tid < ENT_BRICK_WORDS) {
        ent_brick_occ[tid] = 0u;
    }
    if (tid < ENT_QUAD_AABB_WORDS) {
        ent_q_aabb[tid] = 0u;
    }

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

    bool active_lane = tid < tri_count;
    bool is_even = (tid & 1u) == 0u;
    uint pair_a = tid & ~1u;
    bool can_pair = active_lane && (pair_a + 1u < tri_count);

    vec3 v0 = vec3(0.0);
    vec3 e1 = vec3(0.0);
    vec3 e2 = vec3(0.0);
    uint meta0 = 0u;
    uint alb_w = 0u;
    uint meta1 = 0u;
    bool merged = false;
    bool killed = false;

    // Pass 1: merge even-aligned pairs (2k, 2k+1) within the workgroup.
    if (active_lane) {
        if (can_pair) {
            uint tba = pair_a * 3u;
            uint tbb = (pair_a + 1u) * 3u;
            uvec4 wa0 = ent_tris[tba + 0u];
            uvec4 wa1 = ent_tris[tba + 1u];
            uvec4 wa2 = ent_tris[tba + 2u];
            uvec4 wb0 = ent_tris[tbb + 0u];
            uvec4 wb1 = ent_tris[tbb + 1u];
            uvec4 wb2 = ent_tris[tbb + 2u];

            vec3 a0 = uintBitsToFloat(wa0.xyz);
            vec3 ae1 = uintBitsToFloat(wa1.xyz);
            vec3 ae2 = uintBitsToFloat(wa2.xyz);
            vec3 b0 = uintBitsToFloat(wb0.xyz);
            vec3 be1 = uintBitsToFloat(wb1.xyz);
            vec3 be2 = uintBitsToFloat(wb2.xyz);

            vec3 q_v0, q_e1, q_e2;
            merged = try_merge_quad_pair(
                a0, a0 + ae1, a0 + ae2, wa0.w, wa1.w,
                b0, b0 + be1, b0 + be2, wb0.w, wb1.w,
                q_v0, q_e1, q_e2
            );
            if (merged) {
                if (is_even) {
                    v0 = q_v0; e1 = q_e1; e2 = q_e2;
                    meta0 = wa0.w | (ENT_FLAG_QUAD << 24u);
                    alb_w = packUnorm4x8(0.5 * (unpackUnorm4x8(wa1.w) + unpackUnorm4x8(wb1.w)));
                    meta1 = wa2.w;
                } else {
                    killed = true;
                }
            } else if (is_even) {
                v0 = a0; e1 = ae1; e2 = ae2;
                meta0 = wa0.w; alb_w = wa1.w; meta1 = wa2.w;
            } else {
                v0 = b0; e1 = be1; e2 = be2;
                meta0 = wb0.w; alb_w = wb1.w; meta1 = wb2.w;
            }
        } else {
            uint tb = tid * 3u;
            uvec4 w0 = ent_tris[tb + 0u];
            uvec4 w1 = ent_tris[tb + 1u];
            uvec4 w2 = ent_tris[tb + 2u];
            v0 = uintBitsToFloat(w0.xyz);
            e1 = uintBitsToFloat(w1.xyz);
            e2 = uintBitsToFloat(w2.xyz);
            meta0 = w0.w; alb_w = w1.w; meta1 = w2.w;
        }
    }

    barrier();

    if (active_lane && merged) {
        uint tb = tid * 3u;
        if (killed) {
            ent_tris[tb + 0u].w = 0u;
        } else {
            ent_tris[tb + 0u] = uvec4(floatBitsToUint(v0), meta0);
            ent_tris[tb + 1u] = uvec4(floatBitsToUint(e1), alb_w);
            ent_tris[tb + 2u] = uvec4(floatBitsToUint(e2), meta1);
        }
    }

    memoryBarrierBuffer();
    barrier();

    // Pass 2: merge remaining odd-aligned pairs (2k+1, 2k+2) inside lid in [1..30]
    // (catches quad streams shifted by 1 after a discarded empty cutout triangle).
    bool merged2 = false;
    bool odd_first = (lid & 1u) == 1u;
    if (active_lane && !merged && lid >= 1u && lid <= 30u) {
        uint op_a = odd_first ? tid : (tid - 1u);
        if (op_a + 1u < tri_count) {
            uint tba = op_a * 3u;
            uint tbb = (op_a + 1u) * 3u;
            uvec4 wa0 = ent_tris[tba + 0u];
            uvec4 wa1 = ent_tris[tba + 1u];
            uvec4 wa2 = ent_tris[tba + 2u];
            uvec4 wb0 = ent_tris[tbb + 0u];
            uvec4 wb1 = ent_tris[tbb + 1u];
            uvec4 wb2 = ent_tris[tbb + 2u];

            vec3 a0 = uintBitsToFloat(wa0.xyz);
            vec3 ae1 = uintBitsToFloat(wa1.xyz);
            vec3 ae2 = uintBitsToFloat(wa2.xyz);
            vec3 b0 = uintBitsToFloat(wb0.xyz);
            vec3 be1 = uintBitsToFloat(wb1.xyz);
            vec3 be2 = uintBitsToFloat(wb2.xyz);

            vec3 q_v0, q_e1, q_e2;
            merged2 = try_merge_quad_pair(
                a0, a0 + ae1, a0 + ae2, wa0.w, wa1.w,
                b0, b0 + be1, b0 + be2, wb0.w, wb1.w,
                q_v0, q_e1, q_e2
            );
            if (merged2) {
                if (odd_first) {
                    v0 = q_v0; e1 = q_e1; e2 = q_e2;
                    meta0 = wa0.w | (ENT_FLAG_QUAD << 24u);
                    alb_w = packUnorm4x8(0.5 * (unpackUnorm4x8(wa1.w) + unpackUnorm4x8(wb1.w)));
                    meta1 = wa2.w;
                } else {
                    killed = true;
                }
            }
        }
    }

    barrier();

    if (!active_lane) {
        return;
    }

    if (merged2) {
        uint tb = tid * 3u;
        if (killed) {
            ent_tris[tb + 0u].w = 0u;
        } else {
            ent_tris[tb + 0u] = uvec4(floatBitsToUint(v0), meta0);
            ent_tris[tb + 1u] = uvec4(floatBitsToUint(e1), alb_w);
            ent_tris[tb + 2u] = uvec4(floatBitsToUint(e2), meta1);
        }
    }

    if (killed) {
        return;
    }

    vec3 v1 = v0 + e1;
    vec3 v2 = v0 + e2;
    vec3 v3 = ((meta0 & (ENT_FLAG_QUAD << 24u)) != 0u) ? (v0 + e1 + e2) : v0;
    vec3 bmin = clamp(min(min(v0, v1), min(v2, v3)) - vec3(0.001), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));
    vec3 bmax = clamp(max(max(v0, v1), max(v2, v3)) + vec3(0.001), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));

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
        uint cx = c_idx % 48u;
        uint cyz = c_idx / 48u;
        uint cz = cyz % 48u;
        uint cy = cyz / 48u;
        uint bx = cx >> 2u;
        uint by = cy >> 2u;
        uint bz = cz >> 2u;
        uint b_idx = (by * 12u + bz) * 12u + bx;
        atomicOr(ent_brick_occ[b_idx >> 5u], 1u << (b_idx & 31u));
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
    uvec4 w0 = ent_tris[tb + 0u];
    if (w0.w == 0u) {
        return;
    }
    vec3 v0 = uintBitsToFloat(w0.xyz);
    vec3 e1 = uintBitsToFloat(ent_tris[tb + 1u].xyz);
    vec3 e2 = uintBitsToFloat(ent_tris[tb + 2u].xyz);

    vec3 v1 = v0 + e1;
    vec3 v2 = v0 + e2;
    vec3 v3 = ((w0.w & (ENT_FLAG_QUAD << 24u)) != 0u) ? (v0 + e1 + e2) : v0;
    vec3 bmin = clamp(min(min(v0, v1), min(v2, v3)) - vec3(0.001), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));
    vec3 bmax = clamp(max(max(v0, v1), max(v2, v3)) + vec3(0.001), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));

    // Populate 4-quadrant XZ tight sub-AABBs partitioned around the global AABB
    // midpoint computed in Stage 0 (every triangle's full [bmin, bmax] is merged
    // into its assigned quadrant -> 100% conservative even across split lines).
    uint cur_aabb = 4u + uint(frameCounter & 1) * 6u;
    vec2 g_min_xz = vec2(
        float(0xFFFFu - ent_hdr[cur_aabb + 0u]),
        float(0xFFFFu - ent_hdr[cur_aabb + 2u])
    ) * (1.0 / 256.0);
    vec2 g_max_xz = vec2(
        float(ent_hdr[cur_aabb + 3u]),
        float(ent_hdr[cur_aabb + 5u])
    ) * (1.0 / 256.0);
    vec2 mid_xz = 0.5 * (g_min_xz + g_max_xz);
    vec2 tc = 0.5 * (bmin.xz + bmax.xz);
    uint q = (tc.x >= mid_xz.x ? 1u : 0u) | (tc.y >= mid_xz.y ? 2u : 0u);
    uint qb = q * 6u;
    uvec3 qmin = uvec3(clamp(floor(bmin * 256.0), vec3(0.0), vec3(65534.0)));
    uvec3 qmax = uvec3(clamp(ceil(bmax * 256.0), vec3(1.0), vec3(65535.0)));
    atomicMax(ent_q_aabb[qb + 0u], 0xFFFFu - qmin.x);
    atomicMax(ent_q_aabb[qb + 1u], 0xFFFFu - qmin.y);
    atomicMax(ent_q_aabb[qb + 2u], 0xFFFFu - qmin.z);
    atomicMax(ent_q_aabb[qb + 3u], qmax.x);
    atomicMax(ent_q_aabb[qb + 4u], qmax.y);
    atomicMax(ent_q_aabb[qb + 5u], qmax.z);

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
                    // Pack tight 6x6x6 per-triangle local slab occupancy bitmask
                    // (6 bits/axis = 18 bits) into the unused upper bits [14..31]
                    // of ent_refs[dst] so rays reject non-overlapping triangles
                    // in 4 integer ops without loading 48-byte ent_tris!
                    vec3 t_lo6 = clamp(bmin - vec3(c), vec3(0.0), vec3(1.0)) * 6.0;
                    vec3 t_hi6 = clamp(bmax - vec3(c), vec3(0.0), vec3(1.0)) * 6.0;
                    uvec3 qlo = uvec3(clamp(floor(t_lo6), vec3(0.0), vec3(5.0)));
                    uvec3 qhi = max(uvec3(clamp(ceil(t_hi6) - 1.0, vec3(0.0), vec3(5.0))), qlo);
                    uint tri_slab = ((2u << qhi.x) - (1u << qlo.x))
                        | (((2u << qhi.y) - (1u << qlo.y)) << 6u)
                        | (((2u << qhi.z) - (1u << qlo.z)) << 12u);
                    ent_refs[dst] = (tid & 0x3FFFu) | (tri_slab << 14u);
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
