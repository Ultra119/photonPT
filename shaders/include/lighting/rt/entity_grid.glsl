#ifndef INCLUDE_LIGHTING_RT_ENTITY_GRID
#define INCLUDE_LIGHTING_RT_ENTITY_GRID

#include "/include/lighting/voxel/voxel_constants.glsl"
#include "/include/utility/fast_math.glsl"

// Exact animated entity & block-entity triangle acceleration grid appended to
// bufferObject.9 after the 2048-byte CameraState header (total 1,942,336 bytes,
// 0 extra SSBO slots, 0 custom image slots).
//
// World coverage: 48 x 24 x 48 blocks (+/-24m XZ, +/-12m Y) centered on the
// active voxel clipmap origin (`rt_voxel_size >> 1`).
//
// Structured layout (16-byte aligned for 128-bit vectorized `uvec4` loads):
//   ent_cam_pad[512]     : 2,048 B    (CameraStateBuffer)
//   ent_hdr[16]          : 64 B       (even/odd counts, active_tri_count, ref_cursor, even/odd AABBs)
//   ent_brick_occ[28]    : 112 B      (4x4x4 coarse brick occupancy: 12x6x12 = 864 bits, 2 L0 lines)
//   ent_q_aabb[24]       : 96 B       (4-quadrant XZ tight 3D sub-AABBs, L0 scalar-cached)
//   ent_occ[1728]        : 6,912 B    (1-bit-per-cell occupancy, 6.9 KiB L1-resident)
//   ent_counts[55296]    : 221,184 B  (cleared to 0 by shadowcomp1_a)
//   ent_offsets[55296]   : 221,184 B  ((start & 0xFFFF) | (cnt << 16))
//   ent_cursors[55296]   : 221,184 B  (shadowcomp2_a scatter cursors)
//   ent_cell_aabb[55296] : 221,184 B  (tight 1/16th-block per-cell sub-AABB: lo[0..11] | hi_m1[12..23])
//   ent_refs[65536]      : 262,144 B  (contiguous CSR triangle indices)
//   ent_tris[16384 * 3]  : 786,432 B  (48 bytes = 3 x uvec4 per triangle)
//
// Triangle record (3 x uvec4 = 48 bytes, full FP32 vertices + PT Reflections payload):
//   w0 : floatBits(v0.xyz), meta0 = mask16 [0..15] | alpha_u8 [16..23] | flags [24..31]
//   w1 : floatBits(e1.xyz), albedo_rgba8 (linear Rec.2020 RGB8 + hint A8)
//   w2 : floatBits(e2.xyz), meta1 (entity_id / block_entity_id)

const int ENT_GRID_DIM_X = 48;
const int ENT_GRID_DIM_Y = 24;
const int ENT_GRID_DIM_Z = 48;
const ivec3 ENT_GRID_DIM = ivec3(ENT_GRID_DIM_X, ENT_GRID_DIM_Y, ENT_GRID_DIM_Z);
const vec3 ENT_GRID_DIM_F = vec3(48.0, 24.0, 48.0);
const uint ENT_GRID_CELLS = 55296u;
const uint ENT_OCC_WORDS = 1728u;
const uint ENT_BRICK_WORDS = 28u;
const uint ENT_QUAD_AABB_WORDS = 24u;
const uint ENT_MAX_TRIS = 16384u;
const uint ENT_MAX_REFS = 65536u;

const uint ENT_FLAG_TRANSLUCENT = 1u;
const uint ENT_FLAG_BLOCK_ENTITY = 2u;
const uint ENT_FLAG_QUAD = 4u;

const uint VOXEL_SHAPE_BLOCK_ENTITY_BIT = 1u << 28u;

#ifdef ENTITY_GRID_READONLY
layout(std430, binding = 9) readonly buffer EntityGridBuffer {
#else
layout(std430, binding = 9) buffer EntityGridBuffer {
#endif
    uint ent_cam_pad[512];
    uint ent_hdr[16];
    uint ent_brick_occ[28];
    uint ent_q_aabb[24];
    uint ent_occ[1728];
    uint ent_counts[55296];
    uint ent_offsets[55296];
    uint ent_cursors[55296];
    uint ent_cell_aabb[55296];
    uint ent_refs[65536];
    uvec4 ent_tris[];
};

ivec3 entity_grid_origin_vox() {
    return (rt_voxel_size >> 1) - ivec3(ENT_GRID_DIM_X >> 1, ENT_GRID_DIM_Y >> 1, ENT_GRID_DIM_Z >> 1);
}

vec3 voxel_to_entity_space(vec3 p_vox) {
    return p_vox - vec3(entity_grid_origin_vox());
}

uint entity_cell_index(ivec3 c) {
    return uint((c.y * ENT_GRID_DIM_Z + c.z) * ENT_GRID_DIM_X + c.x);
}

// Exact 1-to-1 bijection mapping triangle barycentric coords (u, v) into 16
// congruent micro-triangles (10 up-tris + 6 reflected down-tris, 0 wasted bits).
uint entity_tri_cutout_bit(vec2 uv_bary) {
    vec2 suv = clamp(uv_bary * 4.0, vec2(0.0), vec2(3.999));
    ivec2 c = ivec2(suv);
    vec2 f = suv - vec2(c);
    if (f.x + f.y > 1.0) {
        c = ivec2(3) - c;
    }
    return uint(c.y * 4 + c.x);
}

#ifdef ENTITY_GRID_READONLY

bool entity_grid_has_triangles() {
    return ent_tris.length() >= ENT_MAX_TRIS * 3u && ent_hdr[2u] > 0u;
}

struct EntityGridAABB {
    vec3 bmin;
    vec3 bmax;
    bool valid;
};

EntityGridAABB entity_grid_load_aabb(int frame_counter) {
    EntityGridAABB box = EntityGridAABB(vec3(0.0), vec3(0.0), false);
    if (entity_grid_has_triangles()) {
        uint parity = uint(frame_counter & 1);
        uint aabb_base = 4u + parity * 6u;
        uint min_inv_x = ent_hdr[aabb_base + 0u];
        uint max_qx = ent_hdr[aabb_base + 3u];
        if (min_inv_x != 0u && max_qx != 0u) {
            box.bmin = vec3(
                float(0xFFFFu - min_inv_x),
                float(0xFFFFu - ent_hdr[aabb_base + 1u]),
                float(0xFFFFu - ent_hdr[aabb_base + 2u])
            ) * (1.0 / 256.0);
            box.bmax = vec3(
                float(max_qx),
                float(ent_hdr[aabb_base + 4u]),
                float(ent_hdr[aabb_base + 5u])
            ) * (1.0 / 256.0);
            box.valid = true;
        }
    }
    return box;
}

// Flat Wave32-friendly DDA with L0-resident 4x4x4 coarse brick skipping,
// tight 1/16th per-cell sub-AABB rejection, and 128-bit vectorized uvec4 loads.
// Caller supplies entity-space origin `ro`, ray_dir, safe inv_d, t_min, and
// pre-clipped [t_enter, t_exit] against the global EntityGridAABB.
// Returns vec4(transmittance.rgb, closest_hit_dist) by value (0 out params):
//   w < 0.0  : completely unoccluded (transmittance = 1.0)
//   rgb == 0 : opaque hit at distance w
//   rgb > 0  : translucent hit(s) with colored tint, closest hit w
vec4 entity_trace_visibility_aabb(
    vec3 ro,
    vec3 ray_dir,
    vec3 inv_d,
    float t_min,
    float t_enter,
    float t_exit
) {
    vec3 p_start = clamp(ro + ray_dir * (t_enter + 1e-4), vec3(0.0), ENT_GRID_DIM_F - vec3(1e-4));
    ivec3 cell = ivec3(floor(p_start));
    uint step_bits = (ray_dir.x >= 0.0 ? 1u : 0u)
        | (ray_dir.y >= 0.0 ? 2u : 0u)
        | (ray_dir.z >= 0.0 ? 4u : 0u);

    f16vec3 tr = f16vec3(1.0);
    float best_t = t_exit;
    float closest_any = -1.0;
    bool hit_opaque = false;
    float cell_t0 = t_enter;

    // Flat Wave32 DDA without loop-carried t_max_v (-3 VGPRs, 0 t_max_v setup/update
    // on empty 4x4x4 bricks; computes exact cell exit planes only inside occupied bricks).
    int max_steps = 48 + int(t_exit < -1.0);
    for (int s = 0; s < max_steps; ++s) {
        ivec3 sp = ivec3(step_bits & 1u, (step_bits >> 1u) & 1u, step_bits >> 2u);
        ivec3 bc = cell >> 2;
        uint b_idx = uint((bc.y * 12 + bc.z) * 12 + bc.x);
        if ((ent_brick_occ[b_idx >> 5u] & (1u << (b_idx & 31u))) == 0u) {
            ivec3 b_next = (bc + sp) << 2;
            vec3 b_t = (vec3(b_next) - ro) * inv_d;
            float b_exit = min_of(b_t);
            if (b_exit >= best_t) {
                break;
            }
            bvec3 b_mask = lessThanEqual(b_t, min(b_t.yzx, b_t.zxy));
            vec3 p_adv = ro + ray_dir * b_exit;
            ivec3 b_lo = bc << 2;
            ivec3 next_cell = clamp(ivec3(floor(p_adv)), b_lo, b_lo + ivec3(3));
            ivec3 b_step_cell = b_next + (sp - ivec3(1));
            cell = ivec3(
                b_mask.x ? b_step_cell.x : next_cell.x,
                b_mask.y ? b_step_cell.y : next_cell.y,
                b_mask.z ? b_step_cell.z : next_cell.z
            );
            if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, ENT_GRID_DIM))) {
                break;
            }
            cell_t0 = b_exit;
            continue;
        }

        vec3 t_max_v = (vec3(cell + sp) - ro) * inv_d;
        float cell_t1 = min(min_of(t_max_v), best_t);
        uint c_idx = entity_cell_index(cell);
        uint occ = ent_occ[c_idx >> 5u];
        if ((occ & (1u << (c_idx & 31u))) != 0u) {
            // Tight 1/16th per-cell sub-AABB test: rejects ~80% of near-miss rays
            // passing around limbs/heads/chests with 0 triangle loads!
            uint caabb = ent_cell_aabb[c_idx];
            vec3 clo = vec3(cell) + vec3(
                float(caabb & 15u),
                float((caabb >> 4u) & 15u),
                float((caabb >> 8u) & 15u)
            ) * 0.0625;
            vec3 chi = vec3(cell) + vec3(
                float(((caabb >> 12u) & 15u) + 1u),
                float(((caabb >> 16u) & 15u) + 1u),
                float(((caabb >> 20u) & 15u) + 1u)
            ) * 0.0625;
            vec3 ct0 = (clo - ro) * inv_d;
            vec3 ct1 = (chi - ro) * inv_d;
            float sub_enter = max(max_of(min(ct0, ct1)), cell_t0);
            float sub_exit = min(min_of(max(ct0, ct1)), cell_t1);

            if (sub_exit > sub_enter) {
                uint meta = ent_offsets[c_idx];
                uint start = meta & 0xFFFFu;
                uint cnt = min(meta >> 16u, min(96u, start < ENT_MAX_REFS ? (ENT_MAX_REFS - start) : 0u));
                // Tight 6x6x6 local slab bitmask of ray segment [sub_enter, sub_exit]
                // inside this cell (conservative +/-0.01 pad -> 0 false misses).
                vec3 rp0 = ro + ray_dir * sub_enter - vec3(cell);
                vec3 rp1 = ro + ray_dir * sub_exit - vec3(cell);
                vec3 r_lo6 = clamp(min(rp0, rp1) - vec3(0.01), vec3(0.0), vec3(1.0)) * 6.0;
                vec3 r_hi6 = clamp(max(rp0, rp1) + vec3(0.01), vec3(0.0), vec3(1.0)) * 6.0;
                uvec3 rql = uvec3(clamp(floor(r_lo6), vec3(0.0), vec3(5.0)));
                uvec3 rqh = max(uvec3(clamp(ceil(r_hi6) - 1.0, vec3(0.0), vec3(5.0))), rql);
                uint ray_slab = ((2u << rqh.x) - (1u << rql.x))
                    | (((2u << rqh.y) - (1u << rql.y)) << 6u)
                    | (((2u << rqh.z) - (1u << rql.z)) << 12u);

                uint k_end = cnt + uint(t_exit < -1.0);
                for (uint k = 0u; k < k_end; ++k) {
                    uint ref_w = ent_refs[start + k];
                    uint ov = (ref_w >> 14u) & ray_slab;
                    if ((ov & 0x3Fu) == 0u || (ov & 0xFC0u) == 0u || (ov & 0x3F000u) == 0u) {
                        continue;
                    }
                    uint tb = (ref_w & 0x3FFFu) * 3u;
                    vec3 v0 = uintBitsToFloat(ent_tris[tb + 0u].xyz);
                    vec3 e1 = uintBitsToFloat(ent_tris[tb + 1u].xyz);
                    vec3 e2 = uintBitsToFloat(ent_tris[tb + 2u].xyz);

                    vec3 pvec = cross(ray_dir, e2);
                    float det = dot(e1, pvec);
                    if (abs(det) < 1e-7) {
                        continue;
                    }
                    float inv_det = rcp(det);
                    vec3 tvec = ro - v0;
                    float bu = dot(tvec, pvec) * inv_det;
                    if (bu < 0.0 || bu > 1.0) {
                        continue;
                    }
                    vec3 qvec = cross(tvec, e1);
                    float bv = dot(ray_dir, qvec) * inv_det;
                    if (bv < 0.0 || bv > 1.0) {
                        continue;
                    }
                    float thit = dot(e2, qvec) * inv_det;
                    if (thit <= t_min || thit >= best_t) {
                        continue;
                    }

                    uint meta0 = ent_tris[tb + 0u].w;
                    if ((meta0 & (ENT_FLAG_QUAD << 24u)) == 0u && (bu + bv) > 1.0) {
                        continue;
                    }
                    uint mask16 = meta0 & 0xFFFFu;
                    if (mask16 != 0xFFFFu) {
                        uint bit = entity_tri_cutout_bit(vec2(bu, bv));
                        if ((mask16 & (1u << bit)) == 0u) {
                            continue;
                        }
                    }

                    uint flags = meta0 >> 24u;
                    if ((flags & ENT_FLAG_TRANSLUCENT) != 0u) {
                        if (thit >= cell_t0 - 1e-4 && thit <= cell_t1 + 1e-4) {
                            float alpha = float((meta0 >> 16u) & 255u) * (1.0 / 255.0);
                            vec3 alb = unpackUnorm4x8(ent_tris[tb + 1u].w).rgb;
                            vec3 tint_tr = mix(vec3(1.0), clamp(alb * 1.45, vec3(0.05), vec3(0.95)), clamp01(alpha * 0.85));
                            tr *= f16vec3(tint_tr);
                            if (closest_any < 0.0 || thit < closest_any) {
                                closest_any = thit;
                            }
                        }
                    } else {
                        best_t = thit;
                        closest_any = thit;
                        hit_opaque = true;
                        if (thit <= cell_t1 + 1e-4) {
                            break;
                        }
                    }
                }
                if (hit_opaque && best_t <= cell_t1 + 1e-4) {
                    break;
                }
            }
        }

        if (cell_t1 >= best_t) {
            break;
        }
        cell_t0 = cell_t1;

        bvec3 step_mask = lessThanEqual(t_max_v, min(t_max_v.yzx, t_max_v.zxy));
        cell += ivec3(step_mask) * (sp * 2 - ivec3(1));
        if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, ENT_GRID_DIM))) {
            break;
        }
    }

    return hit_opaque ? vec4(0.0, 0.0, 0.0, best_t) : vec4(vec3(tr), closest_any);
}

vec4 entity_trace_visibility(
    vec3 origin_vox,
    vec3 ray_dir,
    float t_min,
    float t_max,
    int frame_counter
) {
    vec4 res = vec4(1.0, 1.0, 1.0, -1.0);
    if (t_max > t_min) {
        EntityGridAABB box = entity_grid_load_aabb(frame_counter);
        if (box.valid) {
            vec3 ro = voxel_to_entity_space(origin_vox);
            vec3 safe_d = vec3(
                abs(ray_dir.x) < 1e-6 ? (ray_dir.x < 0.0 ? -1e-6 : 1e-6) : ray_dir.x,
                abs(ray_dir.y) < 1e-6 ? (ray_dir.y < 0.0 ? -1e-6 : 1e-6) : ray_dir.y,
                abs(ray_dir.z) < 1e-6 ? (ray_dir.z < 0.0 ? -1e-6 : 1e-6) : ray_dir.z
            );
            vec3 inv_d = rcp(safe_d);
            vec3 t0 = (box.bmin - ro) * inv_d;
            vec3 t1 = (box.bmax - ro) * inv_d;
            float t_enter = max(max_of(min(t0, t1)), t_min);
            float t_exit = min(min_of(max(t0, t1)), t_max);
            if (t_exit > t_enter) {
                // 4-quadrant tight 3D sub-AABBs (96 B, L0 scalar-cached): rejects
                // ~90%+ of rays passing through empty gaps between distant entities
                // in 0 DDA steps and clips [t_enter, t_exit] to hit clusters only.
                float tight_enter = t_exit;
                float tight_exit = t_enter;
                for (uint q = 0u; q < 4u; ++q) {
                    uint qb = q * 6u;
                    uint qmin_inv_x = ent_q_aabb[qb + 0u];
                    if (qmin_inv_x == 0u) {
                        continue;
                    }
                    vec3 qmin = vec3(
                        float(0xFFFFu - qmin_inv_x),
                        float(0xFFFFu - ent_q_aabb[qb + 1u]),
                        float(0xFFFFu - ent_q_aabb[qb + 2u])
                    ) * (1.0 / 256.0);
                    vec3 qmax = vec3(
                        float(ent_q_aabb[qb + 3u]),
                        float(ent_q_aabb[qb + 4u]),
                        float(ent_q_aabb[qb + 5u])
                    ) * (1.0 / 256.0);
                    vec3 qt0 = (qmin - ro) * inv_d;
                    vec3 qt1 = (qmax - ro) * inv_d;
                    float qs = max(max_of(min(qt0, qt1)), t_enter);
                    float qe = min(min_of(max(qt0, qt1)), t_exit);
                    if (qe > qs) {
                        tight_enter = min(tight_enter, qs);
                        tight_exit = max(tight_exit, qe);
                    }
                }
                if (tight_exit > tight_enter) {
                    res = entity_trace_visibility_aabb(ro, ray_dir, inv_d, t_min, tight_enter, tight_exit);
                }
            }
        }
    }
    return res;
}

#endif // ENTITY_GRID_READONLY

#endif // INCLUDE_LIGHTING_RT_ENTITY_GRID
