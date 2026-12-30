#ifndef INCLUDE_LIGHTING_RT_RTGI_WORLD_CACHE
#define INCLUDE_LIGHTING_RT_RTGI_WORLD_CACHE

#include "/include/utility/color.glsl"
#include "/include/utility/random.glsl"
#include "/include/lighting/voxel/voxel_constants.glsl"

// World-space face-oriented spatial hash radiance cache (SHaRC-style) stored in
// Iris SSBO bufferObject.1 (65536 hash slots + 1 control header slot x 32 B,
// 0 custom images).
// Each slot stores incoming diffuse GI (D_block + D_indirect, excluding sharp
// direct sunlight) per (world_block_xyz, axis_face_0_5) so opposite faces of a
// 1-block wall never share entries or leak light.
const uint world_cache_size = 65536u;
const uint world_cache_mask = world_cache_size - 1u;
const int world_cache_max_probes = 4;
const float world_cache_fp_scale = 2048.0;
// 8192 * 64.0 * 2048.0 = 1.07e9 < 2^30 (4x headroom below uint32 max), avoiding
// warp-scheduling saturation bias on close-up walls.
const uint world_cache_max_frame_samples = 8192u;
const uint world_cache_reset_bit = 1u << 30u;
const uint world_cache_count_mask = 0x3FFFFFFFu;
const uint world_cache_stale_mask = 0xFFFFu;
const uint world_cache_brick_flag = 1u << 30u;
const float world_cache_max_age = 16.0;
// Keep visited rooms/ceilings lit for ~3-5 minutes at 60-100 FPS so looking
// down at glossy floors or mirrors never evicts behind-camera walls/ceilings,
// while emitter/geometry/time-of-day changes immediately evict stale off-screen
// slots via the control header slot (and LRU reclaims full buckets cleanly).
const uint world_cache_evict_frames = 18000u;

// 32-byte std430 slot:
//   w0.x = non-zero 32-bit key checksum (0u == empty slot)
//   w0.y = bits 0..15: stale_frames (0 when updated this frame)
//          bits 16..29: modular coarse 8x8x8 brick coord (5b X, 4b Y, 5b Z)
//          bit  30: has_coarse_brick flag
//   w0.z = packHalf2x16(cached_rad.rg)
//   w0.w = packHalf2x16(vec2(cached_rad.b, sample_age))
//   w1.xyz = atomic fixed-point per-frame RGB sum (scaled by 2048.0)
//   w1.w   = atomic sample count (bits 0..29) | force_reset flag (bit 30)
//
// Control slot at index world_cache_size (65536):
//   w0.x = emitter-edit coarse brick | w0.y = uint(frameCounter) + 1u stamp
//   w1.x = geometry-edit coarse brick | w1.y = uint(frameCounter) + 1u stamp
struct WorldCacheSlot {
    uvec4 w0;
    uvec4 w1;
};

#ifdef RTGI_WORLD_CACHE_READONLY
layout(std430, binding = 1) readonly buffer RtgiWorldCacheBuffer {
    WorldCacheSlot world_cache_slots[];
};
#else
layout(std430, binding = 1) buffer RtgiWorldCacheBuffer {
    WorldCacheSlot world_cache_slots[];
};
#endif

uint world_cache_face(vec3 n) {
    vec3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return n.x >= 0.0 ? 1u : 0u;
    }
    if (a.y >= a.z) {
        return n.y >= 0.0 ? 3u : 2u;
    }
    return n.z >= 0.0 ? 5u : 4u;
}

uint world_cache_hash1(ivec3 wcell, uint face) {
    uint h = lowbias32(uint(wcell.x) ^ 0x9e3779b9u);
    h = lowbias32(h ^ (uint(wcell.y) * 0x85ebca6bu));
    h = lowbias32(h ^ (uint(wcell.z) * 0xc2b2ae35u));
    h = lowbias32(h ^ ((face & 7u) * 0x27d4eb2du));
    return h;
}

uint world_cache_hash2(ivec3 wcell, uint face) {
    uint h = lowbias32(uint(wcell.z) ^ 0x517cc1b7u);
    h = lowbias32(h ^ (uint(wcell.x) * 0x27d4eb2du));
    h = lowbias32(h ^ (uint(wcell.y) * 0x9e3779b9u));
    h = lowbias32(h ^ (((face & 7u) + 1u) * 0x85ebca6bu));
    return h | 1u;
}

#ifdef INCLUDE_UTILITY_CAMERA_MOTION
ivec3 world_cache_cell_from_voxel(ivec3 voxel_cell) {
    bool has_split = cameraPositionInt != ivec3(0) || cameraPositionFract != vec3(0.0);
    ivec3 cam_int = has_split ? cameraPositionInt : ivec3(floor(cameraPosition));
    return voxel_cell + cam_int - (rt_voxel_size >> 1);
}
#endif

uint world_cache_pack_brick(ivec3 wcell) {
    ivec3 b = wcell >> 3;
    return (uint(b.x) & 31u)
        | ((uint(b.y) & 15u) << 5u)
        | ((uint(b.z) & 31u) << 9u);
}

bool world_cache_brick_near(uint slot_w0y, uint edit_brick, int radius_bricks) {
    if ((slot_w0y & world_cache_brick_flag) == 0u) {
        return true;
    }
    uint sb = (slot_w0y >> 16u) & 0x3FFFu;
    int sx = int(sb & 31u);
    int sy = int((sb >> 5u) & 15u);
    int sz = int((sb >> 9u) & 31u);
    int ex = int(edit_brick & 31u);
    int ey = int((edit_brick >> 5u) & 15u);
    int ez = int((edit_brick >> 9u) & 31u);
    int dx = ((sx - ex + 16) & 31) - 16;
    int dy = ((sy - ey + 8) & 15) - 8;
    int dz = ((sz - ez + 16) & 31) - 16;
    return abs(dx) <= radius_bricks
        && abs(dy) <= radius_bricks
        && abs(dz) <= radius_bricks;
}

bool world_cache_query_full(
    ivec3 world_cell, vec3 normal, out vec3 radiance, out float cache_age, out uint cache_stale
) {
    radiance = vec3(0.0);
    cache_age = 0.0;
    cache_stale = 0xFFFFu;
    if (world_cache_slots.length() < world_cache_size) {
        return false;
    }
    uint face = world_cache_face(normal);
    uint start = world_cache_hash1(world_cell, face) & world_cache_mask;
    uint key = world_cache_hash2(world_cell, face);
    for (int p = 0; p < world_cache_max_probes; ++p) {
        uint idx = (start + uint(p)) & world_cache_mask;
        uvec4 hdr = world_cache_slots[idx].w0;
        if (hdr.x == 0u) {
            return false;
        }
        if (hdr.x == key) {
            vec2 rg = unpackHalf2x16(hdr.z);
            vec2 ba = unpackHalf2x16(hdr.w);
            if (ba.y >= 1.0 && !any(isnan(vec3(rg, ba.x))) && !any(isinf(vec3(rg, ba.x)))
                && !isnan(ba.y) && !isinf(ba.y)) {
                radiance = max0(vec3(rg, ba.x));
                cache_age = ba.y;
                cache_stale = hdr.y & world_cache_stale_mask;
                return true;
            }
            return false;
        }
    }
    return false;
}

bool world_cache_query_with_age(
    ivec3 world_cell, vec3 normal, out vec3 radiance, out float cache_age
) {
    uint dummy_stale;
    return world_cache_query_full(world_cell, normal, radiance, cache_age, dummy_stale);
}

bool world_cache_query(ivec3 world_cell, vec3 normal, out vec3 radiance) {
    float dummy_age;
    uint dummy_stale;
    return world_cache_query_full(world_cell, normal, radiance, dummy_age, dummy_stale);
}

#ifdef INCLUDE_UTILITY_CAMERA_MOTION
// Coplanar 2x2 bilinear WorldCache lookup along the two tangent axes of the
// surface face. Rejects stale/buried corner or edge neighbor taps that have
// not been updated alongside the visible center cell so hidden corner voxels
// can never leak ancient ghost radiance onto walls or pillar edges.
bool world_cache_query_bilinear_with_stale(
    vec3 voxel_pos, vec3 normal, out vec3 radiance, out float cache_age, out uint out_stale
) {
    radiance = vec3(0.0);
    cache_age = 0.0;
    out_stale = 0xFFFFu;
    ivec3 center_cell = ivec3(floor(voxel_pos - 0.02 * normal));
    if (!is_inside_voxel_grid(center_cell)) {
        return false;
    }

    vec3 center_rad_f;
    float center_age;
    uint center_stale;
    bool center_ok = world_cache_query_full(
        world_cache_cell_from_voxel(center_cell), normal, center_rad_f, center_age, center_stale
    );
    f16vec3 center_rad_h = f16vec3(min(max0(center_rad_f), vec3(65504.0)));

    uint axis = world_cache_face(normal) >> 1u;
    float u = ((axis == 0u) ? voxel_pos.y : voxel_pos.x) - 0.5;
    float v = ((axis == 2u) ? voxel_pos.y : voxel_pos.z) - 0.5;
    int i0 = int(floor(u));
    int i1 = int(floor(v));
    f16vec2 fuv = f16vec2(u - float(i0), v - float(i1));

    ivec3 base_cell = (axis == 0u)
        ? ivec3(center_cell.x, i0, i1)
        : ((axis == 1u) ? ivec3(i0, center_cell.y, i1) : ivec3(i0, i1, center_cell.z));
    int c_dx = ((axis == 0u) ? center_cell.y : center_cell.x) - i0;
    int c_dy = ((axis == 2u) ? center_cell.y : center_cell.z) - i1;
    int center_k = (c_dx >= 0 && c_dx <= 1 && c_dy >= 0 && c_dy <= 1) ? (c_dx | (c_dy << 1)) : -1;

    f16vec3 rad_sum_h = f16vec3(0.0);
    float age_sum = 0.0;
    float w_sum = 0.0;
    uint max_used_stale = 0u;
    int wc_taps = 4 + int(world_cache_slots.length() == 0u);
    for (int k = 0; k < wc_taps; ++k) {
        int dx = k & 1;
        int dy = k >> 1;
        float fu = float(fuv.x);
        float fv = float(fuv.y);
        float w = (dx == 0 ? (1.0 - fu) : fu) * (dy == 0 ? (1.0 - fv) : fv);
        if (w <= 1e-4) {
            continue;
        }
        ivec3 cell = base_cell + ((axis == 0u)
            ? ivec3(0, dx, dy)
            : ((axis == 1u) ? ivec3(dx, 0, dy) : ivec3(dx, dy, 0)));
        if (!is_inside_voxel_grid(cell)) {
            continue;
        }
        vec3 tap_rad = vec3(0.0);
        float tap_age = 0.0;
        uint tap_stale = 0u;
        bool tap_ok = false;
        if (k == center_k) {
            tap_ok = center_ok;
            tap_rad = vec3(center_rad_h);
            tap_age = center_age;
            tap_stale = center_stale;
        } else {
            tap_ok = world_cache_query_full(
                world_cache_cell_from_voxel(cell), normal, tap_rad, tap_age, tap_stale
            );
            // Reject buried corner / off-pillar neighbor taps that are stale
            // relative to the live center face (or stale without a center hit).
            if (tap_ok && ((center_ok && tap_stale > center_stale + 20u)
                || (!center_ok && tap_stale > 120u))) {
                tap_ok = false;
            }
        }
        if (tap_ok) {
            rad_sum_h += f16vec3(min(w * tap_rad, vec3(65504.0)));
            age_sum += w * tap_age;
            w_sum += w;
            max_used_stale = max(max_used_stale, tap_stale);
        }
    }
    if (w_sum <= 1e-4) {
        return false;
    }
    radiance = vec3(rad_sum_h) / w_sum;
    cache_age = age_sum / w_sum;
    out_stale = max_used_stale;
    return true;
}

bool world_cache_query_bilinear(
    vec3 voxel_pos, vec3 normal, out vec3 radiance, out float cache_age
) {
    uint dummy_stale;
    return world_cache_query_bilinear_with_stale(voxel_pos, normal, radiance, cache_age, dummy_stale);
}
#endif

#ifndef RTGI_WORLD_CACHE_READONLY
void world_cache_deposit(ivec3 world_cell, vec3 normal, vec3 radiance, bool force_reset) {
    if (world_cache_slots.length() < world_cache_size) {
        return;
    }
    if (any(isnan(radiance)) || any(isinf(radiance)) || any(lessThan(radiance, vec3(0.0)))) {
        return;
    }
    uint face = world_cache_face(normal);
    uint start = world_cache_hash1(world_cell, face) & world_cache_mask;
    uint key = world_cache_hash2(world_cell, face);
    uint brick_hi = world_cache_brick_flag | (world_cache_pack_brick(world_cell) << 16u);
    uint oldest_idx = 0u;
    uint oldest_stale = 119u;
    for (int p = 0; p < world_cache_max_probes; ++p) {
        uint idx = (start + uint(p)) & world_cache_mask;
        uint existing = world_cache_slots[idx].w0.x;
        if (existing != key) {
            if (existing != 0u) {
                uint st = world_cache_slots[idx].w0.y & world_cache_stale_mask;
                if (st > oldest_stale) {
                    oldest_stale = st;
                    oldest_idx = idx;
                }
                continue;
            }
            uint prev = atomicCompSwap(world_cache_slots[idx].w0.x, 0u, key);
            if (prev != 0u && prev != key) {
                continue;
            }
        }
        if ((world_cache_slots[idx].w0.y & world_cache_brick_flag) == 0u) {
            atomicOr(world_cache_slots[idx].w0.y, brick_hi);
        }
        if (force_reset) {
            atomicOr(world_cache_slots[idx].w1.w, world_cache_reset_bit);
        }
        uint prev_cnt = atomicAdd(world_cache_slots[idx].w1.w, 1u) & world_cache_count_mask;
        if (prev_cnt < world_cache_max_frame_samples) {
            uvec3 q = uvec3(round(clamp(radiance, vec3(0.0), vec3(64.0)) * world_cache_fp_scale));
            atomicAdd(world_cache_slots[idx].w1.x, q.r);
            atomicAdd(world_cache_slots[idx].w1.y, q.g);
            atomicAdd(world_cache_slots[idx].w1.z, q.b);
        }
        return;
    }

    // All 4 probe slots occupied: reclaim stalest unused entry (LRU) cleanly.
    if (oldest_stale >= 120u) {
        uint prev_key = world_cache_slots[oldest_idx].w0.x;
        if (atomicCompSwap(world_cache_slots[oldest_idx].w0.x, prev_key, key) == prev_key) {
            world_cache_slots[oldest_idx].w0.y = brick_hi;
            world_cache_slots[oldest_idx].w0.z = 0u;
            world_cache_slots[oldest_idx].w0.w = 0u;
            world_cache_slots[oldest_idx].w1 = uvec4(0u);
            uvec3 q = uvec3(round(clamp(radiance, vec3(0.0), vec3(64.0)) * world_cache_fp_scale));
            atomicAdd(world_cache_slots[oldest_idx].w1.x, q.r);
            atomicAdd(world_cache_slots[oldest_idx].w1.y, q.g);
            atomicAdd(world_cache_slots[oldest_idx].w1.z, q.b);
            atomicAdd(world_cache_slots[oldest_idx].w1.w, 1u | world_cache_reset_bit);
        }
    }
}

void world_cache_invalidate_face(ivec3 world_cell, uint face, bool clear_rad) {
    if (world_cache_slots.length() < world_cache_size) {
        return;
    }
    uint start = world_cache_hash1(world_cell, face) & world_cache_mask;
    uint key = world_cache_hash2(world_cell, face);
    for (int p = 0; p < world_cache_max_probes; ++p) {
        uint idx = (start + uint(p)) & world_cache_mask;
        uint existing = world_cache_slots[idx].w0.x;
        if (existing == 0u) {
            return;
        }
        if (existing == key) {
            // Arm frame-1 reset in resolve pass. When an emitter is removed,
            // zero cached radiance immediately to break grass<->wall WorldCache
            // feedback loops; for non-emitter edits keep radiance at age=1.0
            // to avoid 1-frame black flashes.
            atomicOr(world_cache_slots[idx].w1.w, world_cache_reset_bit);
            if (clear_rad) {
                world_cache_slots[idx].w0.z = 0u;
                world_cache_slots[idx].w0.w = 0u;
            } else {
                vec2 ba = unpackHalf2x16(world_cache_slots[idx].w0.w);
                if (!isnan(ba.x) && !isinf(ba.x)) {
                    world_cache_slots[idx].w0.w = packHalf2x16(vec2(max0(ba.x), 1.0));
                }
            }
            return;
        }
    }
}

// Invalidate all 6 faces of an edited block plus the 6 inward-facing neighbor
// faces directly adjacent to it (instant 1-frame GI/reflection response on
// broken blocks, opened doors, or placed/removed torches). When an emitter is
// broken, also clear radiance on the 1-block ring around it so off-axis faces
// cannot sustain a stale bounce echo.
// Broadcast an emitter or geometry edit into the control slot (index 65536)
// so deferred1_f (rtgi_world_cache_resolve.csh) evicts stale off-screen slots
// and force-resets live slots across the full light/room influence radius
// (+/-24 blocks for emitters, +/-16 blocks for geometry) in 0.000 ms extra cost.
void world_cache_broadcast_edit(ivec3 world_cell, bool emitter_edit, int frame_counter) {
    if (world_cache_slots.length() <= world_cache_size) {
        return;
    }
    uint brick = world_cache_pack_brick(world_cell);
    uint stamp = uint(frame_counter) + 1u;
    if (emitter_edit) {
        world_cache_slots[world_cache_size].w0.x = brick;
        world_cache_slots[world_cache_size].w0.y = stamp;
    } else {
        world_cache_slots[world_cache_size].w1.x = brick;
        world_cache_slots[world_cache_size].w1.y = stamp;
    }
}

void world_cache_invalidate_neighborhood(ivec3 world_cell, bool emitter_edit, int frame_counter) {
    world_cache_broadcast_edit(world_cell, emitter_edit, frame_counter);
    const ivec3 dirs[6] = ivec3[6](
        ivec3(-1, 0, 0), ivec3(1, 0, 0),
        ivec3(0, -1, 0), ivec3(0, 1, 0),
        ivec3(0, 0, -1), ivec3(0, 0, 1)
    );
    int n_faces = 6 + int(world_cache_slots.length() == 0u);
    for (int f = 0; f < n_faces; ++f) {
        uint uf = uint(f);
        world_cache_invalidate_face(world_cell, uf, emitter_edit);
        world_cache_invalidate_face(world_cell + dirs[f], uf ^ 1u, emitter_edit);
    }
    if (emitter_edit) {
        // Clear all 6 faces across the 3x3x3 neighborhood around a removed/edited
        // emitter immediately before deferred1_a runs on this frame.
        int n27 = 27 + int(world_cache_slots.length() == 0u);
        for (int ci = 0; ci < n27; ++ci) {
            ivec3 off = ivec3((ci % 3) - 1, ((ci / 3) % 3) - 1, (ci / 9) - 1);
            if (off == ivec3(0)) {
                continue;
            }
            ivec3 nc = world_cell + off;
            for (int f = 0; f < n_faces; ++f) {
                world_cache_invalidate_face(nc, uint(f), true);
            }
        }
    }
}
#endif

#endif
