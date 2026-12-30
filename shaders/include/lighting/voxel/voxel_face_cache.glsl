#ifndef INCLUDE_LIGHTING_VOXEL_FACE_CACHE
#define INCLUDE_LIGHTING_VOXEL_FACE_CACHE

#include "/include/utility/color.glsl"
#include "/include/utility/random.glsl"
#include "/include/lighting/voxel/voxel_constants.glsl"

// World-space face-oriented persistent geometry & block-atlas cache stored in
// Iris SSBO bufferObject.7 (131072 slots x 32 B = 4.00 MiB, 0 custom images).
//
// Serves two purposes from a single cache line:
//  1. Phase 1: Persistent geometry retention for thick -Y ceilings and behind-
//     camera walls skipped by Sodium directional shadow culling & frustum
//     culling. Re-injected into voxel_img / voxel_shape_img before RTGI and RT
//     reflections, with frame-1 depthtex1 frustum eviction of broken blocks.
//  2. Phase 2/3: Per-face block texture atlas UV rect, RGB565 biome/vertex
//     tint, and exact 3-bit dihedral (D4) tangent UV orientation for crisp
//     textured voxel RT reflections.
//
// 32-byte std430 slot:
//   w0.x = non-zero 32-bit key checksum (0u == empty slot)
//   w0.y = modular world_cell + face:
//            bits  0..9  : world_cell.x & 0x3FF (10b, +/-512 around camera)
//            bits 10..18 : world_cell.y & 0x1FF ( 9b, +/-256 around camera)
//            bits 19..28 : world_cell.z & 0x3FF (10b, +/-512 around camera)
//            bits 29..31 : face_0_5 (0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z)
//   w0.z = packed_voxel (32-bit voxel_img payload)
//   w0.w = packed_shape (32-bit voxel_shape_img payload; 0u for cubes/fixed)
//   w1.x = packUnorm2x16(tile_min_uv)
//   w1.y = packHalf2x16(tile_extent_uv)
//   w1.z = tint_and_meta:
//            bits  0..15 : RGB565 sRGB biome/vertex tint (5R + 6G + 5B)
//            bits 16..18 : 3-bit D4 UV orientation (b0=flip_u, b1=flip_v, b2=swap_uv)
//            bits 19..20 : source priority (1=shadow, 2=gbuffer)
//            bit  21     : has_valid_atlas_uv
//            bits 22..25 : quantized PBR roughness (0..15 -> 0.0..1.0)
//            bit  26     : PBR metallic flag
//            bits 27..30 : quantized LabPBR/OldPBR emission (0..15 -> 0.0..1.0)
//            bit  31     : has_valid_pbr_meta
//   w1.w = state:
//            bits  0..15 : stale_frames (reset to 0 on write, evicted >= 900)
//            bit  31     : seen_this_frame (set on write, cleared by reinject pass)

#if defined RTGI_WORLD_CACHE || defined PT_REFLECTIONS
#define VOXEL_FACE_CACHE_ACTIVE
#endif

const uint voxel_face_cache_size = 262144u;
const uint voxel_face_cache_mask = voxel_face_cache_size - 1u;
const int voxel_face_cache_max_probes = 4;
const uint voxel_face_cache_seen_bit = 1u << 31u;
const int voxel_face_cache_radius = min(int(RT_CLIPMAP_SIZE) >> 1, max(int(PT_REFL_DISTANCE), int(rt_primary_max_distance)));

// Isotropic cutout foliage/plants/grates share one texture across all faces:
// collapsing them to canonical face 0u cuts jungle cache occupancy by ~5-6x
// and guarantees hanging vines/leaves are textured from both sides & edges.
bool voxel_face_is_isotropic_cutout(uint block_id, uint shape_class) {
    return shape_class == VOXEL_SHAPE_PLANT
        || block_id == 5u
        || block_id == 14u
        || block_id == 15u
        || (block_id >= 2u && block_id <= 4u)
        || block_id == 31u
        || block_id == 126u;
}

struct VoxelFaceSlot {
    uvec4 w0;
    uvec4 w1;
};

struct VoxelFaceEntry {
    uint packed_voxel;
    uint packed_shape;
    vec2 tile_min_uv;
    vec2 tile_extent_uv;
    vec3 tint_srgb;
    uint uv_orient;
    bool has_atlas_uv;
    uint pbr_meta; // bits 0..3: rough4, bit 4: metal, bits 5..8: emiss4, bit 9: valid
};

#ifdef VOXEL_FACE_CACHE_ACTIVE
#ifdef VOXEL_FACE_CACHE_READONLY
layout(std430, binding = 7) readonly buffer VoxelFaceCacheBuffer {
    VoxelFaceSlot voxel_face_slots[];
};
#else
layout(std430, binding = 7) buffer VoxelFaceCacheBuffer {
    VoxelFaceSlot voxel_face_slots[];
};
#endif

#ifndef INCLUDE_UTILITY_CAMERA_MOTION
uniform ivec3 cameraPositionInt;
#endif

ivec3 voxel_face_camera_int() {
    bool has_split = cameraPositionInt != ivec3(0) || cameraPositionFract != vec3(0.0);
    return has_split ? cameraPositionInt : ivec3(floor(cameraPosition));
}

ivec3 voxel_face_world_cell_from_voxel(ivec3 voxel_cell) {
    return voxel_cell + voxel_face_camera_int() - (rt_voxel_size >> 1);
}

uint voxel_face_from_normal(vec3 n) {
    vec3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return n.x >= 0.0 ? 1u : 0u;
    }
    if (a.y >= a.z) {
        return n.y >= 0.0 ? 3u : 2u;
    }
    return n.z >= 0.0 ? 5u : 4u;
}

vec3 voxel_face_normal(uint face) {
    if (face == 0u) return vec3(-1.0,  0.0,  0.0);
    if (face == 1u) return vec3( 1.0,  0.0,  0.0);
    if (face == 2u) return vec3( 0.0, -1.0,  0.0);
    if (face == 3u) return vec3( 0.0,  1.0,  0.0);
    if (face == 4u) return vec3( 0.0,  0.0, -1.0);
    return vec3(0.0, 0.0, 1.0);
}

// Canonical Minecraft face tangent basis (T_u = +U, T_v = +V downward on sides).
void voxel_face_basis(uint face, out vec3 tu, out vec3 tv) {
    if (face == 0u) {        // -X (West)
        tu = vec3( 0.0,  0.0,  1.0);
        tv = vec3( 0.0, -1.0,  0.0);
    } else if (face == 1u) { // +X (East)
        tu = vec3( 0.0,  0.0, -1.0);
        tv = vec3( 0.0, -1.0,  0.0);
    } else if (face == 2u) { // -Y (Bottom)
        tu = vec3( 1.0,  0.0,  0.0);
        tv = vec3( 0.0,  0.0, -1.0);
    } else if (face == 3u) { // +Y (Top)
        tu = vec3( 1.0,  0.0,  0.0);
        tv = vec3( 0.0,  0.0,  1.0);
    } else if (face == 4u) { // -Z (North)
        tu = vec3(-1.0,  0.0,  0.0);
        tv = vec3( 0.0, -1.0,  0.0);
    } else {                 // +Z (South)
        tu = vec3( 1.0,  0.0,  0.0);
        tv = vec3( 0.0, -1.0,  0.0);
    }
}

// Exact 3-bit dihedral (D4) UV orientation from world-space TBN tangent (+U)
// and bitangent (+V) vectors.
uint voxel_face_encode_orient(uint face, vec3 world_t, vec3 world_b) {
    vec3 tu, tv;
    voxel_face_basis(face, tu, tv);
    float dt_u = dot(world_t, tu);
    float dt_v = dot(world_t, tv);
    bool swap_uv = abs(dt_v) > abs(dt_u);
    bool flip_u = swap_uv ? (dt_v < 0.0) : (dt_u < 0.0);
    bool flip_v = swap_uv ? (dot(world_b, tu) < 0.0) : (dot(world_b, tv) < 0.0);
    return (flip_u ? 1u : 0u) | (flip_v ? 2u : 0u) | (swap_uv ? 4u : 0u);
}

// Map local hit coordinate in [0, 1]^3 on face_0_5 through D4 orientation
// into the block texture atlas tile [tile_min, tile_min + tile_extent].
vec2 voxel_face_map_uv(
    vec3 hit_local, uint face, uint orient, vec2 tile_min, vec2 tile_extent
) {
    vec3 tu, tv;
    voxel_face_basis(face, tu, tv);
    vec3 centered = hit_local - vec3(0.5);
    float cu = clamp01(dot(centered, tu) + 0.5);
    float cv = clamp01(dot(centered, tv) + 0.5);
    bool swap_uv = (orient & 4u) != 0u;
    float u = swap_uv ? cv : cu;
    float v = swap_uv ? cu : cv;
    if ((orient & 1u) != 0u) u = 1.0 - u;
    if ((orient & 2u) != 0u) v = 1.0 - v;
    // Clamp slightly inward to avoid bleeding across neighboring atlas tiles.
    vec2 inset = tile_extent * 0.015625;
    return tile_min + clamp(vec2(u, v) * tile_extent, inset, max(tile_extent - inset, vec2(0.0)));
}

uint voxel_face_pack_rgb565(vec3 srgb) {
    vec3 c = clamp01(srgb);
    uint r = uint(c.r * 31.0 + 0.5);
    uint g = uint(c.g * 63.0 + 0.5);
    uint b = uint(c.b * 31.0 + 0.5);
    return r | (g << 5u) | (b << 11u);
}

vec3 voxel_face_unpack_rgb565(uint p) {
    return vec3(
        float(p & 0x1Fu) * (1.0 / 31.0),
        float((p >> 5u) & 0x3Fu) * (1.0 / 63.0),
        float((p >> 11u) & 0x1Fu) * (1.0 / 31.0)
    );
}

uint voxel_face_pack_coord_face(ivec3 wcell, uint face) {
    return (uint(wcell.x) & 0x3FFu)
        | ((uint(wcell.y) & 0x1FFu) << 10u)
        | ((uint(wcell.z) & 0x3FFu) << 19u)
        | ((face & 7u) << 29u);
}

ivec3 voxel_face_reconstruct_cell(uint packed_cf, ivec3 cam_int, out uint face) {
    face = (packed_cf >> 29u) & 7u;
    int sx = int(packed_cf & 0x3FFu);
    int sy = int((packed_cf >> 10u) & 0x1FFu);
    int sz = int((packed_cf >> 19u) & 0x3FFu);
    int dx = ((sx - cam_int.x + 512) & 1023) - 512;
    int dy = ((sy - cam_int.y + 256) & 511) - 256;
    int dz = ((sz - cam_int.z + 512) & 1023) - 512;
    return cam_int + ivec3(dx, dy, dz);
}

uint voxel_face_hash1(ivec3 wcell, uint face) {
    uint h = lowbias32(uint(wcell.x) ^ 0x9e3779b9u);
    h = lowbias32(h ^ (uint(wcell.y) * 0x85ebca6bu));
    h = lowbias32(h ^ (uint(wcell.z) * 0xc2b2ae35u));
    h = lowbias32(h ^ ((face & 7u) * 0x27d4eb2du));
    return h;
}

uint voxel_face_hash2(ivec3 wcell, uint face) {
    uint h = lowbias32(uint(wcell.z) ^ 0x517cc1b7u);
    h = lowbias32(h ^ (uint(wcell.x) * 0x27d4eb2du));
    h = lowbias32(h ^ (uint(wcell.y) * 0x9e3779b9u));
    h = lowbias32(h ^ (((face & 7u) + 1u) * 0x85ebca6bu));
    return h | 1u;
}

bool voxel_face_cache_query(ivec3 world_cell, uint face, out VoxelFaceEntry entry) {
    entry.packed_voxel = 0u;
    entry.packed_shape = 0u;
    entry.tile_min_uv = vec2(0.0);
    entry.tile_extent_uv = vec2(0.0);
    entry.tint_srgb = vec3(1.0);
    entry.uv_orient = 0u;
    entry.has_atlas_uv = false;
    entry.pbr_meta = 0u;

    if (voxel_face_slots.length() < voxel_face_cache_size) {
        return false;
    }

    uint start = voxel_face_hash1(world_cell, face) & voxel_face_cache_mask;
    uint key = voxel_face_hash2(world_cell, face);
    for (int p = 0; p < voxel_face_cache_max_probes; ++p) {
        uint idx = (start + uint(p)) & voxel_face_cache_mask;
        uvec4 w0 = voxel_face_slots[idx].w0;
        if (w0.x == 0u) {
            return false;
        }
        if (w0.x == key) {
            uvec4 w1 = voxel_face_slots[idx].w1;
            entry.packed_voxel = w0.z;
            entry.packed_shape = w0.w;
            entry.tile_min_uv = unpackUnorm2x16(w1.x);
            entry.tile_extent_uv = unpackHalf2x16(w1.y);
            entry.tint_srgb = voxel_face_unpack_rgb565(w1.z);
            entry.uv_orient = (w1.z >> 16u) & 7u;
            entry.has_atlas_uv = ((w1.z >> 21u) & 1u) != 0u
                && all(greaterThan(entry.tile_extent_uv, vec2(1e-5)))
                && !any(isnan(entry.tile_extent_uv))
                && !any(isinf(entry.tile_extent_uv));
            entry.pbr_meta = (w1.z >> 22u) & 0x3FFu;
            return true;
        }
    }
    return false;
}

#ifndef VOXEL_FACE_CACHE_READONLY
// Read-only freshness check for shadow pass: skips tangent matrix transforms,
// UV orientation encoding, and SSBO atomic writes when the exact voxel/shape
// is already cached and well below the 60-frame LRU reclaim threshold.
bool voxel_face_cache_is_fresh_shadow(
    ivec3 voxel_cell,
    uint face,
    uint packed_voxel,
    uint packed_shape
) {
    if (voxel_face_slots.length() < voxel_face_cache_size) {
        return true;
    }
    ivec3 world_cell = voxel_face_world_cell_from_voxel(voxel_cell);
    uint start = voxel_face_hash1(world_cell, face) & voxel_face_cache_mask;
    uint key = voxel_face_hash2(world_cell, face);
    for (int p = 0; p < voxel_face_cache_max_probes; ++p) {
        uint idx = (start + uint(p)) & voxel_face_cache_mask;
        uint existing = voxel_face_slots[idx].w0.x;
        if (existing == 0u) {
            return false;
        }
        if (existing == key) {
            uint prev_voxel = voxel_face_slots[idx].w0.z;
            bool same_geom = prev_voxel == packed_voxel
                && (packed_shape == 0u || voxel_face_slots[idx].w0.w != 0u);
            if (!same_geom) {
                return false;
            }
            uint st = voxel_face_slots[idx].w1.w;
            return (st & voxel_face_cache_seen_bit) != 0u || (st & 0xFFFFu) < 24u;
        }
    }
    return false;
}

void voxel_face_cache_deposit(
    ivec3 voxel_cell,
    uint face,
    uint packed_voxel,
    uint packed_shape,
    vec2 tile_min_uv,
    vec2 tile_extent_uv,
    vec3 tint_srgb,
    uint uv_orient,
    uint source_prio,
    bool has_atlas_uv
) {
    if (packed_voxel == 0u || voxel_face_slots.length() < voxel_face_cache_size) {
        return;
    }
    ivec3 delta_center = voxel_cell - (rt_voxel_size >> 1);
    if (max_of(abs(delta_center)) > voxel_face_cache_radius) {
        return;
    }

    ivec3 world_cell = voxel_face_world_cell_from_voxel(voxel_cell);
    uint start = voxel_face_hash1(world_cell, face) & voxel_face_cache_mask;
    uint key = voxel_face_hash2(world_cell, face);
    uint meta = voxel_face_pack_rgb565(tint_srgb)
        | ((uv_orient & 7u) << 16u)
        | ((source_prio & 3u) << 19u)
        | (has_atlas_uv ? (1u << 21u) : 0u);
    uint min_p = packUnorm2x16(clamp01(tile_min_uv));
    uint ext_p = packHalf2x16(max0(tile_extent_uv));
    // Deterministic 15-bit per-frame quad rank packed into w1.w bits 16..30:
    //   bits 29..30 : source_prio (2=gbuffer > 1=shadow)
    //   bits 22..28 : tile perimeter (larger sub-quad beats smaller sub-quad on stairs)
    //   bits 16..21 : deterministic min_p tie-breaker
    // atomicMax on w1.w ensures the exact same sub-quad wins every frame -> 0 Z-fighting!
    uint perim7 = has_atlas_uv
        ? min(uint((tile_extent_uv.x + tile_extent_uv.y) * 8192.0 + 0.5), 127u)
        : 0u;
    uint tie6 = (min_p ^ (min_p >> 16u)) & 0x3Fu;
    uint quad_rank = ((source_prio & 3u) << 13u) | (perim7 << 6u) | tie6;
    uint desired_state = voxel_face_cache_seen_bit | (quad_rank << 16u);

    uint oldest_idx = 0u;
    uint oldest_stale = 59u;
    for (int p = 0; p < voxel_face_cache_max_probes; ++p) {
        uint idx = (start + uint(p)) & voxel_face_cache_mask;
        uint existing = voxel_face_slots[idx].w0.x;
        if (existing != key) {
            if (existing != 0u) {
                uint st = voxel_face_slots[idx].w1.w;
                if ((st & voxel_face_cache_seen_bit) == 0u && (st & 0xFFFFu) > oldest_stale) {
                    oldest_stale = st & 0xFFFFu;
                    oldest_idx = idx;
                }
                continue;
            }
            uint prev = atomicCompSwap(voxel_face_slots[idx].w0.x, 0u, key);
            if (prev != 0u && prev != key) {
                continue;
            }
            // Newly claimed slot: write geometry & atlas metadata cleanly.
            // Leave auto-AABB bit-31 shapes at 0u for opaque passes so
            // deferred_a (voxel_face_reinject) writes the authoritative
            // converged 4-vertex voxel_shape_img once without triggering a
            // spurious frame-0 geom_changed invalidation.
#ifdef PROGRAM_GBUFFERS_WATER
            uint init_shape = packed_shape;
#else
            uint init_shape = ((packed_shape & (1u << 31u)) != 0u) ? 0u : packed_shape;
#endif
            voxel_face_slots[idx].w0.y = voxel_face_pack_coord_face(world_cell, face);
            voxel_face_slots[idx].w0.z = packed_voxel;
            voxel_face_slots[idx].w0.w = init_shape;
            voxel_face_slots[idx].w1 = uvec4(min_p, ext_p, meta, desired_state);
            return;
        }

        // Existing matching slot: fast-skip if a higher-or-equal rank quad
        // already won this frame, or if shadow pass sees a matching gbuffer slot.
        uint cur_state = voxel_face_slots[idx].w1.w;
        uint prev_voxel = voxel_face_slots[idx].w0.z;
        bool same_geom = prev_voxel == packed_voxel
            && (packed_shape == 0u || voxel_face_slots[idx].w0.w != 0u);
        if (same_geom && cur_state >= desired_state) {
            return;
        }
        if (same_geom && source_prio == 1u && (((voxel_face_slots[idx].w1.z >> 19u) & 3u) == 2u)) {
            atomicMax(voxel_face_slots[idx].w1.w, desired_state);
            return;
        }

        // Always keep voxel/shape up to date, and guard atlas UV writes with
        // atomicMax(w1.w, desired_state) so multi-quad blocks (stairs, slabs,
        // ladders) pick the exact same sub-quad deterministically every frame.
        // Never overwrite an already-converged w0.w with Vertex 0's partial
        // auto-AABB shape (deferred_a owns syncing converged voxel_shape_img).
        voxel_face_slots[idx].w0.y = voxel_face_pack_coord_face(world_cell, face);
        if (packed_voxel > prev_voxel) {
            voxel_face_slots[idx].w0.z = packed_voxel;
        }
        if (packed_shape != 0u && voxel_face_slots[idx].w0.w == 0u
            && ((packed_shape & (1u << 31u)) == 0u)) {
            voxel_face_slots[idx].w0.w = packed_shape;
        }
        uint prev_state = atomicMax(voxel_face_slots[idx].w1.w, desired_state);
        if (prev_state < desired_state) {
            uint keep_pbr = ((prev_voxel >> 24u) == (packed_voxel >> 24u))
                ? (voxel_face_slots[idx].w1.z & 0xFFC00000u)
                : 0u;
            voxel_face_slots[idx].w1.x = min_p;
            voxel_face_slots[idx].w1.y = ext_p;
            voxel_face_slots[idx].w1.z = meta | keep_pbr;
        }
        return;
    }

    // All 4 probe slots occupied: reclaim the stalest unseen slot (LRU) so
    // dense builds never starve fresh visible faces.
    if (oldest_stale >= 60u) {
        voxel_face_slots[oldest_idx].w0.x = key;
        voxel_face_slots[oldest_idx].w0.y = voxel_face_pack_coord_face(world_cell, face);
        voxel_face_slots[oldest_idx].w0.z = packed_voxel;
        voxel_face_slots[oldest_idx].w0.w = packed_shape;
        voxel_face_slots[oldest_idx].w1 = uvec4(min_p, ext_p, meta, desired_state);
    }
}
#endif // VOXEL_FACE_CACHE_READONLY

#endif // VOXEL_FACE_CACHE_ACTIVE

#endif // INCLUDE_LIGHTING_VOXEL_FACE_CACHE
