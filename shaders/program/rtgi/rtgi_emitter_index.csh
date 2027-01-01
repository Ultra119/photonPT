#include "/include/global.glsl"

uniform vec3 cameraPosition;
#include "/include/lighting/voxel/emitter_index_layout.glsl"

#if !defined RTGI_EMITTER_SAMPLING || EMITTER_BUILD_LEVEL > EMITTER_ROOT_LEVEL
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}
#else
layout(local_size_x = 64) in;

#if EMITTER_BUILD_LEVEL == 0

#if RT_CLIPMAP_SIZE == 64
const ivec3 workGroups = ivec3(8, 8, 8);
#elif RT_CLIPMAP_SIZE == 96
const ivec3 workGroups = ivec3(12, 12, 12);
#elif RT_CLIPMAP_SIZE == 128
const ivec3 workGroups = ivec3(16, 16, 16);
#elif RT_CLIPMAP_SIZE == 192
const ivec3 workGroups = ivec3(24, 16, 24);
#elif RT_CLIPMAP_SIZE == 384
const ivec3 workGroups = ivec3(48, 16, 48);
#elif RT_CLIPMAP_SIZE == 512
const ivec3 workGroups = ivec3(64, 16, 64);
#else
const ivec3 workGroups = ivec3(32, 16, 32);
#endif

layout(r32ui) readonly uniform uimage2D rtgi_emitter_marks_img;
layout(r32ui) readonly uniform uimage3D voxel_img;
layout(std430, binding = 4) writeonly buffer RtgiEmitterIndexBuffer {
    uint rtgi_emitter_index_buf[];
};
shared uint membership[512];
shared uint word_counts[16];
shared uint word_flux[16];

// True when all 6 flush faces are buried by adjacent cubes or emitter boxes
// (matches voxel_occludes_emitter_face in rtgi_emitters.glsl).
bool emitter_cell_buried(ivec3 cell, EmitterBox box) {
    if (!emitter_box_is_full_cube(box)) {
        return false;
    }
    const ivec3 offs[6] = ivec3[6](
        ivec3(1, 0, 0), ivec3(-1, 0, 0),
        ivec3(0, 1, 0), ivec3(0, -1, 0),
        ivec3(0, 0, 1), ivec3(0, 0, -1)
    );
    const float flush_eps = 0.03;
    for (int i = 0; i < 6; ++i) {
        int axis = i >> 1;
        float side = (i & 1) == 0 ? 1.0 : -1.0;
        bool flush = side < 0.0 ? (box.lo[axis] <= flush_eps) : (box.hi[axis] >= 1.0 - flush_eps);
        if (!flush) {
            return false;
        }
        ivec3 nb = cell + offs[i];
        if (!is_inside_voxel_grid(nb)) {
            return false;
        }
        uint p = imageLoad(voxel_img, nb).r;
        uint bid = voxel_block_id(p);
        if (bid <= 5u || bid == 14u || bid == 15u || bid == 31u || bid == 58u
            || bid == 80u || bid == 102u || bid == 126u || bid == 127u
            || (81u <= bid && bid <= 96u)
            || voxel_thin_plant_emitter(bid)) {
            return false;
        }
        if ((p >> 31u) != 0u) {
            EmitterBox nbox = voxel_emitter_box_from_payload(p);
            bool touches = side < 0.0 ? (nbox.hi[axis] >= 1.0 - flush_eps) : (nbox.lo[axis] <= flush_eps);
            int u = (axis + 1) % 3;
            int v = (axis + 2) % 3;
            if (!touches
                || nbox.lo[u] > box.lo[u] || nbox.hi[u] < box.hi[u]
                || nbox.lo[v] > box.lo[v] || nbox.hi[v] < box.hi[v]) {
                return false;
            }
        } else {
            uint shape = (p >> 19u) & 15u;
            if (shape != VOXEL_SHAPE_CUBE) {
                return false;
            }
        }
    }
    return true;
}

void main() {
    ivec3 leaf = ivec3(gl_WorkGroupID);
    int lane = int(gl_LocalInvocationIndex);
    int leaf_index = emitter_flatten(leaf, emitter_leaf_size);
    int count_word = emitter_level_offset(0) + leaf_index;
    // Use imageLoad rather than texelFetch so deferred_a always sees vertex-stage
    // imageAtomicOr/CompSwap writes to rtgi_emitter_marks_img and voxel_img.
    if ((imageLoad(rtgi_emitter_marks_img, emitter_mark_texel(leaf)).r & 1u) == 0u) {
        if (lane == 0) {
            rtgi_emitter_index_buf[count_word] = 0u;
        }
        return;
    }

    // Scan the finalized records of a marked leaf, with adjacent lanes
    // reading adjacent X coordinates. Marks are conservative.
    ivec3 first = leaf * 8;
#ifdef HAS_SUBGROUP
    if (gl_SubgroupSize == 32u) {
        uint sg = uint(lane) >> 5u;
        uint sg_count = 0u;
        uint sg_flux = 0u;
        for (int z = 0; z < 8; ++z) {
            ivec3 cell = first + ivec3(lane & 7, lane >> 3, z);
            uint payload = imageLoad(voxel_img, cell).r;
            bool member = emitter_index_member(payload);
            if (member) {
                EmitterBox box = voxel_emitter_box_from_payload(payload);
                if (emitter_cell_buried(cell, box)) {
                    member = false;
                }
            }
            uint flux = member ? emitter_index_flux_weight(voxel_block_id(payload)) : 0u;
            uint mask = subgroupBallot(member).x;
            uint z_flux = subgroupAdd(flux);
            if (gl_SubgroupInvocationID == 0u) {
                int word = leaf_index * emitter_mask_words + z * 2 + int(sg);
                rtgi_emitter_index_buf[word] = mask;
                sg_count += uint(bitCount(mask));
                sg_flux += z_flux;
            }
        }
        if (gl_SubgroupInvocationID == 0u) {
            word_counts[sg] = sg_count;
            word_flux[sg] = sg_flux;
        }
        barrier();
        if (lane == 0) {
            rtgi_emitter_index_buf[count_word] = emitter_pack_leaf_meta(
                word_counts[0] + word_counts[1],
                word_flux[0] + word_flux[1]
            );
        }
        return;
    }
#endif
    for (int z = 0; z < 8; ++z) {
        ivec3 cell = first + ivec3(lane & 7, lane >> 3, z);
        uint payload = imageLoad(voxel_img, cell).r;
        bool member = emitter_index_member(payload);
        if (member) {
            EmitterBox box = voxel_emitter_box_from_payload(payload);
            if (emitter_cell_buried(cell, box)) {
                member = false;
            }
        }
        membership[z * 64 + lane] = member
            ? emitter_index_flux_weight(voxel_block_id(payload))
            : 0u;
    }
    barrier();

    if (lane < emitter_mask_words) {
        uint mask = 0u;
        uint flux = 0u;
        for (int bit = 0; bit < 32; ++bit) {
            uint w = membership[32 * lane + bit];
            if (w != 0u) {
                mask |= 1u << bit;
                flux += w;
            }
        }
        int word = leaf_index * emitter_mask_words + lane;
        rtgi_emitter_index_buf[word] = mask;
        word_counts[lane] = uint(bitCount(mask));
        word_flux[lane] = flux;
    }
    barrier();

    if (lane == 0) {
        uint count = 0u;
        uint flux = 0u;
        for (int word = 0; word < emitter_mask_words; ++word) {
            count += word_counts[word];
            flux += word_flux[word];
        }
        rtgi_emitter_index_buf[count_word] = emitter_pack_leaf_meta(count, flux);
    }
}

#else

// Literal dispatches cover the largest size at each level. A pass reads
// only its child level and overwrites every count at its own level.
#if EMITTER_BUILD_LEVEL == 1
const ivec3 workGroups = ivec3(128, 1, 1);
#elif EMITTER_BUILD_LEVEL == 2
const ivec3 workGroups = ivec3(16, 1, 1);
#elif EMITTER_BUILD_LEVEL == 3
const ivec3 workGroups = ivec3(2, 1, 1);
#else
const ivec3 workGroups = ivec3(1, 1, 1);
#endif

layout(std430, binding = 4) buffer RtgiEmitterIndexBuffer {
    uint rtgi_emitter_index_buf[];
};
#if (EMITTER_BUILD_LEVEL == 1 || EMITTER_BUILD_LEVEL == 2) && INFO >= 4
layout(r32ui) uniform uimage2D rtgi_emitter_marks_img;
#endif

void main() {
    const int level = EMITTER_BUILD_LEVEL;
    int index = int(gl_GlobalInvocationID.x);
    if (index >= emitter_level_count(level)) {
        return;
    }

    ivec3 child_size = emitter_level_size(level - 1);
    ivec3 first = 2 * emitter_unflatten(index, emitter_level_size(level));
    int child_offset = emitter_level_offset(level - 1);
    uint count = 0u;
#if (EMITTER_BUILD_LEVEL == 1 || EMITTER_BUILD_LEVEL == 2) && INFO >= 4
    bool all_empty = true;
#endif
    for (int i = 0; i < 8; ++i) {
        ivec3 child = first + ivec3(i & 1, (i >> 1) & 1, i >> 2);
        if (all(lessThan(child, child_size))) {
            int word = child_offset + emitter_flatten(child, child_size);
#if EMITTER_BUILD_LEVEL == 1
            count += emitter_leaf_flux_from_word(rtgi_emitter_index_buf[word]);
#else
            count += rtgi_emitter_index_buf[word];
#endif
#if EMITTER_BUILD_LEVEL == 1 && INFO >= 4
            if ((imageLoad(rtgi_emitter_marks_img, emitter_mark_texel(child)).r & 0xFF00u) != 0u) {
                all_empty = false;
            }
#elif EMITTER_BUILD_LEVEL == 2 && INFO >= 4
            if ((imageLoad(rtgi_emitter_marks_img, emitter_mark_texel(child * 2)).r & (1u << 16u)) == 0u) {
                all_empty = false;
            }
#endif
        } else {
#if (EMITTER_BUILD_LEVEL == 1 || EMITTER_BUILD_LEVEL == 2) && INFO >= 4
            all_empty = false;
#endif
        }
    }
    int word = child_offset + emitter_level_count(level - 1) + index;
    rtgi_emitter_index_buf[word] = count;
#if EMITTER_BUILD_LEVEL == 1 && INFO >= 4
    // Stamp bit 16 on all 8 child 8x8x8 bricks when the entire 16x16x16 super-brick is empty.
    if (all_empty) {
        for (int i = 0; i < 8; ++i) {
            ivec3 child = first + ivec3(i & 1, (i >> 1) & 1, i >> 2);
            imageStore(rtgi_emitter_marks_img, emitter_mark_texel(child), uvec4(1u << 16u));
        }
    }
#elif EMITTER_BUILD_LEVEL == 2 && INFO >= 4
    // Stamp bit 17 on all 64 child 8x8x8 bricks when the entire 32x32x32 mega-brick is empty.
    if (all_empty) {
        ivec3 leaf_base = first * 2;
        for (int z = 0; z < 4; ++z) {
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    imageStore(
                        rtgi_emitter_marks_img,
                        emitter_mark_texel(leaf_base + ivec3(x, y, z)),
                        uvec4((1u << 16u) | (1u << 17u))
                    );
                }
            }
        }
    }
#endif
}

#endif
#endif
