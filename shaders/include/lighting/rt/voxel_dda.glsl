#ifndef INCLUDE_LIGHTING_RT_VOXEL_DDA
#define INCLUDE_LIGHTING_RT_VOXEL_DDA

#include "/include/lighting/voxel/voxel_storage.glsl"
uniform usampler3D voxel_shape_sampler;
#ifdef VOXEL_DDA_USE_OCCUPANCY
#include "/include/lighting/voxel/emitter_index_layout.glsl"
uniform usampler2D rtgi_emitter_marks_sampler;
#endif

const int voxel_hit_surface = 1;
const int voxel_distance_limit = 2;
const int voxel_volume_exit = 3;
const int voxel_step_limit = 4;
const int voxel_inside_solid = 5;
const int voxel_invalid_ray = 6;

const int voxel_ray_path = 0;
const int voxel_ray_visibility = 1;
const int voxel_ray_ao = 2;
const int voxel_ray_specular = 3;
const int voxel_ray_specular_water = 4;
const int voxel_ray_visibility_no_be = 5;
const int voxel_ray_visibility_gi = 6;

// All ray distances are in blocks along a unit direction in voxel space.
struct VoxelRay {
    vec3 origin;
    vec3 direction;
    vec3 inverse;
    bvec3 parallel;
};

struct VoxelHit {
    int status;
    float distance;
    ivec3 cell;
    uint payload;
    vec3 normal;
    vec3 transmittance;
    vec3 passed_emission;
};

const float voxel_infinity = 1e30;
const float voxel_receiver_bias = 0.012;
const float voxel_bounce_bias = 0.001;
const float voxel_endpoint_epsilon = 0.001;

// Two-sided leaf receiver (MATERIAL_LEAVES = 5u): 58% front, 42% back; back rays
// pick up Beer-Lambert attenuation in voxel_dda, keeping total energy <= 1.
const float rtgi_leaf_front_prob = 0.58;
const float rtgi_leaf_back_prob = 0.42;

float rtgi_receiver_cos(vec3 normal, vec3 direction, bool two_sided) {
    float nd = dot(normal, direction);
    if (!two_sided) {
        return max0(nd);
    }
    return nd >= 0.0 ? (rtgi_leaf_front_prob * nd) : (rtgi_leaf_back_prob * -nd);
}

// Returns vec4(entry, leave); el.w > max_of(el.xyz) iff the ray intersects [lo, hi].
// Returning by value avoids `out` Function variables that spirv-opt --ssa-rewrite
// promotes into cyclic OpUndef loop-carried OpPhis (+48..+96 VGPRs on RADV).
vec4 voxel_box_interval_el(VoxelRay ray, vec3 lo, vec3 hi) {
    // A parallel ray on a cell boundary belongs to the higher-index cell.
    vec3 parallel_origin = mix(lo, ray.origin, ray.parallel);
    if (any(lessThan(parallel_origin, lo)) || any(greaterThanEqual(parallel_origin, hi))) {
        return vec4(vec3(voxel_infinity), -voxel_infinity);
    }
    vec3 a = (lo - ray.origin) * ray.inverse;
    vec3 b = (hi - ray.origin) * ray.inverse;
    vec3 entry = mix(min(a, b), vec3(-voxel_infinity), ray.parallel);
    vec3 exit_t = mix(max(a, b), vec3(voxel_infinity), ray.parallel);
    return vec4(entry, min_of(exit_t));
}

vec3 voxel_entry_normal(bvec3 axes, vec3 step_dir) {
    if (axes.x) return vec3(-step_dir.x, 0.0, 0.0);
    if (axes.y) return vec3(0.0, -step_dir.y, 0.0);
    return vec3(0.0, 0.0, -step_dir.z);
}

// Returns vec4(normal, distance) on hit (w >= 0.0), or vec4(0.0, 0.0, 0.0, -1.0) on miss.
vec4 voxel_box_hit_nd(
    VoxelRay ray, vec3 lo, vec3 hi, float segment_start, float segment_end, vec3 entry_normal
) {
    vec4 el = voxel_box_interval_el(ray, lo, hi);
    float enter = max_of(el.xyz);
    if (!(el.w > enter)) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    float dist = max(enter, segment_start);
    if (min(el.w, segment_end) <= dist) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    // When a sub-voxel face (stair, slab, ladder, emitter AABB) is flush with
    // the DDA cell boundary plane, accumulated `segment_start` can exceed
    // recomputed `enter` by a few ULPs. Treat boundary-flush entries as true
    // surface hits rather than false `voxel_inside_solid` black leaks.
    float boundary_eps = max(1e-4, 1e-4 * segment_start);
    vec3 n;
    if (enter >= segment_start - boundary_eps) {
        n = voxel_entry_normal(equal(el.xyz, vec3(enter)), sign(ray.direction));
    } else if (entry_normal != vec3(0.0)) {
        n = entry_normal;
    } else {
        n = vec3(0.0);
    }
    return vec4(n, dist);
}

bool voxel_box_intersects(
    VoxelRay ray, vec3 lo, vec3 hi, float segment_start, float segment_end
) {
    vec4 el = voxel_box_interval_el(ray, lo, hi);
    float enter = max_of(el.xyz);
    return el.w > enter && min(el.w, segment_end) > max(enter, segment_start);
}

// 4-bit step-half quadrant mask for stairs:
//   bit 0 = NW (x < 0.5, z < 0.5), bit 1 = NE (x > 0.5, z < 0.5),
//   bit 2 = SW (x < 0.5, z > 0.5), bit 3 = SE (x > 0.5, z > 0.5).
// Corner stairs store `(1u << 29u) | qmask` in voxel_shape_sampler; straight
// stairs derive their 2-quadrant mask directly from `shape`.
uint voxel_stair_quadrant_mask(ivec3 cell, uint shape) {
    uint sw = texelFetch(voxel_shape_sampler, cell, 0).r;
    if ((sw & (1u << 29u)) != 0u) {
        uint qm = sw & 0xFu;
        if (qm != 0u) {
            return qm;
        }
    }
    if (shape == VOXEL_SHAPE_STAIRS_B_N || shape == VOXEL_SHAPE_STAIRS_T_N) return 0x3u;
    if (shape == VOXEL_SHAPE_STAIRS_B_E || shape == VOXEL_SHAPE_STAIRS_T_E) return 0xAu;
    if (shape == VOXEL_SHAPE_STAIRS_B_S || shape == VOXEL_SHAPE_STAIRS_T_S) return 0xCu;
    return 0x5u;
}

vec4 voxel_stair_hit_nd(
    VoxelRay ray, ivec3 cell_i, uint shape, float start, float end, vec3 entry_normal
) {
    vec3 cell = vec3(cell_i);
    bool top = shape == VOXEL_SHAPE_STAIRS_T_N || shape >= VOXEL_SHAPE_STAIRS_T_E;
    uint qmask = voxel_stair_quadrant_mask(cell_i, shape);
    float sy0 = top ? 0.0 : 0.5;

    vec4 best = voxel_box_hit_nd(
        ray,
        cell + vec3(0.0, top ? 0.5 : 0.0, 0.0),
        cell + vec3(1.0, top ? 1.0 : 0.5, 1.0),
        start, end, entry_normal
    );
    int nq = 4 + int(end < -1.0);
    for (int qi = 0; qi < nq; ++qi) {
        if ((qmask & (1u << uint(qi))) == 0u) {
            continue;
        }
        vec3 qlo = cell + vec3(float(qi & 1) * 0.5, sy0, float(qi >> 1) * 0.5);
        vec4 qhit = voxel_box_hit_nd(ray, qlo, qlo + vec3(0.5), start, end, entry_normal);
        if (qhit.w >= 0.0 && (best.w < 0.0 || qhit.w < best.w)) {
            best = qhit;
        }
    }
    return best;
}

bool voxel_has_custom_box(uint sw) {
    return (sw & (3u << 30u)) == (3u << 30u);
}

EmitterBox voxel_custom_box_decode(uint sw) {
    uvec3 qlo = uvec3(sw & 15u, (sw >> 4u) & 15u, (sw >> 8u) & 15u);
    uvec3 qhi = max(
        uvec3((sw >> 12u) & 15u, (sw >> 16u) & 15u, (sw >> 20u) & 15u) + 1u,
        qlo + 1u
    );
    return EmitterBox(vec3(qlo) * (1.0 / 16.0), vec3(qhi) * (1.0 / 16.0));
}

vec4 voxel_plant_cross_hit_nd(
    VoxelRay ray, ivec3 cell, float start, float end
) {
    float y_lo = 0.0;
    float y_hi = 1.0;
    uint sw = texelFetch(voxel_shape_sampler, cell, 0).r;
    if (voxel_has_custom_box(sw)) {
        EmitterBox b = voxel_custom_box_decode(sw);
        y_lo = b.lo.y;
        y_hi = b.hi.y;
    }
    vec3 o = ray.origin - vec3(cell);
    vec4 best = vec4(0.0, 0.0, 0.0, -1.0);

    // Diagonal plane 1: x - z = 0
    float d1 = ray.direction.x - ray.direction.z;
    if (abs(d1) > 1e-5) {
        float t1 = (o.z - o.x) / d1;
        if (t1 > start && t1 < end) {
            vec3 p1 = o + ray.direction * t1;
            if (p1.x >= 0.12 && p1.x <= 0.88 && p1.y >= y_lo && p1.y <= y_hi) {
                vec3 n1 = (d1 < 0.0)
                    ? vec3(0.7071068, 0.0, -0.7071068)
                    : vec3(-0.7071068, 0.0, 0.7071068);
                best = vec4(n1, t1);
            }
        }
    }

    // Diagonal plane 2: x + z = 1
    float d2 = ray.direction.x + ray.direction.z;
    if (abs(d2) > 1e-5) {
        float t2 = (1.0 - o.x - o.z) / d2;
        if (t2 > start && t2 < end && (best.w < 0.0 || t2 < best.w)) {
            vec3 p2 = o + ray.direction * t2;
            if (p2.x >= 0.12 && p2.x <= 0.88 && p2.y >= y_lo && p2.y <= y_hi) {
                vec3 n2 = (d2 < 0.0)
                    ? vec3(0.7071068, 0.0, 0.7071068)
                    : vec3(-0.7071068, 0.0, -0.7071068);
                best = vec4(n2, t2);
            }
        }
    }

    return best;
}

vec4 voxel_shape_hit_nd(
    VoxelRay ray, ivec3 cell, uint payload, uint block_id, uint shape, float start, float end,
    vec3 entry_normal, bool is_spec_mode, bool skip_block_entities
) {
    vec3 base = vec3(cell);
    if ((payload >> 31u) != 0u) {
        EmitterBox box = voxel_emitter_box_from_payload(payload);
        if (emitter_box_is_full_cube(box) && entry_normal != vec3(0.0)) {
            return vec4(entry_normal, start);
        }
        return voxel_box_hit_nd(ray, base + box.lo, base + box.hi, start, end, entry_normal);
    }
    if (shape == VOXEL_SHAPE_PLANT) {
        return voxel_plant_cross_hit_nd(ray, cell, start, end);
    }
    if (is_spec_mode && block_id == 1u) {
        return voxel_box_hit_nd(
            ray, base, base + vec3(1.0, 0.875, 1.0), start, end, entry_normal
        );
    }
    EmitterBox box = EmitterBox(vec3(0.0), vec3(1.0));
    if (shape == VOXEL_SHAPE_CUBE) {
        // The DDA has already intersected the entire cell.
        if (entry_normal != vec3(0.0)) {
            return vec4(entry_normal, start);
        }
    } else if (shape == VOXEL_SHAPE_OTHER) {
        uint sw = texelFetch(voxel_shape_sampler, cell, 0).r;
        if (skip_block_entities && (sw & (1u << 28u)) != 0u) {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        if (!voxel_has_custom_box(sw)) {
            if (entry_normal != vec3(0.0)) {
                return vec4(entry_normal, start);
            }
        } else {
            box = voxel_custom_box_decode(sw);
        }
    } else if (shape == VOXEL_SHAPE_SLAB_BOTTOM) {
        box.hi.y = 0.5;
    } else if (shape == VOXEL_SHAPE_SLAB_TOP) {
        box.lo.y = 0.5;
    } else if (shape == VOXEL_SHAPE_PANE_OR_FENCE) {
        box = EmitterBox(vec3(0.375, 0.0, 0.375), vec3(0.625, 1.0, 0.625));
    } else if (shape == VOXEL_SHAPE_COVER) {
        box.hi.y = 0.0625;
    } else if (shape == VOXEL_SHAPE_STAIRS_B_N || shape >= VOXEL_SHAPE_STAIRS_B_E) {
        return voxel_stair_hit_nd(ray, cell, shape, start, end, entry_normal);
    }
    return voxel_box_hit_nd(ray, base + box.lo, base + box.hi, start, end, entry_normal);
}

vec4 voxel_shape_hit_nd(
    VoxelRay ray, ivec3 cell, uint payload, uint block_id, uint shape, float start, float end,
    vec3 entry_normal, bool is_spec_mode
) {
    return voxel_shape_hit_nd(
        ray, cell, payload, block_id, shape, start, end, entry_normal, is_spec_mode, false
    );
}

vec3 voxel_boundary_times(VoxelRay ray, ivec3 cell) {
    vec3 plane = vec3(cell) + vec3(greaterThan(ray.direction, vec3(0.0)));
    return mix((plane - ray.origin) * ray.inverse, vec3(voxel_infinity), ray.parallel);
}

bool voxel_empty_for_transport(uint block_id) {
    return block_id <= 4u || block_id == 14u || block_id == 15u
        || block_id == 58u || block_id == 80u
        || block_id == 102u || block_id == 127u;
}

bool voxel_prefetch_empty(uint payload, int mode) {
    if (payload == 0u) {
        return true;
    }
    if (mode == voxel_ray_specular_water) {
        return voxel_block_id(payload) == 1u;
    }
    if (mode == voxel_ray_specular) {
        return false;
    }
    return voxel_empty_for_transport(voxel_block_id(payload));
}

// Paper-thin wall/floor/ceiling decals (glow lichen) have zero physical edge
// thickness: only the outward normal face along their thin axis emits/blocks.
bool voxel_thin_sheet_edge(uint block_id, int axis, EmitterBox box) {
    if (block_id != 34u) {
        return false;
    }
    vec3 size = box.hi - box.lo;
    return min_of(size) <= 0.065 && size[axis] > 0.065;
}

// True when neighbor buries an emitter face flush with the cell boundary
// (accounts for emitter_shape.glsl's 0.025 inset on non-full-cube emitters),
// or when the face is a zero-thickness side edge of a flat wall decal.
bool voxel_occludes_emitter_face(
    usampler3D grid, ivec3 neighbor, uint emitter_block_id, int axis, float side, EmitterBox box
) {
    if (voxel_thin_sheet_edge(emitter_block_id, axis, box)) {
        return true;
    }
    // Non-full emitters (fire, glow lichen, campfires, lanterns, amethyst, etc.)
    // are inset from cell walls so adjacent visible walls/floors sit inside their
    // cell and MUST still receive light from the facing side of the emitter.
    if (voxel_non_full_emitter(emitter_block_id) || !emitter_box_is_full_cube(box)) {
        return false;
    }
    const float flush_eps = 0.03;
    bool flush = side < 0.0 ? (box.lo[axis] <= flush_eps) : (box.hi[axis] >= 1.0 - flush_eps);
    if (!flush || !is_inside_voxel_grid(neighbor)) {
        return false;
    }
    uint payload = texelFetch(grid, neighbor, 0).r;
    uint block_id = voxel_block_id(payload);
    if (voxel_empty_for_transport(block_id) || block_id == 5u
        || block_id == 31u || block_id == 126u
        || (81u <= block_id && block_id <= 96u)
        || voxel_thin_plant_emitter(block_id)) {
        return false;
    }
    if ((payload >> 31u) != 0u) {
        EmitterBox nbox = voxel_emitter_box_from_payload(payload);
        bool touches = side < 0.0 ? (nbox.hi[axis] >= 1.0 - flush_eps) : (nbox.lo[axis] <= flush_eps);
        if (!touches) {
            return false;
        }
        int u = (axis + 1) % 3;
        int v = (axis + 2) % 3;
        return nbox.lo[u] <= box.lo[u] && nbox.hi[u] >= box.hi[u]
            && nbox.lo[v] <= box.lo[v] && nbox.hi[v] >= box.hi[v];
    }
    uint shape = (payload >> 19u) & 15u;
    return shape == VOXEL_SHAPE_CUBE;
}

VoxelHit trace_voxel_segment(
    usampler3D voxel_grid, vec3 origin, vec3 direction, float max_distance, int mode
) {
    VoxelHit result = VoxelHit(voxel_invalid_ray, 0.0, ivec3(0), 0u, vec3(0.0), vec3(1.0), vec3(0.0));
    if (any(isnan(origin)) || any(isinf(origin)) || any(isnan(direction)) || any(isinf(direction))
        || !(max_distance > 0.0) || isinf(max_distance) || dot(direction, direction) == 0.0) {
        return result;
    }

    bvec3 parallel = equal(direction, vec3(0.0));
    vec3 inverse = clamp(1.0 / mix(direction, vec3(1.0), parallel), -voxel_infinity, voxel_infinity);
    VoxelRay ray = VoxelRay(origin, direction, inverse, parallel);
    vec4 vol_el = voxel_box_interval_el(ray, vec3(0.0), rt_voxel_size_f);
    vec3 volume_entry = vol_el.xyz;
    float volume_exit = vol_el.w;
    result.status = voxel_volume_exit;
    float enter = max_of(volume_entry);
    if (!(volume_exit > enter)) {
        return result;
    }
    float start = max(enter, 0.0);
    float end = min(volume_exit, max_distance);
    if (end <= start) {
        return result;
    }

    ivec3 istep = ivec3(sign(direction));
#ifdef VOXEL_DDA_USE_OCCUPANCY
    ivec3 pos_step = ivec3(greaterThan(direction, vec3(0.0)));
    ivec3 neg_step = ivec3(lessThan(direction, vec3(0.0)));
#else
    ivec3 neg_step = ivec3(lessThan(direction, vec3(0.0)));
#endif
    vec3 delta_t = mix(abs(ray.inverse), vec3(0.0), parallel);
    vec3 first = origin + start * direction;
    vec3 cell_corner = floor(first);
    ivec3 negative_boundary = neg_step * ivec3(equal(first, cell_corner));
    ivec3 cell = clamp_to_voxel_grid(ivec3(cell_corner) - negative_boundary);
    f16vec3 entry_normal = f16vec3(enter >= 0.0
        ? voxel_entry_normal(equal(volume_entry, vec3(enter)), vec3(istep)) : vec3(0.0));
    vec3 boundary = voxel_boundary_times(ray, cell);
    result.status = volume_exit <= max_distance ? voxel_volume_exit : voxel_distance_limit;
    result.distance = end;

    // A segment crosses at most ceil(length * |direction|_1) + 3 grid
    // planes, including the initial fractional cell on each axis.
    bool is_spec_mode = (mode == voxel_ray_specular || mode == voxel_ray_specular_water);
    int max_steps = is_spec_mode
        ? min(RT_CLIPMAP_SIZE + 16, 224)
        : voxel_dda_max_steps;
    int budget = min(max_steps,
                     int(ceil((end - start) * dot(abs(direction), vec3(1.0)))) + 4);
    float t = start;
    bool leaf_tinted = false;
    bool finished = false;
    f16vec3 tr = f16vec3(1.0);
    f16vec3 em = f16vec3(0.0);
#ifdef VOXEL_DDA_USE_OCCUPANCY
    ivec3 cached_sub = ivec3(-1);
    ivec3 cached_brick = ivec3(-1);
    uint cached_mark = 0u;
#endif
    for (int step = 0; step < budget; ++step) {
#ifdef VOXEL_DDA_USE_OCCUPANCY
        ivec3 sub_coord = cell >> 2;
        if (sub_coord != cached_sub) {
            cached_sub = sub_coord;
            ivec3 brick = sub_coord >> 1;
            if (brick != cached_brick) {
                cached_brick = brick;
                cached_mark = texelFetch(rtgi_emitter_marks_sampler, emitter_mark_texel(brick), 0).r >> 8u;
            }
            uint sub_bit = 1u << uint((sub_coord.x & 1) | ((sub_coord.y & 1) << 1) | ((sub_coord.z & 1) << 2));
            if ((cached_mark & sub_bit) == 0u) {
                // Hierarchical empty-space skip: 32^3 (bit 9), 16^3 (bit 8), 8^3 (submask == 0), or 4^3.
                uint submask = cached_mark & 0xFFu;
                int shift = (cached_mark & 0x200u) != 0u ? 5
                          : ((cached_mark & 0x100u) != 0u ? 4 : (submask == 0u ? 3 : 2));
                ivec3 c_coord = cell >> shift;
                vec3 c_plane = vec3((c_coord + pos_step) << shift);
                vec3 c_exit = mix((c_plane - ray.origin) * ray.inverse, vec3(voxel_infinity), ray.parallel);
                float c_cross = min_of(c_exit);
                if (c_cross >= end) {
                    finished = true;
                    break;
                }
                bvec3 c_axes = equal(c_exit, vec3(c_cross));
                t = max(t, c_cross);
                vec3 p_next = ray.origin + t * ray.direction;
                vec3 p_floor = floor(p_next);
                ivec3 next_cell = ivec3(p_floor) - neg_step * ivec3(equal(p_next, p_floor));
                ivec3 exact_axis = ivec3(c_plane) - neg_step;
                ivec3 c_lo = c_coord << shift;
                ivec3 clamped_cell = clamp(next_cell, c_lo, c_lo + ((1 << shift) - 1));
                cell = ivec3(
                    c_axes.x ? exact_axis.x : clamped_cell.x,
                    c_axes.y ? exact_axis.y : clamped_cell.y,
                    c_axes.z ? exact_axis.z : clamped_cell.z
                );
                if (!is_inside_voxel_grid(cell)) {
                    result.status = voxel_volume_exit;
                    result.distance = t;
                    finished = true;
                    break;
                }
                entry_normal = f16vec3(voxel_entry_normal(c_axes, vec3(istep)));
                boundary = voxel_boundary_times(ray, cell);
                continue;
            }
        }
#endif
        float crossing = min_of(boundary);
        float cell_end = min(crossing, end);
        uint payload = (cell_end > t) ? texelFetch(voxel_grid, cell, 0).r : 0u;
#if defined VOXEL_DDA_AIR_PREFETCH && !defined VOXEL_DDA_USE_OCCUPANCY
        // Speculatively issue subsequent air cells' 3D fetches while `payload`
        // is in flight so open-air segments overlap L2/L3 texture latency.
        if (crossing < end && step + 1 < budget) {
            bvec3 axes0 = equal(boundary, vec3(crossing));
            ivec3 cell1 = cell + ivec3(axes0) * istep;
            if (all(lessThan(uvec3(cell1), uvec3(rt_voxel_size)))) {
                vec3 boundary1 = boundary + vec3(axes0) * delta_t;
                float crossing1 = min_of(boundary1);
                float cell_end1 = min(crossing1, end);
                float t1 = max(t, crossing);
                uint payload1 = (cell_end1 > t1) ? texelFetch(voxel_grid, cell1, 0).r : 0u;
#if VOXEL_DDA_AIR_PREFETCH >= 4
                if (crossing1 < end && step + 3 < budget) {
                    bvec3 axes1 = equal(boundary1, vec3(crossing1));
                    ivec3 cell2 = cell1 + ivec3(axes1) * istep;
                    if (all(lessThan(uvec3(cell2), uvec3(rt_voxel_size)))) {
                        vec3 boundary2 = boundary1 + vec3(axes1) * delta_t;
                        float crossing2 = min_of(boundary2);
                        float cell_end2 = min(crossing2, end);
                        float t2 = max(t1, crossing1);
                        uint payload2 = (cell_end2 > t2) ? texelFetch(voxel_grid, cell2, 0).r : 0u;
                        if (crossing2 < end) {
                            bvec3 axes2 = equal(boundary2, vec3(crossing2));
                            ivec3 cell3 = cell2 + ivec3(axes2) * istep;
                            if (all(lessThan(uvec3(cell3), uvec3(rt_voxel_size)))) {
                                vec3 boundary3 = boundary2 + vec3(axes2) * delta_t;
                                float crossing3 = min_of(boundary3);
                                float cell_end3 = min(crossing3, end);
                                float t3 = max(t2, crossing2);
                                uint payload3 = (cell_end3 > t3) ? texelFetch(voxel_grid, cell3, 0).r : 0u;
                                if (voxel_prefetch_empty(payload, mode)
                                    && voxel_prefetch_empty(payload1, mode)
                                    && voxel_prefetch_empty(payload2, mode)
                                    && voxel_prefetch_empty(payload3, mode)) {
                                    if (crossing3 >= end) {
                                        finished = true;
                                        break;
                                    }
                                    bvec3 axes3 = equal(boundary3, vec3(crossing3));
                                    cell = cell3 + ivec3(axes3) * istep;
                                    if (!all(lessThan(uvec3(cell), uvec3(rt_voxel_size)))) {
                                        result.status = voxel_volume_exit;
                                        result.distance = max(t3, crossing3);
                                        finished = true;
                                        break;
                                    }
                                    entry_normal = f16vec3(voxel_entry_normal(axes3, vec3(istep)));
                                    boundary = boundary3 + vec3(axes3) * delta_t;
                                    t = max(t3, crossing3);
                                    step += 3;
                                    continue;
                                }
                            }
                        }
                    }
                }
#endif
                if (voxel_prefetch_empty(payload, mode)
                    && voxel_prefetch_empty(payload1, mode)) {
                    if (crossing1 >= end) {
                        finished = true;
                        break;
                    }
                    bvec3 axes1 = equal(boundary1, vec3(crossing1));
                    cell = cell1 + ivec3(axes1) * istep;
                    if (!all(lessThan(uvec3(cell), uvec3(rt_voxel_size)))) {
                        result.status = voxel_volume_exit;
                        result.distance = max(t1, crossing1);
                        finished = true;
                        break;
                    }
                    entry_normal = f16vec3(voxel_entry_normal(axes1, vec3(istep)));
                    boundary = boundary1 + vec3(axes1) * delta_t;
                    t = max(t1, crossing1);
                    ++step;
                    continue;
                }
            }
        }
#endif
        if (cell_end > t) {
            if (payload != 0u) {
                uint block_id = voxel_block_id(payload);
                bool empty = is_spec_mode
                    ? (block_id == 0u || block_id == 63u
                        || (block_id == 1u && mode == voxel_ray_specular_water)
                        || ((block_id == 1u
                            || (80u <= block_id && block_id <= 96u)
                            || block_id == 99u) && step == 0))
                    : voxel_empty_for_transport(block_id);
                if (!empty) {
                    bool glass = (81u <= block_id && block_id <= 96u) && !is_spec_mode;
                    bool leaf = block_id == 5u && mode != voxel_ray_ao && !is_spec_mode
                        && max_of(vec3(tr)) > 0.20;
                    bool porous = (block_id == 31u || block_id == 126u)
                        && mode != voxel_ray_ao && !is_spec_mode
                        && max_of(vec3(tr)) > 0.15;
                    if (glass) {
                        if (mode != voxel_ray_ao) {
                            uint gshape = (payload >> 19u) & 15u;
                            bool hits_glass = true;
                            if (gshape == VOXEL_SHAPE_OTHER) {
                                uint gsw = texelFetch(voxel_shape_sampler, cell, 0).r;
                                if (voxel_has_custom_box(gsw)) {
                                    EmitterBox gbox = voxel_custom_box_decode(gsw);
                                    hits_glass = voxel_box_intersects(
                                        ray, vec3(cell) + gbox.lo, vec3(cell) + gbox.hi,
                                        t, cell_end
                                    );
                                }
                            }
                            if (hits_glass) {
                                // Accumulate Beer-Lambert transmittance in linear Rec.709
                                // (converted once to Rec.2020 on exit) to prevent Rec.2020
                                // off-diagonal cross-talk on multi-layer glass stacks.
                                tr *= f16vec3(voxel_tint_color(block_id - 81u));
                            }
                        }
                    } else if (leaf) {
                        // Neutral Beer-Lambert canopy attenuation (0.76/voxel) with a one-time
                        // 14% foliage tint so under-tree light stays clean without green stains.
                        if (!leaf_tinted) {
                            vec3 leaf_albedo = unpack_unorm_rgb555(payload & 0x7FFFu);
                            float leaf_peak = max_of(leaf_albedo);
                            vec3 leaf_hue = leaf_peak > 0.01
                                ? mix(vec3(1.0), leaf_albedo / leaf_peak, 0.14)
                                : vec3(0.92, 1.0, 0.90);
                            tr *= f16vec3(clamp01(0.76 * leaf_hue));
                            leaf_tinted = true;
                        } else {
                            tr *= f16(0.76);
                        }
                    } else if (porous) {
                        tr *= f16((block_id == 31u) ? 0.50 : 0.40);
                    } else if (mode != voxel_ray_ao
                        || ((payload >> 31u) == 0u
                            ? (payload & (1u << 23u)) == 0u
                            : emitter_box_is_full_cube(voxel_emitter_box_from_payload(payload)))) {
                        uint shape = (payload >> 31u) != 0u ? VOXEL_SHAPE_CUBE : ((payload >> 19u) & 15u);
                        bool thin = voxel_thin_plant_emitter(block_id);
                        bool open_em = (mode == voxel_ray_path || mode == voxel_ray_visibility_gi)
                            && (payload >> 31u) != 0u
                            && voxel_open_emitter(block_id, voxel_emitter_box_from_payload(payload));
                        if ((thin && mode != voxel_ray_ao && !is_spec_mode) || open_em) {
                            // Never dump step-0 passed_emission onto the receiver's own
                            // adjacent wall/floor (eliminates razor-sharp 1x1 glowing
                            // squares), and let indexed open emitters pass cleanly through
                            // indirect GI rays without fake box shadows or dark color tints.
                            if (thin && mode == voxel_ray_path && step > 0) {
                                vec3 tr_work = max0(vec3(tr) * rec709_to_rec2020);
                                em += f16vec3(min(tr_work * get_voxel_emission(payload), vec3(65000.0)));
                            }
                        } else {
                            bool skip_be = (mode == voxel_ray_visibility_no_be);
                            vec4 hit_nd = voxel_shape_hit_nd(ray, cell, payload, block_id, shape, t, cell_end, vec3(entry_normal), is_spec_mode, skip_be);
                            if (hit_nd.w >= 0.0) {
                                float hit_distance = hit_nd.w;
                                vec3 normal = hit_nd.xyz;
                                // Skip phantom 14/16 vertical walls on 1-block spilled/flowing
                                // water sheets and internal water-to-water grid boundaries
                                // (preserve tall waterfalls where water continues above), and
                                // pass through buried glow-lichen decal faces/edges.
                                bool pass_buried_decal = false;
                                if (is_spec_mode && block_id == 1u && abs(normal.y) < 0.5) {
                                    ivec3 above = cell + ivec3(0, 1, 0);
                                    bool above_water = is_inside_voxel_grid(above)
                                        && voxel_block_id(texelFetch(voxel_grid, above, 0).r) == 1u;
                                    if (!above_water) {
                                        pass_buried_decal = true;
                                    } else {
                                        ivec3 prev_nb = cell + ivec3(round(normal));
                                        if (is_inside_voxel_grid(prev_nb)
                                            && voxel_block_id(texelFetch(voxel_grid, prev_nb, 0).r) == 1u) {
                                            pass_buried_decal = true;
                                        }
                                    }
                                } else if (block_id == 34u && normal != vec3(0.0)) {
                                    int h_axis = abs(normal.x) > 0.5 ? 0 : (abs(normal.y) > 0.5 ? 1 : 2);
                                    ivec3 h_nb = cell;
                                    h_nb[h_axis] += normal[h_axis] > 0.0 ? 1 : -1;
                                    pass_buried_decal = voxel_occludes_emitter_face(
                                        voxel_grid, h_nb, block_id, h_axis, normal[h_axis],
                                        voxel_emitter_box_from_payload(payload)
                                    );
                                }
                                if (pass_buried_decal) {
                                    // Step past the buried back face without blocking the ray.
                                } else if (normal == vec3(0.0) && step == 0 && mode != voxel_ray_ao) {
                                    // Receivers can start inside a coarse 1x1x1 voxel AABB (e.g.
                                    // lava/cauldrons, waving leaves, dirt path, farmland, or roundoff).
                                    if (block_id == 39u || block_id == voxel_lava_cauldron_id) {
                                        if (mode == voxel_ray_path || is_spec_mode) {
                                            if (ray.direction.y < 0.0) {
                                                float lava_drop = min(max(ray.origin.y - float(cell.y), 1e-4), 0.01);
                                                float t_lava = lava_drop / (-ray.direction.y);
                                                if (t_lava < cell_end) {
                                                    result.status = voxel_hit_surface;
                                                    result.distance = t_lava;
                                                    result.cell = cell;
                                                    result.payload = payload;
                                                    result.normal = vec3(0.0, 1.0, 0.0);
                                                    finished = true;
                                                    break;
                                                }
                                            }
                                        } else if (ray.direction.y < 0.0 && boundary.y <= crossing && crossing <= end) {
                                            result.status = voxel_inside_solid;
                                            result.distance = hit_distance;
                                            result.cell = cell;
                                            result.payload = payload;
                                            result.normal = vec3(0.0);
                                            finished = true;
                                            break;
                                        }
                                    }
                                    // Step out of the starting cell instead of dropping the ray as inside-solid.
                                } else {
                                    result.status = normal != vec3(0.0) ? voxel_hit_surface : voxel_inside_solid;
                                    result.distance = hit_distance;
                                    result.cell = cell;
                                    result.payload = payload;
                                    result.normal = normal;
                                    finished = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (crossing >= end) {
            finished = true;
            break;
        }

        // Step all tied axes at once. Zero-length corner contacts never
        // sample a cell. Advance crossing times incrementally inside bricks.
        bvec3 axes = equal(boundary, vec3(crossing));
        cell += ivec3(axes) * istep;
        if (!is_inside_voxel_grid(cell)) {
            result.status = voxel_volume_exit;
            result.distance = max(t, crossing);
            finished = true;
            break;
        }
        entry_normal = f16vec3(voxel_entry_normal(axes, vec3(istep)));
        boundary += vec3(axes) * delta_t;
        t = max(t, crossing);
    }

    if (!finished) {
        result.status = voxel_step_limit;
        result.distance = t;
    }
    result.transmittance = max0(vec3(tr) * rec709_to_rec2020);
    result.passed_emission = vec3(em);
    return result;
}

// Lightweight visibility-only DDA without 4-step speculative prefetch or path/AO
// branches. Ideal for short shadow-map-assisted sun rays (reach = 4.5 blocks)
// where prefetching 4 cells ahead wastes 3D fetches and inflates VGPR peaks.
VoxelHit trace_voxel_visibility_compact_ex(
    usampler3D voxel_grid, vec3 origin, vec3 direction, float max_distance, bool skip_block_entities
) {
    VoxelHit result = VoxelHit(voxel_invalid_ray, 0.0, ivec3(0), 0u, vec3(0.0), vec3(1.0), vec3(0.0));
    if (any(isnan(origin)) || any(isinf(origin)) || any(isnan(direction)) || any(isinf(direction))
        || !(max_distance > 0.0) || isinf(max_distance) || dot(direction, direction) == 0.0) {
        return result;
    }

    bvec3 parallel = equal(direction, vec3(0.0));
    vec3 inverse = clamp(1.0 / mix(direction, vec3(1.0), parallel), -voxel_infinity, voxel_infinity);
    VoxelRay ray = VoxelRay(origin, direction, inverse, parallel);
    vec4 vol_el = voxel_box_interval_el(ray, vec3(0.0), rt_voxel_size_f);
    vec3 volume_entry = vol_el.xyz;
    float volume_exit = vol_el.w;
    result.status = voxel_volume_exit;
    float enter = max_of(volume_entry);
    if (!(volume_exit > enter)) {
        return result;
    }
    float start = max(enter, 0.0);
    float end = min(volume_exit, max_distance);
    if (end <= start) {
        return result;
    }

    ivec3 istep = ivec3(sign(direction));
    ivec3 neg_step = ivec3(lessThan(direction, vec3(0.0)));
    vec3 delta_t = mix(abs(ray.inverse), vec3(0.0), parallel);
    vec3 first = origin + start * direction;
    vec3 cell_corner = floor(first);
    ivec3 negative_boundary = neg_step * ivec3(equal(first, cell_corner));
    ivec3 cell = clamp_to_voxel_grid(ivec3(cell_corner) - negative_boundary);
    f16vec3 entry_normal = f16vec3(enter >= 0.0
        ? voxel_entry_normal(equal(volume_entry, vec3(enter)), vec3(istep)) : vec3(0.0));
    vec3 boundary = voxel_boundary_times(ray, cell);
    result.status = volume_exit <= max_distance ? voxel_volume_exit : voxel_distance_limit;
    result.distance = end;

    int budget = min(voxel_dda_max_steps,
                     int(ceil((end - start) * dot(abs(direction), vec3(1.0)))) + 4);
    float t = start;
    bool leaf_tinted = false;
    bool finished = false;
    f16vec3 tr = f16vec3(1.0);
    for (int step = 0; step < budget; ++step) {
        float crossing = min_of(boundary);
        float cell_end = min(crossing, end);
        if (cell_end > t) {
            uint payload = texelFetch(voxel_grid, cell, 0).r;
            if (payload != 0u) {
                uint block_id = voxel_block_id(payload);
                if (!voxel_empty_for_transport(block_id)) {
                    if (81u <= block_id && block_id <= 96u) {
                        uint gshape = (payload >> 19u) & 15u;
                        bool hits_glass = true;
                        if (gshape == VOXEL_SHAPE_OTHER) {
                            uint gsw = texelFetch(voxel_shape_sampler, cell, 0).r;
                            if (voxel_has_custom_box(gsw)) {
                                EmitterBox gbox = voxel_custom_box_decode(gsw);
                                hits_glass = voxel_box_intersects(
                                    ray, vec3(cell) + gbox.lo, vec3(cell) + gbox.hi,
                                    t, cell_end
                                );
                            }
                        }
                        if (hits_glass) {
                            tr *= f16vec3(voxel_tint_color(block_id - 81u));
                        }
                    } else if (block_id == 5u && max_of(vec3(tr)) > 0.20) {
                        if (!leaf_tinted) {
                            vec3 leaf_albedo = unpack_unorm_rgb555(payload & 0x7FFFu);
                            float leaf_peak = max_of(leaf_albedo);
                            vec3 leaf_hue = leaf_peak > 0.01
                                ? mix(vec3(1.0), leaf_albedo / leaf_peak, 0.14)
                                : vec3(0.92, 1.0, 0.90);
                            tr *= f16vec3(clamp01(0.76 * leaf_hue));
                            leaf_tinted = true;
                        } else {
                            tr *= f16(0.76);
                        }
                    } else if ((block_id == 31u || block_id == 126u) && max_of(vec3(tr)) > 0.15) {
                        tr *= f16((block_id == 31u) ? 0.50 : 0.40);
                    } else if (!voxel_thin_plant_emitter(block_id)) {
                        uint shape = (payload >> 31u) != 0u ? VOXEL_SHAPE_CUBE : ((payload >> 19u) & 15u);
                        vec4 hit_nd = voxel_shape_hit_nd(ray, cell, payload, block_id, shape, t, cell_end, vec3(entry_normal), false, skip_block_entities);
                        if (hit_nd.w >= 0.0) {
                            float hit_distance = hit_nd.w;
                            vec3 normal = hit_nd.xyz;
                            bool pass_buried_decal = false;
                            if (block_id == 34u && normal != vec3(0.0)) {
                                int h_axis = abs(normal.x) > 0.5 ? 0 : (abs(normal.y) > 0.5 ? 1 : 2);
                                ivec3 h_nb = cell;
                                h_nb[h_axis] += normal[h_axis] > 0.0 ? 1 : -1;
                                pass_buried_decal = voxel_occludes_emitter_face(
                                    voxel_grid, h_nb, block_id, h_axis, normal[h_axis],
                                    voxel_emitter_box_from_payload(payload)
                                );
                            }
                            if (!pass_buried_decal) {
                                if (normal == vec3(0.0) && step == 0) {
                                    if ((block_id == 39u || block_id == voxel_lava_cauldron_id)
                                        && ray.direction.y < 0.0 && boundary.y <= crossing && crossing <= end) {
                                        result.status = voxel_inside_solid;
                                        result.distance = hit_distance;
                                        finished = true;
                                        break;
                                    }
                                } else {
                                    result.status = normal != vec3(0.0) ? voxel_hit_surface : voxel_inside_solid;
                                    result.distance = hit_distance;
                                    result.cell = cell;
                                    result.payload = payload;
                                    result.normal = normal;
                                    finished = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (crossing >= end) {
            finished = true;
            break;
        }
        bvec3 axes = equal(boundary, vec3(crossing));
        cell += ivec3(axes) * istep;
        if (!is_inside_voxel_grid(cell)) {
            result.status = voxel_volume_exit;
            result.distance = max(t, crossing);
            finished = true;
            break;
        }
        entry_normal = f16vec3(voxel_entry_normal(axes, vec3(istep)));
        boundary += vec3(axes) * delta_t;
        t = max(t, crossing);
    }

    if (!finished) {
        result.status = voxel_step_limit;
        result.distance = t;
    }
    result.transmittance = max0(vec3(tr) * rec709_to_rec2020);
    return result;
}

VoxelHit trace_voxel_visibility_compact(
    usampler3D voxel_grid, vec3 origin, vec3 direction, float max_distance
) {
    return trace_voxel_visibility_compact_ex(voxel_grid, origin, direction, max_distance, false);
}

// True when `payload` represents an exact-geometry opaque voxel (full cube,
// slab, or any of the 24 straight/corner stairs) traced with infinite geometric
// precision by trace_sun_voxel_cone(). Explicitly excludes leaves (5u), plants,
// porous cutouts (31u, 126u), stained glass (81..96), sub-voxel emitters, and
// partial/custom shapes (fences, bars, chains, doors, modded meshes) so those
// are handled with pixel-exact triangle silhouettes by the shadow-map residual.
bool voxel_is_exact_sun_occluder(uint payload) {
    if (payload == 0u) {
        return false;
    }
    uint block_id = voxel_block_id(payload);
    if (voxel_empty_for_transport(block_id)
        || block_id == 5u
        || block_id == 31u
        || block_id == 126u
        || (81u <= block_id && block_id <= 96u)) {
        return false;
    }
    if ((payload >> 31u) != 0u) {
        return !voxel_non_full_emitter(block_id)
            && emitter_box_is_full_cube(voxel_emitter_box_from_payload(payload));
    }
    if ((payload & (1u << 23u)) != 0u) {
        return false;
    }
    uint shape = (payload >> 19u) & 15u;
    return shape == VOXEL_SHAPE_CUBE
        || shape == VOXEL_SHAPE_SLAB_BOTTOM
        || shape == VOXEL_SHAPE_SLAB_TOP
        || shape == VOXEL_SHAPE_STAIRS_B_N
        || shape >= VOXEL_SHAPE_STAIRS_B_E;
}

// Ultra-lean sub-voxel hit test for trace_sun_voxel_cone(): handles only slabs
// and the 24 straight/corner stairs (all other shapes are already excluded by
// voxel_is_exact_sun_occluder). Takes (origin, inv_dir, parallel) directly and
// tests stair quadrants on the fly (0 live a1/a2 box arrays -> -15 VGPRs).
// Returns vec2(distance, is_surface ? 1.0 : 0.0) on hit (x >= 0.0), or vec2(-1.0, 0.0) on miss.
vec2 voxel_sun_box_hit_ds(
    vec3 origin, vec3 inv_dir, bvec3 parallel,
    vec3 lo, vec3 hi, float segment_start, float segment_end,
    bool has_entry_face
) {
    vec3 p_orig = mix(lo, origin, parallel);
    if (any(lessThan(p_orig, lo)) || any(greaterThanEqual(p_orig, hi))) {
        return vec2(-1.0, 0.0);
    }
    vec3 a = (lo - origin) * inv_dir;
    vec3 b = (hi - origin) * inv_dir;
    float enter = max_of(mix(min(a, b), vec3(-voxel_infinity), parallel));
    float leave = min_of(mix(max(a, b), vec3(voxel_infinity), parallel));
    if (leave <= enter) {
        return vec2(-1.0, 0.0);
    }
    float dist = max(enter, segment_start);
    if (min(leave, segment_end) <= dist) {
        return vec2(-1.0, 0.0);
    }
    float boundary_eps = max(1e-4, 1e-4 * segment_start);
    bool is_surf = (enter >= segment_start - boundary_eps) || has_entry_face;
    return vec2(dist, is_surf ? 1.0 : 0.0);
}

vec2 voxel_sun_slab_or_stair_hit_ds(
    vec3 origin, vec3 inv_dir, bvec3 parallel,
    ivec3 cell_i, uint shape, float start, float end,
    bool has_entry_face
) {
    vec3 cell = vec3(cell_i);
    if (shape == VOXEL_SHAPE_SLAB_BOTTOM) {
        return voxel_sun_box_hit_ds(origin, inv_dir, parallel, cell, cell + vec3(1.0, 0.5, 1.0), start, end, has_entry_face);
    }
    if (shape == VOXEL_SHAPE_SLAB_TOP) {
        return voxel_sun_box_hit_ds(origin, inv_dir, parallel, cell + vec3(0.0, 0.5, 0.0), cell + vec3(1.0), start, end, has_entry_face);
    }
    bool top = shape == VOXEL_SHAPE_STAIRS_T_N || shape >= VOXEL_SHAPE_STAIRS_T_E;
    uint qmask = voxel_stair_quadrant_mask(cell_i, shape);
    float sy0 = top ? 0.0 : 0.5;
    vec2 best = voxel_sun_box_hit_ds(
        origin, inv_dir, parallel,
        cell + vec3(0.0, top ? 0.5 : 0.0, 0.0),
        cell + vec3(1.0, top ? 1.0 : 0.5, 1.0),
        start, end, has_entry_face
    );
    int nq = 4 + int(end < -1.0);
    for (int qi = 0; qi < nq; ++qi) {
        if ((qmask & (1u << uint(qi))) == 0u) {
            continue;
        }
        vec3 qlo = cell + vec3(float(qi & 1) * 0.5, sy0, float(qi >> 1) * 0.5);
        vec2 qhit = voxel_sun_box_hit_ds(origin, inv_dir, parallel, qlo, qlo + vec3(0.5), start, end, has_entry_face);
        if (qhit.x >= 0.0 && (best.x < 0.0 || qhit.x < best.x)) {
            best = qhit;
        }
    }
    return best;
}

bool voxel_sun_fast_skip(uint payload) {
    return ((payload >> 24u) & 0x7Fu) <= 5u;
}

// Ultra-lean visibility DDA for full-res direct blocklight (deferred3_h).
// Caller guarantees finite `origin` and `em_cell` strictly inside [0, rt_voxel_size_f)
// and unit `direction` pointing toward `em_cell` (convexity guarantees all segment
// cells stay in-bounds). Stops on `em_cell`, fast-paths full cubes on step > 0,
// uses zero-array voxel_sun_box_hit_ds / voxel_sun_slab_or_stair_hit_ds, skips
// rec709->rec2020 when untinted, and returns compact vec4(trans_rec2020, blocker_dist).
// Single-exit so Vulkan spirv-opt never creates a loop-carried OpUndef OpPhi %v4float.
vec4 trace_blocklight_voxel_vis(
    usampler3D voxel_grid,
    vec3 origin,
    vec3 direction,
    float max_distance,
    ivec3 em_cell,
    bool skip_block_entities,
    bool start_is_air
) {
    vec4 res = vec4(1.0, 1.0, 1.0, -1.0);
    if (max_distance > 0.0) {
        bvec3 par_init = equal(direction, vec3(0.0));
        vec3 inv_dir = clamp(1.0 / mix(direction, vec3(1.0), par_init), -voxel_infinity, voxel_infinity);

        ivec3 istep = ivec3(sign(direction));
        ivec3 neg_step = ivec3(lessThan(direction, vec3(0.0)));
        vec3 cell_corner = floor(origin);
        ivec3 negative_boundary = neg_step * ivec3(equal(origin, cell_corner));
        ivec3 cell = clamp_to_voxel_grid(ivec3(cell_corner) - negative_boundary);
        vec3 plane = vec3(cell) + vec3(greaterThan(direction, vec3(0.0)));
        vec3 boundary = mix((plane - origin) * inv_dir, vec3(voxel_infinity), par_init);

        float end = max_distance;
        int budget = min(voxel_dda_max_steps,
                         int(ceil(end * dot(abs(direction), vec3(1.0)))) + 4);
        float t = 0.0;
        float blocker_dist = -1.0;
        bool leaf_tinted = false;
        bool tinted = false;
        f16vec3 tr = f16vec3(1.0);
        int first_step = 0;

        // Fast path when the receiver's starting cell is already known empty air
        // (95%+ of pixels, cached from rtgi_receiver_origin_air): advance straight
        // to the first neighbor boundary with 0 texture fetches on step 0!
        if (start_is_air && negative_boundary == ivec3(0) && cell != em_cell) {
            float crossing0 = min_of(boundary);
            if (crossing0 < end) {
                bvec3 axes0 = equal(boundary, vec3(crossing0));
                cell += ivec3(axes0) * istep;
                boundary += mix(vec3(0.0), abs(inv_dir), axes0);
                t = crossing0;
                first_step = 1;
            } else {
                first_step = budget;
            }
        }

        for (int step = first_step; step < budget; ++step) {
            float crossing = min_of(boundary);
            if (crossing > t) {
                uint payload = texelFetch(voxel_grid, cell, 0).r;
                if (payload != 0u) {
                    if (cell == em_cell) {
                        break;
                    }
                    uint block_id = voxel_block_id(payload);
                    if (!voxel_empty_for_transport(block_id)) {
                        float cell_end = min(crossing, end);
                        bool has_entry_face = step > 0;
                        if (81u <= block_id && block_id <= 96u) {
                            uint gshape = (payload >> 19u) & 15u;
                            bool hits_glass = true;
                            if (gshape == VOXEL_SHAPE_OTHER) {
                                uint gsw = texelFetch(voxel_shape_sampler, cell, 0).r;
                                if (voxel_has_custom_box(gsw)) {
                                    EmitterBox gbox = voxel_custom_box_decode(gsw);
                                    vec2 ghit = voxel_sun_box_hit_ds(
                                        origin, inv_dir, equal(direction, vec3(0.0)),
                                        vec3(cell) + gbox.lo, vec3(cell) + gbox.hi,
                                        t, cell_end, has_entry_face
                                    );
                                    hits_glass = ghit.x >= 0.0;
                                }
                            }
                            if (hits_glass) {
                                tr *= f16vec3(voxel_tint_color(block_id - 81u));
                                tinted = true;
                            }
                        } else if (block_id == 5u && max_of(vec3(tr)) > 0.20) {
                            if (!leaf_tinted) {
                                vec3 leaf_albedo = unpack_unorm_rgb555(payload & 0x7FFFu);
                                float leaf_peak = max_of(leaf_albedo);
                                vec3 leaf_hue = leaf_peak > 0.01
                                    ? mix(vec3(1.0), leaf_albedo / leaf_peak, 0.14)
                                    : vec3(0.92, 1.0, 0.90);
                                tr *= f16vec3(clamp01(0.76 * leaf_hue));
                                leaf_tinted = true;
                            } else {
                                tr *= f16(0.76);
                            }
                            tinted = true;
                        } else if ((block_id == 31u || block_id == 126u) && max_of(vec3(tr)) > 0.15) {
                            tr *= f16((block_id == 31u) ? 0.50 : 0.40);
                            tinted = true;
                        } else if (!voxel_thin_plant_emitter(block_id)) {
                            if ((payload >> 31u) == 0u && ((payload >> 19u) & 15u) == VOXEL_SHAPE_CUBE) {
                                if (has_entry_face) {
                                    blocker_dist = t;
                                    break;
                                }
                            } else {
                                bvec3 parallel = equal(direction, vec3(0.0));
                                vec2 hit_ds = vec2(-1.0, 0.0);
                                if ((payload >> 31u) != 0u) {
                                    EmitterBox ebox = voxel_emitter_box_from_payload(payload);
                                    if (voxel_open_emitter(block_id, ebox)) {
                                        // Open/thin/flame/crystal emitters never cast fake
                                        // solid box shadows from other light sources.
                                    } else if (emitter_box_is_full_cube(ebox) && has_entry_face) {
                                        hit_ds = vec2(t, 1.0);
                                    } else {
                                        hit_ds = voxel_sun_box_hit_ds(
                                            origin, inv_dir, parallel,
                                            vec3(cell) + ebox.lo, vec3(cell) + ebox.hi,
                                            t, cell_end, has_entry_face
                                        );
                                    }
                                } else {
                                    uint shape = (payload >> 19u) & 15u;
                                    if (shape == VOXEL_SHAPE_OTHER) {
                                        uint sw = texelFetch(voxel_shape_sampler, cell, 0).r;
                                        if (!skip_block_entities || (sw & (1u << 28u)) == 0u) {
                                            if (!voxel_has_custom_box(sw)) {
                                                if (has_entry_face) {
                                                    blocker_dist = t;
                                                    break;
                                                }
                                            } else {
                                                EmitterBox cbox = voxel_custom_box_decode(sw);
                                                hit_ds = voxel_sun_box_hit_ds(
                                                    origin, inv_dir, parallel,
                                                    vec3(cell) + cbox.lo, vec3(cell) + cbox.hi,
                                                    t, cell_end, has_entry_face
                                                );
                                            }
                                        }
                                    } else if (shape == VOXEL_SHAPE_PANE_OR_FENCE) {
                                        hit_ds = voxel_sun_box_hit_ds(
                                            origin, inv_dir, parallel,
                                            vec3(cell) + vec3(0.375, 0.0, 0.375),
                                            vec3(cell) + vec3(0.625, 1.0, 0.625),
                                            t, cell_end, has_entry_face
                                        );
                                    } else if (shape == VOXEL_SHAPE_COVER) {
                                        hit_ds = voxel_sun_box_hit_ds(
                                            origin, inv_dir, parallel,
                                            vec3(cell), vec3(cell) + vec3(1.0, 0.0625, 1.0),
                                            t, cell_end, has_entry_face
                                        );
                                    } else if (shape != VOXEL_SHAPE_PLANT) {
                                        hit_ds = voxel_sun_slab_or_stair_hit_ds(
                                            origin, inv_dir, parallel, cell, shape, t, cell_end, has_entry_face
                                        );
                                    }
                                }

                                if (hit_ds.x >= 0.0 && (step > 0 || hit_ds.y > 0.5)) {
                                    blocker_dist = hit_ds.x;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (crossing >= end) {
                break;
            }
            bvec3 axes = equal(boundary, vec3(crossing));
            cell += ivec3(axes) * istep;
            boundary += mix(vec3(0.0), abs(inv_dir), axes);
            t = max(t, crossing);
        }

        if (blocker_dist >= 0.0) {
            res = vec4(0.0, 0.0, 0.0, blocker_dist);
        } else if (tinted) {
            res = vec4(max0(vec3(tr) * rec709_to_rec2020), -1.0);
        }
    }
    return res;
}

// Ultra-lean Voxel-First Cone PT Sun Visibility DDA.
// Uses 4-step speculative air+leaf prefetch (VOXEL_DDA_AIR_PREFETCH) to overlap
// 3D voxel fetches through air, water, grass, and forest leaves (block_id <= 5u)
// without stalling on occupied forest bricks. Traces exact-shape opaque occluders
// (cubes, slabs, 24 straight/corner stairs) and stained glass (81..96) along a
// cone-jittered sun ray, returning exact metric hit_dist for SIGMA penumbras.
void trace_sun_voxel_cone(
    usampler3D voxel_grid,
    vec3 origin,
    vec3 direction,
    float max_distance,
    out vec3 transmittance,
    out float hit_dist,
    out bool hit_opaque
) {
    transmittance = vec3(1.0);
    hit_dist = max_distance;
    hit_opaque = false;

    if (any(isnan(origin)) || any(isnan(direction)) || isnan(max_distance)
        || !(max_distance > 0.0) || isinf(max_distance) || dot(direction, direction) == 0.0) {
        return;
    }

    bvec3 parallel = equal(direction, vec3(0.0));
    vec3 inv_dir = clamp(1.0 / mix(direction, vec3(1.0), parallel), -voxel_infinity, voxel_infinity);
    vec4 vol_el = voxel_box_interval_el(
        VoxelRay(origin, direction, inv_dir, parallel), vec3(0.0), rt_voxel_size_f
    );
    float enter = max_of(vol_el.xyz);
    if (!(vol_el.w > enter)) {
        return;
    }

    float start = max(enter, 0.0);
    float end = min(vol_el.w, max_distance);
    if (end <= start) {
        return;
    }

    ivec3 istep = ivec3(sign(direction));
    ivec3 init_neg = max(-istep, ivec3(0));
    vec3 first = origin + start * direction;
    vec3 cell_corner = floor(first);
    ivec3 cell = clamp_to_voxel_grid(ivec3(cell_corner) - init_neg * ivec3(equal(first, cell_corner)));
    bool has_entry_face = enter >= 0.0;
    vec3 plane0 = vec3(cell) + vec3(greaterThan(direction, vec3(0.0)));
    vec3 boundary = mix((plane0 - origin) * inv_dir, vec3(voxel_infinity), parallel);

    int budget = min(voxel_dda_max_steps,
                     int(ceil((end - start) * dot(abs(direction), vec3(1.0)))) + 4);
    float t = start;
    float glass_dist = max_distance;
    vec3 delta_t = abs(inv_dir);

    for (int step = 0; step < budget; ++step) {
        float crossing = min_of(boundary);
        float cell_end = min(crossing, end);
        uint payload = (cell_end > t) ? texelFetch(voxel_grid, cell, 0).r : 0u;
#if defined VOXEL_DDA_AIR_PREFETCH && !defined VOXEL_DDA_USE_OCCUPANCY
        // Overlap up to 4 sequential 3D fetches through air, water, grass, and
        // forest leaves (block_id <= 5u) so horizontal canopy rays hide L2/L3 latency.
        if (crossing < end && step + 1 < budget) {
            bvec3 axes0 = equal(boundary, vec3(crossing));
            ivec3 cell1 = cell + ivec3(axes0) * istep;
            if (all(lessThan(uvec3(cell1), uvec3(rt_voxel_size)))) {
                vec3 boundary1 = boundary + vec3(axes0) * delta_t;
                float crossing1 = min_of(boundary1);
                float t1 = max(t, crossing);
                uint payload1 = (min(crossing1, end) > t1) ? texelFetch(voxel_grid, cell1, 0).r : 0u;
#if VOXEL_DDA_AIR_PREFETCH >= 4
                if (crossing1 < end && step + 3 < budget) {
                    bvec3 axes1 = equal(boundary1, vec3(crossing1));
                    ivec3 cell2 = cell1 + ivec3(axes1) * istep;
                    if (all(lessThan(uvec3(cell2), uvec3(rt_voxel_size)))) {
                        vec3 boundary2 = boundary1 + vec3(axes1) * delta_t;
                        float crossing2 = min_of(boundary2);
                        float t2 = max(t1, crossing1);
                        uint payload2 = (min(crossing2, end) > t2) ? texelFetch(voxel_grid, cell2, 0).r : 0u;
                        if (crossing2 < end) {
                            bvec3 axes2 = equal(boundary2, vec3(crossing2));
                            ivec3 cell3 = cell2 + ivec3(axes2) * istep;
                            if (all(lessThan(uvec3(cell3), uvec3(rt_voxel_size)))) {
                                vec3 boundary3 = boundary2 + vec3(axes2) * delta_t;
                                float crossing3 = min_of(boundary3);
                                float t3 = max(t2, crossing2);
                                uint payload3 = (min(crossing3, end) > t3) ? texelFetch(voxel_grid, cell3, 0).r : 0u;
                                if (voxel_sun_fast_skip(payload) && voxel_sun_fast_skip(payload1)
                                    && voxel_sun_fast_skip(payload2) && voxel_sun_fast_skip(payload3)) {
                                    if (crossing3 >= end) {
                                        transmittance = max0(transmittance * rec709_to_rec2020);
                                        hit_dist = glass_dist;
                                        return;
                                    }
                                    bvec3 axes3 = equal(boundary3, vec3(crossing3));
                                    cell = cell3 + ivec3(axes3) * istep;
                                    if (!all(lessThan(uvec3(cell), uvec3(rt_voxel_size)))) {
                                        transmittance = max0(transmittance * rec709_to_rec2020);
                                        hit_dist = glass_dist;
                                        return;
                                    }
                                    has_entry_face = true;
                                    boundary = boundary3 + vec3(axes3) * delta_t;
                                    t = max(t3, crossing3);
                                    step += 3;
                                    continue;
                                }
                            }
                        }
                    }
                }
#endif
                if (voxel_sun_fast_skip(payload) && voxel_sun_fast_skip(payload1)) {
                    if (crossing1 >= end) {
                        transmittance = max0(transmittance * rec709_to_rec2020);
                        hit_dist = glass_dist;
                        return;
                    }
                    bvec3 axes1 = equal(boundary1, vec3(crossing1));
                    cell = cell1 + ivec3(axes1) * istep;
                    if (!all(lessThan(uvec3(cell), uvec3(rt_voxel_size)))) {
                        transmittance = max0(transmittance * rec709_to_rec2020);
                        hit_dist = glass_dist;
                        return;
                    }
                    has_entry_face = true;
                    boundary = boundary1 + vec3(axes1) * delta_t;
                    t = max(t1, crossing1);
                    step += 1;
                    continue;
                }
            }
        }
#endif
        if (cell_end > t && !voxel_sun_fast_skip(payload)) {
            uint block_id = voxel_block_id(payload);
            if (81u <= block_id && block_id <= 96u) {
                uint gshape = (payload >> 19u) & 15u;
                bool hits_g = true;
                float gd = t;
                if (gshape == VOXEL_SHAPE_OTHER) {
                    uint gsw = texelFetch(voxel_shape_sampler, cell, 0).r;
                    if (voxel_has_custom_box(gsw)) {
                        EmitterBox gbox = voxel_custom_box_decode(gsw);
                        vec2 ghit = voxel_sun_box_hit_ds(
                            origin, inv_dir, parallel,
                            vec3(cell) + gbox.lo, vec3(cell) + gbox.hi,
                            t, cell_end, has_entry_face
                        );
                        hits_g = ghit.x >= 0.0;
                        if (hits_g) {
                            gd = ghit.x;
                        }
                    }
                }
                if (hits_g && (step > 0 || gd > 0.02)) {
                    transmittance *= voxel_tint_color(block_id - 81u);
                    if (glass_dist >= max_distance) {
                        glass_dist = max(gd, 0.05);
                    }
                }
            } else if (voxel_is_exact_sun_occluder(payload)) {
                uint shape = (payload >> 31u) != 0u ? VOXEL_SHAPE_CUBE : ((payload >> 19u) & 15u);
                if (shape == VOXEL_SHAPE_CUBE) {
                    if (step > 0 || has_entry_face) {
                        transmittance = vec3(0.0);
                        hit_dist = max(t, 0.02);
                        hit_opaque = true;
                        return;
                    }
                } else {
                    vec2 hhit = voxel_sun_slab_or_stair_hit_ds(origin, inv_dir, parallel, cell, shape, t, cell_end,
                                                               has_entry_face);
                    if (hhit.x >= 0.0) {
                        if (step > 0 || hhit.y > 0.5) {
                            transmittance = vec3(0.0);
                            hit_dist = max(hhit.x, 0.02);
                            hit_opaque = true;
                            return;
                        }
                    }
                }
            }
        }
        if (crossing >= end) {
            transmittance = max0(transmittance * rec709_to_rec2020);
            hit_dist = glass_dist;
            return;
        }
        bvec3 axes = equal(boundary, vec3(crossing));
        cell += ivec3(axes) * istep;
        if (!is_inside_voxel_grid(cell)) {
            transmittance = max0(transmittance * rec709_to_rec2020);
            hit_dist = glass_dist;
            return;
        }
        has_entry_face = true;
        boundary += vec3(axes) * delta_t;
        t = max(t, crossing);
    }

    transmittance = max0(transmittance * rec709_to_rec2020);
    hit_dist = glass_dist;
}

// Lightweight box surface-hit test for short contact AO rays (no normal needed:
// returns true only on a true surface entry with enter >= t, matching
// voxel_hit_surface != voxel_inside_solid).
bool voxel_ao_box_hit(
    vec3 origin, vec3 inv_dir, bvec3 parallel, vec3 lo, vec3 hi,
    float t, float cell_end, out float hit_dist, out bool inside
) {
    vec3 p_orig = mix(lo, origin, parallel);
    if (any(lessThan(p_orig, lo)) || any(greaterThanEqual(p_orig, hi))) {
        inside = false;
        return false;
    }
    vec3 a = (lo - origin) * inv_dir;
    vec3 b = (hi - origin) * inv_dir;
    float enter = max_of(mix(min(a, b), vec3(-voxel_infinity), parallel));
    float leave = min_of(mix(max(a, b), vec3(voxel_infinity), parallel));
    float d = max(enter, t);
    if (leave <= enter || min(leave, cell_end) <= d) {
        inside = false;
        return false;
    }
    inside = enter < t;
    hit_dist = d;
    return true;
}

// Compact micro-voxel contact AO DDA: steps only short opaque/shape-only rays
// (typically 1-4 cells) without prefetch, occupancy marks, transmittance, or
// emitter/lava/decal shading logic, returning exact hit distance for smooth
// contact falloff. Accepts a pre-fetched start_cell payload so multi-ray AO
// loops fetch the starting air cell once and skip step 0 in zero fetches for
// rays that stay inside the starting cell.
bool trace_any_hit_cached(
    usampler3D voxel_grid, vec3 origin, uint start_payload,
    vec3 direction, float max_distance, out float hit_distance
) {
    hit_distance = max_distance;
    if (!(max_distance > 0.0) || dot(direction, direction) == 0.0) {
        return false;
    }

    ivec3 cell = ivec3(floor(origin));
    bvec3 parallel = equal(direction, vec3(0.0));
    vec3 inv_dir = clamp(1.0 / mix(direction, vec3(1.0), parallel), -voxel_infinity, voxel_infinity);
    ivec3 istep = ivec3(sign(direction));
    vec3 delta_t = mix(abs(inv_dir), vec3(0.0), parallel);
    vec3 plane = vec3(cell) + vec3(greaterThan(direction, vec3(0.0)));
    vec3 boundary = mix((plane - origin) * inv_dir, vec3(voxel_infinity), parallel);

    float t = 0.0;
    int first_step = 0;

    // Fast path when the starting cell is empty air (95%+ of pixels):
    // advance straight to the first neighbor cell boundary with zero texture fetch.
    if (start_payload == 0u) {
        float crossing = min_of(boundary);
        if (crossing >= max_distance) {
            return false;
        }
        bvec3 axes = equal(boundary, vec3(crossing));
        cell += ivec3(axes) * istep;
        if (!is_inside_voxel_grid(cell)) {
            return false;
        }
        boundary += vec3(axes) * delta_t;
        t = crossing;
        first_step = 1;
    }

    int budget = min(16, int(ceil(max_distance * dot(abs(direction), vec3(1.0)))) + 2);

    for (int step = first_step; step < budget; ++step) {
        float crossing = min_of(boundary);
        float cell_end = min(crossing, max_distance);
        uint payload = (step == 0) ? start_payload : texelFetch(voxel_grid, cell, 0).r;
        if (payload != 0u) {
            uint block_id = voxel_block_id(payload);
            bool is_emitter = (payload >> 31u) != 0u;
            bool opaque_occluder = !voxel_empty_for_transport(block_id)
                && !(81u <= block_id && block_id <= 96u)
                && (is_emitter
                    ? (!voxel_non_full_emitter(block_id)
                        && emitter_box_is_full_cube(voxel_emitter_box_from_payload(payload)))
                    : (payload & (1u << 23u)) == 0u);
            if (opaque_occluder) {
                uint shape = is_emitter ? VOXEL_SHAPE_CUBE : ((payload >> 19u) & 15u);
                if (shape == VOXEL_SHAPE_CUBE) {
                    if (step > 0) {
                        hit_distance = t;
                        return true;
                    }
                    return false;
                }
                vec3 base = vec3(cell);
                bool is_stairs = shape == VOXEL_SHAPE_STAIRS_B_N || shape >= VOXEL_SHAPE_STAIRS_B_E;
                bool top_stair = shape == VOXEL_SHAPE_STAIRS_T_N || shape >= VOXEL_SHAPE_STAIRS_T_E;
                EmitterBox box = EmitterBox(vec3(0.0), vec3(1.0));
                uint stair_qmask = 0u;
                if (is_stairs) {
                    stair_qmask = voxel_stair_quadrant_mask(cell, shape);
                } else {
                    if (shape == VOXEL_SHAPE_OTHER) {
                        uint csw = texelFetch(voxel_shape_sampler, cell, 0).r;
                        if (!voxel_has_custom_box(csw)) {
                            if (step > 0) {
                                hit_distance = t;
                                return true;
                            }
                            return false;
                        }
                        box = voxel_custom_box_decode(csw);
                    } else if (shape == VOXEL_SHAPE_SLAB_BOTTOM) {
                        box.hi.y = 0.5;
                    } else if (shape == VOXEL_SHAPE_SLAB_TOP) {
                        box.lo.y = 0.5;
                    } else if (shape == VOXEL_SHAPE_PANE_OR_FENCE) {
                        box = EmitterBox(vec3(0.375, 0.0, 0.375), vec3(0.625, 1.0, 0.625));
                    } else if (shape == VOXEL_SHAPE_COVER) {
                        box.hi.y = 0.0625;
                    }
                }
                int n_boxes = (is_stairs ? 5 : 1) + int(max_distance < -1.0);
                bool any_hit = false;
                bool best_in = false;
                float best_d = cell_end;
                for (int bi = 0; bi < n_boxes; ++bi) {
                    vec3 b_lo = box.lo;
                    vec3 b_hi = box.hi;
                    if (is_stairs) {
                        if (bi == 0) {
                            b_lo = vec3(0.0, top_stair ? 0.5 : 0.0, 0.0);
                            b_hi = vec3(1.0, top_stair ? 1.0 : 0.5, 1.0);
                        } else {
                            int qi = bi - 1;
                            if ((stair_qmask & (1u << uint(qi))) == 0u) {
                                continue;
                            }
                            b_lo = vec3(float(qi & 1) * 0.5, top_stair ? 0.0 : 0.5, float(qi >> 1) * 0.5);
                            b_hi = b_lo + vec3(0.5);
                        }
                    }
                    float bd;
                    bool bin;
                    if (voxel_ao_box_hit(origin, inv_dir, parallel, base + b_lo, base + b_hi,
                                         t, cell_end, bd, bin)) {
                        if (!any_hit || bd < best_d) {
                            any_hit = true;
                            best_d = bd;
                            best_in = bin;
                        }
                    }
                }
                if (any_hit) {
                    if (best_in) {
                        return false;
                    }
                    hit_distance = best_d;
                    return true;
                }
            }
        }
        if (crossing >= max_distance) {
            return false;
        }
        bvec3 axes = equal(boundary, vec3(crossing));
        cell += ivec3(axes) * istep;
        if (!is_inside_voxel_grid(cell)) {
            return false;
        }
        boundary += vec3(axes) * delta_t;
        t = max(t, crossing);
    }
    return false;
}

bool trace_any_hit(
    usampler3D voxel_grid, vec3 origin, vec3 direction, float max_distance,
    out float hit_distance
) {
    ivec3 start_cell = ivec3(floor(origin));
    if (!is_inside_voxel_grid(start_cell)) {
        hit_distance = max_distance;
        return false;
    }
    uint start_payload = texelFetch(voxel_grid, start_cell, 0).r;
    return trace_any_hit_cached(
        voxel_grid, origin, start_payload, direction, max_distance, hit_distance
    );
}

bool trace_any_hit(
    usampler3D voxel_grid, vec3 scene_pos, vec3 normal, vec3 direction, float max_distance
) {
    vec3 origin = scene_to_voxel_space(scene_pos) + normal * voxel_receiver_bias;
    float unused_dist;
    return trace_any_hit(voxel_grid, origin, direction, max_distance, unused_dist);
}

bool voxel_is_foliage_id(uint material) {
    return (material >= 2u && material <= 5u)
        || material == 14u || material == 15u
        || material == 34u || material == 37u || material == 49u || material == 59u;
}

// Compute the bounded receiver trace origin shared across RTGI/shadow passes,
// returning vec4(origin, start_is_air ? 1.0 : 0.0) by value so visibility DDA
// loops skip the redundant step-0 3D texture fetch on 95%+ of pixels.
vec4 rtgi_receiver_origin_air(usampler3D grid, vec3 voxel_pos, vec3 world_normal, uint material) {
    vec3 origin = voxel_pos + voxel_receiver_bias * world_normal;
    ivec3 start_cell = clamp_to_voxel_grid(ivec3(floor(origin)));
    uint cur_payload = texelFetch(grid, start_cell, 0).r;
    uint start_id = voxel_block_id(cur_payload);
    if (!voxel_empty_for_transport(start_id) && !voxel_emitter_id(start_id)) {
        float nudge_dist = voxel_is_foliage_id(material) ? 0.22 : 0.06;
        vec3 nudged = voxel_pos + nudge_dist * world_normal;
        bool escaped = false;
        if (all(greaterThanEqual(nudged, vec3(0.0)))
            && all(lessThan(nudged, rt_voxel_size_f))) {
            uint nudged_payload = texelFetch(grid, ivec3(floor(nudged)), 0).r;
            uint nudged_id = voxel_block_id(nudged_payload);
            if (voxel_empty_for_transport(nudged_id) || voxel_emitter_id(nudged_id)) {
                origin = nudged;
                cur_payload = nudged_payload;
                escaped = true;
            }
        }
        if (!escaped && !voxel_is_foliage_id(material)) {
            vec3 an = abs(world_normal);
            int axis = (an.x >= an.y && an.x >= an.z) ? 0 : (an.y >= an.z ? 1 : 2);
            float sgn = world_normal[axis] >= 0.0 ? 1.0 : -1.0;
            ivec3 step_n = ivec3(0);
            step_n[axis] = int(sgn);
            ivec3 out_cell = start_cell + step_n;
            if (is_inside_voxel_grid(out_cell)) {
                uint out_payload = texelFetch(grid, out_cell, 0).r;
                uint out_id = voxel_block_id(out_payload);
                if (voxel_empty_for_transport(out_id) || voxel_emitter_id(out_id)) {
                    float face_plane = float(start_cell[axis]) + (sgn > 0.0 ? 1.0 : 0.0);
                    float to_face = (face_plane - voxel_pos[axis]) * sgn;
                    if (to_face >= 0.0 && to_face <= 0.35) {
                        vec3 snapped = voxel_pos;
                        snapped[axis] = face_plane + sgn * voxel_receiver_bias;
                        if (all(greaterThanEqual(snapped, vec3(0.0)))
                            && all(lessThan(snapped, rt_voxel_size_f))) {
                            origin = snapped;
                            cur_payload = (ivec3(floor(snapped)) == out_cell) ? out_payload : 1u;
                        }
                    }
                }
            }
        }
    }
    return vec4(origin, cur_payload == 0u ? 1.0 : 0.0);
}

vec3 rtgi_receiver_origin(usampler3D grid, vec3 voxel_pos, vec3 world_normal, uint material) {
    return rtgi_receiver_origin_air(grid, voxel_pos, world_normal, material).xyz;
}

#endif
