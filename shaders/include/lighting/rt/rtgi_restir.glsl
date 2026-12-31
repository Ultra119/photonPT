#ifndef INCLUDE_LIGHTING_RT_RTGI_RESTIR
#define INCLUDE_LIGHTING_RT_RTGI_RESTIR

#include "/include/utility/color.glsl"
#include "rtgi_emitters.glsl"
#include "rtgi_surface.glsl"

#if INFO <= 2
const int restir_initial_candidates = 2;
#else
const int restir_initial_candidates = 4;
#endif
const uint restir_temporal_cap = 28u;
const int restir_spatial_neighbors = 3;

struct RestirSample {
    ivec3 cell;
    uint face;
    vec2 uv;
    bool valid;
};

struct RestirReservoir {
    RestirSample sample_data;
    float w_sum;
    float weight;
    float target_pdf;
    uint count;
    bool tinted;
};

RestirSample restir_empty_sample() {
    return RestirSample(ivec3(0), 7u, vec2(0.0), false);
}

RestirReservoir restir_empty_reservoir() {
    return RestirReservoir(restir_empty_sample(), 0.0, 0.0, 0.0, 0u, false);
}

uint restir_encode_face(int axis, float side) {
    return uint(axis * 2 + int(side > 0.0));
}

void restir_decode_face(uint face, out int axis, out float side) {
    axis = int(face >> 1u);
    side = ((face & 1u) != 0u) ? 1.0 : -1.0;
}

// Pack RGBA32UI: R = cell(10,8,10)|face(3)|valid(1), G = uv(10,10)|M(11)|tinted(1),
// B = floatBitsToUint(W), A = floatBitsToUint(target_pdf).
uvec4 restir_pack(RestirReservoir r) {
    uint count_packed = min(r.count, 2047u);
    bool ok = r.sample_data.valid && r.sample_data.face < 6u && count_packed > 0u
        && is_inside_voxel_grid(r.sample_data.cell)
        && rtgi_finite(vec4(r.weight, r.target_pdf, r.sample_data.uv))
        && r.weight > 0.0 && r.target_pdf > 0.0;
    if (!ok) {
        return uvec4(0u, count_packed << 20u, 0u, 0u);
    }
    uint cx = uint(r.sample_data.cell.x) & 1023u;
    uint cy = uint(r.sample_data.cell.y) & 255u;
    uint cz = uint(r.sample_data.cell.z) & 1023u;
    uint r0 = cx | (cy << 10u) | (cz << 18u) | ((r.sample_data.face & 7u) << 28u) | (1u << 31u);
    uint uq = uint(round(clamp01(r.sample_data.uv.x) * 1023.0)) & 1023u;
    uint vq = uint(round(clamp01(r.sample_data.uv.y) * 1023.0)) & 1023u;
    uint r1 = uq | (vq << 10u) | (count_packed << 20u) | (r.tinted ? (1u << 31u) : 0u);
    return uvec4(r0, r1, floatBitsToUint(r.weight), floatBitsToUint(r.target_pdf));
}

RestirReservoir restir_unpack(uvec4 packed_reservoir) {
    RestirReservoir r = restir_empty_reservoir();
    r.count = (packed_reservoir.y >> 20u) & 2047u;
    if ((packed_reservoir.x >> 31u) == 0u || r.count == 0u) {
        return r;
    }
    ivec3 cell = ivec3(
        int(packed_reservoir.x & 1023u),
        int((packed_reservoir.x >> 10u) & 255u),
        int((packed_reservoir.x >> 18u) & 1023u)
    );
    uint face = (packed_reservoir.x >> 28u) & 7u;
    vec2 uv = vec2(
        float(packed_reservoir.y & 1023u),
        float((packed_reservoir.y >> 10u) & 1023u)
    ) * (1.0 / 1023.0);
    float w = uintBitsToFloat(packed_reservoir.z);
    float pdf = uintBitsToFloat(packed_reservoir.w);
    if (face < 6u && rtgi_finite(vec4(w, pdf, uv)) && w > 0.0 && pdf > 0.0) {
        r.sample_data = RestirSample(cell, face, uv, true);
        r.weight = w;
        r.target_pdf = pdf;
        r.tinted = (packed_reservoir.y >> 31u) != 0u;
    }
    return r;
}

// When bit 31 == 0 (no direct emitter), pack a bounce-1 witness cell (bit 30 = 1)
// in packed_reservoir.x so bounced-light pixels detect broken lights on frame 1.
const uint restir_bounce_witness_bit = 1u << 30u;

uint restir_pack_bounce_witness(ivec3 cell) {
    if (!is_inside_voxel_grid(cell)) {
        return 0u;
    }
    uint cx = uint(cell.x) & 1023u;
    uint cy = uint(cell.y) & 255u;
    uint cz = uint(cell.z) & 1023u;
    return cx | (cy << 10u) | (cz << 18u) | restir_bounce_witness_bit;
}

bool restir_unpack_bounce_witness(uvec4 packed_reservoir, out ivec3 cell) {
    cell = ivec3(0);
    if ((packed_reservoir.x >> 31u) != 0u
        || (packed_reservoir.x & restir_bounce_witness_bit) == 0u) {
        return false;
    }
    cell = ivec3(
        int(packed_reservoir.x & 1023u),
        int((packed_reservoir.x >> 10u) & 255u),
        int((packed_reservoir.x >> 18u) & 1023u)
    );
    return true;
}

bool restir_eval_geometry(
    usampler3D grid, vec3 origin, vec3 normal, RestirSample s, bool two_sided,
    out uint block_id, out vec3 emission, out vec3 light_normal,
    out vec3 delta, out float distance_sq, out float cos_x, out float cos_y
) {
    block_id = 0u;
    emission = vec3(0.0);
    light_normal = vec3(0.0);
    delta = vec3(0.0);
    distance_sq = 0.0;
    cos_x = 0.0;
    cos_y = 0.0;
    if (!s.valid || s.face >= 6u || !is_inside_voxel_grid(s.cell)) {
        return false;
    }
    uint payload = texelFetch(grid, s.cell, 0).r;
    if (!emitter_index_member(payload)) {
        return false;
    }
    block_id = voxel_block_id(payload);
    EmitterBox box = voxel_emitter_box_from_payload(payload);
    int axis;
    float side;
    restir_decode_face(s.face, axis, side);
    ivec3 face_nb = s.cell;
    face_nb[axis] += side > 0.0 ? 1 : -1;
    if (voxel_occludes_emitter_face(grid, face_nb, block_id, axis, side, box)) {
        return false;
    }
    int u = (axis + 1) % 3;
    int v = (axis + 2) % 3;
    vec3 point = vec3(0.0);
    point[axis] = side > 0.0 ? box.hi[axis] : box.lo[axis];
    point[u] = mix(box.lo[u], box.hi[u], s.uv.x);
    point[v] = mix(box.lo[v], box.hi[v], s.uv.y);
    light_normal[axis] = side;

    delta = (vec3(s.cell) - origin) + point;
    distance_sq = dot(delta, delta);
    if (!(distance_sq > 0.0) || distance_sq >= sqr(rt_primary_max_distance)) {
        return false;
    }
    float inv_dist = inversesqrt(distance_sq);
    vec3 direction = delta * inv_dist;
    cos_x = rtgi_receiver_cos(normal, direction, two_sided);
    cos_y = dot(light_normal, -direction);
    if (cos_x <= 0.0 || cos_y <= 0.0) {
        return false;
    }
    emission = get_voxel_emission(block_id, box);
    return max_of(emission) > 0.0;
}

// Smooth rotationally-invariant ellipsoidal geometry factor shared identically
// by deferred3_h (blocklight_trace_temporal.csh) and deferred1_c (ReSTIR DI)
// for all non-full emitters (!full_em). Guarantees E[W * p_hat] matches exact
// analytical L_ellipsoid 1:1 (zero L1/L2 energy mismatch & zero grazing face jumps).
vec4 bl_non_full_geom(vec3 origin, vec3 normal, ivec3 em_cell, EmitterBox em_box, bool two_sided) {
    vec3 ep = clamp(0.5 * (em_box.lo + em_box.hi), vec3(0.18), vec3(0.82));
    vec3 d0 = (vec3(em_cell) + ep) - origin;
    float d20 = dot(d0, d0);
    if (d20 > 1e-6 && d20 < sqr(rt_primary_max_distance)) {
        vec3 dir0 = d0 * inversesqrt(d20);
        float cx0 = rtgi_receiver_cos(normal, dir0, two_sided);
        if (cx0 > 0.0) {
            vec3 areas = emitter_face_areas(em_box);
            float proj = length(areas * dir0) * (max_of(areas) < 0.5 ? 1.20 : 1.0);
            return vec4(ep, (cx0 * proj * rcp_pi) * rcp(max(d20, 0.12)));
        }
    }
    return vec4(0.0);
}

// Zero-fetch exposed facing sides for non-full emitters (voxel_occludes_emitter_face
// only culls zero-thickness thin-sheet edges on glow_lichen 34u for !full_em).
vec3 restir_non_full_exposed_sides(uint block_id, EmitterBox box, vec3 rel_origin) {
    vec3 sides = emitter_facing_sides(box, rel_origin);
    if (block_id == 34u) {
        if (sides.x != 0.0 && voxel_thin_sheet_edge(block_id, 0, box)) sides.x = 0.0;
        if (sides.y != 0.0 && voxel_thin_sheet_edge(block_id, 1, box)) sides.y = 0.0;
        if (sides.z != 0.0 && voxel_thin_sheet_edge(block_id, 2, box)) sides.z = 0.0;
    }
    return sides;
}

// Area-measure target PDF p_hat(x, y) for full-cube emitters.
float restir_target_pdf_from_geom(vec3 emission, float cos_x, float cos_y, float distance_sq) {
    float lum = dot(emission, luminance_weights);
    return lum > 0.0 ? lum * (cos_x * max(cos_y, 0.02) * rcp_pi / max(distance_sq, 0.25)) : 0.0;
}

float restir_target_pdf(
    usampler3D grid, vec3 origin, vec3 normal, RestirSample s, bool two_sided
) {
    uint block_id;
    vec3 emission, light_normal, delta;
    float distance_sq, cos_x, cos_y;
    if (!restir_eval_geometry(grid, origin, normal, s, two_sided, block_id, emission, light_normal,
                              delta, distance_sq, cos_x, cos_y)) {
        return 0.0;
    }
    return restir_target_pdf_from_geom(emission, cos_x, cos_y, distance_sq);
}

// Physical effective radius of an emitter box face (in world blocks) for
// area-light penumbra projection in full-res Direct Blocklight shadows.
float emitter_effective_radius(EmitterBox box, int axis) {
    vec3 ext = max(box.hi - box.lo, vec3(0.04));
    int u = (axis + 1) % 3;
    int v = (axis + 2) % 3;
    return clamp(0.45 * sqrt(ext[u] * ext[u] + ext[v] * ext[v]), 0.06, 0.72);
}

// Single-exit by-value geometry evaluation for spatial ReSTIR DI loops:
// returns vec4(delta, cand_pdf) with w <= 0.0 on invalid so spirv-opt never
// creates loop-carried OpUndef OpPhis from out parameters.
vec4 restir_eval_cand_pdf_delta(
    usampler3D grid, vec3 origin, vec3 normal, RestirSample s, bool two_sided
) {
    vec4 res = vec4(0.0);
    if (s.valid && s.face < 6u && is_inside_voxel_grid(s.cell)) {
        uint payload = texelFetch(grid, s.cell, 0).r;
        if (emitter_index_member(payload)) {
            uint block_id = voxel_block_id(payload);
            EmitterBox box = voxel_emitter_box_from_payload(payload);
            int axis = 0;
            float side = 0.0;
            restir_decode_face(s.face, axis, side);
            ivec3 face_nb = s.cell;
            face_nb[axis] += side > 0.0 ? 1 : -1;
            if (!voxel_occludes_emitter_face(grid, face_nb, block_id, axis, side, box)) {
                float pdf_val = dot(get_voxel_emission(block_id, box), luminance_weights);
                if (pdf_val > 0.0) {
                    if (voxel_non_full_emitter(block_id) || !emitter_box_is_full_cube(box)) {
                        vec3 nf_sides = restir_non_full_exposed_sides(block_id, box, origin - vec3(s.cell));
                        float nf_area = dot(emitter_face_areas(box), abs(nf_sides));
                        float nf_g = bl_non_full_geom(origin, normal, s.cell, box, two_sided).w;
                        pdf_val = (nf_area > 1e-6 && nf_g > 0.0) ? -((pdf_val * nf_g) * rcp(nf_area)) : 0.0;
                    }
                    if (pdf_val != 0.0) {
                        int u = (axis + 1) % 3;
                        int v = (axis + 2) % 3;
                        vec3 point = vec3(0.0);
                        point[axis] = side > 0.0 ? box.hi[axis] : box.lo[axis];
                        point[u] = mix(box.lo[u], box.hi[u], s.uv.x);
                        point[v] = mix(box.lo[v], box.hi[v], s.uv.y);
                        vec3 light_normal = vec3(0.0);
                        light_normal[axis] = side;

                        vec3 delta = (vec3(s.cell) - origin) + point;
                        float distance_sq = dot(delta, delta);
                        if (distance_sq > 0.0 && distance_sq < sqr(rt_primary_max_distance)) {
                            float inv_dist = inversesqrt(distance_sq);
                            vec3 direction = delta * inv_dist;
                            float cos_x = rtgi_receiver_cos(normal, direction, two_sided);
                            float cos_y = dot(light_normal, -direction);
                            if (cos_x > 0.0 && cos_y > 0.0) {
                                float p = (pdf_val < 0.0)
                                    ? (-pdf_val)
                                    : (pdf_val * (cos_x * max(cos_y, 0.02) * rcp_pi / max(distance_sq, 0.25)));
                                if (p > 0.0) {
                                    res = vec4(delta, p);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return res;
}

// Single-exit by-value visibility trace: returns vec4(transmittance, vis_ok ? 1.0 : 0.0).
vec4 restir_trace_vis_cell_val(
    usampler3D grid, vec3 origin, ivec3 cell,
    vec3 light_normal, vec3 delta, float distance_sq
) {
    vec4 res = vec4(0.0);
    float dist = sqrt(distance_sq);
    vec3 direction = delta / dist;
    float tol = max(voxel_endpoint_epsilon, 1e-4 * dist);
    float end = min(dist + tol, rt_primary_max_distance);
#if defined BLOCK_ENTITY_SHADOWS && defined BLOCKLIGHT_ENTITY_SHADOWS && defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
    VoxelHit hit = trace_voxel_segment(grid, origin, direction, end, voxel_ray_visibility_no_be);
#else
    VoxelHit hit = trace_voxel_segment(grid, origin, direction, end, voxel_ray_visibility);
#endif
    if (hit.status == voxel_hit_surface && hit.cell == cell
        && hit.normal == light_normal && abs(hit.distance - dist) <= tol) {
        res = vec4(hit.transmittance, 1.0);
    }
    return res;
}

bool restir_trace_visibility_cell(
    usampler3D grid, vec3 origin, ivec3 cell,
    vec3 light_normal, vec3 delta, float distance_sq, out vec3 transmittance
) {
    transmittance = vec3(0.0);
    float dist = sqrt(distance_sq);
    vec3 direction = delta / dist;
    float tol = max(voxel_endpoint_epsilon, 1e-4 * dist);
    float end = min(dist + tol, rt_primary_max_distance);
#if defined BLOCK_ENTITY_SHADOWS && defined BLOCKLIGHT_ENTITY_SHADOWS && defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
    VoxelHit hit = trace_voxel_segment(grid, origin, direction, end, voxel_ray_visibility_no_be);
#else
    VoxelHit hit = trace_voxel_segment(grid, origin, direction, end, voxel_ray_visibility);
#endif
    if (hit.status != voxel_hit_surface || hit.cell != cell
        || hit.normal != light_normal || abs(hit.distance - dist) > tol) {
        return false;
    }
    transmittance = hit.transmittance;
    return true;
}

// Returns 0 (occluded), 1 (visible untinted), or 2 (visible tinted) by value.
// Uses compact single-exit trace_blocklight_voxel_vis() matching deferred3_h
// (eliminates heavy trace_voxel_segment VGPR bloat in deferred1_c).
int restir_trace_visibility_tinted(
    usampler3D grid, vec3 origin, ivec3 cell,
    vec3 delta, float distance_sq, bool start_is_air
) {
    float dist = sqrt(distance_sq);
    vec3 direction = delta * rcp(dist);
    float vox_end = min(max(dist - 0.03, 0.01), rt_primary_max_distance);
#if defined BLOCK_ENTITY_SHADOWS && defined BLOCKLIGHT_ENTITY_SHADOWS && defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
    vec4 vvis = trace_blocklight_voxel_vis(grid, origin, direction, vox_end, cell, true, start_is_air);
#else
    vec4 vvis = trace_blocklight_voxel_vis(grid, origin, direction, vox_end, cell, false, start_is_air);
#endif
    if (vvis.w >= 0.0 || max_of(vvis.rgb) <= 1e-4) {
        return 0;
    }
    return any(lessThan(vvis.rgb, vec3(0.999))) ? 2 : 1;
}

bool restir_trace_visibility(
    usampler3D grid, vec3 origin, RestirSample s,
    vec3 light_normal, vec3 delta, float distance_sq, out vec3 transmittance
) {
    return restir_trace_visibility_cell(
        grid, origin, s.cell, light_normal, delta, distance_sq, transmittance
    );
}

bool restir_update(
    inout RestirReservoir r, RestirSample candidate, float weight, float target_pdf, float u
) {
    if (weight > 0.0 && rtgi_finite(vec4(weight, target_pdf, 0.0, 0.0))) {
        r.w_sum += weight;
        if (u * r.w_sum < weight) {
            r.sample_data = candidate;
            r.target_pdf = target_pdf;
            return true;
        }
    }
    return false;
}

// Initial RIS pass returning a packed uvec4 reservoir directly: keeping winner
// state bit-packed inside the loop and before the visibility DDA minimizes VGPRs.
uvec4 restir_sample_initial_packed(
    usampler3D grid, vec3 origin, vec3 normal, uint seed, bool two_sided, int num_candidates,
    bool start_is_air
) {
    uint best_r0 = 0u;
    uint best_uv = 0u;
    float w_sum = 0.0;
    float best_pdf = 0.0;
    vec3 best_delta = vec3(0.0);
    vec3 tree_normal = two_sided ? vec3(0.0) : normal;
    EmitterLocalCache lcache = build_emitter_local_cache(
        origin, tree_normal, rt_primary_max_distance
    );
    ivec3 last_local_cell = ivec3(-1);
    float last_local_pmf = 0.0;
    float branch_u0 = random_dimension(seed, EMITTER_ROOT_LEVEL + 10);
    float inv_candidates = 1.0 / float(num_candidates);

    for (int m = 0; m < num_candidates; ++m) {
        uint cseed = lowbias32(seed ^ (uint(m + 1) * 0x9e3779b9u));
        float branch_u = (float(m) + branch_u0) * inv_candidates;
        EmitterSelection selected = select_voxel_emitter_sampled(
            origin, tree_normal, cseed, rt_primary_max_distance, lcache,
            branch_u, last_local_cell, last_local_pmf
        );
        if (selected.pmf <= 0.0) {
            // The octree traversal weights depend only on (origin, normal);
            // zero pmf means no reachable emitter exists in this hemisphere.
            break;
        }
        uint payload = texelFetch(grid, selected.cell, 0).r;
        if (!emitter_index_member(payload)) {
            continue;
        }
        uint block_id = voxel_block_id(payload);
        EmitterBox box = voxel_emitter_box_from_payload(payload);
        bool full_em = !voxel_non_full_emitter(block_id) && emitter_box_is_full_cube(box);
        vec3 sides = emitter_exposed_sides(grid, selected.cell, block_id, box, origin);
        vec3 areas = emitter_face_areas(box) * abs(sides);
        // For non-full emitters, sample faces proportional to exposed area so
        // exposed_area cancels analytically with restir_non_full_target_pdf()
        // (zero grazing-face variance and exact 1:1 energy match with deferred3_h!).
        vec3 weights = full_em
            ? emitter_face_weights(box, sides, origin - vec3(selected.cell))
            : areas;
        float total_w = dot(weights, vec3(1.0));
        if (total_w <= 0.0) {
            continue;
        }
        float pdf_val = dot(get_voxel_emission(block_id, box), luminance_weights);
        if (pdf_val <= 0.0) {
            continue;
        }
        if (!full_em) {
            float nf_g = bl_non_full_geom(origin, normal, selected.cell, box, two_sided).w;
            if (nf_g <= 0.0) {
                continue;
            }
            pdf_val = -((pdf_val * nf_g) * rcp(total_w));
        }

        float face_u = random_dimension(cseed, EMITTER_ROOT_LEVEL + 1) * total_w;
        int axis = face_u < weights.x ? 0 : (face_u < weights.x + weights.y ? 1 : 2);
        if (weights[axis] == 0.0) {
            axis = weights.y > 0.0 ? 1 : 0;
        }
        // Pre-quantize strictly inside (0, 1) on the 10-bit lattice so
        // deferred1_b evaluates the exact same face point with no edge ties.
        uint uq = 1u + min(uint(random_dimension(cseed, EMITTER_ROOT_LEVEL + 2) * 1022.0), 1021u);
        uint vq = 1u + min(uint(random_dimension(cseed, EMITTER_ROOT_LEVEL + 3) * 1022.0), 1021u);
        vec2 suv = vec2(float(uq), float(vq)) * (1.0 / 1023.0);

        // Evaluate geometry directly from the already-fetched block_id and box
        // instead of re-fetching voxel_grid inside restir_eval_geometry.
        int u = (axis + 1) % 3;
        int v = (axis + 2) % 3;
        vec3 point = vec3(0.0);
        point[axis] = sides[axis] > 0.0 ? box.hi[axis] : box.lo[axis];
        point[u] = mix(box.lo[u], box.hi[u], suv.x);
        point[v] = mix(box.lo[v], box.hi[v], suv.y);
        vec3 lnorm = vec3(0.0);
        lnorm[axis] = sides[axis];
        vec3 delta = (vec3(selected.cell) - origin) + point;
        float dist_sq = dot(delta, delta);
        if (!(dist_sq > 0.0) || dist_sq >= sqr(rt_primary_max_distance)) {
            continue;
        }
        vec3 dir = delta * inversesqrt(dist_sq);
        float cos_x = rtgi_receiver_cos(normal, dir, two_sided);
        float cos_y = dot(lnorm, -dir);
        if (cos_x <= 0.0 || cos_y <= 0.0) {
            continue;
        }
        float p_hat = (pdf_val < 0.0)
            ? (-pdf_val)
            : (pdf_val * (cos_x * max(cos_y, 0.02) * rcp_pi / max(dist_sq, 0.25)));
        float p_area = selected.pmf * (weights[axis] / total_w) / areas[axis];
        if (p_hat <= 0.0 || p_area <= 0.0) {
            continue;
        }
        float ris_w = p_hat / p_area;
        if (ris_w > 0.0 && rtgi_finite(vec4(ris_w, p_hat, 0.0, 0.0))) {
            w_sum += ris_w;
            float choose_u = random_dimension(cseed, EMITTER_ROOT_LEVEL + 4);
            if (choose_u * w_sum < ris_w) {
                uint face = restir_encode_face(axis, sides[axis]);
                best_r0 = (uint(selected.cell.x) & 1023u)
                    | ((uint(selected.cell.y) & 255u) << 10u)
                    | ((uint(selected.cell.z) & 1023u) << 18u)
                    | ((face & 7u) << 28u)
                    | (1u << 31u);
                best_uv = (uq & 1023u) | ((vq & 1023u) << 10u);
                best_pdf = p_hat;
                best_delta = delta;
            }
        }
    }

    uint count_packed = min(uint(num_candidates), 2047u);
    uint empty_y = count_packed << 20u;
    if ((best_r0 >> 31u) != 0u && best_pdf > 0.0 && w_sum > 0.0 && count_packed > 0u) {
        float cand_weight = w_sum / (float(num_candidates) * best_pdf);
        if (rtgi_finite(vec4(cand_weight, best_pdf, 0.0, 0.0)) && cand_weight > 0.0) {
            ivec3 best_cell = ivec3(
                int(best_r0 & 1023u),
                int((best_r0 >> 10u) & 255u),
                int((best_r0 >> 18u) & 1023u)
            );
            int vis = restir_trace_visibility_tinted(
                grid, origin, best_cell,
                best_delta, dot(best_delta, best_delta), start_is_air
            );
            if (vis > 0) {
                uint r1 = best_uv | empty_y | (vis == 2 ? (1u << 31u) : 0u);
                return uvec4(best_r0, r1, floatBitsToUint(cand_weight), floatBitsToUint(best_pdf));
            }
        }
    }
    return uvec4(0u, empty_y, 0u, 0u);
}

RestirReservoir restir_sample_initial(
    usampler3D grid, vec3 origin, vec3 normal, uint seed, bool two_sided, int num_candidates
) {
    return restir_unpack(restir_sample_initial_packed(
        grid, origin, normal, seed, two_sided, num_candidates, false
    ));
}

RestirReservoir restir_sample_initial(
    usampler3D grid, vec3 origin, vec3 normal, uint seed, bool two_sided
) {
    return restir_sample_initial(grid, origin, normal, seed, two_sided, restir_initial_candidates);
}

// Shade a visible reservoir with power MIS against RTGI_RAY_COUNT BSDF rays.
// RGB = direct radiance; A = 0 (none), 1 (rejected), or 2 (visible).
vec4 restir_shade_sample_from_geom(
    usampler3D grid, vec3 origin, vec3 normal, RestirReservoir r, vec3 transmittance,
    bool two_sided, uint block_id, vec3 emission, float distance_sq, float cos_x, float cos_y
) {
    if (!r.sample_data.valid || r.weight <= 0.0) {
        return vec4(0.0, 0.0, 0.0, r.count > 0u ? 1.0 : 0.0);
    }
#ifdef RTGI_RESTIR_DI
    const float mis = 1.0;
#else
    uint r_payload = texelFetch(grid, r.sample_data.cell, 0).r;
    EmitterBox box = voxel_emitter_box_from_payload(r_payload);
    vec3 rel_origin = origin - vec3(r.sample_data.cell);
    vec3 facing = emitter_facing_sides(box, rel_origin);
    int hit_axis = int(r.sample_data.face >> 1u);
    vec3 box_areas = emitter_face_areas(box);
    float inv_p_area;
    if (dot(abs(facing), vec3(1.0)) <= 1.5) {
        // Single facing side (already validated unoccluded): total_w == weights[hit_axis].
        if (facing[hit_axis] == 0.0 || box_areas[hit_axis] <= 0.0) {
            return vec4(0.0, 0.0, 0.0, 1.0);
        }
        inv_p_area = box_areas[hit_axis];
    } else {
        vec3 sides = emitter_exposed_sides(grid, r.sample_data.cell, voxel_block_id(r_payload), box, origin);
        vec3 areas = box_areas * abs(sides);
        vec3 weights = emitter_face_weights(box, sides, rel_origin);
        float total_w = dot(weights, vec3(1.0));
        if (total_w <= 0.0 || weights[hit_axis] <= 0.0 || areas[hit_axis] <= 0.0) {
            return vec4(0.0, 0.0, 0.0, 1.0);
        }
        inv_p_area = areas[hit_axis] * (total_w / weights[hit_axis]);
    }
    float pmf = query_voxel_emitter_pmf(
        origin, two_sided ? vec3(0.0) : normal, r.sample_data.cell, rt_primary_max_distance
    );
    float light_pdf = emitter_solid_angle_pdf(pmf, inv_p_area, distance_sq, cos_y);
    float bsdf_pdf = cos_x * rcp_pi;
    if (light_pdf <= 0.0 || bsdf_pdf <= 0.0) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    float mis = power_mis(emitter_nee_mis_bias * light_pdf, float(RTGI_RAY_COUNT) * bsdf_pdf);
#endif
    vec3 radiance = emission * transmittance
        * ((cos_x * cos_y * rcp_pi / max(distance_sq, 0.04)) * mis * r.weight);
    if (!rtgi_finite(vec4(radiance, 0.0)) || any(lessThan(radiance, vec3(0.0)))) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    return vec4(radiance, 2.0);
}

vec4 restir_shade_sample(
    usampler3D grid, vec3 origin, vec3 normal, RestirReservoir r, vec3 transmittance, bool two_sided
) {
    if (!r.sample_data.valid || r.weight <= 0.0) {
        return vec4(0.0, 0.0, 0.0, r.count > 0u ? 1.0 : 0.0);
    }
    uint block_id;
    vec3 emission, light_normal, delta;
    float distance_sq, cos_x, cos_y;
    if (!restir_eval_geometry(grid, origin, normal, r.sample_data, two_sided, block_id, emission,
                              light_normal, delta, distance_sq, cos_x, cos_y)) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    return restir_shade_sample_from_geom(
        grid, origin, normal, r, transmittance, two_sided, block_id, emission, distance_sq, cos_x, cos_y
    );
}

#endif // INCLUDE_LIGHTING_RT_RTGI_RESTIR
