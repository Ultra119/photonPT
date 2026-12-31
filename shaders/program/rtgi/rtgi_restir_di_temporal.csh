// Dedicated ReSTIR DI initial + temporal reuse pass (deferred1_c), split out of
// rtgi_trace.csh so path tracing, GI temporal, and DI temporal each compile with
// minimal static VGPR pressure and high Wave32 occupancy.

#include "/include/global.glsl"

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#define RTGI_USE_RESTIR_DI
#endif

#ifdef RTGI_USE_RESTIR_DI

#if RTGI_RESOLUTION == 0
const vec2 workGroupsRender = vec2(0.25, 0.25);
#elif RTGI_RESOLUTION == 2
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const vec2 workGroupsRender = vec2(0.5, 0.5);
#endif
layout(local_size_x = 8, local_size_y = 4) in;

layout(rgba32ui) uniform uimage2D rtgi_guide_even_img;
layout(rgba32ui) uniform uimage2D rtgi_guide_odd_img;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;
layout(rgba32ui) uniform uimage2D rtgi_frame_state_img;
layout(std430, binding = 3) buffer RtgiRestirDiBuffer {
    uvec4 di_reservoirs[];
};

uvec4 load_di_reservoir(ivec2 texel, ivec2 target_res, int bank) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    return idx < di_reservoirs.length() ? di_reservoirs[idx] : uvec4(0u);
}

void store_di_reservoir(ivec2 texel, ivec2 target_res, int bank, uvec4 reservoir) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    if (idx < di_reservoirs.length()) {
        di_reservoirs[idx] = reservoir;
    }
}

#include "/include/lighting/rt/voxel_samplers.glsl"

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;
#include "/include/utility/camera_motion.glsl"
uniform int frameCounter;

#include "/include/utility/random.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"
#if INFO >= 4
#define VOXEL_DDA_USE_OCCUPANCY
#endif
#include "/include/lighting/rt/voxel_dda.glsl"
#include "/include/lighting/rt/rtgi_restir.glsl"

bool restir_find_previous_tap(
    ivec2 cur_texel, float cur_linear_z,
    RtgiGrid grid, ivec2 target_res, int bank, uvec4 previous, bool prev_state_ok,
    vec3 scene_pos, vec3 world_normal, uint material,
    out ivec2 best_tap, out vec3 best_prev_world_normal
) {
    best_tap = ivec2(-1);
    best_prev_world_normal = world_normal;
    if (!prev_state_ok) {
        return false;
    }
    int prev_bank = 1 - bank;
    vec3 displacement = camera_delta();
    bool compatible = dot(displacement, displacement) < 256.0
        && uvec4(grid.full_size, grid.full_active) == imageLoad(rtgi_frame_state_img, ivec2(1, prev_bank))
        && uvec4(target_res, grid.gi_active) == imageLoad(rtgi_frame_state_img, ivec2(2, prev_bank));
    if (!compatible) {
        return false;
    }

    bool previous_even = prev_bank == 0;
    bool cam_exact_static = dot(displacement, displacement) < 1e-8
        && max_of(abs(gbufferModelView[0].xyz - gbufferPreviousModelView[0].xyz)) < 1e-5
        && max_of(abs(gbufferModelView[1].xyz - gbufferPreviousModelView[1].xyz)) < 1e-5
        && max_of(abs(gbufferModelView[2].xyz - gbufferPreviousModelView[2].xyz)) < 1e-5;
    if (cam_exact_static) {
        uvec4 p_guide = previous_even ? texelFetch(rtgi_guide_even_sampler, cur_texel, 0)
                                      : texelFetch(rtgi_guide_odd_sampler, cur_texel, 0);
        float p_d = uintBitsToFloat(p_guide.y);
        if (rtgi_guide_matches(p_guide, material) && p_d > 0.0) {
            vec3 tap_world_normal = rtgi_guide_normal(p_guide);
            float z_tol = max(0.05, 0.03 * cur_linear_z);
            if ((rtgi_is_foliage(material) || dot(world_normal, tap_world_normal) >= 0.90)
                && abs(p_d - cur_linear_z) <= z_tol) {
                best_tap = cur_texel;
                best_prev_world_normal = tap_world_normal;
                return true;
            }
        }
        // Under TAA, subpixel jitter shifts by +/-0.5px even on a stationary
        // camera; fall through to 2x2 reprojection on miss so distant roof
        // stairs and grass blades keep M=28 instead of resetting to M=2!
    }

    vec3 previous_view = transform(gbufferPreviousModelView, scene_pos + displacement);
    vec4 clip = gbufferPreviousProjection * vec4(previous_view, 1.0);
    if (!rtgi_finite(clip) || clip.w <= 0.0 || abs(clip.z) > clip.w || previous_view.z >= 0.0) {
        return false;
    }
    vec2 previous_jitter = uintBitsToFloat(previous.zw);
    vec2 previous_pixel = rtgi_raster_position(clip.xy / clip.w, grid.full_size, previous_jitter);
    if (any(lessThan(previous_pixel, vec2(0.0)))
        || any(greaterThanEqual(previous_pixel, vec2(grid.full_active)))) {
        return false;
    }

    ivec2 base;
    vec2 fraction;
    rtgi_footprint(previous_pixel, grid, base, fraction);
    vec3 prev_normal_view = mat3(gbufferPreviousModelView) * world_normal;
    float footprint = rtgi_view_footprint(-previous_view.z, grid.gi_active, gbufferPreviousProjection);
    float grazing = max(abs(dot(prev_normal_view, normalize(previous_view))), 0.02);
    float max_chord = min(6.0, 0.10 + 2.5 * footprint / grazing);
    bool is_foliage = rtgi_is_foliage(material);

    vec2 p_inv_proj = vec2(rcp(gbufferPreviousProjection[0].x), rcp(gbufferPreviousProjection[1].y));
    vec2 p_ndc_scale = 2.0 * rcp(vec2(grid.full_size) * taau_render_scale);
    vec2 p_ndc_base = (vec2(0.5) - previous_jitter) * p_ndc_scale - 1.0
        + vec2(gbufferPreviousProjection[2].x, gbufferPreviousProjection[2].y);

    float best_w = 0.0;

    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            ivec2 tap = base + offset;
            float w = rtgi_bilinear_weight(offset, fraction);
            if (w <= 0.0 || !rtgi_in_bounds(tap, grid.gi_active)) {
                continue;
            }
            uvec4 p_guide = previous_even ? texelFetch(rtgi_guide_even_sampler, tap, 0)
                                          : texelFetch(rtgi_guide_odd_sampler, tap, 0);
            float p_d = uintBitsToFloat(p_guide.y);
            if (!rtgi_guide_matches(p_guide, material) || !(p_d > 0.0)) {
                continue;
            }
            vec3 tap_world_normal = rtgi_guide_normal(p_guide);
            if (!is_foliage && dot(world_normal, tap_world_normal) < 0.85) {
                continue;
            }
            vec2 p_px = vec2(p_guide.x & 65535u, p_guide.x >> 16u);
            vec3 p_view = vec3((p_px * p_ndc_scale + p_ndc_base) * p_inv_proj, -1.0) * p_d;
            vec3 tap_view_normal = mat3(gbufferPreviousModelView) * tap_world_normal;
            w *= is_foliage
                ? rtgi_foliage_weight(p_view - previous_view, prev_normal_view,
                                      tap_view_normal, material, 0.65)
                : rtgi_geometry_weight(p_view - previous_view, prev_normal_view,
                                       tap_view_normal, footprint, max_chord);
            if (w > best_w) {
                best_w = w;
                best_tap = tap;
                best_prev_world_normal = tap_world_normal;
            }
        }
    }
    return best_w > 0.0;
}

RestirReservoir restir_temporal_reuse(
    bool prev_found, ivec2 best_tap, ivec2 target_res, uint prev_norm_p, int prev_bank,
    vec3 origin, uint norm_p, uvec4 initial_p, uint seed, bool two_sided, bool start_is_air,
    bool borrowed_spatial, inout bool emitter_removed, out uint prev_bounce_witness_p
) {
    prev_bounce_witness_p = 0u;
    if (!prev_found) {
        return restir_unpack(initial_p);
    }

    uvec4 packed_prev = load_di_reservoir(best_tap, target_res, prev_bank);
    ivec3 grid_shift = camera_grid_shift();
    ivec3 witness_cell;
    if (restir_unpack_bounce_witness(packed_prev, witness_cell)) {
        witness_cell -= grid_shift;
        if (is_inside_voxel_grid(witness_cell)) {
            if (!emitter_index_member(texelFetch(voxel_sampler, witness_cell, 0).r)) {
                emitter_removed = true;
            } else {
                prev_bounce_witness_p = restir_pack_bounce_witness(witness_cell);
            }
        }
    }
    RestirReservoir prev = restir_unpack(packed_prev);
    if (prev.count == 0u) {
        return restir_unpack(initial_p);
    }

    float p0_of_1 = 0.0;
    int prev_vis = 0;
    if (prev.sample_data.valid && prev.weight > 0.0 && prev.target_pdf > 0.0) {
        RestirSample shifted_prev = prev.sample_data;
        shifted_prev.cell -= grid_shift;
        if (is_inside_voxel_grid(shifted_prev.cell)
            && !emitter_index_member(texelFetch(voxel_sampler, shifted_prev.cell, 0).r)) {
            emitter_removed = true;
        }
        vec3 wn_eval = rtgi_guide_normal(uvec4(0u, 0u, norm_p, 0u));
        vec4 cand_dp = restir_eval_cand_pdf_delta(
            voxel_sampler, origin, wn_eval, shifted_prev, two_sided
        );
        if (cand_dp.w > 0.0) {
            prev_vis = restir_trace_visibility_tinted(
                voxel_sampler, origin, shifted_prev.cell,
                cand_dp.xyz, dot(cand_dp.xyz, cand_dp.xyz), start_is_air
            );
            if (prev_vis > 0) {
                p0_of_1 = cand_dp.w;
            }
        }
    }

    // Re-unpack prev & initial reservoirs and decode normals AFTER prev visibility
    // DDA so none of those VGPRs overlap with trace_voxel_segment().
    prev = restir_unpack(packed_prev);
    prev.count = min(prev.count, borrowed_spatial ? 6u : restir_temporal_cap);
    prev.sample_data.cell -= grid_shift;

    RestirReservoir initial = restir_unpack(initial_p);
    RestirReservoir combined = restir_empty_reservoir();
    float m0_count = float(initial.count);
    float m1_count = float(prev.count);

    if (initial.sample_data.valid && initial.weight > 0.0 && initial.target_pdf > 0.0) {
        vec3 world_normal = rtgi_guide_normal(uvec4(0u, 0u, norm_p, 0u));
        vec3 best_prev_world_normal = decode_unit_vector(unpackUnorm2x16(prev_norm_p));
        float p0_of_0 = initial.target_pdf;
        float p1_of_0 = dot(best_prev_world_normal, world_normal) > 0.9999
            ? p0_of_0
            : restir_eval_cand_pdf_delta(
                voxel_sampler, origin, best_prev_world_normal,
                initial.sample_data, two_sided
            ).w;
        float m0 = (m0_count * p0_of_0) / max(m0_count * p0_of_0 + m1_count * p1_of_0, 1e-20);
        float w0 = m0 * p0_of_0 * initial.weight;
        if (restir_update(combined, initial.sample_data, w0, p0_of_0, random_dimension(seed, 0))) {
            combined.tinted = initial.tinted;
        }
    }

    if (prev_vis > 0) {
        float p1_of_1 = prev.target_pdf;
        float m1 = (m1_count * p1_of_1) / max(m1_count * p1_of_1 + m0_count * p0_of_1, 1e-20);
        float w1 = m1 * p0_of_1 * prev.weight;
        if (restir_update(combined, prev.sample_data, w1, p0_of_1, random_dimension(seed, 1))) {
            combined.tinted = (prev_vis == 2);
        }
    }

    combined.count = min(initial.count + prev.count, restir_temporal_cap);
    if (combined.sample_data.valid && combined.target_pdf > 0.0 && combined.w_sum > 0.0) {
        combined.weight = combined.w_sum / combined.target_pdf;
    } else {
        combined.sample_data = restir_empty_sample();
        combined.weight = 0.0;
        combined.target_pdf = 0.0;
    }
    return combined;
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    int bank = frameCounter & 1;
    bool even = bank == 0;
    ivec2 target_res = even ? imageSize(rtgi_guide_even_img) : imageSize(rtgi_guide_odd_img);
    if (!rtgi_in_bounds(texel, target_res)) {
        return;
    }

    int prev_bank = 1 - bank;
    bool has_emitters = has_voxel_emitters();
    uvec4 prev_hdr = imageLoad(rtgi_frame_state_img, ivec2(0, prev_bank));
    bool prev_state_ok = prev_hdr.y == rtgi_frame_tag
        && rtgi_previous_frame(prev_hdr.x, uint(frameCounter));
    uvec4 prev_di_stamp = prev_state_ok ? imageLoad(rtgi_frame_state_img, ivec2(3, prev_bank)) : uvec4(0u);
    uvec4 prev_bw_stamp = prev_state_ok ? imageLoad(rtgi_frame_state_img, ivec2(4, prev_bank)) : uvec4(0u);
    bool prev_di_active = prev_state_ok && prev_di_stamp.x == prev_hdr.x && prev_di_stamp.y == rtgi_frame_tag;
    bool prev_bw_active = prev_state_ok && prev_bw_stamp.x == prev_hdr.x && prev_bw_stamp.y == rtgi_frame_tag;
    bool prev_any_emitter_seen = prev_di_active || prev_bw_active;

    if (!has_emitters && !prev_any_emitter_seen) {
        return;
    }

#if INFO <= 3
    bool full_di = !prev_state_ok || prev_any_emitter_seen;
    int probe_slot = (texel.x & 3) | ((texel.y & 3) << 2);
    bool probe_di = full_di || (probe_slot == (frameCounter & 15));
    int di_candidates = full_di ? restir_initial_candidates : 1;
#else
    const bool full_di = true;
    const bool probe_di = true;
    const int di_candidates = restir_initial_candidates;
#endif
    if (has_emitters && !probe_di) {
        return;
    }

    uvec4 guide = even ? imageLoad(rtgi_guide_even_img, texel)
                       : imageLoad(rtgi_guide_odd_img, texel);
    if ((guide.w & rtgi_guide_covered) == 0u || (guide.w & rtgi_guide_raw_valid) == 0u) {
        if (has_emitters) {
            store_di_reservoir(texel, target_res, bank, uvec4(0u));
        }
        return;
    }

    uvec4 frame = imageLoad(rtgi_frame_state_img, ivec2(0, bank));
    uvec4 full_layout = imageLoad(rtgi_frame_state_img, ivec2(1, bank));
    uvec4 gi_layout = imageLoad(rtgi_frame_state_img, ivec2(2, bank));
    RtgiGrid grid = RtgiGrid(ivec2(full_layout.xy), ivec2(full_layout.zw), ivec2(gi_layout.zw));
    vec2 jitter = uintBitsToFloat(frame.zw);

    vec3 view_pos;
    if (!rtgi_view_from_guide(guide, grid.full_size, jitter, gbufferProjection, view_pos)) {
        if (has_emitters) {
            store_di_reservoir(texel, target_res, bank, uvec4(0u));
        }
        return;
    }
    vec3 scene_pos = transform(gbufferModelViewInverse, view_pos);
    vec3 voxel_pos = scene_to_voxel_space(scene_pos);
    if (any(lessThan(voxel_pos, vec3(0.0))) || any(greaterThanEqual(voxel_pos, rt_voxel_size_f))) {
        if (has_emitters) {
            store_di_reservoir(texel, target_res, bank, uvec4(0u));
        }
        return;
    }

    uint pixel_key = guide.x;
    uint norm_p = guide.z;
    float cur_linear_z = uintBitsToFloat(guide.y);
    vec3 world_normal = rtgi_guide_normal(guide);
    uint material = rtgi_guide_material(guide);
    bool two_sided = rtgi_is_foliage(material);

#if INFO <= 3 && (defined RTGI_RESTIR_GI || defined RTGI_WORLD_CACHE) && GI_DEBUG != GI_DEBUG_EMITTER
    // Wave32-aligned 4-phase hold strictly for already-lit, fully converged
    // (M >= 24) stationary half-res tiles: empty/shadowed pixels and unconverged
    // distant/edge pixels ALWAYS run at 100% full rate + 4 candidates!
    uint wg_phase = (gl_WorkGroupID.x & 1u) | ((gl_WorkGroupID.y & 1u) << 1u);
    if (has_emitters && prev_any_emitter_seen && prev_state_ok
        && wg_phase != (uint(frameCounter) & 3u)) {
        vec3 disp0 = camera_delta();
        bool cam_static0 = dot(disp0, disp0) < 1e-8
            && max_of(abs(gbufferModelView[0].xyz - gbufferPreviousModelView[0].xyz)) < 1e-5
            && max_of(abs(gbufferModelView[1].xyz - gbufferPreviousModelView[1].xyz)) < 1e-5
            && max_of(abs(gbufferModelView[2].xyz - gbufferPreviousModelView[2].xyz)) < 1e-5
            && uvec4(grid.full_size, grid.full_active) == imageLoad(rtgi_frame_state_img, ivec2(1, prev_bank))
            && uvec4(target_res, grid.gi_active) == imageLoad(rtgi_frame_state_img, ivec2(2, prev_bank));
        if (cam_static0) {
            uvec4 p_guide = (prev_bank == 0) ? texelFetch(rtgi_guide_even_sampler, texel, 0)
                                             : texelFetch(rtgi_guide_odd_sampler, texel, 0);
            float p_d = uintBitsToFloat(p_guide.y);
            if (rtgi_guide_matches(p_guide, material) && p_d > 0.0
                && abs(p_d - cur_linear_z) <= max(0.05, 0.03 * cur_linear_z)
                && (two_sided || dot(world_normal, rtgi_guide_normal(p_guide)) >= 0.90)) {
                uvec4 p_res = load_di_reservoir(texel, target_res, prev_bank);
                uint p_cnt = (p_res.y >> 20u) & 2047u;
                if ((p_res.x >> 31u) != 0u && p_cnt >= 24u) {
                    bool still_valid = true;
                    bool hold_removed = false;
                    if ((p_res.x >> 31u) != 0u) {
                        ivec3 p_cell = ivec3(
                            int(p_res.x & 1023u),
                            int((p_res.x >> 10u) & 255u),
                            int((p_res.x >> 18u) & 1023u)
                        );
                        if (!is_inside_voxel_grid(p_cell)
                            || !emitter_index_member(texelFetch(voxel_sampler, p_cell, 0).r)) {
                            still_valid = false;
                            hold_removed = true;
                        }
                    } else if ((p_res.x & restir_bounce_witness_bit) != 0u) {
                        ivec3 w_cell = ivec3(
                            int(p_res.x & 1023u),
                            int((p_res.x >> 10u) & 255u),
                            int((p_res.x >> 18u) & 1023u)
                        );
                        if (!is_inside_voxel_grid(w_cell)
                            || !emitter_index_member(texelFetch(voxel_sampler, w_cell, 0).r)) {
                            still_valid = false;
                            hold_removed = true;
                        }
                    }
                    if (still_valid) {
                        store_di_reservoir(texel, target_res, bank, p_res);
                        if ((p_res.x >> 31u) != 0u
                            && imageLoad(rtgi_frame_state_img, ivec2(3, bank)).x != uint(frameCounter)) {
                            imageStore(rtgi_frame_state_img, ivec2(3, bank),
                                       uvec4(uint(frameCounter), rtgi_frame_tag, 0u, 0u));
                        }
                        if ((p_res.x & restir_bounce_witness_bit) != 0u
                            && imageLoad(rtgi_frame_state_img, ivec2(4, bank)).x != uint(frameCounter)) {
                            imageStore(rtgi_frame_state_img, ivec2(4, bank),
                                       uvec4(uint(frameCounter), rtgi_frame_tag, 0u, 0u));
                        }
                        return;
                    } else if (hold_removed) {
                        guide.w |= rtgi_guide_emitter_changed;
                        if (even) {
                            imageStore(rtgi_guide_even_img, texel, guide);
                        } else {
                            imageStore(rtgi_guide_odd_img, texel, guide);
                        }
                    }
                }
            }
        }
    }
#endif

    vec4 origin_air = rtgi_receiver_origin_air(voxel_sampler, voxel_pos, world_normal, material);
    vec3 origin = origin_air.xyz;
    bool start_is_air = origin_air.w > 0.5;

    uint seed = lowbias32(pixel_key) ^ lowbias32(uint(frameCounter) + 0xc2b2ae35u);

    ivec2 prev_tap = ivec2(-1);
    vec3 prev_world_normal = world_normal;
    bool prev_found = prev_any_emitter_seen && restir_find_previous_tap(
        texel, cur_linear_z, grid, target_res, bank, prev_hdr, prev_state_ok,
        scene_pos, world_normal, material, prev_tap, prev_world_normal
    );
    bool borrowed_spatial = false;
#if INFO <= 3 && (defined RTGI_RESTIR_GI || defined RTGI_WORLD_CACHE) && GI_DEBUG != GI_DEBUG_EMITTER
    // Spatial-temporal emitter propagation for distant/weak/empty half-res
    // pixels (overcomes underground-lava octree dilution on distant roofs &
    // grass!): borrows a coplanar lit neighbor from prev_bank, verified by
    // exact visibility at `origin` inside restir_temporal_reuse (0 shadow leak!).
    if (has_emitters && prev_found) {
        uvec4 p_cur = load_di_reservoir(prev_tap, target_res, prev_bank);
        bool p_empty = (p_cur.x >> 31u) == 0u;
        float cur_pdf = p_empty ? 0.0 : uintBitsToFloat(p_cur.w);
        if (p_empty || (cur_pdf < 0.05 && (((texel.x + texel.y + frameCounter) & 1) == 0))) {
            bool prev_even = (prev_bank == 0);
            int rot = (frameCounter + (texel.x ^ texel.y)) & 3;
            float z_tol = max(0.08, 0.05 * cur_linear_z);
            float best_npdf = max(cur_pdf * 2.5, 1e-6);
            for (int si = 0; si < 2; ++si) {
                int r = (si == 0) ? 2 : 5;
                ivec2 off = (rot == 0) ? ivec2(r, 0)
                    : ((rot == 1) ? ivec2(-r, 0) : ((rot == 2) ? ivec2(0, r) : ivec2(0, -r)));
                ivec2 nb = prev_tap + off;
                if (!rtgi_in_bounds(nb, grid.gi_active)) {
                    continue;
                }
                uvec4 nb_res = load_di_reservoir(nb, target_res, prev_bank);
                if ((nb_res.x >> 31u) == 0u) {
                    continue;
                }
                float nb_pdf = uintBitsToFloat(nb_res.w);
                if (!(nb_pdf > best_npdf)) {
                    continue;
                }
                uvec4 nb_g = prev_even ? texelFetch(rtgi_guide_even_sampler, nb, 0)
                                       : texelFetch(rtgi_guide_odd_sampler, nb, 0);
                float nb_d = uintBitsToFloat(nb_g.y);
                if (!rtgi_guide_matches(nb_g, material) || !(nb_d > 0.0)
                    || abs(nb_d - cur_linear_z) > z_tol) {
                    continue;
                }
                vec3 nb_wn = rtgi_guide_normal(nb_g);
                if (!two_sided && dot(world_normal, nb_wn) < 0.90) {
                    continue;
                }
                best_npdf = nb_pdf;
                prev_tap = nb;
                prev_world_normal = nb_wn;
                borrowed_spatial = true;
            }
        }
    }
#endif
    // Pack texel, prev_tap (+ borrowed flag in bit 30), and prev_world_normal tightly
    // across restir_sample_initial so deferred1_c stays within 96 VGPR (10W).
    uint texel_p = uint(texel.x) | (uint(texel.y) << 16u);
    uint prev_tap_p = prev_found
        ? ((uint(prev_tap.x) & 16383u) | ((uint(prev_tap.y) & 16383u) << 14u)
           | (borrowed_spatial ? (1u << 30u) : 0u))
        : 0xFFFFFFFFu;
    uint prev_norm_p = packUnorm2x16(encode_unit_vector(prev_world_normal));

    bool emitter_removed = false;
    uint prev_bounce_witness_p = 0u;
    uvec4 packed_reservoir = uvec4(0u);

    uvec4 initial_p = uvec4(0u);
    if (has_emitters) {
        int cand_n = di_candidates;
#if INFO <= 3
        // Already-lit, fully converged half-res pixels (>= 24 frames) only need
        // 2 fresh RIS candidates per frame; empty/distant/disoccluded pixels keep
        // full 4 candidates for clean convergence!
        if (prev_any_emitter_seen && prev_tap_p != 0xFFFFFFFFu && (prev_tap_p & (1u << 30u)) == 0u && cand_n > 2) {
            ivec2 pt_chk = ivec2(int(prev_tap_p & 16383u), int((prev_tap_p >> 14u) & 16383u));
            uvec4 prev_chk = load_di_reservoir(pt_chk, target_res, prev_bank);
            uint p_cnt = (prev_chk.y >> 20u) & 2047u;
            if ((prev_chk.x >> 31u) != 0u && p_cnt >= 24u) {
                cand_n = 2;
            }
        }
#endif
        // On freshly disoccluded screen edges (!prev_found, 0% when stationary),
        // retry once if the first RIS winner was occluded so sharp camera turns
        // populate visible emitters on Frame 1 instead of leaving empty 16x8 tiles.
        int max_attempts = (prev_tap_p == 0xFFFFFFFFu && cand_n >= 2) ? 2 : 1;
        for (int att = 0; att < max_attempts; ++att) {
            uint att_seed = lowbias32(seed ^ (att == 0 ? 0x85ebca77u : 0x27d4eb2du));
            initial_p = restir_sample_initial_packed(
                voxel_sampler, origin, world_normal, att_seed,
                two_sided, cand_n, start_is_air
            );
            if ((initial_p.x >> 31u) != 0u) {
                break;
            }
        }
    }
    if (prev_any_emitter_seen && prev_tap_p != 0xFFFFFFFFu) {
        ivec2 pt = ivec2(int(prev_tap_p & 16383u), int((prev_tap_p >> 14u) & 16383u));
        bool was_borrowed = (prev_tap_p & (1u << 30u)) != 0u;
        RestirReservoir temporal_res = restir_temporal_reuse(
            true, pt, target_res, prev_norm_p, prev_bank,
            origin, norm_p, initial_p, lowbias32(seed ^ 0xc2b2ae3du), two_sided, start_is_air,
            was_borrowed, emitter_removed, prev_bounce_witness_p
        );
        packed_reservoir = has_emitters ? restir_pack(temporal_res) : uvec4(0u);
    } else {
        packed_reservoir = initial_p;
    }
    ivec2 out_texel = ivec2(int(texel_p & 65535u), int(texel_p >> 16u));
    if (has_emitters && (packed_reservoir.x >> 31u) == 0u) {
        uvec4 existing = load_di_reservoir(out_texel, target_res, bank);
        ivec3 cur_witness;
        if (restir_unpack_bounce_witness(existing, cur_witness)) {
            packed_reservoir.x = existing.x;
        } else if (prev_bounce_witness_p != 0u) {
            packed_reservoir.x = prev_bounce_witness_p;
        }
    }

    store_di_reservoir(out_texel, target_res, bank, packed_reservoir);

    if ((packed_reservoir.x >> 31u) != 0u
        && imageLoad(rtgi_frame_state_img, ivec2(3, bank)).x != uint(frameCounter)) {
        imageStore(rtgi_frame_state_img, ivec2(3, bank),
                   uvec4(uint(frameCounter), rtgi_frame_tag, 0u, 0u));
    }
    if ((packed_reservoir.x & restir_bounce_witness_bit) != 0u
        && imageLoad(rtgi_frame_state_img, ivec2(4, bank)).x != uint(frameCounter)) {
        imageStore(rtgi_frame_state_img, ivec2(4, bank),
                   uvec4(uint(frameCounter), rtgi_frame_tag, 0u, 0u));
    }
    if (emitter_removed) {
        uvec4 cur_guide = even ? imageLoad(rtgi_guide_even_img, out_texel)
                               : imageLoad(rtgi_guide_odd_img, out_texel);
        cur_guide.w |= rtgi_guide_emitter_changed;
        if (even) {
            imageStore(rtgi_guide_even_img, out_texel, cur_guide);
        } else {
            imageStore(rtgi_guide_odd_img, out_texel, cur_guide);
        }
    }
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
