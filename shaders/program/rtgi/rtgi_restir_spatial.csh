// Spatial ReSTIR DI & ReSTIR GI reuse (unbiased canonical Pairwise MIS)
// combined into rtgi_raw_img before temporal accumulation.

#include "/include/global.glsl"

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#define RTGI_USE_RESTIR_DI
#endif

// Split-pass macros allow deferred1_b (DI-only) and deferred1_c (GI + WorldCache)
// to compile as separate low-VGPR kernels with zero cross-stage register bloat.
#if defined RTGI_SPATIAL_STAGE_DI
#define RTGI_SPATIAL_DO_DI
#if !defined RTGI_RESTIR_GI && !defined RTGI_WORLD_CACHE
#define RTGI_SPATIAL_FINALIZE
#endif
#elif defined RTGI_SPATIAL_STAGE_GI
#ifdef RTGI_RESTIR_GI
#define RTGI_SPATIAL_DO_GI
#endif
#ifdef RTGI_WORLD_CACHE
#define RTGI_SPATIAL_DO_WC
#endif
#define RTGI_SPATIAL_FINALIZE
#else
// Monolithic fallback (if included without stage selector).
#ifdef RTGI_USE_RESTIR_DI
#define RTGI_SPATIAL_DO_DI
#endif
#ifdef RTGI_RESTIR_GI
#define RTGI_SPATIAL_DO_GI
#endif
#ifdef RTGI_WORLD_CACHE
#define RTGI_SPATIAL_DO_WC
#endif
#define RTGI_SPATIAL_FINALIZE
#endif

#if (defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI) || defined RTGI_SPATIAL_DO_GI || defined RTGI_SPATIAL_DO_WC

#if RTGI_RESOLUTION == 0
const vec2 workGroupsRender = vec2(0.25, 0.25);
#elif RTGI_RESOLUTION == 2
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const vec2 workGroupsRender = vec2(0.5, 0.5);
#endif
layout(local_size_x = 8, local_size_y = 4) in;

layout(rgba16f) uniform image2D rtgi_raw_img;
#if GI_DEBUG == GI_DEBUG_EMITTER && defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
layout(rgba16f) writeonly uniform image2D rtgi_emitter_debug_img;
#endif

#include "/include/lighting/rt/voxel_samplers.glsl"
uniform usampler2D rtgi_frame_state_sampler;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;
#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
uniform sampler2D depthtex2;
layout(std430, binding = 3) readonly buffer RtgiRestirDiBuffer {
    uvec4 di_reservoirs[];
};
#endif

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
#ifdef RTGI_SPATIAL_DO_WC
#include "/include/utility/camera_motion.glsl"
#else
uniform vec3 cameraPosition;
#endif
uniform int frameCounter;

#include "/include/utility/random.glsl"
#include "/include/utility/stbn.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"
#if defined RTGI_EMITTER_SAMPLING && INFO >= 4
// See rtgi_trace.csh: keep 4-level occupancy skip on Screenshot only.
#define VOXEL_DDA_USE_OCCUPANCY
#else
#define VOXEL_DDA_AIR_PREFETCH 4
#endif
#include "/include/lighting/rt/voxel_dda.glsl"
#ifdef RTGI_SPATIAL_DO_WC
#include "/include/lighting/rt/rtgi_world_cache.glsl"
#endif
#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
#include "/include/lighting/rt/rtgi_restir.glsl"
#endif
#ifdef RTGI_SPATIAL_DO_GI
#include "/include/lighting/rt/rtgi_restir_gi.glsl"

layout(std430, binding = 0) buffer RtgiRestirGiBuffer {
    RestirGiSlot gi_reservoirs[];
};

RestirGiSlot load_gi_reservoir(ivec2 texel, ivec2 target_res, int bank) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    if (idx < gi_reservoirs.length()) {
        return gi_reservoirs[idx];
    }
    return RestirGiSlot(uvec4(0u), uvec4(0u));
}

uint load_gi_reservoir_count(ivec2 texel, ivec2 target_res, int bank) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    if (idx < gi_reservoirs.length()) {
        return (gi_reservoirs[idx].w1.x >> 16u) & 63u;
    }
    return 0u;
}

void store_gi_reservoir(ivec2 texel, ivec2 target_res, int bank, RestirGiSlot slot) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    if (idx < gi_reservoirs.length()) {
        gi_reservoirs[idx] = slot;
    }
}
#endif

#ifdef RTGI_SPATIAL_DO_GI
const int restir_spatial_max_neighbors = 4;
const int restir_di_spatial_max_neighbors = 3;
#elif INFO <= 2
const int restir_spatial_max_neighbors = 2;
const int restir_di_spatial_max_neighbors = 2;
#else
const int restir_spatial_max_neighbors = 3;
const int restir_di_spatial_max_neighbors = 3;
#endif

uvec4 load_guide(ivec2 texel, bool even) {
    return even ? texelFetch(rtgi_guide_even_sampler, texel, 0)
                : texelFetch(rtgi_guide_odd_sampler, texel, 0);
}

#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
uvec4 load_reservoir(ivec2 texel, ivec2 target_res, int bank) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    return idx < di_reservoirs.length() ? di_reservoirs[idx] : uvec4(0u);
}
#endif

void store_debug_emitter(ivec2 texel, vec4 emitter) {
#if GI_DEBUG == GI_DEBUG_EMITTER && defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
    if (!rtgi_finite(emitter)) {
        emitter = vec4(0.0);
    }
    imageStore(rtgi_emitter_debug_img, texel, min(max0(emitter), vec4(65504.0)));
#endif
}

vec3 finalize_raw(ivec2 texel, vec4 raw, vec3 added_rgb, bool valid_added, out bool ok_final) {
    ok_final = false;
    if (!valid_added || !rtgi_finite(raw) || any(lessThan(raw.rgb, vec3(0.0)))) {
        imageStore(rtgi_raw_img, texel, vec4(0.0, 0.0, 0.0, -2.0));
        return vec3(0.0);
    }
    vec3 combined = raw.rgb + added_rgb;
    float lum = dot(combined, luminance_weights);
    if (!rtgi_finite(vec4(combined, lum))) {
        imageStore(rtgi_raw_img, texel, vec4(0.0, 0.0, 0.0, -2.0));
        return vec3(0.0);
    }
#ifdef RTGI_SPATIAL_FINALIZE
    float scale = min(1.0, 65504.0 / max(max_of(combined), eps));
    if (RTGI_MAX_RADIANCE > 0.0) {
        scale = min(scale, RTGI_MAX_RADIANCE / max(lum, eps));
    }
    vec3 final_rgb = combined * scale;
#else
    float scale = min(1.0, 65504.0 / max(max_of(combined), eps));
    vec3 final_rgb = combined * scale;
#endif
    imageStore(rtgi_raw_img, texel, vec4(final_rgb, raw.a));
    ok_final = true;
    return final_rgb;
}

#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
// Short-range screen-space contact shadow toward the winning blocklight emitter
// using depthtex2 (opaque/cutout world before hand). Captures blade-accurate
// shadows from short grass, tall grass, flowers, ferns, crops, vines, fences,
// and mobs without voxelizing non-solid plants into the 3D DDA grid.
float rtgi_blocklight_contact_shadow(
    vec3 center_view,
    vec3 world_normal,
    vec3 delta_world,
    float dist_sq,
    RtgiGrid grid,
    vec2 jitter,
    float dither
) {
    float view_depth = -center_view.z;
    if (view_depth > 28.0 || !(dist_sq > 0.04)) {
        return 1.0;
    }
    float dist = sqrt(dist_sq);
    // Stop strictly before the emitter surface so the emitter never self-shadows.
    float max_dist = min(2.2, dist - 0.28);
    if (max_dist <= 0.12) {
        return 1.0;
    }

    vec3 light_dir_view = mat3(gbufferModelView) * (delta_world / dist);
    vec3 view_normal = mat3(gbufferModelView) * world_normal;
    // Lift slightly off the receiver surface to avoid flat/grazing self-shadowing
    // while staying below low grass blades and flower stems.
    vec3 ray_start = center_view + view_normal * (0.015 + 0.002 * view_depth);

    const int steps = 8;
    const float inv_steps = 1.0 / float(steps);
    float proj_z = gbufferProjection[2].z;
    float proj_w = gbufferProjection[3].z;

    for (int i = 0; i < steps; ++i) {
        float u = (float(i) + dither) * inv_steps;
        // Quadratic spacing keeps dense root precision near grass blades
        // while reaching up to 2.2 blocks for tall grass shadows.
        float frac = u * u;
        vec3 ray_pos = ray_start + light_dir_view * (frac * max_dist);
        if (ray_pos.z >= -0.05) {
            break;
        }
        vec4 clip = gbufferProjection * vec4(ray_pos, 1.0);
        if (clip.w <= 0.0) {
            break;
        }
        vec2 ndc = clip.xy / clip.w;
        vec2 screen_px = rtgi_raster_position(ndc, grid.full_size, jitter);
        ivec2 sample_px = ivec2(floor(screen_px));
        if (!rtgi_in_bounds(sample_px, grid.full_active)) {
            break;
        }
        float depth_sample = texelFetch(depthtex2, sample_px, 0).x;
        if (depth_sample >= 1.0) {
            continue;
        }
        float sample_z = -proj_w / (depth_sample * 2.0 - 1.0 + proj_z);
        float ray_depth = -ray_pos.z;
        float dz = sample_z - ray_pos.z;
        float z_bias = 0.015 + 0.003 * ray_depth;
        float step_len = (2.0 * u * inv_steps) * max_dist;
        float z_thick = clamp(max(0.20 + 0.025 * ray_depth, step_len * 1.1), 0.20, 0.60);
        if (dz > z_bias && dz < z_thick) {
            float dist_fade = 1.0 - smoothstep(0.72, 1.0, frac);
            vec2 edge = min(screen_px, vec2(grid.full_active) - screen_px);
            float edge_fade = smoothstep(0.0, 24.0, min(edge.x, edge.y));
            return 1.0 - dist_fade * edge_fade;
        }
    }
    return 1.0;
}
#endif

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 target_res = imageSize(rtgi_raw_img);
    if (!rtgi_in_bounds(texel, target_res)) {
        return;
    }

    int bank = frameCounter & 1;
    bool even = bank == 0;
#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
    uvec4 di_stamp = texelFetch(rtgi_frame_state_sampler, ivec2(3, bank), 0);
    bool run_di = has_voxel_emitters()
        && di_stamp.x == uint(frameCounter) && di_stamp.y == rtgi_frame_tag;
#if !defined RTGI_SPATIAL_DO_GI && !defined RTGI_SPATIAL_DO_WC && !defined RTGI_SPATIAL_FINALIZE
    // Split DI-only stage: when zero pixels saw a visible emitter in deferred1_a,
    // exit uniformly before loading guides or rtgi_raw_img.
    if (!run_di) {
        store_debug_emitter(texel, vec4(0.0));
        return;
    }
#endif
#else
    const bool run_di = false;
#endif

    uvec4 guide = load_guide(texel, even);
    if ((guide.w & rtgi_guide_covered) == 0u || (guide.w & rtgi_guide_raw_valid) == 0u) {
#ifdef RTGI_SPATIAL_DO_GI
        store_gi_reservoir(texel, target_res, restir_gi_history_bank, RestirGiSlot(uvec4(0u), uvec4(0u)));
#endif
        store_debug_emitter(texel, vec4(0.0));
        return;
    }

    vec4 raw = imageLoad(rtgi_raw_img, texel);
#if !defined RTGI_SPATIAL_DO_GI && !defined RTGI_SPATIAL_DO_WC
    if (!run_di) {
        bool dummy_ok;
        finalize_raw(texel, raw, vec3(0.0), true, dummy_ok);
        store_debug_emitter(texel, vec4(0.0));
        return;
    }
#endif

    uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, bank), 0);
    uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, bank), 0);
    uvec4 gi_layout = texelFetch(rtgi_frame_state_sampler, ivec2(2, bank), 0);
    RtgiGrid grid = RtgiGrid(ivec2(full_layout.xy), ivec2(full_layout.zw), ivec2(gi_layout.zw));
    vec2 jitter = uintBitsToFloat(frame.zw);

    vec3 center_view;
    if (!rtgi_view_from_guide(guide, grid.full_size, jitter, gbufferProjection, center_view)) {
#ifdef RTGI_SPATIAL_DO_GI
        store_gi_reservoir(texel, target_res, restir_gi_history_bank, RestirGiSlot(uvec4(0u), uvec4(0u)));
#endif
        bool dummy_ok;
        finalize_raw(texel, raw, vec3(0.0), true, dummy_ok);
        store_debug_emitter(texel, vec4(0.0));
        return;
    }

    vec3 world_normal = rtgi_guide_normal(guide);
    uint material = rtgi_guide_material(guide);
    bool two_sided = rtgi_is_foliage(material);
    vec3 scene_pos = transform(gbufferModelViewInverse, center_view);
    vec3 voxel_pos = scene_to_voxel_space(scene_pos);
#if (defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI) || defined RTGI_SPATIAL_DO_GI
    vec3 origin = vec3(0.0);
    ivec2 neighbor_tap[restir_spatial_max_neighbors];
    vec3 neighbor_origin[restir_spatial_max_neighbors];
    vec3 neighbor_normal[restir_spatial_max_neighbors];
    int valid_neighbors = 0;
    uint pixel_key = uint(texel.x) | (uint(texel.y) << 16u);
    uint seed = lowbias32(pixel_key ^ 0x517cc1b7u) ^ lowbias32(uint(frameCounter) + 0x94d049bbu);

#ifdef RTGI_SPATIAL_DO_GI
    const bool run_spatial = true;
#else
    bool run_spatial = run_di;
#endif
    if (run_spatial) {
        origin = rtgi_receiver_origin(voxel_sampler, voxel_pos, world_normal, material);

        vec3 view_normal = mat3(gbufferModelView) * world_normal;
        float footprint = rtgi_view_footprint(-center_view.z, grid.gi_active, gbufferProjection);
        float grazing = max(abs(dot(view_normal, normalize(center_view))), 0.02);
        float max_chord = min(2.0, 0.25 + 3.0 * footprint / grazing);

#if RTGI_RESOLUTION == 0
        const float max_search_radius = 6.0;
#elif RTGI_RESOLUTION == 2
        const float max_search_radius = 16.0;
#else
        const float max_search_radius = 10.0;
#endif
        // Bound spatial reuse in world space (~0.35 blocks) so distant 15-20m
        // surfaces never clone correlated emitter reservoirs into 1-block blobs.
        float search_radius = min(max_search_radius, max(2.5, 0.35 / max(footprint, 1e-4)));

        // Shared geometry-validated spatial neighbor search for ReSTIR DI and GI.
        // Offset STBN tile from deferred1_a so spatial disk rotation is decorrelated
        // from primary ray directions while shaping spatial reuse noise into blue noise.
        // Radial stratification puts closer taps first (consumed by DI + GI) and wider
        // taps later (propagating GI bounce hits rapidly across dim walls).
        vec4 stbn_sp = sample_stbn(texel + ivec2(17, 31), frameCounter);

        float base_angle = stbn_sp.b * tau;
#if INFO <= 3
        // Foliage/canopy pixels already use 3D temporal + 4-pass SVGF filtering
        // and pass both hemispheres on cosine tests; cap their spatial search to
        // 2 neighbors on gameplay tiers while keeping full 4-neighbor GI on walls.
        int spatial_budget = two_sided
            ? min(restir_spatial_max_neighbors, 2)
            : restir_spatial_max_neighbors;
#else
        int spatial_budget = restir_spatial_max_neighbors;
#endif
        for (int k = 0; k < spatial_budget; ++k) {
            float angle = base_angle + (tau / float(spatial_budget))
                * (float(k) + random_dimension(seed, 1 + 2 * k));
            float rad_u = k == 0 ? stbn_sp.a : random_dimension(seed, 2 + 2 * k);
            float rad = search_radius * sqrt(
                (float(k) + 0.15 + 0.85 * rad_u) / float(spatial_budget)
            );
            ivec2 tap = texel + ivec2(round(rad * vec2(cos(angle), sin(angle))));
            if (tap == texel || !rtgi_in_bounds(tap, grid.gi_active)) {
                continue;
            }
            uvec4 n_guide = load_guide(tap, even);
            vec3 n_view;
            if (!rtgi_guide_matches(n_guide, material)
                || !rtgi_view_from_guide(n_guide, grid.full_size, jitter, gbufferProjection, n_view)) {
                continue;
            }
            vec3 n_world_normal = rtgi_guide_normal(n_guide);
            vec3 n_view_normal = mat3(gbufferModelView) * n_world_normal;
            float gw = two_sided
                ? rtgi_foliage_weight(n_view - center_view, view_normal, n_view_normal, material, 0.90)
                : rtgi_geometry_weight(n_view - center_view, view_normal, n_view_normal,
                                       footprint, max_chord);
            if (gw <= 0.5) {
                continue;
            }
            vec3 n_scene = transform(gbufferModelViewInverse, n_view);
            vec3 n_voxel = scene_to_voxel_space(n_scene);
            if (any(lessThan(n_voxel, vec3(0.0))) || any(greaterThanEqual(n_voxel, rt_voxel_size_f))) {
                continue;
            }
            neighbor_tap[valid_neighbors] = tap;
#if INFO <= 3 && !defined RTGI_SPATIAL_DO_GI
            // DI-only spatial reuse on gameplay presets skips reverse canonical
            // visibility traces and has no GI vertex-reconnection Jacobian, so
            // an un-nudged surface point avoids per-neighbor 3D voxel fetches.
            neighbor_origin[valid_neighbors] = n_voxel + voxel_receiver_bias * n_world_normal;
#else
            // Under ReSTIR GI (or Screenshot reverse-DI), neighbor_origin MUST match
            // center's rtgi_receiver_origin (including foliage's 0.22-block nudge)
            // so vertex-reconnection Jacobians satisfy J(a->b) * J(b->a) == 1.
            neighbor_origin[valid_neighbors] = rtgi_receiver_origin(
                voxel_sampler, n_voxel, n_world_normal, material
            );
#endif
            neighbor_normal[valid_neighbors] = n_world_normal;
            ++valid_neighbors;
        }
    }
#endif

    vec3 total_added = vec3(0.0);
    bool valid_added = true;
    vec4 direct_emitter = vec4(0.0);

#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
    if (run_di) {
        RestirReservoir center = restir_unpack(load_reservoir(texel, target_res, bank));
        uint c_block_id = 0u;
        vec3 c_emission = vec3(0.0);
        vec3 c_lnorm = vec3(0.0);
        vec3 c_delta = vec3(0.0);
        float c_dist_sq = 0.0, c_cos_x = 0.0, c_cos_y = 0.0;
        bool center_valid = center.sample_data.valid && center.weight > 0.0
            && restir_eval_geometry(voxel_sampler, origin, world_normal, center.sample_data,
                                    two_sided, c_block_id, c_emission, c_lnorm, c_delta,
                                    c_dist_sq, c_cos_x, c_cos_y);
        if (center_valid) {
            float live_p = restir_target_pdf_from_geom(c_emission, c_cos_x, c_cos_y, c_dist_sq);
            if (live_p > 0.0) {
                center.target_pdf = live_p;
            } else {
                center_valid = false;
            }
        }
        if (!center_valid) {
            center.sample_data = restir_empty_sample();
            center.weight = 0.0;
            center.target_pdf = 0.0;
            center.tinted = false;
        }

        uint di_valid_mask = 0u;
        bool di_any_active = false;
        float m_neighbors = 0.0;
        int di_limit = min(valid_neighbors, restir_di_spatial_max_neighbors);
        for (int i = 0; i < di_limit; ++i) {
            uvec4 packed_n = load_reservoir(neighbor_tap[i], target_res, bank);
            uint n_cnt = (packed_n.y >> 20u) & 2047u;
            if (n_cnt > 0u) {
                di_valid_mask |= (1u << uint(i));
                m_neighbors += float(n_cnt);
                di_any_active = di_any_active || ((packed_n.x >> 31u) != 0u);
            }
        }

        RestirReservoir combined = restir_empty_reservoir();
        vec3 winning_trans = vec3(1.0);
        bool from_center = true;
        uint win_block_id = c_block_id;
        vec3 win_emission = c_emission;
        float win_dist_sq = c_dist_sq, win_cos_x = c_cos_x, win_cos_y = c_cos_y;
        uint total_count = center.count;

        if (di_valid_mask == 0u) {
            combined = center;
        } else if (!center_valid && !di_any_active) {
            combined.count = center.count + uint(m_neighbors);
        } else {
            vec3 c_world_point = origin + c_delta;
            float inv_m_neighbors = 1.0 / max(m_neighbors, 1.0);
            float m_c = 0.0;

            bool has_last_di = false;
            RestirSample last_di_sample = restir_empty_sample();
            bool last_di_vis = false;
            vec3 last_di_trans = vec3(1.0);
            float last_di_pdf = 0.0;
            uint last_di_id = 0u;
            vec3 last_di_em = vec3(0.0);
            float last_di_d2 = 0.0, last_di_cx = 0.0, last_di_cy = 0.0;

            for (int i = 0; i < di_limit; ++i) {
                if ((di_valid_mask & (1u << uint(i))) == 0u) {
                    continue;
                }
                RestirReservoir nr = restir_unpack(load_reservoir(neighbor_tap[i], target_res, bank));
                total_count += nr.count;
                float alpha_i = float(nr.count) * inv_m_neighbors;

                bool nr_active = nr.sample_data.valid && nr.weight > 0.0 && nr.target_pdf > 0.0;
                bool same_as_center = center_valid && nr_active
                    && nr.sample_data.cell == center.sample_data.cell
                    && nr.sample_data.face == center.sample_data.face
                    && nr.sample_data.uv == center.sample_data.uv;

                if (center_valid) {
                    float p_i_of_c = 0.0;
                    if (same_as_center) {
                        // Neighbor already verified visibility of this exact sample at
                        // neighbor_origin[i] in deferred1_a; reuse its live target PDF.
                        p_i_of_c = nr.target_pdf;
                    } else {
                        vec3 nb_delta = c_world_point - neighbor_origin[i];
                        float nb_dist_sq = dot(nb_delta, nb_delta);
                        if (nb_dist_sq > 0.0 && nb_dist_sq < sqr(rt_primary_max_distance)) {
                            vec3 nb_dir = nb_delta * inversesqrt(nb_dist_sq);
                            float nb_cx = rtgi_receiver_cos(neighbor_normal[i], nb_dir, two_sided);
                            float nb_cy = dot(c_lnorm, -nb_dir);
                            if (nb_cx > 0.0 && nb_cy > 0.0) {
#if INFO <= 3
                                // RTXDI-style unshadowed canonical MIS weight on
                                // gameplay presets (Screenshot INFO == 4 keeps
                                // full reverse traces): forward visibility at
                                // origin is still traced strictly so no light leaks.
                                p_i_of_c = restir_target_pdf_from_geom(
                                    c_emission, nb_cx, nb_cy, nb_dist_sq
                                );
#else
                                vec3 dummy_trans;
                                if (restir_trace_visibility(voxel_sampler, neighbor_origin[i],
                                                            center.sample_data, c_lnorm, nb_delta,
                                                            nb_dist_sq, dummy_trans)) {
                                    p_i_of_c = restir_target_pdf_from_geom(
                                        c_emission, nb_cx, nb_cy, nb_dist_sq
                                    );
                                }
#endif
                            }
                        }
                    }
                    float num = float(center.count) * center.target_pdf;
                    m_c += alpha_i * (num / max(num + m_neighbors * p_i_of_c, 1e-20));
                }

                if (nr_active) {
                    bool vis_ok = false;
                    vec3 trans = vec3(1.0);
                    float p_c_of_i = 0.0;
                    uint b_id = 0u;
                    vec3 em = vec3(0.0);
                    float dist_sq = 0.0, cx = 0.0, cy = 0.0;

                    if (same_as_center && !center.tinted) {
                        vis_ok = true;
                        p_c_of_i = center.target_pdf;
                        b_id = c_block_id;
                        em = c_emission;
                        dist_sq = c_dist_sq;
                        cx = c_cos_x;
                        cy = c_cos_y;
                    } else if (has_last_di
                               && nr.sample_data.cell == last_di_sample.cell
                               && nr.sample_data.face == last_di_sample.face
                               && nr.sample_data.uv == last_di_sample.uv) {
                        vis_ok = last_di_vis;
                        trans = last_di_trans;
                        p_c_of_i = last_di_pdf;
                        b_id = last_di_id;
                        em = last_di_em;
                        dist_sq = last_di_d2;
                        cx = last_di_cx;
                        cy = last_di_cy;
                    } else {
                        vec3 lnorm, delta;
                        if (restir_eval_geometry(voxel_sampler, origin, world_normal, nr.sample_data,
                                                 two_sided, b_id, em, lnorm, delta, dist_sq, cx, cy)) {
                            if (restir_trace_visibility(voxel_sampler, origin, nr.sample_data,
                                                        lnorm, delta, dist_sq, trans)) {
                                vis_ok = true;
                                p_c_of_i = restir_target_pdf_from_geom(em, cx, cy, dist_sq);
                            }
                        }
                        has_last_di = true;
                        last_di_sample = nr.sample_data;
                        last_di_vis = vis_ok;
                        last_di_trans = trans;
                        last_di_pdf = p_c_of_i;
                        last_di_id = b_id;
                        last_di_em = em;
                        last_di_d2 = dist_sq;
                        last_di_cx = cx;
                        last_di_cy = cy;
                    }

                    if (vis_ok) {
                        float denom = m_neighbors * nr.target_pdf
                            + float(center.count) * p_c_of_i;
                        float m_i = alpha_i * (m_neighbors * nr.target_pdf) / max(denom, 1e-20);
                        float w_i = m_i * p_c_of_i * nr.weight;
                        float u_pick = random_dimension(seed, 8 + i);
                        if (restir_update(combined, nr.sample_data, w_i, p_c_of_i, u_pick)) {
                            winning_trans = trans;
                            from_center = false;
                            win_block_id = b_id;
                            win_emission = em;
                            win_dist_sq = dist_sq;
                            win_cos_x = cx;
                            win_cos_y = cy;
                        }
                    }
                }
            }

            if (center_valid) {
                float w_c = m_c * center.target_pdf * center.weight;
                float u_pick = random_dimension(seed, 12);
                if (restir_update(combined, center.sample_data, w_c, center.target_pdf, u_pick)) {
                    from_center = true;
                    win_block_id = c_block_id;
                    win_emission = c_emission;
                    win_dist_sq = c_dist_sq;
                    win_cos_x = c_cos_x;
                    win_cos_y = c_cos_y;
                }
            }

            combined.count = total_count;
            if (combined.sample_data.valid && combined.target_pdf > 0.0 && combined.w_sum > 0.0) {
                combined.weight = combined.w_sum / combined.target_pdf;
            } else {
                combined.sample_data = restir_empty_sample();
                combined.weight = 0.0;
                combined.target_pdf = 0.0;
            }
        }

        direct_emitter = vec4(0.0, 0.0, 0.0, combined.count > 0u ? 1.0 : 0.0);
        if (combined.sample_data.valid && combined.weight > 0.0) {
            bool visible = true;
            if (from_center) {
                // Center was already visibility-validated at origin in deferred1_a;
                // only re-trace when the sample passed through stained glass to recover tint.
                if (center.tinted) {
                    visible = restir_trace_visibility(voxel_sampler, origin, combined.sample_data,
                                                      c_lnorm, c_delta, c_dist_sq, winning_trans);
                } else {
                    winning_trans = vec3(1.0);
                }
            }
            if (visible) {
                if (!two_sided) {
                    vec3 win_delta = c_delta;
                    if (!from_center) {
                        uint w_payload = texelFetch(voxel_sampler, combined.sample_data.cell, 0).r;
                        EmitterBox w_box = voxel_emitter_box_from_payload(w_payload);
                        int w_axis;
                        float w_side;
                        restir_decode_face(combined.sample_data.face, w_axis, w_side);
                        int w_u = (w_axis + 1) % 3;
                        int w_v = (w_axis + 2) % 3;
                        vec3 w_pt = vec3(0.0);
                        w_pt[w_axis] = w_side > 0.0 ? w_box.hi[w_axis] : w_box.lo[w_axis];
                        w_pt[w_u] = mix(w_box.lo[w_u], w_box.hi[w_u], combined.sample_data.uv.x);
                        w_pt[w_v] = mix(w_box.lo[w_v], w_box.hi[w_v], combined.sample_data.uv.y);
                        win_delta = (vec3(combined.sample_data.cell) - origin) + w_pt;
                    }
                    float sscs = rtgi_blocklight_contact_shadow(
                        center_view, world_normal, win_delta, win_dist_sq,
                        grid, jitter, random_dimension(seed, 15)
                    );
                    winning_trans *= sscs;
                }
                if (max_of(winning_trans) > 0.0) {
                    direct_emitter = restir_shade_sample_from_geom(
                        voxel_sampler, origin, world_normal, combined, winning_trans, two_sided,
                        win_block_id, win_emission, win_dist_sq, win_cos_x, win_cos_y
                    );
                }
            }
        }
        bool ok_di = rtgi_finite(direct_emitter)
            && all(greaterThanEqual(direct_emitter.rgb, vec3(0.0)));
        valid_added = valid_added && ok_di;
        if (ok_di) {
            total_added += direct_emitter.rgb;
        }
    }
#endif

#ifdef RTGI_SPATIAL_DO_GI
    {
        RestirGiReservoir center_gi = restir_gi_unpack(
            load_gi_reservoir(texel, target_res, restir_gi_temporal_bank)
        );
        if (center_gi.sample_data.kind != restir_gi_kind_empty) {
            float live_p = restir_gi_target_pdf(origin, world_normal, center_gi.sample_data, two_sided);
            if (live_p > 0.0) {
                center_gi.target_pdf = live_p;
            } else {
                center_gi.sample_data = restir_gi_empty_sample();
                center_gi.weight = 0.0;
                center_gi.target_pdf = 0.0;
                center_gi.tinted = false;
            }
        }

        uint gi_valid_mask = 0u;
        float m_gi_neighbors = 0.0;
        for (int i = 0; i < valid_neighbors; ++i) {
            uint n_cnt = load_gi_reservoir_count(
                neighbor_tap[i], target_res, restir_gi_temporal_bank
            );
            if (n_cnt > 0u) {
                gi_valid_mask |= (1u << uint(i));
                m_gi_neighbors += float(n_cnt);
            }
        }

        RestirGiReservoir combined_gi = restir_gi_empty_reservoir();
        vec3 gi_winning_trans = vec3(1.0);
        bool gi_from_center = true;
        uint gi_total_count = center_gi.count;
        uint gi_seed = lowbias32(seed ^ 0x3c6ef372u);

        if (gi_valid_mask == 0u) {
            combined_gi = center_gi;
        } else {
            float inv_m_nbr = 1.0 / max(m_gi_neighbors, 1.0);
            float m_c = 0.0;
            bool center_valid = center_gi.sample_data.kind != restir_gi_kind_empty
                && center_gi.weight > 0.0 && center_gi.target_pdf > 0.0;
            float center_gi_lum = center_valid
                ? dot(center_gi.sample_data.radiance, luminance_weights) : 0.0;

            bool has_last_gi = false;
            uint last_gi_kind = restir_gi_kind_empty;
            vec3 last_gi_pos = vec3(0.0);
            bool last_gi_vis = false;
            vec3 last_gi_trans = vec3(1.0);

            for (int i = 0; i < valid_neighbors; ++i) {
                if ((gi_valid_mask & (1u << uint(i))) == 0u) {
                    continue;
                }
                RestirGiReservoir nr = restir_gi_unpack(
                    load_gi_reservoir(neighbor_tap[i], target_res, restir_gi_temporal_bank)
                );
                gi_total_count += nr.count;
                float alpha_i = float(nr.count) * inv_m_nbr;

                bool nr_active = nr.sample_data.kind != restir_gi_kind_empty
                    && nr.weight > 0.0 && nr.target_pdf > 0.0;
                bool same_gi_geom = center_valid && nr_active
                    && nr.sample_data.kind == center_gi.sample_data.kind
                    && nr.sample_data.pos_or_dir == center_gi.sample_data.pos_or_dir
                    && (nr.sample_data.kind == restir_gi_kind_env
                        || nr.sample_data.normal_face == center_gi.sample_data.normal_face);

                if (center_valid) {
                    float p_i_of_c = 0.0;
                    float cos_r_dst = 0.0;
                    float jac_ci = restir_gi_shift_jacobian_ex(
                        origin, world_normal, neighbor_origin[i], neighbor_normal[i],
                        center_gi.sample_data, two_sided, cos_r_dst
                    );
                    if (jac_ci > 0.0) {
                        float p_i_raw = center_gi_lum * (cos_r_dst * rcp_pi);
                        if (p_i_raw > 0.0) {
#if INFO <= 3
                            p_i_of_c = p_i_raw * jac_ci;
#else
                            if (same_gi_geom) {
                                p_i_of_c = p_i_raw * jac_ci;
                            } else {
                                vec3 dummy_trans;
                                if (restir_gi_trace_visibility(voxel_sampler, neighbor_origin[i],
                                                               center_gi.sample_data, dummy_trans)) {
                                    p_i_of_c = p_i_raw * jac_ci;
                                }
                            }
#endif
                        }
                    }
                    float num = float(center_gi.count) * center_gi.target_pdf;
                    m_c += alpha_i * (num / max(num + m_gi_neighbors * p_i_of_c, 1e-20));
                }

                if (nr_active) {
                    float cos_r_dst = 0.0;
                    float jac_ic = restir_gi_shift_jacobian_ex(
                        neighbor_origin[i], neighbor_normal[i], origin, world_normal,
                        nr.sample_data, two_sided, cos_r_dst
                    );
                    if (jac_ic > 0.0) {
                        float nr_lum = dot(nr.sample_data.radiance, luminance_weights);
                        float p_c_raw = (nr_lum > 0.0 && rtgi_finite(vec4(nr_lum, 0.0, 0.0, 0.0)))
                            ? nr_lum * (cos_r_dst * rcp_pi) : 0.0;
                        if (p_c_raw > 0.0) {
                            bool vis_ok = false;
                            vec3 trans = vec3(1.0);
                            if (same_gi_geom && !center_gi.tinted) {
                                vis_ok = true;
                                trans = center_gi.trans;
                            } else if (has_last_gi
                                       && nr.sample_data.kind == last_gi_kind
                                       && nr.sample_data.pos_or_dir == last_gi_pos) {
                                vis_ok = last_gi_vis;
                                trans = last_gi_trans;
                            } else {
                                vis_ok = restir_gi_trace_visibility(
                                    voxel_sampler, origin, nr.sample_data, trans
                                );
                                has_last_gi = true;
                                last_gi_kind = nr.sample_data.kind;
                                last_gi_pos = nr.sample_data.pos_or_dir;
                                last_gi_vis = vis_ok;
                                last_gi_trans = trans;
                            }
                            if (vis_ok) {
                                float p_c_of_i = p_c_raw * jac_ic;
                                float denom = m_gi_neighbors * nr.target_pdf
                                    + float(center_gi.count) * p_c_of_i;
                                float m_i = alpha_i * (m_gi_neighbors * nr.target_pdf)
                                    / max(denom, 1e-20);
                                float w_i = m_i * p_c_of_i * nr.weight;
                                float u_pick = random_dimension(gi_seed, i);
                                if (restir_gi_update(combined_gi, nr.sample_data, w_i, p_c_raw, u_pick)) {
                                    gi_winning_trans = trans;
                                    gi_from_center = false;
                                }
                            }
                        }
                    }
                }
            }

            if (center_valid) {
                float w_c = m_c * center_gi.target_pdf * center_gi.weight;
                float u_pick = random_dimension(gi_seed, restir_spatial_max_neighbors);
                if (restir_gi_update(combined_gi, center_gi.sample_data, w_c,
                                     center_gi.target_pdf, u_pick)) {
                    gi_from_center = true;
                }
            }

            combined_gi.count = gi_total_count;
            if (combined_gi.sample_data.kind != restir_gi_kind_empty
                && combined_gi.target_pdf > 0.0 && combined_gi.w_sum > 0.0) {
                combined_gi.weight = combined_gi.w_sum / combined_gi.target_pdf;
            } else {
                combined_gi.sample_data = restir_gi_empty_sample();
                combined_gi.weight = 0.0;
                combined_gi.target_pdf = 0.0;
            }
        }

        vec3 indirect_gi = vec3(0.0);
        if (combined_gi.sample_data.kind != restir_gi_kind_empty && combined_gi.weight > 0.0) {
            bool visible = true;
            if (gi_from_center) {
                if (center_gi.tinted) {
                    visible = restir_gi_trace_visibility(
                        voxel_sampler, origin, combined_gi.sample_data, gi_winning_trans
                    );
                } else {
                    gi_winning_trans = center_gi.trans;
                }
            }
            if (visible) {
                indirect_gi = restir_gi_shade(
                    origin, world_normal, combined_gi, gi_winning_trans, two_sided
                );
            } else {
                combined_gi.sample_data = restir_gi_empty_sample();
                combined_gi.weight = 0.0;
                combined_gi.target_pdf = 0.0;
            }
        }
        // Feed spatially-reused GI reservoir back to persistent bank 0 (race-free:
        // reads came solely from transient bank 1) so rare doorway/bounce hits
        // propagate across dim walls within a few frames.
        RestirGiReservoir feedback_gi = combined_gi;
        feedback_gi.count = min(feedback_gi.count, restir_gi_feedback_cap);
        restir_gi_set_trans(feedback_gi, gi_winning_trans);
        store_gi_reservoir(texel, target_res, restir_gi_history_bank, restir_gi_pack(feedback_gi));
        bool ok_gi = rtgi_finite(vec4(indirect_gi, 0.0))
            && all(greaterThanEqual(indirect_gi, vec3(0.0)));
        valid_added = valid_added && ok_gi;
        if (ok_gi) {
            total_added += indirect_gi;
        }
    }
#endif

    bool ok_final;
    vec3 final_rgb = finalize_raw(
        texel, raw, valid_added ? total_added : vec3(0.0), valid_added, ok_final
    );
#ifdef RTGI_SPATIAL_DO_WC
    if (ok_final) {
        ivec3 surface_voxel = ivec3(floor(voxel_pos - 0.02 * world_normal));
        if (is_inside_voxel_grid(surface_voxel)) {
            bool emitter_changed = (guide.w & rtgi_guide_emitter_changed) != 0u;
            world_cache_deposit(
                world_cache_cell_from_voxel(surface_voxel), world_normal,
                final_rgb, emitter_changed
            );
        }
    }
#endif
    store_debug_emitter(texel, direct_emitter);
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
