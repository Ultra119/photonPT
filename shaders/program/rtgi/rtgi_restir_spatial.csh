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
#elif defined RTGI_SPATIAL_DO_GI
#define VOXEL_DDA_AIR_PREFETCH 4
#else
#define VOXEL_DDA_AIR_PREFETCH 2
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

uint nb_tap_get(uvec4 taps, uint idx) {
    return (idx < 2u) ? ((idx == 0u) ? taps.x : taps.y) : ((idx == 2u) ? taps.z : taps.w);
}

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

    int dyn_steps = steps + int(frameCounter < -1);
    for (int i = 0; i < dyn_steps; ++i) {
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

#if !defined RTGI_SPATIAL_DO_GI && !defined RTGI_SPATIAL_DO_WC
    if (!run_di) {
        vec4 raw_early = imageLoad(rtgi_raw_img, texel);
        bool dummy_ok;
        finalize_raw(texel, raw_early, vec3(0.0), true, dummy_ok);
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
        vec4 raw_early = imageLoad(rtgi_raw_img, texel);
        bool dummy_ok;
        finalize_raw(texel, raw_early, vec3(0.0), true, dummy_ok);
        store_debug_emitter(texel, vec4(0.0));
        return;
    }

    vec3 world_normal = rtgi_guide_normal(guide);
    uint material = rtgi_guide_material(guide);
    bool two_sided = rtgi_is_foliage(material);
    vec3 scene_pos = transform(gbufferModelViewInverse, center_view);
    vec3 voxel_pos = scene_to_voxel_space(scene_pos);
#ifdef RTGI_SPATIAL_DO_WC
    // Pack surface_voxel + emitter_changed flag into one uint so voxel_pos and
    // guide do not stay live across the spatial visibility DDA loop.
    // Close surfaces use phase-rotating uniform spatial striding so every part
    // of a 1x1 block face is sampled evenly without warp-scheduling bias or
    // excessive L2 atomic contention.
    uint wc_cell_packed = 0u;
    {
        ivec3 sv = ivec3(floor(voxel_pos - 0.02 * world_normal));
        bool em_chg = (guide.w & rtgi_guide_emitter_changed) != 0u;
        float wc_depth = -center_view.z;
        int wc_mask = wc_depth < 1.5 ? 3 : (wc_depth < 3.5 ? 1 : 0);
        bool wc_take = em_chg
            || ((((texel.x + frameCounter) & wc_mask) == 0)
                && (((texel.y + (frameCounter >> 2)) & wc_mask) == 0));
        if (wc_take && is_inside_voxel_grid(sv)) {
            wc_cell_packed = (uint(sv.x) & 1023u) | ((uint(sv.y) & 255u) << 10u)
                | ((uint(sv.z) & 1023u) << 18u) | (1u << 30u)
                | (em_chg ? (1u << 31u) : 0u);
        }
    }
#endif
#if (defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI) || defined RTGI_SPATIAL_DO_GI
    vec3 origin = vec3(0.0);
    // Pack validated neighbor texels as 1 uint each (4 VGPRs total instead of
    // 32 VGPRs for neighbor_tap + neighbor_origin + neighbor_normal arrays).
    uvec4 neighbor_tap_p = uvec4(0u);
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
        // Bound spatial chord tightly in world space so oblique/grazing slopes
        // never clone reservoirs across 2-block foreshortened spans.
        float max_chord = min(0.85, 0.25 + 2.75 * footprint);
        float n_xy_len = length(view_normal.xy);
        vec2 fore_dir = n_xy_len > 1e-4 ? (view_normal.xy / n_xy_len) : vec2(0.0);
        float fore_squash = clamp(grazing, 0.05, 1.0);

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
        vec4 stbn_sp = sample_stbn(texel + ivec2(17, 31), frameCounter);

        float base_angle = stbn_sp.b * tau;
#if INFO <= 3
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
            vec2 offset_px = rad * vec2(cos(angle), sin(angle));
            if (!two_sided) {
                offset_px -= (1.0 - fore_squash) * dot(offset_px, fore_dir) * fore_dir;
            }
            ivec2 tap = texel + ivec2(round(offset_px));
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
            uint packed_tap = uint(tap.x) | (uint(tap.y) << 16u);
            if (valid_neighbors == 0) neighbor_tap_p.x = packed_tap;
            else if (valid_neighbors == 1) neighbor_tap_p.y = packed_tap;
            else if (valid_neighbors == 2) neighbor_tap_p.z = packed_tap;
            else neighbor_tap_p.w = packed_tap;
            ++valid_neighbors;
        }
    }
#endif

    vec3 total_added = vec3(0.0);
    bool valid_added = true;
    vec4 direct_emitter = vec4(0.0);

#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
    if (run_di) {
        // Pack center state & loop flags tightly so DI spatial crosses RDNA2
        // MaxWaves=2->3 (<=168 VGPRs) while staying bit-identical.
        //   di_st:
        //     bits  0..10 : c_count (0..2047)
        //     bit  11     : c_tinted
        //     bit  12     : center_valid
        //     bits 13..15 : di_valid_mask (3 bits)
        //     bit  16     : di_any_active
        //     bits 17..19 : win_idx_enc (0=none, 1..3=nb 0..2, 4=center)
        //     bit  20     : di_visible
        //     bits 21..22 : last_di_nb_p1 (0=none, 1..2=nb 0..1)
        //     bit  23     : last_di_vis
        uint di_st = (1u << 20u);
        uint c_r0 = 0u;
        uint c_uv_p = 0u;
        float c_weight = 0.0;
        float c_pdf = 0.0;
        float c_lum = 0.0;
        vec3 c_world_point = vec3(0.0);
        uint total_count = 0u;
        {
            uvec4 c_packed = load_reservoir(texel, target_res, bank);
            RestirReservoir center = restir_unpack(c_packed);
            uint cc = min(center.count, 2047u);
            di_st |= cc;
            total_count = cc;
            uint cb_id;
            vec3 c_em, c_ln, c_delta;
            float c_d2, c_cx, c_cy;
            if (center.sample_data.valid && center.weight > 0.0
                && restir_eval_geometry(voxel_sampler, origin, world_normal, center.sample_data,
                                        two_sided, cb_id, c_em, c_ln, c_delta,
                                        c_d2, c_cx, c_cy)) {
                float live_p = restir_target_pdf_from_geom(c_em, c_cx, c_cy, c_d2);
                if (live_p > 0.0) {
                    c_r0 = c_packed.x;
                    c_uv_p = c_packed.y & 0xFFFFFu;
                    c_weight = center.weight;
                    c_pdf = live_p;
                    c_lum = dot(c_em, luminance_weights);
                    c_world_point = origin + c_delta;
                    di_st |= (1u << 12u) | (center.tinted ? (1u << 11u) : 0u);
                }
            }
        }

        float m_neighbors = 0.0;
        int di_limit = min(valid_neighbors, restir_di_spatial_max_neighbors);
        for (int i = 0; i < di_limit; ++i) {
            ivec2 nb_tap = ivec2(int(nb_tap_get(neighbor_tap_p, uint(i)) & 65535u), int(nb_tap_get(neighbor_tap_p, uint(i)) >> 16u));
            uvec4 packed_n = load_reservoir(nb_tap, target_res, bank);
            uint n_cnt = (packed_n.y >> 20u) & 2047u;
            if (n_cnt > 0u) {
                di_st |= (1u << uint(13 + i));
                m_neighbors += float(n_cnt);
                if ((packed_n.x >> 31u) != 0u) {
                    di_st |= (1u << 16u);
                }
            }
        }

        float comb_w_sum = 0.0;
        float win_pdf = 0.0;
        uint win_trans_p = packUnorm4x8(vec4(1.0, 1.0, 1.0, 0.0));

        uint di_valid_mask = (di_st >> 13u) & 7u;
        bool center_valid = ((di_st >> 12u) & 1u) != 0u;
        if (di_valid_mask != 0u && !center_valid && ((di_st >> 16u) & 1u) == 0u) {
            total_count += uint(m_neighbors);
        } else {
            float m_c = 0.0;

            uint last_di_trans_p = packUnorm4x8(vec4(1.0, 1.0, 1.0, 0.0));
            float last_di_pdf = 0.0;

            // Single visibility DDA call site: i < loop_end evaluates neighbors;
            // i == loop_end finalizes center selection + rare tinted re-trace.
            int loop_end = (di_valid_mask == 0u) ? 0 : di_limit;
            int dyn_end = loop_end + int(frameCounter < -1);
            for (int i = 0; i <= dyn_end; ++i) {
                bool is_center_step = (i == loop_end);
                bool do_trace = false;
                uint trace_r0 = 0u;
                vec3 trace_delta = vec3(0.0);
                float trace_d2 = 0.0;

                float cand_pdf = 0.0;
                float cand_w_i = 0.0;
                bool vis_ok = false;
                vec3 trans = vec3(1.0);
                bool update_last = false;

                uint c_count = di_st & 2047u;
                bool c_tinted = ((di_st >> 11u) & 1u) != 0u;
                bool c_val = ((di_st >> 12u) & 1u) != 0u;

                if (is_center_step) {
                    if (((di_st >> 13u) & 7u) == 0u) {
                        if (c_val) {
                            di_st = (di_st & ~(7u << 17u)) | (4u << 17u);
                            win_pdf = c_pdf;
                            comb_w_sum = c_weight * c_pdf;
                        }
                    } else if (c_val) {
                        float w_c = m_c * c_pdf * c_weight;
                        float u_pick = random_dimension(seed, 12);
                        if (w_c > 0.0 && rtgi_finite(vec4(w_c, c_pdf, 0.0, 0.0))) {
                            comb_w_sum += w_c;
                            if (u_pick * comb_w_sum < w_c) {
                                di_st = (di_st & ~(7u << 17u)) | (4u << 17u);
                                win_pdf = c_pdf;
                                win_trans_p = packUnorm4x8(vec4(1.0, 1.0, 1.0, 0.0));
                            }
                        }
                    }
                    if (((di_st >> 17u) & 7u) == 4u && comb_w_sum > 0.0 && win_pdf > 0.0 && c_tinted) {
                        do_trace = true;
                        trace_r0 = c_r0;
                        trace_delta = c_world_point - origin;
                        trace_d2 = dot(trace_delta, trace_delta);
                    }
                } else {
                    if (((di_st >> uint(13 + i)) & 1u) == 0u) {
                        continue;
                    }
                    ivec2 nb_tap = ivec2(int(nb_tap_get(neighbor_tap_p, uint(i)) & 65535u), int(nb_tap_get(neighbor_tap_p, uint(i)) >> 16u));
                    uvec4 n_packed = load_reservoir(nb_tap, target_res, bank);
                    RestirReservoir nr = restir_unpack(n_packed);
                    total_count += nr.count;
                    float alpha_i = float(nr.count) / max(m_neighbors, 1.0);

                    bool nr_active = nr.sample_data.valid && nr.weight > 0.0 && nr.target_pdf > 0.0;
                    uint nr_r0 = n_packed.x;
                    uint nr_uv = n_packed.y & 0xFFFFFu;
                    bool same_as_center = c_val && nr_active && nr_r0 == c_r0 && nr_uv == c_uv_p;

                    if (c_val) {
                        float p_i_of_c = 0.0;
                        if (same_as_center) {
                            p_i_of_c = nr.target_pdf;
                        } else {
                            uvec4 nb_guide = load_guide(nb_tap, even);
                            vec3 nb_view;
                            if (rtgi_view_from_guide(nb_guide, grid.full_size, jitter, gbufferProjection, nb_view)) {
                                vec3 nb_normal = rtgi_guide_normal(nb_guide);
                                vec3 nb_voxel = scene_to_voxel_space(transform(gbufferModelViewInverse, nb_view));
#if INFO <= 3 && !defined RTGI_SPATIAL_DO_GI
                                vec3 nb_origin = nb_voxel + voxel_receiver_bias * nb_normal;
#else
                                vec3 nb_origin = rtgi_receiver_origin(voxel_sampler, nb_voxel, nb_normal, material);
#endif
                                vec3 nb_delta = c_world_point - nb_origin;
                                float nb_dist_sq = dot(nb_delta, nb_delta);
                                if (nb_dist_sq > 0.0 && nb_dist_sq < sqr(rt_primary_max_distance)) {
                                    vec3 nb_dir = nb_delta * inversesqrt(nb_dist_sq);
                                    float nb_cx = rtgi_receiver_cos(nb_normal, nb_dir, two_sided);
                                    int c_ax;
                                    float c_sd;
                                    restir_decode_face((c_r0 >> 28u) & 7u, c_ax, c_sd);
                                    vec3 c_ln = vec3(0.0);
                                    c_ln[c_ax] = c_sd;
                                    float nb_cy = dot(c_ln, -nb_dir);
                                    if (nb_cx > 0.0 && nb_cy > 0.0) {
#if INFO <= 3
                                        p_i_of_c = c_lum > 0.0
                                            ? c_lum * (nb_cx * nb_cy * rcp_pi / max(nb_dist_sq, 0.25))
                                            : 0.0;
#else
                                        ivec3 c_cell = ivec3(
                                            int(c_r0 & 1023u),
                                            int((c_r0 >> 10u) & 255u),
                                            int((c_r0 >> 18u) & 1023u)
                                        );
                                        vec3 dummy_trans;
                                        if (restir_trace_visibility_cell(voxel_sampler, nb_origin,
                                                                         c_cell, c_ln, nb_delta,
                                                                         nb_dist_sq, dummy_trans)) {
                                            p_i_of_c = c_lum > 0.0
                                                ? c_lum * (nb_cx * nb_cy * rcp_pi / max(nb_dist_sq, 0.25))
                                                : 0.0;
                                        }
#endif
                                    }
                                }
                            }
                        }
                        float num = float(c_count) * c_pdf;
                        m_c += alpha_i * (num / max(num + m_neighbors * p_i_of_c, 1e-20));
                    }

                    if (nr_active) {
                        if (same_as_center && !c_tinted) {
                            vis_ok = true;
                            cand_pdf = c_pdf;
                        } else {
                            uint last_p1 = (di_st >> 21u) & 3u;
                            bool hit_last = false;
                            if (last_p1 > 0u) {
                                uint lt_p = nb_tap_get(neighbor_tap_p, last_p1 - 1u);
                                uvec4 prev_n = load_reservoir(
                                    ivec2(int(lt_p & 65535u), int(lt_p >> 16u)), target_res, bank
                                );
                                if (prev_n.x == nr_r0 && (prev_n.y & 0xFFFFFu) == nr_uv) {
                                    hit_last = true;
                                    vis_ok = ((di_st >> 23u) & 1u) != 0u;
                                    trans = unpackUnorm4x8(last_di_trans_p).rgb;
                                    cand_pdf = last_di_pdf;
                                }
                            }
                            if (!hit_last) {
                                uint b_id;
                                vec3 em, tmp_ln;
                                float cx, cy;
                                if (restir_eval_geometry(voxel_sampler, origin, world_normal, nr.sample_data,
                                                         two_sided, b_id, em, tmp_ln, trace_delta,
                                                         trace_d2, cx, cy)) {
                                    cand_pdf = restir_target_pdf_from_geom(em, cx, cy, trace_d2);
                                    if (cand_pdf > 0.0) {
                                        do_trace = true;
                                        trace_r0 = nr_r0;
                                    }
                                }
                                update_last = (i < 2);
                            }
                        }
                        if (cand_pdf > 0.0) {
                            float denom = m_neighbors * nr.target_pdf
                                + float(c_count) * cand_pdf;
                            float m_i = alpha_i * (m_neighbors * nr.target_pdf) / max(denom, 1e-20);
                            cand_w_i = m_i * cand_pdf * nr.weight;
                        }
                    }
                }

                if (do_trace) {
                    ivec3 t_cell = ivec3(
                        int(trace_r0 & 1023u),
                        int((trace_r0 >> 10u) & 255u),
                        int((trace_r0 >> 18u) & 1023u)
                    );
                    int t_ax;
                    float t_sd;
                    restir_decode_face((trace_r0 >> 28u) & 7u, t_ax, t_sd);
                    vec3 t_ln = vec3(0.0);
                    t_ln[t_ax] = t_sd;
                    vis_ok = restir_trace_visibility_cell(
                        voxel_sampler, origin, t_cell, t_ln, trace_delta, trace_d2, trans
                    );
                }

                if (is_center_step) {
                    if (do_trace) {
                        if (!vis_ok) {
                            di_st &= ~(1u << 20u);
                        }
                        win_trans_p = packUnorm4x8(vec4(clamp01(trans), 0.0));
                    }
                    break;
                }

                if (update_last) {
                    di_st = (di_st & ~(7u << 21u)) | (uint(i + 1) << 21u) | (vis_ok ? (1u << 23u) : 0u);
                    last_di_trans_p = packUnorm4x8(vec4(clamp01(trans), 0.0));
                    last_di_pdf = vis_ok ? cand_pdf : 0.0;
                }

                if (vis_ok && cand_w_i > 0.0 && rtgi_finite(vec4(cand_w_i, cand_pdf, 0.0, 0.0))) {
                    float u_pick = random_dimension(seed, 8 + i);
                    comb_w_sum += cand_w_i;
                    if (u_pick * comb_w_sum < cand_w_i) {
                        di_st = (di_st & ~(7u << 17u)) | (uint(i + 1) << 17u);
                        win_pdf = cand_pdf;
                        win_trans_p = packUnorm4x8(vec4(clamp01(trans), 0.0));
                    }
                }
            }
        }

        direct_emitter = vec4(0.0, 0.0, 0.0, total_count > 0u ? 1.0 : 0.0);
        uint di_win_enc = (di_st >> 17u) & 7u;
        if (di_win_enc > 0u && win_pdf > 0.0 && comb_w_sum > 0.0 && ((di_st >> 20u) & 1u) != 0u) {
            ivec2 win_tap = (di_win_enc == 4u)
                ? texel
                : ivec2(int(nb_tap_get(neighbor_tap_p, di_win_enc - 1u) & 65535u), int(nb_tap_get(neighbor_tap_p, di_win_enc - 1u) >> 16u));
            RestirReservoir combined = restir_unpack(load_reservoir(win_tap, target_res, bank));
            combined.count = total_count;
            combined.target_pdf = win_pdf;
            combined.weight = comb_w_sum / win_pdf;

            uint win_block_id;
            vec3 win_emission, win_lnorm, win_delta;
            float win_dist_sq, win_cos_x, win_cos_y;
            if (restir_eval_geometry(voxel_sampler, origin, world_normal, combined.sample_data,
                                     two_sided, win_block_id, win_emission, win_lnorm, win_delta,
                                     win_dist_sq, win_cos_x, win_cos_y)) {
                vec3 winning_trans = unpackUnorm4x8(win_trans_p).rgb;
                if (!two_sided) {
                    vec3 sscs_view = transform(gbufferModelView, voxel_to_scene_space(origin));
                    float sscs = rtgi_blocklight_contact_shadow(
                        sscs_view, world_normal, win_delta, win_dist_sq,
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
        // Pack small center & loop state bits into one uint to break the
        // RDNA2 MaxWaves=2->3 (<=168 VGPR) threshold cleanly.
        //   bits  0.. 1 : c_kind
        //   bits  2.. 4 : c_nface
        //   bits  5..10 : c_count (0..63)
        //   bit  11     : c_tinted
        //   bit  12     : center_valid
        //   bits 13..16 : gi_valid_mask (4 bits)
        //   bits 17..23 : gi_total_count (0..127)
        //   bits 24..27 : win_idx_enc (0=none, 1..4=nb 0..3, 5=center)
        //   bit  28     : gi_visible
        //   bits 29..30 : last_gi_nb_p1 (0=none, 1..3=neighbor 0..2)
        //   bit  31     : last_gi_vis
        uint gi_st = (1u << 28u);
        vec3 c_pos = vec3(0.0);
        float c_lum = 0.0;
        float c_weight = 0.0;
        float c_pdf = 0.0;
        uint c_trans_p = packUnorm4x8(vec4(1.0, 1.0, 1.0, 0.0));
        {
            RestirGiSlot cg_slot = load_gi_reservoir(texel, target_res, restir_gi_temporal_bank);
            // Persist the pre-spatial temporal reservoir into bank 0 (decoupled
            // ReSTIR GI) so spatial clones never random-walk across blocks or
            // enter the 90-degree corner m_c = 1.0 feedback attractor.
            store_gi_reservoir(texel, target_res, restir_gi_history_bank, cg_slot);
            RestirGiReservoir cg = restir_gi_unpack(cg_slot);
            uint cc = min(cg.count, 63u);
            gi_st |= (cc << 5u) | (cc << 17u);
            if (cg.sample_data.kind != restir_gi_kind_empty && cg.weight > 0.0) {
                float live_p = restir_gi_target_pdf(origin, world_normal, cg.sample_data, two_sided);
                if (live_p > 0.0) {
                    gi_st |= (cg.sample_data.kind & 3u)
                        | ((cg.sample_data.normal_face & 7u) << 2u)
                        | (cg.tinted ? (1u << 11u) : 0u)
                        | (1u << 12u);
                    c_pos = cg.sample_data.pos_or_dir;
                    c_lum = dot(cg.sample_data.radiance, luminance_weights);
                    c_weight = cg.weight;
                    c_pdf = live_p;
                    c_trans_p = packUnorm4x8(vec4(clamp01(cg.trans), 0.0));
                }
            }
        }

        float m_gi_neighbors = 0.0;
        for (int i = 0; i < valid_neighbors; ++i) {
            ivec2 nb_tap = ivec2(int(nb_tap_get(neighbor_tap_p, uint(i)) & 65535u), int(nb_tap_get(neighbor_tap_p, uint(i)) >> 16u));
            uint n_cnt = load_gi_reservoir_count(
                nb_tap, target_res, restir_gi_temporal_bank
            );
            if (n_cnt > 0u) {
                gi_st |= (1u << uint(13 + i));
                m_gi_neighbors += float(n_cnt);
            }
        }

        float comb_w_sum = 0.0;
        float win_pdf = 0.0;
        uint win_trans_p = packUnorm4x8(vec4(1.0, 1.0, 1.0, 0.0));
        uint last_gi_trans_p = packUnorm4x8(vec4(1.0, 1.0, 1.0, 0.0));
        uint gi_seed = lowbias32(seed ^ 0x3c6ef372u);

        f16vec3 world_normal_h = f16vec3(world_normal);
        {
            float m_c = 0.0;
            uint gi_valid_mask = (gi_st >> 13u) & 15u;
            int loop_end = (gi_valid_mask == 0u) ? 0 : valid_neighbors;
            int dyn_end = loop_end + int(frameCounter < -1);
            for (int i = 0; i <= dyn_end; ++i) {
                bool is_center_step = (i == loop_end);
                bool do_trace = false;
                bool update_last = false;
                vec3 trace_pos = vec3(0.0);
                uint trace_kind = restir_gi_kind_empty;

                float p_c_raw = 0.0;
                float cand_w_i = 0.0;
                uint vis_trans_p = 0x00FFFFFFu;

                uint c_kind = gi_st & 3u;
                uint c_nface = (gi_st >> 2u) & 7u;
                uint c_count = (gi_st >> 5u) & 63u;
                bool c_tinted = ((gi_st >> 11u) & 1u) != 0u;
                bool center_valid = ((gi_st >> 12u) & 1u) != 0u;

                if (is_center_step) {
                    if (((gi_st >> 13u) & 15u) == 0u) {
                        if (center_valid) {
                            gi_st = (gi_st & ~(15u << 24u)) | (5u << 24u);
                            win_pdf = c_pdf;
                            comb_w_sum = c_weight * c_pdf;
                            win_trans_p = c_trans_p;
                        }
                    } else if (center_valid) {
                        float w_c = m_c * c_pdf * c_weight;
                        float u_pick = random_dimension(gi_seed, restir_spatial_max_neighbors);
                        if (w_c > 0.0 && rtgi_finite(vec4(w_c, c_pdf, 0.0, 0.0))) {
                            comb_w_sum += w_c;
                            if (u_pick * comb_w_sum < w_c) {
                                gi_st = (gi_st & ~(15u << 24u)) | (5u << 24u);
                                win_pdf = c_pdf;
                                win_trans_p = c_trans_p;
                            }
                        }
                    }
                    if (((gi_st >> 24u) & 15u) == 5u && comb_w_sum > 0.0 && win_pdf > 0.0 && c_tinted) {
                        do_trace = true;
                        trace_pos = c_pos;
                        trace_kind = c_kind;
                    }
                } else {
                    if (((gi_st >> uint(13 + i)) & 1u) == 0u) {
                        continue;
                    }
                    ivec2 nb_tap = ivec2(int(nb_tap_get(neighbor_tap_p, uint(i)) & 65535u), int(nb_tap_get(neighbor_tap_p, uint(i)) >> 16u));
                    RestirGiSlot nb_slot = load_gi_reservoir(nb_tap, target_res, restir_gi_temporal_bank);
                    RestirGiReservoir nr = restir_gi_unpack(nb_slot);
                    uint tc = min(((gi_st >> 17u) & 127u) + nr.count, 127u);
                    gi_st = (gi_st & ~(127u << 17u)) | (tc << 17u);
                    float alpha_i = float(nr.count) / max(m_gi_neighbors, 1.0);

                    bool nr_active = nr.sample_data.kind != restir_gi_kind_empty
                        && nr.weight > 0.0 && nr.target_pdf > 0.0;
                    bool same_gi_geom = center_valid && nr_active
                        && nr.sample_data.kind == c_kind
                        && nr.sample_data.pos_or_dir == c_pos
                        && (nr.sample_data.kind == restir_gi_kind_env
                            || nr.sample_data.normal_face == c_nface);

                    vec3 nb_origin = vec3(0.0);
                    vec3 nb_normal = vec3(0.0);
                    bool nb_geom_ok = false;
                    if (center_valid || nr_active) {
                        uvec4 nb_guide = load_guide(nb_tap, even);
                        vec3 nb_view;
                        if (rtgi_view_from_guide(nb_guide, grid.full_size, jitter, gbufferProjection, nb_view)) {
                            nb_normal = rtgi_guide_normal(nb_guide);
                            vec3 nb_voxel = scene_to_voxel_space(transform(gbufferModelViewInverse, nb_view));
                            nb_origin = rtgi_receiver_origin(voxel_sampler, nb_voxel, nb_normal, material);
                            nb_geom_ok = true;
                        }
                    }
                    if (!nb_geom_ok) {
                        continue;
                    }

                    vec3 wn = vec3(world_normal_h);
                    if (center_valid) {
                        RestirGiSample cs = RestirGiSample(c_pos, c_nface, vec3(0.0), ivec3(-1), c_kind);
                        float p_i_of_c = 0.0;
                        vec2 jac_ci = restir_gi_shift_jacobian_pair(
                            origin, wn, nb_origin, nb_normal, cs, two_sided
                        );
                        if (jac_ci.x > 0.0) {
                            float p_i_raw = c_lum * (jac_ci.y * rcp_pi);
                            if (p_i_raw > 0.0) {
#if INFO <= 3
                                p_i_of_c = p_i_raw * jac_ci.x;
#else
                                if (same_gi_geom) {
                                    p_i_of_c = p_i_raw * jac_ci.x;
                                } else if ((restir_gi_trace_visibility_packed(
                                        voxel_sampler, nb_origin, cs.pos_or_dir, cs.kind) >> 31u) != 0u) {
                                    p_i_of_c = p_i_raw * jac_ci.x;
                                }
#endif
                            }
                        }
                        float num = float(c_count) * c_pdf;
                        m_c += alpha_i * (num / max(num + m_gi_neighbors * p_i_of_c, 1e-20));
                    }

                    if (nr_active) {
                        vec2 jac_ic = restir_gi_shift_jacobian_pair(
                            nb_origin, nb_normal, origin, wn, nr.sample_data, two_sided
                        );
                        if (jac_ic.x > 0.0) {
                            float nr_lum = dot(nr.sample_data.radiance, luminance_weights);
                            p_c_raw = (nr_lum > 0.0 && rtgi_finite(vec4(nr_lum, 0.0, 0.0, 0.0)))
                                ? nr_lum * (jac_ic.y * rcp_pi) : 0.0;
                            if (p_c_raw > 0.0) {
                                float p_c_of_i = p_c_raw * jac_ic.x;
                                float denom = m_gi_neighbors * nr.target_pdf
                                    + float(c_count) * p_c_of_i;
                                float m_i = alpha_i * (m_gi_neighbors * nr.target_pdf)
                                    / max(denom, 1e-20);
                                cand_w_i = m_i * p_c_of_i * nr.weight;
                                if (same_gi_geom && !c_tinted) {
                                    vis_trans_p = (1u << 31u) | (c_trans_p & 0x00FFFFFFu);
                                } else {
                                    // 1-VGPR exact deduplication against last traced neighbor (L1 cached).
                                    uint last_p1 = (gi_st >> 29u) & 3u;
                                    bool hit_last = false;
                                    if (last_p1 > 0u) {
                                        uint lt_p = nb_tap_get(neighbor_tap_p, last_p1 - 1u);
                                        RestirGiSlot prev_slot = load_gi_reservoir(
                                            ivec2(int(lt_p & 65535u), int(lt_p >> 16u)),
                                            target_res, restir_gi_temporal_bank
                                        );
                                        uint prev_kind = (prev_slot.w1.x >> 28u) & 3u;
                                        if (prev_kind == nr.sample_data.kind
                                            && prev_slot.w0.xyz == nb_slot.w0.xyz) {
                                            hit_last = true;
                                            vis_trans_p = (((gi_st >> 31u) & 1u) << 31u) | (last_gi_trans_p & 0x00FFFFFFu);
                                        }
                                    }
                                    if (!hit_last) {
                                        do_trace = true;
                                        update_last = (i < 3);
                                        trace_pos = nr.sample_data.pos_or_dir;
                                        trace_kind = nr.sample_data.kind;
                                    }
                                }
                            }
                        }
                    }
                }

                if (do_trace) {
                    vis_trans_p = restir_gi_trace_visibility_packed(
                        voxel_sampler, origin, trace_pos, trace_kind
                    );
                }

                bool vis_ok = (vis_trans_p >> 31u) != 0u;
                uint trans_rgb_p = vis_trans_p & 0x00FFFFFFu;

                if (is_center_step) {
                    if (do_trace) {
                        if (!vis_ok) {
                            gi_st &= ~(1u << 28u);
                        }
                        win_trans_p = trans_rgb_p;
                    }
                    break;
                }

                if (update_last) {
                    gi_st = (gi_st & ~(7u << 29u)) | (uint(i + 1) << 29u) | (vis_ok ? (1u << 31u) : 0u);
                    last_gi_trans_p = trans_rgb_p;
                }

                if (vis_ok) {
                    float u_pick = random_dimension(gi_seed, i);
                    if (cand_w_i > 0.0 && rtgi_finite(vec4(cand_w_i, p_c_raw, 0.0, 0.0))) {
                        comb_w_sum += cand_w_i;
                        if (u_pick * comb_w_sum < cand_w_i) {
                            gi_st = (gi_st & ~(15u << 24u)) | (uint(i + 1) << 24u);
                            win_pdf = p_c_raw;
                            win_trans_p = trans_rgb_p;
                        }
                    }
                }
            }
        }

        // Reconstruct winning reservoir from L1 cache after the DDA loop exits.
        RestirGiReservoir combined_gi = restir_gi_empty_reservoir();
        combined_gi.count = (gi_st >> 17u) & 127u;
        vec3 gi_winning_trans = unpackUnorm4x8(win_trans_p).rgb;
        uint win_enc = (gi_st >> 24u) & 15u;
        if (win_enc > 0u && win_pdf > 0.0 && comb_w_sum > 0.0 && ((gi_st >> 28u) & 1u) != 0u) {
            ivec2 win_tap = (win_enc == 5u)
                ? texel
                : ivec2(int(nb_tap_get(neighbor_tap_p, win_enc - 1u) & 65535u), int(nb_tap_get(neighbor_tap_p, win_enc - 1u) >> 16u));
            RestirGiReservoir wr = restir_gi_unpack(
                load_gi_reservoir(win_tap, target_res, restir_gi_temporal_bank)
            );
            combined_gi.sample_data = wr.sample_data;
            combined_gi.target_pdf = win_pdf;
            combined_gi.weight = comb_w_sum / win_pdf;
        }

        vec3 indirect_gi = vec3(0.0);
        if (combined_gi.sample_data.kind != restir_gi_kind_empty && combined_gi.weight > 0.0) {
            indirect_gi = restir_gi_shade(
                origin, world_normal, combined_gi, gi_winning_trans, two_sided
            );
        }
        bool ok_gi = rtgi_finite(vec4(indirect_gi, 0.0))
            && all(greaterThanEqual(indirect_gi, vec3(0.0)));
        valid_added = valid_added && ok_gi;
        if (ok_gi) {
            total_added += indirect_gi;
        }
    }
#endif

    vec4 raw = imageLoad(rtgi_raw_img, texel);
    bool ok_final;
    vec3 final_rgb = finalize_raw(
        texel, raw, valid_added ? total_added : vec3(0.0), valid_added, ok_final
    );
#ifdef RTGI_SPATIAL_DO_WC
    if (ok_final && (wc_cell_packed & (1u << 30u)) != 0u) {
        ivec3 surface_voxel = ivec3(
            int(wc_cell_packed & 1023u),
            int((wc_cell_packed >> 10u) & 255u),
            int((wc_cell_packed >> 18u) & 1023u)
        );
        bool emitter_changed = (wc_cell_packed >> 31u) != 0u;
        world_cache_deposit(
            world_cache_cell_from_voxel(surface_voxel), world_normal,
            final_rgb, emitter_changed
        );
    }
#endif
    store_debug_emitter(texel, direct_emitter);
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
