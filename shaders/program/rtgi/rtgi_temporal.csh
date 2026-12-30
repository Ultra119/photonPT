// Reproject the previous statistical history into the current raster receiver.

#include "/include/global.glsl"

#if RTGI_RESOLUTION == 0
const vec2 workGroupsRender = vec2(0.25, 0.25);
#elif RTGI_RESOLUTION == 2
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const vec2 workGroupsRender = vec2(0.5, 0.5);
#endif
layout(local_size_x = 8, local_size_y = 4) in;

// Each invocation reads only the previous bank and writes only the current
// bank. Use image loads here so neither image also needs a sampler binding.
layout(rgba32f) uniform image2D rtgi_accum_img;
layout(rgba32f) uniform image2D rtgi_history_img;
layout(rgba32f) uniform image2D rtgi_stats_even_img;
layout(rgba32f) uniform image2D rtgi_stats_odd_img;

uniform sampler2D rtgi_raw_sampler;
uniform usampler2D rtgi_frame_state_sampler;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;

#if GI_DEBUG == GI_DEBUG_RESET
layout(rgba16f) writeonly uniform image2D rtgi_state_img;
#elif GI_DEBUG == GI_DEBUG_REJECT
layout(rgba8) writeonly uniform image2D rtgi_reject_img;
#endif

uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform int frameCounter;

#include "/include/utility/camera_motion.glsl"
#include "/include/utility/color.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#ifdef RTGI_WORLD_CACHE
#define RTGI_WORLD_CACHE_READONLY
#include "/include/lighting/rt/rtgi_world_cache.glsl"
#endif

struct RtgiHistory {
    vec4 mean;  // rgb: slow mean, a: metric first hit
    vec4 stats; // x: slow var, y: slow q, z: age, w: Winsorized fast EMA luminance
    float weight;
};

// Wave32 (8x4) LDS tile for zero-fetch coplanar 3x3 Dual-History & Winsorization:
//   s_dual[y][x]  = vec4(prev_fast_y, slow_y, raw_y, frame_sigma)
//   s_pos_n[y][x] = vec4(view_pos.xyz, uintBitsToFloat(guide.z))
//   s_meta[y][x]  = bit 0: valid_pool, bit 1: emitter_changed, bits 2..9: material
shared vec4 s_dual[4][8];
shared vec4 s_pos_n[4][8];
shared uint s_meta[4][8];

uvec4 load_guide(ivec2 texel, bool even) {
    return even ? texelFetch(rtgi_guide_even_sampler, texel, 0)
                : texelFetch(rtgi_guide_odd_sampler, texel, 0);
}

void store_history(
    ivec2 texel, bool even, vec4 mean, vec4 stats,
    float reason, float weight, bool valid_raw, float alpha
) {
    if (even) {
        imageStore(rtgi_accum_img, texel, mean);
        imageStore(rtgi_stats_even_img, texel, stats);
    } else {
        imageStore(rtgi_history_img, texel, mean);
        imageStore(rtgi_stats_odd_img, texel, stats);
    }
#if GI_DEBUG == GI_DEBUG_RESET
    imageStore(rtgi_state_img, texel, vec4(reason, weight, float(valid_raw), alpha));
#elif GI_DEBUG == GI_DEBUG_REJECT
    float visible = float(stats.z > 0.0);
    imageStore(rtgi_reject_img, texel, vec4(visible * (1.0 - weight), weight, 0.0, 1.0));
#endif
}

RtgiHistory gather_history(
    ivec2 current_texel, bool exact_static,
    vec2 previous_pixel, RtgiGrid grid, vec2 previous_jitter, bool previous_even,
    vec3 predicted_view, vec3 world_normal, uint material
) {
    ivec2 base;
    vec2 fraction;
    rtgi_footprint(previous_pixel, grid, base, fraction);

    RtgiHistory history = RtgiHistory(vec4(0.0), vec4(0.0), 0.0);
    vec3 normal = mat3(gbufferPreviousModelView) * world_normal;
    float footprint = rtgi_view_footprint(-predicted_view.z, grid.gi_active,
                                          gbufferPreviousProjection);
    float grazing = max(abs(dot(normal, normalize(predicted_view))), 0.02);
    float max_chord = min(6.0, 0.10 + 2.5 * footprint / grazing);
    bool is_foliage = rtgi_is_foliage(material);

    if (exact_static && rtgi_in_bounds(current_texel, grid.gi_active)) {
        uvec4 guide = load_guide(current_texel, previous_even);
        vec3 view_pos;
        if (rtgi_guide_matches(guide, material)
            && rtgi_view_from_guide(guide, grid.full_size, previous_jitter,
                                    gbufferPreviousProjection, view_pos)) {
            vec3 tap_normal = mat3(gbufferPreviousModelView) * rtgi_guide_normal(guide);
            float gw = is_foliage
                ? rtgi_foliage_weight(view_pos - predicted_view, normal, tap_normal, material, 0.65)
                : rtgi_geometry_weight(view_pos - predicted_view, normal,
                                       tap_normal, footprint, max_chord);
            if (gw > 0.5) {
                vec4 mean = previous_even ? imageLoad(rtgi_accum_img, current_texel)
                                          : imageLoad(rtgi_history_img, current_texel);
                vec4 stats = previous_even ? imageLoad(rtgi_stats_even_img, current_texel)
                                           : imageLoad(rtgi_stats_odd_img, current_texel);
                if (rtgi_finite(mean) && all(greaterThanEqual(mean.rgb, vec3(0.0)))
                    && rtgi_finite(stats) && stats.x >= 0.0 && stats.y > 0.0
                    && stats.y <= 1.0 && stats.z >= 1.0) {
                    if (stats.w < 0.0) {
                        stats.w = dot(mean.rgb, luminance_weights);
                    }
                    return RtgiHistory(mean, stats, 1.0);
                }
            }
        }
    }

    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            ivec2 tap = base + offset;
            float weight = rtgi_bilinear_weight(offset, fraction);
            if (weight <= 0.0 || !rtgi_in_bounds(tap, grid.gi_active)) {
                continue;
            }

            uvec4 guide = load_guide(tap, previous_even);
            vec3 view_pos;
            if (!rtgi_guide_matches(guide, material)
                || !rtgi_view_from_guide(guide, grid.full_size, previous_jitter,
                                         gbufferPreviousProjection, view_pos)) {
                continue;
            }
            vec3 tap_normal = mat3(gbufferPreviousModelView) * rtgi_guide_normal(guide);
            weight *= is_foliage
                ? rtgi_foliage_weight(view_pos - predicted_view, normal, tap_normal, material, 0.65)
                : rtgi_geometry_weight(view_pos - predicted_view, normal,
                                       tap_normal, footprint, max_chord);
            if (weight <= 0.0) {
                continue;
            }

            vec4 mean = previous_even ? imageLoad(rtgi_accum_img, tap)
                                      : imageLoad(rtgi_history_img, tap);
            vec4 stats = previous_even ? imageLoad(rtgi_stats_even_img, tap)
                                       : imageLoad(rtgi_stats_odd_img, tap);
            if (!rtgi_finite(mean) || any(lessThan(mean.rgb, vec3(0.0)))
                || !rtgi_finite(stats) || stats.x < 0.0 || stats.y <= 0.0
                || stats.y > 1.0 || stats.z < 1.0) {
                continue;
            }

            float tap_fast_y = stats.w >= 0.0 ? stats.w : dot(mean.rgb, luminance_weights);
            history.weight += weight;
            float a = weight / history.weight;
            float delta = dot(mean.rgb - history.mean.rgb, luminance_weights);
            // Pool mixture variance in centered form for slow history.
            history.stats.x = mix(history.stats.x, stats.x, a) + a * (1.0 - a) * sqr(delta);
            history.stats.yz = mix(history.stats.yz, stats.yz, a);
            history.stats.w = mix(history.stats.w, tap_fast_y, a);
            history.mean.rgb = mix(history.mean.rgb, mean.rgb, a);
            history.mean.a = mix(history.mean.a, mean.a, a);
        }
    }

    // Cutout-barrier bypass: reach 1 texel around thin foliage cutouts that
    // briefly occluded the 2x2 footprint to preserve converged history.
    if (history.weight < 0.15) {
        ivec2 center_tap = ivec2(round(vec2(base) + fraction));
        float fb_chord = is_foliage ? 0.85 : min(3.0, 0.20 + 3.0 * footprint / grazing);
        int fb_n = 9 + int(frameCounter < -1);
        for (int k = 0; k < fb_n; ++k) {
            int dx = (k % 3) - 1;
            int dy = (k / 3) - 1;
            ivec2 tap = center_tap + ivec2(dx, dy);
            if (!rtgi_in_bounds(tap, grid.gi_active)) {
                continue;
            }
            ivec2 bo = tap - base;
            if (all(greaterThanEqual(bo, ivec2(0))) && all(lessThanEqual(bo, ivec2(1)))) {
                continue;
            }
            uvec4 guide = load_guide(tap, previous_even);
            vec3 view_pos;
            if (!rtgi_guide_matches(guide, material)
                || !rtgi_view_from_guide(guide, grid.full_size, previous_jitter,
                                         gbufferPreviousProjection, view_pos)) {
                continue;
            }
            vec3 tap_normal = mat3(gbufferPreviousModelView) * rtgi_guide_normal(guide);
            float gw = is_foliage
                ? rtgi_foliage_weight(view_pos - predicted_view, normal, tap_normal, material, fb_chord)
                : rtgi_geometry_weight(view_pos - predicted_view, normal,
                                       tap_normal, footprint, fb_chord);
            if (gw <= 0.10) {
                continue;
            }
            vec4 mean = previous_even ? imageLoad(rtgi_accum_img, tap)
                                      : imageLoad(rtgi_history_img, tap);
            vec4 stats = previous_even ? imageLoad(rtgi_stats_even_img, tap)
                                       : imageLoad(rtgi_stats_odd_img, tap);
            if (!rtgi_finite(mean) || any(lessThan(mean.rgb, vec3(0.0)))
                || !rtgi_finite(stats) || stats.x < 0.0 || stats.y <= 0.0
                || stats.y > 1.0 || stats.z < 1.0) {
                continue;
            }
            vec2 d = vec2(tap) - (vec2(base) + fraction);
            float weight = gw * (0.45 / (0.5 + dot(d, d)));
            float tap_fast_y = stats.w >= 0.0 ? stats.w : dot(mean.rgb, luminance_weights);
            history.weight += weight;
            float a = weight / history.weight;
            float delta = dot(mean.rgb - history.mean.rgb, luminance_weights);
            history.stats.x = mix(history.stats.x, stats.x, a) + a * (1.0 - a) * sqr(delta);
            history.stats.yz = mix(history.stats.yz, stats.yz, a);
            history.stats.w = mix(history.stats.w, tap_fast_y, a);
            history.mean.rgb = mix(history.mean.rgb, mean.rgb, a);
            history.mean.a = mix(history.mean.a, mean.a, a);
        }
        history.weight = min(history.weight, 0.85);
    }

    return history;
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    int lx = int(gl_LocalInvocationID.x);
    int ly = int(gl_LocalInvocationID.y);
    ivec2 target_res = imageSize(rtgi_accum_img);

    // Every thread in the 8x4 workgroup must reach barrier() uniformly.
    s_meta[ly][lx] = 0u;
    s_dual[ly][lx] = vec4(0.0);
    s_pos_n[ly][lx] = vec4(0.0);

    bool active_temporal = false;
    int bank = frameCounter & 1;
    bool even = bank == 0;
    uvec4 guide = uvec4(0u);
    RtgiGrid grid = RtgiGrid(ivec2(1), ivec2(1), ivec2(1));
    vec3 view_pos = vec3(0.0);
    vec3 world_normal = vec3(0.0, 1.0, 0.0);
    uint material = 0u;
    vec4 raw = vec4(0.0);
    RtgiHistory history = RtgiHistory(vec4(0.0), vec4(0.0), 0.0);
    bool exact_static = false;
    float support = 0.0;
    float previous_luminance = 0.0;
    float luminance = 0.0;
    float frame_sigma = 0.0;
    float prev_fast_y = 0.0;

    if (rtgi_in_bounds(texel, target_res)) {
        guide = load_guide(texel, even);
        if ((guide.w & rtgi_guide_covered) == 0u) {
            uint kind = rtgi_guide_kind(guide);
            float reason = kind == rtgi_sky ? rtgi_reset_sky
                         : kind == rtgi_hand ? rtgi_reset_hand : rtgi_reset_coverage;
            store_history(texel, even, vec4(0.0), vec4(0.0), reason, 0.0, false, 0.0);
        } else {
            uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, bank), 0);
            uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, bank), 0);
            uvec4 gi_layout = texelFetch(rtgi_frame_state_sampler, ivec2(2, bank), 0);
            grid = RtgiGrid(ivec2(full_layout.xy), ivec2(full_layout.zw), ivec2(gi_layout.zw));
            vec2 jitter = uintBitsToFloat(frame.zw);
            if (frame.y != rtgi_frame_tag || frame.x != uint(frameCounter)
                || !rtgi_view_from_guide(guide, grid.full_size, jitter, gbufferProjection, view_pos)) {
                store_history(texel, even, vec4(0.0), vec4(0.0), rtgi_reset_first, 0.0, false, 0.0);
            } else {
                raw = texelFetch(rtgi_raw_sampler, texel, 0);
                bool valid_raw = (guide.w & rtgi_guide_raw_valid) != 0u
                    && rtgi_finite(raw) && all(greaterThanEqual(raw.rgb, vec3(0.0)));
                world_normal = rtgi_guide_normal(guide);
                material = rtgi_guide_material(guide);
                bool emitter_changed = (guide.w & rtgi_guide_emitter_changed) != 0u;

                uvec4 previous = texelFetch(rtgi_frame_state_sampler, ivec2(0, 1 - bank), 0);
                vec3 displacement = camera_delta();
                bool compatible = previous.y == rtgi_frame_tag
                    && rtgi_previous_frame(previous.x, frame.x)
                    && dot(displacement, displacement) < 256.0
                    && full_layout == texelFetch(rtgi_frame_state_sampler, ivec2(1, 1 - bank), 0)
                    && gi_layout == texelFetch(rtgi_frame_state_sampler, ivec2(2, 1 - bank), 0);

                float reason = rtgi_reset_first;
                vec3 scene_pos = transform(gbufferModelViewInverse, view_pos);
                if (compatible) {
                    vec3 previous_view = transform(gbufferPreviousModelView, scene_pos + displacement);
                    vec4 clip = gbufferPreviousProjection * vec4(previous_view, 1.0);
                    reason = rtgi_reset_offscreen;
                    if (rtgi_finite(clip) && clip.w > 0.0 && abs(clip.z) <= clip.w && previous_view.z < 0.0) {
                        vec2 previous_jitter = uintBitsToFloat(previous.zw);
                        vec2 previous_pixel = rtgi_raster_position(
                            clip.xy / clip.w, grid.full_size, previous_jitter
                        );
                        if (all(greaterThanEqual(previous_pixel, vec2(0.0)))
                            && all(lessThan(previous_pixel, vec2(grid.full_active)))) {
                            vec2 current_pixel = vec2(guide.x & 65535u, guide.x >> 16u) + 0.5;
                            vec2 motion_px = (previous_pixel - previous_jitter) - (current_pixel - jitter);
                            exact_static = dot(motion_px, motion_px) < sqr(0.08);
                            history = gather_history(
                                texel, exact_static, previous_pixel, grid, previous_jitter,
                                !even, previous_view, world_normal, material
                            );
                            reason = rtgi_reset_geometry;
                        }
                    }
                }

                support = clamp01(history.weight);
                if (!valid_raw) {
                    // Hold well-supported history across transient dropped observations,
                    // decaying age so persistent invalid pixels expire instead of smearing.
                    history.stats.z *= 0.5;
                    bool keep = support >= 0.5 && history.stats.z >= 1.0;
                    store_history(texel, even, keep ? history.mean : vec4(0.0),
                                  keep ? history.stats : vec4(0.0),
                                  rtgi_reset_invalid, support, false, 0.0);
                } else if (support <= 1e-4) {
                    luminance = dot(raw.rgb, luminance_weights);
                    bool stored_wc = false;
#ifdef RTGI_WORLD_CACHE
                    // Disocclusion WorldCache prior: light (age 1.5-3) on open surfaces,
                    // stronger (age 8-20) on cutout peepholes lacking spatial SVGF support.
                    if (!emitter_changed) {
                        vec3 voxel_pos = scene_to_voxel_space(scene_pos);
                        vec3 cached_rad;
                        float cache_age;
                        uint cache_stale;
                        if (world_cache_query_bilinear_with_stale(voxel_pos, world_normal, cached_rad, cache_age, cache_stale)
                            && rtgi_finite(vec4(cached_rad, cache_age))
                            && !(cache_stale > 20u && dot(cached_rad, luminance_weights) > max(0.015, 3.0 * luminance))) {
                            int same_surface_nbrs = 0;
                            int fg_nbrs = 0;
                            float center_depth = -view_pos.z;
                            float footprint = rtgi_view_footprint(center_depth, grid.gi_active, gbufferProjection);
                            vec3 view_n = transpose(mat3(gbufferModelViewInverse)) * world_normal;
                            float grazing = max(abs(dot(view_n, normalize(view_pos))), 0.02);
                            float max_chord = min(6.0, 0.15 + 2.5 * footprint / grazing);
                            int ph_n = 9 + int(frameCounter < -1);
                            for (int k = 0; k < ph_n; ++k) {
                                int dx = (k % 3) - 1;
                                int dy = (k / 3) - 1;
                                if (dx == 0 && dy == 0) {
                                    continue;
                                }
                                ivec2 nb = texel + ivec2(dx, dy);
                                if (!rtgi_in_bounds(nb, grid.gi_active)) {
                                    continue;
                                }
                                uvec4 nb_guide = load_guide(nb, even);
                                vec3 nb_view;
                                if (!rtgi_view_from_guide(nb_guide, grid.full_size, jitter,
                                                          gbufferProjection, nb_view)) {
                                    continue;
                                }
                                bool same_surf = false;
                                if (rtgi_guide_matches(nb_guide, material)) {
                                    vec3 nb_n = transpose(mat3(gbufferModelViewInverse))
                                        * rtgi_guide_normal(nb_guide);
                                    float nb_gw = rtgi_is_foliage(material)
                                        ? rtgi_foliage_weight(nb_view - view_pos, view_n, nb_n, material, 0.85)
                                        : rtgi_geometry_weight(nb_view - view_pos, view_n, nb_n,
                                                               footprint, max_chord);
                                    same_surf = nb_gw > 0.05;
                                }
                                if (same_surf) {
                                    ++same_surface_nbrs;
                                } else if (-nb_view.z < center_depth - max(0.04, 0.015 * center_depth)) {
                                    ++fg_nbrs;
                                }
                            }
                            bool isolated_peephole = (same_surface_nbrs <= 1) && (fg_nbrs >= 3);
                            float prior_age = isolated_peephole
                                ? clamp(cache_age * 2.0, 8.0, 20.0)
                                : clamp(cache_age * 0.4, 1.5, 3.0);
                            float init_age = prior_age + 1.0;
                            float alpha_init = 1.0 / init_age;
                            vec3 safe_raw = raw.rgb;
                            if (cache_age >= 4.0) {
                                float cache_y = dot(cached_rad, luminance_weights);
                                float raw_y = dot(safe_raw, luminance_weights);
                                float raw_cap = max(cache_y * 3.5, 0.15) + 0.25;
                                if (raw_y > raw_cap) {
                                    safe_raw *= raw_cap / max(raw_y, 1e-5);
                                }
                            }
                            vec3 init_mean = mix(cached_rad, safe_raw, alpha_init);
                            float init_delta = dot(safe_raw - cached_rad, luminance_weights);
                            float init_var = (1.0 - alpha_init) * alpha_init * sqr(init_delta);
                            float init_q = sqr(1.0 - alpha_init) / prior_age + sqr(alpha_init);
                            float init_fast_y = dot(init_mean, luminance_weights);
                            store_history(texel, even, vec4(init_mean, raw.a),
                                          vec4(init_var, init_q, init_age, init_fast_y),
                                          reason, support, true, alpha_init);
                            stored_wc = true;
                        }
                    }
#endif
                    if (!stored_wc) {
                        store_history(texel, even, raw,
                                      vec4(0.0, 1.0, 1.0, luminance),
                                      reason, support, true, 1.0);
                    }
                } else if (RTGI_ADAPT_STRENGTH > 0.0 && emitter_changed) {
                    // Deterministic frame-1 reset when the exact voxel emitter that lit
                    // this pixel last frame was broken/removed inside the active volume.
                    luminance = dot(raw.rgb, luminance_weights);
                    store_history(texel, even, raw,
                                  vec4(0.0, 1.0, 1.0, luminance),
                                  rtgi_reset_adaptive, support, true, 1.0);
                    // Advertise emitter_changed to coplanar tile neighbors
                    s_pos_n[ly][lx] = vec4(view_pos, uintBitsToFloat(guide.z));
                    s_meta[ly][lx] = 2u | (material << 2u);
                } else {
                    // Active temporal reprojection: publish Winsorized prev_fast_y,
                    // slow mean, raw observation, and frame_sigma to LDS.
                    previous_luminance = dot(history.mean.rgb, luminance_weights);
                    luminance = dot(raw.rgb, luminance_weights);
                    frame_sigma = sqrt(history.stats.x / max(1.0 - history.stats.y, 1e-5));
                    prev_fast_y = history.stats.w >= 0.0 ? history.stats.w : previous_luminance;

                    s_dual[ly][lx] = vec4(prev_fast_y, previous_luminance, luminance, frame_sigma);
                    s_pos_n[ly][lx] = vec4(view_pos, uintBitsToFloat(guide.z));
                    s_meta[ly][lx] = 1u | (material << 2u);
                    active_temporal = true;
                }
            }
        }
    }

    barrier();

    if (!active_temporal) {
        return;
    }

    // Zero-fetch coplanar 3x3 neighbor-only pooling from Wave32 LDS tile
    // (excluding center so a single-pixel firefly never protects itself).
    float nb_sum_fast = 0.0;
    float nb_sum_slow = 0.0;
    float nb_sum_raw = 0.0;
    float nb_sum_sigma = 0.0;
    int nb_count = 0;
    int changed_count = 0;

    if (support >= 0.50 && history.stats.z >= 2.0) {
        float footprint = rtgi_view_footprint(-view_pos.z, grid.gi_active, gbufferProjection);
        vec3 view_normal = transpose(mat3(gbufferModelViewInverse)) * world_normal;
        float max_chord = 0.25 + 3.5 * footprint;
        // Shift 3x3 window inward on 8x4 workgroup borders so edges & corners
        // pool the same 9-pixel coplanar support as interior lanes (no 8x4 grid dither).
        int cx = clamp(lx, 1, 6);
        int cy = clamp(ly, 1, 2);
        int x0 = cx - 1;
        int x1 = cx + 1;
        int y0 = cy - 1;
        int y1 = cy + 1;

        for (int ny = y0; ny <= y1; ++ny) {
            for (int nx = x0; nx <= x1; ++nx) {
                if (nx == lx && ny == ly) {
                    continue;
                }
                uint nb_meta = s_meta[ny][nx];
                if (nb_meta == 0u) {
                    continue;
                }
                uint nb_mat = nb_meta >> 2u;
                if (!rtgi_material_matches(nb_mat, material)) {
                    continue;
                }
                vec4 nb_pn = s_pos_n[ny][nx];
                uint nb_nz = floatBitsToUint(nb_pn.w);
                vec3 nb_world_n = decode_unit_vector(
                    vec2(nb_nz & 65535u, nb_nz >> 16u) / 65535.0
                );
                vec3 nb_view_n = transpose(mat3(gbufferModelViewInverse)) * nb_world_n;
                if (rtgi_geometry_weight(nb_pn.xyz - view_pos, view_normal, nb_view_n,
                                         footprint, max_chord) > 0.5) {
                    if ((nb_meta & 2u) != 0u) {
                        ++changed_count;
                    }
                    if ((nb_meta & 1u) != 0u) {
                        vec4 nb_dual = s_dual[ny][nx];
                        nb_sum_fast += nb_dual.x;
                        nb_sum_slow += nb_dual.y;
                        nb_sum_raw += nb_dual.z;
                        nb_sum_sigma += nb_dual.w;
                        ++nb_count;
                    }
                }
            }
        }
    }

    if (RTGI_ADAPT_STRENGTH > 0.0 && history.stats.z >= 3.0 && changed_count >= 2) {
        store_history(texel, even, raw, vec4(0.0, 1.0, 1.0, luminance),
                      rtgi_reset_adaptive, support, true, 1.0);
        return;
    }

    // Step 1: Soft Winsorization FIRST (unconditional, never bypassed during
    // adaptation). Uses neighbor-only nb_raw so isolated fireflies at small
    // patch_count cannot protect themselves, while corroborated lighting jumps
    // (door open / torch placed) pass through untouched.
    vec3 blend_raw = raw.rgb;
    float blend_y = luminance;
    if (history.stats.z >= 2.0) {
        float inv_nb = nb_count > 0 ? (1.0 / float(nb_count)) : 0.0;
        float nb_slow = nb_count > 0 ? (nb_sum_slow * inv_nb) : previous_luminance;
        float nb_raw = nb_count > 0 ? (nb_sum_raw * inv_nb) : 0.0;
        float ref_y = nb_count >= 2 ? max(previous_luminance, nb_slow) : previous_luminance;
        float spike_knee = max(ref_y * 3.5 + 2.5 * frame_sigma, ref_y * 2.5 + 0.12);
        bool isolated_spike = (nb_count < 2) || (luminance > max(nb_raw * 2.5, 0.18));
        if (isolated_spike && luminance > spike_knee) {
            float excess = luminance - spike_knee;
            blend_y = spike_knee + excess / (1.0 + excess / max(spike_knee, 0.05));
            blend_raw *= blend_y / max(luminance, 1e-5);
        }
    }

    // Step 2: Advance Fast EMA strictly from Winsorized blend_y so single-pixel
    // fireflies never pollute fast history or trigger false adaptive resets.
#if (defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI) || defined RTGI_RESTIR_GI
    const float alpha_fast = 0.17;
#else
    const float alpha_fast = 0.25;
#endif
    float fast_alpha_eff = max(alpha_fast, 1.0 / (history.stats.z + 1.0));
    float new_fast_y = mix(prev_fast_y, blend_y, fast_alpha_eff);

    // Step 3: Coplanar Dual-History patch statistics (screen-space smooth, zero
    // 1-block WorldCache seams and uniform 3x3 support across every 8x4 lane).
    int patch_count = nb_count + 1;
    float inv_cnt = 1.0 / float(patch_count);
    float patch_fast = (new_fast_y + nb_sum_fast) * inv_cnt;
    float patch_slow = (previous_luminance + nb_sum_slow) * inv_cnt;
    float patch_sigma = (frame_sigma + nb_sum_sigma) * inv_cnt;

    const float age_cap = max(
        float(RTGI_SPP_CAP) / float(RTGI_RAY_COUNT),
        min(float(RTGI_SPP_CAP), 64.0)
    );
    float age_retention = clamp01(support * 6.25);
    float age = min(history.stats.z * age_retention + 1.0, age_cap);
    float min_alpha = (exact_static ? 0.005 : 0.01) * RTGI_MIN_ACCUM;
    float alpha = max(1.0 / age, min_alpha);

    float discrepancy = 0.0;
    float reason = rtgi_reset_none;
    bool coherent_shift = false;
    if (RTGI_ADAPT_STRENGTH > 0.0 && support >= 0.65 && history.stats.z >= 4.0 && nb_count >= 3) {
        float signed_diff = patch_fast - patch_slow;
        bool darkening = signed_diff < 0.0;
#if (defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI) || defined RTGI_RESTIR_GI
        float n_eff = min(float(patch_count), 2.0);
        float k_sig = darkening
            ? (exact_static ? 2.7 : 3.5)
            : (exact_static ? 3.2 : 4.2);
        float sigma_band = (k_sig * inversesqrt(n_eff)) * patch_sigma;
        // Positive radiance variance is upper-tail skewed while luminance is
        // bounded below by zero; cap downward sigma_band so dim noisy doorways
        // dropping to dark do not self-lock.
        if (darkening) {
            sigma_band = min(sigma_band, (exact_static ? 0.65 : 0.74) * patch_slow);
        }
        float rel_band = (darkening
            ? (exact_static ? 0.36 : 0.50)
            : (exact_static ? 0.44 : 0.58)) * max(patch_fast, patch_slow);
        const float floor_band = 0.012;
        float adapt_alpha_max = min(0.55, 0.45 * RTGI_ADAPT_STRENGTH);
#else
        float n_eff = float(patch_count);
        float k_sig = darkening
            ? (exact_static ? 2.2 : 2.9)
            : (exact_static ? 2.6 : 3.4);
        float sigma_band = (k_sig * inversesqrt(n_eff)) * patch_sigma;
        if (darkening) {
            sigma_band = min(sigma_band, (exact_static ? 0.55 : 0.66) * patch_slow);
        }
        float rel_band = (darkening
            ? (exact_static ? 0.24 : 0.36)
            : (exact_static ? 0.28 : 0.42)) * max(patch_fast, patch_slow);
        const float floor_band = 0.002;
        float adapt_alpha_max = min(0.75, 0.65 * RTGI_ADAPT_STRENGTH);
#endif
        coherent_shift = abs(signed_diff) > max(floor_band, rel_band);
        float threshold = max(floor_band, max(rel_band, sigma_band));
        float ratio = abs(signed_diff) / max(threshold, 1e-6);
        if (ratio > 1.0) {
            discrepancy = smoothstep(1.0, 1.65, ratio);
            alpha = max(alpha, mix(alpha, adapt_alpha_max, discrepancy));
            age = min(age, max(1.0 / alpha, 4.0));
            if (discrepancy > 0.15) {
                reason = rtgi_reset_adaptive;
            }
        }
    }

    vec3 mean = mix(history.mean.rgb, blend_raw, alpha);
    float delta = blend_y - previous_luminance;
    // Exact unbiased variance in steady state (preserves rtgi_filter edge_se);
    // hold variance during coherent patch-wide shifts to prevent self-lock.
    float fast_delta = blend_y - new_fast_y;
    float var_decay = sqr(1.0 - alpha) * history.stats.x + sqr(alpha) * sqr(fast_delta);
    float var_normal = coherent_shift
        ? history.stats.x
        : (1.0 - alpha) * (history.stats.x + alpha * sqr(delta));
    float variance = mix(var_normal, var_decay, discrepancy);
    float q = sqr(1.0 - alpha) * history.stats.y + sqr(alpha);

    store_history(texel, even, vec4(mean, raw.a),
                  vec4(variance, q, age, new_fast_y),
                  reason, support, true, alpha);
}
