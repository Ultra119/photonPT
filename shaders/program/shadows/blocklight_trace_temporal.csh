// Full-resolution (1.0x) 3-Channel Decoupled Path-Traced Direct Blocklight
// (Static Voxels + Dynamic Entities + Foliage Contact Shadows in ONE unified
// visibility ray) + Wave32 Entity-Aware Dual-History Temporal Accumulation
// into Region [6*N .. 10*N) of bufferObject.2.
//
// Zero subtraction -> mathematically impossible to eat moonlight/skylight GI,
// create blur(H)-H seam halos, or double-shadow grass blades.
// Zero ReSTIR weight noise on 1-4 lights via sorted 4-slot analytical L_exact;
// automatic coplanar ReSTIR-luminance scaling for 5+ emitter clusters (lava
// lakes / glowstone walls).

#include "/include/global.glsl"

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#define PT_BLOCKLIGHT_ACTIVE
#endif

#ifdef PT_BLOCKLIGHT_ACTIVE

const vec2 workGroupsRender = vec2(1.0, 1.0);
layout(local_size_x = 8, local_size_y = 4) in;

// ------------
//   Uniforms
// ------------

uniform sampler2D colortex1;
uniform sampler2D depthtex1;
uniform usampler2D rtgi_frame_state_sampler;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;

#include "/include/lighting/rt/voxel_samplers.glsl"

layout(std430, binding = 3) readonly buffer RtgiRestirDiBuffer {
    uvec4 di_reservoirs[];
};

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform float near;
uniform float far;
uniform int frameCounter;
uniform bool world_age_changed;
uniform vec2 taa_offset;

// ------------
//   Includes
// ------------

#include "/include/utility/camera_motion.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/utility/stbn.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/rt/rtgi_opaque_depth.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"

#include "/include/lighting/rt/voxel_dda.glsl"
#ifdef BLOCKLIGHT_ENTITY_SHADOWS
#define ENTITY_GRID_READONLY
#include "/include/lighting/rt/entity_grid.glsl"
#endif
#include "/include/lighting/rt/rtgi_restir.glsl"

#include "/include/lighting/shadows/shadow_denoise.glsl"
#include "/include/lighting/shadows/blocklight_denoise.glsl"

shared vec4 tile_raw[4][8]; // rgb: raw_di, a: 0 = invalid, 1 = static world, 2 = entity-occluded world
shared vec2 tile_aux[4][8]; // x: penumbra_world, y: raw_luma

uvec4 load_spatial_di_full(ivec2 tap, ivec2 target_res, int spatial_bank) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(spatial_bank) * stride + uint(tap.y) * uint(target_res.x) + uint(tap.x);
    return idx < di_reservoirs.length() ? di_reservoirs[idx] : uvec4(0u);
}

uint load_spatial_di_key(ivec2 tap, ivec2 target_res, int spatial_bank) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(spatial_bank) * stride + uint(tap.y) * uint(target_res.x) + uint(tap.x);
    return idx < di_reservoirs.length() ? di_reservoirs[idx].x : 0u;
}

uvec4 load_rtgi_guide(ivec2 tap, bool even) {
    return even ? texelFetch(rtgi_guide_even_sampler, tap, 0)
                : texelFetch(rtgi_guide_odd_sampler, tap, 0);
}

// Short-range foliage-only screen-space contact shadow (grass, tall grass,
// flowers, ferns, crops, vines) using depthtex2 + colortex1 material check.
// Strictly ignores solid blocks (already traced in 3D voxels) and entities
// (already traced in 3D entity triangles) -> 0% double-shadowing!
float blocklight_foliage_contact_shadow(
    vec3 center_view,
    vec3 world_normal,
    vec3 ray_dir_world,
    float ray_dist,
    ivec2 full_size,
    ivec2 full_active,
    vec2 jitter,
    float dither
) {
    float view_depth = -center_view.z;
    if (view_depth > 22.0 || ray_dist <= 0.40) {
        return 1.0;
    }
    float max_dist = min(2.0, ray_dist - 0.28);
    if (max_dist <= 0.12) {
        return 1.0;
    }

    vec3 light_dir_view = mat3(gbufferModelView) * ray_dir_world;
    vec3 view_normal = mat3(gbufferModelView) * world_normal;
    vec3 ray_start = center_view + view_normal * (0.015 + 0.002 * view_depth);

    const int steps = 6;
    const float inv_steps = 1.0 / float(steps);
    float px_scale = gbufferProjection[0].x;
    float py_scale = gbufferProjection[1].y;
    float px_off = gbufferProjection[2].x;
    float py_off = gbufferProjection[2].y;
    float proj_z = gbufferProjection[2].z;
    float proj_w = gbufferProjection[3].z;

    int dyn_steps = steps + int(frameCounter < -1);
    for (int i = 0; i < dyn_steps; ++i) {
        float u = (float(i) + dither) * inv_steps;
        float frac = u * u;
        vec3 ray_pos = ray_start + light_dir_view * (frac * max_dist);
        if (ray_pos.z >= -0.05) {
            break;
        }
        float inv_neg_z = rcp(-ray_pos.z);
        vec2 ndc = vec2(ray_pos.x * px_scale, ray_pos.y * py_scale) * inv_neg_z - vec2(px_off, py_off);
        vec2 screen_px = rtgi_raster_position(ndc, full_size, jitter);
        ivec2 sample_px = ivec2(floor(screen_px));
        if (!rtgi_in_bounds(sample_px, full_active)) {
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
        float z_thick = clamp(max(0.18 + 0.025 * ray_depth, step_len * 1.1), 0.18, 0.55);
        if (dz > z_bias && dz < z_thick) {
            uint tap_mat = uint(round(255.0 * unpack_unorm_2x8(texelFetch(colortex1, sample_px, 0).y).y));
            if (rtgi_is_foliage(tap_mat)) {
                float dist_fade = 1.0 - smoothstep(0.70, 1.0, frac);
                vec2 edge = min(screen_px, vec2(full_active) - screen_px);
                float edge_fade = smoothstep(0.0, 24.0, min(edge.x, edge.y));
                return 1.0 - dist_fade * edge_fade;
            }
        }
    }
    return 1.0;
}

bool gather_blocklight_history(
    ivec2 texel,
    ivec2 full_size,
    ivec2 full_active,
    int prev_bank,
    vec3 world_normal,
    float cur_linear_z,
    out vec3 hist_rad,
    out float hist_fast_luma,
    out float hist_sigma_rel,
    out float hist_age,
    out float hist_penumbra,
    out vec3 hist_light_dir,
    out bool hist_ent_zone
) {
    hist_rad = vec3(0.0);
    hist_fast_luma = 0.0;
    hist_sigma_rel = 0.0;
    hist_age = 0.0;
    hist_penumbra = 0.0;
    hist_light_dir = vec3(0.0, 1.0, 0.0);
    hist_ent_zone = false;

    if (world_age_changed) {
        return false;
    }

    uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, prev_bank), 0);
    uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, prev_bank), 0);
    uvec4 prev_di = texelFetch(rtgi_frame_state_sampler, ivec2(3, prev_bank), 0);
    vec3 displacement = camera_delta();
    if (frame.y != rtgi_frame_tag
        || !rtgi_previous_frame(frame.x, uint(frameCounter))
        || prev_di.x != frame.x || prev_di.y != rtgi_frame_tag
        || full_layout != uvec4(full_size, full_active)
        || dot(displacement, displacement) >= 256.0) {
        return false;
    }

    bool cam_exact_static = dot(displacement, displacement) < 1e-8
        && max_of(abs(gbufferModelView[0].xyz - gbufferPreviousModelView[0].xyz)) < 1e-5
        && max_of(abs(gbufferModelView[1].xyz - gbufferPreviousModelView[1].xyz)) < 1e-5
        && max_of(abs(gbufferModelView[2].xyz - gbufferPreviousModelView[2].xyz)) < 1e-5;
    if (cam_exact_static) {
        uint g_raw = shadow_load_guide_raw(texel, full_size, prev_bank);
        float tap_z, tap_nc;
        sigma_unpack_guide(g_raw, tap_z, tap_nc);
        BlocklightHistorySample h = bl_load_history(texel, full_size, prev_bank);
        if (h.valid && h.age >= 1.0 && tap_z > 0.0) {
            vec3 tap_world_normal = decode_unit_vector(unpack_unorm_2x8(tap_nc));
            float z_tol = max(0.05, 0.03 * cur_linear_z);
            if (dot(world_normal, tap_world_normal) >= 0.90
                && abs(tap_z - cur_linear_z) <= z_tol) {
                hist_rad = h.radiance;
                hist_fast_luma = h.fast_luma;
                hist_sigma_rel = h.sigma_rel;
                hist_age = h.age;
                hist_penumbra = h.penumbra_world;
                hist_light_dir = h.light_dir;
                hist_ent_zone = h.ent_zone;
                return true;
            }
        }
        return false;
    }

    vec2 cur_jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec2 cur_ndc_xy = rtgi_raster_ndc(vec2(texel) + 0.5, full_size, cur_jitter);
    vec2 cur_inv_proj = vec2(rcp(gbufferProjection[0].x), rcp(gbufferProjection[1].y));
    vec2 cur_proj_off = vec2(
        gbufferProjection[2].x * cur_inv_proj.x,
        gbufferProjection[2].y * cur_inv_proj.y
    );
    vec3 cur_view = vec3(
        cur_ndc_xy.x * cur_inv_proj.x + cur_proj_off.x,
        cur_ndc_xy.y * cur_inv_proj.y + cur_proj_off.y,
        -1.0
    ) * cur_linear_z;
    vec3 scene_pos = view_to_scene_space(cur_view);

    vec3 prev_view = transform(gbufferPreviousModelView, scene_pos + displacement);
    vec4 clip = gbufferPreviousProjection * vec4(prev_view, 1.0);
    if (!rtgi_finite(clip) || clip.w <= 0.0 || abs(clip.z) > clip.w || prev_view.z >= 0.0) {
        return false;
    }

    vec2 prev_jitter = uintBitsToFloat(frame.zw);
    vec2 prev_pixel = rtgi_raster_position(clip.xy / clip.w, full_size, prev_jitter);
    if (any(lessThan(prev_pixel, vec2(0.0)))
        || any(greaterThanEqual(prev_pixel, vec2(full_active)))) {
        return false;
    }

    vec2 prev_inv_proj = vec2(
        rcp(gbufferPreviousProjection[0].x),
        rcp(gbufferPreviousProjection[1].y)
    );
    vec2 prev_proj_off = vec2(
        gbufferPreviousProjection[2].x * prev_inv_proj.x,
        gbufferPreviousProjection[2].y * prev_inv_proj.y
    );

    mat3 prev_rot = mat3(gbufferPreviousModelView);
    vec3 prev_normal = prev_rot * world_normal;
    float prev_z = max(-prev_view.z, near);
    float pixel_footprint = max(
        prev_z * 2.0 * abs(prev_inv_proj.y) / float(max(full_active.y, 1)),
        0.005
    );
    float plane_tol = max(0.05, 2.5 * pixel_footprint);

    vec2 sample_pos = prev_pixel - 0.5;
    ivec2 base = ivec2(floor(sample_pos));
    vec2 frac = clamp01(sample_pos - vec2(base));

    float w_sum = 0.0;
    vec3 dir_sum = vec3(0.0);
    int tap_count = 4 + int(frameCounter < -1);
    for (int ti = 0; ti < tap_count; ++ti) {
        int x = ti & 1;
        int y = ti >> 1;
        ivec2 tap = base + ivec2(x, y);
        if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, full_active))) {
            continue;
        }
        float bw = (x == 0 ? 1.0 - frac.x : frac.x) * (y == 0 ? 1.0 - frac.y : frac.y);
        if (bw <= 0.0) {
            continue;
        }

        uint g_raw = shadow_load_guide_raw(tap, full_size, prev_bank);
        float tap_z, tap_nc;
        sigma_unpack_guide(g_raw, tap_z, tap_nc);
        BlocklightHistorySample h = bl_load_history(tap, full_size, prev_bank);
        if (!h.valid || h.age < 1.0 || tap_z <= 0.0) {
            continue;
        }

        vec3 tap_world_normal = decode_unit_vector(unpack_unorm_2x8(tap_nc));
        if (dot(world_normal, tap_world_normal) < 0.90) {
            continue;
        }

        vec3 tap_view = sigma_reconstruct_prev_view(
            tap, full_size, prev_jitter, prev_inv_proj, prev_proj_off, tap_z
        );
        float plane_dist = abs(dot(tap_view - prev_view, prev_normal));
        if (plane_dist > plane_tol) {
            continue;
        }

        float w = bw * (1.0 - plane_dist / plane_tol);
        hist_rad += w * h.radiance;
        hist_fast_luma += w * h.fast_luma;
        hist_sigma_rel += w * h.sigma_rel;
        hist_age += w * h.age;
        hist_penumbra += w * h.penumbra_world;
        dir_sum += w * h.light_dir;
        hist_ent_zone = hist_ent_zone || h.ent_zone;
        w_sum += w;
    }

    if (w_sum <= 1e-5) {
        return false;
    }

    float inv_w = rcp(w_sum);
    hist_rad *= inv_w;
    hist_fast_luma *= inv_w;
    hist_sigma_rel *= inv_w;
    hist_age *= inv_w;
    hist_penumbra *= inv_w;
    float dlen = length(dir_sum);
    hist_light_dir = dlen > 1e-4 ? (dir_sum * rcp(dlen)) : vec3(0.0, 1.0, 0.0);
    return true;
}

void main() {
    int bank = frameCounter & 1;
    uvec4 di_stamp = texelFetch(rtgi_frame_state_sampler, ivec2(3, bank), 0);
    bool run_di = has_voxel_emitters()
        && di_stamp.x == uint(frameCounter)
        && di_stamp.y == rtgi_frame_tag;
    if (!run_di) {
        return;
    }

    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 full_active = rtgi_active_size(full_size);
    bool in_active = rtgi_in_bounds(texel, full_active);
#ifdef BLOCKLIGHT_ENTITY_SHADOWS
    bool has_entities = entity_grid_has_triangles();
#else
    const bool has_entities = false;
#endif

    vec3 raw_di = vec3(0.0);
    float penumbra_world = 0.0;
    float linear_z = 0.0;
    float normal_code = 0.0;
    vec3 dom_light_dir = vec3(0.0, 1.0, 0.0);
    bool is_world_px = false;
    bool any_ent_hit = false;

    if (in_active) {
        RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
        is_world_px = (surface.kind == rtgi_world);
        if (is_world_px) {
            uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, bank), 0);
            uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, bank), 0);
            uvec4 gi_layout = texelFetch(rtgi_frame_state_sampler, ivec2(2, bank), 0);
            RtgiGrid grid = RtgiGrid(ivec2(full_layout.xy), ivec2(full_layout.zw), ivec2(gi_layout.zw));
            ivec2 target_res = ivec2(gi_layout.xy);
            vec2 jitter = uintBitsToFloat(frame.zw);

            vec3 position_view = rtgi_opaque_view_pos(
                surface, vec2(texel) + 0.5, full_size, jitter
            );
            vec3 position_scene = view_to_scene_space(position_view);
            linear_z = max(-position_view.z, near);

            vec4 gbuf0 = texelFetch(colortex1, texel, 0);
            normal_code = gbuf0.z;
            vec3 flat_normal = decode_unit_vector(unpack_unorm_2x8(normal_code));
            uint material_mask = uint(round(255.0 * unpack_unorm_2x8(gbuf0.y).y));
            bool two_sided = rtgi_is_foliage(material_mask);

#if defined WORLD_NETHER || !defined SHADOW_PCF
            shadow_store_guide_only(texel, full_size, bank, linear_z, normal_code);
#endif

            vec3 voxel_pos = scene_to_voxel_space(position_scene);
            if (all(greaterThanEqual(voxel_pos, vec3(0.0)))
                && all(lessThan(voxel_pos, rt_voxel_size_f))) {
                ivec2 base;
                vec2 frac;
                rtgi_footprint(vec2(texel) + 0.5, grid, base, frac);
                int spatial_bank = 1 - bank;

                uvec4 r0 = rtgi_in_bounds(base + ivec2(0, 0), grid.gi_active)
                    ? load_spatial_di_full(base + ivec2(0, 0), target_res, spatial_bank) : uvec4(0u);
                uvec4 r1 = rtgi_in_bounds(base + ivec2(1, 0), grid.gi_active)
                    ? load_spatial_di_full(base + ivec2(1, 0), target_res, spatial_bank) : uvec4(0u);
                uvec4 r2 = rtgi_in_bounds(base + ivec2(0, 1), grid.gi_active)
                    ? load_spatial_di_full(base + ivec2(0, 1), target_res, spatial_bank) : uvec4(0u);
                uvec4 r3 = rtgi_in_bounds(base + ivec2(1, 1), grid.gi_active)
                    ? load_spatial_di_full(base + ivec2(1, 1), target_res, spatial_bank) : uvec4(0u);

                if (((r0.x | r1.x | r2.x | r3.x) >> 31u) != 0u) {
                    bool all_same_untinted = ((r0.x >> 31u) != 0u)
                        && ((r0.x & 0x0FFFFFFFu) == (r1.x & 0x0FFFFFFFu))
                        && ((r0.x & 0x0FFFFFFFu) == (r2.x & 0x0FFFFFFFu))
                        && ((r0.x & 0x0FFFFFFFu) == (r3.x & 0x0FFFFFFFu))
                        && (((r0.y | r1.y | r2.y | r3.y) >> 31u) == 0u);
                    bool all4_valid_untinted = ((r0.x & r1.x & r2.x & r3.x) >> 31u) != 0u
                        && (((r0.y | r1.y | r2.y | r3.y) >> 31u) == 0u);

                    vec3 stbn = sample_stbn(texel, frameCounter).rgb;
                    vec3 view_normal = mat3(gbufferModelView) * flat_normal;
                    float footprint = rtgi_view_footprint(-position_view.z, grid.gi_active, gbufferProjection);
                    float grazing = max(abs(dot(view_normal, normalize(position_view))), 0.02);
                    float max_chord = min(2.5, 0.08 + 2.5 * footprint / grazing);
                    bool even = (bank == 0);

                    uvec4 cells = uvec4(0u);
                    int cell_cnt = 0;
                    float total_w = 0.0;
                    float lit_w = 0.0;
                    float dropped_w = 0.0;
                    float restir_lum_sum = 0.0;
                    int geom_hits = 0;

                    int bi_n = 4 + int(frameCounter < -1);
                    for (int k = 0; k < bi_n; ++k) {
                        ivec2 off = ivec2(k & 1, k >> 1);
                        ivec2 tap = base + off;
                        float bw = rtgi_bilinear_weight(off, frac);
                        if (bw <= 0.0 || !rtgi_in_bounds(tap, grid.gi_active)) {
                            continue;
                        }
                        uvec4 g = load_rtgi_guide(tap, even);
                        vec3 tap_view;
                        if (!rtgi_guide_matches(g, material_mask)
                            || !rtgi_view_from_guide(g, grid.full_size, jitter, gbufferProjection, tap_view)) {
                            continue;
                        }
                        vec3 tap_n = mat3(gbufferModelView) * rtgi_guide_normal(g);
                        float gw = two_sided
                            ? rtgi_foliage_weight(tap_view - position_view, view_normal, tap_n, material_mask, 0.75)
                            : rtgi_geometry_weight(tap_view - position_view, view_normal, tap_n, footprint, max_chord);
                        if (gw > 0.35) {
                            ++geom_hits;
                        }
                        float w = bw * gw;
                        if (w <= 1e-4) {
                            continue;
                        }
                        total_w += w;

                        uvec4 rp = (k == 0) ? r0 : ((k == 1) ? r1 : ((k == 2) ? r2 : r3));
                        if ((rp.x >> 31u) == 0u) {
                            continue;
                        }
                        lit_w += w;
                        float r_lum = uintBitsToFloat(rp.z) * uintBitsToFloat(rp.w);
                        if (rtgi_finite(vec4(r_lum, 0.0, 0.0, 0.0)) && r_lum > 0.0) {
                            restir_lum_sum += w * r_lum;
                        }
                        uint ck = (rp.x & 0x0FFFFFFFu) | (1u << 31u);
                        if (ck != cells.x && ck != cells.y && ck != cells.z && ck != cells.w) {
                            if (cell_cnt == 0) {
                                cells.x = ck;
                                cell_cnt = 1;
                            } else if (cell_cnt == 1) {
                                cells.y = ck;
                                cell_cnt = 2;
                            } else if (cell_cnt == 2) {
                                cells.z = ck;
                                cell_cnt = 3;
                            } else if (cell_cnt == 3) {
                                cells.w = ck;
                                cell_cnt = 4;
                            } else {
                                dropped_w += w;
                            }
                        }
                    }

                    // Probe 4 cardinal half-res neighbors when lighting is visible
                    // (> 0.015 luma) to both catch weak 2nd-4th emitters AND
                    // detect 5+ emitter clusters (lava lakes / glowstone walls).
                    float avg_restir_y = (lit_w > 1e-4) ? (restir_lum_sum * rcp(lit_w)) : 0.0;
                    bool has_many_emitters = dropped_w > 0.0;
                    if (cell_cnt > 0 && avg_restir_y > 0.015) {
                        int ex_n = 4 + int(frameCounter < -1);
                        for (int e = 0; e < ex_n; ++e) {
                            ivec2 eoff;
                            if (e == 0) eoff = ivec2(-1, 0);
                            else if (e == 1) eoff = ivec2(2, 1);
                            else if (e == 2) eoff = ivec2(1, -1);
                            else eoff = ivec2(0, 2);

                            ivec2 tap = base + eoff;
                            if (!rtgi_in_bounds(tap, grid.gi_active)) {
                                continue;
                            }
                            uint rk = load_spatial_di_key(tap, target_res, spatial_bank);
                            if ((rk >> 31u) == 0u) {
                                continue;
                            }
                            uint ck = (rk & 0x0FFFFFFFu) | (1u << 31u);
                            if (ck == cells.x || ck == cells.y || ck == cells.z || ck == cells.w) {
                                continue;
                            }
                            uvec4 g = load_rtgi_guide(tap, even);
                            vec3 tap_view;
                            if (!rtgi_guide_matches(g, material_mask)
                                || !rtgi_view_from_guide(g, grid.full_size, jitter, gbufferProjection, tap_view)) {
                                continue;
                            }
                            vec3 tap_n = mat3(gbufferModelView) * rtgi_guide_normal(g);
                            float gw = two_sided
                                ? rtgi_foliage_weight(tap_view - position_view, view_normal, tap_n, material_mask, 0.75)
                                : rtgi_geometry_weight(tap_view - position_view, view_normal, tap_n, footprint, max_chord);
                            if (gw > 0.25) {
                                if (cell_cnt == 1) {
                                    cells.y = ck;
                                    cell_cnt = 2;
                                } else if (cell_cnt == 2) {
                                    cells.z = ck;
                                    cell_cnt = 3;
                                } else if (cell_cnt == 3) {
                                    cells.w = ck;
                                    cell_cnt = 4;
                                } else {
                                    has_many_emitters = true;
                                    break;
                                }
                            }
                        }
                    } else if (cell_cnt == 0 && geom_hits == 0) {
                        // 3x3 coplanar fallback for 1-pixel silhouette edges.
                        ivec2 center_cell = rtgi_cell(texel, grid);
                        float best_score = 0.0;
                        int fb_n = 9 + int(frameCounter < -1);
                        for (int k = 0; k < fb_n; ++k) {
                            int dx = (k % 3) - 1;
                            int dy = (k / 3) - 1;
                            ivec2 tap = center_cell + ivec2(dx, dy);
                            if (!rtgi_in_bounds(tap, grid.gi_active)) {
                                continue;
                            }
                            ivec2 bo = tap - base;
                            if (all(greaterThanEqual(bo, ivec2(0))) && all(lessThanEqual(bo, ivec2(1)))) {
                                continue;
                            }
                            uint rk = load_spatial_di_key(tap, target_res, spatial_bank);
                            if ((rk >> 31u) == 0u) {
                                continue;
                            }
                            uvec4 g = load_rtgi_guide(tap, even);
                            vec3 tap_view;
                            if (!rtgi_guide_matches(g, material_mask)
                                || !rtgi_view_from_guide(g, grid.full_size, jitter, gbufferProjection, tap_view)) {
                                continue;
                            }
                            vec3 tap_n = mat3(gbufferModelView) * rtgi_guide_normal(g);
                            float gw = two_sided
                                ? rtgi_foliage_weight(tap_view - position_view, view_normal, tap_n, material_mask, 0.75)
                                : rtgi_geometry_weight(tap_view - position_view, view_normal, tap_n, footprint, max_chord);
                            if (gw <= 0.05) {
                                continue;
                            }
                            vec2 dp = vec2(rtgi_anchor(tap, grid) - texel);
                            float score = gw * rcp(1.0 + dot(dp, dp));
                            if (score > best_score) {
                                best_score = score;
                                cells.x = (rk & 0x0FFFFFFFu) | (1u << 31u);
                                cell_cnt = 1;
                            }
                        }
                    }

                    if (cell_cnt > 0) {
                        // Sort active emitter keys into ascending order so all
                        // 32 lanes of a Wave32 trace the EXACT same emitter on
                        // each iteration `s` (coherent AABB early-outs & L1 hits!).
                        if (cell_cnt >= 2) {
                            uint a = cells.x, b = cells.y;
                            cells.x = min(a, b); cells.y = max(a, b);
                        }
                        if (cell_cnt >= 3) {
                            uint a = cells.y, b = cells.z;
                            cells.y = min(a, b); cells.z = max(a, b);
                            a = cells.x; b = cells.y;
                            cells.x = min(a, b); cells.y = max(a, b);
                        }
                        if (cell_cnt >= 4) {
                            uint a = cells.z, b = cells.w;
                            cells.z = min(a, b); cells.w = max(a, b);
                            a = cells.y; b = cells.z;
                            cells.y = min(a, b); cells.z = max(a, b);
                            a = cells.x; b = cells.y;
                            cells.x = min(a, b); cells.y = max(a, b);
                        }

                        bool unanimous_vox_vis = all_same_untinted && (cell_cnt == 1)
                            && (geom_hits == 4) && !two_sided;
                        bool all4_lit_untinted = all4_valid_untinted && (geom_hits == 4) && !two_sided;
                        vec3 origin = rtgi_receiver_origin(voxel_sampler, voxel_pos, flat_normal, material_mask);
                        float accum_pen_w = 0.0;
                        vec3 accum_dir_w = vec3(0.0);
                        float accum_pen_luma_w = 0.0;
                        float exact_unocc_y = 0.0;
                        // Track strongest unoccluded nearby emitter compactly
                        // (5 VGPRs total) for 1-shot foliage SSCS after the loop.
                        vec3 fol_lit_rad = vec3(0.0);
                        uint fol_dir_p = 0u;
                        float fol_lit_y = 0.0;
                        float fol_lit_dist = 0.0;
                        float dim_vox_thresh = max(0.015, 0.04 * avg_restir_y);

                        int s_end = cell_cnt + int(frameCounter < -1);
                        for (int s = 0; s < s_end; ++s) {
                            uint ck = (s == 0) ? cells.x
                                : ((s == 1) ? cells.y : ((s == 2) ? cells.z : cells.w));
                            ivec3 em_cell = ivec3(
                                int(ck & 1023u),
                                int((ck >> 10u) & 255u),
                                int((ck >> 18u) & 1023u)
                            );
                            if (!is_inside_voxel_grid(em_cell)) {
                                continue;
                            }
                            uint em_payload = texelFetch(voxel_sampler, em_cell, 0).r;
                            if (!emitter_index_member(em_payload)) {
                                continue;
                            }
                            uint block_id = voxel_block_id(em_payload);
                            EmitterBox em_box = voxel_emitter_box_from_payload(em_payload);

                            // Compute exposed-face-weighted centroid on the actual
                            // emitter surface (fixes flush floor/wall glowstone &
                            // lava surfaces whose box_center sits behind the plane!).
                            vec3 sides = emitter_exposed_sides(voxel_sampler, em_cell, block_id, em_box, origin);
                            vec3 fweights = emitter_face_weights(em_box, sides, origin - vec3(em_cell));
                            float proj_area = dot(fweights, vec3(1.0));
                            if (proj_area <= 0.0) {
                                continue;
                            }
                            vec3 box_center = 0.5 * (em_box.lo + em_box.hi);
                            vec3 em_point = box_center;
                            if (fweights.x > 0.0 || fweights.y > 0.0 || fweights.z > 0.0) {
                                vec3 fx = vec3(sides.x > 0.0 ? em_box.hi.x : em_box.lo.x, box_center.y, box_center.z);
                                vec3 fy = vec3(box_center.x, sides.y > 0.0 ? em_box.hi.y : em_box.lo.y, box_center.z);
                                vec3 fz = vec3(box_center.x, box_center.y, sides.z > 0.0 ? em_box.hi.z : em_box.lo.z);
                                em_point = (fweights.x * fx + fweights.y * fy + fweights.z * fz) * rcp(proj_area);
                            }

                            vec3 delta_c = (vec3(em_cell) + em_point) - origin;
                            float dist_sq = dot(delta_c, delta_c);
                            if (!(dist_sq > 1e-6) || dist_sq >= sqr(rt_primary_max_distance)) {
                                continue;
                            }
                            float dist_c = sqrt(dist_sq);
                            vec3 dir_c = delta_c * rcp(dist_c);
                            float cos_x = rtgi_receiver_cos(flat_normal, dir_c, two_sided);
                            if (cos_x <= 0.0) {
                                continue;
                            }

                            vec3 emission = get_voxel_emission(block_id, em_box);
                            float geom_factor = (cos_x * proj_area * rcp_pi) * rcp(max(dist_sq, 0.12));
                            vec3 em_rad = max0(emission * geom_factor);
                            float em_y = sigma_luma(em_rad);
                            if (em_y <= 1e-5) {
                                continue;
                            }
                            exact_unocc_y += em_y;

                            vec3 ext = max(em_box.hi - em_box.lo, vec3(0.04));
                            float r_em = clamp(0.38 * length(ext), 0.05, 0.55);

                            vec2 jit_uv = (s == 0)
                                ? stbn.gb
                                : fract(stbn.gb + vec2(0.75487766, 0.56984029) * float(s));
                            vec3 ref_up = abs(dir_c.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
                            vec3 t_u = normalize(cross(ref_up, dir_c));
                            vec3 t_v = cross(dir_c, t_u);
                            float r_u = sqrt(clamp01(jit_uv.x));
                            float phi = tau * jit_uv.y;
                            vec3 disk_off = (t_u * cos(phi) + t_v * sin(phi)) * (0.46 * ext * r_u);
                            vec3 jit_local = clamp(
                                em_point + disk_off,
                                em_box.lo + vec3(0.004),
                                em_box.hi - vec3(0.004)
                            );
                            vec3 delta_ray = (vec3(em_cell) + jit_local) - origin;
                            float ray_dist_sq = dot(delta_ray, delta_ray);
                            if (!(ray_dist_sq > 1e-6) || (!two_sided && dot(flat_normal, delta_ray) <= 0.0)) {
                                delta_ray = delta_c;
                                ray_dist_sq = dist_sq;
                            }
                            float ray_dist = sqrt(ray_dist_sq);
                            vec3 ray_dir = delta_ray * rcp(ray_dist);

                            // Unified single-ray visibility:
                            //   1) Entity + animated block-entity triangles
                            //   2) Static voxel DDA (skipped on unanimous open interiors)
                            //   3) Short-range foliage-only contact shadow
                            vec3 vis_trans = vec3(1.0);
                            float blocker_dist = 1e6;
                            bool hit_ent = false;

                            // Skip expensive long-range static voxel DDA when all
                            // 4 coplanar half-res corners already proved untinted
                            // visibility and this emitter is either the sole light
                            // or a dim/distant secondary light (< dim_vox_thresh).
                            bool skip_vox = unanimous_vox_vis
                                || (all4_lit_untinted && (em_y < dim_vox_thresh || dist_sq > 144.0));
                            bool trace_ent = has_entities && !(all4_lit_untinted && em_y < 0.008);

#ifdef BLOCKLIGHT_ENTITY_SHADOWS
                            if (trace_ent) {
                                vec3 ent_origin = origin
                                    + flat_normal * (0.018 + 0.018 * (1.0 - clamp01(cos_x)));
                                vec4 ent = entity_trace_visibility(
                                    ent_origin, ray_dir, 0.02, max(ray_dist - 0.03, 0.02), frameCounter
                                );
                                if (ent.w >= 0.0) {
                                    vis_trans *= ent.rgb;
                                    blocker_dist = ent.w;
                                    hit_ent = true;
                                }
                            }
#endif

                            if (max_of(vis_trans) > 1e-4 && !skip_vox) {
                                float vox_end = min(max(ray_dist - 0.03, 0.01), rt_primary_max_distance);
#if defined BLOCK_ENTITY_SHADOWS && defined BLOCKLIGHT_ENTITY_SHADOWS
                                VoxelHit vhit = trace_voxel_visibility_compact_ex(
                                    voxel_sampler, origin, ray_dir, vox_end, true
                                );
#else
                                VoxelHit vhit = trace_voxel_visibility_compact_ex(
                                    voxel_sampler, origin, ray_dir, vox_end, false
                                );
#endif
                                if (vhit.status == voxel_hit_surface && vhit.cell != em_cell) {
                                    vis_trans = vec3(0.0);
                                    blocker_dist = min(blocker_dist, vhit.distance);
                                    hit_ent = false;
                                } else {
                                    vis_trans *= vhit.transmittance;
                                }
                            }

                            vec3 contrib = em_rad * vis_trans;
                            raw_di += contrib;

                            float vis_y = sigma_luma(vis_trans);
                            float lit_y = em_y * vis_y;
                            if (!two_sided && lit_y > fol_lit_y && lit_y > 0.012 && dist_sq < 64.0) {
                                fol_lit_rad = contrib;
                                fol_dir_p = packUnorm2x16(encode_unit_vector(ray_dir));
                                fol_lit_y = lit_y;
                                fol_lit_dist = ray_dist;
                            }

                            float blocked_w = em_y * clamp01(1.0 - vis_y);
                            if (blocked_w > 1e-5 && blocker_dist < ray_dist) {
                                if (hit_ent) {
                                    any_ent_hit = true;
                                }
                                float phys_pen = r_em * blocker_dist
                                    * rcp(max(ray_dist - blocker_dist, 0.05))
                                    * SHADOW_PENUMBRA_SCALE;
                                float contact_pen = hit_ent
                                    ? (0.085 * (1.0 - smoothstep(0.0, 0.28, blocker_dist)))
                                    : 0.0;
                                float pen = clamp(max(phys_pen, contact_pen), 0.0, 2.4);
                                accum_pen_w += pen * blocked_w;
                                accum_dir_w += ray_dir * blocked_w;
                                accum_pen_luma_w += blocked_w;
                            }
                        }

                        // Single-shot foliage-only contact shadow AFTER the DDA loop
                        // (reconstructs view pos from linear_z to avoid keeping
                        // position_view/jitter live across the DDA loop).
                        if (fol_lit_y > 0.012) {
                            vec2 fol_jit = rtgi_raster_jitter(taa_offset, full_size);
                            vec3 fol_view = sigma_filter_view_pos(
                                texel, full_size, fol_jit, linear_z, gbufferProjectionInverse
                            );
                            vec3 fol_dir = decode_unit_vector(unpackUnorm2x16(fol_dir_p));
                            float fol_vis = blocklight_foliage_contact_shadow(
                                fol_view, flat_normal, fol_dir, fol_lit_dist,
                                full_size, full_active, fol_jit, stbn.r
                            );
                            if (fol_vis < 0.999) {
                                raw_di = max0(raw_di - fol_lit_rad * (1.0 - fol_vis));
                            }
                        }

                        // For 5+ emitter clusters (lava lakes / glowstone walls),
                        // scale total direct energy cleanly to match the 2x2
                        // coplanar ReSTIR DI luminance (exact 1.0 for 1-4 lights!).
                        if (has_many_emitters && lit_w > 1e-4 && exact_unocc_y > 1e-4) {
                            float cluster_scale = clamp(avg_restir_y * rcp(exact_unocc_y), 1.0, 12.0);
                            raw_di *= cluster_scale;
                        }

                        if (accum_pen_luma_w > 1e-5) {
                            float inv_al = rcp(accum_pen_luma_w);
                            penumbra_world = accum_pen_w * inv_al;
                            float dlen = length(accum_dir_w);
                            if (dlen > 1e-5) {
                                dom_light_dir = accum_dir_w * rcp(dlen);
                            }
                        }

                        float rad_y = sigma_luma(raw_di);
                        if (RTGI_MAX_RADIANCE > 0.0 && rad_y > RTGI_MAX_RADIANCE) {
                            raw_di *= RTGI_MAX_RADIANCE * rcp(max(rad_y, eps));
                        }
                        raw_di = min(max0(raw_di), vec3(65000.0));
                    }
                }
            }
        }
    }

    float raw_luma_init = sigma_luma(raw_di);
    float tile_flag = is_world_px ? (any_ent_hit ? 2.0 : 1.0) : 0.0;
    tile_raw[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = vec4(raw_di, tile_flag);
    tile_aux[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = vec2(penumbra_world, raw_luma_init);
    barrier();

    if (!in_active) {
        return;
    }

    ivec2 local_id = ivec2(gl_LocalInvocationID.xy);
    vec4 center_raw = tile_raw[local_id.y][local_id.x];
    if (center_raw.a < 0.5) {
        bl_store_history(
            texel, full_size, bank, vec3(0.0), 0.0, 0.0, 0.0, 0.0, vec3(0.0, 1.0, 0.0), false, false
        );
        return;
    }

    // Reproject history BEFORE 3x3 LDS stats so VGPR live ranges do not overlap.
    vec3 hist_rad;
    float hist_fast_luma;
    float hist_sigma_rel;
    float hist_age;
    float hist_penumbra;
    vec3 hist_light_dir;
    bool hist_ent_zone;
    bool has_history = gather_blocklight_history(
        texel,
        full_size,
        full_active,
        1 - bank,
        decode_unit_vector(unpack_unorm_2x8(normal_code)),
        linear_z,
        hist_rad,
        hist_fast_luma,
        hist_sigma_rel,
        hist_age,
        hist_penumbra,
        hist_light_dir,
        hist_ent_zone
    );

    vec3 raw_c = tile_raw[local_id.y][local_id.x].rgb;
    vec2 aux_c = tile_aux[local_id.y][local_id.x];
    float pen_c = aux_c.x;
    float raw_l = aux_c.y;

    vec3 m1_rgb = vec3(0.0);
    vec3 m2_rgb = vec3(0.0);
    float m1_l = 0.0;
    float m2_l = 0.0;
    float pen_sum = 0.0;
    float pen_max = pen_c;
    float n_count = 0.0;
    bool cur_ent_zone = (center_raw.a > 1.5);

    int nb_n = 9 + int(frameCounter < -1);
    for (int ni = 0; ni < nb_n; ++ni) {
        int dx = (ni % 3) - 1;
        int dy = (ni / 3) - 1;
        int px = local_id.x + dx;
        int py = local_id.y + dy;
        if (px < 0 || px > 7 || py < 0 || py > 3) {
            continue;
        }
        vec4 s = tile_raw[py][px];
        if (s.a > 0.5) {
            m1_rgb += s.rgb;
            m2_rgb += s.rgb * s.rgb;
            vec2 a = tile_aux[py][px];
            m1_l += a.y;
            m2_l += a.y * a.y;
            pen_sum += a.x;
            pen_max = max(pen_max, a.x);
            if (s.a > 1.5) {
                cur_ent_zone = true;
            }
            n_count += 1.0;
        }
    }

    float inv_n = rcp(max(n_count, 1.0));
    float bessel = n_count > 1.5 ? n_count * rcp(n_count - 1.0) : 1.0;
    vec3 mean_rgb = m1_rgb * inv_n;
    vec3 sigma_rgb = sqrt(max0(m2_rgb * inv_n - mean_rgb * mean_rgb) * bessel);
    float mean_l = m1_l * inv_n;
    float spatial_var = max0(m2_l * inv_n - sqr(mean_l)) * bessel;
    float spatial_sigma = sqrt(spatial_var);
    float luma_norm = max(mean_l, 0.01);
    float spatial_sigma_rel = min(spatial_sigma * rcp(luma_norm), 2.0);
    float prefilt_penumbra = mix(pen_sum * inv_n, pen_max, 0.30);

    vec3 accum_rad = raw_c;
    float accum_fast_luma = mean_l;
    float accum_sigma_rel = spatial_sigma_rel;
    float accum_penumbra = prefilt_penumbra;
    vec3 accum_dir = dom_light_dir;
    float new_age = 1.0;

    if (has_history) {
        // Dual-regime temporal accumulation:
        // - `ent_active = cur_ent_zone || hist_ent_zone`: responsive SIGMA
        //   dual-history using current `prefilt_penumbra` only -> 0-frame trail
        //   when entities move while converging smoothly when stationary.
        // - Pure static surfaces (`!ent_active`): generous noise floor & 20-24
        //   frame accumulation -> rock-solid static walls & soft static shadows
        //   with zero false resets!
        bool ent_active = cur_ent_zone || hist_ent_zone;
        float penumbra_soft = smoothstep(0.02, 0.14, prefilt_penumbra);
        float slow_l_prev = sigma_luma(hist_rad);

        accum_fast_luma = mix(hist_fast_luma, mean_l, ent_active ? 0.50 : 0.35);

        float scale_ref = max(max(slow_l_prev, accum_fast_luma), max(mean_l, 0.01));
        float fast_diff = max(
            abs(accum_fast_luma - slow_l_prev),
            abs(mean_l - slow_l_prev) * mix(0.95, 0.55, penumbra_soft)
        );
        float rel_floor = ent_active
            ? mix(0.05, 0.09, penumbra_soft)
            : mix(0.08, 0.14, penumbra_soft);
        float sig_mult = ent_active
            ? mix(1.20, 1.55, penumbra_soft)
            : mix(1.65, 2.00, penumbra_soft);
        float noise_floor = max(rel_floor * scale_ref, sig_mult * spatial_sigma);
        float adapt = clamp01((fast_diff - noise_floor) * rcp(max(noise_floor, 0.004)));

        // Instant zero-trail boost when a pixel just exited an entity shadow!
        if (hist_ent_zone && !cur_ent_zone && fast_diff > 0.04 * scale_ref) {
            adapt = max(adapt, 0.90);
        }

        float clamp_w = (ent_active ? mix(1.0, 0.65, penumbra_soft) : mix(0.85, 0.25, penumbra_soft)) * adapt;
        vec3 clamp_min = max0(mean_rgb - 1.25 * sigma_rgb);
        vec3 clamp_max = mean_rgb + 1.25 * sigma_rgb;
        vec3 clamped_hist = mix(
            hist_rad,
            clamp(hist_rad, clamp_min, clamp_max),
            clamp_w
        );

        float reset_age = ent_active
            ? mix(0.0, 1.0, penumbra_soft)
            : mix(1.0, 3.0, penumbra_soft);
        float target_age = mix(hist_age, reset_age, adapt);
        float max_age = mix(bl_denoise_max_age, bl_denoise_soft_max_age, penumbra_soft);
        new_age = min(target_age + 1.0, max_age);
        float alpha = rcp(new_age);

        accum_rad = mix(clamped_hist, raw_c, alpha);
        accum_penumbra = mix(hist_penumbra, prefilt_penumbra, max(alpha, ent_active ? 0.45 : 0.25));

        if (accum_penumbra > 1e-4 && pen_c > 1e-4) {
            vec3 blended_dir = mix(hist_light_dir, dom_light_dir, max(alpha, 0.40));
            float blen = length(blended_dir);
            accum_dir = blen > 1e-4 ? (blended_dir * rcp(blen)) : dom_light_dir;
        } else {
            accum_dir = hist_light_dir;
        }

        if (adapt > 0.85) {
            accum_fast_luma = mean_l;
        }

        float cur_l_norm = max(max(sigma_luma(accum_rad), accum_fast_luma), 0.01);
        float delta_rel = abs(raw_l - sigma_luma(clamped_hist)) * rcp(cur_l_norm);
        float temp_var_rel = mix(
            hist_sigma_rel * hist_sigma_rel,
            min(delta_rel * delta_rel, 2.25),
            max(alpha, 0.25)
        );
        if (new_age < 4.0) {
            temp_var_rel = mix(
                min(spatial_sigma_rel * spatial_sigma_rel, 2.25),
                temp_var_rel,
                new_age * 0.25
            );
        }
        accum_sigma_rel = min(sqrt(max0(temp_var_rel)), 1.8);
    }

    bl_store_history(
        texel,
        full_size,
        bank,
        accum_rad,
        accum_fast_luma,
        accum_sigma_rel,
        new_age,
        accum_penumbra,
        accum_dir,
        true,
        cur_ent_zone
    );
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
