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
shared uint tile_g[4][8];   // packed (linear_z_f16, normal_code_u16) for geometry-aware 3x3 LDS

#if (defined RTGI_RESTIR_GI || defined RTGI_WORLD_CACHE) && GI_DEBUG != GI_DEBUG_EMITTER
#define BLOCKLIGHT_USE_4SLOT_DI
#endif

uvec4 load_spatial_di_u4_off(ivec2 tap, int stride_x, uint bank_off, uint buf_len) {
    uint idx = bank_off + uint(tap.y) * uint(stride_x) + uint(tap.x);
    return idx < buf_len ? di_reservoirs[idx] : uvec4(0u);
}

uvec2 load_spatial_di_zw_off(ivec2 tap, int stride_x, uint bank_off, uint buf_len) {
    uint idx = bank_off + uint(tap.y) * uint(stride_x) + uint(tap.x);
    return idx < buf_len ? di_reservoirs[idx].zw : uvec2(0u);
}

uint load_spatial_di_key_off(ivec2 tap, int stride_x, uint bank_off, uint buf_len) {
    uint idx = bank_off + uint(tap.y) * uint(stride_x) + uint(tap.x);
    return idx < buf_len ? di_reservoirs[idx].x : 0u;
}

uvec4 load_rtgi_guide(ivec2 tap, bool even) {
    return even ? texelFetch(rtgi_guide_even_sampler, tap, 0)
                : texelFetch(rtgi_guide_odd_sampler, tap, 0);
}

vec3 bl_edge_flux(vec3 a, vec3 b) {
    vec3 c = cross(a, b);
    float clen = length(c);
    float d = dot(a, b);
    return (clen > 1e-7) ? (c * (atan(clen, d) * rcp(clen))) : vec3(0.0);
}

// Exact analytical Lambertian rectangle contour integral (Stokes' theorem) for
// true full-cube [0,1]^3 emitters: 100% physically exact from contact corners
// to far field (zero corner micro-shadows, zero cross-shaped face-center lobes!).
// Returns vec4(em_point, geom_factor) by value so no temp vectors survive into DDA.
vec4 bl_full_cube_geom(vec3 origin, vec3 flat_n, ivec3 em_cell, vec3 sides, bool two_sided) {
    float g_sum = 0.0;
    vec3 pt_sum = vec3(0.0);
    vec3 base = vec3(em_cell) - origin;
    float max_d2 = sqr(rt_primary_max_distance);
    for (int a = 0; a < 3; ++a) {
        float sa = sides[a];
        if (sa != 0.0) {
            vec3 fc = vec3(0.5);
            fc[a] = sa > 0.0 ? 1.0 : 0.0;
            vec3 dc = base + fc;
            if (dot(dc, dc) < max_d2) {
                vec3 p00 = base;
                p00[a] += (sa > 0.0 ? 1.0 : 0.0);
                vec3 eu = (a == 0) ? vec3(0.0, 1.0, 0.0) : ((a == 1) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0));
                vec3 ev = (a == 0) ? vec3(0.0, 0.0, 1.0) : ((a == 1) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0));
                vec3 v0 = p00;
                vec3 v1 = p00 + eu;
                vec3 v2 = v1 + ev;
                vec3 v3 = p00 + ev;
                bool visible = true;
                if (!two_sided) {
                    float n0 = dot(flat_n, v0);
                    float n1 = dot(flat_n, v1);
                    float n2 = dot(flat_n, v2);
                    float n3 = dot(flat_n, v3);
                    visible = max(max(n0, n1), max(n2, n3)) > 1e-5;
                    if (visible) {
                        // Exact horizon clip for axis-aligned cube faces against walls/floors.
                        v0 -= min(n0, 0.0) * flat_n;
                        v1 -= min(n1, 0.0) * flat_n;
                        v2 -= min(n2, 0.0) * flat_n;
                        v3 -= min(n3, 0.0) * flat_n;
                    }
                }
                if (visible) {
                    vec3 r0 = v0 * inversesqrt(max(dot(v0, v0), 1e-10));
                    vec3 r1 = v1 * inversesqrt(max(dot(v1, v1), 1e-10));
                    vec3 r2 = v2 * inversesqrt(max(dot(v2, v2), 1e-10));
                    vec3 r3 = v3 * inversesqrt(max(dot(v3, v3), 1e-10));
                    vec3 phi = bl_edge_flux(r0, r1) + bl_edge_flux(r1, r2)
                             + bl_edge_flux(r2, r3) + bl_edge_flux(r3, r0);
                    float flux = -sa * dot(phi, flat_n);
                    float ga = two_sided
                        ? ((flux >= 0.0 ? rtgi_leaf_front_prob * flux : rtgi_leaf_back_prob * -flux) * (0.5 * rcp_pi))
                        : (max0(flux) * (0.5 * rcp_pi));
                    if (ga > 0.0) {
                        g_sum += ga;
                        pt_sum += fc * ga;
                    }
                }
            }
        }
    }
    return g_sum > 0.0 ? vec4(pt_sum * rcp(g_sum), g_sum) : vec4(0.0);
}

// Short-range foliage-only screen-space contact shadow (grass, flowers, crops,
// vines) run AFTER the emitter loop and BEFORE 3x3 LDS + temporal accumulation
// using already-bound depthtex1 + colortex1 (0 extra descriptors, 0 SGPR spills,
// and 100% temporally accumulated + SIGMA-denoised so grass blades never cast
// raw 1-SPP black speckles!).
float blocklight_foliage_contact_shadow(
    vec3 center_view,
    vec3 view_normal,
    vec3 view_light_dir,
    float max_dist,
    ivec2 full_size,
    ivec2 full_active,
    vec2 jitter,
    float dither
) {
    float view_depth = -center_view.z;
    if (view_depth > 22.0 || max_dist <= 0.10) {
        return 1.0;
    }
    vec3 ray_start = center_view + view_normal * (0.015 + 0.002 * view_depth);

    const int steps = 6;
    const float inv_steps = 1.0 / float(steps);
    vec2 half_res_px = vec2(full_size) * (0.5 * taau_render_scale);
    vec2 p_scale = vec2(gbufferProjection[0].x, gbufferProjection[1].y) * half_res_px;
    vec2 p_bias = (vec2(1.0) - vec2(gbufferProjection[2].x, gbufferProjection[2].y)) * half_res_px + jitter;
    float proj_z = gbufferProjection[2].z;
    float proj_w = gbufferProjection[3].z;

    float vis = 1.0;
    int dyn_steps = steps + int(frameCounter < -1);
    for (int i = 0; i < dyn_steps; ++i) {
        float u = (float(i) + dither) * inv_steps;
        float frac = u * u;
        vec3 ray_pos = ray_start + view_light_dir * (frac * max_dist);
        if (ray_pos.z >= -0.05) {
            break;
        }
        float inv_neg_z = rcp(-ray_pos.z);
        vec2 screen_px = ray_pos.xy * p_scale * inv_neg_z + p_bias;
        ivec2 sample_px = ivec2(floor(screen_px));
        if (!rtgi_in_bounds(sample_px, full_active)) {
            break;
        }
        float depth_sample = texelFetch(depthtex1, sample_px, 0).x;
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
            // Never let emissive plants (cave_vines 37, glow_lichen 34, fungi 49,
            // eyeblossom/torchflower 59) self-shadow their own emitted light!
            if (rtgi_is_foliage(tap_mat) && !rtgi_is_emissive_plant(tap_mat)) {
                float dist_fade = 1.0 - smoothstep(0.70, 1.0, frac);
                vec2 edge = min(screen_px, vec2(full_active) - screen_px);
                float edge_fade = smoothstep(0.0, 24.0, min(edge.x, edge.y));
                vis = 1.0 - dist_fade * edge_fade;
                break;
            }
        }
    }
    return vis;
}

BlocklightHistorySample gather_blocklight_history(
    ivec2 texel,
    ivec2 full_size,
    ivec2 full_active,
    int prev_bank,
    vec3 world_normal,
    float cur_linear_z
) {
    BlocklightHistorySample out_h;
    out_h.radiance = vec3(0.0);
    out_h.fast_luma = 0.0;
    out_h.sigma_rel = 0.0;
    out_h.age = 0.0;
    out_h.penumbra_world = 0.0;
    out_h.light_dir = vec3(0.0, 1.0, 0.0);
    out_h.valid = false;
    out_h.ent_zone = false;

    if (world_age_changed) {
        return out_h;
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
        return out_h;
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
                return h;
            }
        }
        // Under TAA, subpixel jitter crosses thin distant stair/grass edges;
        // fall through to 2x2 reprojection instead of resetting age to 1.0!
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
        return out_h;
    }

    vec2 prev_jitter = uintBitsToFloat(frame.zw);
    vec2 prev_pixel = rtgi_raster_position(clip.xy / clip.w, full_size, prev_jitter);
    if (any(lessThan(prev_pixel, vec2(0.0)))
        || any(greaterThanEqual(prev_pixel, vec2(full_active)))) {
        return out_h;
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
        out_h.radiance += w * h.radiance;
        out_h.fast_luma += w * h.fast_luma;
        out_h.sigma_rel += w * h.sigma_rel;
        out_h.age += w * h.age;
        out_h.penumbra_world += w * h.penumbra_world;
        dir_sum += w * h.light_dir;
        out_h.ent_zone = out_h.ent_zone || h.ent_zone;
        w_sum += w;
    }

    if (w_sum <= 1e-5) {
        return out_h;
    }

    float inv_w = rcp(w_sum);
    out_h.radiance *= inv_w;
    out_h.fast_luma *= inv_w;
    out_h.sigma_rel *= inv_w;
    out_h.age *= inv_w;
    out_h.penumbra_world *= inv_w;
    float dlen = length(dir_sum);
    out_h.light_dir = dlen > 1e-4 ? (dir_sum * rcp(dlen)) : vec3(0.0, 1.0, 0.0);
    out_h.valid = true;
    return out_h;
}

void main() {
    int bank = frameCounter & 1;
    uvec4 di_stamp = texelFetch(rtgi_frame_state_sampler, ivec2(3, bank), 0);
    bool run_di = di_stamp.x == uint(frameCounter)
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
#endif

    // Wave32-aligned 4-frame open-floor static voxel DDA skip: when camera is
    // stationary and previous frame is valid, 3 out of 4 Wave32 tiles reuse
    // proven static-clear visibility on converged open surfaces (1px 3x3 guard
    // band around every shadow edge; every tile re-verifies every 4th frame;
    // entity visibility ALWAYS traces every single frame!).
    bool static_skip_wave = false;
    bool fast_turn_or_disocc = true;
    if (!world_age_changed) {
        vec3 disp0 = camera_delta();
        bool cam_static0 = dot(disp0, disp0) < 1e-8
            && max_of(abs(gbufferModelView[0].xyz - gbufferPreviousModelView[0].xyz)) < 1e-5
            && max_of(abs(gbufferModelView[1].xyz - gbufferPreviousModelView[1].xyz)) < 1e-5
            && max_of(abs(gbufferModelView[2].xyz - gbufferPreviousModelView[2].xyz)) < 1e-5;
        if (cam_static0) {
            int pb = 1 - bank;
            uvec4 pf = texelFetch(rtgi_frame_state_sampler, ivec2(0, pb), 0);
            uvec4 pdi = texelFetch(rtgi_frame_state_sampler, ivec2(3, pb), 0);
            uvec4 pfl = texelFetch(rtgi_frame_state_sampler, ivec2(1, pb), 0);
            bool prev_ok0 = pf.y == rtgi_frame_tag
                && rtgi_previous_frame(pf.x, uint(frameCounter))
                && pdi.x == pf.x && pdi.y == rtgi_frame_tag
                && pfl == uvec4(full_size, full_active);
            fast_turn_or_disocc = !prev_ok0;
            uint wg_phase = (gl_WorkGroupID.x & 1u) | ((gl_WorkGroupID.y & 1u) << 1u);
            static_skip_wave = prev_ok0 && (wg_phase != (uint(frameCounter) & 3u));
        }
    }

    f16vec3 raw_di = f16vec3(0.0);
    float penumbra_world = 0.0;
    float linear_z = 0.0;
    f16vec3 flat_n16 = f16vec3(0.0, 1.0, 0.0);
    uint dom_dir_p = packUnorm2x16(encode_unit_vector(vec3(0.0, 1.0, 0.0)));
    bool is_world_px = false;
    bool any_ent_hit = false;
    bool fol_hint = false;
    bool my_static_clear = false;
    uint fol_params_p = 0u; // packed fp16 (max_dist, dom_share) when fol_hint is active

    if (in_active) {
        RtgiOpaqueDepth surface = rtgi_opaque_depth(texel);
        is_world_px = (surface.kind == rtgi_world);
#if defined WORLD_NETHER || !defined SHADOW_PCF
        if (!is_world_px) {
            shadow_store_guide_only(texel, full_size, bank, 0.0, 0.0);
        }
#endif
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
            float normal_code = gbuf0.z;
            vec3 flat_normal = decode_unit_vector(unpack_unorm_2x8(normal_code));
            flat_n16 = f16vec3(flat_normal);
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
                uint spatial_bank_off = uint(spatial_bank) * uint(target_res.x) * uint(target_res.y);
                uint di_buf_len = uint(di_reservoirs.length());

                uint r0x = rtgi_in_bounds(base + ivec2(0, 0), grid.gi_active)
                    ? load_spatial_di_key_off(base + ivec2(0, 0), target_res.x, spatial_bank_off, di_buf_len) : 0u;
                uint r1x = rtgi_in_bounds(base + ivec2(1, 0), grid.gi_active)
                    ? load_spatial_di_key_off(base + ivec2(1, 0), target_res.x, spatial_bank_off, di_buf_len) : 0u;
                uint r2x = rtgi_in_bounds(base + ivec2(0, 1), grid.gi_active)
                    ? load_spatial_di_key_off(base + ivec2(0, 1), target_res.x, spatial_bank_off, di_buf_len) : 0u;
                uint r3x = rtgi_in_bounds(base + ivec2(1, 1), grid.gi_active)
                    ? load_spatial_di_key_off(base + ivec2(1, 1), target_res.x, spatial_bank_off, di_buf_len) : 0u;

                if ((((r0x | r1x | r2x | r3x) >> 31u) != 0u) || fast_turn_or_disocc) {
                    vec3 view_normal = mat3(gbufferModelView) * flat_normal;
                    float footprint = rtgi_view_footprint(-position_view.z, grid.gi_active, gbufferProjection);
                    float grazing = max(abs(dot(view_normal, normalize(position_view))), 0.02);
                    float max_chord = min(2.5, 0.08 + 2.5 * footprint / grazing);
                    bool even = (bank == 0);

                    vec2 inv_proj = vec2(rcp(gbufferProjection[0].x), rcp(gbufferProjection[1].y));
                    vec2 ndc_scale = 2.0 * rcp(vec2(grid.full_size) * taau_render_scale);
                    vec2 ndc_base = (vec2(0.5) - jitter) * ndc_scale - 1.0
                        + vec2(gbufferProjection[2].x, gbufferProjection[2].y);

                    uvec4 cells = uvec4(0u);
                    int cell_cnt = 0;
                    bool any_em_changed = false;
                    bool has_many_emitters = false;
#ifdef BLOCKLIGHT_USE_4SLOT_DI
                    float many_y_sum = 0.0;
                    float many_y_w = 0.0;
                    // On camera turns / disocclusion (0 extra reads when stationary!),
                    // extend the coplanar 2x2 discovery by 4 half-workgroup bridge
                    // taps (+/-4 X, +/-2 Y in half-res) so every pixel unions all 5
                    // neighboring 8x4 LDS pools (~1,000 samples) with zero 16x8 edges.
                    int bi_n = (fast_turn_or_disocc ? 8 : 4) + int(frameCounter < -1);
#else
                    uint bi_valid_mask = 0u;
                    int bi_n = 4 + int(frameCounter < -1);
#endif

                    for (int k = 0; k < bi_n; ++k) {
                        ivec2 off;
                        uint rk;
                        if (k < 4) {
                            off = ivec2(k & 1, k >> 1);
                            rk = (k == 0) ? r0x : ((k == 1) ? r1x : ((k == 2) ? r2x : r3x));
                        } else {
                            off = (k == 4) ? ivec2(-4, 0)
                                : ((k == 5) ? ivec2(5, 0) : ((k == 6) ? ivec2(0, -2) : ivec2(0, 3)));
                            ivec2 btap = base + off;
                            rk = rtgi_in_bounds(btap, grid.gi_active)
                                ? load_spatial_di_key_off(btap, target_res.x, spatial_bank_off, di_buf_len)
                                : 0u;
                        }
                        if ((rk >> 31u) == 0u) {
                            continue;
                        }
                        ivec2 tap = base + off;
                        if (!rtgi_in_bounds(tap, grid.gi_active)) {
                            continue;
                        }
                        float bw = (k < 4) ? rtgi_bilinear_weight(off, frac) : 0.0;
#ifndef BLOCKLIGHT_USE_4SLOT_DI
                        if (bw <= 0.0) {
                            continue;
                        }
#endif
                        uvec4 g = load_rtgi_guide(tap, even);
                        if (k < 4 && (g.w & rtgi_guide_emitter_changed) != 0u) {
                            any_em_changed = true;
                        }
                        float tap_d = uintBitsToFloat(g.y);
                        if (!rtgi_guide_matches(g, material_mask) || !(tap_d > 0.0)) {
                            continue;
                        }
                        vec3 tap_wn = rtgi_guide_normal(g);
                        if (!two_sided && dot(flat_normal, tap_wn) < 0.9) {
                            continue;
                        }
                        vec2 tap_px = vec2(g.x & 65535u, g.x >> 16u);
                        vec3 tap_view = vec3((tap_px * ndc_scale + ndc_base) * inv_proj, -1.0) * tap_d;
                        vec3 tap_n = mat3(gbufferModelView) * tap_wn;
                        float tap_chord = (k < 4)
                            ? max_chord
                            : min(6.0, 0.25 + 7.5 * footprint / grazing);
                        float gw = two_sided
                            ? rtgi_foliage_weight(tap_view - position_view, view_normal, tap_n, material_mask, 0.75)
                            : rtgi_geometry_weight(tap_view - position_view, view_normal, tap_n, footprint, tap_chord);
#ifdef BLOCKLIGHT_USE_4SLOT_DI
                        // Never skip (odd, odd) pixels where frac == (0, 0) and
                        // bw == 0 for 3 of 4 corners: unite ALL coplanar 2x2 taps
                        // so every pixel parity sees identical emitter coverage!
                        if (gw <= 0.25 && (bw * gw) <= 1e-4) {
                            continue;
                        }
                        // Unpack 4-slot coplanar emitter list + smooth avg_restir_y
                        // built by deferred1_d across rotated half-res neighbors!
                        uvec4 t_keys;
                        bool t_many;
                        float t_ay;
                        bl_unpack_4slot_di(
                            load_spatial_di_u4_off(tap, target_res.x, spatial_bank_off, di_buf_len),
                            t_keys, t_many, t_ay
                        );
                        if (k < 4) {
                            if (t_many) {
                                has_many_emitters = true;
                            }
                            if (t_ay > 0.0) {
                                // Use true bilinear weighting for continuous avg_restir_y
                                // interpolation (0.001 fallback preserves corner coverage
                                // without introducing 2px half-res stairsteps).
                                float wy = max(bw, 0.001) * gw;
                                many_y_sum += wy * t_ay;
                                many_y_w += wy;
                            }
                        }
                        for (int j = 0; j < 4; ++j) {
                            uint ck = (j == 0) ? t_keys.x : ((j == 1) ? t_keys.y : ((j == 2) ? t_keys.z : t_keys.w));
                            if ((ck >> 31u) == 0u) {
                                break;
                            }
                            if (ck != cells.x && ck != cells.y && ck != cells.z && ck != cells.w) {
                                if (cell_cnt == 0) { cells.x = ck; cell_cnt = 1; }
                                else if (cell_cnt == 1) { cells.y = ck; cell_cnt = 2; }
                                else if (cell_cnt == 2) { cells.z = ck; cell_cnt = 3; }
                                else if (cell_cnt == 3) { cells.w = ck; cell_cnt = 4; }
                                else {
                                    has_many_emitters = true;
                                    // deferred1_d sorts brightest-first: protect
                                    // neighbor top-2 dominant emitters over weak slot 3.
                                    if (j <= 1) { cells.w = ck; }
                                }
                            }
                        }
#else
                        float w = bw * gw;
                        if (w <= 1e-4) {
                            continue;
                        }
                        bi_valid_mask |= (1u << uint(k));
                        uint ck = (rk & 0x0FFFFFFFu) | (1u << 31u);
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
                                has_many_emitters = true;
                            }
                        }
#endif
                    }

#ifndef BLOCKLIGHT_USE_4SLOT_DI
                    // Probe 4 cardinal half-res neighbors to catch weak 2nd-4th
                    // emitters AND detect 5+ emitter clusters (lava lakes / walls).
                    if (cell_cnt > 0) {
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
                            uint rk = load_spatial_di_key_off(tap, target_res.x, spatial_bank_off, di_buf_len);
                            if ((rk >> 31u) == 0u) {
                                continue;
                            }
                            uint ck = (rk & 0x0FFFFFFFu) | (1u << 31u);
                            if (ck == cells.x || ck == cells.y || ck == cells.z || ck == cells.w) {
                                continue;
                            }
                            uvec4 g = load_rtgi_guide(tap, even);
                            float tap_d = uintBitsToFloat(g.y);
                            if (!rtgi_guide_matches(g, material_mask) || !(tap_d > 0.0)) {
                                continue;
                            }
                            vec3 tap_wn = rtgi_guide_normal(g);
                            if (!two_sided && dot(flat_normal, tap_wn) < 0.9) {
                                continue;
                            }
                            vec2 tap_px = vec2(g.x & 65535u, g.x >> 16u);
                            vec3 tap_view = vec3((tap_px * ndc_scale + ndc_base) * inv_proj, -1.0) * tap_d;
                            vec3 tap_n = mat3(gbufferModelView) * tap_wn;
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
                    } else
#endif
                    if (cell_cnt == 0) {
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
                            uint rk = load_spatial_di_key_off(tap, target_res.x, spatial_bank_off, di_buf_len);
                            if ((rk >> 31u) == 0u) {
                                continue;
                            }
                            uvec4 g = load_rtgi_guide(tap, even);
                            float tap_d = uintBitsToFloat(g.y);
                            if (!rtgi_guide_matches(g, material_mask) || !(tap_d > 0.0)) {
                                continue;
                            }
                            vec3 tap_wn = rtgi_guide_normal(g);
                            if (!two_sided && dot(flat_normal, tap_wn) < 0.9) {
                                continue;
                            }
                            vec2 tap_px = vec2(g.x & 65535u, g.x >> 16u);
                            vec3 tap_view = vec3((tap_px * ndc_scale + ndc_base) * inv_proj, -1.0) * tap_d;
                            vec3 tap_n = mat3(gbufferModelView) * tap_wn;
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
#ifdef BLOCKLIGHT_USE_4SLOT_DI
                                uvec4 f_keys;
                                bool f_many;
                                float f_ay;
                                bl_unpack_4slot_di(
                                    load_spatial_di_u4_off(tap, target_res.x, spatial_bank_off, di_buf_len),
                                    f_keys, f_many, f_ay
                                );
                                cells = f_keys;
                                cell_cnt = int((f_keys.x >> 31u) + (f_keys.y >> 31u) + (f_keys.z >> 31u) + (f_keys.w >> 31u));
                                has_many_emitters = f_many;
                                many_y_sum = f_ay;
                                many_y_w = (f_ay > 0.0) ? 1.0 : 0.0;
#else
                                cells.x = (rk & 0x0FFFFFFFu) | (1u << 31u);
                                cell_cnt = 1;
#endif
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

                        // 5+ emitter cluster energy oracle: smooth multi-tap average
                        // from deferred1_d when 4-slot DI is active.
                        float avg_restir_y = 0.0;
#ifdef BLOCKLIGHT_USE_4SLOT_DI
                        if (has_many_emitters && many_y_w > 1e-4) {
                            avg_restir_y = many_y_sum * rcp(many_y_w);
                        }
#else
                        if (has_many_emitters && bi_valid_mask != 0u) {
                            float mw = 0.0;
                            float msum = 0.0;
                            for (int k = 0; k < 4; ++k) {
                                if ((bi_valid_mask & (1u << uint(k))) == 0u) {
                                    continue;
                                }
                                ivec2 off = ivec2(k & 1, k >> 1);
                                float bw = rtgi_bilinear_weight(off, frac);
                                uvec2 zw = load_spatial_di_zw_off(base + off, target_res.x, spatial_bank_off, di_buf_len);
                                float rl = uintBitsToFloat(zw.x) * uintBitsToFloat(zw.y);
                                if (rtgi_finite(vec4(rl, 0.0, 0.0, 0.0)) && rl > 0.0) {
                                    msum += bw * rl;
                                    mw += bw;
                                }
                            }
                            avg_restir_y = (mw > 1e-4) ? (msum * rcp(mw)) : 0.0;
                        }
#endif
                        uint stbn_p = packUnorm4x8(vec4(sample_stbn(texel, frameCounter).rgb, 0.0));
                        f16 many_restir_y = f16(has_many_emitters ? min(avg_restir_y, 65000.0) : 0.0);
                        bool skip_static_dda = false;
                        if (static_skip_wave && !any_em_changed) {
                            uint prev_st = bl_load_history_stats(texel, full_size, 1 - bank);
                            // Bits 24 (valid) + 27 (all_static_clear) == 9u, age >= 8.0 (32 * 0.25),
                            // AND zero accumulated penumbra (never skip inside soft shadows!).
                            skip_static_dda = ((prev_st & (9u << 24u)) == (9u << 24u))
                                && (((prev_st >> 8u) & 255u) >= 32u)
                                && (((prev_st >> 16u) & 255u) == 0u);
                        }
                        my_static_clear = !any_em_changed;
                        vec4 origin_air = rtgi_receiver_origin_air(voxel_sampler, voxel_pos, flat_normal, material_mask);
                        vec3 origin = origin_air.xyz;
                        bool start_is_air = origin_air.w > 0.5;
                        // Pack scalar loop accumulators into f16vec4 (2 VGPRs instead of 4):
                        //   x: accum_pen_w, y: accum_pen_luma_w, z: exact_unocc_y, w: fol_lit_y
                        f16vec4 acc_s = f16vec4(0.0);
                        f16vec3 accum_dir_w = f16vec3(0.0);
                        uint fol_dir_p = 0u;
                        f16 min_em_y = f16(65000.0);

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
                            uint em_payload = 0u;
#ifdef HAS_SUBGROUP
                            bool wave_same_ck = subgroupAllEqual(ck);
                            if (!wave_same_ck || subgroupElect()) {
                                em_payload = texelFetch(voxel_sampler, em_cell, 0).r;
                            }
                            if (wave_same_ck) {
                                em_payload = subgroupBroadcastFirst(em_payload);
                            }
#else
                            em_payload = texelFetch(voxel_sampler, em_cell, 0).r;
#endif
                            if (!emitter_index_member(em_payload)) {
                                continue;
                            }
                            uint block_id = voxel_block_id(em_payload);
                            EmitterBox em_box = voxel_emitter_box_from_payload(em_payload);
                            bool full_em = !voxel_non_full_emitter(block_id) && emitter_box_is_full_cube(em_box);

                            vec4 gp = vec4(0.0);
                            if (!full_em) {
                                // Smooth rotationally-invariant ellipsoidal area model shared
                                // identically with deferred1_c (rtgi_restir.glsl): eliminates
                                // 6-plane box-edge trenches AND L1/L2 cluster_scale inflation.
                                gp = bl_non_full_geom(origin, vec3(flat_n16), em_cell, em_box, two_sided);
                            } else {
                                vec3 sides = emitter_facing_sides(em_box, origin - vec3(em_cell));
#ifdef HAS_SUBGROUP
                                uint oct_bits = (sides.x > 0.0 ? 1u : (sides.x < 0.0 ? 2u : 0u))
                                    | ((sides.y > 0.0 ? 1u : (sides.y < 0.0 ? 2u : 0u)) << 2u)
                                    | ((sides.z > 0.0 ? 1u : (sides.z < 0.0 ? 2u : 0u)) << 4u);
                                bool wave_same_em = wave_same_ck && subgroupAllEqual(oct_bits);
                                if (!wave_same_em || subgroupElect()) {
                                    sides = emitter_exposed_sides_from_facing(voxel_sampler, em_cell, block_id, em_box, sides);
                                }
                                if (wave_same_em) {
                                    sides = subgroupBroadcastFirst(sides);
                                }
#else
                                sides = emitter_exposed_sides_from_facing(voxel_sampler, em_cell, block_id, em_box, sides);
#endif
                                gp = bl_full_cube_geom(origin, vec3(flat_n16), em_cell, sides, two_sided);
                            }
                            if (gp.w <= 0.0) {
                                continue;
                            }
                            vec3 em_point = gp.xyz;
                            vec3 delta_c = (vec3(em_cell) + em_point) - origin;
                            float dist_sq = dot(delta_c, delta_c);
                            if (!(dist_sq > 1e-6) || dist_sq >= sqr(rt_primary_max_distance)) {
                                continue;
                            }
                            vec3 dir_c = delta_c * inversesqrt(dist_sq);
                            float cos_x = rtgi_receiver_cos(vec3(flat_n16), dir_c, two_sided);
                            vec3 emission = get_voxel_emission(block_id, em_box);
                            f16vec3 em_rad16 = f16vec3(min(max0(emission * gp.w), vec3(65000.0)));
                            float em_y = sigma_luma(vec3(em_rad16));
                            if (em_y <= 1e-5) {
                                continue;
                            }
                            f16 em_y16 = f16(min(em_y, 65000.0));
                            acc_s.z += em_y16;
                            min_em_y = min(min_em_y, em_y16);

                            vec3 ext = max(em_box.hi - em_box.lo, vec3(0.04));
                            f16vec4 ray_meta = f16vec4(
                                em_y,
                                clamp(0.38 * length(ext), 0.05, 0.55),
                                0.018 + 0.018 * (1.0 - clamp01(cos_x)),
                                0.0
                            );

                            vec2 stbn_gb = unpackUnorm4x8(stbn_p).gb;
                            vec2 jit_uv = (s == 0)
                                ? stbn_gb
                                : fract(stbn_gb + vec2(0.75487766, 0.56984029) * float(s));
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
                            if (!(ray_dist_sq > 1e-6) || (!two_sided && dot(vec3(flat_n16), delta_ray) <= 0.0)) {
                                delta_ray = delta_c;
                                ray_dist_sq = dist_sq;
                            }
                            float ray_dist = sqrt(ray_dist_sq);
                            ray_meta.w = f16(ray_dist);
                            vec3 ray_dir = delta_ray * rcp(ray_dist);

                            // Unified single-ray visibility:
                            //   1) Static voxel DDA (skipped 3/4 frames on proven open floors!)
                            //   2) Entity + animated block-entity triangles (ALWAYS every frame!)
                            //   3) Short-range foliage-only contact shadow (folded into deferred3_i)
                            float vox_end = min(max(ray_dist - 0.03, 0.01), rt_primary_max_distance);
#if defined BLOCK_ENTITY_SHADOWS && defined BLOCKLIGHT_ENTITY_SHADOWS
                            vec4 vvis = skip_static_dda ? vec4(1.0, 1.0, 1.0, -1.0) : trace_blocklight_voxel_vis(
                                voxel_sampler, origin, ray_dir, vox_end, em_cell, true, start_is_air
                            );
#else
                            vec4 vvis = skip_static_dda ? vec4(1.0, 1.0, 1.0, -1.0) : trace_blocklight_voxel_vis(
                                voxel_sampler, origin, ray_dir, vox_end, em_cell, false, start_is_air
                            );
#endif
                            if (!skip_static_dda && (vvis.w >= 0.0 || any(lessThan(vvis.rgb, vec3(0.999))))) {
                                my_static_clear = false;
                            }
                            f16vec3 vis_trans = f16vec3(vvis.rgb);
                            float blocker_dist = vvis.w;
                            bool hit_ent = false;

#ifdef BLOCKLIGHT_ENTITY_SHADOWS
                            if (has_entities && float(ray_meta.x) > 0.005 && max_of(vec3(vis_trans)) > 1e-4) {
                                vec3 ent_origin = origin + vec3(flat_n16) * float(ray_meta.z);
                                vec4 ent = entity_trace_visibility(
                                    ent_origin, ray_dir, 0.02, max(float(ray_meta.w) - 0.03, 0.02), frameCounter
                                );
                                if (ent.w >= 0.0) {
                                    vis_trans *= f16vec3(ent.rgb);
                                    blocker_dist = ent.w;
                                    hit_ent = true;
                                }
                            }
#endif

                            vec3 contrib = vec3(em_rad16) * vec3(vis_trans);
                            raw_di += f16vec3(min(contrib, vec3(65000.0)));

                            float em_yf = float(ray_meta.x);
                            float rdist_f = float(ray_meta.w);
                            float vis_y = sigma_luma(vec3(vis_trans));
                            float lit_y = em_yf * vis_y;
                            if (!two_sided && lit_y > float(acc_s.w) && lit_y > 0.012 && rdist_f < 8.0) {
                                fol_dir_p = packUnorm2x16(encode_unit_vector(ray_dir));
                                acc_s.w = f16(min(lit_y, 65000.0));
                                // Reuse penumbra_world during the loop to track dominant
                                // emitter distance (zero extra VGPRs; overwritten below).
                                penumbra_world = rdist_f;
                            }

                            float blocked_w = em_yf * clamp01(1.0 - vis_y);
                            if (blocked_w > 1e-5 && blocker_dist >= 0.0 && blocker_dist < rdist_f) {
                                if (hit_ent) {
                                    any_ent_hit = true;
                                }
                                float phys_pen = float(ray_meta.y) * blocker_dist
                                    * rcp(max(rdist_f - blocker_dist, 0.05))
                                    * SHADOW_PENUMBRA_SCALE;
                                float contact_pen = hit_ent
                                    ? (0.085 * (1.0 - smoothstep(0.0, 0.28, blocker_dist)))
                                    : 0.0;
                                float pen = clamp(max(phys_pen, contact_pen), 0.0, 2.4);
                                acc_s.x += f16(min(pen * blocked_w, 65000.0));
                                accum_dir_w += f16vec3(ray_dir * blocked_w);
                                acc_s.y += f16(min(blocked_w, 65000.0));
                            }
                        }

                        // For 5+ emitter clusters (lava lakes / glowstone walls),
                        // scale total direct energy cleanly to match the smooth
                        // converged ReSTIR DI luminance (exact 1.0 for 1-4 lights
                        // and foliage!). Smooth quadratic cap by top-4 evenness
                        // eliminates both ReSTIR starburst outliers (low evenness)
                        // and threshold-cliff rings / 16x8 flicker on 5-light rooms.
                        vec3 raw_di_f = vec3(raw_di);
                        if (!two_sided && cell_cnt >= 4 && float(many_restir_y) > 0.0
                            && float(acc_s.z) > 1e-4 && float(min_em_y) < 60000.0) {
                            float top4_even = clamp01(4.0 * float(min_em_y) * rcp(float(acc_s.z)));
                            float max_cscale = 1.0 + 7.0 * (top4_even * top4_even);
                            float cluster_scale = clamp(float(many_restir_y) * rcp(float(acc_s.z)), 1.0, max_cscale);
                            raw_di_f *= cluster_scale;
                        }

                        // Only assign a shadow penumbra ellipse when blocked light is
                        // a meaningful share (>= 5%) of total direct emitter energy;
                        // avoids a tiny wall-blocked distant lamp giving a brightly lit
                        // floor a 35px blur ellipse or suppressing nearby foliage SSCS.
                        float dom_fol_dist = penumbra_world;
                        penumbra_world = 0.0;
                        if (float(acc_s.y) > max(1e-5, 0.05 * float(acc_s.z))) {
                            float inv_al = rcp(float(acc_s.y));
                            penumbra_world = float(acc_s.x) * inv_al;
                            vec3 adir = vec3(accum_dir_w);
                            float dlen = length(adir);
                            if (dlen > 1e-5) {
                                dom_dir_p = packUnorm2x16(encode_unit_vector(adir * rcp(dlen)));
                            }
                        } else if (float(acc_s.w) > 0.012 && linear_z < 22.0 && dom_fol_dist > 0.35) {
                            dom_dir_p = fol_dir_p;
                            float fol_max_d = min(1.8, dom_fol_dist - 0.25);
                            float fol_share = clamp01(float(acc_s.w) * rcp(max(float(acc_s.z), 1e-4)));
                            fol_params_p = packHalf2x16(vec2(fol_max_d, fol_share));
                            fol_hint = true;
                        }

                        float rad_y = sigma_luma(raw_di_f);
                        if (RTGI_MAX_RADIANCE > 0.0 && rad_y > RTGI_MAX_RADIANCE) {
                            raw_di_f *= RTGI_MAX_RADIANCE * rcp(max(rad_y, eps));
                        }
                        raw_di = f16vec3(min(max0(raw_di_f), vec3(65000.0)));
                    }
                }
            }
        }
    }

    // Apply short-range foliage-only contact shadows AFTER the emitter loop
    // (disjoint VGPR live range!) and BEFORE 3x3 LDS + 20-frame temporal
    // accumulation + 2-pass SIGMA denoising -> zero 1-SPP black speckles!
    if (fol_hint) {
        vec2 fol_jitter = rtgi_raster_jitter(taa_offset, full_size);
        vec2 fol_ndc = rtgi_raster_ndc(vec2(texel) + 0.5, full_size, fol_jitter);
        vec2 fol_inv_p = vec2(rcp(gbufferProjection[0].x), rcp(gbufferProjection[1].y));
        vec3 fol_view = vec3(
            (fol_ndc.x + gbufferProjection[2].x) * fol_inv_p.x,
            (fol_ndc.y + gbufferProjection[2].y) * fol_inv_p.y,
            -1.0
        ) * linear_z;
        mat3 mv3 = mat3(gbufferModelView);
        vec3 fol_vn = mv3 * vec3(flat_n16);
        vec3 fol_vl = mv3 * decode_unit_vector(unpackUnorm2x16(dom_dir_p));
        vec2 fol_params = unpackHalf2x16(fol_params_p);
        float fol_vis = blocklight_foliage_contact_shadow(
            fol_view, fol_vn, fol_vl, fol_params.x, full_size, full_active, fol_jitter,
            sample_stbn(texel, frameCounter).r
        );
        if (fol_vis < 0.999) {
            raw_di *= f16(mix(1.0, fol_vis, fol_params.y));
            penumbra_world = max(penumbra_world, 0.09);
            my_static_clear = false;
        }
        fol_hint = false;
    }

    vec3 raw_di_out = vec3(raw_di);
    float raw_luma_init = sigma_luma(raw_di_out);
    // Tile flag encoding: 0=invalid, 1=!clear+!ent, 2=clear+!ent, 3=!clear+ent, 4=clear+ent.
    float tile_flag = is_world_px
        ? (1.0 + (my_static_clear ? 1.0 : 0.0) + (any_ent_hit ? 2.0 : 0.0))
        : 0.0;
    tile_raw[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = vec4(raw_di_out, tile_flag);
    tile_aux[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = vec2(penumbra_world, raw_luma_init);
    tile_g[gl_LocalInvocationID.y][gl_LocalInvocationID.x] = is_world_px
        ? sigma_pack_guide(linear_z, pack_unorm_2x8(encode_unit_vector(vec3(flat_n16))))
        : 0u;
    barrier();

    if (!in_active) {
        return;
    }

    ivec2 local_id = ivec2(gl_LocalInvocationID.xy);
    vec4 center_raw = tile_raw[local_id.y][local_id.x];
    if (center_raw.a < 0.5) {
        bl_store_history(
            texel, full_size, bank, vec3(0.0), 0.0, 0.0, 0.0, 0.0, vec3(0.0, 1.0, 0.0),
            false, false, false, false
        );
        return;
    }

    // Reproject history BEFORE 3x3 LDS stats so VGPR live ranges do not overlap.
    BlocklightHistorySample hist = gather_blocklight_history(
        texel,
        full_size,
        full_active,
        1 - bank,
        vec3(flat_n16),
        linear_z
    );
    bool has_history = hist.valid;
    vec3 hist_rad = hist.radiance;
    float hist_fast_luma = hist.fast_luma;
    float hist_sigma_rel = hist.sigma_rel;
    float hist_age = hist.age;
    float hist_penumbra = hist.penumbra_world;
    vec3 hist_light_dir = hist.light_dir;
    bool hist_ent_zone = hist.ent_zone;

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
    bool cur_ent_zone = (center_raw.a > 2.5);
    bool nb_all_static_clear = my_static_clear;

    int y0 = max(local_id.y - 1, 0);
    int y1 = min(local_id.y + 1, 3);
    int x0 = max(local_id.x - 1, 0);
    int x1 = min(local_id.x + 1, 7);
    float lds_z_tol = max(0.12, 0.08 * linear_z);
    for (int py = y0; py <= y1; ++py) {
        for (int px = x0; px <= x1; ++px) {
            vec4 s = tile_raw[py][px];
            if (s.a > 0.5) {
                if (px != local_id.x || py != local_id.y) {
                    float nb_z, nb_nc;
                    sigma_unpack_guide(tile_g[py][px], nb_z, nb_nc);
                    if (abs(nb_z - linear_z) > lds_z_tol
                        || dot(vec3(flat_n16), decode_unit_vector(unpack_unorm_2x8(nb_nc))) < 0.85) {
                        continue;
                    }
                }
                m1_rgb += s.rgb;
                m2_rgb += s.rgb * s.rgb;
                vec2 a = tile_aux[py][px];
                m1_l += a.y;
                m2_l += a.y * a.y;
                pen_sum += a.x;
                pen_max = max(pen_max, a.x);
                if (s.a > 2.5) {
                    cur_ent_zone = true;
                }
                if ((int(s.a + 0.25) & 1) != 0) {
                    nb_all_static_clear = false;
                }
                n_count += 1.0;
            }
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
    vec3 dom_light_dir = decode_unit_vector(unpackUnorm2x16(dom_dir_p));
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
        float penumbra_soft = ent_active
            ? smoothstep(0.02, 0.14, prefilt_penumbra)
            : smoothstep(0.01, 0.06, max(prefilt_penumbra, hist_penumbra));
        float slow_l_prev = sigma_luma(hist_rad);

        accum_fast_luma = mix(
            hist_fast_luma,
            mean_l,
            ent_active ? 0.50 : mix(0.35, 0.18, penumbra_soft)
        );

        float scale_ref = max(max(slow_l_prev, accum_fast_luma), max(mean_l, 0.01));
        float fast_diff = max(
            abs(accum_fast_luma - slow_l_prev),
            abs(mean_l - slow_l_prev) * (ent_active ? mix(0.95, 0.55, penumbra_soft) : mix(0.95, 0.12, penumbra_soft))
        );
        float rel_floor = ent_active
            ? mix(0.05, 0.09, penumbra_soft)
            : mix(0.08, 0.16, penumbra_soft);
        float sig_mult = ent_active
            ? mix(1.20, 1.55, penumbra_soft)
            : mix(1.65, 2.20, penumbra_soft);
        // In deep static soft penumbras (e.g. 5-25% visibility), all 9 taps of
        // the 3x3 LDS window frequently miss the light together (spatial_sigma=0);
        // guard against false resets using measured hist_sigma_rel (0 in solid
        // shadows, ~1 in noisy penumbras) while keeping entity zones responsive.
        float static_mc_floor = (!ent_active)
            ? (penumbra_soft * min(0.85, 0.75 * hist_sigma_rel) * max(max(slow_l_prev, accum_fast_luma), 0.008))
            : 0.0;
        float noise_floor = max(
            max(rel_floor * scale_ref, sig_mult * spatial_sigma),
            static_mc_floor
        );
        float adapt = clamp01((fast_diff - noise_floor) * rcp(max(noise_floor, 0.004)));

        // Instant zero-trail boost when a pixel just exited an entity shadow!
        if (hist_ent_zone && !cur_ent_zone && fast_diff > 0.04 * scale_ref) {
            adapt = max(adapt, 0.90);
        }

        float clamp_w = (ent_active ? mix(1.0, 0.65, penumbra_soft) : mix(0.85, 0.0, penumbra_soft)) * adapt;
        vec3 clamp_min = max0(mean_rgb - 1.25 * sigma_rgb);
        vec3 clamp_max = mean_rgb + 1.25 * sigma_rgb;
        vec3 clamped_hist = mix(
            hist_rad,
            clamp(hist_rad, clamp_min, clamp_max),
            clamp_w
        );

        float reset_age = ent_active
            ? mix(0.0, 1.0, penumbra_soft)
            : mix(1.0, 4.0, penumbra_soft);
        float target_age = mix(hist_age, reset_age, adapt);
        float soft_cap = ent_active ? bl_denoise_ent_soft_max_age : bl_denoise_soft_max_age;
        float max_age = mix(bl_denoise_max_age, soft_cap, penumbra_soft);
        new_age = min(target_age + 1.0, max_age);
        float alpha = rcp(new_age);

        accum_rad = mix(clamped_hist, raw_c, alpha);
        accum_penumbra = mix(hist_penumbra, prefilt_penumbra, max(alpha, ent_active ? 0.45 : 0.25));

        if (accum_penumbra > 1e-4 && pen_c > 1e-4) {
            vec3 blended_dir = mix(hist_light_dir, dom_light_dir, max(alpha, 0.40));
            float blen = length(blended_dir);
            accum_dir = blen > 1e-4 ? (blended_dir * rcp(blen)) : dom_light_dir;
        } else if (fol_hint) {
            accum_dir = dom_light_dir;
        } else {
            accum_dir = hist_light_dir;
        }

        if (adapt > 0.85) {
            accum_fast_luma = mean_l;
        }

        float cur_l_norm = max(max(sigma_luma(accum_rad), accum_fast_luma), 0.002);
        float delta_rel = abs(raw_l - sigma_luma(clamped_hist)) * rcp(cur_l_norm);
        float var_alpha = max(alpha, ent_active ? 0.25 : mix(0.25, 0.06, penumbra_soft));
        float temp_var_rel = mix(
            hist_sigma_rel * hist_sigma_rel,
            min(delta_rel * delta_rel, 2.25),
            var_alpha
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
        cur_ent_zone,
        fol_hint,
        nb_all_static_clear
    );
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
