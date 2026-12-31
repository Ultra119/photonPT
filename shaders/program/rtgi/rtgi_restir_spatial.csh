// Spatial ReSTIR DI & ReSTIR GI reuse (unbiased canonical Pairwise MIS)
// combined into rtgi_raw_img before temporal accumulation.

#include "/include/global.glsl"

#if defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#define RTGI_USE_RESTIR_DI
#endif

// Split-pass macros allow deferred1_d (DI-only) and deferred1_e (GI + WorldCache)
// to compile as separate low-VGPR kernels with zero cross-stage register bloat.
#if defined RTGI_SPATIAL_STAGE_DI
#if !defined RTGI_RESTIR_GI && !defined RTGI_WORLD_CACHE
#define RTGI_SPATIAL_DO_DI
#define RTGI_SPATIAL_FINALIZE
#elif GI_DEBUG == GI_DEBUG_EMITTER
#define RTGI_SPATIAL_DO_DI
#elif defined RTGI_USE_RESTIR_DI
// Decoupled full-res Channel 3 (deferred3_h) traces exact full-res visibility
// itself, so deferred1_d only needs an ultra-fast zero-DDA coplanar hole-filler
// (eliminates distant-block and sparse-RIS black holes in ~0.04 ms!).
#define RTGI_SPATIAL_DI_FAST_FILL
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

#if defined RTGI_SPATIAL_DI_FAST_FILL

#if RTGI_RESOLUTION == 0
const vec2 workGroupsRender = vec2(0.25, 0.25);
#elif RTGI_RESOLUTION == 2
const vec2 workGroupsRender = vec2(1.0, 1.0);
#else
const vec2 workGroupsRender = vec2(0.5, 0.5);
#endif
layout(local_size_x = 8, local_size_y = 4) in;

uniform usampler2D rtgi_frame_state_sampler;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;
layout(std430, binding = 3) buffer RtgiRestirDiBuffer {
    uvec4 di_reservoirs[];
};

uniform mat4 gbufferModelView;
uniform mat4 gbufferProjection;
uniform int frameCounter;

#include "/include/utility/fast_math.glsl"
#include "/include/lighting/rt/pt_state.glsl"
#include "/include/lighting/rt/rtgi_surface.glsl"

uvec4 load_guide_fast(ivec2 tap, bool even) {
    return even ? texelFetch(rtgi_guide_even_sampler, tap, 0)
                : texelFetch(rtgi_guide_odd_sampler, tap, 0);
}

// Wave32 (8x4) coplanar LDS pool (1.5 KB total, 0 occupancy impact): turns
// 12 sparse global taps into ~250-350 unique half-res emitter observations
// across coplanar neighbors, eliminating frozen 12-tap "snowflake" stamps on
// multi-emitter ceilings/walls and emitter dropouts along block edges!
shared uvec4 s_di_keys[32];   // 512 B: stage-1 top-4 emitter keys
shared uvec2 s_di_kp[32];     // 256 B: packed fp16 key_p (xy, zw)
shared vec4  s_di_vpos_m[32]; // 512 B: xyz = center_view, w = material | (valid<<16) | (many<<17)
shared uint  s_di_vn[32];     // 128 B: packed view_normal

void di_fast_insert_key(
    inout uvec4 keys, inout vec4 key_p, inout int key_cnt, inout bool many,
    uint ck, float npdf, bool allow_many
) {
    if (ck == keys.x) { key_p.x = max(key_p.x, npdf); return; }
    if (ck == keys.y) { key_p.y = max(key_p.y, npdf); return; }
    if (ck == keys.z) { key_p.z = max(key_p.z, npdf); return; }
    if (ck == keys.w) { key_p.w = max(key_p.w, npdf); return; }
    if (key_cnt == 0) { keys.x = ck; key_p.x = npdf; key_cnt = 1; }
    else if (key_cnt == 1) { keys.y = ck; key_p.y = npdf; key_cnt = 2; }
    else if (key_cnt == 2) { keys.z = ck; key_p.z = npdf; key_cnt = 3; }
    else if (key_cnt == 3) { keys.w = ck; key_p.w = npdf; key_cnt = 4; }
    else {
        if (allow_many) {
            many = true;
        }
        float min_p = min(min(key_p.x, key_p.y), min(key_p.z, key_p.w));
        if (npdf > min_p) {
            if (key_p.x == min_p) { keys.x = ck; key_p.x = npdf; }
            else if (key_p.y == min_p) { keys.y = ck; key_p.y = npdf; }
            else if (key_p.z == min_p) { keys.z = ck; key_p.z = npdf; }
            else { keys.w = ck; key_p.w = npdf; }
        }
    }
}

void main() {
    int bank = frameCounter & 1;
    uvec4 di_stamp = texelFetch(rtgi_frame_state_sampler, ivec2(3, bank), 0);
    if (di_stamp.x != uint(frameCounter) || di_stamp.y != rtgi_frame_tag) {
        return;
    }

    uint lane = gl_LocalInvocationIndex;
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    bool even = (bank == 0);
    ivec2 target_res = even ? textureSize(rtgi_guide_even_sampler, 0)
                            : textureSize(rtgi_guide_odd_sampler, 0);
    bool in_res = rtgi_in_bounds(texel, target_res);

    uint stride = uint(target_res.x) * uint(target_res.y);
    uint src_off = uint(bank) * stride;
    uint dst_off = uint(1 - bank) * stride;
    uint buf_len = uint(di_reservoirs.length());
    uint self_idx = in_res ? (uint(texel.y) * uint(target_res.x) + uint(texel.x)) : 0u;
    bool in_buf = in_res && (max(src_off, dst_off) + self_idx < buf_len);

    bool lane_valid = false;
    uvec4 guide = uvec4(0u);
    float center_d = 0.0;
    if (in_buf) {
        guide = load_guide_fast(texel, even);
        center_d = uintBitsToFloat(guide.y);
        lane_valid = (guide.w & rtgi_guide_covered) != 0u
            && (guide.w & rtgi_guide_raw_valid) != 0u
            && center_d > 0.0;
    }

    vec3 center_view = vec3(0.0);
    vec3 world_normal = vec3(0.0, 1.0, 0.0);
    vec3 view_normal = vec3(0.0, 1.0, 0.0);
    uint material = 0u;
    bool two_sided = false;
    float footprint = 0.01;
    float max_chord = 1.0;

    uvec4 keys = uvec4(0u);
    vec4 key_p = vec4(0.0);
    int key_cnt = 0;
    bool many = false;
    float y_sum = 0.0;
    float y_cnt = 0.0;
    bool self_lit = false;

    if (lane_valid) {
        uvec4 c_res = di_reservoirs[src_off + self_idx];
        uvec4 frame = texelFetch(rtgi_frame_state_sampler, ivec2(0, bank), 0);
        uvec4 full_layout = texelFetch(rtgi_frame_state_sampler, ivec2(1, bank), 0);
        uvec4 gi_layout = texelFetch(rtgi_frame_state_sampler, ivec2(2, bank), 0);
        ivec2 full_size = ivec2(full_layout.xy);
        ivec2 gi_active = ivec2(gi_layout.zw);
        vec2 jitter = uintBitsToFloat(frame.zw);

        vec2 inv_proj = vec2(rcp(gbufferProjection[0].x), rcp(gbufferProjection[1].y));
        vec2 ndc_scale = 2.0 * rcp(vec2(full_size) * taau_render_scale);
        vec2 ndc_base = (vec2(0.5) - jitter) * ndc_scale - 1.0
            + vec2(gbufferProjection[2].x, gbufferProjection[2].y);

        vec2 c_px = vec2(guide.x & 65535u, guide.x >> 16u);
        center_view = vec3((c_px * ndc_scale + ndc_base) * inv_proj, -1.0) * center_d;
        world_normal = rtgi_guide_normal(guide);
        view_normal = mat3(gbufferModelView) * world_normal;
        material = rtgi_guide_material(guide);
        two_sided = rtgi_is_foliage(material);
        footprint = rtgi_view_footprint(-center_view.z, gi_active, gbufferProjection);
        float grazing = max(abs(dot(view_normal, normalize(center_view))), 0.02);
        // Allow Stage-1 outer ring (r <= 8) to overlap adjacent 8x4 workgroups
        // even at 10-40m distance (plane & normal gates still prevent corner leaks).
        max_chord = min(6.0, 0.25 + 9.0 * footprint / grazing);

        self_lit = (c_res.x >> 31u) != 0u;
        uint self_cnt = (c_res.y >> 20u) & 2047u;
        if (self_lit) {
            keys.x = (c_res.x & 0x0FFFFFFFu) | (1u << 31u);
            float cp = uintBitsToFloat(c_res.w);
            key_p.x = (rtgi_finite(vec4(cp, 0.0, 0.0, 0.0)) && cp > 0.0) ? cp : 0.0;
            key_cnt = 1;
            float cl = uintBitsToFloat(c_res.z) * cp;
            if (self_cnt >= 8u && rtgi_finite(vec4(cl, 0.0, 0.0, 0.0)) && cl > 0.0) {
                y_sum = 0.25 * cl;
                y_cnt = 0.25;
            }
        }

        // Stage 1: 12 strictly antipodal (point-symmetric) coplanar global taps,
        // all Wave32-uniform (SGPR offsets -> 100% L1/L2 cache coalescing) and
        // temporally rotated across the full r=1..8 disk so zero pixels stay
        // frozen on stationary cameras (~240 symmetric pixel-centered samples
        // over 20 frames -> smooth gradients with ZERO 16x8 stripes & ZERO mottle!).
        float f_idx = float(frameCounter & 1023);
        int r0_phase = frameCounter & 3;
        ivec2 r0_a = (r0_phase == 0) ? ivec2(1, 0)
            : ((r0_phase == 1) ? ivec2(1, 1) : ((r0_phase == 2) ? ivec2(2, 0) : ivec2(2, 1)));
        ivec2 r0_b = ivec2(-r0_a.y, r0_a.x);

        float ang1 = fract(f_idx * 0.61803399) * half_pi;
        float rad1 = 2.6 + 2.0 * fract(f_idx * 0.38196601);
        ivec2 r1_a = ivec2(round(vec2(cos(ang1), sin(ang1)) * rad1));
        if (r1_a == ivec2(0)) r1_a = ivec2(3, 1);
        ivec2 r1_b = ivec2(-r1_a.y, r1_a.x);

        float ang2 = fract(f_idx * 0.61803399 + 0.25) * half_pi;
        float rad2 = 5.2 + 3.0 * fract(f_idx * 0.75487767);
        ivec2 r2_a = ivec2(round(vec2(cos(ang2), sin(ang2)) * rad2));
        if (r2_a == ivec2(0)) r2_a = ivec2(6, 2);
        ivec2 r2_b = ivec2(-r2_a.y, r2_a.x);

        int n_taps = 12 + int(frameCounter < -1);
        for (int i = 0; i < n_taps; ++i) {
            int ring = i >> 2;
            int dir = i & 3;
            ivec2 off;
            if (ring == 0) {
                off = (dir == 0) ? r0_a : ((dir == 1) ? -r0_a : ((dir == 2) ? r0_b : -r0_b));
            } else if (ring == 1) {
                off = (dir == 0) ? r1_a : ((dir == 1) ? -r1_a : ((dir == 2) ? r1_b : -r1_b));
            } else {
                off = (dir == 0) ? r2_a : ((dir == 1) ? -r2_a : ((dir == 2) ? r2_b : -r2_b));
            }
            ivec2 tap = texel + off;
            if (!rtgi_in_bounds(tap, gi_active)) {
                continue;
            }
            uint n_idx = uint(tap.y) * uint(target_res.x) + uint(tap.x);
            uvec4 n_res = di_reservoirs[src_off + n_idx];
            if ((n_res.x >> 31u) == 0u) {
                continue;
            }
            uint ck = (n_res.x & 0x0FFFFFFFu) | (1u << 31u);
            uvec4 n_guide = load_guide_fast(tap, even);
            float n_d = uintBitsToFloat(n_guide.y);
            if (!rtgi_guide_matches(n_guide, material) || !(n_d > 0.0)) {
                continue;
            }
            vec3 n_wn = rtgi_guide_normal(n_guide);
            if (!two_sided && dot(world_normal, n_wn) < 0.90) {
                continue;
            }
            vec2 n_px = vec2(n_guide.x & 65535u, n_guide.x >> 16u);
            vec3 n_view = vec3((n_px * ndc_scale + ndc_base) * inv_proj, -1.0) * n_d;
            vec3 n_vn = mat3(gbufferModelView) * n_wn;
            float gw = two_sided
                ? rtgi_foliage_weight(n_view - center_view, view_normal, n_vn, material, 0.55)
                : rtgi_geometry_weight(n_view - center_view, view_normal, n_vn, footprint, max_chord);
            if (gw <= 0.25) {
                continue;
            }
            float npdf = uintBitsToFloat(n_res.w);
            if (!rtgi_finite(vec4(npdf, 0.0, 0.0, 0.0)) || !(npdf > 0.0)) {
                npdf = 0.0;
            }
            if (self_lit && !two_sided) {
                uint n_cnt = (n_res.y >> 20u) & 2047u;
                float nl = uintBitsToFloat(n_res.z) * npdf;
                if (n_cnt >= 8u && rtgi_finite(vec4(nl, 0.0, 0.0, 0.0)) && nl > 0.0) {
                    if (y_cnt >= 2.0) {
                        nl = min(nl, 2.0 * (y_sum * rcp(y_cnt)));
                    }
                    float rw = (ring == 0) ? 1.0 : ((ring == 1) ? 0.85 : 0.60);
                    y_sum += rw * nl;
                    y_cnt += rw;
                }
            }
            di_fast_insert_key(keys, key_p, key_cnt, many, ck, npdf, self_lit && !two_sided);
        }

        // Disocclusion-only wide coplanar rescue (self_cnt < 8u, i.e. freshly
        // revealed screen edges on sharp camera turns; 0% of converged pixels):
        // reaches 12-20 half-res pixels across 2-3 workgroups & back into the
        // converged screen interior so newly revealed 16x8 tiles never blink dark.
        if (self_cnt < 8u && key_cnt < 3) {
            float rescue_chord = min(8.0, 0.40 + 22.0 * footprint / grazing);
            ivec2 r3_a = ivec2(round(vec2(cos(ang1), sin(ang1)) * 12.0));
            ivec2 r3_b = ivec2(-r3_a.y, r3_a.x);
            ivec2 r4_a = ivec2(round(vec2(cos(ang2), sin(ang2)) * 20.0));
            ivec2 r4_b = ivec2(-r4_a.y, r4_a.x);
            int r_taps = 8 + int(frameCounter < -1);
            for (int ri = 0; ri < r_taps; ++ri) {
                int r_ring = ri >> 2;
                int r_dir = ri & 3;
                ivec2 off = (r_ring == 0)
                    ? ((r_dir == 0) ? r3_a : ((r_dir == 1) ? -r3_a : ((r_dir == 2) ? r3_b : -r3_b)))
                    : ((r_dir == 0) ? r4_a : ((r_dir == 1) ? -r4_a : ((r_dir == 2) ? r4_b : -r4_b)));
                ivec2 tap = texel + off;
                if (!rtgi_in_bounds(tap, gi_active)) {
                    continue;
                }
                uint n_idx = uint(tap.y) * uint(target_res.x) + uint(tap.x);
                uvec4 n_res = di_reservoirs[src_off + n_idx];
                if ((n_res.x >> 31u) == 0u) {
                    continue;
                }
                uint ck = (n_res.x & 0x0FFFFFFFu) | (1u << 31u);
                uvec4 n_guide = load_guide_fast(tap, even);
                float n_d = uintBitsToFloat(n_guide.y);
                if (!rtgi_guide_matches(n_guide, material) || !(n_d > 0.0)) {
                    continue;
                }
                vec3 n_wn = rtgi_guide_normal(n_guide);
                if (!two_sided && dot(world_normal, n_wn) < 0.90) {
                    continue;
                }
                vec2 n_px = vec2(n_guide.x & 65535u, n_guide.x >> 16u);
                vec3 n_view = vec3((n_px * ndc_scale + ndc_base) * inv_proj, -1.0) * n_d;
                vec3 n_vn = mat3(gbufferModelView) * n_wn;
                float gw = two_sided
                    ? rtgi_foliage_weight(n_view - center_view, view_normal, n_vn, material, 0.75)
                    : rtgi_geometry_weight(n_view - center_view, view_normal, n_vn, footprint, rescue_chord);
                if (gw <= 0.25) {
                    continue;
                }
                float npdf = uintBitsToFloat(n_res.w);
                if (!rtgi_finite(vec4(npdf, 0.0, 0.0, 0.0)) || !(npdf > 0.0)) {
                    npdf = 0.0;
                }
                di_fast_insert_key(keys, key_p, key_cnt, many, ck, npdf, false);
            }
        }
    }

    // Keep avg_y strictly pixel-centered (never pooled across the 8x4 workgroup):
    // workgroup pooling or local plane fitting introduces 16x8 vertical/horizontal seams.
    float avg_y = (self_lit && !two_sided && y_cnt >= 1.5) ? min(y_sum * rcp(y_cnt), 65000.0) : 0.0;
    s_di_keys[lane] = lane_valid ? keys : uvec4(0u);
    s_di_kp[lane] = lane_valid
        ? uvec2(packHalf2x16(min(key_p.xy, vec2(65000.0))), packHalf2x16(min(key_p.zw, vec2(65000.0))))
        : uvec2(0u);
    s_di_vpos_m[lane] = vec4(
        center_view,
        uintBitsToFloat((material & 0xFFFFu) | (lane_valid ? 0x10000u : 0u) | (many ? 0x20000u : 0u))
    );
    s_di_vn[lane] = packUnorm2x16(encode_unit_vector(view_normal));
    barrier();

    if (!in_buf) {
        return;
    }
    if (!lane_valid) {
        di_reservoirs[dst_off + self_idx] = uvec4(0u);
        return;
    }

    // Stage 2: lockstep Wave32 LDS union across 16 uniform checkerboard peers in
    // the 8x4 tile (0 global memory reads, hardware LDS broadcast) for top-4
    // emitter discovery & `many` flag while keeping `avg_y` 100% pixel-centered.
    uint parity_off = uint(frameCounter & 1);
    for (uint pi = 0u; pi < 16u; ++pi) {
        uint py = pi >> 2u;
        uint px = ((pi & 3u) << 1u) | ((py ^ parity_off) & 1u);
        uint p = (py << 3u) | px;
        if (p == lane) {
            continue;
        }
        vec4 pv = s_di_vpos_m[p];
        uint pm_bits = floatBitsToUint(pv.w);
        if ((pm_bits & 0x10000u) == 0u) {
            continue;
        }
        uint p_mat = pm_bits & 0xFFFFu;
        bool mat_ok = (p_mat == material)
            || (two_sided && rtgi_is_foliage(p_mat) && (rtgi_is_plant(p_mat) == rtgi_is_plant(material)));
        if (!mat_ok) {
            continue;
        }
        uvec4 p_keys = s_di_keys[p];
        if ((p_keys.x >> 31u) == 0u) {
            continue;
        }
        vec3 p_vn = decode_unit_vector(unpackUnorm2x16(s_di_vn[p]));
        if (!two_sided && dot(view_normal, p_vn) < 0.90) {
            continue;
        }
        float gw = two_sided
            ? rtgi_foliage_weight(pv.xyz - center_view, view_normal, p_vn, material, 0.55)
            : rtgi_geometry_weight(pv.xyz - center_view, view_normal, p_vn, footprint, max_chord);
        if (gw <= 0.25) {
            continue;
        }
        uvec2 p_kph = s_di_kp[p];
        vec4 p_kp = vec4(unpackHalf2x16(p_kph.x), unpackHalf2x16(p_kph.y));
        if (self_lit && !two_sided && (pm_bits & 0x20000u) != 0u) {
            many = true;
        }
        for (int j = 0; j < 4; ++j) {
            uint pk = (j == 0) ? p_keys.x : ((j == 1) ? p_keys.y : ((j == 2) ? p_keys.z : p_keys.w));
            if ((pk >> 31u) == 0u) {
                break;
            }
            float pp = (j == 0) ? p_kp.x : ((j == 1) ? p_kp.y : ((j == 2) ? p_kp.z : p_kp.w));
            di_fast_insert_key(keys, key_p, key_cnt, many, pk, pp, self_lit && !two_sided);
        }
    }

    // Sort active slots by target_pdf descending so slots 0..1 are always the
    // brightest emitters when merged across 2x2 in deferred3_h.
    if (key_cnt >= 2) {
        if (key_p.x < key_p.y) { uint tk = keys.x; keys.x = keys.y; keys.y = tk; float tp = key_p.x; key_p.x = key_p.y; key_p.y = tp; }
        if (key_cnt >= 3) {
            if (key_p.y < key_p.z) { uint tk = keys.y; keys.y = keys.z; keys.z = tk; float tp = key_p.y; key_p.y = key_p.z; key_p.z = tp; }
            if (key_p.x < key_p.y) { uint tk = keys.x; keys.x = keys.y; keys.y = tk; float tp = key_p.x; key_p.x = key_p.y; key_p.y = tp; }
        }
        if (key_cnt >= 4) {
            if (key_p.z < key_p.w) { uint tk = keys.z; keys.z = keys.w; keys.w = tk; float tp = key_p.z; key_p.z = key_p.w; key_p.w = tp; }
            if (key_p.y < key_p.z) { uint tk = keys.y; keys.y = keys.z; keys.z = tk; float tp = key_p.y; key_p.y = key_p.z; key_p.z = tp; }
            if (key_p.x < key_p.y) { uint tk = keys.x; keys.x = keys.y; keys.y = tk; float tp = key_p.x; key_p.x = key_p.y; key_p.y = tp; }
        }
    }

    di_reservoirs[dst_off + self_idx] = (key_cnt > 0) ? bl_pack_4slot_di(keys, many, avg_y) : uvec4(0u);
}

#elif (defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI) || defined RTGI_SPATIAL_DO_GI || defined RTGI_SPATIAL_DO_WC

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
layout(std430, binding = 3) buffer RtgiRestirDiBuffer {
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

void store_reservoir(ivec2 texel, ivec2 target_res, int bank, uvec4 reservoir) {
    uint stride = uint(target_res.x) * uint(target_res.y);
    uint idx = uint(bank) * stride + uint(texel.y) * uint(target_res.x) + uint(texel.x);
    if (idx < di_reservoirs.length()) {
        di_reservoirs[idx] = reservoir;
    }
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
#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
        if (run_di) {
            store_reservoir(texel, target_res, 1 - bank, uvec4(0u));
        }
#endif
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
#if defined RTGI_SPATIAL_DO_DI && defined RTGI_USE_RESTIR_DI
        if (run_di) {
            store_reservoir(texel, target_res, 1 - bank, uvec4(0u));
        }
#endif
#ifdef RTGI_SPATIAL_DO_GI
        store_gi_reservoir(texel, target_res, restir_gi_history_bank, RestirGiSlot(uvec4(0u), uvec4(0u)));
#endif
#if defined RTGI_SPATIAL_DO_GI || defined RTGI_SPATIAL_DO_WC || defined RTGI_SPATIAL_FINALIZE
        vec4 raw_early = imageLoad(rtgi_raw_img, texel);
        bool dummy_ok;
        finalize_raw(texel, raw_early, vec3(0.0), true, dummy_ok);
#endif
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
        vec2 sp_inv_proj = vec2(rcp(gbufferProjection[0].x), rcp(gbufferProjection[1].y));
        vec2 sp_ndc_scale = 2.0 * rcp(vec2(grid.full_size) * taau_render_scale);
        vec2 sp_ndc_base = (vec2(0.5) - jitter) * sp_ndc_scale - 1.0
            + vec2(gbufferProjection[2].x, gbufferProjection[2].y);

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
            float n_d = uintBitsToFloat(n_guide.y);
            if (!rtgi_guide_matches(n_guide, material) || !(n_d > 0.0)) {
                continue;
            }
            vec2 n_px = vec2(n_guide.x & 65535u, n_guide.x >> 16u);
            vec3 n_view = vec3((n_px * sp_ndc_scale + sp_ndc_base) * sp_inv_proj, -1.0) * n_d;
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
                            float nb_d = uintBitsToFloat(nb_guide.y);
                            if ((nb_guide.w & rtgi_guide_covered) != 0u && nb_d > 0.0) {
                                vec2 nb_inv_proj = vec2(rcp(gbufferProjection[0].x), rcp(gbufferProjection[1].y));
                                vec2 nb_ndc_scale = 2.0 * rcp(vec2(grid.full_size) * taau_render_scale);
                                vec2 nb_ndc_base = (vec2(0.5) - jitter) * nb_ndc_scale - 1.0
                                    + vec2(gbufferProjection[2].x, gbufferProjection[2].y);
                                vec2 nb_px = vec2(nb_guide.x & 65535u, nb_guide.x >> 16u);
                                vec3 nb_view = vec3((nb_px * nb_ndc_scale + nb_ndc_base) * nb_inv_proj, -1.0) * nb_d;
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
                                    int c_ax = 0;
                                    float c_sd = 0.0;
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
                                        vec3 dummy_trans = vec3(0.0);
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
                                vec4 cand_dp = restir_eval_cand_pdf_delta(
                                    voxel_sampler, origin, world_normal, nr.sample_data, two_sided
                                );
                                if (cand_dp.w > 0.0) {
                                    trace_delta = cand_dp.xyz;
                                    trace_d2 = dot(trace_delta, trace_delta);
                                    cand_pdf = cand_dp.w;
                                    do_trace = true;
                                    trace_r0 = nr_r0;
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
                    int t_ax = 0;
                    float t_sd = 0.0;
                    restir_decode_face((trace_r0 >> 28u) & 7u, t_ax, t_sd);
                    vec3 t_ln = vec3(0.0);
                    t_ln[t_ax] = t_sd;
                    vec4 vis_v = restir_trace_vis_cell_val(
                        voxel_sampler, origin, t_cell, t_ln, trace_delta, trace_d2
                    );
                    vis_ok = vis_v.w > 0.5;
                    trans = vis_v.rgb;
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
        uvec4 spatial_di_out = uvec4(0u);
        uint di_win_enc = (di_st >> 17u) & 7u;
        if (di_win_enc > 0u && win_pdf > 0.0 && comb_w_sum > 0.0 && ((di_st >> 20u) & 1u) != 0u) {
            ivec2 win_tap = (di_win_enc == 4u)
                ? texel
                : ivec2(int(nb_tap_get(neighbor_tap_p, di_win_enc - 1u) & 65535u), int(nb_tap_get(neighbor_tap_p, di_win_enc - 1u) >> 16u));
            RestirReservoir combined = restir_unpack(load_reservoir(win_tap, target_res, bank));
            combined.count = total_count;
            combined.target_pdf = win_pdf;
            combined.weight = comb_w_sum / win_pdf;
            vec3 winning_trans = unpackUnorm4x8(win_trans_p).rgb;
            combined.tinted = any(lessThan(winning_trans, vec3(0.999)));
            spatial_di_out = restir_pack(combined);

#if GI_DEBUG == GI_DEBUG_EMITTER
            uint win_block_id;
            vec3 win_emission, win_lnorm, win_delta;
            float win_dist_sq, win_cos_x, win_cos_y;
            if (restir_eval_geometry(voxel_sampler, origin, world_normal, combined.sample_data,
                                     two_sided, win_block_id, win_emission, win_lnorm, win_delta,
                                     win_dist_sq, win_cos_x, win_cos_y)) {
                if (max_of(winning_trans) > 0.0) {
                    direct_emitter = restir_shade_sample_from_geom(
                        voxel_sampler, origin, world_normal, combined, winning_trans, two_sided,
                        win_block_id, win_emission, win_dist_sq, win_cos_x, win_cos_y
                    );
                }
            }
#endif
        }
        // Publish spatially-reused DI reservoir into dead bank (1 - bank) for
        // decoupled full-res Channel 3 evaluation; direct blocklight is NOT
        // mixed into slow half-res Indirect GI!
        store_reservoir(texel, target_res, 1 - bank, spatial_di_out);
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

#if defined RTGI_SPATIAL_DO_GI || defined RTGI_SPATIAL_DO_WC || defined RTGI_SPATIAL_FINALIZE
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
#endif
    store_debug_emitter(texel, direct_emitter);
}

#else
const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1, local_size_y = 1) in;
void main() {}
#endif
