#if !defined INCLUDE_FOG_FROXEL_FOG
#define INCLUDE_FOG_FROXEL_FOG

#include "/include/misc/lod_mod_support.glsl"
#include "/include/utility/fast_math.glsl"

// 3D Froxel Volumetric Fog (bufferObject.6 SSBO, 4x4x4 brick-tiled, 6xFP16 RGB
// scattering + RGB transmittance/extinction, 0 custom image.* slots).
//
// Quality tiers (all dimensions divisible by 4, X by 8, Y by 4 for Wave32):
//   0 (Low)    :  96 x  56 x 48  (  258,048 froxels,   8.86 MiB)
//   1 (Medium) : 128 x  72 x 48  (  442,368 froxels,  15.19 MiB)
//   2 (High)   : 160 x  92 x 64  (  942,080 froxels,  32.34 MiB)
//   3 (Ultra)  : 240 x 136 x 96  (3,133,440 froxels, 107.58 MiB)

#ifndef FROXEL_QUALITY
#define FROXEL_QUALITY 2
#endif

#if FROXEL_QUALITY == 0
const int FROXEL_X = 96;
const int FROXEL_Y = 56;
const int FROXEL_Z = 48;
#elif FROXEL_QUALITY == 1
const int FROXEL_X = 128;
const int FROXEL_Y = 72;
const int FROXEL_Z = 48;
#elif FROXEL_QUALITY == 3
const int FROXEL_X = 240;
const int FROXEL_Y = 136;
const int FROXEL_Z = 96;
#else
const int FROXEL_X = 160;
const int FROXEL_Y = 92;
const int FROXEL_Z = 64;
#endif

const ivec3 FROXEL_DIM = ivec3(FROXEL_X, FROXEL_Y, FROXEL_Z);
const vec3 FROXEL_DIM_F = vec3(float(FROXEL_X), float(FROXEL_Y), float(FROXEL_Z));
const int FROXEL_BRICKS_X = FROXEL_X / 4;
const int FROXEL_BRICKS_Y = FROXEL_Y / 4;
const uint FROXEL_COUNT = uint(FROXEL_X) * uint(FROXEL_Y) * uint(FROXEL_Z);

// 3 banks x 3 uints/froxel (12 bytes/froxel):
//   Bank 0 : Temporal local history parity 0 (scatter_per_m, ext_per_m)
//   Bank 1 : Temporal local history parity 1 (scatter_per_m, ext_per_m)
//   Bank 2 : Integrated volume (S_acc, T_acc)
const uint FROXEL_BANK_STRIDE = FROXEL_COUNT * 3u;
const uint FROXEL_HIST0_OFFSET = 0u;
const uint FROXEL_HIST1_OFFSET = FROXEL_BANK_STRIDE;
const uint FROXEL_INTEG_OFFSET = FROXEL_BANK_STRIDE * 2u;

// FP16 scaling keeps dim night/Rayleigh per-meter values (~1e-6/m) in full
// normal FP16 precision ([6e-8 .. 64.0] /m) and integrated radiance in
// [3.8e-6 .. 4094.0].
const float FROXEL_LOCAL_SCALE = 1024.0;
const float FROXEL_LOCAL_INV_SCALE = 1.0 / 1024.0;
const float FROXEL_INTEG_SCALE = 16.0;
const float FROXEL_INTEG_INV_SCALE = 1.0 / 16.0;

// Shifted-exponential Z curve: z(u) = bias * (2^(u * log2(1 + z_far/bias)) - 1)
const float FROXEL_Z_BIAS = 1.5;

#if defined WORLD_OVERWORLD
const uint FROXEL_DIM_TAG = 0u;
#elif defined WORLD_NETHER
const uint FROXEL_DIM_TAG = 1u;
#else
const uint FROXEL_DIM_TAG = 2u;
#endif

// Header layout (16 uints = 64 bytes):
//   [0] prev_frame_counter
//   [1] prev_is_eye_in_water
//   [2] floatBitsToUint(prev_froxel_far)
//   [3] prev_dim_tag
//   [4] floatBitsToUint(prev_taau_scale)
//   [5] prev_quality_tag
//   [6..15] reserved (T1b local emitters / diagnostics)
layout(std430, binding = 6)
#ifndef FROXEL_FOG_SSBO_RW
readonly
#endif
buffer FroxelFogBuffer {
    uint froxel_hdr[16];
    uint froxel_data[];
};

uint froxel_brick_index(ivec3 c) {
    uvec3 uc = uvec3(c);
    uvec3 brick = uc >> 2u;
    uvec3 local = uc & 3u;
    uint brick_id = brick.x
        + (brick.y + brick.z * uint(FROXEL_BRICKS_Y)) * uint(FROXEL_BRICKS_X);
    uint local_id = local.x | (local.y << 2u) | (local.z << 4u);
    return (brick_id << 6u) | local_id;
}

uint froxel_hist_bank_offset(int parity) {
    return (parity & 1) == 0 ? FROXEL_HIST0_OFFSET : FROXEL_HIST1_OFFSET;
}

void froxel_pack_rgb2(
    vec3 a,
    vec3 b,
    out uint w0,
    out uint w1,
    out uint w2
) {
    vec3 ca = clamp(a, vec3(0.0), vec3(65000.0));
    vec3 cb = clamp(b, vec3(0.0), vec3(65000.0));
    w0 = packHalf2x16(ca.rg);
    w1 = packHalf2x16(vec2(ca.b, cb.r));
    w2 = packHalf2x16(cb.gb);
}

void froxel_unpack_rgb2(
    uint w0,
    uint w1,
    uint w2,
    out vec3 a,
    out vec3 b
) {
    vec2 p0 = unpackHalf2x16(w0);
    vec2 p1 = unpackHalf2x16(w1);
    vec2 p2 = unpackHalf2x16(w2);
    a = vec3(p0.x, p0.y, p1.x);
    b = vec3(p1.y, p2.x, p2.y);
}

void froxel_load_local(
    uint bank_offset,
    ivec3 c,
    out vec3 scatter_per_m,
    out vec3 ext_per_m
) {
    uint base = bank_offset + froxel_brick_index(c) * 3u;
    vec3 a, b;
    froxel_unpack_rgb2(
        froxel_data[base],
        froxel_data[base + 1u],
        froxel_data[base + 2u],
        a,
        b
    );
    scatter_per_m = a * FROXEL_LOCAL_INV_SCALE;
    ext_per_m = b * FROXEL_LOCAL_INV_SCALE;
}

vec3 froxel_load_local_scatter(uint bank_offset, ivec3 c) {
    uint base = bank_offset + froxel_brick_index(c) * 3u;
    vec2 p0 = unpackHalf2x16(froxel_data[base]);
    vec2 p1 = unpackHalf2x16(froxel_data[base + 1u]);
    return vec3(p0.x, p0.y, p1.x) * FROXEL_LOCAL_INV_SCALE;
}

#ifdef FROXEL_FOG_SSBO_RW
void froxel_store_local(
    uint bank_offset,
    ivec3 c,
    vec3 scatter_per_m,
    vec3 ext_per_m
) {
    uint base = bank_offset + froxel_brick_index(c) * 3u;
    uint w0, w1, w2;
    froxel_pack_rgb2(
        scatter_per_m * FROXEL_LOCAL_SCALE,
        ext_per_m * FROXEL_LOCAL_SCALE,
        w0,
        w1,
        w2
    );
    froxel_data[base] = w0;
    froxel_data[base + 1u] = w1;
    froxel_data[base + 2u] = w2;
}

void froxel_store_integrated(
    ivec3 c,
    vec3 acc_scatter,
    vec3 acc_trans
) {
    uint base = FROXEL_INTEG_OFFSET + froxel_brick_index(c) * 3u;
    uint w0, w1, w2;
    froxel_pack_rgb2(
        acc_scatter * FROXEL_INTEG_SCALE,
        clamp01(acc_trans),
        w0,
        w1,
        w2
    );
    froxel_data[base] = w0;
    froxel_data[base + 1u] = w1;
    froxel_data[base + 2u] = w2;
}
#endif

void froxel_load_integrated(
    ivec3 c,
    out vec3 acc_scatter,
    out vec3 acc_trans
) {
    uint base = FROXEL_INTEG_OFFSET + froxel_brick_index(c) * 3u;
    vec3 a, b;
    froxel_unpack_rgb2(
        froxel_data[base],
        froxel_data[base + 1u],
        froxel_data[base + 2u],
        a,
        b
    );
    acc_scatter = a * FROXEL_INTEG_INV_SCALE;
    acc_trans = clamp01(b);
}

float froxel_current_max_dist(float far_dist, int eye_in_water) {
    if (eye_in_water == 1) {
        return 56.0;
    }
#if defined WORLD_OVERWORLD
#ifdef LOD_MOD_ACTIVE
    float fog_end = float(lod_render_distance);
#else
    float fog_end = far_dist;
#endif
    float target = max(float(shadowDistance), 256.0);
    return clamp(min(fog_end, target), 32.0, target);
#else
    return clamp(far_dist, 32.0, 192.0);
#endif
}

float froxel_z_scale(float z_far) {
    return log2(1.0 + max(z_far, 1.0) * (1.0 / FROXEL_Z_BIAS));
}

float froxel_u_to_z(float u, float z_scale) {
    return FROXEL_Z_BIAS * (exp2(u * z_scale) - 1.0);
}

float froxel_z_to_u(float linear_z, float inv_z_scale) {
    return log2(1.0 + max0(linear_z) * (1.0 / FROXEL_Z_BIAS)) * inv_z_scale;
}

void froxel_sample_xy_bilinear(
    vec2 uv,
    int iz,
    out vec3 out_scatter,
    out vec3 out_trans
) {
    vec2 p = clamp01(uv) * FROXEL_DIM_F.xy - 0.5;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = p - vec2(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(FROXEL_X - 1));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(FROXEL_Y - 1));

    vec3 s, t;
    float w00 = (1.0 - f.x) * (1.0 - f.y);
    float w10 = f.x * (1.0 - f.y);
    float w01 = (1.0 - f.x) * f.y;
    float w11 = f.x * f.y;

    froxel_load_integrated(ivec3(x01.x, y01.x, iz), s, t);
    out_scatter = s * w00;
    out_trans = t * w00;
    froxel_load_integrated(ivec3(x01.y, y01.x, iz), s, t);
    out_scatter += s * w10;
    out_trans += t * w10;
    froxel_load_integrated(ivec3(x01.x, y01.y, iz), s, t);
    out_scatter += s * w01;
    out_trans += t * w01;
    froxel_load_integrated(ivec3(x01.y, y01.y, iz), s, t);
    out_scatter += s * w11;
    out_trans += t * w11;
}

// Read integrated froxel fog at frustum UV and positive linear view depth (-view_pos.z).
// Uses 4-tap XY bilinear + blue-noise Z-dither when TAA is active (and not
// stationary/screenshot), auto-switching to exact 8-tap trilinear when !TAA
// or stationary.
void froxel_sample_integrated(
    vec2 uv,
    float linear_z,
    float z_far,
    float z_dither,
    bool use_trilinear,
    out vec3 out_scatter,
    out vec3 out_trans
) {
    if (linear_z <= 1e-4) {
        out_scatter = vec3(0.0);
        out_trans = vec3(1.0);
        return;
    }

    float inv_scale = rcp(froxel_z_scale(z_far));
    float s = clamp(froxel_z_to_u(linear_z, inv_scale) * float(FROXEL_Z), 0.0, float(FROXEL_Z));

    if (s < 1.0) {
        vec3 s0, t0;
        froxel_sample_xy_bilinear(uv, 0, s0, t0);
        out_scatter = s0 * s;
        out_trans = mix(vec3(1.0), t0, s);
        return;
    }

    float s_idx = s - 1.0;
    if (!use_trilinear) {
        // 4-tap XY bilinear at blue-noise Z-dithered slice
        int iz = clamp(int(floor(s_idx + z_dither)), 0, FROXEL_Z - 1);
        froxel_sample_xy_bilinear(uv, iz, out_scatter, out_trans);
        return;
    }

    int z0 = clamp(int(floor(s_idx)), 0, FROXEL_Z - 1);
    int z1 = min(z0 + 1, FROXEL_Z - 1);
    float fz = clamp01(s_idx - float(z0));

    vec3 sc0, tr0;
    froxel_sample_xy_bilinear(uv, z0, sc0, tr0);
    if (z1 == z0 || fz <= 1e-4) {
        out_scatter = sc0;
        out_trans = tr0;
        return;
    }

    vec3 sc1, tr1;
    froxel_sample_xy_bilinear(uv, z1, sc1, tr1);
    out_scatter = mix(sc0, sc1, fz);
    out_trans = mix(tr0, tr1, fz);
}

// Fast previous-frame froxel scattering lookup for SSR fog subtraction
// (called in d4 / gbuffers_all_translucent before composite_b overwrites Bank 2).
vec3 froxel_sample_previous_scattering(vec2 prev_uv, float prev_linear_z) {
    if (froxel_hdr[3] != FROXEL_DIM_TAG
        || froxel_hdr[5] != uint(FROXEL_QUALITY)) {
        return vec3(0.0);
    }
    float prev_z_far = uintBitsToFloat(froxel_hdr[2]);
    if (prev_z_far <= 1.0 || prev_linear_z <= 1e-4) {
        return vec3(0.0);
    }

    float inv_scale = rcp(froxel_z_scale(prev_z_far));
    float s = clamp(
        froxel_z_to_u(prev_linear_z, inv_scale) * float(FROXEL_Z),
        0.0,
        float(FROXEL_Z)
    );
    ivec2 xy = clamp(
        ivec2(clamp01(prev_uv) * FROXEL_DIM_F.xy),
        ivec2(0),
        ivec2(FROXEL_X - 1, FROXEL_Y - 1)
    );
    int iz = clamp(int(floor(max0(s - 0.5))), 0, FROXEL_Z - 1);
    vec3 sc, tr;
    froxel_load_integrated(ivec3(xy, iz), sc, tr);
    return s < 1.0 ? sc * s : sc;
}

#endif // INCLUDE_FOG_FROXEL_FOG
