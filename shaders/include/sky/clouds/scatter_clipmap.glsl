#if !defined INCLUDE_SKY_CLOUDS_SCATTER_CLIPMAP
#define INCLUDE_SKY_CLOUDS_SCATTER_CLIPMAP

// Shared two-cascade infinite-world light-volume clipmap contract for
// cloud_scatter.csh (prepare1_a..m.csh) and troposphere.glsl (d0_sky_map, d1_clouds).
//
//   Fine cascade   : 128x128x28 in cloud_light_a_sampler ( 8.0 km x  8.0 km,  62.5 m cell)
//   Coarse cascade : 64x64x16   in bufferObject.5 SSBO   (48.0 km x 48.0 km, 750.0 m cell)
//   Horizon (>23 km): two-stream vertical-diffusion + similarity analytic fallback

const ivec3 CLOUD_FINE_SIZE = ivec3(128, 128, 28);
const ivec3 CLOUD_COARSE_SIZE = ivec3(64, 64, 16);

const float CLOUD_FINE_EXTENT = 8000.0;
const float CLOUD_FINE_CELL = CLOUD_FINE_EXTENT / 128.0; // 62.5 m

const float CLOUD_COARSE_EXTENT = 48000.0;
const float CLOUD_COARSE_CELL = CLOUD_COARSE_EXTENT / 64.0; // 750.0 m

vec2 cloud_fine_origin(vec2 cam_world_xz) {
    return floor(cam_world_xz / CLOUD_FINE_CELL) * CLOUD_FINE_CELL;
}

vec2 cloud_coarse_origin(vec2 cam_world_xz) {
    return floor(cam_world_xz / CLOUD_COARSE_CELL) * CLOUD_COARSE_CELL;
}

// Adaptive non-linear Z-mapping: linear (p = 1.0) for shallow layers (<= 2.2 km,
// including Phase 1 LES at 1.4 km), stretching smoothly toward p = 1.55 in deep
// thunderstorm/Cb layers (~5-6 km) to keep dense vertical resolution near LCL.
float cloud_z_power(float depth_m) {
    return mix(1.0, 1.55, smoothstep(2200.0, 5500.0, depth_m));
}

float cloud_u_to_height(float u, float depth_m, float z_pow) {
    float uc = clamp(u, 0.0, 1.0);
    return z_pow <= 1.001 ? uc * depth_m : depth_m * pow(uc, z_pow);
}

float cloud_height_to_u(float h, float depth_m, float z_pow) {
    float hc = clamp(h / max(depth_m, 1.0), 0.0, 1.0);
    return z_pow <= 1.001 ? hc : pow(hc, 1.0 / z_pow);
}

float cloud_dz_at_u(float u, float depth_m, float z_pow, float nz) {
    float avg_dz = depth_m / nz;
    if (z_pow <= 1.001) return avg_dz;
    float deriv = z_pow * pow(max(u, 0.02), z_pow - 1.0);
    return clamp(avg_dz * deriv, 0.35 * avg_dz, 2.5 * avg_dz);
}

int cloud_coarse_flat_idx(ivec3 id) {
    return id.x + id.y * 64 + id.z * 4096;
}

uvec4 cloud_pack_fm(vec4 f, vec4 m) {
    return uvec4(
        packHalf2x16(f.xy), packHalf2x16(f.zw),
        packHalf2x16(m.xy), packHalf2x16(m.zw)
    );
}

void cloud_unpack_fm(uvec4 p, out vec4 f, out vec4 m) {
    f = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
    m = vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w));
}

#if defined CLOUD_SCATTER_SSBO_RW || defined CLOUD_HAS_LIGHT_VOLUME
// Persistent two-cascade state in bufferObject.5 (1,048,640 bytes < 1,100,000)
#ifdef CLOUD_SCATTER_SSBO_RW
layout(std430, binding = 5) buffer CloudScatterState {
#else
layout(std430, binding = 5) readonly buffer CloudScatterState {
#endif
    vec4 cloud_state_light;  // xyz = active_light_dir, w = rainStrength
    vec4 cloud_state_origin; // xy = coarse_origin_xz, z = max_depth, w = valid
    vec4 cloud_state_fine;   // xy = fine_origin_xz, z = z_power, w = frameCounter
    vec4 cloud_state_meta;   // reserved
    uvec4 coarse_saved[65536]; // xy = packHalf2x16(field), zw = packHalf2x16(moment)
};

void sample_coarse_ssbo_nearest(vec3 uv, out vec4 field, out vec4 moment) {
    ivec3 c = ivec3(
        clamp(ivec2(floor(uv.xy * 64.0)), ivec2(0), ivec2(63)),
        clamp(int(floor(uv.z * 16.0)), 0, 15)
    );
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(c)], field, moment);
}

// Fast 4-tap XY bilinear SSBO fetch (single Z-slice) for distant coarse clouds (3.5..13.5 km):
// halves SSBO bandwidth vs 8-tap trilinear while staying smooth horizontally.
void sample_coarse_ssbo_bilinear(vec3 uv, out vec4 field, out vec4 moment) {
    vec2 p = clamp(uv.xy, 0.0, 1.0) * 64.0 - 0.5;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = p - vec2(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    int iz = clamp(int(floor(clamp(uv.z, 0.0, 1.0) * 16.0)), 0, 15);

    vec4 f00, m00, f10, m10, f01, m01, f11, m11;
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.x, y01.x, iz))], f00, m00);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.y, y01.x, iz))], f10, m10);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.x, y01.y, iz))], f01, m01);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.y, y01.y, iz))], f11, m11);

    field = mix(mix(f00, f10, f.x), mix(f01, f11, f.x), f.y);
    moment = mix(mix(m00, m10, f.x), mix(m01, m11, f.x), f.y);
}

void sample_coarse_ssbo_trilinear(vec3 uv, out vec4 field, out vec4 moment) {
    vec3 p = vec3(
        clamp(uv.xy, 0.0, 1.0) * 64.0 - 0.5,
        clamp(uv.z, 0.0, 1.0) * 16.0 - 0.5
    );
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(15));

    vec4 f000, m000, f100, m100, f010, m010, f110, m110;
    vec4 f001, m001, f101, m101, f011, m011, f111, m111;
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.x, y01.x, z01.x))], f000, m000);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.y, y01.x, z01.x))], f100, m100);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.x, y01.y, z01.x))], f010, m010);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.y, y01.y, z01.x))], f110, m110);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.x, y01.x, z01.y))], f001, m001);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.y, y01.x, z01.y))], f101, m101);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.x, y01.y, z01.y))], f011, m011);
    cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(x01.y, y01.y, z01.y))], f111, m111);

    field = mix(
        mix(mix(f000, f100, f.x), mix(f010, f110, f.x), f.y),
        mix(mix(f001, f101, f.x), mix(f011, f111, f.x), f.y),
        f.z
    );
    moment = mix(
        mix(mix(m000, m100, f.x), mix(m010, m110, f.x), f.y),
        mix(mix(m001, m101, f.x), mix(m011, m111, f.x), f.y),
        f.z
    );
}
#endif

#endif // INCLUDE_SKY_CLOUDS_SCATTER_CLIPMAP
