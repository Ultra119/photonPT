#if !defined INCLUDE_SKY_CLOUDS_SCATTER_CLIPMAP
#define INCLUDE_SKY_CLOUDS_SCATTER_CLIPMAP

// Shared two-cascade infinite-world radiance cache contract for
// cloud_scatter.csh (prepare1_a..m.csh) and troposphere.glsl (d0_sky_map, d1_clouds).
//
//   Fine cascade   : 128x128x24 in cloud_light_a_sampler (10.0 km x 10.0 km, 78.1 m cell)
//     z in [0..23]  -> field  (x: beam, y: multi_sun, z: sky_zen, w: water)
//     z in [24..47] -> moment (xyz: solar_flux [world x,z,y], w: sky_flux_y)
//     z in [48..71] -> sky_h  (x: sky_fwd, y: sky_back, zw: reserved)
//   Coarse cascade : 64x64x16 in bufferObject.5 SSBO   (40.0 km x 40.0 km, 625.0 m cell)
//   Horizon (>20 km): directional physical multi-order fallback

const ivec3 CLOUD_FINE_SIZE = ivec3(128, 128, 24);
const ivec3 CLOUD_COARSE_SIZE = ivec3(64, 64, 16);

const float CLOUD_FINE_EXTENT = 10000.0;
const float CLOUD_FINE_CELL = CLOUD_FINE_EXTENT / 128.0; // 78.125 m

const float CLOUD_COARSE_EXTENT = 40000.0;
const float CLOUD_COARSE_CELL = CLOUD_COARSE_EXTENT / 64.0; // 625.0 m

const int CLOUD_MOMENT_Z_OFFSET = 24;
const int CLOUD_SKY_H_Z_OFFSET = 48;

vec2 cloud_fine_origin(vec2 cam_world_xz) {
    return floor(cam_world_xz / CLOUD_FINE_CELL) * CLOUD_FINE_CELL;
}

vec2 cloud_coarse_origin(vec2 cam_world_xz) {
    return floor(cam_world_xz / CLOUD_COARSE_CELL) * CLOUD_COARSE_CELL;
}

// Adaptive non-linear Z-mapping: linear (p = 1.0) for shallow layers (<= 2.2 km),
// stretching smoothly toward p = 1.55 in deep thunderstorm/Cb layers (~5-6 km)
// to keep dense vertical resolution near cloud base.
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

#if defined CLOUD_SCATTER_SSBO_RW || defined CLOUD_HAS_LIGHT_VOLUME || defined CLOUD_D1_SETUP_SSBO
// Persistent two-cascade state + per-frame d1_clouds setup in bufferObject.5
// (1,311,008 bytes < 1,400,000)
#ifdef CLOUD_SCATTER_SSBO_RW
layout(std430, binding = 5) buffer CloudScatterState {
#else
layout(std430, binding = 5) readonly buffer CloudScatterState {
#endif
    vec4 cloud_state_light;  // xyz = active_light_dir, w = rainStrength
    vec4 cloud_state_origin; // xy = coarse_origin_xz, z = max_depth, w = valid
    vec4 cloud_state_fine;   // xy = fine_origin_xz, z = z_power, w = frameCounter
    vec4 cloud_state_meta;   // x = warm-start flag, yzw = reserved
    uvec4 coarse_saved[65536]; // xy = packHalf2x16(field), zw = packHalf2x16(moment)
    uint coarse_sky_h[65536];  // packHalf2x16(vec2(sky_fwd, sky_back))
    // Per-frame setup published by deferred2_b.csh and read by deferred2_c.csh
    vec4 cloud_d1_sun;            // rgb = sun_color, a = aurora_amount
    vec4 cloud_d1_moon;           // rgb = moon_color
    vec4 cloud_d1_sky;            // rgb = sky_color
    vec4 cloud_d1_cloud_sky_zen;  // rgb = cloud_sky_zenith
    vec4 cloud_d1_cloud_sky_fwd;  // rgb = cloud_sky_fwd
    vec4 cloud_d1_cloud_sky_back; // rgb = cloud_sky_back
    vec4 cloud_d1_aurora0;        // rgb = aurora_colors[0]
    vec4 cloud_d1_aurora1;        // rgb = aurora_colors[1]
    vec4 cloud_d1_geom;      // clouds_params.geometry
    vec4 cloud_d1_low;       // clouds_params.low_shape
    vec4 cloud_d1_conv;      // clouds_params.convection
    vec4 cloud_d1_org;       // clouds_params.organization
    vec4 cloud_d1_opt;       // clouds_params.optics
    vec4 cloud_d1_high;      // clouds_params.high_and_rays
    // Per-frame Overworld fog parameters published by deferred2_b.csh
    vec4 cloud_d1_fog_rayleigh; // rgb = rayleigh_scattering_coeff, a = weather.wind
    vec4 cloud_d1_fog_mie_scat; // rgb = mie_scattering_coeff, a = weather.background_humidity
    vec4 cloud_d1_fog_mie_ext;  // rgb = mie_extinction_coeff, a = reserved
    vec4 cloud_d1_fog_falloff;  // xy = falloff_start, zw = falloff_half_life
};

void sample_coarse_ssbo_nearest(vec3 uv, out vec4 field, out vec4 moment, out vec2 sky_h) {
    ivec3 c = ivec3(
        clamp(ivec2(floor(uv.xy * 64.0)), ivec2(0), ivec2(63)),
        clamp(int(floor(uv.z * 16.0)), 0, 15)
    );
    int flat_idx = cloud_coarse_flat_idx(c);
    cloud_unpack_fm(coarse_saved[flat_idx], field, moment);
    sky_h = (field.a > 1e-6) ? unpackHalf2x16(coarse_sky_h[flat_idx]) : vec2(0.0);
}

// Low-VGPR 8-tap trilinear SSBO fetch (accumulates slice-by-slice)
void sample_coarse_ssbo_trilinear(vec3 uv, out vec4 field, out vec4 moment, out vec2 sky_h) {
    vec3 p = vec3(
        clamp(uv.xy, 0.0, 1.0) * 64.0 - 0.5,
        clamp(uv.z, 0.0, 1.0) * 16.0 - 0.5
    );
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(15));

    field = vec4(0.0);
    moment = vec4(0.0);
    sky_h = vec2(0.0);
    for (int zi = 0; zi < 2; ++zi) {
        int z = (zi == 0) ? z01.x : z01.y;
        float wz = (zi == 0) ? (1.0 - f.z) : f.z;
        int idx0 = cloud_coarse_flat_idx(ivec3(x01.x, y01.x, z));
        int idx1 = cloud_coarse_flat_idx(ivec3(x01.y, y01.x, z));
        int idx2 = cloud_coarse_flat_idx(ivec3(x01.x, y01.y, z));
        int idx3 = cloud_coarse_flat_idx(ivec3(x01.y, y01.y, z));
        vec4 f0, m0, f1, m1, f2, m2, f3, m3;
        cloud_unpack_fm(coarse_saved[idx0], f0, m0);
        cloud_unpack_fm(coarse_saved[idx1], f1, m1);
        cloud_unpack_fm(coarse_saved[idx2], f2, m2);
        cloud_unpack_fm(coarse_saved[idx3], f3, m3);
        vec2 sh0 = unpackHalf2x16(coarse_sky_h[idx0]);
        vec2 sh1 = unpackHalf2x16(coarse_sky_h[idx1]);
        vec2 sh2 = unpackHalf2x16(coarse_sky_h[idx2]);
        vec2 sh3 = unpackHalf2x16(coarse_sky_h[idx3]);
        field += wz * mix(mix(f0, f1, f.x), mix(f2, f3, f.x), f.y);
        moment += wz * mix(mix(m0, m1, f.x), mix(m2, m3, f.x), f.y);
        sky_h += wz * mix(mix(sh0, sh1, f.x), mix(sh2, sh3, f.x), f.y);
    }
}
#endif

#endif // INCLUDE_SKY_CLOUDS_SCATTER_CLIPMAP
