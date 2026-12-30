// Two-cascade world-grid-snapped volumetric multiple-scattering radiance cache for
// Iris Overworld prepare compute passes (prepare1_a.csh .. prepare1_m.csh).
//
// Cascades (camera-centered, world-grid-snapped to eliminate motion shimmer):
//   Coarse 64x64x16 : 40.0 km x 40.0 km (625.0 m cell) -> saved in bufferObject.5 SSBO
//   Fine   128x128x24 : 10.0 km x 10.0 km (78.1 m cell) -> output in cloud_light_a_sampler
//
// Packed 3D storage (uses only 2 image.* slots total, strictly <= 16 Iris limit):
//   cloud_light_a_img / cloud_light_b_img: 128x128x72 rgba16f
//     z in [0..23]  -> field  (x: beam, y: multi_sun, z: sky_zen, w: water)
//     z in [24..47] -> moment (xyz: solar_flux [world x,z,y], w: sky_flux_y)
//     z in [48..71] -> sky_h  (x: sky_fwd, y: sky_back, zw: reserved)
//   Coarse 64x64x16 uses x in [0..63], y in [0..63],
//     z in [0..15] (field), [24..39] (moment), [48..63] (sky_h).
//
// Pass schedule (CLOUD_PASS):
//   0      : Coarse 64x64x16 init (beam + shifted warm-start from SSBO) -> writes A
//   1..8   : 8 coarse iterations (4 on steady warm frames; pass 8 saves coarse to SSBO)
//   9      : Fine 128x128x24 init (beam + world-aligned trilinear seed from coarse in A) -> writes B
//   10     : Fine iter 1 (8 rays, out-of-box fallback to coarse SSBO): B -> A
//   11     : Fine iter 2 (8 rays, out-of-box fallback to coarse SSBO): A -> B
//   12     : Fine iter 3 (16 rays, out-of-box fallback to coarse SSBO): B -> A (final output!)

#include "/include/global.glsl"
#include "/include/utility/camera_motion.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/sky/clouds/parameters.glsl"

uniform sampler2D noisetex;
uniform sampler2D cloud_profile_lut;
uniform sampler3D colortex6;
uniform sampler3D colortex7;
#define SAMPLER_CLOUD_SHAPE colortex6
#define SAMPLER_CLOUD_DETAIL colortex7
#ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
uniform sampler2D colortex8;
#define CLOUDS_USE_LOCAL_COVERAGE_MAP
#endif

uniform vec3 sun_dir;
uniform vec3 moon_dir;
uniform int frameCounter;
uniform int worldTime;
uniform int worldDay;
uniform float world_age;
uniform float rainStrength;
uniform float wetness;
uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;
uniform float biome_temperature;
uniform float biome_humidity;

#include "/include/weather/clouds.glsl"

CloudsParameters clouds_params = CloudsParameters(
    vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)
);

#include "/include/sky/clouds/density.glsl"
#include "/include/sky/clouds/upper_density.glsl"

#define CLOUD_SCATTER_SSBO_RW
#include "/include/sky/clouds/scatter_clipmap.glsl"

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;

#if CLOUD_PASS <= 8
const ivec3 workGroups = ivec3(8, 16, 16); // 64x64x16 (Wave32 single-Z slice)
const ivec3 GRID_SIZE = CLOUD_COARSE_SIZE;
#else
const ivec3 workGroups = ivec3(16, 32, 24); // 128x128x24 (Wave32 single-Z slice)
const ivec3 GRID_SIZE = CLOUD_FINE_SIZE;
#endif

// Ping-pong destination image & source sampler
#if (CLOUD_PASS == 0) || (CLOUD_PASS == 2) || (CLOUD_PASS == 4) || (CLOUD_PASS == 6) || (CLOUD_PASS == 8) || (CLOUD_PASS == 10) || (CLOUD_PASS == 12)
layout(rgba16f) writeonly uniform image3D cloud_light_a_img;
#define DEST_IMG cloud_light_a_img
uniform sampler3D cloud_light_b_sampler;
#define SRC_SAMPLER cloud_light_b_sampler
#else
layout(rgba16f) writeonly uniform image3D cloud_light_b_img;
#define DEST_IMG cloud_light_b_img
uniform sampler3D cloud_light_a_sampler;
#define SRC_SAMPLER cloud_light_a_sampler
#endif

const float SCATTER_G = 0.60;

vec3 active_light_direction() {
    return (sun_dir.y < -0.04) ? moon_dir : sun_dir;
}

float scatter_overcast_factor() {
    float l0_cover = clamp01(
        dot(clouds_params.low_shape.xy, vec2(0.55, 0.45))
        * (1.0 + 0.30 * clouds_params.low_shape.z)
    );
    return clamp01(max(smoothstep(0.50, 0.90, l0_cover) * 0.85, rainStrength));
}

// Box-average water density across the target world-space voxel footprint (uses hoisted zone & Cb cache).
float sample_cell_water_world(vec2 world_xz, float h, float cell_xy, float cell_z, vec3 zone_hft, vec4 cb_cache) {
    float hz = 0.25 * cell_z;
    float h0 = h - hz;
    float h1 = h + hz;
#if CLOUD_PASS > 8
    return 0.5 * sample_cloud_density_profile_pair_cached(world_xz, h0, h1, zone_hft, cb_cache);
#else
    vec2 hxy = vec2(0.25 * cell_xy);
    float s = 0.0;
    s += sample_cloud_density_profile_pair_cached(world_xz + vec2(-hxy.x, -hxy.y), h0, h1, zone_hft, cb_cache);
    s += sample_cloud_density_profile_pair_cached(world_xz + vec2( hxy.x, -hxy.y), h0, h1, zone_hft, cb_cache);
    s += sample_cloud_density_profile_pair_cached(world_xz + vec2(-hxy.x,  hxy.y), h0, h1, zone_hft, cb_cache);
    s += sample_cloud_density_profile_pair_cached(world_xz + vec2( hxy.x,  hxy.y), h0, h1, zone_hft, cb_cache);
    return s * 0.125;
#endif
}

// Curved-Earth solar beam transmittance (similarity-scaled optical depth + upper cloud shadow).
float compute_beam_world(vec2 world_xz, vec2 cam_xz, float h, float depth_m, vec3 light, float transport, vec3 zone_hft, vec4 cb_cache) {
    vec2 rel_xz = world_xz - cam_xz;
    vec3 planet_p = vec3(rel_xz.x, troposphere_bottom() + h, rel_xz.y);
    float r2 = dot(planet_p, planet_p);
    float b_pl = dot(planet_p, light);
    // Exact curved-Earth horizon occlusion at twilight
    if (b_pl < 0.0 && (r2 - b_pl * b_pl) < planet_radius * planet_radius) {
        return 0.0;
    }
    float mu_local = b_pl * inversesqrt(r2);
    float low_sun = 1.0 - smoothstep(0.05, 0.28, abs(mu_local));
    float max_range = mix(16000.0, 24000.0, low_sun);
    float vertical = mu_local >= 0.0 ? max(depth_m - h, 0.0) : h;
    float max_dist = min(vertical / max(abs(mu_local), 0.01), max_range);
    // Top-down spatial shadow from ~5 km altocumulus/altostratus & ~8.5 km cirrus/cirrostratus
    float upper_t = upper_cloud_sun_transmittance_world(
        world_xz, (troposphere_bottom() - planet_radius) + h, light
    );
    if (max_dist <= 1.0) return upper_t;
#if CLOUD_PASS == 0
    int N = clamp(int(ceil(max_dist / 420.0)), 8, 16);
    const float gr = 1.18;
#else
    int N = clamp(int(ceil(max_dist / 300.0)), 8, 20);
    const float gr = 1.14;
#endif
    float init_k = (gr - 1.0) / (pow(gr, float(N)) - 1.0);
    float ds = max_dist * init_k;
    float t = 0.0;
    float depth = 0.0;
    float max_depth = 10.5 / max(transport, 1e-5);
    for (int i = 0; i < N && depth < max_depth; ++i) {
        float dist = t + 0.5 * ds;
        float qh = h + mu_local * dist;
        if (qh >= depth_m || qh <= 0.0) break;
        vec2 qxz = world_xz + light.xz * dist;
        depth += ds * sample_cloud_density_profile_world_cached(qxz, qh, zone_hft, cb_cache);
        t += ds;
        ds *= gr;
    }
    return exp(-transport * depth) * upper_t;
}

// Clamped 8-tap trilinear sample from the coarse 64x64x16 sub-region in SRC_SAMPLER
// (used for world-aligned coarse->fine seeding in pass 9; Iris image.* is GL_NEAREST).
void sample_coarse_img_trilinear(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment, out vec2 sky_h) {
#ifdef HAS_HW_CUSTOM_LINEAR
    vec2 uvw_xy = clamp(uv.xy * 64.0, 0.5, 63.5) * (1.0 / 128.0);
    float z0 = clamp(uv.z * 16.0, 0.5, 15.5) * (1.0 / 72.0);
    field = textureLod(tex, vec3(uvw_xy, z0), 0.0);
    moment = textureLod(tex, vec3(uvw_xy, z0 + float(CLOUD_MOMENT_Z_OFFSET) * (1.0 / 72.0)), 0.0);
    sky_h = textureLod(tex, vec3(uvw_xy, z0 + float(CLOUD_SKY_H_Z_OFFSET) * (1.0 / 72.0)), 0.0).xy;
#else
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
        vec4 f0 = mix(
            mix(texelFetch(tex, ivec3(x01.x, y01.x, z), 0), texelFetch(tex, ivec3(x01.y, y01.x, z), 0), f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, z), 0), texelFetch(tex, ivec3(x01.y, y01.y, z), 0), f.x),
            f.y
        );
        int mz = z + CLOUD_MOMENT_Z_OFFSET;
        vec4 m0 = mix(
            mix(texelFetch(tex, ivec3(x01.x, y01.x, mz), 0), texelFetch(tex, ivec3(x01.y, y01.x, mz), 0), f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, mz), 0), texelFetch(tex, ivec3(x01.y, y01.y, mz), 0), f.x),
            f.y
        );
        int sz = z + CLOUD_SKY_H_Z_OFFSET;
        vec2 sh0 = mix(
            mix(texelFetch(tex, ivec3(x01.x, y01.x, sz), 0).xy, texelFetch(tex, ivec3(x01.y, y01.x, sz), 0).xy, f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, sz), 0).xy, texelFetch(tex, ivec3(x01.y, y01.y, sz), 0).xy, f.x),
            f.y
        );
        field += wz * f0;
        moment += wz * m0;
        sky_h += wz * sh0;
    }
#endif
}

// Clamped exact nearest fetch for inner scatter march steps (skips moment & sky_h on empty voxels!).
void sample_coarse_clamped(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment, out vec2 sky_h) {
    ivec3 c = ivec3(
        clamp(ivec2(floor(uv.xy * 64.0)), ivec2(0), ivec2(63)),
        clamp(int(floor(uv.z * 16.0)), 0, 15)
    );
    field = texelFetch(tex, c, 0);
    if (field.a > 1e-6) {
        moment = texelFetch(tex, c + ivec3(0, 0, CLOUD_MOMENT_Z_OFFSET), 0);
        sky_h = texelFetch(tex, c + ivec3(0, 0, CLOUD_SKY_H_Z_OFFSET), 0).xy;
    } else {
        moment = vec4(0.0);
        sky_h = vec2(0.0);
    }
}

void store_voxel(ivec3 id, vec4 field, vec4 moment, vec2 sky_h) {
    imageStore(DEST_IMG, id, field);
    imageStore(DEST_IMG, id + ivec3(0, 0, CLOUD_MOMENT_Z_OFFSET), moment);
    imageStore(DEST_IMG, id + ivec3(0, 0, CLOUD_SKY_H_Z_OFFSET), vec4(sky_h, 0.0, 0.0));
}

float cloud_scatter_state_signature(float depth_m) {
    return dot(clouds_params.geometry, vec4(1.0, 0.01, 0.01, 0.001))
        + dot(clouds_params.low_shape, vec4(1.3, 2.7, 3.1, 1.9))
        + dot(clouds_params.convection, vec4(4.3, 5.1, 6.7, 2.3))
        + dot(clouds_params.organization, vec4(1.7, 2.9, 3.7, 4.1))
        + dot(clouds_params.optics, vec4(5.3, 6.1, 7.3, 8.9))
        + dot(clouds_params.high_and_rays, vec4(1.1, 2.1, 3.3, 4.7))
        + depth_m * 0.001;
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(id, GRID_SIZE))) return;

#if CLOUD_PASS >= 1
    // Skip entire 3D radiance cache rebuild on sub-tick frames where the world-
    // snapped grid, sun/moon direction, weather, and cloud shape are unchanged:
    // cloud_light_a_img persists (clear=false) and already holds the exact volume.
    if (cloud_state_meta.w > 0.5) return;
#endif

#if (CLOUD_PASS >= 1) && (CLOUD_PASS <= 6)
    // Temporal coarse amortization: on steady-state warm frames (cloud_state_meta.x > 0.5),
    // skip passes 1..6 so coarse runs 2 full 16-ray iterations/frame (pass 7..8, exact A<->B
    // ping-pong parity, identical steady-state equilibrium); cold-start / weather or sun jumps /
    // teleports automatically run all 8 passes.
    if (cloud_state_meta.x > 0.5) return;
#endif

    clouds_params = get_clouds_parameters();

    // Instant early-out on completely clear / upper-layers-only days (0% lower clouds)
    if (clouds_params.low_shape.y <= 0.001
        && clouds_params.convection.z <= 0.001
        && clouds_params.convection.y <= 0.02) {
#if CLOUD_PASS == 0
        if (id == ivec3(0)) {
            cloud_state_meta.w = 0.0;
        }
#elif CLOUD_PASS == 8
        if (id == ivec3(0)) {
            cloud_state_origin.w = 0.0;
            cloud_state_meta.w = 0.0;
        }
#endif
        return;
    }

    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    vec2 coarse_origin = cloud_coarse_origin(cam_xz);
    vec2 fine_origin = cloud_fine_origin(cam_xz);
    float depth_m = troposphere_scatter_depth();
    float z_pow = cloud_z_power(depth_m);

    vec3 light = active_light_direction();
    float transport = troposphere_extinction() * (1.0 - 0.8903) / (1.0 - SCATTER_G);
    vec3 uv = (vec3(id) + 0.5) / vec3(GRID_SIZE);

#if CLOUD_PASS <= 8
    vec2 world_xz = coarse_origin + (uv.xy - 0.5) * CLOUD_COARSE_EXTENT;
    float cell_xy = CLOUD_COARSE_CELL;
#else
    vec2 world_xz = fine_origin + (uv.xy - 0.5) * CLOUD_FINE_EXTENT;
    float cell_xy = CLOUD_FINE_CELL;
#endif
    float h = cloud_u_to_height(uv.z, depth_m, z_pow);
    float cell_z = cloud_dz_at_u(uv.z, depth_m, z_pow, float(GRID_SIZE.z));

#if CLOUD_PASS == 0
    // Exact change detection: skip rebuilding the persistent 3D radiance volume
    // on intermediate sub-tick frames (< 50 ms = 1 MC tick, < 0.6% of one 78 m
    // fine voxel cell) when grid origins, sun/moon dir, weather, and sliders match.
    float shape_sig = cloud_scatter_state_signature(depth_m);
    bool unchanged = (cloud_state_origin.w > 0.5)
        && all(equal(cloud_state_origin.xy, coarse_origin))
        && all(equal(cloud_state_fine.xy, fine_origin))
        && (dot(cloud_state_light.xyz, light) > 0.999995)
        && (abs(cloud_state_light.w - rainStrength) < 1e-4)
        && (abs(cloud_state_origin.z - depth_m) < 0.5)
        && (abs(cloud_state_meta.y - world_age) < 0.02)
        && (abs(cloud_state_meta.z - shape_sig) < 1e-3);
    if (unchanged) {
        if (id == ivec3(0)) {
            cloud_state_meta.w = 1.0;
        }
        return;
    }

    // Coarse 64x64x16 init with world-shifted warm-start from bufferObject.5
    ivec2 delta = ivec2(round((coarse_origin - cloud_state_origin.xy) / CLOUD_COARSE_CELL));
    bool warm = (cloud_state_origin.w > 0.5)
        && (dot(cloud_state_light.xyz, light) > 0.995)
        && (abs(cloud_state_light.w - rainStrength) < 0.05)
        && (abs(cloud_state_origin.z - depth_m) < max(80.0, 0.05 * depth_m))
        && (max(abs(delta.x), abs(delta.y)) <= 8);
    if (id == ivec3(0)) {
        cloud_state_meta.x = warm ? 1.0 : 0.0;
        cloud_state_meta.w = 0.0;
    }
    // Hoist 52 km mesoscale zone & 124 km sparse Cb cache once per voxel (reused across water box + beam march)
    vec3 zone_hft = sample_cloud_zone_hft_world(world_xz);
    float anvil = clouds_params.convection.y;
    vec4 cb_cache = (anvil > 0.02)
        ? clouds_storm_cell_cache(world_xz, anvil, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), 24000.0)
        : vec4(0.0);
    float water = sample_cell_water_world(world_xz, h, cell_xy, cell_z, zone_hft, cb_cache);
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0), vec2(0.0));
        return;
    }
    float b = compute_beam_world(world_xz, cam_xz, h, depth_m, light, transport, zone_hft, cb_cache);
    if (warm) {
        ivec2 prev_xy = id.xy + delta;
        if (all(greaterThanEqual(prev_xy, ivec2(0))) && all(lessThan(prev_xy, ivec2(64)))) {
            int p_idx = cloud_coarse_flat_idx(ivec3(prev_xy, id.z));
            vec4 cf, cm;
            cloud_unpack_fm(coarse_saved[p_idx], cf, cm);
            vec2 c_sh = unpackHalf2x16(coarse_sky_h[p_idx]);
            if (cf.a > 1e-6 && all(lessThan(abs(cf), vec4(1e4))) && all(lessThan(abs(cm), vec4(1e4)))) {
                float inv_a = water / cf.a;
                store_voxel(id, vec4(b * water, cf.y * inv_a, cf.z * inv_a, water), cm * inv_a, c_sh * inv_a);
                return;
            }
        }
    }
    // Conservative two-stream cold-start seed
    float overcast = scatter_overcast_factor();
    float init_ms = mix(mix(0.30, 0.80, uv.z), mix(0.48, 1.15, uv.z), overcast) * mix(0.42, 1.10, max0(light.y));
    float init_sz = mix(0.24, 0.66, uv.z);
    float init_sh = mix(0.08, 0.14, uv.z) * (1.0 - 0.55 * overcast);
    store_voxel(id, vec4(b, init_ms, init_sz, 1.0) * water, vec4(0.0), vec2(init_sh) * water);

#elif CLOUD_PASS == 9
    // Fine 96x96x24 init: compute fine beam and world-aligned trilinear seed from coarse in A
    vec3 zone_hft = sample_cloud_zone_hft_world(world_xz);
    float anvil = clouds_params.convection.y;
    vec4 cb_cache = (anvil > 0.02)
        ? clouds_storm_cell_cache(world_xz, anvil, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), 24000.0)
        : vec4(0.0);
    float water = sample_cell_water_world(world_xz, h, cell_xy, cell_z, zone_hft, cb_cache);
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0), vec2(0.0));
        return;
    }
    float b = compute_beam_world(world_xz, cam_xz, h, depth_m, light, transport, zone_hft, cb_cache);
    vec3 coarse_uv = vec3(
        (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5,
        uv.z
    );
    vec4 cf, cm;
    vec2 c_sh;
    sample_coarse_img_trilinear(SRC_SAMPLER, coarse_uv, cf, cm, c_sh);
    if (cf.a > 1e-6) {
        float inv_a = water / cf.a;
        store_voxel(id, vec4(b * water, cf.y * inv_a, cf.z * inv_a, water), cm * inv_a, c_sh * inv_a);
    } else {
        float overcast = scatter_overcast_factor();
        float init_ms = mix(mix(0.30, 0.80, uv.z), mix(0.48, 1.15, uv.z), overcast) * mix(0.42, 1.10, max0(light.y));
        float init_sz = mix(0.24, 0.66, uv.z);
        float init_sh = mix(0.08, 0.14, uv.z) * (1.0 - 0.55 * overcast);
        store_voxel(id, vec4(b, init_ms, init_sz, 1.0) * water, vec4(0.0), vec2(init_sh) * water);
    }

#else
    // Scattering iteration (coarse passes 1..8, fine passes 10..12)
#if CLOUD_PASS == 8
    if (id == ivec3(0)) {
        cloud_state_light = vec4(light, rainStrength);
        cloud_state_origin = vec4(coarse_origin, depth_m, 1.0);
        cloud_state_fine = vec4(fine_origin, z_pow, float(frameCounter));
        cloud_state_meta = vec4(0.0, world_age, cloud_scatter_state_signature(depth_m), 0.0);
    }
#endif
    vec4 self = texelFetch(SRC_SAMPLER, id, 0);
    float water = self.a;
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0), vec2(0.0));
#if CLOUD_PASS == 8
        int flat_idx = cloud_coarse_flat_idx(id);
        coarse_saved[flat_idx] = uvec4(0u);
        coarse_sky_h[flat_idx] = 0u;
#endif
        return;
    }
    vec2 self_sh = texelFetch(SRC_SAMPLER, id + ivec3(0, 0, CLOUD_SKY_H_Z_OFFSET), 0).xy;
    float solar = self.x;

#if CLOUD_PASS <= 8
    const int RAYS = 16;
    const int MARCH_STEPS = 9;
    const float STEP_GROWTH = 1.58;
    const int ITER = CLOUD_PASS;
    float base_step = min(CLOUD_COARSE_CELL * 0.70, max(cell_z * 1.8, 200.0));
#elif CLOUD_PASS == 12
    const int RAYS = 16;
    const int MARCH_STEPS = 9;
    const float STEP_GROWTH = 1.60;
    const int ITER = CLOUD_PASS;
    float base_step = max(CLOUD_FINE_CELL, depth_m * 0.045);
#else
    const int RAYS = 8;
    const int MARCH_STEPS = 9;
    const float STEP_GROWTH = 1.60;
    const int ITER = CLOUD_PASS;
    float base_step = max(CLOUD_FINE_CELL, depth_m * 0.045);
#endif

    uint vhash = uint(id.x) * 73856093u ^ uint(id.y) * 19349663u ^ uint(id.z) * 83492791u;
    float a_off = (float(vhash & 63u) * (1.0 / 64.0) + 0.38196601 * float(ITER)) * tau;
    float inv_depth = 1.0 / max(depth_m, 1.0);
    float inv_z_pow = 1.0 / z_pow;
    bool lin_z = (z_pow <= 1.001);
    float light_hl = length(light.xz);
    vec2 light_h = (light_hl > 1e-4) ? (light.xz / light_hl) : vec2(1.0, 0.0);
#if CLOUD_PASS > 8
    vec2 base_fc = vec2(id.xy) + 0.5;
    const float inv_fine_cell = 1.0 / CLOUD_FINE_CELL;
#endif

    vec4 flux = vec4(0.0);
    float total_sun = 0.0;
    vec3 total_sky = vec3(0.0); // (sky_zen, sky_fwd, sky_back)
    for (int j = 0; j < RAYS; ++j) {
        float a = float(j) * 2.39996323 + a_off;
        float z = (float(j) + 0.5) * (2.0 / float(RAYS)) - 1.0;
        float r_xy = sqrt(max(0.0, 1.0 - z * z));
        // dir.xy = horizontal (world x, world z), dir.z = vertical (world y)
        vec3 dir = vec3(vec2(cos(a), sin(a)) * r_xy, z);
        float phase = henyey_greenstein_phase_safe(dot(dir, light.xzy), SCATTER_G) / isotropic_phase;
#if CLOUD_PASS > 8
        vec2 step_fc = dir.xy * inv_fine_cell;
#endif
        float t = 0.0;
        float ds = base_step;
        float tr = 1.0;
        float sum_sun = 0.0;
        vec3 sum_sky = vec3(0.0);
        int exit_type = 0; // 0: steps exhausted, 1: top sky, -1: bottom ground, 2: horiz edge
        bool last_in_cloud = false;
        for (int k = 0; k < MARCH_STEPS && tr > 0.015; ++k) {
            float dist = t + 0.5 * ds;
            float qh = h + dir.z * dist;
            if (qh >= depth_m) {
                exit_type = 1;
                break;
            }
            if (qh <= 0.0) {
                exit_type = -1;
                break;
            }
            float hc = clamp(qh * inv_depth, 0.0, 1.0);
            float quz = lin_z ? hc : exp2(log2(max(hc, 1e-6)) * inv_z_pow);
            vec4 src, m;
            vec2 sh;
#if CLOUD_PASS <= 8
            vec2 qxz = world_xz + dir.xy * dist;
            vec2 cuv = (qxz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
            if (any(lessThan(cuv, vec2(0.0))) || any(greaterThan(cuv, vec2(1.0)))) {
                exit_type = 2;
                break;
            }
            sample_coarse_clamped(SRC_SAMPLER, vec3(cuv, quz), src, m, sh);
#else
            vec2 fc = base_fc + step_fc * dist;
            if (all(greaterThanEqual(fc, vec2(0.0))) && all(lessThan(fc, vec2(CLOUD_FINE_SIZE.xy)))) {
                ivec3 c = ivec3(
                    clamp(ivec2(floor(fc)), ivec2(0), CLOUD_FINE_SIZE.xy - 1),
                    clamp(int(floor(quz * float(CLOUD_FINE_SIZE.z))), 0, CLOUD_FINE_SIZE.z - 1)
                );
                src = texelFetch(SRC_SAMPLER, c, 0);
                if (src.a > 1e-6) {
                    m = texelFetch(SRC_SAMPLER, c + ivec3(0, 0, CLOUD_MOMENT_Z_OFFSET), 0);
                    sh = texelFetch(SRC_SAMPLER, c + ivec3(0, 0, CLOUD_SKY_H_Z_OFFSET), 0).xy;
                } else {
                    m = vec4(0.0);
                    sh = vec2(0.0);
                }
            } else {
                vec2 qxz = world_xz + dir.xy * dist;
                vec2 cuv = (qxz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
                if (any(lessThan(cuv, vec2(0.0))) || any(greaterThan(cuv, vec2(1.0)))) {
                    exit_type = 2;
                    break;
                }
                sample_coarse_ssbo_nearest(vec3(cuv, quz), src, m, sh);
            }
#endif
            last_in_cloud = (src.a > 1e-4);
            if (src.a > 1e-6) {
                float stop = exp(-src.a * transport * ds);
                float inv_sa = 1.0 / src.a;
                float sun_s = max0(src.x * phase + src.y + dot(dir, m.xyz)) * inv_sa;
                vec3 sky_raw = max0(vec3(src.z, sh.x, sh.y));
                float sky_sum = sky_raw.x + sky_raw.y + sky_raw.z;
                float sky_dir = clamp(sky_sum + dir.z * m.w, 0.0, src.a);
                vec3 sky_s = (sky_sum > 1e-6) ? (sky_raw * (sky_dir / sky_sum) * inv_sa) : vec3(0.0);
                float step_w = tr * (1.0 - stop);
                sum_sun += step_w * sun_s;
                sum_sky += step_w * sky_s;
                tr *= stop;
            }
            t += ds;
            ds *= STEP_GROWTH;
        }
        if (tr > 1e-4) {
            // Exact partition-of-unity 3-lobe sky escape weights matching atmosphere_cloud_sky_lobes:
            // bz (zenith) + bf (solar horizon) + bb (anti-solar horizon) == 1.0
            float bz = z * z;
            float bh = 1.0 - bz;
            vec2 dh = (r_xy > 1e-4) ? (dir.xy / r_xy) : light_h;
            float bf = bh * smoothstep(-0.25, 0.25, dot(dh, light_h));
            vec3 sky_lobe = vec3(bz, bf, bh - bf);

            if (exit_type == 1) {
                sum_sky += tr * sky_lobe;
            } else if (exit_type == -1) {
                sum_sky += tr * smoothstep(-0.08, 0.08, z) * sky_lobe;
            } else {
                float sky_wrap = smoothstep(-0.04, 0.04, z);
                if (!last_in_cloud) {
                    sum_sky += tr * sky_wrap * sky_lobe;
                } else {
                    float inv_w = 1.0 / max(water, 1e-6);
                    float self_sun = max0(self.x * phase + self.y) * inv_w;
                    vec3 self_sky = max0(vec3(self.z, self_sh.x, self_sh.y)) * inv_w;
                    float closure_w = (exit_type == 0) ? 0.96 : 0.92;
                    sum_sun += tr * closure_w * self_sun;
                    sum_sky += tr * mix(sky_wrap * sky_lobe, self_sky, closure_w);
                }
            }
        }
        total_sun += sum_sun;
        total_sky += sum_sky;
        flux += vec4(dir * sum_sun, z * (sum_sky.x + sum_sky.y + sum_sky.z));
    }

    float inv_rays = 1.0 / float(RAYS);
    vec4 out_f = vec4(solar, water * total_sun * inv_rays, water * total_sky.x * inv_rays, water);
    vec4 out_m = 3.0 * SCATTER_G * water * flux * inv_rays;
    vec2 out_sh = water * total_sky.yz * inv_rays;

    // Exact P1 realizability bound (|m| <= 0.95 * E0): guarantees non-negative directional
    // radiance everywhere on the sphere so max0() never clips negative lobes or creates energy
    // across warm-start iterations in deep storms.
    float m_sun_len = length(out_m.xyz);
    float m_sun_cap = 0.95 * out_f.y;
    if (m_sun_len > m_sun_cap) {
        out_m.xyz *= m_sun_cap / max(m_sun_len, 1e-6);
    }
    float sky_cap = 0.95 * (out_f.z + out_sh.x + out_sh.y);
    out_m.w = clamp(out_m.w, -sky_cap, sky_cap);

    store_voxel(id, out_f, out_m, out_sh);

#if CLOUD_PASS == 8
    int flat_idx = cloud_coarse_flat_idx(id);
    coarse_saved[flat_idx] = cloud_pack_fm(out_f, out_m);
    coarse_sky_h[flat_idx] = packHalf2x16(out_sh);
#endif
#endif
}
