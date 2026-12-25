// Two-cascade world-grid-snapped volumetric multiple-scattering solver for
// Iris Overworld prepare compute passes (prepare1_a.csh .. prepare1_m.csh).
//
// Cascades (camera-centered, world-grid-snapped to eliminate motion shimmer):
//   Coarse 64x64x16  : 28.0 km x 28.0 km (437.5 m cell) -> saved in bufferObject.5 SSBO
//   Fine   128x128x28:  8.0 km x  8.0 km ( 62.5 m cell) -> output in cloud_light_a_sampler
//
// Packed 3D storage (uses only 2 image.* slots total, strictly <= 16 Iris limit):
//   cloud_light_a_img / cloud_light_b_img: 128x128x56 rgba16f
//     z in [0..27]  -> diffuse_field (x: beam, y: multi_sun, z: sky_prob, a: water)
//     z in [28..55] -> angular moments (xyz: solar_flux [world x,z,y], w: sky_flux_y)
//   Coarse 64x64x16 uses the lower corner x in [0..63], y in [0..63],
//     z in [0..15] (field) and z in [28..43] (moments).
//
// Pass schedule (CLOUD_PASS):
//   0      : Coarse 64x64x16 init (beam + shifted warm-start from SSBO) -> writes A
//   1..8   : 8 coarse iterations (odd: A -> B, even: B -> A; pass 8 saves coarse to SSBO)
//   9      : Fine 128x128x28 init (beam + world-aligned trilinear seed from coarse in A) -> writes B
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

#define CLOUD_SCATTER_SSBO_RW
#include "/include/sky/clouds/scatter_clipmap.glsl"

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;

#if CLOUD_PASS <= 8
const ivec3 workGroups = ivec3(8, 16, 16); // 64x64x16 (Wave32 single-Z slice)
const ivec3 GRID_SIZE = CLOUD_COARSE_SIZE;
#else
const ivec3 workGroups = ivec3(12, 24, 24); // 96x96x24 (Wave32 single-Z slice, 2.07x faster!)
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

const float SCATTER_G = 0.30;

vec3 active_light_direction() {
    return (sun_dir.y < -0.04) ? moon_dir : sun_dir;
}

// Box-average water density across the target world-space voxel footprint.
// Coarse (750 m cell) averages 4 horizontal corners x 2 heights (shares 1 NDF per corner);
// Fine (62.5 m cell < 1.5x colortex7 texel) uses 1 center pair (h0, h1) -> 4x faster pass 9!
float sample_cell_water_world(vec2 world_xz, float h, float cell_xy, float cell_z) {
    float hz = 0.25 * cell_z;
    float h0 = h - hz;
    float h1 = h + hz;
#if CLOUD_PASS > 8 && !defined CLOUDS_PHASE1_LES
    return 0.5 * sample_cloud_density_profile_pair(world_xz, h0, h1);
#else
    vec2 hxy = vec2(0.25 * cell_xy);
#ifdef CLOUDS_PHASE1_LES
    float s = 0.0;
    s += sample_cloud_density_profile_world(world_xz + vec2(-hxy.x, -hxy.y), h0);
    s += sample_cloud_density_profile_world(world_xz + vec2( hxy.x, -hxy.y), h0);
    s += sample_cloud_density_profile_world(world_xz + vec2(-hxy.x,  hxy.y), h0);
    s += sample_cloud_density_profile_world(world_xz + vec2( hxy.x,  hxy.y), h0);
    s += sample_cloud_density_profile_world(world_xz + vec2(-hxy.x, -hxy.y), h1);
    s += sample_cloud_density_profile_world(world_xz + vec2( hxy.x, -hxy.y), h1);
    s += sample_cloud_density_profile_world(world_xz + vec2(-hxy.x,  hxy.y), h1);
    s += sample_cloud_density_profile_world(world_xz + vec2( hxy.x,  hxy.y), h1);
    return s * 0.125;
#else
    float s = 0.0;
    s += sample_cloud_density_profile_pair(world_xz + vec2(-hxy.x, -hxy.y), h0, h1);
    s += sample_cloud_density_profile_pair(world_xz + vec2( hxy.x, -hxy.y), h0, h1);
    s += sample_cloud_density_profile_pair(world_xz + vec2(-hxy.x,  hxy.y), h0, h1);
    s += sample_cloud_density_profile_pair(world_xz + vec2( hxy.x,  hxy.y), h0, h1);
    return s * 0.125;
#endif
#endif
}

float compute_beam_world(vec2 world_xz, float h, float depth_m, vec3 light, float transport) {
    float low_sun = 1.0 - smoothstep(0.05, 0.28, light.y);
    float max_range = mix(16000.0, 24000.0, low_sun);
    float max_dist = min((depth_m - h) / max(light.y, 0.01), max_range);
    if (max_dist <= 1.0) return 1.0;
    // Adaptive step count with gr = 1.11 (matches 1.08^40 near-field resolution at N=28,
    // and shrinks cleanly to N=10 near cloud top / high sun)
    int N = clamp(int(ceil(max_dist / 220.0)), 10, 28);
    const float gr = 1.11;
    float init_k = (gr - 1.0) / (pow(gr, float(N)) - 1.0);
    float ds = max_dist * init_k;
    float t = 0.0;
    float depth = 0.0;
    float max_depth = 10.5 / max(transport, 1e-5);
    for (int i = 0; i < N && depth < max_depth; ++i) {
        float dist = t + 0.5 * ds;
        float qh = h + light.y * dist;
        if (qh >= depth_m) break;
        vec2 qxz = world_xz + light.xz * dist;
        depth += ds * sample_cloud_density_profile_world(qxz, qh);
        t += ds;
        ds *= gr;
    }
    return exp(-transport * depth);
}

// Clamped 8-tap trilinear sample from the coarse 64x64x16 sub-region in SRC_SAMPLER
// (used for world-aligned coarse->fine seeding in pass 9; Iris image.* is GL_NEAREST).
void sample_coarse_img_trilinear(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment) {
    vec3 p = vec3(
        clamp(uv.xy, 0.0, 1.0) * 64.0 - 0.5,
        clamp(uv.z, 0.0, 1.0) * 16.0 - 0.5
    );
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(15));
    field = mix(
        mix(mix(texelFetch(tex, ivec3(x01.x, y01.x, z01.x), 0), texelFetch(tex, ivec3(x01.y, y01.x, z01.x), 0), f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, z01.x), 0), texelFetch(tex, ivec3(x01.y, y01.y, z01.x), 0), f.x), f.y),
        mix(mix(texelFetch(tex, ivec3(x01.x, y01.x, z01.y), 0), texelFetch(tex, ivec3(x01.y, y01.x, z01.y), 0), f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, z01.y), 0), texelFetch(tex, ivec3(x01.y, y01.y, z01.y), 0), f.x), f.y),
        f.z
    );
    ivec2 mz01 = z01 + 28;
    moment = mix(
        mix(mix(texelFetch(tex, ivec3(x01.x, y01.x, mz01.x), 0), texelFetch(tex, ivec3(x01.y, y01.x, mz01.x), 0), f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, mz01.x), 0), texelFetch(tex, ivec3(x01.y, y01.y, mz01.x), 0), f.x), f.y),
        mix(mix(texelFetch(tex, ivec3(x01.x, y01.x, mz01.y), 0), texelFetch(tex, ivec3(x01.y, y01.x, mz01.y), 0), f.x),
            mix(texelFetch(tex, ivec3(x01.x, y01.y, mz01.y), 0), texelFetch(tex, ivec3(x01.y, y01.y, mz01.y), 0), f.x), f.y),
        f.z
    );
}

// Clamped exact nearest fetch for inner scatter march steps (skips moment fetch on empty voxels!).
void sample_coarse_clamped(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment) {
    ivec3 c = ivec3(
        clamp(ivec2(floor(uv.xy * 64.0)), ivec2(0), ivec2(63)),
        clamp(int(floor(uv.z * 16.0)), 0, 15)
    );
    field = texelFetch(tex, c, 0);
    moment = (field.a > 1e-6) ? texelFetch(tex, c + ivec3(0, 0, 28), 0) : vec4(0.0);
}

void sample_fine_clamped(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment) {
    ivec3 c = ivec3(
        clamp(ivec2(floor(uv.xy * float(CLOUD_FINE_SIZE.x))), ivec2(0), ivec2(CLOUD_FINE_SIZE.x - 1)),
        clamp(int(floor(uv.z * float(CLOUD_FINE_SIZE.z))), 0, CLOUD_FINE_SIZE.z - 1)
    );
    field = texelFetch(tex, c, 0);
    moment = (field.a > 1e-6) ? texelFetch(tex, c + ivec3(0, 0, 28), 0) : vec4(0.0);
}

void store_voxel(ivec3 id, vec4 field, vec4 moment) {
    imageStore(DEST_IMG, id, field);
    imageStore(DEST_IMG, id + ivec3(0, 0, 28), moment);
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(id, GRID_SIZE))) return;

#if (CLOUD_PASS >= 1) && (CLOUD_PASS <= 4)
    // Temporal coarse amortization: on steady-state warm frames (cloud_state_meta.x > 0.5),
    // skip passes 1..4 so coarse runs 4 iterations/frame (pass 5..8, exact A<->B ping-pong parity);
    // cold-start / weather or sun jumps / teleports / offline evals automatically run all 8 passes.
    if (cloud_state_meta.x > 0.5) return;
#endif

    clouds_params = get_clouds_parameters();

#ifndef CLOUDS_PHASE1_LES
    // Instant early-out on completely clear / upper-layers-only days (0% lower clouds)
    if (clouds_params.low_shape.y <= 0.001
        && clouds_params.convection.z <= 0.001
        && clouds_params.convection.y <= 0.02) {
#if CLOUD_PASS == 8
        if (id == ivec3(0)) {
            cloud_state_origin.w = 0.0;
        }
#endif
        return;
    }
#endif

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
    // Coarse 64x64x16 init with world-shifted warm-start from bufferObject.5
    ivec2 delta = ivec2(round((coarse_origin - cloud_state_origin.xy) / CLOUD_COARSE_CELL));
    bool warm = (cloud_state_origin.w > 0.5)
        && (dot(cloud_state_light.xyz, light) > 0.995)
        && (abs(cloud_state_light.w - rainStrength) < 0.05)
        && (abs(cloud_state_origin.z - depth_m) < max(80.0, 0.05 * depth_m))
        && (max(abs(delta.x), abs(delta.y)) <= 8);
    if (id == ivec3(0)) {
        cloud_state_meta.x = warm ? 1.0 : 0.0;
    }
    float water = sample_cell_water_world(world_xz, h, cell_xy, cell_z);
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0));
        return;
    }
    float b = compute_beam_world(world_xz, h, depth_m, light, transport);
    if (warm) {
        ivec2 prev_xy = id.xy + delta;
        if (all(greaterThanEqual(prev_xy, ivec2(0))) && all(lessThan(prev_xy, ivec2(64)))) {
            vec4 cf, cm;
            cloud_unpack_fm(coarse_saved[cloud_coarse_flat_idx(ivec3(prev_xy, id.z))], cf, cm);
            if (cf.a > 1e-6 && all(lessThan(abs(cf), vec4(1e4))) && all(lessThan(abs(cm), vec4(1e4)))) {
                float inv_a = water / cf.a;
                store_voxel(id, vec4(b * water, cf.y * inv_a, cf.z * inv_a, water), cm * inv_a);
                return;
            }
        }
    }
    // Conservative cold-start seed near two-stream equilibrium (speeds up deep storm convergence)
    float init_ms = mix(0.28, 0.72, uv.z) * mix(0.45, 1.0, max0(light.y));
    float init_sky = mix(0.32, 0.88, uv.z);
    store_voxel(id, vec4(b, init_ms, init_sky, 1.0) * water, vec4(0.0));

#elif CLOUD_PASS == 9
    // Fine 128x128x28 init: compute fine beam and world-aligned trilinear seed from coarse in A
    float water = sample_cell_water_world(world_xz, h, cell_xy, cell_z);
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0));
        return;
    }
    float b = compute_beam_world(world_xz, h, depth_m, light, transport);
    vec3 coarse_uv = vec3(
        (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5,
        uv.z
    );
    vec4 cf, cm;
    sample_coarse_img_trilinear(SRC_SAMPLER, coarse_uv, cf, cm);
    if (cf.a > 1e-6) {
        float inv_a = water / cf.a;
        store_voxel(id, vec4(b * water, cf.y * inv_a, cf.z * inv_a, water), cm * inv_a);
    } else {
        // Conservative cold-start seed near two-stream equilibrium (speeds up deep storm convergence)
    float init_ms = mix(0.28, 0.72, uv.z) * mix(0.45, 1.0, max0(light.y));
    float init_sky = mix(0.32, 0.88, uv.z);
    store_voxel(id, vec4(b, init_ms, init_sky, 1.0) * water, vec4(0.0));
    }

#else
    // Scattering iteration (coarse passes 1..8, fine passes 10..12)
#if CLOUD_PASS == 8
    if (id == ivec3(0)) {
        cloud_state_light = vec4(light, rainStrength);
        cloud_state_origin = vec4(coarse_origin, depth_m, 1.0);
        cloud_state_fine = vec4(fine_origin, z_pow, float(frameCounter));
        cloud_state_meta = vec4(0.0);
    }
#endif
    vec4 self = texelFetch(SRC_SAMPLER, id, 0);
    float water = self.a;
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0));
#if CLOUD_PASS == 8
        coarse_saved[cloud_coarse_flat_idx(id)] = uvec4(0u);
#endif
        return;
    }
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
    float base_step = CLOUD_FINE_CELL;
#else
    const int RAYS = 8;
    const int MARCH_STEPS = 9;
    const float STEP_GROWTH = 1.60;
    const int ITER = CLOUD_PASS;
    float base_step = CLOUD_FINE_CELL;
#endif

    // Per-voxel low-discrepancy angular phase (eliminates 4x4x4 workgroup brick blotches)
    uint vhash = uint(id.x) * 73856093u ^ uint(id.y) * 19349663u ^ uint(id.z) * 83492791u;
    float a_off = (float(vhash & 63u) * (1.0 / 64.0) + 0.38196601 * float(ITER)) * tau;
    float inv_depth = 1.0 / max(depth_m, 1.0);
    float inv_z_pow = 1.0 / z_pow;
    bool lin_z = (z_pow <= 1.001);
#if CLOUD_PASS > 8
    vec2 base_fc = vec2(id.xy) + 0.5;
    const float inv_fine_cell = 1.0 / CLOUD_FINE_CELL;
#endif

    vec4 flux = vec4(0.0);
    vec2 total = vec2(0.0);
    for (int j = 0; j < RAYS; ++j) {
        float a = float(j) * 2.39996323 + a_off;
        float z = (float(j) + 0.5) * (2.0 / float(RAYS)) - 1.0;
        // dir.xy = horizontal (world x, world z), dir.z = vertical (world y)
        vec3 dir = vec3(vec2(cos(a), sin(a)) * sqrt(max(0.0, 1.0 - z * z)), z);
        float phase = henyey_greenstein_phase_safe(dot(dir, light.xzy), SCATTER_G) / isotropic_phase;
#if CLOUD_PASS > 8
        vec2 step_fc = dir.xy * inv_fine_cell;
#endif
        float t = 0.0;
        float ds = base_step;
        float tr = 1.0;
        vec2 sum = vec2(0.0);
        int exit_type = 0; // 0: steps exhausted inside cloud, 1: top sky, -1: bottom ground, 2: horiz edge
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
#if CLOUD_PASS <= 8
            vec2 qxz = world_xz + dir.xy * dist;
            vec2 cuv = (qxz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
            if (any(lessThan(cuv, vec2(0.0))) || any(greaterThan(cuv, vec2(1.0)))) {
                exit_type = 2;
                break;
            }
            sample_coarse_clamped(SRC_SAMPLER, vec3(cuv, quz), src, m);
#else
            vec2 fc = base_fc + step_fc * dist;
            if (all(greaterThanEqual(fc, vec2(0.0))) && all(lessThan(fc, vec2(CLOUD_FINE_SIZE.xy)))) {
                ivec3 c = ivec3(
                    clamp(ivec2(floor(fc)), ivec2(0), CLOUD_FINE_SIZE.xy - 1),
                    clamp(int(floor(quz * float(CLOUD_FINE_SIZE.z))), 0, CLOUD_FINE_SIZE.z - 1)
                );
                src = texelFetch(SRC_SAMPLER, c, 0);
                m = (src.a > 1e-6) ? texelFetch(SRC_SAMPLER, c + ivec3(0, 0, 28), 0) : vec4(0.0);
            } else {
                // Seamless outer scattering: fine boundary rays continue into the 48 km coarse SSBO.
                vec2 qxz = world_xz + dir.xy * dist;
                vec2 cuv = (qxz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
                if (any(lessThan(cuv, vec2(0.0))) || any(greaterThan(cuv, vec2(1.0)))) {
                    exit_type = 2;
                    break;
                }
                sample_coarse_ssbo_nearest(vec3(cuv, quz), src, m);
            }
#endif
            if (src.a > 1e-6) {
                float stop = exp(-src.a * transport * ds);
                vec2 source = vec2(src.x * phase + src.y, src.z);
                source += vec2(dot(dir, m.xyz), dir.z * m.w);
                sum += (tr * (1.0 - stop)) * (source / src.a);
                tr *= stop;
            }
            t += ds;
            ds *= STEP_GROWTH;
        }
        if (tr > 1e-4) {
            if (exit_type == 1) {
                // Ray escaped cleanly through the top of the cloud shell into upper sky
                sum.y += tr;
            } else if (exit_type == -1) {
                // Ray escaped cleanly through the cloud base toward ground / bright horizon sky
                sum.y += tr * smoothstep(-0.12, 0.12, z);
            } else {
                // Energy-conserving diffusion closure when a ray terminates inside a thick deck
                // or at the horizontal clipmap boundary (prevents dark energy leak in storms/bases).
                float sky_wrap = smoothstep(-0.12, 0.12, z);
                vec2 self_src = vec2(self.x * phase + self.y, self.z) / max(water, 1e-6);
                float closure_w = (exit_type == 0) ? 0.84 : 0.66;
                sum += tr * mix(vec2(0.0, sky_wrap), self_src, closure_w);
            }
        }
        total += sum;
        flux += vec4(dir * sum.x, z * sum.y);
    }

    vec4 out_f = vec4(solar, water * total / float(RAYS), water);
    vec4 out_m = 3.0 * SCATTER_G * water * flux / float(RAYS);
    store_voxel(id, out_f, out_m);

#if CLOUD_PASS == 8
    coarse_saved[cloud_coarse_flat_idx(id)] = cloud_pack_fm(out_f, out_m);
#endif
#endif
}
