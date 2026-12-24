// Two-grid (64x64x16 -> 128x128x28) volumetric multiple-scattering solver for
// Iris Overworld prepare compute passes (prepare_a.csh .. prepare_m.csh).
//
// Packed 3D storage (uses only 2 image.* slots total, strictly <= 16 Iris limit):
//   cloud_light_a_img / cloud_light_b_img: 128x128x56 rgba16f
//     z in [0..27]  -> diffuse_field (x: beam, y: multi_sun, z: sky_prob, a: water)
//     z in [28..55] -> angular moments (xyz: solar_flux, w: sky_flux_z)
//   Coarse 64x64x16 uses the lower corner x in [0..63], y in [0..63],
//     z in [0..15] (field) and z in [28..43] (moments).
//   bufferObject.5 stores the converged coarse 64x64x16 field+moment across frames
//   (packHalf2x16, ~1.05 MiB) for instant warm-start convergence to 16+ bounces.
//
// Pass schedule (CLOUD_PASS):
//   0      : Coarse 64x64x16 init (beam + warm-start from SSBO) -> writes A
//   1..8   : 8 coarse iterations (odd: A -> B, even: B -> A; pass 8 saves coarse to SSBO)
//   9      : Fine 128x128x28 init (beam + seed from coarse in A) -> writes B
//   10     : Fine iter 1 (8 rays): B -> A
//   11     : Fine iter 2 (8 rays): A -> B
//   12     : Fine iter 3 (16 rays): B -> A (final output in cloud_light_a_sampler!)

#include "/include/global.glsl"
#include "/include/utility/camera_motion.glsl"
#include "/include/utility/phase_functions.glsl"
#include "/include/sky/clouds/parameters.glsl"
#include "/include/sky/clouds/density.glsl"

uniform vec3 sun_dir;
uniform vec3 moon_dir;
uniform int frameCounter;
uniform float world_age;
uniform float rainStrength;

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

#if CLOUD_PASS <= 8
const ivec3 workGroups = ivec3(16, 16, 4); // 64x64x16
const ivec3 GRID_SIZE = ivec3(64, 64, 16);
#else
const ivec3 workGroups = ivec3(32, 32, 7); // 128x128x28
const ivec3 GRID_SIZE = ivec3(128, 128, 28);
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

// Persistent coarse state in bufferObject.5 (1,048,640 bytes < 1,100,000)
layout(std430, binding = 5) buffer CloudScatterState {
    vec4 prev_sun_and_age; // xyz = active_light_dir, w = rainStrength
    vec4 prev_origin;      // xy = camera_world_xz (unused in Phase 1 periodic), z = frameCounter, w = valid
    uvec4 coarse_saved[65536]; // xy = packHalf2x16(field), zw = packHalf2x16(moment)
};

const float SCATTER_G = 0.30;

uvec4 pack_fm(vec4 f, vec4 m) {
    return uvec4(
        packHalf2x16(f.xy), packHalf2x16(f.zw),
        packHalf2x16(m.xy), packHalf2x16(m.zw)
    );
}

void unpack_fm(uvec4 p, out vec4 f, out vec4 m) {
    f = vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
    m = vec4(unpackHalf2x16(p.z), unpackHalf2x16(p.w));
}

int coarse_flat_idx(ivec3 id) {
    return id.x + id.y * 64 + id.z * 4096;
}

vec3 active_light_direction() {
    return (sun_dir.y < -0.04) ? moon_dir : sun_dir;
}

// Sample density at normalized tile UV (Phase 1 periodic LES volume).
float sample_water_uv(vec3 uv) {
    if (uv.z <= 0.0 || uv.z >= 1.0) return 0.0;
    return textureLod(les_water_tex, vec3(fract(uv.xy), uv.z), 0.0).r;
}

// Box-average water density matching the target voxel footprint.
float sample_cell_water(vec3 uv, ivec3 gsize) {
    vec3 step_uv = 0.25 / vec3(gsize);
    float s = 0.0;
    s += sample_water_uv(uv + vec3(-step_uv.x, -step_uv.y, -step_uv.z));
    s += sample_water_uv(uv + vec3( step_uv.x, -step_uv.y, -step_uv.z));
    s += sample_water_uv(uv + vec3(-step_uv.x,  step_uv.y, -step_uv.z));
    s += sample_water_uv(uv + vec3( step_uv.x,  step_uv.y, -step_uv.z));
    s += sample_water_uv(uv + vec3(-step_uv.x, -step_uv.y,  step_uv.z));
    s += sample_water_uv(uv + vec3( step_uv.x, -step_uv.y,  step_uv.z));
    s += sample_water_uv(uv + vec3(-step_uv.x,  step_uv.y,  step_uv.z));
    s += sample_water_uv(uv + vec3( step_uv.x,  step_uv.y,  step_uv.z));
    return s * 0.125;
}

float compute_beam(vec3 uv, vec3 light, float transport) {
    float depth_m = troposphere_max_depth();
    vec3 inv_extent = vec3(1.0 / les_tile_extent, 1.0 / les_tile_extent, 1.0 / depth_m);
    vec3 delta = light.xzy * inv_extent;
    float max_dist = min((1.0 - uv.z) * depth_m / max(light.y, 0.01), 16000.0);
    const int N = 40;
    const float gr = 1.08;
    const float init_k = (gr - 1.0) / (21.7245215 - 1.0); // 1.08^40
    float ds = max_dist * init_k;
    float t = 0.0;
    float depth = 0.0;
    float max_depth = 10.5 / max(transport, 1e-5);
    for (int i = 0; i < N && depth < max_depth; ++i) {
        vec3 q = uv + delta * (t + 0.5 * ds);
        if (q.z >= 1.0) break;
        depth += ds * sample_water_uv(q);
        t += ds;
        ds *= gr;
    }
    return exp(-transport * depth);
}

// Exact 8-tap trilinear sample from the coarse 64x64x16 sub-region (used for
// coarse->fine seeding in pass 9; Iris custom images use GL_NEAREST).
void sample_coarse_trilinear(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment) {
    vec3 p = vec3(fract(uv.xy) * 64.0 - 0.5, clamp(uv.z, 0.0, 1.0) * 16.0 - 0.5);
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = ivec2(i0.x & 63, (i0.x + 1) & 63);
    ivec2 y01 = ivec2(i0.y & 63, (i0.y + 1) & 63);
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

// Fast exact nearest fetch with periodic XY wrap for inner scatter march steps.
void sample_coarse_hw(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment) {
    ivec3 c = ivec3(ivec2(floor(fract(uv.xy) * 64.0)) & 63, clamp(int(floor(uv.z * 16.0)), 0, 15));
    field = texelFetch(tex, c, 0);
    moment = texelFetch(tex, c + ivec3(0, 0, 28), 0);
}

void sample_fine_hw(sampler3D tex, vec3 uv, out vec4 field, out vec4 moment) {
    ivec3 c = ivec3(ivec2(floor(fract(uv.xy) * 128.0)) & 127, clamp(int(floor(uv.z * 28.0)), 0, 27));
    field = texelFetch(tex, c, 0);
    moment = texelFetch(tex, c + ivec3(0, 0, 28), 0);
}

void store_voxel(ivec3 id, vec4 field, vec4 moment) {
    imageStore(DEST_IMG, id, field);
    imageStore(DEST_IMG, id + ivec3(0, 0, 28), moment);
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(id, GRID_SIZE))) return;

    vec3 light = active_light_direction();
    float transport = troposphere_extinction() * (1.0 - 0.8903) / (1.0 - SCATTER_G);
    vec3 uv = (vec3(id) + 0.5) / vec3(GRID_SIZE);

#if CLOUD_PASS == 0
    // Coarse 64x64x16 init
    float water = sample_cell_water(uv, GRID_SIZE);
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0));
        return;
    }
    float b = compute_beam(uv, light, transport);
    bool warm = (prev_origin.w > 0.5)
        && (dot(prev_sun_and_age.xyz, light) > 0.995)
        && (abs(prev_sun_and_age.w - rainStrength) < 0.05);
    if (warm) {
        vec4 cf, cm;
        unpack_fm(coarse_saved[coarse_flat_idx(id)], cf, cm);
        if (cf.a > 1e-6 && all(lessThan(abs(cf), vec4(1e4))) && all(lessThan(abs(cm), vec4(1e4)))) {
            float inv_a = water / cf.a;
            store_voxel(id, vec4(b * water, cf.y * inv_a, cf.z * inv_a, water), cm * inv_a);
            return;
        }
    }
    store_voxel(id, vec4(b, 0.0, 0.5, 1.0) * water, vec4(0.0));

#elif CLOUD_PASS == 9
    // Fine 128x128x28 init: compute fine beam and seed from converged coarse in A
    float water = sample_cell_water(uv, GRID_SIZE);
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0));
        return;
    }
    float b = compute_beam(uv, light, transport);
    vec4 cf, cm;
    sample_coarse_trilinear(SRC_SAMPLER, uv, cf, cm);
    if (cf.a > 1e-6) {
        float inv_a = water / cf.a;
        store_voxel(id, vec4(b * water, cf.y * inv_a, cf.z * inv_a, water), cm * inv_a);
    } else {
        store_voxel(id, vec4(b, 0.0, 0.5, 1.0) * water, vec4(0.0));
    }

#else
    // Scattering iteration (coarse passes 1..8, fine passes 10..12)
#if CLOUD_PASS == 8
    if (id == ivec3(0)) {
        prev_sun_and_age = vec4(light, rainStrength);
        prev_origin = vec4(0.0, 0.0, float(frameCounter), 1.0);
    }
#endif
    vec4 self = texelFetch(SRC_SAMPLER, id, 0);
    float water = self.a;
    if (water <= 0.0) {
        store_voxel(id, vec4(0.0), vec4(0.0));
#if CLOUD_PASS == 8
        coarse_saved[coarse_flat_idx(id)] = uvec4(0u);
#endif
        return;
    }
    float solar = self.x;

#if CLOUD_PASS <= 8
    const int RAYS = 8;
    const int MARCH_STEPS = 8;
    const float STEP_GROWTH = 1.65;
    const int ITER = CLOUD_PASS;
#elif CLOUD_PASS == 12
    const int RAYS = 16;
    const int MARCH_STEPS = 9;
    const float STEP_GROWTH = 1.60;
    const int ITER = CLOUD_PASS;
#else
    const int RAYS = 8;
    const int MARCH_STEPS = 9;
    const float STEP_GROWTH = 1.60;
    const int ITER = CLOUD_PASS;
#endif

    float depth_m = troposphere_max_depth();
    vec3 inv_extent = vec3(1.0 / les_tile_extent, 1.0 / les_tile_extent, 1.0 / depth_m);
    float cell_m = les_tile_extent / float(GRID_SIZE.x);

    ivec3 brick_id = ivec3(gl_WorkGroupID);
    uint sub = uint(brick_id.x & 1) | (uint(brick_id.y & 1) << 1u) | (uint(brick_id.z & 1) << 2u);
    float a_off = (float(sub) * 0.125 + 0.5 * float(ITER)) * tau;

    vec4 flux = vec4(0.0);
    vec2 total = vec2(0.0);
    for (int j = 0; j < RAYS; ++j) {
        float a = float(j) * 2.39996323 + a_off;
        float z = (float(j) + 0.5) * (2.0 / float(RAYS)) - 1.0;
        vec3 dir = vec3(vec2(cos(a), sin(a)) * sqrt(max(0.0, 1.0 - z * z)), z);
        vec3 delta = dir * inv_extent;
        float phase = henyey_greenstein_phase_safe(dot(dir, light.xzy), SCATTER_G) / isotropic_phase;
        float t = 0.0;
        float ds = cell_m;
        float tr = 1.0;
        vec2 sum = vec2(0.0);
        for (int k = 0; k < MARCH_STEPS && tr > 0.015; ++k) {
            vec3 q = uv + delta * (t + 0.5 * ds);
            if (q.z <= 0.0 || q.z >= 1.0) break;
            vec4 src, m;
#if CLOUD_PASS <= 8
            sample_coarse_hw(SRC_SAMPLER, q, src, m);
#else
            sample_fine_hw(SRC_SAMPLER, q, src, m);
#endif
            float stop = exp(-src.a * transport * ds);
            if (src.a > 1e-6) {
                vec2 source = vec2(src.x * phase + src.y, src.z);
                source += vec2(dot(dir, m.xyz), dir.z * m.w);
                sum += (tr * (1.0 - stop)) * (source / src.a);
            }
            tr *= stop;
            t += ds;
            ds *= STEP_GROWTH;
        }
        if (z > 0.0) sum.y += tr;
        total += sum;
        flux += vec4(dir * sum.x, z * sum.y);
    }

    vec4 out_f = vec4(solar, water * total / float(RAYS), water);
    vec4 out_m = 3.0 * SCATTER_G * water * flux / float(RAYS);
    store_voxel(id, out_f, out_m);

#if CLOUD_PASS == 8
    coarse_saved[coarse_flat_idx(id)] = pack_fm(out_f, out_m);
#endif
#endif
}
