#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Guerrilla HZD / Nubis 2017 NDF weather map + world-space spatial style cells,
// cached in colortex8.ba across four 256^2 world-grid-snapped clipmap levels
// (64 m / 160 m / 400 m / 1024 m pitch -> +/-127 km, zero camera-motion drift).
//
// Channels stored in colortex8.zw (16-bit UNORM, hardware bilinear filtered):
//   .x (colortex8.z) = coverage [0, 1] : N17 Perlin-Worley islands + synoptic gate
//   .y (colortex8.w) = topType  [0, 1] : spatial cloud-style cells (12-25 km):
//                                        0.14 stratus, 0.25 stratocumulus,
//                                        0.35 humilis, 0.55 mediocris, 0.90 congestus
//
// Zero analytic 2D ellipses: 3D Perlin-Worley in colortex7 + coverage inflation
// carves all volumetric cloud bodies, towers, and living bases.

const vec4 coverage_pitch = vec4(64.0, 160.0, 400.0, 1024.0);

#include "base.glsl"

uint cf_hash_u(ivec2 p, uint salt) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + salt * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

vec2 cf_hash2(ivec2 p, uint salt) {
    uint h1 = cf_hash_u(p, salt);
    uint h2 = cf_hash_u(p, h1 ^ 0x9e3779b9u);
    return vec2(float(h1), float(h2)) * (1.0 / 4294967295.0);
}

// Smooth C2 quintic 2D Perlin gradient noise in [-0.7, +0.7], zero axis bias
float cf_perlin2(vec2 p, uint salt) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float a00 = float(cf_hash_u(i, salt)) * (6.28318530718 / 4294967295.0);
    float a10 = float(cf_hash_u(i + ivec2(1, 0), salt)) * (6.28318530718 / 4294967295.0);
    float a01 = float(cf_hash_u(i + ivec2(0, 1), salt)) * (6.28318530718 / 4294967295.0);
    float a11 = float(cf_hash_u(i + ivec2(1, 1), salt)) * (6.28318530718 / 4294967295.0);

    float n00 = dot(vec2(cos(a00), sin(a00)), f);
    float n10 = dot(vec2(cos(a10), sin(a10)), f - vec2(1.0, 0.0));
    float n01 = dot(vec2(cos(a01), sin(a01)), f - vec2(0.0, 1.0));
    float n11 = dot(vec2(cos(a11), sin(a11)), f - vec2(1.0, 1.0));

    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

// Rotated multi-octave Perlin fBm (signed, centered at 0.0)
float cf_pfbm(vec2 p, int octaves, uint salt) {
    const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float sum = 0.0;
    float norm = 0.0;
    float amp = 1.0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * cf_perlin2(p, salt + uint(i) * 19u);
        norm += amp;
        p = rot * p * 2.03 + vec2(17.3, 9.1);
        amp *= 0.5;
    }
    return sum / norm;
}

// 2D Worley F1 distance in cell units (for N17 Perlin-Worley "islands with connective tissue")
float cf_worley2(vec2 p, uint salt) {
    ivec2 c = ivec2(floor(p));
    vec2 f = fract(p);
    float best = 9.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 d = vec2(float(x), float(y)) + cf_hash2(c + ivec2(x, y), salt) - f;
            best = min(best, dot(d, d));
        }
    }
    return sqrt(best);
}

// World-space Guerrilla N17 NDF weather & spatial style-cell field (pos in atmospheric metres).
vec2 clouds_world_weather_field(vec2 pos) {
    // HZD ndfDrift = 0.5: weather map drifts at half the 3D shape wind speed for organic evolution
    vec2 drift = clouds_wind * world_age;
    vec2 adv = pos - 0.5 * drift;
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec4 low = clouds_params.low_shape;

#ifdef BIOME_WEATHER_VARIATION
    vec2 climate = cloud_region(noisetex, pos * rcp(CLOUDS_SCALE));
    vec2 weights = cloud_region_weights(climate) * smoothstep(0.0, 1.0, rainStrength);
    float bias = clamp(
        0.25 * (climate.x - 0.5) - 0.10 * (climate.y - 0.43),
        -region_coverage_limit, region_coverage_limit
    );
    low.xy = clamp01(low.xy * (1.0 + bias));
    vec4 regional_deck = profile_arid.low * weights.x + profile_snow.low * weights.y;
    regional_deck.xy *= CLOUDS_VOLUMETRIC_COVERAGE;
    low = low * (1.0 - weights.x - weights.y) + regional_deck;
    low.xy = clamp01(low.xy);
#endif

    float stratus = low.z;
    float type_bias = low.w;
    float streets = clouds_params.convection.z;
    float anvil = clouds_params.convection.y;

    // 1. Guerrilla N17 Perlin-Worley coverage footprint (ndf.wgsl.ts p.54-57):
    //    4-octave Perlin footprint (~2.4 km cell) dilated by inverted 2-octave Worley (~3.2 km)
    //    -> "isolated islands with connective tissue" (zero analytic circles/ellipses!)
    vec2 p_foot = adv / (2400.0 * size);
    float fp = cf_pfbm(p_foot, 4, 17u);
    float cov_fp = clamp01((fp + 0.36) / 0.88);

    vec2 p_w = adv / (3200.0 * size);
    float f1 = cf_worley2(p_w, 101u);
    float f2 = cf_worley2(p_w * 2.0 + vec2(5.3, 11.7), 211u);
    float w_isl = clamp01(1.0 - (0.70 * f1 + 0.30 * f2));
    float cov_pw = clamp01(cov_fp + 0.80 * (w_isl - 0.5));

    // 2. Low-frequency synoptic gate (~8.5 km): carves wide blue-sky corridors (~45-55% clear sky)
    vec2 p_gate = (adv + 0.15 * drift) / (8500.0 * size);
    float gate_n = cf_pfbm(p_gate, 4, 307u);
    float gate = smoothstep(-0.14, 0.16, gate_n);

    // Optional wind-aligned street / undulatus modulation
    if (streets > 0.02) {
        vec2 wd = clouds_wind_dir;
        float across = adv.x * wd.y - adv.y * wd.x;
        float along = dot(adv, wd);
        float roll = 0.5 + 0.5 * sin(
            across / (1100.0 * size) + 2.0 * cf_pfbm(vec2(along, across) / (5500.0 * size), 2, 409u)
        );
        gate = mix(gate, gate * (0.18 + 0.96 * roll), 0.70 * streets);
    }

    // Apply W2 coverage bias BEFORE synoptic gate so closed corridors stay 100% crisp blue sky!
    float target_cov = mix(low.x, low.y, smoothstep(-0.24, 0.28, gate_n));
    float cov_cu = clamp01(cov_pw + (target_cov - 0.50) * 0.75) * gate;

    // Continuous stratus / rain nimbostratus deck (smooth-gated so trace stratus never adds ghost haze)
    float st_w = smoothstep(0.08, 0.28, stratus);
    float cov_st = 0.0;
    if (st_w > 1e-4) {
        float sheet_n = 0.5 + 1.35 * cf_pfbm(adv / (4800.0 * size), 4, 503u);
        float sheet = smoothstep(0.24, 0.76, sheet_n + (low.y - 0.5) * 0.80);
        float rain_floor = mix(0.70, 0.94, clamp01(sheet_n)) * low.y;
        cov_st = mix(sheet * low.y, max(sheet * low.y, rain_floor), rainStrength);
    }

    float coverage = mix(cov_cu, cov_st, st_w);

    // 3. World-space spatial style cells (~16 km wavelength -> 12-25 km sectors):
    //    Coexisting broken stratocumulus (0.25), humilis (0.35), mediocris (0.55), and
    //    towering congestus (0.90) in one sunny sky, gently biased by global weather/day!
    float cell_n = cf_pfbm(adv / (16000.0 * size) + vec2(19.3, 7.1), 2, 607u);
    float sub_n  = cf_pfbm(adv / (7000.0 * size) + vec2(4.7, 23.9), 2, 719u);
    float style_u = clamp01(0.5 + 1.85 * cell_n + 0.55 * sub_n);

    // In fair/sunny weather (stratus ~ 0), style spans [0.25..0.96] centered around type_bias
    // (local broken Sc, Humilis, Mediocris, and tall Congestus all naturally coexist!).
    // In stratocumulus/rain, range pulls downward toward stratiform tops (0.14..0.48).
    float type_lo = mix(clamp(type_bias - 0.34, 0.24, 0.58), 0.14, st_w);
    float type_hi = mix(clamp(type_bias + 0.42, 0.48, 0.98), mix(0.46, 0.28, rainStrength), st_w);
    float top_type = mix(type_lo, type_hi, style_u);

    // Preserved strong storm cells in thunder weather (boosted into deep convective fronts)
    if (anvil > 0.05) {
        float cb_n = 0.5 + 1.6 * cf_pfbm((adv + 0.15 * drift) / (6500.0 * size), 3, 823u);
        float cb = smoothstep(0.46, 0.76, cb_n);
        top_type = mix(top_type, 1.0, cb * anvil);
        coverage = max(coverage, 0.84 * cb * low.y);
    }

    return vec2(clamp01(coverage), clamp01(top_type));
}

vec2 clouds_local_weather_field(vec2 pos) {
    return clouds_world_weather_field(camera_world_xz() * CLOUDS_SCALE + pos);
}

vec2 render_clouds_coverage_map(vec2 uv) {
    ivec2 tile = ivec2(uv * 2.0);
    float pitch = coverage_pitch[tile.x + 2 * tile.y];
    vec2 origin = floor(camera_world_xz() * CLOUDS_SCALE / pitch) * pitch;
    vec2 pos = (fract(uv * 2.0) - 0.5) * (256.0 * pitch);
    return clouds_world_weather_field(origin + pos);
}

#ifdef CLOUDS_USE_LOCAL_COVERAGE_MAP
vec2 sample_coverage_level(vec2 pos, int level) {
    float pitch = coverage_pitch[level];
    vec2 center = vec2(ivec2(level & 1, level >> 1)) * 0.5 + 0.25;
    vec2 offset = mod(camera_world_xz() * CLOUDS_SCALE, pitch);
    vec2 uv = center + (pos + offset) / (512.0 * pitch);
    vec2 lo = center - vec2(0.246);
    vec2 hi = center + vec2(0.246);
    return textureLod(colortex8, clamp(uv, lo, hi), 0.0).zw;
}

vec2 sample_clouds_coverage_map(vec2 pos) {
    float radius = max(abs(pos.x), abs(pos.y));
    const vec4 ends = 124.0 * coverage_pitch;
    const vec4 starts = 96.0 * coverage_pitch;
    if (radius <= starts.x) return sample_coverage_level(pos, 0);
    if (radius > starts.w) {
        vec2 weather = clouds_local_weather_field(pos);
        if (radius >= ends.w) return weather;
        return mix(sample_coverage_level(pos, 3), weather, smoothstep(starts.w, ends.w, radius));
    }
    int level = radius <= starts.y ? 1 : radius <= starts.z ? 2 : 3;
    vec2 column = sample_coverage_level(pos, level);
    int finer = level - 1;
    if (radius >= ends[finer]) return column;
    float weight = smoothstep(starts[finer], ends[finer], radius);
    return mix(sample_coverage_level(pos, finer), column, weight);
}
#endif

#endif // INCLUDE_SKY_CLOUDS_COVERAGE_MAP
