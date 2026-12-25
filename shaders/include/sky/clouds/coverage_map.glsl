#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Continuous multi-scale fluid moisture & buoyancy field matching UCLA-LES 1440
// spatial spectrum (40% @ 2-6 km, 43% @ 0.8-2 km, 14% @ 0.35-0.8 km) with zero
// discrete cell domes or lattice grid seams.
// Cached in colortex8.ba across four 256^2 world-grid-snapped clipmap levels.
//   .x = continuous horizontal moisture/coverage excess [0, 1]
//   .y = independent convective top-height / buoyancy field [0, 1]

const vec4 coverage_pitch = vec4(64.0, 160.0, 400.0, 1024.0);

#include "base.glsl"

// Rotated multi-octave gradient/value fBm (incommensurate rotation per octave
// completely eliminates axis-aligned stripes and discrete polka-dot blobs).
uint cf_hash_u(ivec2 p, uint salt) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + salt * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

float cf_vnoise(vec2 p, uint salt) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); // C2 quintic
    float a = float(cf_hash_u(i, salt)) * (1.0 / 4294967295.0);
    float b = float(cf_hash_u(i + ivec2(1, 0), salt)) * (1.0 / 4294967295.0);
    float c = float(cf_hash_u(i + ivec2(0, 1), salt)) * (1.0 / 4294967295.0);
    float d = float(cf_hash_u(i + ivec2(1, 1), salt)) * (1.0 / 4294967295.0);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// 4-octave rotated fluid fBm with variance stretched cleanly across [0..1]
float cf_fbm4(vec2 p, uint salt) {
    const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float s = 0.0;
    float a = 0.50;
    float w = 0.0;
    for (int i = 0; i < 4; ++i) {
        s += a * cf_vnoise(p, salt + uint(i) * 19u);
        w += a;
        p = rot * p * 2.04 + vec2(17.3, 9.1);
        a *= 0.50;
    }
    return s / w;
}

vec2 cf_warp2(vec2 p, uint salt) {
    return vec2(
        cf_fbm4(p + vec2(3.1, 7.4), salt) - 0.5,
        cf_fbm4(p + vec2(11.7, 2.9), salt + 73u) - 0.5
    );
}

// World-space continuous moisture & buoyancy field (pos in atmospheric metres).
vec2 clouds_world_weather_field(vec2 pos) {
    vec2 drift = clouds_wind * world_age;
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec4 low = clouds_params.low_shape;

#ifdef BIOME_WEATHER_VARIATION
    vec2 climate = cloud_region(noisetex, pos * rcp(CLOUDS_SCALE));
    vec2 weights = cloud_region_weights(climate) * smoothstep(0.0, 1.0, rainStrength);
    float bias = clamp(
        0.30 * (climate.x - 0.5) - 0.10 * (climate.y - 0.43),
        -region_coverage_limit, region_coverage_limit
    );
    low.xy = clamp01(low.xy * (1.0 + bias));
    vec4 regional_deck = profile_arid.low * weights.x + profile_snow.low * weights.y;
    regional_deck.xy *= CLOUDS_VOLUMETRIC_COVERAGE;
    low = low * (1.0 - weights.x - weights.y) + regional_deck;
    low.xy = clamp01(low.xy);
#endif

    vec2 adv = pos - drift;
    float stratus = low.z;
    float convective = clouds_params.convection.x;
    float front_contrast = clouds_params.convection.z;

    // 1. Synoptic airmass (~9-14 km wavelength) creates wide blue-sky clearings
    //    and broad multi-km cloud fields (matches LES 2000-6400 m spectral band).
    vec2 p_syn = (adv + 0.22 * drift) / (9500.0 * size);
    float syn_raw = cf_fbm4(p_syn, 11u);
    float synoptic = smoothstep(0.26, 0.74, syn_raw);
    synoptic = mix(synoptic, smoothstep(0.18, 0.82, synoptic), 0.60 * front_contrast);

    // 2. Domain-warped fluid moisture field (~2.8 km base -> 1.4 km -> 0.7 km -> 0.35 km)
    //    No discrete circles or ellipses: clouds coalesce organically into irregular
    //    multi-km banks, arms, bridges and clear pockets exactly like LES 1440.
    vec2 p_macro = adv / (2900.0 * size);
    vec2 warp = cf_warp2(p_macro * 0.75, 41u);
    float fluid = cf_fbm4(p_macro + 0.95 * warp, 101u);

    // Stretch contrast gently around 0.5 (4-oct quintic fBm has std ~ 0.115)
    float fluid_n = clamp((fluid - 0.5) * 2.9 + 0.5, 0.0, 1.0);

    // Cumulus coverage: regional synoptic field modulates local condensation threshold
    float local_cov = mix(low.x, low.y, synoptic);
    float cov_cu = clamp01((fluid_n - (1.0 - local_cov)) / max(local_cov, 0.08));
    // Soft organic feathering at edges (never a hard step)
    cov_cu = cov_cu * (0.72 + 0.28 * cov_cu);

    // Continuous stratus / rain nimbostratus deck
    float cov_st = 0.0;
    if (stratus > 1e-4) {
        float sheet_n = cf_fbm4(adv / (4200.0 * size) + 0.55 * warp, 211u);
        float sheet = smoothstep(0.28, 0.72, sheet_n + (low.y - 0.5) * 0.75);
        float rain_floor = mix(0.68, 0.92, sheet_n) * low.y;
        cov_st = mix(sheet * low.y, max(sheet * low.y, rain_floor), rainStrength);
    }

    float coverage = mix(cov_cu, cov_st, stratus);

    // 3. Independent buoyancy / top-height field (~2.4 km + 0.9 km) so neighboring
    //    regions vary smoothly from thin wispy margins (0.3x) to towering cumulus heads (1.0x).
    vec2 p_buoy = (adv + 0.10 * drift) / (2300.0 * size) + vec2(13.4, 5.8);
    float buoy_raw = cf_fbm4(p_buoy + 0.60 * warp, 307u);
    float buoyancy = clamp((buoy_raw - 0.5) * 3.1 + 0.5, 0.0, 1.0);
    // Larger moisture cores naturally sustain taller buoyant tops
    buoyancy = clamp01(mix(buoyancy * 0.55, 0.35 + 0.65 * buoyancy, smoothstep(0.08, 0.65, coverage)));

    if (convective > 1e-4) {
        vec2 p_cb = (adv + 0.16 * drift) / (5800.0 * size) + vec2(27.1, 14.3);
        float cb_core = smoothstep(0.48, 0.72, cf_fbm4(p_cb, 409u));
        buoyancy = mix(buoyancy, max(buoyancy, cb_core), convective);
        coverage = mix(coverage, max(coverage, 0.80 * cb_core * low.y), convective);
    }

    return vec2(clamp01(coverage), clamp01(buoyancy));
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
