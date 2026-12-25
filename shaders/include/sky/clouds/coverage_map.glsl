#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Guerrilla HZD / Nubis 2017 NDF weather map (1:1 N17 recipe + W2 post-gate biases),
// cached in colortex8.ba across four 256^2 world-grid-snapped clipmap levels
// (64 m / 160 m / 400 m / 1024 m pitch -> +/-127 km, zero camera-motion drift).
//
// Channels stored in colortex8.zw (16-bit UNORM, hardware bilinear filtered):
//   .x (colortex8.z) = coverage [0, 1] : N17 Perlin / Perlin-Worley * synoptic gate + W2 post-gate bias
//   .y (colortex8.w) = topType  [0, 1] : N17 low-frequency type cells + W2 typeBias
//                                        (mapped via hzd_table_type 0.14 / 0.27 / table_cu in density.glsl)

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

// Shared world-space convective storm core mask [0..1] (used by NDF and downwind anvil shift).
float clouds_storm_mask(vec2 world_xz) {
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec2 drift = clouds_wind * world_age;
    vec2 adv = world_xz - 0.5 * drift;
    float cb_n = 0.5 + 1.6 * cf_pfbm((adv + 0.15 * drift) / (6500.0 * size), 3, 823u);
    return smoothstep(0.58, 0.86, cb_n);
}

// World-space Guerrilla N17 NDF weather & type field (pos in atmospheric metres).
vec2 clouds_world_weather_field(vec2 pos) {
    // HZD ndfDrift = 0.5: weather map drifts at half the 3D shape wind speed for organic evolution
    vec2 drift = clouds_wind * world_age;
    vec2 adv = pos - 0.5 * drift;
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);

    vec4 hzd_ndf = clouds_unpack_hzd_ndf(clouds_params);
    vec2 bank_ctrl = clouds_unpack_org_ice(clouds_params).xy;
    float footprint = hzd_ndf.x;
    float cov_bias = hzd_ndf.y;
    float type_bias = hzd_ndf.z;
    float scattered = hzd_ndf.w;
    float bank_elong = bank_ctrl.x;
    float bank_scale = 1.0 + 1.2 * bank_ctrl.y;
    float anvil = clouds_params.convection.y;

#ifdef BIOME_WEATHER_VARIATION
    vec2 climate = cloud_region(noisetex, pos * rcp(CLOUDS_SCALE));
    vec2 weights = cloud_region_weights(climate) * smoothstep(0.0, 1.0, rainStrength);
    float reg_bias = clamp(
        0.25 * (climate.x - 0.5) - 0.10 * (climate.y - 0.43),
        -region_coverage_limit, region_coverage_limit
    );
    cov_bias = clamp(cov_bias + reg_bias, -0.60, 0.60);
    float w_sum = clamp01(weights.x + weights.y);
    if (w_sum > 1e-4) {
        vec4 reg_ndf = profile_arid.hzd_ndf * weights.x + profile_snow.hzd_ndf * weights.y;
        footprint = mix(footprint, reg_ndf.x / w_sum, w_sum);
        cov_bias = mix(cov_bias, reg_ndf.y / w_sum, w_sum);
        type_bias = mix(type_bias, reg_ndf.z / w_sum, w_sum);
    }
#endif

    // Wind-aligned coalescence ("long banks / tubes"):
    // Compressing the along-wind coordinate smoothly merges frequent blobs into longer,
    // gathered organic cloud banks separated by cleaner blue corridors (zero sine-striping).
    vec2 wd = clouds_wind_dir;
    vec2 side = vec2(wd.y, -wd.x);
    float stretch = mix(1.0, 2.35, bank_elong);
    vec2 adv_bank = wd * (dot(adv, wd) / stretch) + side * dot(adv, side);
    float macro_scale = size * bank_scale;

    // 1. Guerrilla N17 footprint (scaled by bank_scale for sparser, broader stock banks;
    //    bank_scale ~ 1.15 preserves the frequent cellular HZD look in profile_scattered):
    float foot_lo = mix(-0.40, -0.30, scattered);
    float foot_hi = mix( 0.60,  0.70, scattered);
    float island_gain = mix(1.00, 1.60, scattered);

    float fp = cf_pfbm(adv_bank / (1778.0 * macro_scale), 4, 17u);
    float coverage = clamp01((fp - foot_lo) / (foot_hi - foot_lo));

    // Perlin-Worley dilation when footprint > 0 ("isolated islands with connective tissue")
    if (footprint > 0.01) {
        vec2 p_w = adv_bank / (2667.0 * macro_scale);
        float f1 = cf_worley2(p_w, 101u);
        float f2 = cf_worley2(p_w * 2.0 + vec2(5.3, 11.7), 211u);
        float w_isl = clamp01(1.0 - (0.70 * f1 + 0.30 * f2));
        float pw = clamp01(coverage + island_gain * (w_isl - 0.5));
        coverage = mix(coverage, pw, footprint);
    }

    // 2. Guerrilla N17 synoptic gate (clean wide clear corridors between gathered banks):
    float gathered = smoothstep(1.15, 1.75, bank_scale) * (1.0 - scattered);
    float gate_lo = mix(mix(-0.20, -0.15, scattered), -0.16, gathered);
    float gate_hi = mix(0.05, 0.09, gathered);
    vec2 adv_gate = adv_bank + 0.15 * (wd * (dot(drift, wd) / stretch) + side * dot(drift, side));
    float gate_n = cf_pfbm(adv_gate / (5333.0 * macro_scale), 4, 307u);
    float gate = smoothstep(gate_lo, gate_hi, gate_n);
    coverage *= gate;

    // 3. W2 post-gate coverageBias (ndf.wgsl.ts HZD_NDF_COMPOSE_WGSL):
    //    Applied AFTER the gate so overcast (+0.45) naturally closes into a continuous stratus lid
    //    without any separate cov_st hack, while clear (-0.22) keeps clear lanes 100% open.
    coverage = clamp01(coverage + cov_bias);

    // 4. Guerrilla N17 topType field (typeCells=4 / 32 km -> 8000 m, typeContrast=2.0):
    //    Dominant day preset sets typeBias; gentle spatial cells vary around it within [typeMin..1.0].
    //    Standard N17: typeMin=0.40; P2.3a scattered: typeMin=0.75 (cumulus types only).
    float type_min = mix(0.40, 0.75, scattered);
    float cell_n = cf_pfbm(adv / (8000.0 * size) + vec2(19.3, 7.1), 2, 607u);
    float top_raw = mix(type_min, 1.0, clamp01(0.5 + 3.2 * cell_n));
    float top_type = clamp01(top_raw + type_bias);

    // 5. Convective storm cores in storm weather (surrounding sky keeps its normal regime)
    if (anvil > 0.05) {
        float cb = clouds_storm_mask(pos);
        float se = cb * anvil;
        top_type = mix(top_type, 1.0, se);
        coverage = mix(coverage, max(coverage, 0.78 * cb), se);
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
