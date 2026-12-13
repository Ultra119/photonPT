#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Distance covered by the mesoscale cloud weather map on each axis (m).
// 360 km span (180 km radius) extends past our 100+ km volumetric cloud horizon
// so distant cloud ridges and storm fronts stay coherent all the way to the rim.
const float clouds_coverage_map_scale = 3.6e5;
const float clouds_coverage_map_distortion = 0.86;

#include "base.glsl"

float clouds_tower_profile(float convection) {
    // Broad pyramidal shoulder feeding muscular towering cumulus congestus &
    // cumulonimbus columns (neither a flat sea nor thin vertical needles).
    float g = linear_step(0.54, 0.98, convection);
    return g * sqrt(g);
}

// Evaluates the horizontal mesoscale weather field at planet-tangent position pos (m):
//   .x = low/convective cloud coverage [0, 1]
//   .y = convective potential / vertical genus [0, 1]
vec2 clouds_local_weather_field(vec2 pos) {
    vec2 drift = clouds_wind * world_age;
    pos += cameraPosition.xz * CLOUDS_SCALE + drift;

    float size = CLOUDS_VOLUMETRIC_SIZE;
    float stratus = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float front_contrast = clouds_params.convection.z;

    // 1. The moisture front travels more slowly than individual clouds.
    // Cells condense on entry and dissipate as they outrun the front.
    vec2 p_front = (0.00000095 / size) * (pos - 0.32 * drift);
    vec2 front_stretch = p_front - 0.45 * clouds_wind_dir * dot(p_front, clouds_wind_dir);
    vec2 front_n = textureLod(noisetex, front_stretch + 0.13, 0.0).xy;
    float front_band = smoothstep(0.24, 0.78, 0.68 * front_n.x + 0.32 * front_n.y);

    // 2. Regional humidity & wind-aligned cloud streets / banks
    vec2 p_region = (0.0000024 / size) * (pos - 0.10 * drift);
    vec2 p_cell = (0.000019 / size) * pos;
    vec3 region = textureLod(noisetex, p_region + 0.07 * (front_n - 0.5), 0.0).xyw;

    vec2 along = clouds_wind_dir * dot(p_cell, clouds_wind_dir);
    vec2 stretch = p_cell - 0.32 * along;
    vec2 warp = region.yz - vec2(0.43, 0.535);
    vec3 bank = textureLod(noisetex, 0.30 * stretch + 0.065 * warp, 0.0).xyw;
    vec3 cell = textureLod(
        noisetex,
        0.92 * stretch + 0.080 * warp + 0.055 * (bank.xy - vec2(0.5, 0.43)),
        0.0
    ).xyw;

    // Keep the noise coordinates fixed in moving air. Blending wind-aligned
    // rolls with broken banks avoids stretching the world when wind changes.
    vec2 rolls = textureLod(noisetex, 0.62 * (p_cell - 0.85 * along) + 0.02 * warp, 0.0).xy;
    float streets = clouds_params.organization.z * smoothstep(0.28, 0.74, region.x);
    float openings = clouds_params.organization.w * (1.0 - streets);
    float rim = 1.0 - smoothstep(0.01, 0.16, abs(bank.x - 0.5));
    float moisture = 0.62 * (region.y - 0.43)
        + mix(0.56 * (bank.x - 0.50), 0.26 * (rim - 0.52), openings);
    moisture += streets * (0.80 * (rolls.x - 0.50) + 0.42 * (rolls.y - 0.43));
    float cells = mix(cell.z, bank.z, 0.25 + 0.55 * front_band) + moisture;
    float shape = mix(cell.z, cells + 0.14 * (cell.y - 0.43), development);

    // 3. Reserve the upper part of the second map channel for deep cores.
    // Ordinary billows vary in height without triggering tower breakout.
    float lift_field = 0.56 * (bank.y - 0.43) + 0.52 * (cell.x - 0.50);
    float billow = smoothstep(0.30, 0.76, cells + lift_field);
    float cap = smoothstep(0.33, 0.74, region.z + 0.30 * (front_band - 0.5));
    float convection = mix(0.12, 0.32 + 0.22 * cap, billow);
    float core = 0.0;
    if (convective > 0.0) {
        vec2 updraft_pos = (pos - 0.14 * drift) * (0.0000018 / size);
        vec2 updraft_n = textureLod(noisetex, updraft_pos + 0.31, 0.0).xy;
        float lift = dot(updraft_n, vec2(0.62, 0.38));
        vec2 limits = clouds_params.organization.xy;
        float region_lift = smoothstep(
            limits.x, limits.y, lift + 0.15 * (front_band - 0.5)
        );
        float local_lift = smoothstep(
            0.42, 0.71, lift + lift_field + 0.21 * (front_band - 0.32)
        );
        float bank_support = smoothstep(0.40, 0.70, mix(bank.z, cells, 0.32));
        core = region_lift * local_lift * bank_support * smoothstep(0.0, 0.42, convective);
        convection = mix(convection, 1.0, core);
    }

    // 4. Cumulus / frontal coverage
    float coverage_cu = 0.0;
    if (stratus < 1.0 - eps) {
        float regional = mix(region.x, 0.45 * region.x + 0.55 * front_band, front_contrast);
        // Subsidence clearings around active fronts: carve open blue corridors
        // so towering convective walls and anvils stand out dramatically in 3D
        // instead of merging into a flat overhead blanket.
        regional = mix(
            regional,
            smoothstep(0.24, 0.86, regional),
            0.62 * front_contrast
        );
        float base_cov = mix(clouds_params.low_shape.x, clouds_params.low_shape.y, regional);
        coverage_cu = clamp01((shape + base_cov - 1.0) / max(base_cov, eps));
    }

    // 5. Continuous stratus / overcast deck
    float coverage_st = 0.0;
    if (stratus > eps) {
        coverage_st = cubic_smooth(linear_step(
            0.90 - clouds_params.low_shape.x,
            1.0,
            2.0 * region.x * clouds_params.low_shape.y
        ));
        vec2 p3 = (0.000026 / size) * pos;
        coverage_st *= 0.50 + linear_step(0.30, 0.60, textureLod(noisetex, p3, 0.0).w);
        coverage_st = coverage_st / (coverage_st + 1.0);
    }

    // Condense the pedestal in the same field as the tower. This keeps
    // thin edges smooth in the fast shadow and full camera marches alike.
    float local_sheet = stratus + stratus * (1.0 - stratus) * (2.0 * front_band - 1.0);
    float coverage = mix(coverage_cu, coverage_st, local_sheet);
    coverage = mix(coverage, 1.0, 0.72 * core * min(CLOUDS_VOLUMETRIC_COVERAGE, 1.0));
    return vec2(clamp01(coverage), clamp01(convection));
}

vec2 project_clouds_coverage_map(vec2 pos) {
    vec2 map_uv = pos * rcp(0.5 * clouds_coverage_map_scale);
    map_uv /= clouds_coverage_map_distortion * length(map_uv)
        + (1.0 - clouds_coverage_map_distortion);
    return map_uv * 0.5 + 0.5;
}

vec2 render_clouds_coverage_map(vec2 uv) {
    vec2 pos = uv * 2.0 - 1.0;
    pos *= (1.0 - clouds_coverage_map_distortion)
        / max(1.0 - length(pos) * clouds_coverage_map_distortion, 0.001);
    pos *= 0.5 * clouds_coverage_map_scale;
    return clouds_local_weather_field(pos);
}

#endif // INCLUDE_SKY_CLOUDS_COVERAGE_MAP
