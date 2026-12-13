#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Distance covered by the mesoscale cloud weather map on each axis (m).
// 360 km span (180 km radius) extends past our 100+ km volumetric cloud horizon
// so distant cloud ridges and storm fronts stay coherent all the way to the rim.
const float clouds_coverage_map_scale = 3.6e5;
const float clouds_coverage_map_distortion = 0.86;

const float clouds_wind_angle = CLOUDS_VOLUMETRIC_WIND_ANGLE * degree;
const vec2 clouds_wind_dir = vec2(cos(clouds_wind_angle), sin(clouds_wind_angle));
const vec2 clouds_wind = CLOUDS_VOLUMETRIC_WIND_SPEED * clouds_wind_dir;

float clouds_tower_profile(float convection) {
    // Broad pyramidal shoulder feeding muscular towering cumulus congestus &
    // cumulonimbus columns (neither a flat sea nor thin vertical needles).
    float g = linear_step(0.32, 0.96, convection);
    return g * sqrt(g);
}

// Evaluates the horizontal mesoscale weather field at planet-tangent position pos (m):
//   .x = low/convective cloud coverage [0, 1]
//   .y = convective potential / vertical genus [0, 1]
vec2 clouds_local_weather_field(vec2 pos) {
    pos += cameraPosition.xz * CLOUDS_SCALE + clouds_wind * world_age;

    float size = CLOUDS_VOLUMETRIC_SIZE;
    float stratus = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float front_contrast = clouds_params.convection.z;

    // 1. Synoptic front bands (~90-140 km scale): carve sweeping clear-sky
    //    corridors alongside coherent weather fronts instead of uniform carpet.
    vec2 p_front = (0.00000095 / size) * pos;
    vec2 front_stretch = p_front - 0.45 * clouds_wind_dir * dot(p_front, clouds_wind_dir);
    vec2 front_n = textureLod(noisetex, front_stretch + 0.13, 0.0).xy;
    float front_band = smoothstep(0.24, 0.78, 0.68 * front_n.x + 0.32 * front_n.y);

    // 2. Regional humidity & wind-aligned cloud streets / banks
    vec2 p_region = (0.0000024 / size) * pos;
    vec2 p_cell = (0.000019 / size) * pos;
    vec3 region = textureLod(noisetex, p_region + 0.07 * (front_n - 0.5), 0.0).xyw;

    vec2 stretch = p_cell - 0.32 * clouds_wind_dir * dot(p_cell, clouds_wind_dir);
    vec2 warp = region.yz - vec2(0.43, 0.535);
    vec3 bank = textureLod(noisetex, 0.30 * stretch + 0.065 * warp, 0.0).xyw;
    vec3 cell = textureLod(
        noisetex,
        0.92 * stretch + 0.080 * warp + 0.055 * (bank.xy - vec2(0.5, 0.43)),
        0.0
    ).xyw;

    float moisture = 0.62 * (region.y - 0.43) + 0.56 * (bank.x - 0.50);
    float cells = mix(bank.z, cell.z, 0.44) + moisture + 0.14 * (cell.y - 0.43);
    float shape = mix(textureLod(noisetex, p_cell, 0.0).w, cells, development);

    // 3. Mesoscale convective updrafts coupled to front bands & broad banks.
    //    Active both in warm broken fronts and as embedded storm thunderheads.
    vec2 updraft_pos = (pos - 0.14 * clouds_wind * world_age) * (0.0000018 / size);
    vec2 updraft_n = textureLod(noisetex, updraft_pos + 0.31, 0.0).xy;
    float lift_field = 0.56 * (bank.y - 0.43) + 0.52 * (cell.x - 0.50);
    float front_boost = mix(0.0, 0.32 * (front_band - 0.32), front_contrast);
    float active_lift = max(development, 0.70 * convective);
    float convection = smoothstep(
        0.18, 0.84,
        0.62 * updraft_n.x + 0.38 * updraft_n.y + active_lift * lift_field + front_boost
    );
    float tower = clouds_tower_profile(convection) * convective;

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
        float base_cov = mix(
            clouds_params.low_shape.x * (1.0 - 0.45 * convective),
            clouds_params.low_shape.y * (1.0 - 0.12 * convective),
            regional
        );
        coverage_cu = linear_step(1.0 - base_cov, 1.0, shape);
        // Feed a broad cohesive storm base under rising convective domes
        float core_mask = smoothstep(0.44, 0.80, convection) * smoothstep(0.24, 0.68, front_band);
        float pedestal = tower * core_mask * (0.36 + 0.36 * smoothstep(0.22, 0.72, bank.z));
        coverage_cu = clamp01(coverage_cu + pedestal * (1.0 - coverage_cu));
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

    float coverage = mix(coverage_cu, coverage_st, stratus);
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
