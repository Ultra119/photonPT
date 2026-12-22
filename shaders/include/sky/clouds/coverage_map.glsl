#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Four 256² clipmap levels in the BA channels of colortex8. The grid
// spacing is in atmospheric metres. The shadow map in RG is independent.
const vec4 coverage_pitch = vec4(64.0, 160.0, 400.0, 1024.0);

#include "base.glsl"

float clouds_storm_weight() {
    return rainStrength * smoothstep(0.18, 0.90, clouds_params.convection.x);
}

float clouds_tower_profile(float convection) {
    float g = linear_step(0.54, 0.98, convection);
    // Round off the tips of embedded updrafts without capping their height.
    return mix(g * sqrt(g), cubic_smooth(g), clouds_storm_weight());
}

// Absolute horizontal position in atmospheric metres.
//   .x = low/convective cloud coverage [0, 1]
//   .y = convective potential / vertical genus [0, 1]
vec2 clouds_world_weather_field(vec2 pos) {
    vec2 drift = clouds_wind * world_age;
    float size = CLOUDS_VOLUMETRIC_SIZE;
    vec4 low = clouds_params.low_shape;
#ifdef BIOME_WEATHER_VARIATION
    // Sample the region before advection. The air mass crosses stationary
    // climate zones without changing the synoptic profile of the whole sky.
    vec2 climate = cloud_region(noisetex, pos * rcp(CLOUDS_SCALE));
    vec2 weights = cloud_region_weights(climate) * smoothstep(0.0, 1.0, rainStrength);
    float bias = clamp(
        0.32 * (climate.x - 0.5) - 0.10 * (climate.y - 0.43),
        -region_coverage_limit, region_coverage_limit
    );
    low.xy = clamp01(low.xy * (1.0 + bias));
    vec4 regional_deck = profile_arid.low * weights.x + profile_snow.low * weights.y;
    regional_deck.xy *= CLOUDS_VOLUMETRIC_COVERAGE;
    low = low * (1.0 - weights.x - weights.y) + regional_deck;
    low.xy = clamp01(low.xy);
#endif
    pos += drift;
    float stratus = low.z;
    float development = low.w;
    float convective = clouds_params.convection.x;
    float storm = clouds_storm_weight();
    float front_contrast = clouds_params.convection.z;

    // 1. The moisture front travels more slowly than individual clouds.
    // Cells condense on entry and dissipate as they outrun the front.
    vec2 p_front = (0.00000095 / size) * (pos - 0.32 * drift);
    vec2 front_stretch = p_front - 0.22 * clouds_wind_dir * dot(p_front, clouds_wind_dir);
    vec2 front_n = textureLod(noisetex, front_stretch + 0.13, 0.0).xy;
    float front_band = smoothstep(0.24, 0.78, 0.68 * front_n.x + 0.32 * front_n.y);

    // 2. Multi-scale weather hierarchy: synoptic clearings -> giant cumulus
    //    massifs (~4-8 km) -> medium cells (~1.5 km) -> small cumulus fractus
    //    scraps along margins (eliminates uniform single-scale popcorn soup).
    vec2 p_region = (0.0000022 / size) * (pos - 0.10 * drift);
    vec2 p_cell = (0.000018 / size) * pos;
    vec3 region = textureLod(noisetex, p_region + 0.08 * (front_n - 0.5), 0.0).xyw;

    vec2 along = clouds_wind_dir * dot(p_cell, clouds_wind_dir);
    // Very mild wind stretch (0.05) keeps cumulus as organic rounded groups
    // rather than long straight horizontal sausages/loaves.
    vec2 stretch = p_cell - 0.05 * along;
    vec2 warp = region.yz - vec2(0.43, 0.535);
    vec3 bank = textureLod(noisetex, 0.20 * stretch + 0.055 * warp, 0.0).xyw;
    vec3 cell = textureLod(
        noisetex,
        0.58 * stretch + 0.048 * warp + 0.032 * (bank.xy - vec2(0.5, 0.43)),
        0.0
    ).xyw;
    float fractus = textureLod(
        noisetex,
        1.45 * stretch + 0.07 * (cell.xy - vec2(0.5, 0.43)),
        0.0
    ).w;

    // Keep the noise coordinates fixed in moving air. Blending wind-aligned
    // rolls with broken banks avoids stretching the world when wind changes.
    vec4 pattern = unpack_cloud_morph(clouds_params.optics.z);
    vec4 org_ice = clouds_unpack_org_ice(clouds_params);
    vec4 special = clouds_unpack_special(clouds_params);
    float horiz_mass = pattern.x;
    float undul = pattern.z;
    float lentic = special.z;

    vec2 across = p_cell - along;
    // Wind-aligned streets stretch along the wind; undulatus waves roll across
    // wind shear so stratocumulus undulatus builds clean parallel sky slits.
    vec2 roll_uv = mix(
        0.62 * (p_cell - 0.85 * along),
        0.74 * (0.22 * across + 1.15 * along),
        smoothstep(0.15, 0.65, stratus) * smoothstep(0.45, 0.95, undul)
    );
    vec2 rolls = textureLod(noisetex, roll_uv + 0.025 * warp, 0.0).xy;
    float roll_band = 0.80 * (rolls.x - 0.50) + 0.42 * (rolls.y - 0.43);
    float streets = max(org_ice.x, 0.68 * undul)
        * mix(smoothstep(0.24, 0.74, region.x), 1.0, 0.55 * undul);
    float openings = org_ice.y * (1.0 - streets);
    float rim = 1.0 - smoothstep(0.01, 0.16, abs(bank.x - 0.5));
    float moisture = 0.54 * (region.y - 0.43)
        + mix(0.46 * (bank.x - 0.50), 0.24 * (rim - 0.52), openings);
    moisture += streets * mix(0.72, 1.35, smoothstep(0.55, 0.98, undul)) * roll_band;

    // Calm size hierarchy: broad coherent cumulus massifs with wide clear-sky
    // corridors and subtle fractus wisps along rims (minimal popcorn clutter).
    float bank_w = clamp01(mix(0.56, 0.80, horiz_mass) + 0.18 * front_band);
    float massif = mix(cell.z, bank.z, bank_w);
    float margin_fractus = smoothstep(0.52, 0.88, fractus)
        * (1.0 - smoothstep(0.30, 0.64, bank.z))
        * smoothstep(0.24, 0.64, region.x)
        * (1.0 - stratus) * 0.12;
    float cells = massif + moisture + margin_fractus;
    float fine_bump = mix(0.065, 0.030, horiz_mass) * (cell.y - 0.43);
    float shape = mix(mix(cell.z, bank.z, 0.25 + 0.55 * horiz_mass), cells + fine_bump, development);

    // 3. Independent isotropic top-height modulation for fair-weather cumulus
    //    so domes vary naturally from shallow humilis (0.35x) to tall billowing
    //    towers (0.95x) instead of clipping against one flat ceiling shelf,
    //    while preserving storm tower/anvil lift thresholds when convective > 0.
    float lift_field = 0.60 * (bank.y - 0.43) + 0.42 * (cell.x - 0.50);
    float massif_size = smoothstep(0.24, 0.78, bank.z + 0.25 * (region.z - 0.5));
    float billow = smoothstep(0.24, 0.78, cells + lift_field);
    float cap = smoothstep(0.28, 0.74, region.z + 0.34 * (front_band - 0.5));
    vec2 height_n = textureLod(noisetex, 0.34 * p_cell + 0.045 * warp + 0.27, 0.0).xy;
    float dome_var = smoothstep(0.16, 0.86, 0.58 * height_n.x + 0.24 * height_n.y + 0.18 * cell.z);
    float dry_conv = mix(0.04, 0.92, dome_var * mix(0.32, 1.0, massif_size));
    float storm_conv = mix(0.08, 0.28 + 0.28 * cap, billow * mix(0.45, 1.0, massif_size));
    float convection = mix(dry_conv, storm_conv, smoothstep(0.0, 0.35, convective));
    float core = 0.0;
    float bank_cover = 0.0;
    if (convective > 0.0) {
        vec2 updraft_pos = (pos - 0.14 * drift) * (0.0000018 / size);
        vec4 updraft_n = textureLod(noisetex, updraft_pos + 0.31, 0.0);
        float lift = dot(updraft_n.xy, vec2(0.62, 0.38));
        vec2 limits = vec2(
            clouds_params.organization.x,
            clouds_params.organization.x + tower_threshold_width
        );
        // Pre-front castellanus lines narrow convective turrets along wave ridges.
        float cast_bias = 0.30 * smoothstep(0.45, 0.90, undul) * (1.0 - storm) * roll_band;
        float region_lift = smoothstep(
            limits.x, limits.y, lift + 0.15 * (front_band - 0.5) + 0.45 * cast_bias
        );
        float local_lift = smoothstep(
            0.42, 0.71, lift + lift_field + 0.21 * (front_band - 0.32) + cast_bias
        );
        float bank_support = smoothstep(0.40, 0.70, mix(bank.z, cells, 0.32));
        core = region_lift * local_lift * bank_support * smoothstep(0.0, 0.42, convective);
        convection = mix(convection, 1.0, core);
        if (storm > 0.0) {
            // One broad reservoir feeds several billows. It travels slowly
            // across the wind, while individual cells keep their own motion.
            vec2 belt = pos - (1.0 - thunder_bank_drift) * drift;
            belt -= 0.48 * clouds_wind_dir * dot(belt, clouds_wind_dir);
            vec2 supply = textureLod(noisetex, belt * (0.00000074 / size) + 0.61, 0.0).xy;
            bank_cover = smoothstep(0.20, 0.59, 0.66 * supply.x + 0.34 * front_band);

            // The broad shoulder and the strongest plumes have different
            // footprints. Vary their maturity across the system so that the
            // entire ridge cannot hit the same height at once.
            float maturity = smoothstep(0.24, 0.70, 0.58 * updraft_n.w + 0.42 * supply.y);
            float shoulder = region_lift * smoothstep(0.25, 0.65, bank.z + 0.12 * moisture);
            float ridge = 0.48 + 0.31 * maturity + 0.12 * billow;
            float plume = mix(0.83, 1.0, smoothstep(0.14, 0.61, maturity + 0.32 * lift_field));
            float grouped = mix(convection, max(convection, ridge), shoulder * thunder_shoulder_strength);
            convection = mix(convection, mix(grouped, plume, core), storm);
        }
    }

    // 4. Cumulus / frontal coverage with wide clear-sky corridors
    float coverage_cu = 0.0;
    if (stratus < 1.0 - eps) {
        float regional = mix(region.x, 0.42 * region.x + 0.58 * front_band, front_contrast);
        // Synoptic subsidence clearings carve wide blue-sky corridors between
        // massive cumulus banks rather than scattering uniform popcorn everywhere.
        regional = mix(
            regional,
            smoothstep(0.20, 0.84, regional),
            0.72 * front_contrast
        );
        float base_cov = mix(low.x, low.y, regional);
        coverage_cu = clamp01((shape + base_cov - 1.0) / max(base_cov, eps));
    }

    // 5. Continuous stratus / overcast / nimbostratus deck
    float coverage_st = 0.0;
    if (stratus > eps) {
        coverage_st = cubic_smooth(linear_step(
            0.90 - low.x,
            1.0,
            2.0 * region.x * low.y
        ));
        vec2 p3 = (0.000026 / size) * pos;
        float st_detail = textureLod(noisetex, p3, 0.0).w;
        // Broad horizontally stretched waves for rain nimbostratus (eliminates
        // patchy spotlight holes and lumpy cow-spot contrast overhead).
        vec2 nimbo_p = (0.0000095 / size) * (pos - 0.35 * clouds_wind_dir * dot(pos, clouds_wind_dir));
        float st_broad = textureLod(noisetex, nimbo_p + 0.19, 0.0).x;
        float wave_slit = smoothstep(0.45, 0.98, undul) * (1.0 - storm) * (1.0 - rainStrength);
        st_detail = mix(st_detail, 0.5 + 0.95 * roll_band, 0.58 * wave_slit);
        float dry_mod = 0.50 + linear_step(0.30, 0.60, st_detail);
        float rain_mod = mix(0.86, 1.12, smoothstep(0.15, 0.85, st_broad));
        coverage_st *= mix(dry_mod, rain_mod, rainStrength);
        coverage_st = coverage_st / (coverage_st + 1.0);
        // Keep rain nimbostratus cohesive with gentle thickness waves (no white holes)
        float nimbo_floor = mix(0.62, 0.78, st_broad) * low.y;
        coverage_st = mix(coverage_st, max(coverage_st, nimbo_floor), rainStrength * (1.0 - 0.45 * storm));
    }

    // Condense the pedestal in the same field as the tower. This keeps
    // thin edges smooth in the fast shadow and full camera marches alike.
    float local_sheet = stratus + stratus * (1.0 - stratus) * (2.0 * front_band - 1.0);
    float coverage = mix(coverage_cu, coverage_st, local_sheet);

    // Isolated smooth elliptical wave lenses (Altocumulus lenticularis).
    // Strictly gated on uniform-equivalent flat varying -> 0 ms when inactive.
    if (lentic > 0.01) {
        vec2 lens_p = 0.42 * (0.28 * across + 1.35 * along) + 0.03 * warp;
        vec2 lens_n = textureLod(noisetex, lens_p + 0.41, 0.0).xy;
        float lens_env = smoothstep(0.30, 0.74, region.x)
            * smoothstep(0.38, 0.80, 0.64 * lens_n.x + 0.36 * bank.z);
        float lens_cov = smoothstep(0.05, 0.68, lens_env) * (0.76 + 0.24 * lens_n.y);
        coverage = mix(coverage, lens_cov, lentic);
        convection = mix(convection, 0.28 + 0.24 * lens_cov, lentic);
    }
    float deck = thunder_bank_strength * (0.54 + 0.46 * bank_cover) * low.y;
    coverage = mix(coverage, max(coverage, deck), storm * (0.46 + 0.54 * bank_cover));
    coverage = mix(coverage, 1.0, 0.72 * core * min(CLOUDS_VOLUMETRIC_COVERAGE, 1.0));
    return vec2(clamp01(coverage), clamp01(convection));
}

vec2 clouds_local_weather_field(vec2 pos) {
    return clouds_world_weather_field(camera_world_xz() * CLOUDS_SCALE + pos);
}

vec2 render_clouds_coverage_map(vec2 uv) {
    ivec2 tile = ivec2(uv * 2.0);
    float pitch = coverage_pitch[tile.x + 2 * tile.y];
    // Snap before adding wind. Walking moves whole texels through the cache
    // without changing the weather sampled at their world positions.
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
    return textureLod(colortex8, uv, 0.0).zw;
}

vec2 sample_clouds_coverage_map(vec2 pos) {
    // Crossfade before the edge, leaving room for snapping by one cell
    // and the bilinear footprint. Never filter across adjacent tiles.
    float radius = max(abs(pos.x), abs(pos.y));
    const vec4 ends = 126.0 * coverage_pitch;
    const vec4 starts = 96.0 * coverage_pitch;
    // Most view and light samples only need the finest level. Keep its
    // pitch and atlas offset constant on that path.
    if (radius <= starts.x) return sample_coverage_level(pos, 0);
    if (radius > starts.w) {
        vec2 weather = clouds_local_weather_field(pos);
        if (radius >= ends.w) return weather;
        return mix(sample_coverage_level(pos, 3), weather, smoothstep(starts.w, ends.w, radius));
    }
    // In an overlap, fetch the coarser level first and blend in the finer one.
    int level = radius <= starts.y ? 1 : radius <= starts.z ? 2 : 3;
    vec2 column = sample_coverage_level(pos, level);
    int finer = level - 1;
    if (radius >= ends[finer]) return column;
    float weight = smoothstep(starts[finer], ends[finer], radius);
    return mix(sample_coverage_level(pos, finer), column, weight);
}
#endif

#endif // INCLUDE_SKY_CLOUDS_COVERAGE_MAP
