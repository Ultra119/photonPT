#if !defined INCLUDE_SKY_CLOUDS_TROPOSPHERE
#define INCLUDE_SKY_CLOUDS_TROPOSPHERE

// Single unified tropospheric volumetric cloud layer (~1.0 km -> ~7.5 km):
// Smoothly spans fair-weather cumulus, stratocumulus, continuous overcast
// stratus, towering cumulus congestus, and spreading cumulonimbus anvils
// (including embedded thunderheads bursting through storm decks) in one
// continuous raymarch with zero separate flat pancake layers.

#include "common.glsl"
#include "coverage_map.glsl"
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
#include "/include/lighting/cloud_shadow_projection.glsl"
#endif

float troposphere_peak_scale() {
    return 1.85 + 0.95 * clouds_params.low_shape.w;
}

float troposphere_max_depth() {
    return clouds_params.geometry.w;
}

vec2 troposphere_column(vec2 pos) {
#if defined CLOUDS_USE_LOCAL_COVERAGE_MAP
    vec2 map_uv = project_clouds_coverage_map(pos);
    if (clamp01(map_uv) == map_uv) {
        return textureLod(colortex8, map_uv, 0.0).zw;
    }
#endif
    return clouds_local_weather_field(pos);
}

// Measure altitude above the tangent plane at cloud base without catastrophic
// cancellation near planet_radius (6371 km).
float troposphere_height(vec3 local_pos) {
    float y = clouds_params.geometry.x + local_pos.y;
    float r2 = dot(local_pos.xz, local_pos.xz);
    return local_pos.y + r2 / (sqrt(y * y + r2) + y);
}

// Vertical bounds [anvil_base, anvil_top] for overhanging cumulonimbus anvils,
// always strictly below troposphere_max_depth() so caps never clip the shell.
vec2 troposphere_anvil_bounds() {
    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float anvil_top = troposphere_max_depth() * 0.94;
    float anvil_base = min(
        base_depth * mix(1.35, 1.05, sheet) + tower_height * 0.56,
        anvil_top - 300.0
    );
    return vec2(anvil_base, anvil_top);
}

// Smooth flared cumulonimbus anvil shelf anchored seamlessly to the top of its
// parent thunderhead and tapered to zero well below troposphere_max_depth().
float troposphere_anvil_envelope(
    vec2 pos_xz,
    vec2 shear,
    float height,
    out float out_anvil_frac,
    out float out_anvil_top
) {
    out_anvil_frac = 0.0;
    out_anvil_top = 0.0;

    float anvil_strength = clouds_params.convection.y;
    float tower_height = clouds_params.geometry.z;
    if (anvil_strength <= 0.04 || tower_height <= 300.0) {
        return 0.0;
    }

    vec2 bounds = troposphere_anvil_bounds();
    if (height <= bounds.x || height >= bounds.y) {
        return 0.0;
    }

    float h_anvil = (height - bounds.x) / max(bounds.y - bounds.x, 1.0);
    // Flare downwind (+clouds_wind_dir matches world_age drift and +shear),
    // starting at zero extra offset at bounds.x so the anvil stays anchored
    // seamlessly to its rising tower core.
    vec2 anvil_probe = pos_xz + shear
        + clouds_wind_dir * (tower_height * 0.22 * h_anvil * h_anvil);
    vec2 core_col = troposphere_column(anvil_probe);

    // Only genuinely tall thunderhead cores sprout anvils so no detached
    // floating puffs appear over low cloud ridges.
    float flare = sin(h_anvil * pi);
    float edge_thresh = mix(0.86, 0.74, pow(max0(flare), 0.8));
    float core_strength = smoothstep(edge_thresh, edge_thresh + 0.18, core_col.y)
        * smoothstep(0.24, 0.62, core_col.x);
    if (core_strength <= eps) {
        return 0.0;
    }

    // Vary cap height with core strength so outer anvil wings feather out lower
    // while strong updraft cores push rounded overshooting tops higher.
    float wing_cap = mix(0.58, 1.0, smoothstep(0.0, 0.85, core_strength));
    float local_h = h_anvil / wing_cap;
    if (local_h >= 1.0) {
        return 0.0;
    }

    float cap_profile = smoothstep(0.0, 0.30, local_h)
        * (1.0 - smoothstep(0.45, 1.0, local_h));
    out_anvil_frac = anvil_strength * smoothstep(0.0, 0.35, h_anvil)
        * (1.0 - smoothstep(0.65, 1.0, local_h));
    out_anvil_top = mix(bounds.x, bounds.y, wing_cap);
    return anvil_strength * core_strength * cap_profile * 0.56;
}

// Fast broad-phase check (ZERO 3D texture fetches) for skipping empty air.
bool troposphere_is_empty(vec3 pos, float height) {
    if (height <= 0.0 || height >= troposphere_max_depth()) {
        return true;
    }

    vec2 shear = clouds_wind * (clouds_params.convection.w * height / 25.0);
    vec2 col = troposphere_column(pos.xz + shear);
    float anvil_strength = clouds_params.convection.y;

    if (anvil_strength > 0.04 && clouds_params.geometry.z > 300.0) {
        vec2 bounds = troposphere_anvil_bounds();
        if (height > bounds.x && height < bounds.y) {
            float h_a = (height - bounds.x) / max(bounds.y - bounds.x, 1.0);
            vec2 anvil_probe = pos.xz + shear
                + clouds_wind_dir * (clouds_params.geometry.z * 0.22 * h_a * h_a);
            vec2 anvil_col = troposphere_column(anvil_probe);
            if (anvil_col.y > 0.70 && anvil_col.x > 0.20) {
                return false;
            }
        }
    }

    if (col.x < 0.01) {
        return true;
    }

    float sheet = clouds_params.low_shape.z;
    float tower = clouds_tower_profile(col.y);
    float rise = mix(0.65, troposphere_peak_scale(), col.y);
    float col_top = clouds_params.geometry.y * mix(rise, 1.0, sheet)
        + clouds_params.geometry.z * tower;
    return height >= col_top * 1.05;
}

// Fast macro density for local light/sky optical depth marches and shadow map.
float clouds_troposphere_density_fast(vec3 pos, float height) {
    if (height <= 0.0 || height >= troposphere_max_depth()) {
        return 0.0;
    }

    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float wind_shear = clouds_params.convection.w;

    vec2 shear = clouds_wind * (wind_shear * height / 25.0);
    vec2 column = troposphere_column(pos.xz + shear);
    float tower = clouds_tower_profile(column.y);
    float rise = mix(0.65, troposphere_peak_scale(), column.y);
    rise *= 1.0 - 0.18 * development * (1.0 - smoothstep(0.10, 0.55, column.x));
    float depth = base_depth * mix(rise, 1.0, sheet) + tower_height * tower;

    // Embedded convective towers break cleanly out of a stratus sheet as solid
    // billowing cumulus thunderheads rather than getting flattened by `sheet`.
    float tower_breakout = smoothstep(0.06, 0.34, tower * convective);
    float low_sheet = sheet * (1.0 - tower_breakout);

    float density_low = 0.0;
    float h_low = 0.0;
    float base = height / base_depth;
    if (column.x > eps && height < depth) {
        h_low = height / depth;
        float crown = smoothstep(0.14 + 0.14 * max(development, tower_breakout), 1.0, h_low);
        // Sculpted cumulus crowns tapering smoothly to rounded summits
        float core_cov = mix(column.x, max(column.x, 0.62 * tower_breakout), tower_breakout);
        float cu = core_cov * (1.0 - 0.68 * sqr(crown)) - 0.10 * sqr(crown);
        float st = column.x * dampen(
            clamp01(1.6 * h_low) * smoothstep(0.0, 0.12, h_low)
            * linear_step(0.0, 0.6, 1.0 - 0.8 * h_low)
        ) - 0.28 * smoothstep(0.20, 1.0, 0.8 * h_low);
        density_low = max0(mix(cu, st, low_sheet));
    }

    float anvil_frac, anvil_top;
    float anvil_density = troposphere_anvil_envelope(
        pos.xz, shear, height, anvil_frac, anvil_top
    );

    float base_density = max(density_low, anvil_density);
    if (base_density <= 0.0) {
        return 0.0;
    }

    float anvil_dom = anvil_density / max(density_low + anvil_density, eps);
    float local_sheet = sheet * (1.0 - max(tower_breakout, anvil_dom));

    vec2 wind_off = clouds_wind * world_age;
    vec3 world_pos = vec3(
        pos.x + cameraPosition.x * CLOUDS_SCALE + shear.x + wind_off.x,
        height,
        pos.z + cameraPosition.z * CLOUDS_SCALE + shear.y + wind_off.y
    );

    float h = mix(h_low, 0.82, anvil_dom);
    float macro_scale = (0.00018 / CLOUDS_VOLUMETRIC_SIZE)
        * mix(1.0, 0.82, anvil_dom);
    vec3 anvil_stretch = mix(vec3(1.0), vec3(0.62, 1.45, 0.62), anvil_dom);
    vec3 shape_coord = (world_pos * anvil_stretch) * macro_scale
        + vec3(0.08 * wind_off * macro_scale, 0.0).xzy;
    vec4 shape_sample = textureLod(SAMPLER_CLOUD_SHAPE, shape_coord, 0.0);

    float perlin_body = mix(0.50, shape_sample.r, 1.0 - 0.35 * local_sheet);
    float body_erosion = (1.0 - perlin_body)
        * mix(0.62, 0.24, local_sheet)
        * mix(1.0, 0.82, anvil_dom);
    float density = clamp01(
        (base_density - body_erosion * (1.0 - base_density))
        / max(1.0 - body_erosion * 0.55, 0.25)
    );
    if (density <= 0.0) {
        return 0.0;
    }

    float cauliflower = dot(shape_sample.gba, vec3(0.54, 0.32, 0.14));
    float floret_erosion = 1.0 - cauliflower;
    float carve_w = clamp(
        clouds_params.optics.w * mix(0.75, 1.08, smoothstep(0.04, 0.45, h)),
        0.0,
        0.46
    ) * (1.0 - 0.32 * local_sheet) * mix(1.0, 0.48, anvil_dom);
    float skin_mask = max(
        pow(clamp01(1.0 - density), 0.90),
        0.42 * (1.0 - smoothstep(0.02, 0.28, base))
    );
    density = clamp01(density - carve_w * floret_erosion * skin_mask);
    if (density <= 0.0) {
        return 0.0;
    }

    float edge_sharp = mix(
        mix(3.6, 8.2, smoothstep(0.03, 0.55, h)),
        mix(2.6, 5.2, h),
        local_sheet
    );
    edge_sharp = mix(edge_sharp, 0.45, anvil_dom);
    // Gentle edge lift in shadow marches: resolves crisp cauliflower lobes
    // without tripling interior optical depth and crushing cloud undersides.
    density = lift(clamp01(density), edge_sharp * 0.28 * smoothstep(0.0, 0.16, density));

    float base_billow = base - 0.10 * floret_erosion * (1.0 - 0.45 * local_sheet);
    float water = 0.12 + 0.88 * smoothstep(0.02, 0.48, base_billow);
    water *= mix(0.28, 1.0, max(smoothstep(0.03, 0.36, column.x), max(anvil_dom * 0.72, tower_breakout)));
    water = mix(water, 0.18 + 0.82 * smoothstep(0.06, 0.52, base_billow), local_sheet);
    water *= mix(1.0, 0.48, anvil_dom);
    float low_vfade = smoothstep(0.0, 0.05, base_billow)
        * (1.0 - smoothstep(0.88, 1.0, h_low));
    float shell_fade = 1.0 - smoothstep(0.90, 1.0, height / max(troposphere_max_depth(), 1.0));
    return density * water * mix(low_vfade, 1.0, anvil_dom) * shell_fade;
}

// Full unified tropospheric density field for primary rays (1x shape + 1x detail
// + 1x close-range micro-cauliflower fetch within ~14 km).
float clouds_troposphere_density(
    vec3 pos,
    float height,
    float detail_weight,
    float close_weight,
    out float out_height_frac,
    out float out_anvil_frac,
    out float out_col_top,
    out float out_crevice
) {
    out_height_frac = 0.5;
    out_anvil_frac = 0.0;
    out_col_top = height;
    out_crevice = 0.0;

    if (height <= 0.0 || height >= troposphere_max_depth()) {
        return 0.0;
    }

    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float wind_shear = clouds_params.convection.w;

    vec2 shear = clouds_wind * (wind_shear * height / 25.0);
    vec2 column = troposphere_column(pos.xz + shear);
    float tower = clouds_tower_profile(column.y);
    float rise = mix(0.65, troposphere_peak_scale(), column.y);
    rise *= 1.0 - 0.18 * development * (1.0 - smoothstep(0.10, 0.55, column.x));
    float depth = base_depth * mix(rise, 1.0, sheet) + tower_height * tower;
    out_col_top = depth;

    float tower_breakout = smoothstep(0.06, 0.34, tower * convective);
    float low_sheet = sheet * (1.0 - tower_breakout);

    // 1. Cumulus / Stratocumulus / Towering Congestus / Stratus envelope
    float density_low = 0.0;
    float h_low = 0.0;
    float base = height / base_depth;
    if (column.x > eps && height < depth) {
        h_low = height / depth;
        float crown = smoothstep(0.14 + 0.14 * max(development, tower_breakout), 1.0, h_low);
        float core_cov = mix(column.x, max(column.x, 0.62 * tower_breakout), tower_breakout);
        float cu = core_cov * (1.0 - 0.68 * sqr(crown)) - 0.10 * sqr(crown);
        float st = column.x * dampen(
            clamp01(1.6 * h_low) * smoothstep(0.0, 0.12, h_low)
            * linear_step(0.0, 0.6, 1.0 - 0.8 * h_low)
        ) - 0.28 * smoothstep(0.20, 1.0, 0.8 * h_low);
        density_low = max0(mix(cu, st, low_sheet));
    }

    // 2. Cumulonimbus Anvil cap (feathered downwind-flared ice shelf)
    float anvil_top;
    float anvil_density = troposphere_anvil_envelope(
        pos.xz, shear, height, out_anvil_frac, anvil_top
    );
    if (anvil_density > 0.0) {
        out_col_top = max(out_col_top, anvil_top);
    }

    float base_density = max(density_low, anvil_density);
    if (base_density <= 0.0) {
        return 0.0;
    }

    // High-altitude towers and overhanging anvils are never flattened by a
    // low-altitude stratus deck underneath them.
    float anvil_dom = anvil_density / max(density_low + anvil_density, eps);
    float local_sheet = sheet * (1.0 - max(tower_breakout, anvil_dom));

    vec2 wind_off = clouds_wind * world_age;
    vec3 world_pos = vec3(
        pos.x + cameraPosition.x * CLOUDS_SCALE + shear.x + wind_off.x,
        height,
        pos.z + cameraPosition.z * CLOUDS_SCALE + shear.y + wind_off.y
    );

    float h = mix(h_low, 0.82, anvil_dom);
    out_height_frac = clamp01(h);

    // 3. 3D Curl + High-frequency Fine Worley fetch (64^3 RGBA8)
    //    Keep extra advection small so temporal reprojection never smears close florets.
    vec3 curl = vec3(0.0);
    float fine_worley = 0.5;
    float micro_worley = 0.5;
    if (detail_weight > 0.01) {
        float detail_scale = 0.00095 / CLOUDS_VOLUMETRIC_SIZE;
        vec3 detail_pos = (world_pos + vec3(0.04 * wind_off, 0.0).xzy) * detail_scale;
        detail_pos = (2.0 / 3.0) * dot(detail_pos, vec3(1.0)) - detail_pos;
        vec4 curl_detail = textureLod(SAMPLER_CLOUD_DETAIL, detail_pos, 0.0);
        curl = curl_detail.rgb * 2.0 - 1.0;
        fine_worley = curl_detail.a;

        if (close_weight > 0.01) {
            vec3 micro_pos = detail_pos * 2.65 + curl * 0.035;
            micro_worley = textureLod(SAMPLER_CLOUD_DETAIL, micro_pos, 0.0).a;
        }
    }

    // 4. Cohesive 3D Perlin FBM body (shape.r) + horizontally streaked anvil ice
    float macro_scale = (0.00018 / CLOUDS_VOLUMETRIC_SIZE)
        * mix(1.0, 0.82, anvil_dom);
    float curl_warp = mix(0.018, 0.036, smoothstep(0.04, 0.75, h))
        * (1.0 - 0.35 * local_sheet) * detail_weight;
    vec3 anvil_stretch = mix(vec3(1.0), vec3(0.62, 1.45, 0.62), anvil_dom);
    vec3 shape_coord = (world_pos * anvil_stretch) * macro_scale
        + vec3(0.02 * wind_off * macro_scale, 0.0).xzy
        + curl * curl_warp;

    vec4 shape_sample = textureLod(SAMPLER_CLOUD_SHAPE, shape_coord, 0.0);

    float perlin_body = mix(0.50, shape_sample.r, 1.0 - 0.25 * local_sheet);
    float body_erosion = (1.0 - perlin_body)
        * mix(0.62, 0.32, local_sheet)
        * mix(0.86, 1.0, detail_weight)
        * mix(1.0, 0.82, anvil_dom);

    float density = clamp01(
        (base_density - body_erosion * (1.0 - base_density))
        / max(1.0 - body_erosion * 0.55, 0.25)
    );
    if (density <= 0.0) {
        return 0.0;
    }

    // 5. Cohesive multi-scale cauliflower Worley carving:
    //    - Outer silhouette uses cohesive medium Worley domes so thin cloud rims
    //      never shatter into detached floating micro-crumbs/confetti.
    //    - High-frequency fine/micro Worley sculpts crisp billow detail & micro-
    //      shadows directly onto the cohesive cloud body.
    float body_cohesion = smoothstep(0.08, 0.38, density);
    float cauliflower = dot(shape_sample.gba, vec3(0.54, 0.32, 0.14));
    float high_worley = mix(fine_worley, 0.65 * fine_worley + 0.35 * micro_worley, close_weight);
    float high_weight = (0.14 + 0.30 * body_cohesion) * detail_weight;
    float floret_field = mix(cauliflower, high_worley, high_weight);
    float floret_erosion = 1.0 - floret_field;
    float carve_w = clamp(
        clouds_params.optics.w * mix(0.78, 1.12, smoothstep(0.04, 0.45, h)),
        0.0,
        0.48
    ) * (1.0 - 0.32 * local_sheet) * mix(1.0, 0.48, anvil_dom);
    float skin_mask = max(
        pow(clamp01(1.0 - density), 0.90),
        0.45 * (1.0 - smoothstep(0.02, 0.28, base))
    );
    density = clamp01(density - carve_w * floret_erosion * skin_mask);
    if (density <= 0.0) {
        return 0.0;
    }
    // Concave micro-crease depth between Worley cauliflower domes (keeps rich
    // micro-shadows & billow outlines on the cohesive cloud surface).
    float micro_crevice = 1.0 - mix(cauliflower, high_worley, 0.48 * detail_weight);
    out_crevice = clamp01(micro_crevice * (0.28 + 0.72 * skin_mask))
        * (1.0 - 0.35 * local_sheet) * (1.0 - anvil_dom);

    // 6. Taut crisp dome outlines & sculpted 3D condensation base
    //    Ramp edge_sharp smoothly from 0 at wispy halo edges so stray low-density
    //    wisps never get inflated into hard detached specks.
    float edge_sharp = mix(
        mix(4.2, 8.6, smoothstep(0.03, 0.55, h)),
        mix(2.8, 5.4, h),
        local_sheet
    );
    edge_sharp = mix(edge_sharp, 0.45, anvil_dom);
    density = lift(clamp01(density), edge_sharp * smoothstep(0.0, 0.16, density));

    float base_billow = base - 0.11 * floret_erosion * (1.0 - 0.45 * local_sheet);
    float water = 0.12 + 0.88 * smoothstep(0.02, 0.48, base_billow);
    float core = smoothstep(0.03, 0.36, column.x);
    water *= mix(0.28, 1.0, max(core, max(anvil_dom * 0.72, tower_breakout)));
    water = mix(water, 0.18 + 0.82 * smoothstep(0.06, 0.52, base_billow), local_sheet);
    water *= mix(1.0, 0.48, anvil_dom);

    float low_vfade = smoothstep(0.0, 0.05, base_billow)
        * (1.0 - smoothstep(0.88, 1.0, h_low));
    float shell_fade = 1.0 - smoothstep(0.90, 1.0, height / max(troposphere_max_depth(), 1.0));
    return density * water * mix(low_vfade, 1.0, anvil_dom) * shell_fade;
}

// Fast local optical depth march toward light or sky; also reports a smoothed
// tail density from the outer steps so overhead tail extinction only applies
// inside buried cloud without single-sample jitter grain.
float clouds_troposphere_optical_depth(
    vec3 ray_origin,
    vec3 ray_dir,
    float dither,
    const uint step_count,
    float base_span,
    out float tail_density
) {
    float step_length = base_span / float(step_count);
    float depth = 0.0;
    float prev_d = 0.0;
    float last_d = 0.0;
    for (uint i = 0u; i < step_count; ++i) {
        vec3 sample_pos = ray_origin + ray_dir * (step_length * dither);
        float height = troposphere_height(sample_pos);
        if (height <= 0.0 || height > troposphere_max_depth()) {
            prev_d = last_d;
            last_d = 0.0;
            break;
        }
        float d = clouds_troposphere_density_fast(sample_pos, height);
        depth += d * step_length;
        prev_d = last_d;
        last_d = d;
        ray_origin += ray_dir * step_length;
        step_length *= 2.85;
    }
    tail_density = 0.45 * prev_d + 0.55 * last_d;
    return depth;
}

CloudsResult draw_troposphere_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither
) {
    if (clouds_params.low_shape.y < eps) {
        return clouds_not_hit;
    }

    float bottom = clouds_params.geometry.x;
    float max_depth = troposphere_max_depth();
    float r = length(air_viewer_pos);
    vec2 dists = intersect_spherical_shell(
        air_viewer_pos, ray_dir, bottom, bottom + max_depth
    );
    if (distance_to_terrain >= 0.0) {
        dists.y = min(dists.y, distance_to_terrain);
    }
    if (dists.y <= dists.x
        || (r < bottom
            && intersect_sphere(air_viewer_pos, ray_dir, min(r - 10.0, planet_radius)).y >= 0.0)) {
        return clouds_not_hit;
    }

    const float max_ray_length = CLOUDS_VOLUMETRIC_DISTANCE;
    float ray_length = min(dists.y - dists.x, max_ray_length);
    vec3 ray_origin = air_viewer_pos + ray_dir * dists.x;
    vec3 local_origin = (air_viewer_pos - vec3(0.0, bottom, 0.0))
        + ray_dir * dists.x;

    // Pure C-infinity functions of y^2 = ray_dir.y * ray_dir.y (ZERO smoothstep
    // kinks above/below horizon, ZERO cusp at y=0, ZERO jump at inner tangent).
    float y2 = ray_dir.y * ray_dir.y;
    float zenith_t = y2 / (y2 + 0.10);
    float expansion = clouds_params.geometry.z / max(max_depth, 1.0);
    float steps = mix(
        float(CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H),
        float(CLOUDS_VOLUMETRIC_PRIMARY_STEPS_Z),
        zenith_t
    );
    steps *= 1.0 + 0.58 * expansion;
#ifdef PROGRAM_DEFERRED0
    steps *= 0.45;
#endif
    uint max_iters = max(1u, uint(ceil(steps)));

    float span = dists.x == 0.0
        ? max_ray_length / (1.0 + 18.0 * y2)
        : ray_length;
    float near_scale = dists.x == 0.0
        ? 250.0
        : clamp(0.12 * dists.x + 420.0, 460.0, 6000.0);
    float step_ratio = exp2(log2(1.0 + span / near_scale) / max(steps, 1.0));
    float base_step = near_scale * (step_ratio - 1.0);

    bool moonlit = sun_dir.y < -0.04;
    vec3 to_light = moonlit ? moon_dir : sun_dir;
    float cosine = dot(ray_dir, to_light);
    vec3 phase = vec3(
        clouds_phase_single(cosine),
        clouds_phase_multi(cosine, vec3(0.50, 0.76, 0.14)),
        clouds_phase_multi(cosine, vec3(0.24, 0.40, 0.06))
    );
    // Physical sunlit ground bounce over the 2*pi lower hemisphere:
    // (2*pi) * (ground_albedo / pi) * max0(to_light.y) cancels the 1/(4*pi)
    // isotropic phase factor in clouds_scattering_orders (no double 1/pi!).
    float bounce = 0.56 * max0(to_light.y) * (1.0 - 0.65 * rainStrength);
    float extinction = clouds_params.optics.x;
    float albedo = clouds_params.optics.y / max(extinction, eps);
    float open_sky = clouds_params.low_shape.w * (1.0 - rainStrength);

    vec3 base_light_col = sunlight_color
        * atmosphere_transmittance(ray_origin, to_light);
    base_light_col = atmosphere_post_processing(base_light_col)
        * (moonlit ? moon_color : sun_color);

    vec3 top_light_col = base_light_col;
    float low_sun = smoothstep(0.24, -0.02, to_light.y);
    if (low_sun > 0.01 && max_depth > 1800.0) {
        vec3 high_origin = ray_origin + vec3(0.0, max_depth * 0.72, 0.0);
        top_light_col = sunlight_color
            * atmosphere_transmittance(high_origin, to_light);
        top_light_col = atmosphere_post_processing(top_light_col)
            * (moonlit ? moon_color : sun_color);
    }

    vec3 scattering_direct = vec3(0.0);
    float scattering_sky = 0.0;
    float transmittance = 1.0;
    float distance_sum = 0.0;

    float t_cur = 0.0;
    float cur_step = base_step;
    uint iter_limit = max_iters + 4u;

    for (uint i = 0u; i < iter_limit && t_cur < ray_length && transmittance > 0.01; ++i) {
        float remaining = ray_length - t_cur;
        float step_len = min(cur_step, remaining);
        float t = t_cur + step_len * dither;
        t_cur += step_len;
        cur_step *= step_ratio;

        vec3 pos = local_origin + ray_dir * t;
        float height = troposphere_height(pos);
        if (troposphere_is_empty(pos, height)) {
            continue;
        }

        float total_dist = dists.x + t;
#ifdef PROGRAM_DEFERRED0
        const float detail_weight = 0.0;
        const float close_weight = 0.0;
#else
        float detail_weight = 1.0 - smoothstep(2.6e4, 4.4e4, total_dist);
        float close_weight = 1.0 - smoothstep(5.0e3, 1.5e4, total_dist);
#endif
        float h_frac, anvil_frac, col_top, crevice;
        float density = clouds_troposphere_density(
            pos, height, detail_weight, close_weight, h_frac, anvil_frac, col_top, crevice
        );

        if (density < eps) {
            continue;
        }

        density *= 1.0 - smoothstep(0.84 * max_ray_length, max_ray_length, t);

        float step_tau = extinction * density * step_len;
        float step_trans = exp(-step_tau);
        float weight = transmittance * (1.0 - step_trans);

#ifdef PROGRAM_DEFERRED0
        const vec2 jitter = vec2(0.5);
        const uint light_steps = 3u;
#else
        vec2 jitter = vec2(0.5) + 0.34 * (
            fract(vec2(dither, 1.0 - dither) + float(i) * vec2(0.618034, 0.414214)) - 0.5
        );
        const uint light_steps = uint(CLOUDS_VOLUMETRIC_LIGHTING_STEPS);
#endif

        // Tight direct-sun self-shadowing (~30 m initial step growing 2.85x to
        // ~1.1 km + buried overhead tail) + sub-step cauliflower crease occlusion
        // carves crisp micro-shadows and sharp billow outlines across every fold.
        float light_span = 0.10 * clouds_params.geometry.y;
        float light_end_density;
        float light_depth = clouds_troposphere_optical_depth(
            pos, to_light, jitter.x, light_steps, light_span, light_end_density
        );
        float overhead_rem = max0(col_top - height - 700.0);
        light_depth += 0.28 * light_end_density * overhead_rem / max(to_light.y, 0.35);
        float light_tau = extinction * light_depth + 0.42 * crevice * detail_weight;

        // Sharp crest-vs-valley sky occlusion: open sunlit crests & exposed
        // vertical walls receive clean atmospheric blue skylight while deep
        // troughs, creases, and thick storm bases stay deeply occluded.
        float col_above = min(max0(col_top - height), 420.0);
        float sky_tau = extinction * density * col_above * 0.28 + 0.38 * crevice * detail_weight;
        float sky_probe_occ = 0.30 * density;
#ifndef PROGRAM_DEFERRED0
        float amb_blend = (1.0 - smoothstep(2.2e4, 3.8e4, total_dist))
            * float(CLOUDS_VOLUMETRIC_AMBIENT_STEPS > 0);
        if (amb_blend > 0.01) {
            float probe_dz = 0.22 * clouds_params.geometry.y * (0.65 + 0.35 * jitter.y);
            float sky_probe = clouds_troposphere_density_fast(
                pos + vec3(0.0, probe_dz, 0.0),
                height + probe_dz
            );
            float probed_tau = extinction * (0.50 * sky_probe + 0.08 * density) * col_above
                + 0.38 * crevice * detail_weight;
            sky_tau = mix(sky_tau, probed_tau, amb_blend);
            sky_probe_occ = mix(sky_probe_occ, sky_probe, amb_blend);
        }
#endif

        // Macro cloud-on-cloud shadowing (10-40 km shadows cast by TALLER
        // upstream towers/anvils onto lower clouds).
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
        if (to_light.y > 0.03) {
            vec3 scene_pos = gbufferModelViewInverse[3].xyz
                + ray_dir * (total_dist * rcp(CLOUDS_SCALE));
            vec2 shadow_uv = project_cloud_shadow_offset(
                transform(shadowModelView, scene_pos).xy / cloud_shadow_extent
            );
            if (clamp01(shadow_uv) == shadow_uv) {
                vec2 macro_sh = textureLod(colortex8, shadow_uv, 0.0).xy;
                float own_top_alt = (bottom - planet_radius) + max(height, col_top);
                float blocker_alt = cloud_intercept_height(macro_sh);
                float distinct_upper_blocker = smoothstep(
                    own_top_alt + 450.0, own_top_alt + 1800.0, blocker_alt
                );
                float macro_tau = -log(max(macro_sh.x, 0.04)) * distinct_upper_blocker;
                light_tau = max(light_tau, macro_tau * 0.85);
            }
        }
#endif

        // Crisp powder relief on cauliflower creases & sunlit billow rims
        float local_powder = 1.0 - 0.62 * exp(-2.8 * density * extinction * 140.0);
        local_powder *= 1.0 - 0.36 * crevice * detail_weight;
        float powder = mix(local_powder, 1.0, smoothstep(-0.15, 0.65, cosine));
        powder = mix(powder, 1.0, 0.30 * clouds_params.low_shape.z);

        float ground_tau = extinction * 0.26 * density * height
            + 0.35 * crevice * detail_weight;
        vec3 optical_depth = vec3(light_tau, sky_tau, ground_tau);
        vec2 source = clouds_scattering_source(
            optical_depth, phase, albedo, bounce, powder
        );

        // Physical sky-hemisphere illumination:
        // - Isolated fair-weather cumulus in open blue sky receive rich ambient
        //   sky-blue light from all 360 deg of surrounding sky even on undersides.
        // - Thick deep storm bases stay deeply occluded in moody slate-blue.
        float deep_storm = smoothstep(2200.0, 4800.0, col_top);
        float base_occlusion = mix(
            mix(0.86, 0.50, max(deep_storm, 0.75 * rainStrength)),
            1.0,
            smoothstep(0.0, 0.45, h_frac)
        );
        float side_tau = 0.055 * clouds_params.geometry.y * density * extinction;
        float side_sky = clouds_scattering_orders(
            side_tau, vec3(isotropic_phase), albedo, 1.0
        );
        float vertical_sky_open = mix(
            mix(0.45, 0.12, max(deep_storm, rainStrength)),
            1.0,
            smoothstep(0.05, 0.55, h_frac)
        );
        float sky_exposure = vertical_sky_open
            * mix(1.0, 0.48, smoothstep(0.06, 0.50, sky_probe_occ))
            * (1.0 - 0.42 * crevice * detail_weight);
        float lateral_fill = mix(0.32, 0.54, open_sky) * sky_exposure
            * mix(1.0, 0.65, rainStrength);
        source.y = source.y * base_occlusion
            + lateral_fill * max0(side_sky - source.y * base_occlusion);

        float alt_t = clamp01(height / max(max_depth * 0.78, 1.0));
        vec3 sample_light = mix(base_light_col, top_light_col, alt_t * low_sun);

        scattering_direct += weight * source.x * sample_light;
        scattering_sky += weight * source.y;
        distance_sum += t * weight;
        transmittance *= step_trans;
    }

    if (transmittance >= 1.0) {
        return clouds_not_hit;
    }
    float distance_to_cloud = dists.x + distance_sum / (1.0 - transmittance);
    if (transmittance <= 0.01) {
        transmittance = 0.0;
    }

    // Photographic midday white adaptation on sunlit cloud tops so sunlit
    // crests look crisp luminous white against cool sky-blue shadows.
    float daylight = smoothstep(0.18, 0.65, sun_dir.y);
    float dir_luma = dot(scattering_direct, luminance_weights_rec2020);
    scattering_direct = mix(scattering_direct, vec3(dir_luma), 0.45 * daylight);

    // Full atmospheric Rayleigh sky-light fill on shaded cloud faces
    float sky_fill_boost = mix(1.48, 1.15, rainStrength);
    vec3 cloud_hit_pos = air_viewer_pos + ray_dir * distance_to_cloud;
    vec3 radiance = clouds_aerial_perspective(
        scattering_direct + scattering_sky * sky_color * sky_fill_boost,
        transmittance,
        air_viewer_pos,
        cloud_hit_pos,
        ray_dir,
        clear_sky
    );
    return CloudsResult(
        vec4(radiance, scattering_sky),
        transmittance,
        distance_to_cloud,
        true
    );
}

#endif // INCLUDE_SKY_CLOUDS_TROPOSPHERE
