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

float troposphere_bottom() {
    return clouds_params.geometry.x - clouds_base_relief;
}

// Keep the root of each updraft close to its feeder bank. Upper lobes
// bend downwind progressively instead of leaning the entire column.
vec2 troposphere_shear(vec2 pos, float height) {
    float storm = clouds_storm_weight();
    float bend = smoothstep(0.20, 0.92, height / troposphere_max_depth());
    float shear = clouds_params.convection.w * mix(1.0, 0.20 + 0.57 * bend, storm);
    vec2 offset = clouds_wind * (shear * height / 25.0);
    float depth = clouds_params.geometry.y;
    if (storm > 0.0 && height > depth) {
        // Sample successive heights through different parts of the moving
        // bank. Neighbouring plumes share a root but billow independently.
        vec2 air = pos + camera_world_xz() * CLOUDS_SCALE + clouds_wind * world_age;
        vec2 uv = (air * 0.000006 + height * vec2(0.000011, -0.000009)) / CLOUDS_VOLUMETRIC_SIZE;
        vec2 lobe = textureLod(noisetex, uv, 0.0).xy - vec2(0.50, 0.43);
        offset += lobe * (storm * thunder_lobe_drift * depth * smoothstep(depth, 2.1 * depth, height));
    }
    return offset;
}

// Never scale the absolute wind/world offset by a per-sample density.
// Otherwise even a tiny change in ice fraction can jump entire noise tiles.
vec3 troposphere_shape_coord(vec3 world_pos, vec2 wind_off) {
    vec3 p = world_pos + vec3(0.02 * wind_off, 0.0).xzy;
    p.y += 0.28 * clouds_params.convection.y * max0(p.y - 2.0 * clouds_params.geometry.y);
    return p * (0.00020 / CLOUDS_VOLUMETRIC_SIZE);
}

vec2 troposphere_column(vec2 pos) {
#if defined CLOUDS_USE_LOCAL_COVERAGE_MAP
    return sample_clouds_coverage_map(pos);
#else
    return clouds_local_weather_field(pos);
#endif
}

// Measure altitude above the tangent plane at cloud base without catastrophic
// cancellation near planet_radius (6371 km).
float troposphere_height(vec3 local_pos) {
    float y = troposphere_bottom() + local_pos.y;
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
bool troposphere_is_empty(vec3 pos, float height, out vec2 shear, out vec2 col) {
    if (height <= 0.0 || height >= troposphere_max_depth()) {
        return true;
    }

    shear = troposphere_shear(pos.xz, height);
    col = troposphere_column(pos.xz + shear);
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
    return height >= col_top * 1.05 + 2.0 * clouds_base_relief;
}

// The base depends on horizontal position before shear. A vertical sky
// probe sees the same gust front, rain and base relief as the view sample.
vec4 troposphere_base_sample(vec2 pos) {
    vec2 world_xz = camera_world_xz() + pos * rcp(CLOUDS_SCALE);
    return clouds_base_field(noisetex, world_xz, world_age, rainStrength);
}

// Smooth turbulent ocean-wave underside displacement for rare Asperitas decks.
// World-space invariant and strictly gated on flat varying (0 ms when off).
float troposphere_asperitas_shift(vec2 pos_xz, float asperitas) {
    vec2 air = pos_xz + camera_world_xz() * CLOUDS_SCALE + clouds_wind * world_age;
    vec2 p = air * (0.000018 / CLOUDS_VOLUMETRIC_SIZE);
    vec2 along = clouds_wind_dir * dot(p, clouds_wind_dir);
    vec2 across = p - along;
    vec2 w_warp = textureLod(noisetex, p * 0.42 + 0.19, 0.0).xy - vec2(0.5, 0.43);
    vec2 w1 = textureLod(noisetex, 0.55 * across + 1.45 * along + 0.16 * w_warp, 0.0).xy;
    float w2 = textureLod(noisetex, 1.65 * p + 0.12 * (w1 - 0.5), 0.0).w;
    // Crested wave troughs that catch glancing light across the cloud ceiling.
    float swell = 1.0 - 2.0 * abs(w1.x - 0.5);
    float billow = 0.68 * (swell - 0.45) + 0.32 * (w2 - 0.5);
    return asperitas * clouds_base_relief * 1.38 * billow;
}

float troposphere_low_envelope(
    vec2 pos_xz, vec4 base, vec2 column, float height, float depth, float breakout,
    out float above_base, out float h_low
) {
    above_base = height;
    h_low = 0.0;
    if (column.x <= eps || height >= depth + 2.0 * clouds_base_relief) {
        return 0.0;
    }

    float rain = base.w;
    float asperitas = clouds_unpack_mid_wave(clouds_params).z;
    float base_shift = base.x;
    if (asperitas > 0.01) {
        base_shift = clamp(
            base_shift + troposphere_asperitas_shift(pos_xz, asperitas),
            -0.95 * clouds_base_relief,
            1.35 * clouds_base_relief
        );
    }
    above_base -= clouds_base_relief + base_shift;
    if (above_base <= 0.0 || above_base >= depth) {
        return 0.0;
    }

    h_low = above_base / depth;
    vec4 pattern = unpack_cloud_morph(clouds_params.optics.z);
    float flat_cap = pattern.y * (1.0 - breakout);
    float growth = max(clouds_params.low_shape.w, breakout);
    float crown_start = mix(0.26 + 0.18 * growth, 0.52, flat_cap);
    float crown = smoothstep(crown_start, 1.0, h_low);
    // Gently bevel the lowest perimeter inward in dry cumulus so smooth
    // condensation bases read as rounded pillowed bellies instead of a flat slice.
    float base_tuck = mix(mix(0.74, 1.0, rain), 1.0, smoothstep(0.0, 0.15, h_low));
    float cu = column.x * base_tuck * (1.0 - mix(0.64, 0.48, flat_cap) * sqr(crown))
        - 0.12 * sqr(crown) * crown;
    float st = column.x * dampen(
        clamp01(1.6 * h_low) * smoothstep(0.0, 0.12, h_low)
        * linear_step(0.0, 0.6, 1.0 - 0.8 * h_low)
    ) - 0.28 * smoothstep(0.20, 1.0, 0.8 * h_low);
    float envelope = mix(cu, st, clouds_params.low_shape.z * (1.0 - breakout));

    // Smooth stacked aerodynamic wave lenses (Altocumulus lenticularis).
    float lentic = clouds_unpack_special(clouds_params).z;
    if (lentic > 0.01) {
        float arch = sin(clamp01(h_low) * pi);
        // 2-3 stacked smooth horizontal laminae tapering toward the lens rim
        float laminae = 0.78 + 0.22 * cos(h_low * 2.5 * tau);
        float lens_taper = smoothstep(0.02, 0.48, column.x)
            * (1.0 - 0.30 * sqr(2.0 * h_low - 1.0));
        float lens_env = column.x * arch * laminae * lens_taper * 1.28;
        envelope = mix(envelope, lens_env, lentic);
    }
    if (rain > 0.0) {
        // Lower shreds in ordinary rain. The gap above their tips lets the
        // main layer stay visible through them. Measure from the local base
        // in deck thicknesses, independent of the height of any tower.
        float z = above_base / clouds_params.geometry.y;
        float scud = base.z * (1.0 - smoothstep(0.09, 0.27, z));
        float under = 1.0 - smoothstep(0.12, 0.45, z);
        float wet = envelope * (1.0 - 0.30 * under);

        // In a squall the outflow lifts the front edge into a sloping
        // shelf. Its outer face curls forward while the back blends into
        // the rain deck. Leave the updraft cores and upper lobes intact.
        float storm = smoothstep(0.18, 0.90, clouds_params.convection.x) * (1.0 - breakout);
        if (storm > 0.0 && z < 0.95) {
            float edge = base.y + 0.08 * (base.z - 0.5);
            float face = edge - 0.55 * (z - 0.27);
            float lip = 1.0 - smoothstep(0.04, 0.32, abs(face));
            float shelf = lip * (1.0 - smoothstep(0.07, 0.44, abs(z - 0.31)));
            // Subtle horizontal striations along the leading shelf face.
            shelf *= 1.0 + 0.08 * pattern.w * sin(z * 28.0);
            float inflow = (1.0 - smoothstep(-0.55, -0.08, edge))
                * (1.0 - smoothstep(0.48, 0.95, z));
            float recess = (1.0 - lip) * (1.0 - smoothstep(0.0, 0.72, abs(edge)));
            wet *= 1.0 - storm * max(thunder_inflow_thinning * inflow, 0.62 * under * recess);
            wet += storm * thunder_shelf_strength * smoothstep(0.05, 0.55, column.x) * shelf;
        }
        wet += mix(rain_scud_strength, thunder_scud_strength, storm) * column.x * scud;
        envelope = mix(envelope, min(1.0, wet), rain);
    }
    return max0(envelope);
}

// Callers have checked the shell bounds before sampling this column.
float clouds_troposphere_density_fast(
    vec3 pos, float height, vec2 shear, vec2 column, vec4 base_field
) {
    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float tower = clouds_tower_profile(column.y);
    float rise = mix(0.65, troposphere_peak_scale(), column.y);
    rise *= 1.0 - 0.18 * development * (1.0 - smoothstep(0.10, 0.55, column.x));
    float depth = base_depth * mix(rise, 1.0, sheet) + tower_height * tower;

    // Embedded convective towers break cleanly out of a stratus sheet as solid
    // billowing cumulus thunderheads rather than getting flattened by `sheet`.
    float tower_breakout = smoothstep(0.06, 0.34, tower * convective);
    float above_base, h_low;
    float density_low = troposphere_low_envelope(
        pos.xz, base_field, column, height, depth, tower_breakout, above_base, h_low
    );
    float base = above_base / base_depth;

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
    vec4 form = unpack_cloud_morph(clouds_params.optics.y);
    float body_scale = smoothstep(0.06, 0.30, column.x);
    float wet_cohesion = rainStrength * (1.0 - anvil_dom);
    float rim_keep = mix(mix(0.18, 1.0, body_scale), 1.0, wet_cohesion);
    float scud_protect = base_field.w * smoothstep(0.25, 0.70, base_field.z);
    float base_sm = form.x * body_scale * (1.0 - max(anvil_dom, 0.65 * scud_protect));
    float base_solid = form.y * body_scale * (1.0 - anvil_dom);
    float upper_dome = smoothstep(0.32, 0.72, h_low);
    float tower_carve = tower_breakout * mix(1.0, upper_dome, wet_cohesion);
    float surf_sm = form.z * rim_keep * (1.0 - 0.42 * tower_carve) * (1.0 - anvil_dom);
    float edge_soft = form.w * mix(mix(0.25, 1.0, body_scale), 1.0, wet_cohesion)
        * (1.0 - 0.45 * tower_carve);
    float base_zone = 1.0 - smoothstep(0.03, 0.34, base);
    float base_quiet = 1.0 - 0.80 * base_sm * base_zone;

    vec2 wind_off = clouds_wind * world_age;
    vec2 world_xz = pos.xz + camera_world_xz() * CLOUDS_SCALE + shear + wind_off;
    vec3 world_pos = vec3(world_xz.x, height, world_xz.y);

    float h = mix(h_low, 0.82, anvil_dom);
    vec3 shape_coord = troposphere_shape_coord(world_pos, wind_off);
    vec4 shape_sample = textureLod(SAMPLER_CLOUD_SHAPE, shape_coord, 0.0);

    float base_body_calm = max(max(local_sheet, 0.55 * wet_cohesion * (1.0 - tower_carve)), 0.28 * base_sm * base_zone);
    float lentic_fast = clouds_unpack_special(clouds_params).z;
    float perlin_body = mix(0.50, shape_sample.r, 1.0 - 0.28 * base_body_calm);
    float body_erosion = (1.0 - perlin_body)
        * mix(0.68, 0.26, base_body_calm)
        * mix(1.0, 0.80, anvil_dom)
        * (1.0 - 0.78 * lentic_fast);
    // Keep bold 3D convective turrets carving even in high-coverage walls
    float macro_mask = mix(0.42, 1.0, 1.0 - base_density);
    float density = clamp01(
        (base_density - body_erosion * macro_mask)
        / max(1.0 - body_erosion * 0.52, 0.25)
    );
    if (density <= 0.0) {
        return 0.0;
    }

    float cauliflower = dot(shape_sample.gba, vec3(0.52, 0.32, 0.16));
    cauliflower = mix(cauliflower, perlin_body, 0.48 * surf_sm * wet_cohesion);
    float floret_erosion = 1.0 - cauliflower;
    float carve_w = clamp(
        clouds_params.optics.w * mix(1.05, 1.52, smoothstep(0.04, 0.42, h)),
        0.0,
        0.64
    ) * (1.0 - 0.58 * surf_sm) * mix(1.0, 0.45, anvil_dom) * base_quiet
      * (1.0 - 0.90 * lentic_fast);
    float skin_top = mix(1.0, 0.58, surf_sm * wet_cohesion);
    float skin_mask = max(
        mix(0.28, skin_top, pow(clamp01(1.0 - density), 0.72)),
        0.44 * (1.0 - base_sm) * (1.0 - 0.65 * wet_cohesion) * (1.0 - smoothstep(0.02, 0.26, base))
    );
    density = clamp01(density - carve_w * floret_erosion * skin_mask);
    if (density <= 0.0) {
        return 0.0;
    }

    float edge_sharp = mix(
        mix(4.6, 8.6, smoothstep(0.03, 0.45, h)),
        mix(1.7, 3.6, h),
        edge_soft
    ) * mix(1.0, 0.72, base_sm * base_zone);
    edge_sharp = mix(edge_sharp, 0.50, anvil_dom);
    // Keep shadow density C1-smooth near zero (no hard cutoff cliff) so 4-step
    // light marches and ground cloud shadows stay rock-solid on thin edges.
    density = lift(clamp01(density), edge_sharp * 0.26 * smoothstep(0.0, 0.14, density));

    float dry_base_sm = base_sm * (1.0 - local_sheet);
    float base_undul = mix(
        0.10 * floret_erosion,
        0.15 * (1.0 - perlin_body) + 0.03 * floret_erosion,
        dry_base_sm
    );
    float base_billow = base - base_undul * (1.0 - 0.35 * local_sheet);
    float water_floor = mix(0.12, mix(0.22, 0.36, local_sheet), base_solid);
    float water = water_floor
        + (1.0 - water_floor) * smoothstep(0.02, mix(0.48, mix(0.28, 0.22, local_sheet), base_solid), base_billow);
    water *= mix(
        0.28, 1.0,
        max(smoothstep(0.03, mix(0.36, 0.24, base_solid), column.x), max(anvil_dom * 0.72, tower_breakout))
    );
    water = mix(water, 0.18 + 0.82 * smoothstep(0.06, 0.52, base_billow), local_sheet * (1.0 - 0.5 * base_solid));
    water *= mix(1.0, 0.48, anvil_dom);
    float low_vfade = smoothstep(0.0, mix(0.09, 0.145, dry_base_sm), base_billow)
        * (1.0 - smoothstep(0.88, 1.0, h_low));
    float shell_fade = 1.0 - smoothstep(0.90, 1.0, height / max(troposphere_max_depth(), 1.0));
    return density * water * mix(low_vfade, 1.0, anvil_dom) * shell_fade;
}

float clouds_troposphere_density_fast(vec3 pos, float height, vec4 base_field) {
    if (height <= 0.0 || height >= troposphere_max_depth()) return 0.0;
    vec2 shear = troposphere_shear(pos.xz, height);
    vec2 column = troposphere_column(pos.xz + shear);
    return clouds_troposphere_density_fast(pos, height, shear, column, base_field);
}

// Full unified tropospheric density field for primary rays (1x shape + 1x detail
// + gated close-range micro-cauliflower & directional lobe slope taps).
// All macro/medium shaping & condensation thresholds are strictly world-space
// invariant (independent of camera distance) so moving around clouds never
// deforms or waves their 3D surface.
float clouds_troposphere_density(
    vec3 pos,
    float height,
    vec2 shear,
    vec2 column,
    float detail_weight,
    float close_weight,
    bool compute_micro_slope,
    vec3 detail_light_dir,
    out float out_height_frac,
    out float above_base,
    out float out_anvil_frac,
    out float out_col_top,
    out float out_crevice,
    out float out_micro_shadow,
    out vec4 base_field
) {
    out_height_frac = 0.5;
    above_base = height;
    out_anvil_frac = 0.0;
    out_col_top = height;
    out_crevice = 0.0;
    out_micro_shadow = 0.0;

    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float tower = clouds_tower_profile(column.y);
    float rise = mix(0.65, troposphere_peak_scale(), column.y);
    rise *= 1.0 - 0.18 * development * (1.0 - smoothstep(0.10, 0.55, column.x));
    float depth = base_depth * mix(rise, 1.0, sheet) + tower_height * tower;
    float tower_breakout = smoothstep(0.06, 0.34, tower * convective);

    // 1. Cumulus / Stratocumulus / Towering Congestus / Stratus envelope
    base_field = troposphere_base_sample(pos.xz);
    float h_low;
    float density_low = troposphere_low_envelope(
        pos.xz, base_field, column, height, depth, tower_breakout, above_base, h_low
    );
    float base = above_base / base_depth;
    out_col_top = depth + (height - above_base);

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
    vec4 form = unpack_cloud_morph(clouds_params.optics.y);
    // Tiny fragments (low column.x) naturally keep crisp ragged breakup in dry
    // weather, while storm/rain openings stay smooth and cohesive on their rims.
    float body_scale = smoothstep(0.06, 0.30, column.x);
    float wet_cohesion = rainStrength * (1.0 - anvil_dom);
    float rim_keep = mix(mix(0.18, 1.0, body_scale), 1.0, wet_cohesion);
    float scud_protect = base_field.w * smoothstep(0.25, 0.70, base_field.z);
    float base_sm = form.x * body_scale * (1.0 - max(anvil_dom, 0.65 * scud_protect));
    float base_solid = form.y * body_scale * (1.0 - anvil_dom);
    // In storms, keep lower/mid cloud walls cohesive and smooth while allowing
    // upper convective domes (above the deck) to retain sculpted relief.
    float upper_dome = smoothstep(0.32, 0.72, h_low);
    float tower_carve = tower_breakout * mix(1.0, upper_dome, wet_cohesion);
    float surf_sm = form.z * rim_keep * (1.0 - 0.42 * tower_carve) * (1.0 - anvil_dom);
    float edge_soft = form.w * mix(mix(0.25, 1.0, body_scale), 1.0, wet_cohesion)
        * (1.0 - 0.45 * tower_carve);
    float base_zone = 1.0 - smoothstep(0.03, 0.34, base);
    float base_quiet = 1.0 - 0.80 * base_sm * base_zone;

    vec2 wind_off = clouds_wind * world_age;
    vec2 world_xz = pos.xz + camera_world_xz() * CLOUDS_SCALE + shear + wind_off;
    vec3 world_pos = vec3(world_xz.x, height, world_xz.y);

    float h = mix(h_low, 0.82, anvil_dom);
    out_height_frac = clamp01(h);

    // 3. 3D Curl + High-frequency Hemispherical Fine Worley fetch (64^3 RGBA8)
    //    Keep extra advection small so temporal reprojection never smears close florets.
    vec3 curl = vec3(0.0);
    float fine_worley = 0.5;
    float micro_worley = 0.5;
    vec3 detail_pos = vec3(0.0);
    if (detail_weight > 0.01) {
        float detail_scale = 0.00110 / CLOUDS_VOLUMETRIC_SIZE;
        detail_pos = (world_pos + vec3(0.04 * wind_off, 0.0).xzy) * detail_scale;
        detail_pos = (2.0 / 3.0) * dot(detail_pos, vec3(1.0)) - detail_pos;
        vec4 curl_detail = textureLod(SAMPLER_CLOUD_DETAIL, detail_pos, 0.0);
        curl = curl_detail.rgb * 2.0 - 1.0;
        fine_worley = curl_detail.a;

        if (close_weight > 0.01) {
            vec3 micro_pos = detail_pos * 2.75 + curl * 0.018;
            micro_worley = textureLod(SAMPLER_CLOUD_DETAIL, micro_pos, 0.0).a;
        }
    }

    // 4. Cohesive 3D Perlin-Worley convective body (shape.r) + anvil ice
    //    Keep curl subtle on cumulus crowns so boiling domes stay taut & convex.
    float lentic = clouds_unpack_special(clouds_params).z;
    float laminar = 1.0 - 0.88 * lentic;
    float curl_warp = mix(0.015, 0.008, smoothstep(0.05, 0.45, h))
        * mix(1.0, 1.45, max(max(local_sheet, wet_cohesion * (1.0 - tower_carve)), anvil_dom))
        * detail_weight * mix(1.0, 0.55, base_sm * base_zone) * laminar;
    vec3 shape_coord = troposphere_shape_coord(world_pos, wind_off) + curl * curl_warp;

    vec4 shape_sample = textureLod(SAMPLER_CLOUD_SHAPE, shape_coord, 0.0);

    float base_body_calm = max(max(local_sheet, 0.55 * wet_cohesion * (1.0 - tower_carve)), 0.28 * base_sm * base_zone);
    float perlin_body = mix(0.50, shape_sample.r, 1.0 - 0.25 * base_body_calm);
    float body_erosion = (1.0 - perlin_body)
        * mix(0.68, 0.28, base_body_calm)
        * mix(1.0, 0.80, anvil_dom)
        * (1.0 - 0.78 * lentic);

    // Keep bold 3D convective turrets carving even in high-coverage walls
    float macro_mask = mix(0.42, 1.0, 1.0 - base_density);
    float density = clamp01(
        (base_density - body_erosion * macro_mask)
        / max(1.0 - body_erosion * 0.52, 0.25)
    );
    if (density <= 0.0) {
        return 0.0;
    }

    // 5. Cohesive multi-scale hemispherical cauliflower Worley carving:
    //    All thresholds and carving weights are world-space invariant so clouds
    //    stay rock-solid when the camera moves.
    float body_cohesion = smoothstep(0.05, 0.30, density);
    float macro_billow = dot(shape_sample.gba, vec3(0.52, 0.32, 0.16));
    // In storms/rain, blend circular Worley bubbles toward broad Perlin flow
    // so openings and near walls read as smooth homogeneous storm air.
    macro_billow = mix(macro_billow, perlin_body, 0.48 * surf_sm * wet_cohesion);
    float micro_mix = 0.20 * (1.0 - 0.72 * surf_sm) * base_quiet;
    float fine_billow = mix(
        fine_worley,
        mix(fine_worley, micro_worley, micro_mix),
        close_weight
    );
    float high_weight = (0.24 + 0.38 * body_cohesion) * detail_weight
        * mix(1.0, 0.62, surf_sm) * (1.0 - 0.35 * surf_sm * wet_cohesion);
    float floret_field = mix(macro_billow, fine_billow, high_weight);
    float floret_erosion = 1.0 - floret_field;
    float carve_w = clamp(
        clouds_params.optics.w * mix(1.06, 1.54, smoothstep(0.04, 0.42, h)),
        0.0,
        0.66
    ) * (1.0 - 0.58 * surf_sm) * mix(1.0, 0.45, anvil_dom) * base_quiet * laminar;
    float skin_top = mix(1.0, 0.58, surf_sm * wet_cohesion);
    float skin_mask = max(
        mix(0.30, skin_top, pow(clamp01(1.0 - density), 0.72)),
        0.44 * (1.0 - base_sm) * (1.0 - 0.65 * wet_cohesion) * (1.0 - smoothstep(0.02, 0.26, base))
    );
    density = clamp01(density - carve_w * floret_erosion * skin_mask);
    if (density <= 0.0) {
        return 0.0;
    }
    // Smooth C1 condensation toe: suppresses wispy fog halos without creating
    // a hard step-function cliff that wobbles on thin close clouds during motion.
    float toe_blend = max(max(local_sheet, 0.62 * edge_soft), anvil_dom);
    density *= mix(smoothstep(0.0, 0.075, density), 1.0, toe_blend);

    // Pinched concave clefts between hemispherical Worley domes (convex dome
    // crests stay clean & bright while pinched valleys pick up deep relief).
    float fine_cleft = 1.0 - mix(macro_billow, fine_billow, 0.64 * detail_weight);
    float cleft_sharp = smoothstep(0.18, 0.84, fine_cleft);
    out_crevice = clamp01(cleft_sharp * (0.36 + 0.64 * skin_mask))
        * (1.0 - 0.42 * surf_sm) * base_quiet * (1.0 - anvil_dom) * laminar;

    // Directional sub-step micro-lobe slope toward the light (L1-cached 64^3
    // detail taps): gated to visible surface samples so buried interior steps
    // pay zero extra fetches.
    if (compute_micro_slope) {
        float fine_sun = textureLod(
            SAMPLER_CLOUD_DETAIL,
            detail_pos + detail_light_dir * 0.044,
            0.0
        ).a;
        float slope = fine_sun - fine_worley;
        if (close_weight > 0.01) {
            float micro_sun = textureLod(
                SAMPLER_CLOUD_DETAIL,
                detail_pos * 2.75 + curl * 0.018 + detail_light_dir * 0.046,
                0.0
            ).a;
            slope = mix(slope, mix(slope, micro_sun - micro_worley, micro_mix), close_weight);
        }
        out_micro_shadow = clamp(slope, -0.52, 0.56) * (0.48 + 0.52 * skin_mask)
            * detail_weight * (1.0 - 0.42 * surf_sm) * base_quiet * (1.0 - anvil_dom) * laminar;
    }

    // 6. Taut crisp condensation boundary & sculpted 3D base (anti-aliased at
    //    long distance where step length widens beyond floret scale)
    float edge_sharp = mix(
        mix(3.6, 6.8, smoothstep(0.04, 0.45, h)) * mix(0.45, 1.0, detail_weight),
        mix(1.7, 3.6, h),
        edge_soft
    ) * mix(1.0, 0.72, base_sm * base_zone);
    edge_sharp = mix(edge_sharp, 0.50, anvil_dom);
    density = lift(clamp01(density), edge_sharp * smoothstep(0.0, 0.14, density));

    float dry_base_sm = base_sm * (1.0 - local_sheet);
    float base_undul = mix(
        0.11 * floret_erosion,
        0.15 * (1.0 - perlin_body) + 0.03 * floret_erosion,
        dry_base_sm
    );
    float base_billow = base - base_undul * (1.0 - 0.35 * local_sheet);
    float water_floor = mix(0.12, mix(0.22, 0.36, local_sheet), base_solid);
    float water = water_floor
        + (1.0 - water_floor) * smoothstep(0.02, mix(0.48, mix(0.28, 0.22, local_sheet), base_solid), base_billow);
    float core = smoothstep(0.03, mix(0.36, 0.24, base_solid), column.x);
    water *= mix(0.28, 1.0, max(core, max(anvil_dom * 0.72, tower_breakout)));
    water = mix(water, 0.18 + 0.82 * smoothstep(0.06, 0.52, base_billow), local_sheet * (1.0 - 0.5 * base_solid));
    water *= mix(1.0, 0.48, anvil_dom);

    float low_vfade = smoothstep(0.0, mix(0.09, 0.145, dry_base_sm), base_billow)
        * (1.0 - smoothstep(0.88, 1.0, h_low));
    float shell_fade = 1.0 - smoothstep(0.90, 1.0, height / max(troposphere_max_depth(), 1.0));
    return density * water * mix(low_vfade, 1.0, anvil_dom) * shell_fade;
}

// Fast local optical depth march toward light or sky; reports a smoothed tail
// density from outer steps so overhead tail extinction only applies inside
// buried cloud without single-sample jitter grain.
float clouds_troposphere_optical_depth(
    vec3 ray_origin,
    vec3 ray_dir,
    float dither,
    uint step_count,
    float first_step,
    out float tail_density
) {
    // Evaluate slow-varying regional climate once near the optical-depth center
    // of the solar march instead of repeating it on every step.
    vec2 mid_world_xz = camera_world_xz()
        + (ray_origin.xz + ray_dir.xz * (first_step * 4.0)) * rcp(CLOUDS_SCALE);
    vec2 base_region = clouds_base_region(noisetex, mid_world_xz, world_age, rainStrength);
    // At low sun angles, a horizontal cloud deck has a 1/sin(elev) longer
    // slant path; stretch outer march steps obliquely while keeping step 0
    // fine for crisp near-surface floret shadows.
    float deck_w = max(rainStrength, clouds_params.low_shape.z);
    float oblique = clamp(0.45 / max(ray_dir.y, 0.06), 1.0, mix(3.2, 7.0, deck_w));
#if !defined PROGRAM_DEFERRED0 && CLOUDS_VOLUMETRIC_LIGHTING_STEPS == 3
    // Match the 4-step solar march span on 3-step presets so low/medium keep
    // the same shadow depth at low sun and under storms.
    float step_growth = 4.10 * pow(oblique, mix(0.36, 0.52, deck_w));
#else
    float step_growth = 2.65 * pow(oblique, mix(0.28, 0.42, deck_w));
#endif
    float step_length = first_step;
    float depth = 0.0;
    float prev_d = 0.0;
    float last_d = 0.0;
    for (uint i = 0u; i < step_count; ++i) {
#ifdef PROGRAM_DEFERRED0
        const float step_dither = 0.5;
#else
        // Full [0, 1) per-step stratified jitter so every sub-interval along
        // the light ray is covered across frames (zero blind gaps / echoed
        // dark shadow ovals or horizontal stripes on close cloud walls).
        float step_dither = fract(dither + float(i) * 0.38196601);
#endif
        vec3 sample_pos = ray_origin + ray_dir * (step_length * step_dither);
        float height = troposphere_height(sample_pos);
        if (height <= 0.0 || height > troposphere_max_depth()) {
            prev_d = last_d;
            last_d = 0.0;
            break;
        }
        vec2 sample_world_xz = camera_world_xz() + sample_pos.xz * rcp(CLOUDS_SCALE);
        vec4 sample_base = clouds_base_field_from_region(
            noisetex, sample_world_xz, world_age, base_region, false
        );
        float d = clouds_troposphere_density_fast(sample_pos, height, sample_base);
        depth += d * step_length;
        prev_d = last_d;
        last_d = d;
        ray_origin += ray_dir * step_length;
        step_length *= step_growth;
    }
    tail_density = 0.45 * prev_d + 0.55 * last_d;
    return depth;
}

CloudsResult draw_troposphere_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
    if (clouds_params.low_shape.y < eps) {
        return clouds_not_hit;
    }

    float bottom = troposphere_bottom();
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
    steps *= (1.0 + 0.58 * expansion) * 1.25;
#ifdef PROGRAM_DEFERRED0
    steps *= 0.38;
#endif
    uint max_iters = max(1u, uint(ceil(steps)));

    // Continuous C-infinity exponential step schedule t(u) = near_scale * (r^u - 1)
    // with no discontinuity when entering the cloud shell (dists.x -> 0).
    float span = ray_length;
    float near_scale = clamp(170.0 + 0.10 * dists.x, 170.0, 5600.0);
    float log2_r = log2(1.0 + span / near_scale) / max(steps, 1.0);
    float step_ratio = exp2(log2_r);
    float r_half = sqrt(step_ratio);

    bool moonlit = sun_dir.y < -0.04;
    vec3 to_light = moonlit ? moon_dir : sun_dir;
    vec3 detail_light_dir = (2.0 / 3.0) * dot(to_light, vec3(1.0)) - to_light;
    // Physical sunlit ground bounce over the 2*pi lower hemisphere, scaled to
    // typical Overworld terrain albedo (~0.16) accounting for the multi-scattering
    // gain of clouds_scattering_orders and synoptic overcast shadowing.
    float bounce = 0.22 * max0(to_light.y) * (1.0 - 0.55 * clouds_overcast_factor());
    float extinction = clouds_params.optics.x;
    float albedo = mix(1.0, 0.965, rainStrength);
    float open_sky = clouds_params.low_shape.w * (1.0 - rainStrength);
    float low_sun = smoothstep(0.24, -0.02, to_light.y);

    // Accumulate scalar base/top direct weights and multiply by the deferred
    // atmospheric light colours after the march. This avoids holding 9 live
    // VGPRs across the raymarch and skips atmosphere_transmittance on misses.
    float scatter_direct_base = 0.0;
    float scatter_direct_top = 0.0;
    float scattering_sky = 0.0;
    float transmittance = 1.0;
    float distance_sum = 0.0;

    float r_pow = exp2(log2_r * dither);
#ifndef PROGRAM_DEFERRED0
    float t_prev_empty = 0.0;
    bool refining = false;
    float fine_t = 0.0;
    float fine_hi = 0.0;
    float fine_step = 0.0;
    uint fine_empty_streak = 0u;
    uint fine_total_budget = 0u;
    uint iter_limit = max_iters + 14u;
#else
    uint iter_limit = max_iters + 4u;
#endif

    // Share one density evaluation between the march and the three
    // bisection probes. Only integration steps consume the march budget.
    int bisections_left = 0;
    uint i = 0u;
    while (i < iter_limit && transmittance > 0.01) {
        float t;
        float step_len;
#ifndef PROGRAM_DEFERRED0
        if (bisections_left > 0) {
            t = 0.5 * (fine_t + fine_hi);
            step_len = 0.0;
        } else if (refining) {
            float remaining = ray_length - fine_t;
            if (remaining <= 0.0) {
                break;
            }
            step_len = min(fine_step, remaining);
            float fd = fract(dither + 0.38196601 + float(fine_total_budget) * 0.61803399);
            t = fine_t + step_len * fd;
            fine_t += step_len;
            fine_step *= max(1.24, step_ratio);
            ++fine_total_budget;
        } else
#endif
        {
            t = near_scale * (r_pow - 1.0);
            if (t >= ray_length) {
                break;
            }
            float cell_lo = (i == 0u) ? 0.0 : max(0.0, near_scale * (r_pow / r_half - 1.0));
            float cell_hi = min(ray_length, near_scale * (r_pow * r_half - 1.0));
            step_len = max(cell_hi - cell_lo, 1.0);
            r_pow *= step_ratio;
        }

        vec3 pos = local_origin + ray_dir * t;
        float height = troposphere_height(pos);
        vec2 shear, column;
        float total_dist = dists.x + t;
#ifdef PROGRAM_DEFERRED0
        const float detail_weight = 0.0;
        const float close_weight = 0.0;
        const bool compute_micro_slope = false;
#else
        float detail_weight = 1.0 - smoothstep(1.2e4, 3.0e4, total_dist);
        float close_weight = 1.0 - smoothstep(5.0e3, 1.4e4, total_dist);
        // Smooth C-infinity optical-skin step target: resolves close cloud
        // walls (~28-45 m) without blurring mid-range clouds at low pitch,
        // while relaxing quadratically at long range.
        float target_fine = 28.0 + 0.006 * total_dist + 4.5e-7 * total_dist * total_dist;
        bool will_refine = !refining && fine_total_budget < 12u
            && step_len > target_fine * 1.05 && t > t_prev_empty
            && (i > 0u || dists.x > 0.0);
        bool compute_micro_slope = bisections_left == 0 && !will_refine
            && detail_weight > 0.01 && transmittance > 0.50;
#endif
        vec4 base_field;
        float h_frac, above_base, anvil_frac, col_top, crevice, micro_shadow;
        float density = 0.0;
        if (!troposphere_is_empty(pos, height, shear, column)) {
            density = clouds_troposphere_density(
                pos, height, shear, column, detail_weight, close_weight,
                compute_micro_slope, detail_light_dir,
                h_frac, above_base, anvil_frac, col_top, crevice, micro_shadow, base_field
            );
        }

#ifndef PROGRAM_DEFERRED0
        if (bisections_left > 0) {
            if (density >= eps) fine_hi = t;
            else fine_t = t;
            --bisections_left;
            continue;
        }
#endif
        ++i;
        if (density < eps) {
#ifndef PROGRAM_DEFERRED0
            t_prev_empty = t;
            if (refining) {
                if (fine_t >= fine_hi) {
                    ++fine_empty_streak;
                }
                if (fine_empty_streak >= 2u) {
                    float u_now = log2(1.0 + fine_t / near_scale) / max(log2_r, 1e-6);
                    float u_next = floor(u_now - dither) + 1.0 + dither;
                    r_pow = exp2(log2_r * u_next);
                    refining = false;
                }
            }
#endif
            continue;
        }

#ifndef PROGRAM_DEFERRED0
        if (will_refine) {
            // Narrow the bracket before integrating the sunlit skin.
            bisections_left = 3;
            refining = true;
            fine_t = t_prev_empty;
            fine_hi = t;
            fine_step = target_fine;
            fine_empty_streak = 0u;
            continue;
        }

        if (refining) {
            fine_empty_streak = 0u;
        }
#endif

        density *= 1.0 - smoothstep(0.84 * max_ray_length, max_ray_length, t);

        float step_tau = extinction * density * step_len;
        float step_trans = exp(-step_tau);
        float weight = transmittance * (1.0 - step_trans);

#ifdef PROGRAM_DEFERRED0
        const uint light_steps = 3u;
#else
        // Keep the solar-march step count constant across transmittance so
        // crossing transmittance = 0.25 never shortens the optical-depth span
        // and creates a peeling bright contour shell inside near cloud edges.
        const uint light_steps = uint(CLOUDS_VOLUMETRIC_LIGHTING_STEPS);
#endif

        // World-space invariant direct-sun self-shadowing (independent of
        // camera distance so moving near clouds never slides or waves shadows).
        // In rain/stratus decks, widen the near-base span so hanging scud/lips
        // probe cleanly into the main deck above instead of escaping through
        // base-relief gaps and glowing white underneath a storm.
        float light_span = mix(0.115, 0.165, max(rainStrength, clouds_params.low_shape.z))
            * clouds_params.geometry.y;
        float first_light_step = light_span / max(float(CLOUDS_VOLUMETRIC_LIGHTING_STEPS), 1.0);
        float light_end_density;
        float light_depth = clouds_troposphere_optical_depth(
            pos, to_light, light_dither.x, light_steps, first_light_step, light_end_density
        );
        float overhead_rem = max0(col_top - height - 700.0);
        light_depth += 0.30 * light_end_density * overhead_rem / max(to_light.y, 0.14);
        // World-space local self-extinction of the sunlit entry skin: thin
        // margins let sunlight bleed brightly through exposed rims without
        // punching false light through deep storm-deck optical depth.
        float thin_margin = 1.0 - smoothstep(0.06, 0.48, density);
        float raw_light_tau = extinction * (light_depth + 14.0 * density);
        raw_light_tau *= mix(
            1.0,
            0.52,
            thin_margin * smoothstep(0.15, 0.75, transmittance)
                * exp(-0.22 * raw_light_tau) * (1.0 - 0.85 * rainStrength)
        );
        float sun_lit_mask = exp(-0.42 * raw_light_tau);
        float surface_detail = detail_weight * (0.30 + 0.70 * transmittance);
        float micro_tau = 0.95 * max0(micro_shadow)
            + 1.35 * min(micro_shadow, 0.0) * mix(0.35, 1.0, sun_lit_mask);
        float light_tau = max0(raw_light_tau + 0.28 * crevice * surface_detail + micro_tau);

        // Luminous sky-hemisphere occlusion: open sunlit crests & exposed
        // vertical tower walls receive clean atmospheric blue skylight (never
        // collapsing to charcoal smoke under overhanging domes) while pinched
        // cauliflower clefts and thick storm bases keep sculpted cool depth.
        float col_above = min(max0(col_top - height), 280.0);
        float sky_tau = extinction * density * col_above * 0.20 + 0.20 * crevice * surface_detail;
        float sky_probe_occ = 0.24 * density;
#ifndef PROGRAM_DEFERRED0
        float amb_blend = (1.0 - smoothstep(2.2e4, 3.8e4, total_dist))
            * float(CLOUDS_VOLUMETRIC_AMBIENT_STEPS > 0)
            * smoothstep(0.08, 0.45, transmittance);
        if (amb_blend > 0.01) {
            float probe_dz = 0.16 * clouds_params.geometry.y * (0.65 + 0.35 * light_dither.y);
            float sky_probe = clouds_troposphere_density_fast(
                pos + vec3(0.0, probe_dz, 0.0),
                height + probe_dz, base_field
            );
            float probed_tau = extinction * (0.24 * sky_probe + 0.06 * density) * col_above
                + 0.20 * crevice * surface_detail;
            sky_tau = mix(sky_tau, probed_tau, amb_blend);
            sky_probe_occ = mix(sky_probe_occ, sky_probe, amb_blend);
        }
#endif
        // Near the cloud base, local density and the short vertical probe can
        // sit inside the low-density condensation ramp or scud gap. Enforce a
        // physical floor from the overlying cloud column while keeping thin
        // creases and margins luminous so overcast decks retain sculpted contrast.
        float form_solid = unpack_cloud_morph(clouds_params.optics.y).y;
        float deck_cover = smoothstep(0.18, 0.72, column.x);
        float deck_above = max0(col_top - height - mix(280.0, 190.0, form_solid));
        // Only open thin sky-fill creases on stratus/overcast decks so cumulus
        // undersides do not pick up a bright bluish halo along low_vfade.
        float crease_open = mix(
            1.0,
            mix(0.45, 1.0, smoothstep(0.04, 0.32, density)),
            clouds_params.low_shape.z
        );
        float deck_sky_tau = extinction * deck_above * deck_cover
            * mix(0.015, 0.025, max(max(rainStrength, clouds_params.low_shape.z), 0.65 * form_solid))
            * crease_open;
        sky_tau = min(max(sky_tau, deck_sky_tau + 0.24 * crevice * surface_detail), 3.2);
        sky_probe_occ = max(
            sky_probe_occ,
            0.32 * deck_cover * smoothstep(0.0, 920.0, deck_above)
        );

        // The short sky probe can end in a gap between scud and the main
        // deck. Keep the longer-range shadow estimate for that case.
        float overhead_shadow = 0.0;
        float local_bounce = bounce * mix(0.45, 1.0, 1.0 - deck_cover);
        // Macro cloud-on-cloud shadowing (10-40 km shadows cast by TALLER
        // upstream towers/anvils onto lower clouds, plus overhead overcast/rain
        // deck occlusion on hanging storm undersides and gust-front lips).
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
        if (to_light.y > 0.025) {
            vec3 scene_pos = gbufferModelViewInverse[3].xyz
                + ray_dir * (total_dist * rcp(CLOUDS_SCALE));
            vec2 shadow_uv = project_cloud_shadow_offset(
                transform(shadowModelView, scene_pos).xy / cloud_shadow_extent
            );
            if (clamp01(shadow_uv) == shadow_uv) {
                vec2 macro_sh = textureLod(colortex8, shadow_uv, 0.0).xy;
                local_bounce = bounce * mix(0.40, 1.0, macro_sh.x);
                float macro_occ = 1.0 - macro_sh.x;
                float sample_alt = (bottom - planet_radius) + height;
                float own_top_alt = (bottom - planet_radius)
                    + max(height, max(col_top, clouds_params.geometry.y));
                float blocker_alt = cloud_intercept_height(macro_sh);
                // 2D column-projected macro shadows are only geometrically valid
                // above low sun angles (at grazing sun, the 2D shadow map slices
                // obliquely across 3D vertical walls and self-shadows sunlit faces).
                float high_sun = smoothstep(0.16, 0.36, to_light.y);
                float thick_blocker = smoothstep(0.18, 0.55, macro_occ);
                float distinct_upper_blocker = smoothstep(
                    own_top_alt + 850.0, own_top_alt + 2400.0, blocker_alt
                ) * high_sun * thick_blocker;
                // prepare1 marches bottom-up and stops once shadow.x <= 0.005,
                // so at low sun a thick storm deck blocks horizontally near
                // sample_alt. Gate to undersides beneath a deep overlying deck
                // so exposed sunlit tops and outer towers are never darkened.
                float low_zone = 1.0 - smoothstep(0.16, 0.68, above_base / clouds_params.geometry.y);
                float oblique_alt = mix(-180.0, 120.0, smoothstep(0.08, 0.30, to_light.y));
                float under_deck = smoothstep(
                    sample_alt + oblique_alt, sample_alt + oblique_alt + 360.0, blocker_alt
                ) * low_zone * smoothstep(200.0, 820.0, deck_above)
                  * max(rainStrength, clouds_params.low_shape.z)
                  * smoothstep(0.025, 0.08, to_light.y);
                float blocker_w = max(distinct_upper_blocker, under_deck);
                overhead_shadow = blocker_w * macro_occ;
                float macro_tau = -log(max(macro_sh.x, 0.002)) * blocker_w;
                // prepare1 terminates at shadow.x <= 0.005 (tau >= 5.3); deep
                // storm decks saturating the map carry much higher multi-scatter tau.
                float deep_deck = smoothstep(0.03, 0.004, macro_sh.x) * under_deck;
                macro_tau = max(macro_tau, 24.0 * deep_deck);
                light_tau = max(light_tau, macro_tau * 0.85);
            }
        }
#endif

        // Physical Beer-Powder relief (Schneider / Nubis): sculpts plump
        // backlit-away domes and darkens concave folds without muting forward
        // silver-lining rims.
        float optical_powder = 1.0 - 0.48 * exp(-2.2 * max(light_tau, 0.08));
        float local_powder = mix(0.74, 1.0, optical_powder)
            * (1.0 - 0.14 * crevice * surface_detail);
        float cosine = dot(ray_dir, to_light);
        float powder = mix(local_powder, 1.0, smoothstep(-0.10, 0.60, cosine));
        powder = mix(powder, 1.0, 0.35 * clouds_params.low_shape.z);

        float ground_tau = extinction * 0.24 * density * max0(above_base)
            + 0.18 * crevice * surface_detail;
        // Thin lower wisps have low local optical depth in both directions.
        // Under a storm the ceiling still blocks sky and shades the ground
        // supplying the bounce. Fade with actual distance from the local
        // base, independent of the kilometres of tower above it.
        float underside = 1.0 - smoothstep(0.04, 0.43, above_base / clouds_params.geometry.y);
        float ceiling = max(overhead_shadow, smoothstep(0.02, 0.30, sky_probe_occ));
        float shelter = thunder_base_shelter * clouds_storm_weight() * underside
            * mix(0.38, 1.0, ceiling);
        sky_tau = max(sky_tau, 2.25 * shelter);
        vec3 optical_depth = vec3(light_tau, sky_tau, ground_tau);
        vec3 phase = vec3(
            clouds_phase_single(cosine),
            clouds_phase_multi(cosine, vec3(0.50, 0.76, 0.14)),
            clouds_phase_multi(cosine, vec3(0.24, 0.40, 0.06))
        );
        vec2 source = clouds_scattering_source(
            optical_depth, phase, albedo, local_bounce * (1.0 - shelter), powder
        );

        // Physical sky-hemisphere illumination:
        // Vertical cumulus walls face half an open blue sky hemisphere even
        // beneath overhanging turrets, so keep lateral sky-blue fill luminous
        // on exposed walls while deepening pinched clefts and storm undersides.
        float deep_storm = smoothstep(2800.0, 5800.0, col_top);
        float base_occlusion = mix(
            mix(0.90, 0.68, max(deep_storm, 0.55 * rainStrength)),
            1.0,
            smoothstep(0.0, 0.38, h_frac)
        );
        float side_tau = 0.042 * clouds_params.geometry.y * density * extinction;
        float side_sky = clouds_scattering_orders(
            side_tau, vec3(isotropic_phase), albedo, 1.0
        );
        // Flat undersides beneath thick cloud columns face the ground rather
        // than the open sky hemisphere, while outer edges and walls stay open.
        float storm_sky_dim = max(deep_storm * 0.65, 0.60 * rainStrength);
        float base_wall_floor = mix(
            mix(0.62, 0.42, storm_sky_dim),
            mix(0.24, 0.14, storm_sky_dim),
            deck_cover
        );
        float wall_sky_open = mix(
            base_wall_floor,
            1.0,
            smoothstep(0.08, 0.44, h_frac)
        );
        float sky_exposure = wall_sky_open
            * mix(1.0, 0.72, smoothstep(0.08, 0.55, sky_probe_occ))
            * (1.0 - 0.20 * crevice * surface_detail);
        float lateral_fill = mix(0.46, 0.66, open_sky) * sky_exposure * (1.0 - shelter)
            * mix(1.0, 0.82, rainStrength);
        source.y = source.y * base_occlusion
            + lateral_fill * max0(side_sky - source.y * base_occlusion);

        float alt_w = clamp01(height / max(max_depth * 0.78, 1.0)) * low_sun;
        float dir_w = weight * source.x;
        scatter_direct_base += dir_w * (1.0 - alt_w);
        scatter_direct_top += dir_w * alt_w;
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

    vec3 base_light_col = sunlight_color
        * atmosphere_transmittance(ray_origin, to_light);
    base_light_col = atmosphere_post_processing(base_light_col)
        * (moonlit ? moon_color : sun_color);

    vec3 top_light_col = base_light_col;
    if (low_sun > 0.01 && max_depth > 1800.0) {
        vec3 high_origin = ray_origin + vec3(0.0, max_depth * 0.72, 0.0);
        top_light_col = sunlight_color
            * atmosphere_transmittance(high_origin, to_light);
        top_light_col = atmosphere_post_processing(top_light_col)
            * (moonlit ? moon_color : sun_color);
    }

    vec3 scattering_direct = scatter_direct_base * base_light_col
        + scatter_direct_top * top_light_col;

    // Calibrate direct & sky-fill balance for accurate surface-skin integration
    // so sunlit crests stay rich/warm instead of clipping bright white and
    // shaded valleys preserve deep cool contrast.
    scattering_direct *= 0.80;
    float daylight = smoothstep(0.18, 0.65, sun_dir.y);
    float dir_luma = dot(scattering_direct, luminance_weights_rec2020);
    scattering_direct = mix(scattering_direct, vec3(dir_luma), 0.45 * daylight);

    // Multi-scattered ambient sky fill: preserve overall luminance/presence
    // while tempering excessive zenith-Rayleigh blue cast on cumulus undersides,
    // evening twilight, and night clouds so they match the scene's color grade.
    float twilight_night = 1.0 - smoothstep(-0.04, 0.24, sun_dir.y);
    float sky_fill_boost = mix(1.46, 1.24, rainStrength) * mix(1.0, 0.92, twilight_night);
    vec3 sky_fill = scattering_sky * sky_color * sky_fill_boost;
    float sky_fill_luma = dot(sky_fill, luminance_weights_rec2020);
    sky_fill = mix(sky_fill, vec3(sky_fill_luma), mix(0.30, 0.78, twilight_night));
    vec3 cloud_hit_pos = air_viewer_pos + ray_dir * distance_to_cloud;
    vec3 radiance = clouds_aerial_perspective(
        scattering_direct + sky_fill,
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
