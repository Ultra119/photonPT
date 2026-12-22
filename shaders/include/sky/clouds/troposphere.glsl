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
    return 2.15 + 0.90 * clouds_params.low_shape.w;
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

// Local density always starts near zero, even below a thick cloud. Use
// column coverage to separate that condensation ramp from wispy edges.
float troposphere_base_body(float coverage, float h, float nimbo) {
    return smoothstep(0.165, 0.265, coverage)
        * (1.0 - smoothstep(0.14, 0.38, h)) * (1.0 - 0.40 * nimbo);
}

// Never scale the absolute wind/world offset by a per-sample density.
// Otherwise even a tiny change in ice fraction can jump entire noise tiles.
vec4 troposphere_shape_sample(vec3 world_pos, vec2 wind_off, float nimbo, float base_body) {
    vec3 p = world_pos + vec3(0.02 * wind_off, 0.0).xzy;
    p.y += 0.28 * clouds_params.convection.y * max0(p.y - 2.0 * clouds_params.geometry.y);
    p *= 0.00025 / CLOUDS_VOLUMETRIC_SIZE;

    // Blend the samples where a tower breaks through the rain deck.
    // Scaling world coordinates by the local blend stretches the cells
    // into long bands that get narrower with wind travel and world offset.
    vec4 shape = vec4(0.0);
    if (nimbo < 1.0) {
        shape = textureLod(SAMPLER_CLOUD_SHAPE, p, 0.0);
    }
    if (nimbo > 0.0) {
        vec4 deck = textureLod(SAMPLER_CLOUD_SHAPE, p * vec3(0.56, 1.32, 0.56), 0.0);
        shape = mix(shape, deck, nimbo);
    }

    // Fade erosion towards its volume means, retaining the broad relief in R.
    return mix(shape, vec4(0.50, 0.30, 0.30, 0.134), vec4(0.36, 0.88, 0.88, 0.88) * base_body);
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
    if (height <= 0.18 * clouds_base_relief || height >= troposphere_max_depth()) {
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
    float rise = mix(0.38, troposphere_peak_scale(), pow(clamp01(col.y), 0.90));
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

// Nubis^3 edge-only ValueErosion (Schneider, SIGGRAPH 2023 s107):
// Preserves solid cloud interiors (profile -> 1 stays 1) while carving
// organic wispy/billowy detail strictly on the outer boundary ramp.
float clouds_value_erosion(float profile, float noise) {
    return clamp01((profile - noise) / max(1.0 - noise, 0.08));
}

float troposphere_base_lift(vec2 pos_xz) {
    vec2 p = (pos_xz + camera_world_xz() * CLOUDS_SCALE + clouds_wind * world_age)
        / CLOUDS_VOLUMETRIC_SIZE;
    // Two advected bands (~1.3 km and 310 m per noise texel).
    vec2 n = vec2(textureLod(noisetex, p * 0.0000015 + 0.43, 0.0).r,
                  textureLod(noisetex, p * 0.0000063 + 0.71, 0.0).r);
    return dot(cloud_base_wave, 2.0 * smoothstep(vec2(0.14), vec2(0.86), n) - 1.0);
}

float troposphere_low_envelope(
    vec2 pos_xz, vec4 base, vec2 column, float height, float depth, float breakout, float lift,
    out float above_base, out float h_low
) {
    above_base = height;
    h_low = 0.0;
    if (column.x <= eps || height >= depth + 2.0 * clouds_base_relief) {
        return 0.0;
    }

    float rain = base.w;
    float asperitas = clouds_unpack_mid_wave(clouds_params).z;
    float storm_w = clouds_storm_weight();
    // The shell already starts 396 m below the mean LCL at default settings.
    // Displace only the underside. Fade the extra relief before the dome so
    // the same columns retain their original heights and wind shear.
    float wave = smoothstep(0.05, 0.45, asperitas);
    float lcl_relief = mix(0.20, mix(0.42, 1.0, max(storm_w, wave)), max(rain, wave));
    float base_shift = base.x * lcl_relief;
    if (asperitas > 0.01) {
        base_shift += troposphere_asperitas_shift(pos_xz, asperitas);
    }
    float relief_limit = 0.82 * clouds_base_relief;
    base_shift = clamp(base_shift, -relief_limit, relief_limit);
    float nominal = height - clouds_base_relief - base_shift;
    float lower = 1.0 - smoothstep(0.0, 0.40 * depth, nominal);
    // Limit the slope of the vertical remap in very shallow columns.
    float span = min(0.20 * depth, relief_limit - abs(base_shift));
    above_base = nominal - clamp(lift, -span, span) * lower;
    if (above_base <= 0.0 || above_base >= depth) {
        return 0.0;
    }

    h_low = above_base / depth;
    vec4 pattern = unpack_cloud_morph(clouds_params.optics.z);
    float flat_cap = pattern.y * (1.0 - breakout);
    float growth = max(clouds_params.low_shape.w, breakout);
    // HZD / Nubis^3 cumulus dimensional profile: soft condensation ramp
    // with sculpted rounded domes (no flat tabletop ceiling cutoff).
    float fade_low = smoothstep(0.0, mix(0.12, 0.15, rain), h_low);
    float top_start = mix(0.36, 0.62, growth * (1.0 - 0.45 * flat_cap));
    float fade_high = 1.0 - smoothstep(top_start, 1.0, h_low);
    float cu = clamp01(column.x * fade_low * fade_high * 1.28);
    float st = column.x * dampen(
        clamp01(1.6 * h_low) * smoothstep(0.0, 0.10, h_low)
        * linear_step(0.0, 0.6, 1.0 - 0.8 * h_low)
    ) - 0.16 * smoothstep(0.28, 1.0, 0.8 * h_low);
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
        // Keep steady nimbostratus rain base smooth and cohesive; reserve
        // under-deck thinning and dramatic shelf sculpting for active storms.
        float z = above_base / clouds_params.geometry.y;
        float scud = base.z * (1.0 - smoothstep(0.09, 0.27, z));
        float under = 1.0 - smoothstep(0.12, 0.45, z);
        float storm = smoothstep(0.18, 0.90, clouds_params.convection.x) * (1.0 - breakout);
        float wet = envelope * (1.0 - 0.28 * storm * under);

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
            wet *= 1.0 - storm * max(thunder_inflow_thinning * inflow, 0.55 * under * recess);
            wet += storm * thunder_shelf_strength * smoothstep(0.05, 0.55, column.x) * shelf;
        }
        wet += mix(rain_scud_strength, thunder_scud_strength, storm) * column.x * scud;
        envelope = mix(envelope, min(1.0, wet), rain);
    }
    return max0(envelope);
}

// Callers have checked the shell bounds before sampling this column.
float clouds_troposphere_density_fast(
    vec3 pos, float height, vec2 shear, vec2 column, vec4 base_field, float lift
) {
    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float tower = clouds_tower_profile(column.y);
    float rise = mix(0.38, troposphere_peak_scale(), pow(clamp01(column.y), 0.90));
    rise *= 1.0 - 0.18 * development * (1.0 - smoothstep(0.10, 0.55, column.x));
    float depth = base_depth * mix(rise, 1.0, sheet) + tower_height * tower;

    // Embedded convective towers break cleanly out of a stratus sheet as solid
    // billowing cumulus thunderheads rather than getting flattened by `sheet`.
    float tower_breakout = smoothstep(0.06, 0.34, tower * convective);
    float above_base, h_low;
    float density_low = troposphere_low_envelope(
        pos.xz, base_field, column, height, depth, tower_breakout, lift, above_base, h_low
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
    float nimbo = max(local_sheet * 0.65, rainStrength * (1.0 - max(tower_breakout, anvil_dom)));
    float base_body = troposphere_base_body(column.x, h, nimbo);
    vec4 shape_sample = troposphere_shape_sample(world_pos, wind_off, nimbo, base_body);

    float base_body_calm = max(
        max(local_sheet, 0.65 * nimbo * (1.0 - 0.45 * upper_dome)),
        0.22 * base_sm * base_zone
    );
    float lentic_fast = clouds_unpack_special(clouds_params).z;
    float laminar = 1.0 - 0.88 * lentic_fast;

    // 1. Macro 3D body via Nubis^3 ValueErosion (calm broad domes, 0% core pitting)
    float macro_cut = (1.0 - shape_sample.r)
        * mix(0.34, 0.14, base_body_calm)
        * mix(1.0, 0.65, anvil_dom)
        * (1.0 - 0.82 * lentic_fast);
    float P = clouds_value_erosion(base_density, macro_cut);
    if (P <= 0.0) {
        return 0.0;
    }

    // 2. Boundary-only wispy vs billowy vapor erosion (crisp upper domes, smooth rain sheet)
    float billow_w = smoothstep(0.14, 0.48, h) * (1.0 - 0.78 * nimbo) * (1.0 - 0.72 * anvil_dom);
    float dome_crisp = smoothstep(0.32, 0.72, h) * (1.0 - local_sheet)
        * (1.0 - 0.85 * rainStrength) * (1.0 - anvil_dom);
    float billow_n = mix(shape_sample.g, shape_sample.b, pow(P, 0.35));
    float wisp_n = shape_sample.a;
    float top_breakup = smoothstep(0.26, 0.80, h);
    float surf_calm = surf_sm * (1.0 - 0.70 * top_breakup);
    float detail_scale = clamp(clouds_params.optics.w * 1.18, 0.0, 0.90)
        * (1.0 - 0.34 * surf_calm) * mix(1.0, 0.55, anvil_dom) * laminar;
    float erosion = mix(wisp_n * 0.46, billow_n * mix(0.38, 0.58, dome_crisp), billow_w) * detail_scale;
    float density = clouds_value_erosion(P, erosion);
    if (density <= 0.0) {
        return 0.0;
    }

    // Crisp buoyant dome rim vs soft misty lower/lateral flanks, keeping solid
    // physical optical cores (tau ~ 35-70 in cumulus, ~80-120 in rain).
    float edge_ramp = mix(mix(0.26, 0.48, edge_soft), 0.12, dome_crisp);
    float shaped = smoothstep(0.0, edge_ramp, density) * mix(1.0, density, 0.16);
    density = mix(shaped, density, max(anvil_dom * 0.60, local_sheet * 0.30));

    float base_fade = smoothstep(0.0, mix(0.05, 0.09, base_sm * (1.0 - local_sheet)), base);
    float lwc_cu = (0.52 + 0.48 * smoothstep(0.02, 0.46, h_low)) * base_fade;
    float deck_solid = max(local_sheet, 0.80 * rainStrength * (1.0 - tower_breakout));
    float water_floor = mix(0.48, 0.68, base_solid);
    float deck_water = (water_floor + (1.0 - water_floor) * smoothstep(0.02, 0.24, base)) * base_fade;
    float water = mix(lwc_cu, deck_water, 0.65 * deck_solid);
    water *= mix(
        0.62, 1.0,
        max(smoothstep(0.02, 0.24, column.x), max(anvil_dom * 0.72, tower_breakout))
    );
    water *= mix(1.0, 0.48, anvil_dom);
    float low_vfade = 1.0 - smoothstep(0.88, 1.0, h_low);
    float shell_fade = 1.0 - smoothstep(0.90, 1.0, height / max(troposphere_max_depth(), 1.0));
    return density * water * mix(low_vfade, 1.0, anvil_dom) * shell_fade;
}

float clouds_troposphere_density_fast(
    vec3 pos, float height, vec2 shear, vec2 column, vec4 base_field
) {
    return clouds_troposphere_density_fast(
        pos, height, shear, column, base_field, troposphere_base_lift(pos.xz)
    );
}

float clouds_troposphere_density_fast(vec3 pos, float height, vec4 base_field, float lift) {
    if (height <= 0.0 || height >= troposphere_max_depth()) return 0.0;
    vec2 shear = troposphere_shear(pos.xz, height);
    vec2 column = troposphere_column(pos.xz + shear);
    return clouds_troposphere_density_fast(pos, height, shear, column, base_field, lift);
}

// Keep a fixed, visibility-independent density field for the PT and stills.
float troposphere_reference_detail(vec3 pos) {
    return 1.0 - smoothstep(2.8e3, 7.0e3, length(pos));
}

// Full unified tropospheric density field for primary rays (early-out on
// cohesive 128^3 shape before touching 128^3 curl/detail).
// All macro/medium shaping & condensation thresholds are strictly world-space
// invariant (independent of camera distance) so moving around clouds never
// deforms or waves their 3D surface.
float clouds_troposphere_density(
    vec3 pos,
    float height,
    vec2 shear,
    vec2 column,
    float detail_weight,
    float hf_weight,
    float lift,
    out float out_height_frac,
    out float above_base,
    out float out_anvil_frac,
    out float out_col_top,
    out float out_crevice,
    out vec4 base_field
) {
    out_height_frac = 0.5;
    above_base = height;
    out_anvil_frac = 0.0;
    out_col_top = height;
    out_crevice = 0.0;

    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float sheet = clouds_params.low_shape.z;
    float development = clouds_params.low_shape.w;
    float convective = clouds_params.convection.x;
    float tower = clouds_tower_profile(column.y);
    float rise = mix(0.38, troposphere_peak_scale(), pow(clamp01(column.y), 0.90));
    rise *= 1.0 - 0.18 * development * (1.0 - smoothstep(0.10, 0.55, column.x));
    float depth = base_depth * mix(rise, 1.0, sheet) + tower_height * tower;
    float tower_breakout = smoothstep(0.06, 0.34, tower * convective);

    // 1. Cumulus / Stratocumulus / Towering Congestus / Stratus envelope
    base_field = troposphere_base_sample(pos.xz);
    float h_low;
    float density_low = troposphere_low_envelope(
        pos.xz, base_field, column, height, depth, tower_breakout, lift, above_base, h_low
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

    // 3. Cohesive 3D macro body FIRST via Nubis^3 ValueErosion (early-out
    //    before touching 128^3 curl/detail; macro lookup stays unwarped so
    //    curl never tears the cloud silhouette — shape.md §7).
    float lentic = clouds_unpack_special(clouds_params).z;
    float laminar = 1.0 - 0.88 * lentic;
    float nimbo = max(local_sheet * 0.65, rainStrength * (1.0 - max(tower_breakout, anvil_dom)));
    float base_body = troposphere_base_body(column.x, h, nimbo);
    vec4 shape_sample = troposphere_shape_sample(world_pos, wind_off, nimbo, base_body);

    float base_body_calm = max(
        max(local_sheet, 0.65 * nimbo * (1.0 - 0.45 * upper_dome)),
        0.22 * base_sm * base_zone
    );
    float macro_cut = (1.0 - shape_sample.r)
        * mix(0.34, 0.14, base_body_calm)
        * mix(1.0, 0.65, anvil_dom)
        * (1.0 - 0.82 * lentic);
    float P = clouds_value_erosion(base_density, macro_cut);
    if (P <= 0.0) {
        return 0.0;
    }

    // 4. Boundary-only Nubis^3 vapor sculpting with distance-faded 2nd close-up
    //    detail octave (3.63 m texels) for crisp overhead cumulus domes
    //    while keeping lower/lateral flanks soft & wispy and rain sheets smooth.
    float billow_w = smoothstep(0.14, 0.48, h) * (1.0 - 0.78 * nimbo) * (1.0 - 0.72 * anvil_dom);
    float dome_crisp = smoothstep(0.32, 0.72, h) * (1.0 - local_sheet)
        * (1.0 - 0.85 * rainStrength) * (1.0 - anvil_dom);
    float wfade = 1.0 - smoothstep(0.04, 0.52, h) * mix(0.88, 0.45, local_sheet);
    float top_breakup = smoothstep(0.26, 0.80, h);
    float surf_calm = surf_sm * (1.0 - 0.70 * top_breakup);

    float billow_n = mix(shape_sample.g, shape_sample.b, pow(P, 0.35));
    float wisp_n = shape_sample.a;
    float folds = 0.0;
    detail_weight *= 1.0 - base_body;
    if (detail_weight > 0.01) {
        vec3 d_world = world_pos + vec3(0.04 * wind_off, 0.0).xzy;
        vec3 curl = textureLod(
            SAMPLER_CLOUD_DETAIL,
            d_world * (0.00032 / CLOUDS_VOLUMETRIC_SIZE),
            0.0
        ).rgb * 2.0 - 1.0;
        // Octave 1 (~1.43 km tile, 11.2 m/texel) forms the larger lobes.
        vec3 detail_pos = d_world * (0.00070 / CLOUDS_VOLUMETRIC_SIZE)
            + curl * (0.14 * wfade * laminar);
        vec4 detail = textureLod(SAMPLER_CLOUD_DETAIL, detail_pos, 0.0);
        float fine_n = detail.a;
        billow_n = mix(billow_n, mix(billow_n, fine_n, 0.56), detail_weight);
        float fine_wisp = clamp01((fine_n - 0.32) / 0.68);
        wisp_n = mix(wisp_n, max(wisp_n, fine_wisp * fine_wisp * 0.48), detail_weight * wfade);

        // Octave 2 uses its own pixel footprint and visibility limits.
        float close_w = hf_weight * detail_weight * (1.0 - 0.38 * nimbo) * laminar;
        if (close_w > 0.01) {
            // Rotate the fine lattice relative to the main volume. The coarser
            // sample already contains curl in RGB, so adjacent fine
            // tiles have different warps without another volume fetch.
            const mat3 fine_rotation = mat3(
                vec3(0.80, -0.36, 0.48),
                vec3(0.00,  0.80, 0.60),
                vec3(-0.60, -0.48, 0.64)
            );
            vec3 hf_pos = fine_rotation * (d_world * (0.00215 / CLOUDS_VOLUMETRIC_SIZE))
                + curl * 0.086 + (detail.rgb - 0.5) * 0.14;
            float hf = textureLod(SAMPLER_CLOUD_DETAIL, hf_pos, 0.0).a;
            // Centre around the mean erosion of the volume. Soften the
            // creases under a sheet and let the core keep its broad shape.
            float skin_w = 1.0 - smoothstep(0.24, 0.65, P);
            float contrast = mix(0.26, 0.96, skin_w) * (1.0 - 0.50 * nimbo);
            float hf_n = 0.32 + (hf - 0.32) * contrast;
            billow_n = mix(billow_n, mix(billow_n, hf_n, 0.74), close_w);
            // Signed curl-warped erosion breaks up the wet underside even
            // where the old max() kept only the large-scale wisp channel.
            float pannus = 1.0 - smoothstep(0.05, 0.18, h);
            folds = close_w * (hf_n - 0.32) * (0.78 - 0.25 * pannus);
            // Modulate a band of existing vapour. The two gates preserve
            // empty air and solid cores even on a grazing ray.
            float skin = smoothstep(0.0, 0.12, P) * (1.0 - P);
            P = clamp01(P - 0.30 * (folds + 0.04 * close_w) * skin
                * (1.0 - 0.78 * nimbo) * (1.0 - 0.55 * dome_crisp));
            float wisps = mix(fine_n, hf_n, 0.59);
            wisp_n = max0(wisp_n + close_w * (wisps - 0.24)
                * (0.70 + 0.24 * pannus + 0.15 * nimbo));
        }
    }

    float detail_scale = clamp(clouds_params.optics.w * 1.18, 0.0, 0.90)
        * (1.0 - 0.34 * surf_calm) * mix(1.0, 0.55, anvil_dom) * laminar;
    float erosion = mix(wisp_n * 0.46, billow_n * mix(0.38, 0.58, dome_crisp), billow_w) * detail_scale;
    float density = clouds_value_erosion(P, erosion);
    if (density <= 0.0) {
        return 0.0;
    }

    // Keep the broad fold shadow independent of the high-frequency residual.
    out_crevice = clamp01(mix(wisp_n * 0.45, billow_n, 0.35 + 0.65 * billow_w) * (1.0 - 0.50 * P))
        * 0.65 * (1.0 - 0.30 * surf_calm) * (1.0 - anvil_dom) * (1.0 - 0.75 * nimbo) * laminar;

    // Preserve the mean micro-shadow while resolving the illuminated skin.
    out_crevice = clamp01(out_crevice + 1.15 * folds * (1.0 - anvil_dom));

    // 5. Crisp upper dome boundary vs soft powdery lower/lateral flanks + physical
    //    liquid-water core density (cumulus tau ~ 35-70, rain tau ~ 80-120).
    float edge_ramp = mix(mix(0.26, 0.48, edge_soft), 0.12, dome_crisp);
    float shaped = smoothstep(0.0, edge_ramp, density) * mix(1.0, density, 0.16);
    density = mix(shaped, density, max(anvil_dom * 0.60, local_sheet * 0.30));

    float base_fade = smoothstep(0.0, mix(0.05, 0.09, base_sm * (1.0 - local_sheet)), base);
    float lwc_cu = (0.52 + 0.48 * smoothstep(0.02, 0.46, h_low)) * base_fade;
    float deck_solid = max(local_sheet, 0.80 * rainStrength * (1.0 - tower_breakout));
    float water_floor = mix(0.48, 0.68, base_solid);
    float deck_water = (water_floor + (1.0 - water_floor) * smoothstep(0.02, 0.24, base)) * base_fade;
    float water = mix(lwc_cu, deck_water, 0.65 * deck_solid);
    float core = smoothstep(0.02, 0.24, column.x);
    water *= mix(0.62, 1.0, max(core, max(anvil_dom * 0.72, tower_breakout)));
    water *= mix(1.0, 0.48, anvil_dom);

    float low_vfade = 1.0 - smoothstep(0.88, 1.0, h_low);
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
    float lift,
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
    // A compact wet-deck distribution keeps the outer sample inside
    // the body, especially when the lighting budget is only four taps.
    float wet_overhead = rainStrength * smoothstep(0.20, 0.45, ray_dir.y);
    float step_growth = mix(cloud_light_growth, 2.20, wet_overhead)
        * pow(oblique, mix(0.28, 0.42, deck_w));
#endif
    // Long, oblique strata can straddle the entire wet deck. Keep a
    // stratified sub-cell jitter but concentrate it around the midpoint.
    float jitter_span = 1.0 - 0.86 * rainStrength
        * (1.0 - smoothstep(0.11, 0.26, ray_dir.y));
    float step_length = first_step;
    float depth = 0.0;
    float prev_d = 0.0;
    float last_d = 0.0;
    for (uint i = 0u; i < step_count; ++i) {
#ifdef PROGRAM_DEFERRED0
        const float step_dither = 0.5;
#else
        float step_dither = mix(0.5, fract(dither + float(i) * 0.38196601), jitter_span);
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
        // Reuse the local LCL for short solar paths. The distant
        // optical-depth tail uses the mean of the two zero-mean bands.
        float local_lift = lift * (1.0 - smoothstep(160.0, 880.0, step_length));
        float d = clouds_troposphere_density_fast(sample_pos, height, sample_base, local_lift);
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
    float cosine = dot(ray_dir, to_light);
    // Evaluate HG+Draine Mie phase across 4 Wrenninge octaves ONCE per ray.
    float droplet_d = mix(12.0, 16.0, clamp01(rainStrength + 0.45 * clouds_params.convection.x));
    vec4 phase_octaves = clouds_phase_octaves(cosine, droplet_d);
    // Bouthors (2008) low-sun elevation handoff for deep multi-scatter orders:
    // octave 0 keeps pure sun radiance (golden rims / silver lining), while deep
    // orders hand off partially to atmospheric sky light near the horizon.
    float sun_elev_w = mix(cloud_sunset_handoff, 1.0, smoothstep(0.0, 0.28, to_light.y));
    float overcast = clouds_overcast_factor();
    float extinction = clouds_params.optics.x;
    // Physical near-conservative water droplet albedo (thick rain decks darken
    // naturally via ~2.7 km optical depth rather than artificial charcoal absorption).
    float albedo = mix(1.0, cloud_rain_albedo, rainStrength);
    float low_sun = 1.0 - smoothstep(-0.02, 0.24, to_light.y);
    // Bright rims at low light angles need more samples. A closed rain
    // deck has little direct contrast and keeps the faster distribution.
    float rim_light = low_sun * (1.0 - rainStrength);
    // Grazing paths continue beyond the finite shadow march in a closed deck.
    float grazing_deck = smoothstep(0.50, 0.95, overcast)
        * (1.0 - smoothstep(0.115, 0.26, to_light.y));

    // Accumulate scalar weights for direct (base/top), height-split sky ambient
    // (top/bottom), and diffuse terrain bounce — multiplied by linear Rec.2020
    // light colours after the march (zero extra live vec3 VGPRs in the loop).
    float scatter_direct_base = 0.0;
    float scatter_direct_top = 0.0;
    float scatter_sky_top = 0.0;
    float scatter_sky_bottom = 0.0;
    float scatter_ground = 0.0;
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
    // Follow the existing horizon step slider (22/24/28/28/48 in the presets).
#if CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H <= 24
    const uint max_fine_budget = 14u;
#elif CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H < 48
    uint max_fine_budget = 14u + uint(4.0 * rim_light + 0.5);
#else
    const uint max_fine_budget = 48u;
#endif
    uint iter_limit = max_iters + max_fine_budget + 4u;
#else
    uint iter_limit = max_iters + 4u;
#endif

    // Entry probes share the density code but integrate no optical depth.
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
            // Bound the slow phase even for long translucent, grazing rays.
#if CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H >= 48
            float fine_grow = transmittance > 0.15 ? 1.0578 : max(1.26, step_ratio);
#else
            float deep_grow = max(mix(cloud_fine_grow_deep, 1.24, rim_light), step_ratio);
            float fine_grow = deep_grow;
            // Two slow intervals, then up to three transitional intervals
            // for thin vapour. Opaque cores accelerate immediately.
            if (fine_total_budget < 5u) {
                float thin = smoothstep(0.65, 0.95, transmittance) * (1.0 - rainStrength);
                float skin = fine_total_budget < 2u ? 1.0 : max(0.5 * thin, rim_light);
                fine_grow = mix(deep_grow, cloud_fine_grow_skin, skin * smoothstep(0.22, 0.38, transmittance));
            }
#endif
            fine_step *= fine_grow;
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
        const float hf_weight = 0.0;
#else
        // Fade fine 3D detail gently with distance so far clouds read as calm
        // cohesive banks rather than noisy horizontal stipple near the horizon.
        float detail_weight = 1.0 - smoothstep(1.8e4, 4.2e4, total_dist);
#if CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H >= 48
        // Preserve the original field and integration quality for stills.
        float hf_weight = troposphere_reference_detail(pos);
        float target_fine = min(18.0 + total_dist * (0.0018 + 6.0e-8 * total_dist), 140.0);
#else
#if CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H <= 22
        const float hf_weight = 0.0;
#elif CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H <= 24
        float hf_weight = (1.0 - smoothstep(2.0e3, 4.0e3, total_dist))
            * smoothstep(0.22, 0.30, transmittance);
#else
        // Match the gradual falloff of the reference on translucent rims.
        // A wide full-strength plateau erodes holes through the silhouette.
        float hf_weight = troposphere_reference_detail(pos)
            * smoothstep(0.22, 0.30, transmittance);
#endif
        // Keep the short stride on sunlit silhouettes at grazing angles.
        float day_step = 26.0 + total_dist * (0.0075 + 4.0e-7 * total_dist);
        float rim_step = cloud_target_fine_base + total_dist * (0.004 + 3.0e-7 * total_dist);
        float target_fine = min(mix(day_step, rim_step, rim_light), 140.0);
#endif
        bool will_refine = !refining && fine_total_budget < max_fine_budget
            && step_len > target_fine * 1.05 && t > t_prev_empty
            && (i > 0u || dists.x > 0.0);
#endif
        vec4 base_field;
        float h_frac, above_base, anvil_frac, col_top, crevice;
        float density = 0.0;
        float lift = 0.0;
        if (!troposphere_is_empty(pos, height, shear, column)) {
            lift = troposphere_base_lift(pos.xz);
            density = clouds_troposphere_density(
                pos, height, shear, column, detail_weight, hf_weight, lift,
                h_frac, above_base, anvil_frac, col_top, crevice, base_field
            );
        }

#ifndef PROGRAM_DEFERRED0
        if (bisections_left > 0) {
            if (density >= eps) fine_hi = t;
            else fine_t = t;
            --bisections_left;
            continue;
        }
        // Enforce the cap inside a continuous hit too. Anchor the next
        // coarse cell's lower boundary exactly at the fine interval end.
        if (refining && fine_total_budget >= max_fine_budget) {
            r_pow = (1.0 + fine_t / near_scale) * r_half;
            refining = false;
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
#if CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H >= 48
            bisections_left = 3;
#else
            bisections_left = 1;
#endif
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

        // Dissolve very distant horizon clouds smoothly into atmospheric haze
        // so the far horizon stays calm without busy horizontal zebra stripes.
        density *= 1.0 - smoothstep(0.58 * max_ray_length, max_ray_length, t);

        float step_tau = extinction * density * step_len;
        float step_trans = exp(-step_tau);
#if !defined PROGRAM_DEFERRED0 && CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H < 48
        // Assign the last two percent to the terminal sample rather than
        // discarding it or brightening the already integrated sunlit rim.
        if (transmittance * step_trans <= 0.02) {
            step_trans = 0.0;
        }
#endif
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
        float light_span = mix(cloud_light_span_clear, cloud_light_span_rain, max(rainStrength, clouds_params.low_shape.z))
            * clouds_params.geometry.y;
        float first_light_step = light_span / max(float(CLOUDS_VOLUMETRIC_LIGHTING_STEPS), 1.0);
        // Vary the solar and ambient paths along the camera ray. A single
        // jitter shared by every sample imprints its error on solid bases.
        vec2 light_sample = fract(light_dither + float(i) * vec2(0.56984029, 0.75487767));
        float light_end_density;
        float light_depth = clouds_troposphere_optical_depth(
            pos, to_light, light_sample.x, light_steps, first_light_step, lift, light_end_density
        );
        float overhead_rem = max0(col_top - height - 700.0);
        float tail_weight = mix(cloud_overhead_rem_w, 0.26,
            rainStrength * smoothstep(0.20, 0.45, to_light.y));
        light_depth += tail_weight * light_end_density * overhead_rem / max(to_light.y, 0.14);
        float surface_detail = detail_weight * (0.30 + 0.70 * transmittance);
        float light_tau = max0(extinction * (light_depth + 8.0 * density));

        // Two-stream vertical sky-hemisphere optical depth (no crevice double-stacking).
        float col_above = min(max0(col_top - height), 360.0);
        float sky_tau = extinction * density * col_above * 0.24;
        float sky_probe_occ = 0.24 * density;
#ifndef PROGRAM_DEFERRED0
        float amb_blend = (1.0 - smoothstep(2.2e4, 3.8e4, total_dist))
            * float(CLOUDS_VOLUMETRIC_AMBIENT_STEPS > 0)
            * smoothstep(0.08, 0.45, transmittance);
        if (amb_blend > 0.01) {
            float probe_dz = 0.16 * clouds_params.geometry.y * (0.65 + 0.35 * light_sample.y);
            float sky_probe = clouds_troposphere_density_fast(
                pos + vec3(0.0, probe_dz, 0.0),
                height + probe_dz, base_field, lift
            );
            float probed_tau = extinction * (0.26 * sky_probe + 0.06 * density) * col_above;
            sky_tau = mix(sky_tau, probed_tau, amb_blend);
            sky_probe_occ = mix(sky_probe_occ, sky_probe, amb_blend);
        }
#endif
        float form_solid = unpack_cloud_morph(clouds_params.optics.y).y;
        float deck_cover = smoothstep(0.18, 0.72, column.x);
        float deck_above = max0(col_top - height - mix(260.0, 180.0, form_solid));
        float crease_open = mix(
            1.0,
            mix(0.45, 1.0, smoothstep(0.04, 0.32, density)),
            clouds_params.low_shape.z
        );
        float deck_sky_tau = extinction * deck_above * deck_cover
            * mix(0.015, 0.035, max(rainStrength, clouds_params.low_shape.z))
            * crease_open;
        sky_tau = min(max(sky_tau, deck_sky_tau), 4.0);
        sky_probe_occ = max(
            sky_probe_occ,
            0.30 * deck_cover * smoothstep(0.0, 900.0, deck_above)
        );

        float overhead_shadow = 0.0;
        float ground_vis = mix(0.55, 1.0, 1.0 - deck_cover);
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
        if (to_light.y > 0.025) {
            vec3 scene_pos = gbufferModelViewInverse[3].xyz
                + ray_dir * (total_dist * rcp(CLOUDS_SCALE));
            vec2 shadow_uv = project_cloud_shadow_offset(
                transform(shadowModelView, scene_pos).xy / cloud_shadow_extent
            );
            if (clamp01(shadow_uv) == shadow_uv) {
                vec2 macro_sh = textureLod(colortex8, shadow_uv, 0.0).xy;
                ground_vis = mix(0.35, 1.0, macro_sh.x);
                float macro_occ = 1.0 - macro_sh.x;
                float sample_alt = (bottom - planet_radius) + height;
                float own_top_alt = (bottom - planet_radius)
                    + max(height, max(col_top, clouds_params.geometry.y));
                float blocker_alt = cloud_intercept_height(macro_sh);
                float high_sun = smoothstep(0.16, 0.36, to_light.y);
                float thick_blocker = smoothstep(0.18, 0.55, macro_occ);
                float distinct_upper_blocker = smoothstep(
                    own_top_alt + 850.0, own_top_alt + 2400.0, blocker_alt
                ) * high_sun * thick_blocker;
                float low_zone = 1.0 - smoothstep(0.16, 0.68, above_base / clouds_params.geometry.y);
                float deck_regime = smoothstep(0.35, 0.78, max(rainStrength, clouds_params.low_shape.z));
                float deck_sun_valid = smoothstep(0.14, 0.30, to_light.y);
                float oblique_alt = mix(40.0, 140.0, deck_sun_valid);
                float deep_column = smoothstep(200.0, 820.0, deck_above);
                float under_deck = smoothstep(
                    sample_alt + oblique_alt, sample_alt + oblique_alt + 360.0, blocker_alt
                ) * low_zone * deep_column * deck_regime * deck_sun_valid;
                float blocker_w = max(distinct_upper_blocker, under_deck);
                float grazing_storm_cover = (1.0 - deck_sun_valid) * low_zone
                    * deck_cover * deep_column * deck_regime;
                overhead_shadow = max(blocker_w * macro_occ, 0.85 * grazing_storm_cover);
                float macro_tau = -log(max(macro_sh.x, 0.002)) * blocker_w;
                float deep_deck = smoothstep(0.03, 0.004, macro_sh.x) * under_deck;
                macro_tau = max(macro_tau, 24.0 * deep_deck);
                light_tau = max(light_tau, macro_tau * 0.85);
            }
        }
#endif

        // A stratified solar sample can miss the whole distant bank. Bound
        // leakage through the wet underside without shading open tower tops.
        float wet_path = grazing_deck * mix(0.65, 1.0, deck_cover)
            * (1.0 - smoothstep(0.65, 1.35, above_base / clouds_params.geometry.y));
        light_tau += 3.8 * wet_path;

        // Beer-Powder relief is gated to 1.0 toward the sun and
        // restores crisp 3D cumulus billow sculpting without harsh dark cracks.
        float optical_powder = 1.0 - cloud_powder_str * exp(-1.8 * max(light_tau, 0.06));
        float powder = mix(optical_powder, 1.0, smoothstep(-0.15, 0.50, cosine));
        powder = mix(powder, 1.0, 0.40 * clouds_params.low_shape.z);

        float ground_tau = extinction * 0.18 * density * max0(above_base);
        float underside = 1.0 - smoothstep(0.04, 0.43, above_base / clouds_params.geometry.y);
        float ceiling = max(overhead_shadow, smoothstep(0.02, 0.30, sky_probe_occ));
        float shelter = thunder_base_shelter * clouds_storm_weight() * underside
            * mix(0.38, 1.0, ceiling);
        sky_tau = max(sky_tau, 2.5 * shelter);

        // 1. Direct sunlight: 4-octave Wrenninge + Eddington similarity diffusion
        vec2 dir_sc = clouds_scattering_direct(light_tau, phase_octaves, albedo, powder);
        float direct_total = dir_sc.x + dir_sc.y * sun_elev_w;
        // Bouthors low-sun handoff: near the horizon, deep-order body energy
        // shifts from warm sun into cool ambient sky light.
        float sunset_env_fill = dir_sc.y * (1.0 - sun_elev_w) * cloud_sunset_fill;

        // 2. Height-split desaturated ambient + inter-cloud bounce + ground bounce
        float deep_storm = smoothstep(2800.0, 5800.0, col_top);
        float sky_tr = clouds_ambient_transfer(sky_tau, albedo) * 2.0;
        float gnd_tr = clouds_ambient_transfer(ground_tau, albedo) * 2.0;
        float fold_ao = 1.0 - 0.39 * crevice * surface_detail;

        float h_top = smoothstep(0.08, 0.72, h_frac);
        float base_dark = mix(1.0, cloud_base_dark_rain, max(deep_storm * 0.75, 0.78 * rainStrength));
        float w_sky_top = (sky_tr * h_top + sunset_env_fill * h_top) * fold_ao * (1.0 - 0.65 * shelter);
        float w_sky_bot = (sky_tr * (1.0 - h_top) * base_dark + sunset_env_fill * (1.0 - h_top))
            * fold_ao * (1.0 - 0.55 * shelter);
        float w_ground = gnd_tr * (1.0 - 0.72 * h_top) * ground_vis * (1.0 - shelter);

        float alt_w = clamp01(height / max(max_depth * 0.78, 1.0)) * low_sun;
        alt_w *= 1.0 - wet_path;
        float dir_w = weight * direct_total * mix(1.0, fold_ao, 0.48);
        scatter_direct_base += dir_w * (1.0 - alt_w);
        scatter_direct_top += dir_w * alt_w;
        scatter_sky_top += weight * w_sky_top;
        scatter_sky_bottom += weight * w_sky_bot;
        scatter_ground += weight * w_ground;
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
        * atmosphere_transmittance(ray_origin, to_light)
        * (moonlit ? moon_color : sun_color);

    vec3 top_light_col = base_light_col;
    if (low_sun > 0.01 && max_depth > 1800.0) {
        vec3 high_origin = ray_origin + vec3(0.0, max_depth * 0.72, 0.0);
        top_light_col = sunlight_color
            * atmosphere_transmittance(high_origin, to_light)
            * (moonlit ? moon_color : sun_color);
    }

    vec3 scattering_direct = scatter_direct_base * base_light_col
        + scatter_direct_top * top_light_col;

    // Height-split desaturated ambient (Frostbite H16 p.35 AmbientDesaturate +
    // lighting.wgsl.ts M1): daytime cumulus shade is soft, luminous cool
    // silver-grey / pale blue (lower saturation than clear Rayleigh sky),
    // enriched by neutral-white inter-cloud bounce and diffuse ground bounce.
    float twilight_night = 1.0 - smoothstep(-0.04, 0.24, sun_dir.y);
    float sky_scale = mix(cloud_sky_scale_clear, cloud_sky_scale_rain, rainStrength) * mix(1.0, 0.90, twilight_night);
    float sky_luma = dot(sky_color, luminance_weights_rec2020);
    float sun_day = smoothstep(0.02, 0.24, to_light.y);
    vec3 inter_cloud_white = base_light_col * (cloud_inter_cloud * sun_day * (1.0 - 0.75 * overcast));
    vec3 sky_top_col = (
        mix(vec3(sky_luma), sky_color, cloud_sky_top_sat) * 1.22 + inter_cloud_white
    ) * sky_scale;
    vec3 sky_bottom_col = (
        mix(vec3(sky_luma), sky_color, mix(cloud_sky_bot_sat, 0.35, rainStrength)) * 1.06
        + inter_cloud_white * 0.80
    ) * sky_scale;
    vec3 ground_light = mix(vec3(dot(base_light_col, luminance_weights_rec2020)),
                            base_light_col, 0.18);
    vec3 ground_bounce_col = (
        ground_light * cloud_gnd_sun * max0(to_light.y) * (1.0 - 0.70 * overcast)
        + vec3(sky_luma) * 0.056 * (1.0 - 0.55 * overcast)
    );

    vec3 sky_fill = scatter_sky_top * sky_top_col
        + scatter_sky_bottom * sky_bottom_col
        + scatter_ground * ground_bounce_col;
    float total_ambient = scatter_sky_top + scatter_sky_bottom;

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
        vec4(radiance, total_ambient),
        transmittance,
        distance_to_cloud,
        true
    );
}

#endif // INCLUDE_SKY_CLOUDS_TROPOSPHERE
