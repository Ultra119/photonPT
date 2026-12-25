#if !defined INCLUDE_SKY_CLOUDS_DENSITY
#define INCLUDE_SKY_CLOUDS_DENSITY

// Single source of truth for tropospheric cloud shell geometry and density.
// Combines:
//   - Continuous multi-scale fluid moisture/buoyancy field (colortex8.ba)
//   - Official 128^3 NubisVoxelCloudNoise (R/G = Curly-Alligator, B/A = Alligator)
//     at two incommensurate rotated 3D scales (macro 1500 m + detail 440 m)
//     via verbatim VoxelCloudSampler.cg ValueErosion
//   - Physical UCLA-LES adiabatic LWC vertical profile (airy translucent edges
//     + dense billowing convective tops, zero "clay/marshmallow" hard shells).
//
// Shared identically by cloud_scatter.csh, cloud_shadows.glsl, troposphere.glsl, and PT.

#include "/include/utility/geometry.glsl"
#include "/include/sky/clouds/coverage_map.glsl"

const float cloud_planet_radius = 6371e3;

// Temporary debug toggle: uncomment to restore Phase 1 UCLA-LES 1440 volume.
// Removed together with tmp_les_1440.dat after Phase 3 sign-off.
// #define CLOUDS_PHASE1_LES

#ifdef CLOUDS_PHASE1_LES
uniform sampler3D les_water_tex;
const float les_tile_extent = 6400.0;
const float les_base_altitude = 850.0;
const float les_thickness = 1400.0;
const float les_extinction = 0.11;
#endif

float troposphere_bottom() {
#ifdef CLOUDS_PHASE1_LES
    return cloud_planet_radius + les_base_altitude;
#else
    return clouds_params.geometry.x;
#endif
}

float troposphere_max_depth() {
#ifdef CLOUDS_PHASE1_LES
    return les_thickness;
#else
    return clouds_params.geometry.w;
#endif
}

float troposphere_extinction() {
#ifdef CLOUDS_PHASE1_LES
    return les_extinction;
#else
    return clouds_params.optics.x;
#endif
}

// Local height above the spherical cloud-base tangent plane (avoids planet-radius cancellation).
float troposphere_height(vec3 pos) {
    float base_r = troposphere_bottom();
    float y = base_r + pos.y;
    float xz2 = dot(pos.xz, pos.xz);
    return pos.y + xz2 / (sqrt(y * y + xz2) + y);
}

vec2 troposphere_world_xz(vec3 pos) {
    return pos.xz + camera_world_xz() * CLOUDS_SCALE;
}

#ifdef CLOUDS_PHASE1_LES
vec3 troposphere_water_coord(vec3 pos, float h) {
    vec2 world = troposphere_world_xz(pos);
    return vec3(fract(world / les_tile_extent), clamp(h / les_thickness, 0.0, 1.0));
}
#else

// Exact VoxelCloudSampler.cg ValueErosion
float nubis_value_erosion(float value, float old_min) {
    float denom = max(1.0 - old_min, 1e-4);
    return clamp((value - old_min) / denom, 0.0, 1.0);
}

vec2 sample_cloud_weather_world(vec2 world_xz) {
#ifdef CLOUDS_USE_LOCAL_COVERAGE_MAP
    return sample_clouds_coverage_map(world_xz - camera_world_xz() * CLOUDS_SCALE);
#else
    return clouds_world_weather_field(world_xz);
#endif
}

// Two-scale Nubis^3 + LES-adiabatic volumetric density in world atmospheric metres.
//   with_detail = false -> 1-fetch macro 3D fluid sculpture (for cloud_scatter.csh & deep sun taps)
//   with_detail = true  -> full 2-fetch Nubis^3 Alligator + Curly-Alligator up-rez (view & near sun)
float n3_density_world(vec2 world_xz, float h_m, float ray_dist, bool with_detail) {
    float max_depth = troposphere_max_depth();
    if (h_m <= 0.0 || h_m >= max_depth) return 0.0;

    float wind_shear = clouds_params.convection.w;
    vec2 shear_off = clouds_wind_dir * (h_m * wind_shear);
    vec2 weather = sample_cloud_weather_world(world_xz - shear_off);
    float cov = weather.x;
    if (cov <= 0.008) return 0.0;

    float buoy = weather.y;
    float base_depth = clouds_params.geometry.y;
    float tower_height = clouds_params.geometry.z;
    float stratus = clouds_params.low_shape.z;
    float convective = clouds_params.convection.x;
    float anvil = clouds_params.convection.y;

    // Continuous local cloud top height (thin wispy margins ~0.32x -> tall domes ~1.0x)
    float fair_top = base_depth * mix(0.32, 1.02, buoy);
    float sheet_top = base_depth * mix(0.68, 1.00, buoy);
    float top_h = mix(fair_top, sheet_top, stratus);
    float tower_w = convective * smoothstep(0.50, 0.90, buoy);
    top_h += tower_height * tower_w;

    float hf = h_m / max(top_h, 1.0);
    if (hf <= 0.0 || hf >= 1.0) return 0.0;

    // Physical LES vertical envelope:
    // - Clean flat LCL condensation base (0..0.14)
    // - Full broad belly through mid-level (0.14..0.55) -> no conical "pancake hats"
    // - Organic domed taper toward top (0.50..1.0)
    float bot_ramp = mix(0.13, 0.24, stratus);
    float bot_prof = smoothstep(0.0, bot_ramp, hf);
    float top_prof = 1.0 - smoothstep(mix(0.46, 0.62, buoy), 1.0, hf);

    // Cumulonimbus anvil cap expansion at upper troposphere
    float anvil_w = anvil * tower_w;
    float anvil_band = 0.0;
    float cov_eff = cov;
    if (anvil_w > 0.01 && hf > 0.62) {
        anvil_band = smoothstep(0.62, 0.84, hf) * anvil_w;
        cov_eff = pow(max(cov, 1e-4), mix(1.0, 0.42, anvil_band));
        float anvil_top = 1.0 - smoothstep(0.84, 1.0, hf);
        top_prof = mix(top_prof, max(top_prof, anvil_top * 0.90), anvil_band);
    }

    float P = clamp(cov_eff * bot_prof * top_prof, 0.0, 1.0);
    if (P <= 0.006) return 0.0;

    // Advected 3D cloud-air coordinates (Z-up for official NubisVoxelCloudNoise)
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec2 adv_xz = world_xz - clouds_wind * world_age - shear_off * 0.65;
    float boil_y = world_age * (0.08 * CLOUDS_VOLUMETRIC_WIND_SPEED);

    // DetailType T (Schneider SY s25-28): wispy undersides/rims/anvils -> billowy growing domes
    float base_type = clouds_params.optics.y;
    float T = base_type * smoothstep(0.04, 0.30, hf) * mix(0.45, 1.0, smoothstep(0.05, 0.42, P));
    T = mix(T, 0.12, anvil_band);

    // --- Cascade 1: Macro/Meso 3D fluid sculpture (~1550 m tile) ---
    // Carves real 3D convective billows, overhangs, gaps and torn banks at the
    // exact 350..1500 m wavelength band measured in UCLA-LES 1440.
    vec3 uvw1 = vec3(adv_xz, h_m * 1.15 - boil_y * 0.5) * (0.00064 / size);
    vec4 n1 = textureLod(SAMPLER_CLOUD_SHAPE, uvw1, 0.0);

    float wispy1 = mix(n1.r, n1.g, P);
    float billow1 = mix(n1.b, n1.a, sqrt(sqrt(P))) * 0.58;
    float erosion1 = mix(wispy1, billow1, T) * clouds_params.optics.z * mix(1.0, 0.55, stratus);
    float macro = nubis_value_erosion(P, clamp(erosion1, 0.0, 0.92));
    if (macro <= 0.004) return 0.0;

    float d = macro;
    if (with_detail) {
        // --- Cascade 2: Nubis^3 fine surface up-rez (~440 m tile, rotated 37 deg) ---
        // Incommensurate scale + rotation eliminates periodic tiling completely.
        const mat2 rot37 = mat2(0.80, -0.60, 0.60, 0.80);
        vec2 rot_xz = rot37 * adv_xz;
        vec3 uvw2 = vec3(rot_xz, h_m - boil_y) * (0.00225 / size) + vec3(0.37, 0.71, 0.19);
        vec4 n2 = textureLod(SAMPLER_CLOUD_SHAPE, uvw2, 0.0);

        // Gentle distance LOD: blend HF (G/A) -> LF (R/B) over 5..18 km (never wipes to flat!)
        float hf_fade = smoothstep(5000.0, 18000.0, ray_dist);
        float n2_g = mix(n2.g, n2.r, hf_fade);
        float n2_a = mix(n2.a, n2.b, hf_fade);

        // Exact VoxelCloudSampler.cg wispy / billowy composites
        float wispy2 = mix(n2.r, n2_g, macro);
        float billow2 = mix(n2.b * 0.36, n2_a * 0.36, sqrt(sqrt(macro)));
        float e2 = mix(wispy2, billow2, T);

        // Near-camera HHF fold (VoxelCloudSampler.cg lines 71-76)
        if (ray_dist > 0.0 && ray_dist < 220.0) {
            float tg = abs(abs(n2.g * 2.0 - 1.0) * 2.0 - 1.0);
            float ta = abs(abs(n2.a * 2.0 - 1.0) * 2.0 - 1.0);
            float tg2 = tg * tg;
            float hhf = clamp(mix(1.0 - tg2 * tg2, ta * ta, T), 0.0, 1.0);
            float hb = mix(0.86, 1.0, clamp((ray_dist - 60.0) / 160.0, 0.0, 1.0));
            e2 = mix(hhf, e2, hb);
        }

        // Edge-focused erosion: carves airy cauliflower domes & wispy fringes
        // while keeping cloud cores coherent (zero internal swiss-cheese pitting)
        float edge_weight = (1.0 - 0.35 * macro) * clouds_params.optics.w;
        d = nubis_value_erosion(macro, clamp(e2 * edge_weight, 0.0, 0.92));
        if (d <= 0.0) return 0.0;
    } else {
        // Mean attenuation of Cascade 2 so cloud_scatter.csh matches view optical depth
        float mean_e2 = mix(0.130, 0.142, T) * (1.0 - 0.35 * macro) * clouds_params.optics.w;
        d = nubis_value_erosion(macro, clamp(mean_e2, 0.0, 0.90));
        if (d <= 0.0) return 0.0;
    }

    // Physical UCLA-LES adiabatic LWC curve:
    // - Soft translucent evaporating rims (0.01..0.05) instead of hard clay walls
    // - Liquid water content increases linearly from LCL base toward sunlit upper domes
    float adiabatic = mix(0.24, 0.95, smoothstep(0.0, 0.72, hf)) * mix(1.0, 0.60, anvil_band);
    float lwc = d * (0.38 + 0.62 * d) * adiabatic;

    // Gentle fly-through clearance only within 10..60 m of the camera
    if (with_detail && ray_dist > 0.0 && ray_dist < 60.0) {
        lwc *= mix(0.25, 1.0, clamp((ray_dist - 10.0) / 50.0, 0.0, 1.0));
    }
    return lwc;
}

// Fast 1-fetch 2D empty check for conservative raymarch skipping
bool cloud_column_is_empty(vec3 pos) {
    float h = troposphere_height(pos);
    float max_depth = troposphere_max_depth();
    if (h <= 0.0 || h >= max_depth) return true;
    vec2 shear_off = clouds_wind_dir * (h * clouds_params.convection.w);
    vec2 w = sample_cloud_weather_world(troposphere_world_xz(pos) - shear_off);
    return w.x <= 0.008;
}
#endif

// World-space optically matched 3D macro density for cloud_scatter.csh.
float sample_cloud_density_profile_world(vec2 world_xz, float h) {
    float depth = troposphere_max_depth();
    if (h <= 0.0 || h >= depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    vec3 uv = vec3(fract(world_xz / les_tile_extent), clamp(h / les_thickness, 0.0, 1.0));
    return textureLod(les_water_tex, uv, 0.0).r;
#else
    return n3_density_world(world_xz, h, 2000.0, false);
#endif
}

// Full up-rezzed density for primary raymarch, sun optical depth, and cloud shadows.
float sample_cloud_density(vec3 pos, float ray_dist) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    return textureLod(les_water_tex, troposphere_water_coord(pos, h), 0.0).r;
#else
    vec2 world_xz = troposphere_world_xz(pos);
#if defined PROGRAM_DEFERRED0
    return n3_density_world(world_xz, h, 4000.0, false);
#elif defined PROGRAM_PREPARE1
    return n3_density_world(world_xz, h, 3000.0, false);
#else
    bool detail = ray_dist > 0.0;
    return n3_density_world(world_xz, h, detail ? ray_dist : 2000.0, detail);
#endif
#endif
}

float cloud_view_density(vec3 pos, float t, float cam_dist) {
    const float limit = CLOUDS_VOLUMETRIC_DISTANCE;
    float fade = 1.0 - smoothstep(0.58 * limit, limit, t);
    if (fade <= 0.0) return 0.0;
    return sample_cloud_density(pos, cam_dist) * fade;
}

vec2 troposphere_view_interval(vec3 eye, vec3 dir) {
    float base_r = troposphere_bottom();
    float r = length(eye);
    if (r < base_r && intersect_sphere(eye, dir, min(r - 10.0, cloud_planet_radius)).y >= 0.0) {
        return vec2(0.0);
    }
    return intersect_spherical_shell(eye, dir, base_r, base_r + troposphere_max_depth());
}

#endif // INCLUDE_SKY_CLOUDS_DENSITY
