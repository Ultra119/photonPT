#if !defined INCLUDE_SKY_CLOUDS_DENSITY
#define INCLUDE_SKY_CLOUDS_DENSITY

// Single source of truth for tropospheric cloud shell geometry and density.
// Architecture (Guerrilla HZD / Nubis 17 / Nubis Evolved + preserved b22b8fe surface):
//   - 2D NDF Weather & Type Field (colortex8.zw + smooth C2 Perlin heights/bottomType):
//       * 7 canonical HZD presets (cumulus, clear, scattered, towering, stratocumulus, overcast, storm)
//       * Exact N17 Perlin / Perlin-Worley islands + synoptic gate + W2 post-gate biases
//   - 3D Base Shape (colortex7 = 128^3 HZD Perlin-Worley + 3 Worley fBMs, 5.2 km tile):
//       * Tricubic B-spline read in near/mid view (H5), trilinear far & light volume
//       * Nubis Evolved 64x64 vertical profile LUT with exact hzd_table_type (0.14 / 0.27 / table_cu)
//       * H7 baseLump + H6 smooth heightFromCoverage + H5 Horizon Ring + F1 multi-tap Fractus
//       * STORM_PRESET geometry (anvilFlatten, anvilDensityFix, cheap 4-tap downwind anvil shift)
//   - Preserved b22b8fe Surface, Edges & Physics (colortex6 = 128^3 NubisVoxelCloudNoise):
//       * GP7/b22b8fe ValueErosion order with gentle P2.5d directional/facing Edge Character
//       * Near-camera HHF fold (< 220 m) + matched mean attenuation for cloud_scatter.csh
//       * UCLA-LES adiabatic LWC curve (airy rims + dense sunlit tops)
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

float troposphere_layer_span() {
#ifdef CLOUDS_PHASE1_LES
    return les_thickness;
#else
    return clouds_params.geometry.y;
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

// Conservative active vertical ceiling (m) for the two-cascade light volume & horizon fallback.
// Fits all 28 fine / 16 coarse Z-slices tightly around active cloud heights (2-6x sharper
// vertical base-to-top shading on cumulus/stratocumulus/overcast at zero extra GPU cost).
float troposphere_scatter_depth() {
    float max_depth = troposphere_max_depth();
#ifdef CLOUDS_PHASE1_LES
    return max_depth;
#else
    if (clouds_params.convection.y > 0.02) return max_depth;
    float layer_span = troposphere_layer_span();
    vec4 hzd_ndf = clouds_unpack_hzd_ndf(clouds_params);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    float spatial_mix = clamp01(clouds_params.convection.z);
    float eff_max_h = mix(hzd_shape.x, max(hzd_shape.x, 1.0), spatial_mix);
    float eff_table_cu = mix(hzd_shape.w, max(hzd_shape.w, 0.72), spatial_mix);
    float eff_type_bias = mix(hzd_ndf.z, max(hzd_ndf.z, 0.25), spatial_mix);
    float max_h_bound = clamp(eff_max_h + 0.75 * hzd_shape.y, 0.15, 1.0);
    float max_top_type = clamp(1.0 + eff_type_bias, 0.0, 1.0);
    float u_top_max = max_top_type < 0.5
        ? mix(0.14, 0.27, max_top_type * 2.0)
        : mix(0.27, eff_table_cu, max_top_type * 2.0 - 1.0);
    float lut_top = clamp(0.18 + 0.85 * u_top_max, 0.28, 1.0);
    return clamp(max_h_bound * lut_top * layer_span * 1.18, 550.0, max_depth);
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

float hzd_remap01(float v, float a, float b) {
    return clamp((v - a) / max(b - a, 1e-5), 0.0, 1.0);
}

vec2 sample_cloud_weather_world(vec2 world_xz) {
#ifdef CLOUDS_USE_LOCAL_COVERAGE_MAP
    return sample_clouds_coverage_map(world_xz - camera_world_xz() * CLOUDS_SCALE);
#else
    return clouds_world_weather_field(world_xz);
#endif
}

// 5-channel Guerrilla NDF sample per world column (F2 32 km scale: heightCells=6, bottomTypeCells=6 -> 5333 m):
//   coverage, topType from colortex8.zw (16-bit bilinear)
//   bottomType, minHeight, maxHeight from preset + smooth C2 Perlin (zero white-noise roof spikes!)
struct CloudNdf {
    float coverage;
    float top_type;
    float bottom_type;
    float min_h;
    float max_h;
    float h_from_cov;
    float table_cu;
};

CloudNdf sample_cloud_ndf_with_zone(vec2 world_xz, vec2 w, vec4 hzd_shape, vec3 zone_hft) {
    CloudNdf n;
    n.coverage = w.x;
    n.top_type = w.y;
    // Fast 100%-lossless early-out on clear columns:
    // colortex7 max(base) = 0.8991 -> remap(base * grad, 1 - cov, 1) == 0 strictly for cov <= 0.085!
    if (w.x <= 0.085 && clouds_params.convection.y <= 0.02) {
        n.bottom_type = 0.45;
        n.min_h = 0.0;
        n.max_h = zone_hft.x;
        n.h_from_cov = zone_hft.y;
        n.table_cu = zone_hft.z;
        return n;
    }

    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec2 adv_m = world_xz - 0.5 * clouds_wind * world_age;
    // 1-tap hardware-bilinear smooth noise from pre-baked noisetex.rga (R/G/A are smooth
    // band-limited Perlin channels with dx_std=0.014..0.037, zero white-noise spikes; B unused).
    vec3 s = textureLod(noisetex, adv_m / (85333.0 * size) + vec2(0.17, 0.43), 0.0).rga;
    float n_bot = (s.x - 0.500) * 1.75;
    float n_min = (s.y - 0.429) * 1.45;
    float n_max = (s.z - 0.535) * 2.40;

    float preset_max_h = zone_hft.x;
    float h_var = hzd_shape.y;

    // F2 per-area bases: centre 0.45, correlation -0.60 with topType (crisp bases under cumulus,
    // soft ragged bases under stratiform), regional spread matching HZD bottomTypeRange=1.5
    n.bottom_type = clamp(0.45 - 0.60 * (w.y - 0.5) + 2.10 * n_bot, 0.0, 1.0);
    // HZD NDF heights: minHeight=0 + h_var*fBm, maxHeight=preset_max_h + h_var*fBm
    n.min_h = clamp(h_var * n_min, 0.0, 0.25);
    n.max_h = max(clamp(preset_max_h + h_var * n_max, 0.0, 1.0), min(n.min_h + 0.05, 1.0));
    n.h_from_cov = zone_hft.y;
    n.table_cu = zone_hft.z;
    return n;
}

CloudNdf sample_cloud_ndf_from_w(vec2 world_xz, vec2 w, vec4 hzd_shape) {
    vec3 base_hft = vec3(hzd_shape.x, hzd_shape.z, hzd_shape.w);
    if (w.x <= 0.085 && clouds_params.convection.y <= 0.02) {
        return sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, base_hft);
    }
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec2 adv_m = world_xz - 0.5 * clouds_wind * world_age;
    vec3 zone_hft = sample_cloud_spatial_shape(adv_m, size, base_hft, clamp01(clouds_params.convection.z));
    return sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
}

CloudNdf sample_cloud_ndf(vec2 world_xz, vec4 hzd_shape) {
    return sample_cloud_ndf_from_w(world_xz, sample_cloud_weather_world(world_xz), hzd_shape);
}

// Fast 1-tap LUT fetches on 64x64 cloud_profile_lut (for sun shadow taps & cloud_scatter.csh)
float hzd_lut_r_1tap(float u, float v) {
    ivec2 c = clamp(ivec2(round(vec2(u, v) * 63.0)), ivec2(0), ivec2(63));
    return texelFetch(cloud_profile_lut, c, 0).r;
}
float hzd_lut_g_1tap(float u, float v) {
    ivec2 c = clamp(ivec2(round(vec2(u, v) * 63.0)), ivec2(0), ivec2(63));
    return texelFetch(cloud_profile_lut, c, 0).g;
}
float hzd_lut_b_1tap(float u, float v) {
    ivec2 c = clamp(ivec2(round(vec2(u, v) * 63.0)), ivec2(0), ivec2(63));
    return texelFetch(cloud_profile_lut, c, 0).b;
}

// Explicit hardware-independent 4-tap single-channel bilinear fetches on 64x64 cloud_profile_lut
// (Iris binds raw .dat customTexture with GL_NEAREST, ignoring .mcmeta).
float hzd_lut_r(float u, float v) {
    vec2 p = vec2(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0)) * 63.0;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = p - vec2(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    float c00 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.x), 0).r;
    float c10 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.x), 0).r;
    float c01 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.y), 0).r;
    float c11 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.y), 0).r;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

float hzd_lut_g(float u, float v) {
    vec2 p = vec2(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0)) * 63.0;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = p - vec2(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    float c00 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.x), 0).g;
    float c10 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.x), 0).g;
    float c01 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.y), 0).g;
    float c11 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.y), 0).g;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

float hzd_lut_b(float u, float v) {
    vec2 p = vec2(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0)) * 63.0;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = p - vec2(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    float c00 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.x), 0).b;
    float c10 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.x), 0).b;
    float c01 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.y), 0).b;
    float c11 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.y), 0).b;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

// Exact HZD piecewise-linear type mapping onto Nubis Evolved LUT top-type axis (F1/F2):
//   NDF topType 0.0 (stratus) -> 0.14, 0.5 (stratocumulus) -> 0.27, 1.0 (cumulus) -> table_cu (0.40..0.75)
float hzd_table_type(float cloud_type, float table_cu) {
    float x = clamp(cloud_type, 0.0, 1.0);
    return x < 0.5
        ? mix(0.14, 0.27, x * 2.0)
        : mix(0.27, table_cu, x * 2.0 - 1.0);
}

// Strictly conservative upper height fraction where cloud_profile_lut topTable > 0.002
// (verified directly on 64x64 cloud_profile_lut.dat with +0.06 safety margin).
float hzd_lut_hmax(float u_top) {
    if (u_top <= 0.27) {
        return mix(0.37, 0.50, clamp((u_top - 0.14) / 0.13, 0.0, 1.0));
    }
    if (u_top <= 0.50) {
        return mix(0.50, 0.95, (u_top - 0.27) / 0.23);
    }
    return 1.0;
}

// Nubis Evolved 64x64 vertical profile LUT (R: topTable, G: bottomTable, B: peakTable)
// PROFILE_TABLE_FLOOR = 17/64 = 0.265625 maps minHeight cleanly to the column floor.
float hzd_lut_profile_raw(float u_top, float bottom_type, float h, float hr) {
    const float floor0 = 17.0 / 64.0;
    float v_top = floor0 + clamp(h, 0.0, 1.0) * (1.0 - floor0);
    float top_v = hzd_lut_r(u_top, v_top);
    if (top_v <= 0.001) return 0.0;
    float u_bot = clamp(bottom_type, 0.0, 1.0);
    float v_bot = floor0 + clamp(hr, 0.0, 1.0) * (1.0 - floor0);
    float bot_v = hzd_lut_g(u_bot, v_bot);
    if (bot_v <= 0.001) return 0.0;
    float pk = max(hzd_lut_b(u_top, u_bot), 0.05);
    return clamp(top_v * bot_v / pk, 0.0, 1.0);
}

// Smooth top_taper on raw LUT profile value.
float hzd_finish_gradient(float g, float h) {
    float top_taper = smoothstep(1.0, 0.92, clamp(h, 0.0, 1.0));
    return clamp(g * top_taper, 0.0, 1.0);
}

float hzd_height_gradient(float top_type, float bottom_type, float table_cu, float h, float hr) {
    float u_top = hzd_table_type(top_type, table_cu);
    float g = hzd_lut_profile_raw(u_top, bottom_type, h, hr);
    return hzd_finish_gradient(g, h);
}

// H5: Tricubic B-spline read of 128^3 HZD Perlin-Worley texture (8 hardware trilinear taps).
// Eliminates C0 gradient kinks / terracing when magnified at close/mid range.
vec4 hzd_cubic3(sampler3D tex, vec3 uvw) {
    const vec3 n = vec3(128.0);
    vec3 x = uvw * n - 0.5;
    vec3 i = floor(x);
    vec3 f = x - i;
    vec3 f2 = f * f;
    vec3 f3 = f2 * f;
    vec3 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) * (1.0 / 6.0);
    vec3 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) * (1.0 / 6.0);
    vec3 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) * (1.0 / 6.0);
    vec3 w3 = f3 * (1.0 / 6.0);
    vec3 g0 = w0 + w1;
    vec3 g1 = w2 + w3;
    vec3 h0 = (i - 0.5 + w1 / g0) / n;
    vec3 h1 = (i + 1.5 + w3 / g1) / n;

    vec4 r = vec4(0.0);
    r += (g0.x * g0.y * g0.z) * textureLod(tex, vec3(h0.x, h0.y, h0.z), 0.0);
    r += (g1.x * g0.y * g0.z) * textureLod(tex, vec3(h1.x, h0.y, h0.z), 0.0);
    r += (g0.x * g1.y * g0.z) * textureLod(tex, vec3(h0.x, h1.y, h0.z), 0.0);
    r += (g1.x * g1.y * g0.z) * textureLod(tex, vec3(h1.x, h1.y, h0.z), 0.0);
    r += (g0.x * g0.y * g1.z) * textureLod(tex, vec3(h0.x, h0.y, h1.z), 0.0);
    r += (g1.x * g0.y * g1.z) * textureLod(tex, vec3(h1.x, h0.y, h1.z), 0.0);
    r += (g0.x * g1.y * g1.z) * textureLod(tex, vec3(h0.x, h1.y, h1.z), 0.0);
    r += (g1.x * g1.y * g1.z) * textureLod(tex, vec3(h1.x, h1.y, h1.z), 0.0);
    return r;
}

// H6 height from coverage (shaper.wgsl.ts hzdColumnTop, spike-free):
// Preset drives height_from_cov / height_cov_ref (0.40/0.40 HZD default, 0.85/0.85 scattered).
float hzd_column_top(float bottom_m, float top_m, float cov_t, float h_from_cov) {
    float ref = max(h_from_cov, 0.10);
    float x = clamp(cov_t / ref, 0.0, 1.0);
    return bottom_m + max(top_m - bottom_m, 1.0) * mix(1.0, x, h_from_cov);
}

// Continuous 3D Cumulonimbus incus + downwind glaciated anvil evaluator (zero discrete staircase
// taps, zero vertical wall snaps, zero 3D-noise erasure).
// Evaluates a single sparse macro-cell Cb:
//   - Broad congestus apron -> tapered boiling updraft trunk -> domed overshooting top
//   - Continuous wedge-tapered downwind ice anvil plume with frayed wind-aligned streaks
// Outputs:
//   out_anvil_share : [0..1] 0 in boiling cauliflower tower, 1 in fibrous ice anvil shelf
//   out_plume_t     : [0..1] radial/downwind distance along anvil plume (for airy rim fade)
//   out_tower_w     : [0..1] boiling tower dominance (drives crisp cauliflower detail)
float hzd_cb_incus_coarse(
    vec2 world_xz,
    vec4 cb,
    float h_m,
    float bottom_m,
    float max_depth,
    float anvil,
    float size,
    out float out_anvil_share,
    out float out_plume_t,
    out float out_tower_w
) {
    out_anvil_share = 0.0;
    out_plume_t = 0.0;
    out_tower_w = 0.0;
    float span = max(max_depth - bottom_m, 1.0);
    if (h_m <= bottom_m || h_m >= max_depth) return 0.0;
    float hs = (h_m - bottom_m) / span;

    // Single smooth 3-channel Perlin warp from noisetex.rga (R/G = domain warp, A = rim/underside fray)
    vec2 drift = clouds_wind * world_age;
    vec2 adv = world_xz - 0.5 * drift;
    vec3 wn = textureLod(noisetex, adv / (38000.0 * size) + vec2(0.19, 0.73), 0.0).rga - 0.5;

    vec2 wd = clouds_wind_dir;
    float rad = max(cb.z, 1000.0);
    float along = cb.x + 2600.0 * size * wn.x;
    float across = cb.y + 2600.0 * size * wn.y;

    // Part 1: Tapered boiling convective tower with smooth radial dome cap (no sheer vertical wall!)
    float lean = 0.28 * rad * hs;
    float r_t_scale = mix(1.42, 0.86, smoothstep(0.05, 0.64, hs));
    r_t_scale = mix(r_t_scale, 0.50, smoothstep(0.76, 0.98, hs));
    float d_tower = length(vec2(along - lean, across)) / (rad * r_t_scale);
    float tower_radial = 1.0 - smoothstep(0.28, 1.16, d_tower);
    float tower_cap = mix(0.46, 0.99, smoothstep(0.0, 0.78, tower_radial));
    float tower_v = smoothstep(0.0, 0.09, hs) * smoothstep(tower_cap + 0.06, tower_cap - 0.14, hs);
    float tower_env = tower_radial * tower_v;

    // Part 2: Continuous wedge-tapered downwind glaciated anvil canopy (hs > ~0.58)
    float anvil_env = 0.0;
    float plume_t = 0.0;
    if (hs > 0.56) {
        float x_anv = (along >= 0.0) ? (along / (3.15 * rad)) : (along / (1.35 * rad));
        float flare = mix(1.18, 1.66, smoothstep(-0.25, 0.62, x_anv));
        flare = mix(flare, 1.02, smoothstep(0.72, 1.05, x_anv));
        float y_anv = across / (rad * flare);
        float r_anv = length(vec2(x_anv, y_anv)) + 0.34 * wn.z;
        plume_t = clamp(r_anv, 0.0, 1.0);
        float anvil_horiz = 1.0 - smoothstep(0.32, 1.06, r_anv);
        if (anvil_horiz > 0.002) {
            float z_bot = mix(0.60, 0.78, smoothstep(0.12, 0.94, plume_t)) + 0.045 * wn.z;
            float z_top = mix(0.95, 0.89, smoothstep(0.25, 1.00, plume_t));
            float anvil_v = smoothstep(z_bot, z_bot + 0.11, hs)
                          * smoothstep(z_top + 0.03, z_top - 0.09, hs);
            anvil_env = anvil_horiz * anvil_v;
        }
    }

    float cb_maturity = smoothstep(0.02, 0.28, anvil) * cb.w;
    float cb_env = max(tower_env, anvil_env) * cb_maturity;
    if (cb_env <= 0.005) return 0.0;

    float anvil_share = clamp(anvil_env / max(tower_env + anvil_env * 0.35, 1e-4), 0.0, 1.0);
    out_anvil_share = anvil_share;
    out_plume_t = plume_t;
    out_tower_w = clamp(tower_env * cb_maturity, 0.0, 1.0);

    // Sample full-contrast 3D HZD Perlin-Worley (NEVER flattened to a constant!):
    // Tower stays isotropic boiling cumulus; anvil stretches 2.1:1 along wind into fibrous ice streaks.
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - wd * (hs * 520.0) - drift;
    float stretch = mix(1.0, 2.15, anvil_share);
    vec2 q_stretch = q_xz - wd * (dot(q_xz, wd) * (1.0 - 1.0 / stretch));
    // Slightly compress vertical 3D noise frequency inside the thin anvil shelf for horizontal striations
    float q_y = (h_m - upward) * mix(1.0, 1.35, anvil_share);
    vec3 uvw = vec3(q_stretch.x, q_y, q_stretch.y) / (5200.0 * size);
    vec4 A = textureLod(SAMPLER_CLOUD_DETAIL, uvw, 0.0);

    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);

    // Coverage tapers smoothly across the full radial & vertical envelope so 3D Worley pockets
    // sculpt boiling cauliflower turrets on the tower and frayed translucent tendrils on the anvil.
    float cov_cb = mix(0.18, mix(0.86, 0.78, anvil_share), smoothstep(0.0, 0.80, cb_env));
    float grad_cb = mix(0.54, 1.0, smoothstep(0.0, 0.62, cb_env));
    float d = hzd_remap01(base * grad_cb, 1.0 - cov_cb, 1.0);
    if (d <= 0.0) return 0.0;

    float fade_k = mix(0.35, 1.0, clamp(hs / 0.14, 0.0, 1.0));
    return clamp(d * fade_k, 0.0, 1.0);
}

// Core coarse HZD dimensional profile at (world_xz, h_m) using pre-fetched NDF & bounds.
// fast_lut = true uses 1-tap LUT fetches (sun taps, scatter, coarse empty probe);
// fast_lut = false uses full 4-tap bilinear LUT (primary view integration).
float hzd_coarse_eval(
    vec2 world_xz,
    float h_m,
    float bottom_m,
    float top_m,
    float cov,
    CloudNdf n,
    float table_cu,
    float size,
    bool use_cubic,
    bool fast_lut,
    out vec4 out_A,
    out float out_h
) {
    out_A = vec4(0.5, 0.7, 0.7, 0.7);
    out_h = 0.0;
    if (h_m <= bottom_m || h_m >= top_m || top_m - bottom_m < 1.0) return 0.0;

    float h = (h_m - bottom_m) / (top_m - bottom_m);
    out_h = h;

    // H7 baseLump early-out: fetch top_v and pk ONCE, reuse for final gradient
    const float floor0 = 17.0 / 64.0;
    float base_lump = 0.075 * (1.0 - 0.55 * clouds_params.low_shape.z);
    float lump_max = 2.0 * base_lump;
    float u_top = hzd_table_type(n.top_type, table_cu);
    float u_bot = clamp(n.bottom_type, 0.0, 1.0);
    float v_top = floor0 + clamp(h, 0.0, 1.0) * (1.0 - floor0);
    float top_v = fast_lut ? hzd_lut_r_1tap(u_top, v_top) : hzd_lut_r(u_top, v_top);
    if (top_v <= 0.001) return 0.0;

    float v_bot_max = floor0 + clamp(h + lump_max, 0.0, 1.0) * (1.0 - floor0);
    float bot_max = fast_lut ? hzd_lut_g_1tap(u_bot, v_bot_max) : hzd_lut_g(u_bot, v_bot_max);
    if (bot_max <= 0.001) return 0.0;

    float pk0 = fast_lut ? hzd_lut_b_1tap(u_top, u_bot) : hzd_lut_b(u_top, u_bot);
    float inv_pk = top_v / max(pk0, 0.05);
    if (hzd_finish_gradient(clamp(inv_pk * bot_max, 0.0, 1.0), h) <= 0.002) {
        return 0.0;
    }

    // 1. Wind lean + scroll (GP7 p.109-110)
    float cloud_top_offset = mix(420.0, 620.0, clouds_params.convection.w * 6.0);
    vec2 drift = clouds_wind * world_age;
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - clouds_wind_dir * (h * cloud_top_offset) - drift;
    vec3 q_shape = vec3(q_xz.x, h_m - upward, q_xz.y);

    // 2. HZD 128^3 Perlin-Worley base shape (colortex7, 5.2 km tile)
    vec3 uvw_shape = q_shape / (5200.0 * size);
    vec4 A = use_cubic
        ? hzd_cubic3(SAMPLER_CLOUD_DETAIL, uvw_shape)
        : textureLod(SAMPLER_CLOUD_DETAIL, uvw_shape, 0.0);
    out_A = A;

    // H7 baseLump: only fetch bot_v at actual lump height (reuses inv_pk!)
    float lump = clamp(base_lump * ((A.g - 0.695) / 0.105), 0.0, lump_max);
    float v_bot = floor0 + clamp(h + lump, 0.0, 1.0) * (1.0 - floor0);
    float bot_v = fast_lut ? hzd_lut_g_1tap(u_bot, v_bot) : hzd_lut_g(u_bot, v_bot);
    float gradient = hzd_finish_gradient(clamp(inv_pk * bot_v, 0.0, 1.0), h);
    if (gradient <= 0.002) return 0.0;

    // 3. GP7 p.106 base shape: Perlin-Worley R dilated by 3-octave Worley fBm G/B/A
    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);

    // 4. HFW p.17 / Takram coverage inflation: remap(base * gradient, 1 - cov, 1)
    float d = hzd_remap01(base * gradient, 1.0 - cov, 1.0);
    if (d <= 0.0) return 0.0;

    // 5. Soft base fade before surface erosion (HZD s35-36)
    float fade_k = mix(0.35, 1.0, clamp(h / 0.18, 0.0, 1.0));
    return clamp(d * fade_k, 0.0, 1.0);
}

// F1 Fractus helper: probes whether a cloud belly sits overhead at world_xz
// Early-outs on vertical band [f_top - frac_drop, f_top + 40] BEFORE LUT or 3D texture fetches,
// and uses 1-tap LUT (hb = 0.09 constant) for the soft fractus mask.
float hzd_belly_probe_band(
    vec2 world_xz,
    CloudNdf n,
    float h_m,
    float f_off,
    float frac_drop,
    float layer_span,
    float size
) {
    if (n.coverage <= 0.02) return 0.0;
    float bottom_m = n.min_h * layer_span;
    float top_m = hzd_column_top(bottom_m, n.max_h * layer_span, n.coverage, n.h_from_cov);
    const float hb = 0.09;
    float alt_b = bottom_m + hb * max(top_m - bottom_m, 1.0);
    float f_top = alt_b + f_off;
    if (h_m <= f_top - frac_drop || h_m >= f_top + 40.0) return 0.0;

    float v = smoothstep(f_top - frac_drop, f_top - 0.5 * frac_drop, h_m)
            * (1.0 - smoothstep(f_top - 0.5 * frac_drop, f_top + 40.0, h_m));
    if (v <= 0.005) return 0.0;

    const float floor0 = 17.0 / 64.0;
    const float v_hb = floor0 + hb * (1.0 - floor0);
    float u_top = hzd_table_type(n.top_type, n.table_cu);
    float u_bot = clamp(n.bottom_type, 0.0, 1.0);
    float top_v = hzd_lut_r_1tap(u_top, v_hb);
    if (top_v <= 0.001) return 0.0;
    float bot_v = hzd_lut_g_1tap(u_bot, v_hb);
    if (bot_v <= 0.001) return 0.0;
    float g = clamp(top_v * bot_v / max(hzd_lut_b_1tap(u_top, u_bot), 0.05), 0.0, 1.0);
    if (g <= 0.01) return 0.0;

    vec2 drift = clouds_wind * world_age;
    vec2 q_xz = world_xz - clouds_wind_dir * (hb * 450.0) - drift;
    vec3 q_shape = vec3(q_xz.x, alt_b - 0.10 * length(drift), q_xz.y);
    vec4 A = textureLod(SAMPLER_CLOUD_DETAIL, q_shape / (5200.0 * size), 0.0);
    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);
    float pres = clamp(hzd_remap01(base * g, 1.0 - n.coverage, 1.0) / 0.16, 0.0, 1.0);
    return pres * v;
}

// F1 Fractus / Scud: ragged wisps clinging to cloud bellies & trailing downwind.
// Reuses n0 directly (480 m upwind is inside the same 5 km NDF / 24 km zone cell) and uses
// a single 3D belly probe so empty sub-base air never triggers 2x colortex7 + 12-hash overhead.
float hzd_fractus_density(vec2 world_xz, CloudNdf n0, float h_m, float ray_dist, float layer_span, vec4 hzd_shape, float size) {
    if (ray_dist <= 0.0 || ray_dist > 5200.0 || h_m > 0.30 * layer_span) return 0.0;
    // Fast exact per-column height band check using already-computed n0 (when n0 is valid)
    float bottom0 = n0.min_h * layer_span;
    float max_top0 = (n0.coverage > 0.085) ? (n0.max_h * layer_span) : (clamp(max(hzd_shape.x, 1.0) + hzd_shape.y, 0.05, 1.0) * layer_span);
    float h_hi = bottom0 + 0.09 * max(max_top0 - bottom0, 1.0) + 100.0;
    if (n0.coverage > 0.085 && h_m >= h_hi) return 0.0;

    // Subtle airy wisps in fair weather, attached ragged scud under rain/storm bases
    float frac_strength = mix(0.10, 0.24, clamp(clouds_params.low_shape.z + 0.6 * rainStrength, 0.0, 1.0));
    float dist_fade = 1.0 - smoothstep(3200.0, 5200.0, ray_dist);
    if (frac_strength * dist_fade <= 0.01) return 0.0;

    const float frac_drop = 140.0;
    const float frac_trail = 480.0;
    vec2 wd = clouds_wind_dir;

    vec2 p1 = world_xz - wd * frac_trail;
    vec2 w1 = sample_cloud_weather_world(p1);
    if (w1.x <= 0.12) return 0.0;

    // Suppress wisps directly buried inside thick overhead cloud cores without a 2nd 3D fetch
    float edge_allow = 1.0 - 0.78 * smoothstep(0.18, 0.70, n0.coverage);
    if (edge_allow <= 0.05) return 0.0;

    // Conservative height-band reject using w1 BEFORE fetching noisetex or colortex7
    float top1 = hzd_column_top(bottom0, n0.max_h * layer_span, w1.x, n0.h_from_cov);
    float alt_b1 = bottom0 + 0.09 * max(top1 - bottom0, 1.0);
    if (h_m <= alt_b1 - 1.55 * frac_drop || h_m >= alt_b1 + 0.35 * frac_drop + 40.0) return 0.0;

    float jit = 0.70 * frac_drop * (textureLod(noisetex, world_xz / (28800.0 * size) + vec2(0.13, 0.37), 0.0).r - 0.5);

    CloudNdf n1 = n0;
    n1.coverage = w1.x;
    n1.top_type = w1.y;
    float F = hzd_belly_probe_band(p1, n1, h_m, -0.18 * frac_drop + jit, frac_drop, layer_span, size) * 0.78 * edge_allow;
    if (F <= 0.02) return 0.0;

    // Stretch Curly-Alligator wisps 1.6:1 along the wind
    vec2 adv = world_xz - clouds_wind * world_age;
    vec2 stretched = adv - wd * dot(adv, wd) * (1.0 - 1.0 / 1.6);
    vec3 uvw = vec3(stretched, h_m) / (950.0 * size);
    vec2 ca = textureLod(SAMPLER_CLOUD_SHAPE, uvw, 0.0).rg;
    float wisp = clamp(1.0 - (0.65 * ca.r + 0.35 * ca.g) * 2.2, 0.0, 1.0);
    float d = hzd_remap01(wisp, 1.0 - 0.72 * F, 1.0) * frac_strength * dist_fade;
    if (d <= 0.008) return 0.0;
    return d * (0.38 + 0.62 * d) * 0.24;
}

// Main tropospheric density: Guerrilla HZD/NDF 3D base + preserved b22b8fe Nubis^3/LES surface.
//   detail_mode = -1 -> Fast coarse-to-fine empty probe (trilinear + 1-tap LUT + fractus, no tricubic/P2.5d/Nubis^3)
//   detail_mode =  0 -> HZD trilinear base + 1-tap LUT + matched mean N3 (cloud_scatter.csh & deep sun taps)
//   detail_mode =  1 -> HZD trilinear base + crisp Nubis^3 erosion (near-surface sun tap i==0; no tricubic/P2.5d/fractus)
//   detail_mode =  2 -> HZD tricubic base + full Nubis^3 + P2.5d Edge Character + F1 Fractus (primary view)
//   cb_cache         -> caller-hoisted sparse Cb cell cache:
//                       w < 0.0 = unhoisted (run clouds_storm_cell), w == 0.0 = no Cb nearby,
//                       w > 0.005 = evaluate exact (along, across) in 2 dot products!
//   out_local_h      -> actual local cloud-column height fraction [0..1] (negative for fractus)
float n3_density_world_cb(vec2 world_xz, CloudNdf n, float h_m, float ray_dist, int detail_mode, vec4 cb_cache, out float out_local_h) {
    out_local_h = 0.0;
    float max_depth = troposphere_max_depth();
    if (h_m <= 0.0 || h_m >= max_depth) return 0.0;

    float layer_span = troposphere_layer_span();
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);

    float bottom_m = n.min_h * layer_span;
    float base_top_m = n.max_h * layer_span;
    float cov_eff = n.coverage;
    float top_m = hzd_column_top(bottom_m, base_top_m, cov_eff, n.h_from_cov);

    float P = 0.0;
    float h = 0.0;
    vec4 A = vec4(0.5);
    float table_cu = n.table_cu;
    // Tricubic B-spline is only needed where 128^3 texels (40.6 m) are strongly magnified (< 4.5 km)
    // on foreground surfaces (detail_mode == 2); mid/far & interior steps use hardware trilinear + Nubis^3.
    bool use_cubic = (detail_mode == 2) && ray_dist > 0.0 && ray_dist < 4500.0;
    bool fast_lut = (detail_mode <= 0);

    if (cov_eff > 0.085 && h_m < top_m) {
        P = hzd_coarse_eval(world_xz, h_m, bottom_m, top_m, cov_eff, n, table_cu, size, use_cubic, fast_lut, A, h);
    }

    // Sparse isolated Cumulonimbus incus + continuous downwind fibrous anvil (zero vertical walls!)
    float anvil = (cb_cache.w != 0.0) ? clouds_params.convection.y : 0.0;
    float anvil_band = 0.0;
    float anvil_plume_t = 0.0;
    float cb_tower_w = 0.0;
    if (anvil > 0.02 && !(detail_mode == 0 && h_m < layer_span && P > 0.38)) {
        vec4 cb = (cb_cache.w > 0.005)
            ? clouds_storm_cell_from_cache(world_xz, cb_cache, size)
            : clouds_storm_cell(world_xz, anvil, size);
        if (cb.w > 0.005) {
            float a_share, p_t, t_w;
            float P_cb = hzd_cb_incus_coarse(
                world_xz, cb, h_m, bottom_m, max_depth, anvil, size, a_share, p_t, t_w
            );
            if (P_cb > 0.004) {
                float hs = clamp((h_m - bottom_m) / max(max_depth - bottom_m, 1.0), 0.0, 1.0);
                float cb_dom = smoothstep(0.0, 0.25, P_cb - P + 0.15);
                P = max(P, P_cb);
                h = mix(h, hs, cb_dom);
                anvil_band = a_share * cb_dom;
                anvil_plume_t = p_t;
                cb_tower_w = t_w * cb_dom;
            }
        }
    }

    if (P <= 0.004) {
        if (detail_mode >= 2 || detail_mode == -1) {
            // Negative local_h signals a sub-base fractus wisp so troposphere.glsl inherits
            // lighting directly from the overhead main cloud base at all distances (fine & coarse).
            out_local_h = -0.18;
            return hzd_fractus_density(world_xz, n, h_m, ray_dist, layer_span, hzd_shape, size);
        }
        return 0.0;
    }
    if (detail_mode == -1) {
        out_local_h = clamp(h, 0.0, 1.0);
        return P;
    }
    out_local_h = clamp(h, 0.0, 1.0);

    // =========================================================================
    // Preserved b22b8fe Nubis^3 surface, edges & UCLA-LES adiabatic LWC curve
    // + P2.5d directional/upward-facing Edge Character
    // =========================================================================
    float base_type = clouds_params.optics.y;
    float stratus = clouds_params.low_shape.z;

    // Base detail type T: wispy undersides/stratiform -> billowy cauliflower cumulus domes
    float type_billow = mix(0.45, 1.0, smoothstep(0.22, 0.58, n.top_type));
    float T = base_type * type_billow * smoothstep(0.04, 0.30, h)
            * mix(0.45, 1.0, smoothstep(0.05, 0.42, P));
    // Boiling cauliflower turrets on Cb tower flanks; wispy fibrous ice in downwind anvil shelf
    T = mix(T, 0.94, cb_tower_w * smoothstep(0.10, 0.35, h));
    T = mix(T, 0.06, anvil_band);

    float d = P;
    if (detail_mode >= 1) {
        // P2.5d Edge Character (close foreground rays < 6 km; distant clouds use smooth height crispness)
        float crisp = smoothstep(0.22, 0.70, h);
        if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 6000.0 && anvil_band < 0.25 && cb_tower_w < 0.25) {
            vec4 dummy_A;
            float dummy_h;
            float d_up = hzd_coarse_eval(
                world_xz, h_m + 80.0, bottom_m, top_m, cov_eff, n, table_cu, size, false, true, dummy_A, dummy_h
            );
            float up_face = clamp(0.5 + (P - d_up) / 0.16, 0.0, 1.0);
            vec2 probe = clouds_wind_dir * 1100.0;
            float d_cov = sample_cloud_weather_world(world_xz - probe).x
                        - sample_cloud_weather_world(world_xz + probe).x;
            float lead = clamp(0.5 + d_cov / 0.28, 0.0, 1.0);
            crisp = clamp(up_face * (0.45 + 1.10 * lead), 0.0, 1.0);
        }

        // Gently steer T & erosion strength by P2.5d crispness while keeping b22b8fe texture intact
        T = mix(T * 0.45, mix(T, 1.0, 0.35 * type_billow), crisp);
        T = mix(T, 0.94, cb_tower_w * smoothstep(0.10, 0.35, h));
        T = mix(T, 0.06, anvil_band);
        // Never suppress erosion on the anvil rim: let Curly-Alligator fray the ice shelf organically!
        float edge_e_mul = mix(1.18, 0.88, crisp);
        edge_e_mul = mix(edge_e_mul, mix(1.26, 0.95, P), anvil_band);

        // Exact b22b8fe Nubis^3 fine surface up-rez (colortex6, ~460 m tile, rotated 37 deg)
        vec2 adv_xz = world_xz - clouds_wind * world_age - clouds_wind_dir * (h * 450.0);
        // Stretch fine wispy ice streaks along wind inside the glaciated anvil canopy
        if (anvil_band > 0.01) {
            vec2 wd = clouds_wind_dir;
            adv_xz -= wd * (dot(adv_xz, wd) * (0.50 * anvil_band));
        }
        float boil_y = world_age * (0.08 * CLOUDS_VOLUMETRIC_WIND_SPEED);
        const mat2 rot37 = mat2(0.80, -0.60, 0.60, 0.80);
        vec2 rot_xz = rot37 * adv_xz;
        vec3 uvw2 = vec3(rot_xz, h_m - boil_y) * (0.00215 / size) + vec3(0.37, 0.71, 0.19);
        vec4 n2 = textureLod(SAMPLER_CLOUD_SHAPE, uvw2, 0.0);

        float hf_fade = smoothstep(5000.0, 18000.0, ray_dist);
        float n2_g = mix(n2.g, n2.r, hf_fade);
        float n2_a = mix(n2.a, n2.b, hf_fade);

        float wispy2 = mix(n2.r, n2_g, P);
        float billow2 = mix(n2.b * 0.36, n2_a * 0.36, sqrt(sqrt(P)));
        float e2 = mix(wispy2, billow2, T);

        // Near-camera HHF fold (VoxelCloudSampler.cg lines 71-76)
        if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 220.0) {
            float tg = abs(abs(n2.g * 2.0 - 1.0) * 2.0 - 1.0);
            float ta = abs(abs(n2.a * 2.0 - 1.0) * 2.0 - 1.0);
            float tg2 = tg * tg;
            float hhf = clamp(mix(1.0 - tg2 * tg2, ta * ta, T), 0.0, 1.0);
            float hb = mix(0.86, 1.0, clamp((ray_dist - 60.0) / 160.0, 0.0, 1.0));
            e2 = mix(hhf, e2, hb);
        }

        float edge_weight = (1.0 - 0.35 * P) * clouds_params.optics.w * edge_e_mul * mix(1.0, 0.72, stratus);
        d = nubis_value_erosion(P, clamp(e2 * edge_weight, 0.0, 0.92));
        if (d <= 0.0) return 0.0;
    } else {
        // Matched mean attenuation of Nubis^3 up-rez so cloud_scatter.csh matches view optical depth
        float mean_e2 = mix(0.130, 0.142, T) * (1.0 - 0.35 * P) * clouds_params.optics.w
            * mix(1.0, 1.10, anvil_band) * mix(1.0, 0.72, stratus);
        d = nubis_value_erosion(P, clamp(mean_e2, 0.0, 0.90));
        if (d <= 0.0) return 0.0;
    }

    // Physical UCLA-LES adiabatic LWC curve (unchanged from v3 b22b8fe);
    // airy glaciated ice shelf tapers optical density smoothly toward the wispy downwind rim.
    float anvil_lwc = mix(1.0, mix(0.52, 0.22, anvil_plume_t), anvil_band);
    float adiabatic = mix(0.24, 0.95, smoothstep(0.0, 0.72, h)) * anvil_lwc;
    float lwc = d * (0.38 + 0.62 * d) * adiabatic;

    if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 60.0) {
        lwc *= mix(0.25, 1.0, clamp((ray_dist - 10.0) / 50.0, 0.0, 1.0));
    }
    return lwc;
}

float n3_density_world_ex(vec2 world_xz, CloudNdf n, float h_m, float ray_dist, int detail_mode, bool allow_cb, out float out_local_h) {
    return n3_density_world_cb(world_xz, n, h_m, ray_dist, detail_mode, vec4(0.0, 0.0, 0.0, allow_cb ? -1.0 : 0.0), out_local_h);
}

float n3_density_world_h(vec2 world_xz, float h_m, float ray_dist, bool with_detail, out float out_local_h) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf(world_xz, hzd_shape);
    return n3_density_world_ex(world_xz, n, h_m, ray_dist, with_detail ? 2 : 0, true, out_local_h);
}

float n3_density_world(vec2 world_xz, float h_m, float ray_dist, bool with_detail) {
    float dummy_h;
    return n3_density_world_h(world_xz, h_m, ray_dist, with_detail, dummy_h);
}

// Fast 2-height column pair for cloud_scatter.csh box filter (shares ONE sample_cloud_ndf!)
float sample_cloud_density_profile_pair(vec2 world_xz, float h0, float h1) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf(world_xz, hzd_shape);
    float anvil = clouds_params.convection.y;
    bool allow_cb = (anvil > 0.02) && (clouds_storm_cell(world_xz, anvil, max(CLOUDS_VOLUMETRIC_SIZE, 0.25)).w > 0.005);
    if (n.coverage <= 0.085 && !allow_cb) return 0.0;
    float d_h;
    return n3_density_world_ex(world_xz, n, h0, 2000.0, 0, allow_cb, d_h)
         + n3_density_world_ex(world_xz, n, h1, 2000.0, 0, allow_cb, d_h);
}

// Fast conservative 1-fetch 3D empty check (tests footprint + conservative LUT upper ceiling).
// Uses hoisted cb_cache (w == 0 skips Cb, w > 0.005 uses 2 dot products, w < 0 evaluates full cell).
bool cloud_column_is_empty_cb(vec3 pos, vec4 cb_cache) {
    float h = troposphere_height(pos);
    float active_depth = troposphere_scatter_depth();
    if (h <= 0.0 || h >= active_depth) return true;
    float spatial_mix = clamp01(clouds_params.convection.z);
    // Completely clear / upper-layers-only days have strictly 0 lower volumetric clouds
    if (clouds_params.low_shape.y <= 0.001 && spatial_mix <= 0.001 && clouds_params.convection.y <= 0.02) return true;
    float layer_span = troposphere_layer_span();
    if (cb_cache.w != 0.0 && clouds_params.convection.y > 0.02) {
        vec2 wxz = troposphere_world_xz(pos);
        if (h < layer_span + 60.0) {
            if (sample_cloud_weather_world(wxz).x > 0.085) return false;
            if (h < 0.32 * layer_span
                && sample_cloud_weather_world(wxz - clouds_wind_dir * 700.0).x > 0.085) {
                return false;
            }
        }
        float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
        vec4 cb = (cb_cache.w > 0.005)
            ? clouds_storm_cell_from_cache(wxz, cb_cache, size)
            : clouds_storm_cell(wxz, clouds_params.convection.y, size);
        return cb.w <= 0.005;
    }

    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    float eff_max_h = mix(hzd_shape.x, max(hzd_shape.x, 1.0), spatial_mix);
    float max_h_bound = clamp(eff_max_h + 0.80 * hzd_shape.y, 0.05, 1.0);
    if (h >= max_h_bound * layer_span + 40.0) return true;

    vec2 world_xz = troposphere_world_xz(pos);
    vec2 w = sample_cloud_weather_world(world_xz);
    // Fractus can trail up to 700 m downwind in the lower 32% of the base layer
    if (h < 0.32 * layer_span) {
        if (w.x > 0.085) return false;
        vec2 wu = sample_cloud_weather_world(world_xz - clouds_wind_dir * 700.0);
        return wu.x <= 0.085;
    }
    if (w.x <= 0.085) return true;
    // Strictly conservative upper bound matching hzd_column_top * hzd_lut_hmax(u_top):
    float min_hfc = mix(hzd_shape.z, min(hzd_shape.z, 0.40), spatial_mix);
    float max_min_h = min(0.80 * hzd_shape.y, 0.25);
    float bot_max = max_min_h * layer_span;
    float col_top = hzd_column_top(bot_max, max_h_bound * layer_span, w.x, min_hfc);
    float max_tcu = mix(hzd_shape.w, max(hzd_shape.w, 0.72), spatial_mix);
    float u_top_max = hzd_table_type(w.y, max_tcu);
    float top_bound = bot_max + (col_top - bot_max) * hzd_lut_hmax(u_top_max);
    return h >= top_bound + 60.0;
}

bool cloud_column_is_empty_ex(vec3 pos, bool allow_cb) {
    return cloud_column_is_empty_cb(pos, vec4(0.0, 0.0, 0.0, allow_cb ? -1.0 : 0.0));
}

bool cloud_column_is_empty(vec3 pos) {
    return cloud_column_is_empty_cb(pos, vec4(0.0, 0.0, 0.0, -1.0));
}

vec4 cloud_cb_cache_nearby(vec3 pos, float extra_pad_m) {
    float anvil = clouds_params.convection.y;
    if (anvil <= 0.02) return vec4(0.0);
    return clouds_storm_cell_cache(
        troposphere_world_xz(pos), anvil, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), extra_pad_m
    );
}

bool cloud_has_cb_nearby(vec3 pos, float extra_pad_m) {
    return cloud_cb_cache_nearby(pos, extra_pad_m).w > 0.005;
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

// Smooth 2D macro mean density for distant low-sun shadow tail (5.2..20 km):
// eliminates multi-km 3D colortex7 point-sampling dark blotches at zero 3D texture / Perlin cost!
float sample_cloud_sun_macro_2d(vec3 pos) {
    float max_depth = troposphere_max_depth();
    float h_m = troposphere_height(pos);
    if (h_m <= 0.0 || h_m >= max_depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    return textureLod(les_water_tex, troposphere_water_coord(pos, h_m), 0.0).r;
#else
    vec2 world_xz = troposphere_world_xz(pos);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    vec2 w = sample_cloud_weather_world(world_xz);
    float anvil = clouds_params.convection.y;
    if (w.x <= 0.085 && anvil <= 0.02) return 0.0;
    float layer_span = troposphere_layer_span();
    float spatial_mix = clamp01(clouds_params.convection.z);
    float eff_max_h = mix(hzd_shape.x, max(hzd_shape.x, 0.84), spatial_mix);
    float eff_tcu = mix(hzd_shape.w, max(hzd_shape.w, 0.56), spatial_mix);
    float top_m = hzd_column_top(0.0, eff_max_h * layer_span, w.x, hzd_shape.z);
    if (anvil > 0.02) {
        top_m = mix(top_m, max_depth, smoothstep(0.55, 0.78, w.x) * anvil);
    }

    float lwc = 0.0;
    if (w.x > 0.085 && h_m < top_m && top_m >= 1.0) {
        float h = h_m / top_m;
        const float floor0 = 17.0 / 64.0;
        float u_top = hzd_table_type(w.y, eff_tcu);
        float u_bot = clamp(0.45 - 0.60 * (w.y - 0.5), 0.0, 1.0);
        float v = floor0 + clamp(h, 0.0, 1.0) * (1.0 - floor0);
        float top_v = hzd_lut_r_1tap(u_top, v);
        float bot_v = (top_v > 0.001) ? hzd_lut_g_1tap(u_bot, v) : 0.0;
        if (bot_v > 0.001) {
            float pk = max(hzd_lut_b_1tap(u_top, u_bot), 0.05);
            float g = hzd_finish_gradient(clamp(top_v * bot_v / pk, 0.0, 1.0), h);
            float P = hzd_remap01(0.56 * g, 1.0 - w.x, 1.0) * mix(0.35, 1.0, clamp(h / 0.18, 0.0, 1.0));
            if (P > 0.004) {
                float d = nubis_value_erosion(P, clamp(0.135 * (1.0 - 0.35 * P) * clouds_params.optics.w, 0.0, 0.90));
                float adiabatic = mix(0.24, 0.95, smoothstep(0.0, 0.72, h));
                lwc = d * (0.38 + 0.62 * d) * adiabatic;
            }
        }
    }
    return lwc;
#endif
}

// Precompute mesoscale ~24 km vertical shape tuple ONCE per cloud_sun_depth call (0..5.2 km ray).
vec3 sample_cloud_zone_hft(vec3 pos) {
#ifdef CLOUDS_PHASE1_LES
    return vec3(1.0, 0.4, 0.5);
#else
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    vec3 base_hft = vec3(hzd_shape.x, hzd_shape.z, hzd_shape.w);
    float spatial_mix = clamp01(clouds_params.convection.z);
    if (spatial_mix <= 0.005) return base_hft;
    vec2 adv_m = troposphere_world_xz(pos) - 0.5 * clouds_wind * world_age;
    return sample_cloud_spatial_shape(adv_m, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), base_hft, spatial_mix);
#endif
}

// Sun-shadow tap density: uses crisp Nubis^3 erosion on near-surface tap i==0 (detail_mode = 1,
// skipping expensive 8-tap tricubic, P2.5d d_up, and fractus) and optically matched
// macro density (detail_mode = 0) on deeper taps, reusing hoisted 24 km zone_hft and Cb cache.
float sample_cloud_sun_density_cached(vec3 pos, float tap_dist, vec3 zone_hft, vec4 cb_cache) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    return textureLod(les_water_tex, troposphere_water_coord(pos, h), 0.0).r;
#else
    vec2 world_xz = troposphere_world_xz(pos);
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    float d_h;
    int mode = (tap_dist > 0.0) ? 1 : 0;
    return n3_density_world_cb(world_xz, n, h, tap_dist > 0.0 ? tap_dist : 2000.0, mode, cb_cache, d_h);
#endif
}

float sample_cloud_sun_density_zoned(vec3 pos, float tap_dist, vec3 zone_hft, bool allow_cb) {
    return sample_cloud_sun_density_cached(pos, tap_dist, zone_hft, vec4(0.0, 0.0, 0.0, allow_cb ? -1.0 : 0.0));
}

float sample_cloud_sun_density(vec3 pos, float tap_dist) {
    return sample_cloud_sun_density_zoned(pos, tap_dist, sample_cloud_zone_hft(pos), true);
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
    bool detail = ray_dist > 0.0 && ray_dist < 28000.0;
    return n3_density_world(world_xz, h, detail ? ray_dist : 2000.0, detail);
#endif
#endif
}

float cloud_view_density_mode_cached(vec3 pos, float t, float cam_dist, int view_mode, vec3 zone_hft, vec4 cb_cache, out float local_h) {
    local_h = 0.5;
    const float limit = CLOUDS_VOLUMETRIC_DISTANCE;
    float fade = 1.0 - smoothstep(0.58 * limit, limit, t);
    if (fade <= 0.0) return 0.0;
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    local_h = clamp(h / max(depth, 1.0), 0.0, 1.0);
    return textureLod(les_water_tex, troposphere_water_coord(pos, h), 0.0).r * fade;
#else
    vec2 world_xz = troposphere_world_xz(pos);
#if defined PROGRAM_DEFERRED0
    return n3_density_world_h(world_xz, h, 4000.0, false, local_h) * fade;
#elif defined PROGRAM_PREPARE1
    return n3_density_world_h(world_xz, h, 3000.0, false, local_h) * fade;
#else
    vec2 w = sample_cloud_weather_world(world_xz);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    bool in_range = cam_dist > 0.0 && cam_dist < 28000.0;
    // view_mode: -1 = coarse empty probe, 1 = deep-interior trilinear + Nubis^3, 2 = full foreground surface
    int mode = (view_mode < 0) ? -1 : (in_range ? view_mode : 0);
    return n3_density_world_cb(world_xz, n, h, in_range ? cam_dist : 2000.0, mode, cb_cache, local_h) * fade;
#endif
#endif
}

float cloud_view_density_mode_ex(vec3 pos, float t, float cam_dist, int view_mode, bool allow_cb, out float local_h) {
    return cloud_view_density_mode_cached(
        pos, t, cam_dist, view_mode, sample_cloud_zone_hft(pos),
        vec4(0.0, 0.0, 0.0, allow_cb ? -1.0 : 0.0), local_h
    );
}

float cloud_view_density_mode(vec3 pos, float t, float cam_dist, int view_mode, out float local_h) {
    return cloud_view_density_mode_ex(pos, t, cam_dist, view_mode, true, local_h);
}

float cloud_view_density_h(vec3 pos, float t, float cam_dist, out float local_h) {
    return cloud_view_density_mode(pos, t, cam_dist, 2, local_h);
}

float cloud_view_density(vec3 pos, float t, float cam_dist) {
    float dummy_h;
    return cloud_view_density_h(pos, t, cam_dist, dummy_h);
}

vec2 troposphere_view_interval(vec3 eye, vec3 dir) {
    float base_r = troposphere_bottom();
    float r = length(eye);
    if (r < base_r && intersect_sphere(eye, dir, min(r - 10.0, cloud_planet_radius)).y >= 0.0) {
        return vec2(0.0);
    }
    return intersect_spherical_shell(eye, dir, base_r, base_r + troposphere_scatter_depth());
}

#endif // INCLUDE_SKY_CLOUDS_DENSITY
