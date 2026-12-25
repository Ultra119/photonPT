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

CloudNdf sample_cloud_ndf(vec2 world_xz, vec4 hzd_shape) {
    vec2 w = sample_cloud_weather_world(world_xz);
    CloudNdf n;
    n.coverage = w.x;
    n.top_type = w.y;
    // Fast 100%-lossless early-out on clear columns:
    // colortex7 max(base) = 0.8991 -> remap(base * grad, 1 - cov, 1) == 0 strictly for cov <= 0.085!
    if (w.x <= 0.085 && clouds_params.convection.y <= 0.02) {
        n.bottom_type = 0.45;
        n.min_h = 0.0;
        n.max_h = hzd_shape.x;
        n.h_from_cov = hzd_shape.z;
        n.table_cu = hzd_shape.w;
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

    // Mesoscale ~24 km spatial vertical shape matches the 2D zone in coverage_map.glsl
    vec3 zone_hft = sample_cloud_spatial_shape(
        adv_m, size, vec3(hzd_shape.x, hzd_shape.z, hzd_shape.w), clamp01(clouds_params.convection.z)
    );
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

// Apply STORM_PRESET anvilFlatten + smooth top_taper to raw LUT profile value.
float hzd_finish_gradient(float g, float h, float storm_w) {
    if (storm_w > 0.001 && g > 0.0) {
        float fl_exp = max(mix(1.0, 1.0 - storm_w, hzd_remap01(h, 0.65, 0.95)), 0.05);
        g = pow(g, fl_exp);
    }
    float top_taper = smoothstep(1.0, 0.92, clamp(h, 0.0, 1.0));
    return clamp(g * top_taper, 0.0, 1.0);
}

float hzd_height_gradient(float top_type, float bottom_type, float table_cu, float h, float hr, float storm_w) {
    float u_top = hzd_table_type(top_type, table_cu);
    float g = hzd_lut_profile_raw(u_top, bottom_type, h, hr);
    if (storm_w > 0.001) {
        float gs = hzd_lut_profile_raw(1.0, bottom_type, h, hr);
        g = mix(g, gs, storm_w);
    }
    return hzd_finish_gradient(g, h, storm_w);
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

// Cheap 3-tap upwind storm footprint for downwind-sheared Cb anvil plate (STORM_PRESET).
// Reuses already-computed `s0 = clouds_storm_mask(world_xz)` and runs ONLY in the upper anvil band.
float hzd_storm_anvil_footprint(vec2 world_xz, float s0, float k, float size) {
    vec2 wd = clouds_wind_dir;
    float shear = 3600.0 * size * k;
    float s1 = clouds_storm_mask(world_xz - wd * (0.35 * shear));
    float s2 = clouds_storm_mask(world_xz - wd * (0.72 * shear));
    float s3 = clouds_storm_mask(world_xz - wd * (1.10 * shear));
    return clamp(max(max(s0, 0.95 * s1), max(0.88 * s2, 0.72 * s3)), 0.0, 1.0);
}

// Core coarse HZD dimensional profile at (world_xz, h_m) using pre-fetched NDF & bounds.
// Deduplicates LUT top_v & pk fetches between early-out and final gradient (2x fewer texelFetch).
float hzd_coarse_eval(
    vec2 world_xz,
    float h_m,
    float bottom_m,
    float top_m,
    float cov,
    CloudNdf n,
    float table_cu,
    float storm_w,
    float size,
    bool use_cubic,
    out vec4 out_A,
    out float out_h
) {
    out_A = vec4(0.5, 0.7, 0.7, 0.7);
    out_h = 0.0;
    if (h_m <= bottom_m || h_m >= top_m || top_m - bottom_m < 1.0) return 0.0;

    float h = (h_m - bottom_m) / (top_m - bottom_m);
    out_h = h;

    // Clamped N17 anvil inflation inside storm columns (shaper.wgsl.ts hzdAnvil)
    float cov_eff = cov;
    if (storm_w > 0.01 && h > 0.68) {
        float lo = mix(1.0, 0.50, storm_w);
        float ae = clamp(mix(1.0, lo, hzd_remap01(h, 0.70, 0.80)), lo, 1.0);
        cov_eff = clamp(pow(max(cov, 1e-4), ae), 0.0, 1.0);
    }

    // H7 baseLump early-out: fetch top_v and pk ONCE, reuse for final gradient (100% bit-exact)
    const float floor0 = 17.0 / 64.0;
    float base_lump = 0.075 * (1.0 - 0.55 * clouds_params.low_shape.z);
    float lump_max = 2.0 * base_lump;
    float u_top = hzd_table_type(n.top_type, table_cu);
    float u_bot = clamp(n.bottom_type, 0.0, 1.0);
    float v_top = floor0 + clamp(h, 0.0, 1.0) * (1.0 - floor0);
    float top_v = hzd_lut_r(u_top, v_top);
    float top_vs = (storm_w > 0.001) ? hzd_lut_r(1.0, v_top) : 0.0;
    if (top_v <= 0.001 && top_vs <= 0.001) return 0.0;

    float v_bot_max = floor0 + clamp(h + lump_max, 0.0, 1.0) * (1.0 - floor0);
    float bot_max = hzd_lut_g(u_bot, v_bot_max);
    if (bot_max <= 0.001) return 0.0;

    float inv_pk = (top_v > 0.001) ? (top_v / max(hzd_lut_b(u_top, u_bot), 0.05)) : 0.0;
    float inv_pks = (storm_w > 0.001 && top_vs > 0.001) ? (top_vs / max(hzd_lut_b(1.0, u_bot), 0.05)) : 0.0;
    float g_max = clamp(inv_pk * bot_max, 0.0, 1.0);
    if (storm_w > 0.001) {
        g_max = mix(g_max, clamp(inv_pks * bot_max, 0.0, 1.0), storm_w);
    }
    if (hzd_finish_gradient(g_max, h, storm_w) <= 0.002) {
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

    // H7 baseLump: only fetch bot_v at actual lump height (reuses inv_pk / inv_pks!)
    float lump = clamp(base_lump * ((A.g - 0.695) / 0.105), 0.0, lump_max);
    float v_bot = floor0 + clamp(h + lump, 0.0, 1.0) * (1.0 - floor0);
    float bot_v = hzd_lut_g(u_bot, v_bot);
    float g_raw = clamp(inv_pk * bot_v, 0.0, 1.0);
    if (storm_w > 0.001) {
        g_raw = mix(g_raw, clamp(inv_pks * bot_v, 0.0, 1.0), storm_w);
    }
    float gradient = hzd_finish_gradient(g_raw, h, storm_w);
    if (gradient <= 0.002) return 0.0;

    // 3. GP7 p.106 base shape: Perlin-Worley R dilated by 3-octave Worley fBm G/B/A
    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);
    // Smooth glaciated interior inside storm anvil plate (shaper.wgsl.ts)
    if (storm_w > 0.01 && h > 0.70) {
        base = mix(base, 0.75, 0.60 * storm_w * smoothstep(0.70, 0.78, h));
    }

    // 4. HFW p.17 / Takram coverage inflation: remap(base * gradient, 1 - cov, 1)
    float d = hzd_remap01(base * gradient, 1.0 - cov_eff, 1.0);
    if (d <= 0.0) return 0.0;

    // 5. Soft base fade before surface erosion (HZD s35-36)
    float fade_k = mix(0.35, 1.0, clamp(h / 0.18, 0.0, 1.0));
    d = clamp(d * fade_k, 0.0, 1.0);

    // STORM_PRESET hag eq 18 (anvilDensityFix = 0.5): keeps anvil plate airy instead of solid slab
    if (storm_w > 0.01) {
        float dfix = mix(1.0, mix(1.0, 0.20, hzd_remap01(sqrt(h), 0.40, 0.95)), 0.50 * storm_w);
        d *= dfix;
    }
    return clamp(d, 0.0, 1.0);
}

// F1 Fractus helper: probes whether a cloud belly sits overhead at world_xz
// Early-outs on vertical band [f_top - frac_drop, f_top + 40] BEFORE LUT or 3D texture fetches!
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

    float g = hzd_height_gradient(n.top_type, n.bottom_type, n.table_cu, hb, hb, 0.0);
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

// F1 multi-tap Fractus / Scud: ragged wisps clinging to cloud bellies & trailing downwind.
// Reuses already-computed CloudNdf n0 for k=0 and early-outs on clear/out-of-band probes.
float hzd_fractus_density(vec2 world_xz, CloudNdf n0, float h_m, float ray_dist, float layer_span, vec4 hzd_shape, float size) {
    if (ray_dist <= 0.0 || ray_dist > 12000.0 || h_m > 0.32 * layer_span) return 0.0;
    // Subtle airy wisps in fair weather, attached ragged scud under rain/storm bases
    float frac_strength = mix(0.10, 0.24, clamp(clouds_params.low_shape.z + 0.6 * rainStrength, 0.0, 1.0));
    float dist_fade = 1.0 - smoothstep(7500.0, 12000.0, ray_dist);
    if (frac_strength * dist_fade <= 0.01) return 0.0;

    const float frac_drop = 140.0;
    const float frac_trail = 700.0;
    vec2 wd = clouds_wind_dir;

    // Fast weather pre-check on trailing probes before computing Perlin jitter or full NDF
    vec2 p1 = world_xz - wd * (0.5 * frac_trail);
    vec2 p2 = world_xz - wd * frac_trail;
    bool has1 = sample_cloud_weather_world(p1).x > 0.085;
    bool has2 = sample_cloud_weather_world(p2).x > 0.085;
    if (!has1 && !has2) return 0.0;

    float jit = 0.70 * frac_drop * (textureLod(noisetex, world_xz / (28800.0 * size) + vec2(0.13, 0.37), 0.0).r - 0.5);

    float F = 0.0;
    if (has1) {
        CloudNdf n1 = sample_cloud_ndf(p1, hzd_shape);
        F = max(F, hzd_belly_probe_band(p1, n1, h_m, -0.15 * frac_drop + jit, frac_drop, layer_span, size) * 0.75);
    }
    if (has2) {
        CloudNdf n2 = sample_cloud_ndf(p2, hzd_shape);
        F = max(F, hzd_belly_probe_band(p2, n2, h_m, -0.30 * frac_drop + jit, frac_drop, layer_span, size) * 0.50);
    }
    if (F <= 0.01) return 0.0;

    if (n0.coverage > 0.02) {
        float over = hzd_belly_probe_band(world_xz, n0, h_m, jit, frac_drop, layer_span, size);
        F *= 1.0 - 0.82 * over;
        if (F <= 0.01) return 0.0;
    }

    // Stretch Curly-Alligator wisps 1.6:1 along the wind
    vec2 adv = world_xz - clouds_wind * world_age;
    vec2 stretched = adv - wd * dot(adv, wd) * (1.0 - 1.0 / 1.6);
    vec3 uvw = vec3(stretched, h_m) / (950.0 * size);
    vec2 ca = textureLod(SAMPLER_CLOUD_SHAPE, uvw, 0.0).rg;
    float wisp = clamp(1.0 - (0.65 * ca.r + 0.35 * ca.g) * 2.2, 0.0, 1.0);
    float d = hzd_remap01(wisp, 1.0 - 0.72 * F, 1.0) * frac_strength * dist_fade;
    if (d <= 0.0) return 0.0;
    return d * (0.38 + 0.62 * d) * 0.24;
}

// Main tropospheric density: Guerrilla HZD/NDF 3D base + preserved b22b8fe Nubis^3/LES surface.
//   detail_mode = 0 -> HZD trilinear base + matched mean N3 (cloud_scatter.csh & deep sun taps)
//   detail_mode = 1 -> HZD trilinear base + crisp Nubis^3 erosion (near-surface sun tap i==0; no tricubic/P2.5d/fractus)
//   detail_mode = 2 -> HZD tricubic base + full Nubis^3 + P2.5d Edge Character + F1 Fractus (primary view)
//   out_local_h     -> actual local cloud-column height fraction [0..1] (negative for fractus)
float n3_density_world_ex(vec2 world_xz, CloudNdf n, float h_m, float ray_dist, int detail_mode, out float out_local_h) {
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

    // STORM_PRESET: storm columns rise to max_depth with cheap 3-tap downwind anvil plate
    // while surrounding non-storm clouds keep their normal base_top_m heights.
    float anvil = clouds_params.convection.y;
    float storm_w = 0.0;
    if (anvil > 0.02) {
        float hs = clamp((h_m - bottom_m) / max(max_depth - bottom_m, 1.0), 0.0, 1.0);
        float core = clouds_storm_mask(world_xz);
        float fp = 0.0;
        if (hs > 0.62) {
            fp = hzd_storm_anvil_footprint(world_xz, core, smoothstep(0.62, 0.86, hs), size);
        }
        if (core > 0.01 || fp > 0.01) {
            float thr = mix(0.06, 0.44, smoothstep(0.0, 0.70, hs));
            float c_core = smoothstep(thr, thr + 0.55, core);
            // Thin overhanging lens rim for downwind anvil plate
            float hb = mix(0.84, 0.72, smoothstep(0.04, 0.50, fp));
            float a_plate = smoothstep(hb, hb + 0.08, hs);
            float m_storm = mix(c_core, max(c_core, smoothstep(0.04, 0.90, fp)), a_plate);
            float storm_cov = 0.78 * m_storm;
            storm_w = anvil * smoothstep(0.0, 0.20, storm_cov);
            cov_eff = mix(cov_eff, max(cov_eff, storm_cov), storm_w);
            top_m = mix(top_m, max_depth, storm_w);
        }
    }

    float P = 0.0;
    float h = 0.0;
    vec4 A = vec4(0.5);
    float table_cu = n.table_cu;

    if (cov_eff > 0.085 && h_m < top_m) {
        bool use_cubic = (detail_mode == 2) && ray_dist > 0.0 && ray_dist < 24000.0;
        P = hzd_coarse_eval(world_xz, h_m, bottom_m, top_m, cov_eff, n, table_cu, storm_w, size, use_cubic, A, h);
    }

    if (P <= 0.004) {
        if (detail_mode == 2) {
            // Negative local_h signals a sub-base fractus wisp so troposphere.glsl inherits
            // lighting directly from the overhead main cloud base at all distances (fine & coarse).
            out_local_h = -0.18;
            return hzd_fractus_density(world_xz, n, h_m, ray_dist, layer_span, hzd_shape, size);
        }
        return 0.0;
    }
    out_local_h = clamp(h, 0.0, 1.0);

    // =========================================================================
    // Preserved b22b8fe Nubis^3 surface, edges & UCLA-LES adiabatic LWC curve
    // + P2.5d directional/upward-facing Edge Character
    // =========================================================================
    float base_type = clouds_params.optics.y;
    float stratus = clouds_params.low_shape.z;
    float anvil_band = (storm_w > 0.01) ? smoothstep(0.58, 0.80, h) * storm_w : 0.0;

    // Base detail type T: wispy undersides/stratiform -> billowy cauliflower cumulus domes
    float type_billow = mix(0.45, 1.0, smoothstep(0.22, 0.58, n.top_type));
    float T = base_type * type_billow * smoothstep(0.04, 0.30, h)
            * mix(0.45, 1.0, smoothstep(0.05, 0.42, P));
    // Glaciated fibrous anvil upper 40% (F1 S7)
    T = mix(T, 0.12, anvil_band);

    float d = P;
    if (detail_mode >= 1) {
        // P2.5d Edge Character (primary rays only; sun-shadow tap i==0 uses smooth height crispness)
        float crisp = smoothstep(0.22, 0.70, h);
        if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 24000.0) {
            vec4 dummy_A;
            float dummy_h;
            float d_up = hzd_coarse_eval(
                world_xz, h_m + 80.0, bottom_m, top_m, cov_eff, n, table_cu, storm_w, size, false, dummy_A, dummy_h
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
        T = mix(T, 0.12, anvil_band);
        float edge_e_mul = mix(1.18, 0.88, crisp) * (1.0 - 0.45 * anvil_band);

        // Exact b22b8fe Nubis^3 fine surface up-rez (colortex6, ~460 m tile, rotated 37 deg)
        vec2 adv_xz = world_xz - clouds_wind * world_age - clouds_wind_dir * (h * 450.0);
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
            * (1.0 - 0.45 * anvil_band) * mix(1.0, 0.72, stratus);
        d = nubis_value_erosion(P, clamp(mean_e2, 0.0, 0.90));
        if (d <= 0.0) return 0.0;
    }

    // Physical UCLA-LES adiabatic LWC curve (unchanged from v3 b22b8fe)
    float adiabatic = mix(0.24, 0.95, smoothstep(0.0, 0.72, h)) * mix(1.0, 0.60, anvil_band);
    float lwc = d * (0.38 + 0.62 * d) * adiabatic;

    if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 60.0) {
        lwc *= mix(0.25, 1.0, clamp((ray_dist - 10.0) / 50.0, 0.0, 1.0));
    }
    return lwc;
}

float n3_density_world_h(vec2 world_xz, float h_m, float ray_dist, bool with_detail, out float out_local_h) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf(world_xz, hzd_shape);
    return n3_density_world_ex(world_xz, n, h_m, ray_dist, with_detail ? 2 : 0, out_local_h);
}

float n3_density_world(vec2 world_xz, float h_m, float ray_dist, bool with_detail) {
    float dummy_h;
    return n3_density_world_h(world_xz, h_m, ray_dist, with_detail, dummy_h);
}

// Fast 2-height column pair for cloud_scatter.csh box filter (shares ONE sample_cloud_ndf!)
float sample_cloud_density_profile_pair(vec2 world_xz, float h0, float h1) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf(world_xz, hzd_shape);
    if (n.coverage <= 0.085 && clouds_params.convection.y <= 0.02) return 0.0;
    float d_h;
    return n3_density_world_ex(world_xz, n, h0, 2000.0, 0, d_h)
         + n3_density_world_ex(world_xz, n, h1, 2000.0, 0, d_h);
}

// Fast conservative 1-fetch 3D empty check (tests footprint + conservative LUT upper ceiling)
bool cloud_column_is_empty(vec3 pos) {
    float h = troposphere_height(pos);
    float active_depth = troposphere_scatter_depth();
    if (h <= 0.0 || h >= active_depth) return true;
    float spatial_mix = clamp01(clouds_params.convection.z);
    // Completely clear / upper-layers-only days have strictly 0 lower volumetric clouds
    if (clouds_params.low_shape.y <= 0.001 && spatial_mix <= 0.001 && clouds_params.convection.y <= 0.02) return true;
    // Storm downwind anvil plates only overhang in the upper band (hs > 0.62);
    // below 55% of max_depth, clear columns with no upwind fractus can still skip safely!
    if (clouds_params.convection.y > 0.02) {
        if (h >= 0.55 * active_depth) return false;
        vec2 wxz = troposphere_world_xz(pos);
        if (sample_cloud_weather_world(wxz).x > 0.085) return false;
        if (h < 0.32 * troposphere_layer_span()
            && sample_cloud_weather_world(wxz - clouds_wind_dir * 700.0).x > 0.085) {
            return false;
        }
        return true;
    }

    float layer_span = troposphere_layer_span();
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

// Sun-shadow tap density: uses crisp Nubis^3 erosion on near-surface tap i==0 (detail_mode = 1,
// skipping expensive 8-tap tricubic, P2.5d d_up, and 3-tap fractus) and optically matched
// macro density (detail_mode = 0) on deeper taps.
float sample_cloud_sun_density(vec3 pos, float tap_dist) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    return textureLod(les_water_tex, troposphere_water_coord(pos, h), 0.0).r;
#else
    vec2 world_xz = troposphere_world_xz(pos);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf(world_xz, hzd_shape);
    if (n.coverage <= 0.085 && clouds_params.convection.y <= 0.02) return 0.0;
    float d_h;
    int mode = (tap_dist > 0.0) ? 1 : 0;
    return n3_density_world_ex(world_xz, n, h, tap_dist > 0.0 ? tap_dist : 2000.0, mode, d_h);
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
    bool detail = ray_dist > 0.0 && ray_dist < 28000.0;
    return n3_density_world(world_xz, h, detail ? ray_dist : 2000.0, detail);
#endif
#endif
}

float cloud_view_density_h(vec3 pos, float t, float cam_dist, out float local_h) {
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
    bool detail = cam_dist > 0.0 && cam_dist < 28000.0;
    return n3_density_world_h(world_xz, h, detail ? cam_dist : 2000.0, detail, local_h) * fade;
#endif
#endif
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
