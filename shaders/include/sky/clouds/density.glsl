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

float troposphere_bottom() {
    return clouds_params.geometry.x;
}

float troposphere_layer_span() {
    return clouds_params.geometry.y;
}

float troposphere_max_depth() {
    return clouds_params.geometry.w;
}

float troposphere_extinction() {
    return clouds_params.optics.x;
}

// Conservative active vertical ceiling (m) for the two-cascade light volume & horizon fallback.
// Fits all 24 fine / 16 coarse Z-slices tightly around active cloud heights (2-6x sharper
// vertical base-to-top shading on cumulus/stratocumulus/overcast at zero extra GPU cost).
float troposphere_scatter_depth() {
    float max_depth = troposphere_max_depth();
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
    float asp_pad = 600.0 * clouds_unpack_morph_3d(clouds_params).x;
    return clamp(max_h_bound * lut_top * layer_span * 1.18 + asp_pad, 550.0, max_depth);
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
    vec2 warp_xz;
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
        n.warp_xz = vec2(0.0);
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
    // Free zero-fetch non-periodic macro domain warp (~10.6 km period, +-1.8 km) to break
    // 5.2 km colortex7 and 465 m colortex6 tiling across broad cloud decks & giant storm bellies.
    n.warp_xz = vec2(s.z - 0.535, s.x - 0.500) * (3600.0 * size);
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

// Hardware bilinear fetch on Iris 26.4+ Vulkan (cloud_profile_lut.dat.mcmeta has blur:true, clamp:true);
// explicit 4-tap fallback on Iris 1.8 OpenGL (which binds raw .dat with GL_NEAREST).
float hzd_lut_r(float u, float v) {
#ifdef HAS_HW_CUSTOM_LINEAR
    vec2 uv = (clamp(vec2(u, v), 0.0, 1.0) * 63.0 + 0.5) * (1.0 / 64.0);
    return textureLod(cloud_profile_lut, uv, 0.0).r;
#else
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
#endif
}

float hzd_lut_g(float u, float v) {
#ifdef HAS_HW_CUSTOM_LINEAR
    vec2 uv = (clamp(vec2(u, v), 0.0, 1.0) * 63.0 + 0.5) * (1.0 / 64.0);
    return textureLod(cloud_profile_lut, uv, 0.0).g;
#else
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
#endif
}

float hzd_lut_b(float u, float v) {
#ifdef HAS_HW_CUSTOM_LINEAR
    vec2 uv = (clamp(vec2(u, v), 0.0, 1.0) * 63.0 + 0.5) * (1.0 / 64.0);
    return textureLod(cloud_profile_lut, uv, 0.0).b;
#else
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
#endif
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

// Sweeping anisotropic wave-roll heightfield for Undulatus asperitas (0..1):
// Long turbulent wind-sheared wave troughs & crests (zero dimples, zero plastic SDF!).
float hzd_asperitas_wave(vec2 world_xz, float size) {
    vec2 adv = world_xz - 0.5 * clouds_wind * world_age;
    vec2 wd = clouds_wind_dir;
    vec2 sd = vec2(wd.y, -wd.x);
    vec2 u_dir = normalize(wd * 0.85 + sd * 0.52);
    vec2 u_perp = vec2(u_dir.y, -u_dir.x);
    float wa = dot(adv, u_dir);
    float wc = dot(adv, u_perp);

    vec2 warp = (textureLod(noisetex, adv / (56000.0 * size) + vec2(0.19, 0.53), 0.0).rg - 0.5) * 1.40;
    vec2 p1 = vec2(wa / (26000.0 * size), wc / (82000.0 * size)) + 0.16 * warp;
    vec2 p2 = vec2(wa / (14000.0 * size), wc / (42000.0 * size)) - 0.12 * warp.yx;
    float w1 = textureLod(noisetex, p1 + vec2(0.41, 0.13), 0.0).r;
    float w2 = textureLod(noisetex, p2 + vec2(0.73, 0.29), 0.0).g;
    return clamp(smoothstep(0.24, 0.78, 0.68 * w1 + 0.32 * w2), 0.0, 1.0);
}

// Continuous 3D Cumulonimbus incus + downwind glaciated anvil evaluator (zero discrete staircase
// taps, zero vertical wall snaps, zero 3D-noise erasure).
// Supports three distinct monumental archetypes gated on uniform morph flags (0.00 ms when off):
//   - Classic Cb incus (D1 / storm): boiling tower + flat fibrous downwind anvil shelf
//   - Massive whole Cb massif (cb_massive, D2 / 17_cb_anvil_2.jpg): single colossal ~60-deg whole
//     cloud body with billowing cumulus core merging continuously into a huge vapor-fringed dome
//   - Supercell mothership (supercell, D5 / 15_supercell_storm.jpg): rotating terraced mesocyclone
//     calibrated to span <=75% of the sky when viewed directly underneath its center!
// Shared analytic Cumulonimbus / Massive D2 / Supercell 3D envelope (zero 3D texture fetches).
// Used by both hzd_cb_incus_coarse (with wind warp & flank tear) and hzd_cb_macro_lwc (smooth
// zero-Worley macro shadow & distant multiple-scattering fallback).
float hzd_cb_envelope(
    float along,
    float across,
    float rad,
    float hs,
    float cb_maturity,
    float supercell,
    float cb_massive,
    vec3 wn,
    vec3 tear_n,
    bool with_tear,
    out float out_anvil_share,
    out float out_plume_t,
    out float out_tower_env,
    out float out_super_twist
) {
    out_anvil_share = 0.0;
    out_plume_t = 0.0;
    out_tower_env = 0.0;
    out_super_twist = 0.0;
    vec2 rel = vec2(along - 0.28 * rad * hs, across);

    // Smooth blend between D2 Massive Massif and Classic Cb / Supercell (zero 1-frame snap at 0.5!)
    float m_w = smoothstep(0.0, 1.0, cb_massive);
    float m_env = 0.0, m_share = 0.0, m_plume = 0.0, m_tower = 0.0;
    if (m_w > 0.005) {
        // 1. Asymmetric multi-turret boiling cumulus core
        float core_scale = mix(1.18, 0.74, smoothstep(0.08, 0.72, hs));
        core_scale = mix(core_scale, 0.42, smoothstep(0.72, 0.98, hs));
        vec2 c1_p = vec2(along + 0.25 * rad - 0.26 * rad * hs, across + 0.14 * rad);
        float d_c1 = length(c1_p) / (rad * core_scale);
        float r_c1 = 1.0 - smoothstep(0.20, 1.08, d_c1);
        float cap_c1 = mix(0.48, 0.96, smoothstep(0.0, 0.76, r_c1));
        float env_c1 = r_c1 * smoothstep(0.0, 0.10, hs)
            * smoothstep(cap_c1 + 0.07, cap_c1 - 0.15, hs);

        vec2 c2_p = vec2(along - 0.45 * rad - 0.22 * rad * hs, across - 0.52 * rad);
        float d_c2 = length(c2_p) / (rad * core_scale * 0.86);
        float r_c2 = 1.0 - smoothstep(0.22, 1.06, d_c2);
        float cap_c2 = mix(0.40, 0.80, smoothstep(0.0, 0.78, r_c2));
        float env_c2 = r_c2 * smoothstep(0.02, 0.14, hs)
            * smoothstep(cap_c2 + 0.07, cap_c2 - 0.15, hs);

        float core_env = max(env_c1, 0.92 * env_c2);

        // 2. Wide, flat tropopause stratiform outflow shelf with torn upper flanks
        float x_shift = along - 0.90 * rad;
        float x_sh = (x_shift >= 0.0) ? (x_shift / (2.65 * rad)) : (x_shift / (1.85 * rad));
        float wing_w = mix(1.55, 2.20, smoothstep(-0.35, 0.45, x_sh));
        float y_sh = across / (rad * wing_w);
        float r_sh = length(vec2(x_sh, y_sh))
            + (with_tear ? (0.26 * wn.z + 0.24 * (tear_n.x - 0.5)) : 0.0);
        m_plume = clamp(r_sh, 0.0, 1.0);

        float shelf_horiz = 1.0 - smoothstep(0.22, 1.05, r_sh);
        float shelf_env = 0.0;
        if (shelf_horiz > 0.002) {
            float wing_t = smoothstep(0.18, 0.85, r_sh);
            float z_bot = mix(0.32, 0.66, wing_t) + (with_tear ? 0.05 * (tear_n.y - 0.5) : 0.0);
            float z_top = mix(0.95, 0.88, wing_t) + (with_tear ? 0.03 * wn.z : 0.0);
            float shelf_v = smoothstep(z_bot, z_bot + 0.11, hs)
                * smoothstep(z_top + 0.03, z_top - 0.08, hs);

            float flank_break = 1.0;
            if (with_tear) {
                float side_zone = smoothstep(0.26, 0.78, r_sh) * smoothstep(0.44, 0.74, hs);
                float tear_field = 0.58 * tear_n.y + 0.42 * tear_n.z;
                flank_break = mix(1.0, smoothstep(0.26, 0.68, tear_field), 0.82 * side_zone);
            }
            shelf_env = shelf_horiz * shelf_v * flank_break;
        }

        m_env = max(core_env, shelf_env) * cb_maturity;
        float shelf_dom = clamp(shelf_env / max(core_env * 1.15 + shelf_env * 0.45, 1e-4), 0.0, 1.0);
        m_share = clamp(max(shelf_dom, smoothstep(0.45, 0.82, r_sh) * smoothstep(0.45, 0.72, hs)), 0.0, 1.0);
        m_tower = core_env;
    }

    float c_env = 0.0, c_share = 0.0, c_plume = 0.0, c_tower = 0.0;
    if (m_w < 0.995) {
        float r_t_scale = mix(1.42, 0.86, smoothstep(0.05, 0.64, hs));
        r_t_scale = mix(r_t_scale, 0.50, smoothstep(0.76, 0.98, hs));

        float vault_cut = 1.0;
        if (supercell > 0.01) {
            float r_rel = length(rel) / rad;
            float sc_scale = mix(0.84, 1.78, smoothstep(0.06, 0.54, hs));
            if (with_tear) {
                float theta = atan(rel.y, rel.x);
                out_super_twist = supercell * (1.0 - m_w) * 1.85 * exp(-0.42 * r_rel) * (1.0 - 0.50 * hs);
                float t_band = smoothstep(0.05, 0.14, hs) * (1.0 - smoothstep(0.56, 0.72, hs));
                float spiral_phase = hs * 22.0 + 1.8 * theta + 2.8 * wn.z;
                float terrace_step = smoothstep(0.15, 0.85, 0.5 + 0.5 * sin(spiral_phase));
                sc_scale += 0.26 * (terrace_step - 0.42) * t_band;
            }
            sc_scale = mix(sc_scale, 0.84, smoothstep(0.66, 0.98, hs));
            r_t_scale = mix(r_t_scale, sc_scale, supercell);
            float vault = smoothstep(0.68, 1.18, r_rel) * (1.0 - smoothstep(0.04, 0.19, hs));
            vault_cut = 1.0 - 0.72 * supercell * vault;
        }

        float d_tower = length(rel) / (rad * r_t_scale);
        float tower_radial = (1.0 - smoothstep(0.28, 1.16, d_tower)) * vault_cut;
        float tower_cap = mix(0.46, 0.99, smoothstep(0.0, 0.78, tower_radial));
        float tower_v = smoothstep(0.0, 0.09, hs) * smoothstep(tower_cap + 0.06, tower_cap - 0.14, hs);
        c_tower = tower_radial * tower_v;

        float anvil_env = 0.0;
        if (hs > 0.56) {
            float anv_down = mix(3.15, 2.35, supercell);
            float anv_up = mix(1.35, 1.75, supercell);
            float x_anv = (along >= 0.0) ? (along / (anv_down * rad)) : (along / (anv_up * rad));
            float flare = mix(1.18, 1.66, smoothstep(-0.25, 0.62, x_anv));
            flare = mix(flare, 1.02, smoothstep(0.72, 1.05, x_anv));
            flare *= mix(1.0, 1.12, supercell);
            float y_anv = across / (rad * flare);
            float r_anv = length(vec2(x_anv, y_anv)) + (with_tear ? 0.34 * wn.z : 0.0);
            c_plume = clamp(r_anv, 0.0, 1.0);
            float anvil_horiz = 1.0 - smoothstep(0.32, 1.06, r_anv);
            if (anvil_horiz > 0.002) {
                float z_bot = mix(0.60, 0.78, smoothstep(0.12, 0.94, c_plume)) + (with_tear ? 0.045 * wn.z : 0.0);
                float z_top = mix(0.95, 0.89, smoothstep(0.25, 1.00, c_plume));
                float anvil_v = smoothstep(z_bot, z_bot + 0.11, hs)
                              * smoothstep(z_top + 0.03, z_top - 0.09, hs);
                anvil_env = anvil_horiz * anvil_v;
            }
        }

        c_env = max(c_tower, anvil_env) * cb_maturity;
        c_share = clamp(anvil_env / max(c_tower + anvil_env * 0.35, 1e-4), 0.0, 1.0);
    }

    float cb_env = mix(c_env, m_env, m_w);
    out_anvil_share = mix(c_share, m_share, m_w);
    out_plume_t = mix(c_plume, m_plume, m_w);
    out_tower_env = mix(c_tower, m_tower, m_w);
    return cb_env;
}

float hzd_cb_incus_coarse(
    vec2 world_xz,
    vec4 cb,
    float h_m,
    float bottom_m,
    float max_depth,
    float anvil,
    float size,
    float supercell,
    float cb_massive,
    vec2 macro_warp,
    out float out_anvil_share,
    out float out_plume_t,
    out float out_tower_w,
    out vec4 out_A
) {
    out_anvil_share = 0.0;
    out_plume_t = 0.0;
    out_tower_w = 0.0;
    out_A = vec4(0.5, 0.7, 0.7, 0.7);
    float span = max(max_depth - bottom_m, 1.0);
    if (h_m <= bottom_m || h_m >= max_depth) return 0.0;
    float hs = (h_m - bottom_m) / span;

    // Single smooth 3-channel Perlin warp from noisetex.rga (R/G = domain warp, A = rim/underside fray)
    vec2 drift = clouds_wind * world_age;
    vec2 adv = world_xz - 0.5 * drift;
    vec3 wn = textureLod(noisetex, adv / (56000.0 * size) + vec2(0.19, 0.73), 0.0).rga - 0.5;

    vec2 wd = clouds_wind_dir;
    vec2 sd = vec2(wd.y, -wd.x);
    float rad = max(cb.z, 1000.0);
    float along = cb.x + 3800.0 * size * wn.x;
    float across = cb.y + 3800.0 * size * wn.y;
    vec3 tear_n = vec3(0.5);
    if (cb_massive > 0.005) {
        tear_n = textureLod(
            noisetex,
            vec2(along / (24000.0 * size), across / (13000.0 * size)) + 0.35 * wn.xy + vec2(0.41, 0.17),
            0.0
        ).rga;
    }

    float cb_maturity = smoothstep(0.02, 0.28, anvil) * cb.w;
    float anvil_share, plume_t, tower_env, super_twist;
    float cb_env = hzd_cb_envelope(
        along, across, rad, hs, cb_maturity, supercell, cb_massive, wn, tear_n, true,
        anvil_share, plume_t, tower_env, super_twist
    );
    if (cb_env <= 0.005) return 0.0;

    out_anvil_share = anvil_share;
    out_plume_t = plume_t;
    out_tower_w = clamp(tower_env * cb_maturity, 0.0, 1.0);
    vec2 rel = vec2(along - 0.28 * rad * hs, across);

    // Sample full-contrast 3D HZD Perlin-Worley (NEVER flattened to a constant!):
    // Anti-tiling dual-scale non-periodic warp (wn + macro_warp, 0 extra fetches) breaks
    // 5.2 km repetition across 20-45 km wide storm bellies & cloud walls!
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - wd * (hs * 520.0) - drift
        + wn.yx * (2400.0 * size) + 0.55 * macro_warp;
    if (super_twist > 0.005) {
        float c_tw = cos(super_twist);
        float s_tw = sin(super_twist);
        vec2 rot_rel = vec2(c_tw * rel.x - s_tw * rel.y, s_tw * rel.x + c_tw * rel.y);
        vec2 d_rel = rot_rel - rel;
        q_xz += wd * d_rel.x + sd * d_rel.y;
    }
    float stretch = mix(1.0, mix(2.15, 2.35, cb_massive), anvil_share);
    vec2 q_stretch = q_xz - wd * (dot(q_xz, wd) * (1.0 - 1.0 / stretch));
    float q_y = (h_m - upward + wn.z * (680.0 * size)) * mix(1.0, mix(1.30, 1.55, cb_massive), anvil_share);
    vec3 uvw = vec3(q_stretch.x, q_y, q_stretch.y) / (5200.0 * size);
    vec4 A = textureLod(SAMPLER_CLOUD_DETAIL, uvw, 0.0);
    out_A = A;

    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);

    // Massive Cb core stays cohesive & solid while vapor fringes fray softly around top & flanks
    float cov_hi = mix(mix(0.86, 0.78, anvil_share), mix(0.84, 0.58, anvil_share), cb_massive);
    float cov_cb = mix(0.14, cov_hi, smoothstep(0.0, 0.82, cb_env));
    float grad_cb = mix(0.48, 1.0, smoothstep(0.0, 0.66, cb_env));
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
    float ray_dist,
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

    // 1. Wind lean + scroll (GP7 p.109-110) + zero-fetch macro domain anti-tiling warp
    float cloud_top_offset = mix(420.0, 620.0, clouds_params.convection.w * 6.0);
    vec2 drift = clouds_wind * world_age;
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - clouds_wind_dir * (h * cloud_top_offset) - drift + n.warp_xz;
    vec3 q_shape = vec3(q_xz.x, h_m - upward, q_xz.y);

    // 2. HZD 128^3 Perlin-Worley base shape (colortex7, 5.2 km tile)
    vec3 uvw_shape = q_shape / (5200.0 * size);
    vec4 A = use_cubic
        ? hzd_cubic3(SAMPLER_CLOUD_DETAIL, uvw_shape)
        : textureLod(SAMPLER_CLOUD_DETAIL, uvw_shape, 0.0);
    out_A = A;

    // Nyquist distance band-limiting of un-mipped 128^3 colortex7 (5.2 km tile):
    // rolls off sub-pixel Worley octaves (160m -> 325m -> 650m -> 1.3km) toward their exact
    // measured means (0.695 / 0.618) so distant horizon clouds (>25 km) read as clean,
    // painterly cloud banks instead of sub-pixel TU3 aliasing static. 100% bit-identical <=16 km.
    float w_a = 1.0 - smoothstep(16000.0, 34000.0, ray_dist);
    float w_b = 1.0 - smoothstep(22000.0, 48000.0, ray_dist);
    float w_g = 1.0 - smoothstep(28000.0, 62000.0, ray_dist);
    float w_r = 1.0 - 0.72 * smoothstep(32000.0, 82000.0, ray_dist);

    // H7 baseLump: only fetch bot_v at actual lump height (reuses inv_pk!)
    float lump = clamp(base_lump * ((A.g - 0.695) / 0.105) * w_g, 0.0, lump_max);
    float v_bot = floor0 + clamp(h + lump, 0.0, 1.0) * (1.0 - floor0);
    float bot_v = fast_lut ? hzd_lut_g_1tap(u_bot, v_bot) : hzd_lut_g(u_bot, v_bot);
    float gradient = hzd_finish_gradient(clamp(inv_pk * bot_v, 0.0, 1.0), h);
    if (gradient <= 0.002) return 0.0;

    // 3. GP7 p.106 base shape: Perlin-Worley R dilated by band-limited 3-octave Worley fBm G/B/A
    float low_fbm = mix(0.695, A.g, w_g) * 0.625
        + mix(0.695, A.b, w_b) * 0.25
        + mix(0.695, A.a, w_a) * 0.125;
    float base_raw = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);
    float base = mix(0.618, base_raw, w_r);

    // 4. HFW p.17 / Takram coverage inflation: remap(base * gradient, 1 - cov, 1)
    // Suppress isolated low-coverage shred puffs at mid/far distances (>8..26 km) on broken
    // convective skies so tiny foreground wisps stop cluttering the view in front of big clouds.
    float fractus_boost = clouds_unpack_morph_3d(clouds_params).w;
    float far_clean = smoothstep(8000.0, 26000.0, ray_dist)
        * (1.0 - smoothstep(0.15, 0.55, clouds_params.low_shape.z))
        * (1.0 - smoothstep(0.15, 0.55, fractus_boost));
    float cov_use = mix(cov, cov * smoothstep(0.14, 0.32, cov), 0.90 * far_clean);
    float d = hzd_remap01(base * gradient, 1.0 - cov_use, 1.0);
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

// F1 Fractus / Scud: ragged wisps clinging directly to cloud bellies & undersides
// (incorporated tightly against the cloud body so wisps never float detached in open air).
float hzd_fractus_density(vec2 world_xz, CloudNdf n0, float h_m, float ray_dist, float layer_span, vec4 hzd_shape, float size) {
    if (CLOUDS_FRACTUS_STRENGTH <= 0.001 || ray_dist <= 0.0 || ray_dist > 3600.0 || h_m > 0.30 * layer_span) return 0.0;
    // Require actual local cloud presence so wisps never hang detached in clear sky away from clouds
    if (n0.coverage <= 0.14) return 0.0;
    // Fast exact per-column height band check using already-computed n0 (when n0 is valid)
    float bottom0 = n0.min_h * layer_span;
    float max_top0 = n0.max_h * layer_span;
    float h_hi = bottom0 + 0.09 * max(max_top0 - bottom0, 1.0) + 80.0;
    if (h_m >= h_hi) return 0.0;

    // Subtle belly-hugging wisps in fair weather, attached scud under rain/storm bases,
    // and wind-shredded tendrils in fractocumulus / convective shower regimes.
    float fractus_boost = clouds_unpack_morph_3d(clouds_params).w;
    float frac_strength = mix(0.05, 0.22, clamp(clouds_params.low_shape.z + 0.6 * rainStrength, 0.0, 1.0))
        * mix(1.0, 2.40, fractus_boost) * CLOUDS_FRACTUS_STRENGTH;
    float dist_fade = 1.0 - smoothstep(1800.0, 3600.0, ray_dist);
    if (frac_strength * dist_fade <= 0.01) return 0.0;

    const float frac_drop = 65.0;
    const float frac_trail = 140.0;
    vec2 wd = clouds_wind_dir;

    vec2 p1 = world_xz - wd * frac_trail;
    vec2 w1 = sample_cloud_weather_world(p1);
    if (w1.x <= 0.22) return 0.0;

    // Cling to cloud belly undersides (requires both local cloud cover and strong overhead core)
    float edge_allow = smoothstep(0.14, 0.34, n0.coverage) * (1.0 - 0.55 * smoothstep(0.45, 0.85, n0.coverage));
    if (edge_allow <= 0.05) return 0.0;

    // Conservative height-band reject using w1 BEFORE fetching noisetex or colortex7
    float top1 = hzd_column_top(bottom0, n0.max_h * layer_span, w1.x, n0.h_from_cov);
    float alt_b1 = bottom0 + 0.09 * max(top1 - bottom0, 1.0);
    if (h_m <= alt_b1 - 1.55 * frac_drop || h_m >= alt_b1 + 0.35 * frac_drop + 40.0) return 0.0;

    float jit = 0.55 * frac_drop * (textureLod(noisetex, world_xz / (28800.0 * size) + vec2(0.13, 0.37), 0.0).r - 0.5);

    CloudNdf n1 = n0;
    n1.coverage = w1.x;
    n1.top_type = w1.y;
    float F = hzd_belly_probe_band(p1, n1, h_m, -0.12 * frac_drop + jit, frac_drop, layer_span, size) * 0.80 * edge_allow;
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

// Physical UCLA-LES convex adiabatic LWC curve:
//   - Preserves full 3D Nubis^3 billow contrast, deep crevices, and delicate translucent edges
//     (convex d * (0.38 + 0.62 * d) never squashes internal volume into flat opaque slabs)
//   - Strictly bounded <= 0.95 so clouds_pt.comp's Woodcock majorant (1.02 * extinction) stays exact
float cloud_lwc_from_density(float d, float h, float regime_lwc) {
    float adiabatic = mix(0.28, 0.95, smoothstep(0.0, 0.68, h));
    return d * (0.38 + 0.62 * d) * adiabatic * regime_lwc;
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
    vec4 morph_3d = clouds_unpack_morph_3d(clouds_params);
    float asperitas = morph_3d.x;
    float cb_massive = morph_3d.y;
    float supercell = morph_3d.z;
    float fractus_boost = morph_3d.w;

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

    // Real 3D HZD/Nubis cloud shaping for Asperitas (wave-rolled cloud ceiling with glowing thin
    // crests & dark hanging wave troughs — strictly gated on uniform > 0.01 -> 0.00 ms when off).
    if (asperitas > 0.01 && cov_eff > 0.085) {
        float wave = hzd_asperitas_wave(world_xz, size);
        // Hanging wave troughs dip to ~120 m, thin wave crests arch up to ~700 m
        bottom_m = max(bottom_m + asperitas * mix(80.0, 680.0, wave), 40.0);
        top_m = max(top_m, bottom_m + 950.0);
        n.bottom_type = mix(n.bottom_type, 0.22, 0.65 * asperitas);
    }

    if (cov_eff > 0.085 && h_m < top_m) {
        P = hzd_coarse_eval(world_xz, h_m, bottom_m, top_m, cov_eff, n, table_cu, size, ray_dist, use_cubic, fast_lut, A, h);
    }

    // Sparse isolated Cumulonimbus incus / Massive 60-deg D2 cloud / Rotating Supercell mothership
    float anvil = (cb_cache.w != 0.0) ? clouds_params.convection.y : 0.0;
    float anvil_band = 0.0;
    float anvil_plume_t = 0.0;
    float cb_tower_w = 0.0;
    float cb_dom_w = 0.0;
    if (anvil > 0.02 && !(detail_mode == 0 && h_m < layer_span && P > 0.38)) {
        vec4 cb = (cb_cache.w > 0.005)
            ? clouds_storm_cell_from_cache(world_xz, cb_cache, size)
            : clouds_storm_cell(world_xz, anvil, size);
        if (cb.w > 0.005) {
            float a_share, p_t, t_w;
            vec4 cb_A;
            float P_cb = hzd_cb_incus_coarse(
                world_xz, cb, h_m, n.min_h * layer_span, max_depth, anvil, size,
                supercell, cb_massive, n.warp_xz, a_share, p_t, t_w, cb_A
            );
            if (P_cb > 0.004) {
                float cb_bot = n.min_h * layer_span;
                float hs = clamp((h_m - cb_bot) / max(max_depth - cb_bot, 1.0), 0.0, 1.0);
                float cb_dom = smoothstep(0.0, 0.25, P_cb - P + 0.15);
                P = max(P, P_cb);
                h = mix(h, hs, cb_dom);
                A = mix(A, cb_A, cb_dom);
                anvil_band = a_share * cb_dom;
                anvil_plume_t = p_t;
                cb_tower_w = t_w * cb_dom;
                cb_dom_w = cb_dom;
            }
        }
    }

    if (P <= 0.004) {
        float frac_fade = 1.0 - smoothstep(0.15, 0.75, asperitas);
        if ((detail_mode >= 2 || detail_mode == -1) && frac_fade > 0.01) {
            // Negative local_h signals a sub-base fractus wisp so troposphere.glsl inherits
            // lighting directly from the overhead main cloud base at all distances (fine & coarse).
            out_local_h = -0.18;
            return hzd_fractus_density(world_xz, n, h_m, ray_dist, layer_span, hzd_shape, size) * frac_fade;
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
    float base_type = clouds_unpack_optics_detail(clouds_params).x;
    float stratus = clouds_params.low_shape.z;
    float morph_erosion_mul = mix(1.0, 1.38, fractus_boost)
        * mix(1.0, 0.78, asperitas * (1.0 - smoothstep(0.08, 0.36, h)));

    // Base detail type T: wispy undersides/stratiform -> billowy cauliflower cumulus domes
    float type_billow = mix(0.45, 1.0, smoothstep(0.22, 0.58, n.top_type));
    float T = base_type * type_billow * smoothstep(0.04, 0.30, h)
            * mix(0.45, 1.0, smoothstep(0.05, 0.42, P));
    // Boiling cauliflower turrets on Cb tower flanks; wispy fibrous vapor on anvil/massif rim
    T = mix(T, 0.94, cb_tower_w * smoothstep(0.10, 0.35, h));
    T = mix(T, 0.06, anvil_band);

    float d = P;
    if (detail_mode >= 1) {
        // P2.5d Edge Character (close foreground rays < 6 km; skip on asperitas wave ceiling)
        float crisp = smoothstep(0.22, 0.70, h);
        if (detail_mode == 2 && ray_dist > 0.0 && ray_dist < 6000.0
            && anvil_band < 0.25 && cb_tower_w < 0.25 && asperitas < 0.25) {
            vec4 dummy_A;
            float dummy_h;
            float d_up = hzd_coarse_eval(
                world_xz, h_m + 80.0, bottom_m, top_m, cov_eff, n, table_cu, size, ray_dist, false, true, dummy_A, dummy_h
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
        // On fair-weather cumulus flanks/undersides, avoid over-carving thin necks into detached shreds.
        float edge_e_mul = mix(mix(1.00, 1.18, fractus_boost), 0.86, crisp);
        edge_e_mul = mix(edge_e_mul, mix(1.26, 0.95, P), anvil_band);

        // Exact b22b8fe Nubis^3 fine surface up-rez (colortex6, ~460 m tile, rotated 37 deg)
        // + zero-fetch dual-scale anti-tiling warp (macro 10.6 km + 3D 1.5 km A.gb) so wide
        // solid cloud bases & giant storm cell bellies never exhibit periodic 465 m grid tiling!
        vec2 adv_xz = world_xz - clouds_wind * world_age - clouds_wind_dir * (h * 450.0)
            + 0.24 * n.warp_xz + (A.gb - 0.5) * (240.0 * size);
        // Stretch fine wispy ice streaks along wind inside the glaciated anvil canopy
        if (anvil_band > 0.01) {
            vec2 wd = clouds_wind_dir;
            adv_xz -= wd * (dot(adv_xz, wd) * (0.50 * anvil_band));
        }
        float boil_y = world_age * (0.08 * CLOUDS_VOLUMETRIC_WIND_SPEED);
        const mat2 rot37 = mat2(0.80, -0.60, 0.60, 0.80);
        vec2 rot_xz = rot37 * adv_xz;
        float warp_y = (A.a - 0.5) * (140.0 * size);
        vec3 uvw2 = vec3(rot_xz, h_m - boil_y + warp_y) * (0.00215 / size) + vec3(0.37, 0.71, 0.19);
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

        float edge_weight = (1.0 - 0.35 * P) * clouds_params.optics.w * edge_e_mul * mix(1.0, 0.72, stratus) * morph_erosion_mul;
        d = nubis_value_erosion(P, clamp(e2 * edge_weight, 0.0, 0.92));
        if (d <= 0.0) return 0.0;
    } else {
        // Matched mean attenuation of Nubis^3 up-rez so cloud_scatter.csh matches view optical depth
        float mean_e2 = mix(0.130, 0.142, T) * (1.0 - 0.35 * P) * clouds_params.optics.w
            * mix(1.0, 1.10, anvil_band) * mix(1.0, 0.72, stratus) * morph_erosion_mul;
        d = nubis_value_erosion(P, clamp(mean_e2, 0.0, 0.90));
        if (d <= 0.0) return 0.0;
    }

    // Physical adiabatic LWC curve with precipitating large-drop dilution inside 5 km Cb towers
    // and airy glaciated ice-crystal taper along the anvil outflow rim.
    float cb_atten = mix(1.0, 0.35, cb_dom_w);
    float regime_lwc = mix(cb_atten, mix(0.32, 0.14, anvil_plume_t), anvil_band);
    float lwc = cloud_lwc_from_density(d, h, regime_lwc);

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

// Fast 2-height column pair for cloud_scatter.csh box filter (shares ONE NDF + hoisted zone/Cb!)
float sample_cloud_density_profile_pair_cached(vec2 world_xz, float h0, float h1, vec3 zone_hft, vec4 cb_cache) {
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    float d_h;
    return n3_density_world_cb(world_xz, n, h0, 2000.0, 0, cb_cache, d_h)
         + n3_density_world_cb(world_xz, n, h1, 2000.0, 0, cb_cache, d_h);
}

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
    float asp_m = clouds_unpack_morph_3d(clouds_params).x;
    float max_min_h = min(0.80 * hzd_shape.y + 0.22 * asp_m, 0.40);
    float bot_max = max_min_h * layer_span;
    float col_top = max(hzd_column_top(bot_max, max_h_bound * layer_span, w.x, min_hfc), bot_max + 950.0 * asp_m);
    float max_tcu = mix(hzd_shape.w, max(hzd_shape.w, 0.72), spatial_mix);
    float u_top_max = hzd_table_type(w.y, max_tcu);
    float top_bound = bot_max + (col_top - bot_max) * hzd_lut_hmax(u_top_max);
    if (asp_m > 0.01) {
        top_bound = max(top_bound, 2400.0);
    }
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

// World-space optically matched 3D macro density for cloud_scatter.csh (hoisted zone_hft & cb_cache).
vec3 sample_cloud_zone_hft_world(vec2 world_xz) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    vec3 base_hft = vec3(hzd_shape.x, hzd_shape.z, hzd_shape.w);
    float spatial_mix = clamp01(clouds_params.convection.z);
    if (spatial_mix <= 0.005) return base_hft;
    vec2 adv_m = world_xz - 0.5 * clouds_wind * world_age;
    return sample_cloud_spatial_shape(adv_m, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), base_hft, spatial_mix);
}

float sample_cloud_density_profile_world_cached(vec2 world_xz, float h, vec3 zone_hft, vec4 cb_cache) {
    float depth = troposphere_max_depth();
    if (h <= 0.0 || h >= depth) return 0.0;
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    float d_h;
    return n3_density_world_cb(world_xz, n, h, 2000.0, 0, cb_cache, d_h);
}

float sample_cloud_density_profile_world(vec2 world_xz, float h) {
    float depth = troposphere_max_depth();
    if (h <= 0.0 || h >= depth) return 0.0;
    return n3_density_world(world_xz, h, 2000.0, false);
}

// Smooth zero-Worley analytic Cb mean density for distant macro sun shadows & MS fallback.
float hzd_cb_macro_lwc(vec2 world_xz, float h_m, float max_depth, float anvil, float size, vec4 cb_cache) {
    if (anvil <= 0.02 || cb_cache.w == 0.0 || h_m <= 0.0 || h_m >= max_depth) return 0.0;
    vec4 cb = (cb_cache.w > 0.005)
        ? clouds_storm_cell_from_cache(world_xz, cb_cache, size)
        : clouds_storm_cell(world_xz, anvil, size);
    if (cb.w <= 0.005) return 0.0;
    float hs = clamp(h_m / max(max_depth, 1.0), 0.0, 1.0);
    vec4 morph_3d = clouds_unpack_morph_3d(clouds_params);
    float cb_maturity = smoothstep(0.02, 0.28, anvil) * cb.w;
    float anvil_share, plume_t, tower_env, super_twist;
    float cb_env = hzd_cb_envelope(
        cb.x, cb.y, max(cb.z, 1000.0), hs, cb_maturity, morph_3d.z, morph_3d.y,
        vec3(0.0), vec3(0.5), false,
        anvil_share, plume_t, tower_env, super_twist
    );
    if (cb_env <= 0.005) return 0.0;
    float cov_hi = mix(mix(0.86, 0.78, anvil_share), mix(0.84, 0.58, anvil_share), morph_3d.y);
    float cov_cb = mix(0.14, cov_hi, smoothstep(0.0, 0.82, cb_env));
    float grad_cb = mix(0.48, 1.0, smoothstep(0.0, 0.66, cb_env));
    float P = hzd_remap01(0.58 * grad_cb, 1.0 - cov_cb, 1.0) * mix(0.35, 1.0, clamp(hs / 0.14, 0.0, 1.0));
    if (P <= 0.004) return 0.0;
    float d = nubis_value_erosion(P, clamp(0.135 * (1.0 - 0.35 * P) * clouds_params.optics.w, 0.0, 0.90));
    float regime_lwc = mix(0.35, mix(0.32, 0.14, plume_t), anvil_share);
    return cloud_lwc_from_density(d, hs, regime_lwc);
}

// Smooth 2D macro mean density for distant low-sun shadow tail (5.2..20 km) and blotch-free
// distant multiple-scattering fallback: eliminates multi-km 3D colortex7 Worley blotches!
float sample_cloud_sun_macro_2d(vec3 pos, vec4 cb_cache) {
    float max_depth = troposphere_max_depth();
    float h_m = troposphere_height(pos);
    if (h_m <= 0.0 || h_m >= max_depth) return 0.0;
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
                lwc = cloud_lwc_from_density(d, h, 1.0);
            }
        }
    }
    if (anvil > 0.02) {
        lwc = max(lwc, hzd_cb_macro_lwc(world_xz, h_m, max_depth, anvil, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), cb_cache));
    }
    return lwc;
}

float sample_cloud_sun_macro_2d(vec3 pos) {
    return sample_cloud_sun_macro_2d(pos, vec4(0.0, 0.0, 0.0, -1.0));
}

// Precompute mesoscale ~24 km vertical shape tuple ONCE per cloud_sun_depth call (0..5.2 km ray).
vec3 sample_cloud_zone_hft(vec3 pos) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    vec3 base_hft = vec3(hzd_shape.x, hzd_shape.z, hzd_shape.w);
    float spatial_mix = clamp01(clouds_params.convection.z);
    if (spatial_mix <= 0.005) return base_hft;
    vec2 adv_m = troposphere_world_xz(pos) - 0.5 * clouds_wind * world_age;
    return sample_cloud_spatial_shape(adv_m, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), base_hft, spatial_mix);
}

// Pure macro density (compile-time detail_mode = 0, 1-tap LUT, zero Nubis^3/tricubic/fractus)
// for bounce free-flight steps and bounce NEE sun marches (cuts ACO VGPR/code size identically).
float sample_cloud_macro_density_cached(vec3 pos, float dist_abs, vec3 zone_hft, vec4 cb_cache) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
    vec2 world_xz = troposphere_world_xz(pos);
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    float d_h;
    return n3_density_world_cb(world_xz, n, h, max(dist_abs, 2000.0), 0, cb_cache, d_h);
}

// Sun-shadow tap density: uses crisp Nubis^3 erosion on near-surface tap i==0 (detail_mode = 1,
// skipping expensive 8-tap tricubic, P2.5d d_up, and fractus) and optically matched
// macro density (detail_mode = 0) on deeper taps, reusing hoisted 24 km zone_hft and Cb cache.
float sample_cloud_sun_density_cached(vec3 pos, float tap_dist, vec3 zone_hft, vec4 cb_cache) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
    vec2 world_xz = troposphere_world_xz(pos);
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    float d_h;
    int mode = (tap_dist > 0.0) ? 1 : 0;
    float eff_dist = (abs(tap_dist) > 0.0) ? abs(tap_dist) : 2000.0;
    return n3_density_world_cb(world_xz, n, h, eff_dist, mode, cb_cache, d_h);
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
    vec2 world_xz = troposphere_world_xz(pos);
#if defined PROGRAM_DEFERRED0
    return n3_density_world(world_xz, h, 4000.0, false);
#elif defined PROGRAM_PREPARE1
    return n3_density_world(world_xz, h, 3000.0, false);
#else
    bool detail = ray_dist > 0.0 && ray_dist < 28000.0;
    return n3_density_world(world_xz, h, ray_dist > 0.0 ? ray_dist : 2000.0, detail);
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
    return n3_density_world_cb(world_xz, n, h, cam_dist > 0.0 ? cam_dist : 2000.0, mode, cb_cache, local_h) * fade;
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
