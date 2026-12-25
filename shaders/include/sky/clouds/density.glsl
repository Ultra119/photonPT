#if !defined INCLUDE_SKY_CLOUDS_DENSITY
#define INCLUDE_SKY_CLOUDS_DENSITY

// Single source of truth for tropospheric cloud shell geometry and density.
// Architecture (Guerrilla HZD / Nubis 17 / Nubis Evolved + preserved b22b8fe surface):
//   - 2D NDF Weather & Spatial Style Cells (colortex8.zw + 1 smooth 2D noisetex read):
//       * N17 Perlin-Worley islands + synoptic gate (zero 2D ellipses / zero UFOs)
//       * 12-25 km world-space style cells (broken Sc, Humilis, Mediocris, Congestus)
//   - 3D Base Shape (colortex7 = 128^3 HZD Perlin-Worley + 3 Worley fBMs, 5.2 km tile):
//       * Tricubic B-spline read in near/mid view (H5), trilinear far & light volume
//       * Nubis Evolved 64x64 vertical profile LUT (cloud_profile_lut) + H7 baseLump
//       * H6 smooth heightFromCoverage (spike-free Guerrilla N1 default)
//       * H5 Horizon Ring (HZD s45) + F1 multi-tap downwind Fractus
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

// 5-channel Guerrilla NDF sample per world column:
//   coverage, topType from colortex8.zw (16-bit bilinear)
//   bottomType, minHeight, maxHeight from topType + smooth C2 Perlin (zero white-noise roof spikes!)
struct CloudNdf {
    float coverage;
    float top_type;
    float bottom_type;
    float min_h;
    float max_h;
};

CloudNdf sample_cloud_ndf(vec2 world_xz) {
    vec2 w = sample_cloud_weather_world(world_xz);
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec2 adv = (world_xz - 0.5 * clouds_wind * world_age) / (14000.0 * size);
    float n_bot = cf_perlin2(adv + vec2(3.7, 11.3), 911u);
    float n_min = cf_perlin2(adv * 1.15 + vec2(17.1, 5.9), 947u);
    float n_max = cf_perlin2(adv * 1.05 + vec2(29.3, 13.7), 991u);

    CloudNdf n;
    n.coverage = w.x;
    n.top_type = w.y;
    // F2 correlation: crisp flat-ish bases under cumulus/congestus, softer/ragged under stratiform
    n.bottom_type = clamp(0.45 - 0.55 * (w.y - 0.5) + 0.40 * n_bot, 0.0, 1.0);
    // Gentle smooth regional LCL and inversion lid variation (~12-14 km wavelength)
    n.min_h = clamp(0.05 + 0.06 * n_min, 0.0, 0.14);
    n.max_h = clamp(0.88 + 0.14 * n_max, n.min_h + 0.22, 1.0);
    return n;
}

// Explicit hardware-independent 4-tap bilinear fetch on 64x64 cloud_profile_lut
// (Iris binds raw .dat customTexture with GL_NEAREST, ignoring .mcmeta).
vec3 hzd_lut_bilinear(float u, float v) {
    vec2 p = vec2(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0)) * 63.0;
    ivec2 i0 = ivec2(floor(p));
    vec2 f = p - vec2(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(63));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(63));
    vec3 c00 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.x), 0).rgb;
    vec3 c10 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.x), 0).rgb;
    vec3 c01 = texelFetch(cloud_profile_lut, ivec2(x01.x, y01.y), 0).rgb;
    vec3 c11 = texelFetch(cloud_profile_lut, ivec2(x01.y, y01.y), 0).rgb;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

// Nubis Evolved 64x64 vertical profile LUT (R: topTable, G: bottomTable, B: peakTable)
// PROFILE_TABLE_FLOOR = 17/64 = 0.265625 maps minHeight cleanly to the column floor.
float hzd_lut_profile(float top_type, float bottom_type, float h, float hr) {
    const float floor0 = 17.0 / 64.0;
    float u_top = clamp(top_type, 0.0, 1.0);
    float u_bot = clamp(bottom_type, 0.0, 1.0);
    float v_top = floor0 + clamp(h, 0.0, 1.0) * (1.0 - floor0);
    float v_bot = floor0 + clamp(hr, 0.0, 1.0) * (1.0 - floor0);
    float top_v = hzd_lut_bilinear(u_top, v_top).r;
    float bot_v = hzd_lut_bilinear(u_bot, v_bot).g;
    float pk = max(hzd_lut_bilinear(u_top, u_bot).b, 0.05);
    float top_taper = smoothstep(1.0, 0.92, clamp(h, 0.0, 1.0));
    return clamp((top_v * bot_v / pk) * top_taper, 0.0, 1.0);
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

// H6 smooth height from coverage (matches Guerrilla N1 default: zero turret/flank roof spikes).
// Thin/small clouds dome gently low while strong convective cores rise smoothly to full shell height.
float hzd_column_top(float bottom_m, float top_m, float cov_t) {
    float x = clamp(cov_t / 0.68, 0.0, 1.0);
    float domed = x * (1.35 - 0.35 * x); // C2-smooth convex dome, finite slope everywhere
    return bottom_m + max(top_m - bottom_m, 1.0) * mix(1.0, domed, 0.62);
}

// Core coarse HZD dimensional profile at (world_xz, h_m) using pre-fetched NDF & bounds.
// Reused by P2.5d upward-facing check and F1 Fractus belly probe.
float hzd_coarse_eval(
    vec2 world_xz,
    float h_m,
    float bottom_m,
    float top_m,
    float cov,
    CloudNdf n,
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

    // Preserved storm anvil expansion at upper troposphere
    float anvil = clouds_params.convection.y;
    float cov_eff = cov;
    if (anvil > 0.02 && n.top_type > 0.72 && h > 0.66) {
        float aw = anvil * smoothstep(0.72, 0.96, n.top_type);
        float ae = mix(1.0, 0.50, aw * smoothstep(0.66, 0.82, h));
        cov_eff = clamp(pow(max(cov, 1e-4), ae), 0.0, 1.0);
    }

    // H7 baseLump early-out (max upward shift of bottom ramp = 2 * base_lump)
    float base_lump = 0.075 * (1.0 - 0.55 * clouds_params.low_shape.z);
    float lump_max = 2.0 * base_lump;
    if (hzd_lut_profile(n.top_type, n.bottom_type, h, h + lump_max) <= 0.002) return 0.0;

    // 1. Wind lean + scroll (GP7 p.109-110)
    float cloud_top_offset = mix(420.0, 620.0, clouds_params.convection.w * 6.0);
    vec2 drift = clouds_wind * world_age;
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - clouds_wind_dir * (h * cloud_top_offset) - drift;
    vec3 q_shape = vec3(q_xz.x, h_m - upward, q_xz.y);

    // 2. HZD 128^3 Perlin-Worley base shape (colortex7, 5.2 km majestic tile)
    vec3 uvw_shape = q_shape / (5200.0 * size);
    vec4 A = use_cubic
        ? hzd_cubic3(SAMPLER_CLOUD_DETAIL, uvw_shape)
        : textureLod(SAMPLER_CLOUD_DETAIL, uvw_shape, 0.0);
    out_A = A;

    // H7 baseLump: shift bottom ramp per 3D Worley lobe A.g so undersides hang in organic
    // rounded chin lobes instead of a flat plane or UFO saucer!
    float lump = clamp(base_lump * ((A.g - 0.695) / 0.105), 0.0, lump_max);
    float gradient = hzd_lut_profile(n.top_type, n.bottom_type, h, h + lump);
    if (gradient <= 0.002) return 0.0;

    // 3. GP7 p.106 base shape: Perlin-Worley R dilated by 3-octave Worley fBm G/B/A
    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);

    // 4. HFW p.17 / Takram coverage inflation: remap(base * gradient, 1 - cov, 1)
    float d = hzd_remap01(base * gradient, 1.0 - cov_eff, 1.0);
    if (d <= 0.0) return 0.0;

    // 5. Soft base fade before surface erosion (HZD s35-36)
    float fade_k = mix(0.35, 1.0, clamp(h / 0.18, 0.0, 1.0));
    return clamp(d * fade_k, 0.0, 1.0);
}

// F1 Fractus helper: probes whether a cloud belly sits overhead at world_xz
vec2 hzd_belly_probe(vec2 world_xz, float max_depth, float size) {
    CloudNdf n = sample_cloud_ndf(world_xz);
    float bottom_m = n.min_h * max_depth;
    float top_m = hzd_column_top(bottom_m, n.max_h * max_depth, n.coverage);
    const float hb = 0.09;
    float alt_b = bottom_m + hb * max(top_m - bottom_m, 1.0);
    if (n.coverage <= 0.02) return vec2(0.0, alt_b);
    float g = hzd_lut_profile(n.top_type, n.bottom_type, hb, hb);
    if (g <= 0.01) return vec2(0.0, alt_b);
    vec2 drift = clouds_wind * world_age;
    vec2 q_xz = world_xz - clouds_wind_dir * (hb * 450.0) - drift;
    vec3 q_shape = vec3(q_xz.x, alt_b - 0.10 * length(drift), q_xz.y);
    vec4 A = textureLod(SAMPLER_CLOUD_DETAIL, q_shape / (5200.0 * size), 0.0);
    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);
    float pres = clamp(hzd_remap01(base * g, 1.0 - n.coverage, 1.0) / 0.16, 0.0, 1.0);
    return vec2(pres, alt_b);
}

// F1 multi-tap Fractus / Scud: ragged wisps hanging below cloud bellies & trailing downwind
float hzd_fractus_density(vec2 world_xz, float h_m, float ray_dist, float max_depth, float size) {
    if (ray_dist <= 0.0 || ray_dist > 15000.0 || h_m > 0.36 * max_depth) return 0.0;
    // Subtle airy wisps in fair weather, stronger ragged scud in humid/rain/storm conditions
    float frac_strength = mix(0.14, 0.42, clamp(clouds_params.low_shape.z + 0.6 * rainStrength, 0.0, 1.0));
    float dist_fade = 1.0 - smoothstep(9000.0, 15000.0, ray_dist);
    if (frac_strength * dist_fade <= 0.01) return 0.0;

    const float frac_drop = 220.0;
    const float frac_trail = 850.0;
    vec2 wd = clouds_wind_dir;
    float jit = 0.4 * frac_drop * cf_perlin2(world_xz / (1800.0 * size) + vec2(7.3, 19.1), 1013u);

    float F = 0.0;
    float over = 0.0;
    for (int k = 0; k < 3; ++k) {
        float fk = float(k) * 0.5;
        vec2 b = hzd_belly_probe(world_xz - wd * (frac_trail * fk), max_depth, size);
        if (b.x <= 0.0) continue;
        float f_top = b.y - 0.30 * frac_drop * fk + jit;
        float v = smoothstep(f_top - frac_drop, f_top - 0.5 * frac_drop, h_m)
                * (1.0 - smoothstep(f_top - 0.5 * frac_drop, f_top + 40.0, h_m));
        if (k == 0) {
            over = b.x * v;
        } else {
            F = max(F, b.x * v * (1.0 - 0.5 * fk));
        }
    }
    F *= 1.0 - 0.82 * over;
    if (F <= 0.01) return 0.0;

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
//   with_detail = false -> HZD trilinear base + matched mean N3 (cloud_scatter.csh & deep sun taps)
//   with_detail = true  -> HZD tricubic base + full Nubis^3 + P2.5d Edge Character + F1 Fractus
float n3_density_world(vec2 world_xz, float h_m, float ray_dist, bool with_detail) {
    float max_depth = troposphere_max_depth();
    if (h_m <= 0.0 || h_m >= max_depth) return 0.0;

    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    CloudNdf n = sample_cloud_ndf(world_xz);

    // H5 Horizon Ring (HZD s45, 18..48 km): populated majestic horizon without repetition or sharp cut
    // Applied only on distant view rays (never affects cloud_scatter.csh or Suite.verify).
#if !defined PROGRAM_PREPARE1 && !defined PROGRAM_DEFERRED0 && !defined CLOUD_PASS
    if (ray_dist > 18000.0) {
        float base_alt = max(troposphere_bottom() - cloud_planet_radius, 500.0);
        float eye_alt = max((eyeAltitude - SEA_LEVEL) * CLOUDS_SCALE, 0.0);
        float ring_on = 1.0 - clamp((eye_alt - 0.5 * base_alt) / max(0.5 * base_alt, 1.0), 0.0, 1.0);
        if (ring_on > 0.0) {
            float rw = clamp((ray_dist - 18000.0) / 30000.0, 0.0, 1.0) * ring_on;
            float ring_cov = clamp(0.40 * CLOUDS_VOLUMETRIC_COVERAGE, 0.10, 0.85);
            n.coverage = mix(n.coverage, max(n.coverage, ring_cov), rw * 0.75);
            n.top_type = mix(n.top_type, 0.72, rw * 0.65);
        }
    }
#endif

    float bottom_m = n.min_h * max_depth;
    float base_top_m = n.max_h * max_depth;
    float cov_eff = n.coverage;

    float P = 0.0;
    float h = 0.0;
    vec4 A = vec4(0.5);
    float top_m = bottom_m;

    if (cov_eff > 0.008) {
        top_m = hzd_column_top(bottom_m, base_top_m, cov_eff);
        bool use_cubic = with_detail && ray_dist > 0.0 && ray_dist < 24000.0;
        P = hzd_coarse_eval(world_xz, h_m, bottom_m, top_m, cov_eff, n, size, use_cubic, A, h);
    }

    if (P <= 0.004) {
        if (with_detail) {
            return hzd_fractus_density(world_xz, h_m, ray_dist, max_depth, size);
        }
        return 0.0;
    }

    // =========================================================================
    // Preserved b22b8fe Nubis^3 surface, edges & UCLA-LES adiabatic LWC curve
    // + P2.5d directional/upward-facing Edge Character
    // =========================================================================
    float base_type = clouds_params.optics.y;
    float stratus = clouds_params.low_shape.z;
    float anvil_band = (clouds_params.convection.y > 0.02 && n.top_type > 0.72)
        ? smoothstep(0.66, 0.86, h) * clouds_params.convection.y * smoothstep(0.72, 0.96, n.top_type)
        : 0.0;

    // Base detail type T: wispy undersides/stratiform -> billowy cauliflower cumulus domes
    float type_billow = mix(0.45, 1.0, smoothstep(0.22, 0.58, n.top_type));
    float T = base_type * type_billow * smoothstep(0.04, 0.30, h)
            * mix(0.45, 1.0, smoothstep(0.05, 0.42, P));
    T = mix(T, 0.12, anvil_band);

    float d = P;
    if (with_detail) {
        // P2.5d Edge Character: 3D upward facing (coarse drop 80 m higher) + windward/leeward lead
        float crisp = smoothstep(0.22, 0.70, h);
        if (ray_dist > 0.0 && ray_dist < 24000.0) {
            vec4 dummy_A;
            float dummy_h;
            float d_up = hzd_coarse_eval(
                world_xz, h_m + 80.0, bottom_m, top_m, cov_eff, n, size, false, dummy_A, dummy_h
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
        float edge_e_mul = mix(1.18, 0.88, crisp);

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
        if (ray_dist > 0.0 && ray_dist < 220.0) {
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
        float mean_e2 = mix(0.130, 0.142, T) * (1.0 - 0.35 * P) * clouds_params.optics.w * mix(1.0, 0.72, stratus);
        d = nubis_value_erosion(P, clamp(mean_e2, 0.0, 0.90));
        if (d <= 0.0) return 0.0;
    }

    // Physical UCLA-LES adiabatic LWC curve (unchanged from v3 b22b8fe)
    float adiabatic = mix(0.24, 0.95, smoothstep(0.0, 0.72, h)) * mix(1.0, 0.60, anvil_band);
    float lwc = d * (0.38 + 0.62 * d) * adiabatic;

    if (with_detail && ray_dist > 0.0 && ray_dist < 60.0) {
        lwc *= mix(0.25, 1.0, clamp((ray_dist - 10.0) / 50.0, 0.0, 1.0));
    }
    return lwc;
}

// Fast conservative 1-fetch 3D empty check (tests footprint + conservative upper ceiling)
bool cloud_column_is_empty(vec3 pos) {
    float h = troposphere_height(pos);
    float max_depth = troposphere_max_depth();
    if (h <= 0.0 || h >= max_depth) return true;
    // H5 Horizon Ring may raise coverage beyond 18 km, so stay conservative past 17.5 km
    if (dot(pos.xz, pos.xz) >= 17500.0 * 17500.0) return false;
    vec2 world_xz = troposphere_world_xz(pos);
    // Fractus can trail up to 850 m downwind in the lower 36% of the shell
    if (h < 0.36 * max_depth) {
        vec2 w0 = sample_cloud_weather_world(world_xz);
        if (w0.x > 0.008) return false;
        vec2 wu = sample_cloud_weather_world(world_xz - clouds_wind_dir * 850.0);
        return wu.x <= 0.008;
    }
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.008) return true;
    // Conservative upper bound matching smooth hzd_column_top (max_h <= 1.0)
    float x = clamp(w.x / 0.68, 0.0, 1.0);
    float domed = x * (1.35 - 0.35 * x);
    float top_bound = max_depth * mix(1.0, domed, 0.62);
    return h >= top_bound + 40.0;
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
    bool detail = ray_dist > 0.0 && ray_dist < 28000.0;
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
