#if !defined INCLUDE_SKY_CLOUDS_DENSITY
#define INCLUDE_SKY_CLOUDS_DENSITY

// Tropospheric volumetric cloud geometry and density evaluator.
// Shared by cloud_scatter.csh, cloud_shadows.glsl, and troposphere.glsl.
//   colortex8.zw : 2D coverage and topType clipmap
//   colortex7    : 128^3 base shape (Perlin-Worley + Worley fBMs, 5.2 km tile)
//   colortex6    : 128^3 detail erosion (Nubis3 noise, ~460 m tile)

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

// Conservative active cloud ceiling (m) used to fit radiance-cache Z range.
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

// Sample per-column NDF (coverage/topType from colortex8.zw, heights/bottomType from noisetex.rga).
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
    // Early-out for empty columns (base <= 0.8991 implies 0 density for cov <= 0.085).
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
    // Smooth noise from noisetex.rga (avoid white-noise channel B).
    vec3 s = textureLod(noisetex, adv_m / (85333.0 * size) + vec2(0.17, 0.43), 0.0).rga;
    float n_bot = (s.x - 0.500) * 1.75;
    float n_min = (s.y - 0.429) * 1.45;
    float n_max = (s.z - 0.535) * 2.40;

    float preset_max_h = zone_hft.x;
    float h_var = hzd_shape.y;

    // Per-area bottomType correlated inversely with topType.
    n.bottom_type = clamp(0.45 - 0.60 * (w.y - 0.5) + 2.10 * n_bot, 0.0, 1.0);
    n.min_h = clamp(h_var * n_min, 0.0, 0.25);
    n.max_h = max(clamp(preset_max_h + h_var * n_max, 0.0, 1.0), min(n.min_h + 0.05, 1.0));
    n.h_from_cov = zone_hft.y;
    n.table_cu = zone_hft.z;
    // Analytic macro domain warp (~10.6 km period) to reduce 3D noise tiling.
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

// 64x64 vertical profile LUT (R: top, G: bottom, B: peak).
vec3 hzd_lut(float u, float v) {
#ifdef HAS_HW_CUSTOM_LINEAR
    vec2 uv = (clamp(vec2(u, v), 0.0, 1.0) * 63.0 + 0.5) * (1.0 / 64.0);
    return textureLod(cloud_profile_lut, uv, 0.0).rgb;
#else
    ivec2 c = clamp(ivec2(round(vec2(u, v) * 63.0)), ivec2(0), ivec2(63));
    return texelFetch(cloud_profile_lut, c, 0).rgb;
#endif
}

// Map NDF topType onto LUT axis: 0->0.14 (stratus), 0.5->0.27 (stratocu), 1->table_cu.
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

// Smooth top_taper on raw LUT profile value.
float hzd_finish_gradient(float g, float h) {
    float top_taper = smoothstep(1.0, 0.92, clamp(h, 0.0, 1.0));
    return clamp(g * top_taper, 0.0, 1.0);
}

// Column top altitude driven by coverage.
float hzd_column_top(float bottom_m, float top_m, float cov_t, float h_from_cov) {
    float ref = max(h_from_cov, 0.10);
    float x = clamp(cov_t / ref, 0.0, 1.0);
    return bottom_m + max(top_m - bottom_m, 1.0) * mix(1.0, x, h_from_cov);
}

// Wave-roll heightfield for undulatus asperitas.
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

// 3D cumulonimbus tower and downwind anvil (classic and wide massif variants).
float hzd_cb_envelope(
    float along,
    float across,
    float rad,
    float hs,
    float cb_maturity,
    float cb_massive,
    vec3 wn,
    vec3 tear_n,
    out float out_anvil_share,
    out float out_plume_t,
    out float out_tower_env
) {
    out_anvil_share = 0.0;
    out_plume_t = 0.0;
    out_tower_env = 0.0;
    vec2 rel = vec2(along - 0.28 * rad * hs, across);

    // Blend classic and massive Cb shapes.
    float m_w = smoothstep(0.0, 1.0, cb_massive);
    float m_env = 0.0, m_share = 0.0, m_plume = 0.0, m_tower = 0.0;
    if (m_w > 0.005) {
        // Multi-turret convective core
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

        // Downwind anvil outflow shelf
        float x_shift = along - 0.90 * rad;
        float x_sh = (x_shift >= 0.0) ? (x_shift / (2.65 * rad)) : (x_shift / (1.85 * rad));
        float wing_w = mix(1.55, 2.20, smoothstep(-0.35, 0.45, x_sh));
        float y_sh = across / (rad * wing_w);
        float r_sh = length(vec2(x_sh, y_sh)) + 0.26 * wn.z + 0.24 * (tear_n.x - 0.5);
        m_plume = clamp(r_sh, 0.0, 1.0);

        float shelf_horiz = 1.0 - smoothstep(0.22, 1.05, r_sh);
        float shelf_env = 0.0;
        if (shelf_horiz > 0.002) {
            float wing_t = smoothstep(0.18, 0.85, r_sh);
            float z_bot = mix(0.32, 0.66, wing_t) + 0.05 * (tear_n.y - 0.5);
            float z_top = mix(0.95, 0.88, wing_t) + 0.03 * wn.z;
            float shelf_v = smoothstep(z_bot, z_bot + 0.11, hs)
                * smoothstep(z_top + 0.03, z_top - 0.08, hs);

            float side_zone = smoothstep(0.26, 0.78, r_sh) * smoothstep(0.44, 0.74, hs);
            float tear_field = 0.58 * tear_n.y + 0.42 * tear_n.z;
            float flank_break = mix(1.0, smoothstep(0.26, 0.68, tear_field), 0.82 * side_zone);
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

        float d_tower = length(rel) / (rad * r_t_scale);
        float tower_radial = 1.0 - smoothstep(0.28, 1.16, d_tower);
        float tower_cap = mix(0.46, 0.99, smoothstep(0.0, 0.78, tower_radial));
        float tower_v = smoothstep(0.0, 0.09, hs) * smoothstep(tower_cap + 0.06, tower_cap - 0.14, hs);
        c_tower = tower_radial * tower_v;

        float anvil_env = 0.0;
        if (hs > 0.56) {
            float x_anv = (along >= 0.0) ? (along / (3.15 * rad)) : (along / (1.35 * rad));
            float flare = mix(1.18, 1.66, smoothstep(-0.25, 0.62, x_anv));
            flare = mix(flare, 1.02, smoothstep(0.72, 1.05, x_anv));
            float y_anv = across / (rad * flare);
            float r_anv = length(vec2(x_anv, y_anv)) + 0.34 * wn.z;
            c_plume = clamp(r_anv, 0.0, 1.0);
            float anvil_horiz = 1.0 - smoothstep(0.32, 1.06, r_anv);
            if (anvil_horiz > 0.002) {
                float z_bot = mix(0.60, 0.78, smoothstep(0.12, 0.94, c_plume)) + 0.045 * wn.z;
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
    float anvil_share, plume_t, tower_env;
    float cb_env = hzd_cb_envelope(
        along, across, rad, hs, cb_maturity, cb_massive, wn, tear_n,
        anvil_share, plume_t, tower_env
    );
    if (cb_env <= 0.005) return 0.0;

    out_anvil_share = anvil_share;
    out_plume_t = plume_t;
    out_tower_w = clamp(tower_env * cb_maturity, 0.0, 1.0);

    // Sample full-contrast 3D HZD Perlin-Worley (avoid flattening to a constant):
    // Dual-scale domain warp to break 5.2 km noise tiling.
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - wd * (hs * 520.0) - drift
        + wn.yx * (2400.0 * size) + 0.55 * macro_warp;
    float stretch = mix(1.0, mix(2.15, 2.35, cb_massive), anvil_share);
    vec2 q_stretch = q_xz - wd * (dot(q_xz, wd) * (1.0 - 1.0 / stretch));
    float q_y = (h_m - upward + wn.z * (680.0 * size)) * mix(1.0, mix(1.30, 1.55, cb_massive), anvil_share);
    vec3 uvw = vec3(q_stretch.x, q_y, q_stretch.y) / (5200.0 * size);
    vec4 A = textureLod(SAMPLER_CLOUD_DETAIL, uvw, 0.0);
    out_A = A;

    float low_fbm = A.g * 0.625 + A.b * 0.25 + A.a * 0.125;
    float base = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);

    float cov_hi = mix(mix(0.86, 0.78, anvil_share), mix(0.84, 0.58, anvil_share), cb_massive);
    float cov_cb = mix(0.14, cov_hi, smoothstep(0.0, 0.82, cb_env));
    float grad_cb = mix(0.48, 1.0, smoothstep(0.0, 0.66, cb_env));
    float d = hzd_remap01(base * grad_cb, 1.0 - cov_cb, 1.0);
    if (d <= 0.0) return 0.0;

    float fade_k = mix(0.35, 1.0, clamp(hs / 0.14, 0.0, 1.0));
    return clamp(d * fade_k, 0.0, 1.0);
}

// Core coarse HZD dimensional profile at (world_xz, h_m) using pre-fetched NDF & bounds.
// Coarse 3D base density before detail erosion.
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
    out vec4 out_A,
    out float out_h
) {
    out_A = vec4(0.5, 0.7, 0.7, 0.7);
    out_h = 0.0;
    if (h_m <= bottom_m || h_m >= top_m || top_m - bottom_m < 1.0) return 0.0;

    float h = (h_m - bottom_m) / (top_m - bottom_m);
    out_h = h;

    const float floor0 = 17.0 / 64.0;
    float base_lump = 0.075 * (1.0 - 0.55 * clouds_params.low_shape.z);
    float lump_max = 2.0 * base_lump;
    float u_top = hzd_table_type(n.top_type, table_cu);
    float u_bot = clamp(n.bottom_type, 0.0, 1.0);
    float v_top = floor0 + clamp(h, 0.0, 1.0) * (1.0 - floor0);
    float top_v = hzd_lut(u_top, v_top).r;
    if (top_v <= 0.001) return 0.0;

    float v_bot_max = floor0 + clamp(h + lump_max, 0.0, 1.0) * (1.0 - floor0);
    float bot_max = hzd_lut(u_bot, v_bot_max).g;
    if (bot_max <= 0.001) return 0.0;

    float pk0 = hzd_lut(u_top, u_bot).b;
    float inv_pk = top_v / max(pk0, 0.05);
    if (hzd_finish_gradient(clamp(inv_pk * bot_max, 0.0, 1.0), h) <= 0.002) {
        return 0.0;
    }

    float cloud_top_offset = mix(420.0, 620.0, clouds_params.convection.w * 6.0);
    vec2 drift = clouds_wind * world_age;
    float upward = 0.10 * length(drift);
    vec2 q_xz = world_xz - clouds_wind_dir * (h * cloud_top_offset) - drift + n.warp_xz;
    vec3 q_shape = vec3(q_xz.x, h_m - upward, q_xz.y);

    vec3 uvw_shape = q_shape / (5200.0 * size);
    vec4 A = textureLod(SAMPLER_CLOUD_DETAIL, uvw_shape, 0.0);
    out_A = A;

    // Band-limit un-mipped colortex7 Worley octaves beyond 16 km toward octave means (0.695 / 0.618).
    float w_a = 1.0 - smoothstep(16000.0, 34000.0, ray_dist);
    float w_b = 1.0 - smoothstep(22000.0, 48000.0, ray_dist);
    float w_g = 1.0 - smoothstep(28000.0, 62000.0, ray_dist);
    float w_r = 1.0 - 0.72 * smoothstep(32000.0, 82000.0, ray_dist);

    float lump = clamp(base_lump * ((A.g - 0.695) / 0.105) * w_g, 0.0, lump_max);
    float v_bot = floor0 + clamp(h + lump, 0.0, 1.0) * (1.0 - floor0);
    float bot_v = hzd_lut(u_bot, v_bot).g;
    float gradient = hzd_finish_gradient(clamp(inv_pk * bot_v, 0.0, 1.0), h);
    if (gradient <= 0.002) return 0.0;

    float low_fbm = mix(0.695, A.g, w_g) * 0.625
        + mix(0.695, A.b, w_b) * 0.25
        + mix(0.695, A.a, w_a) * 0.125;
    float base_raw = hzd_remap01(A.r, -(1.0 - low_fbm), 1.0);
    float base = mix(0.618, base_raw, w_r);

    // Coverage remap; suppress isolated low-coverage puffs beyond 8..26 km.
    float fractus_boost = clamp(clouds_unpack_morph_3d(clouds_params).w * CLOUDS_FRACTUS_STRENGTH, 0.0, 1.0);
    float far_clean = smoothstep(8000.0, 26000.0, ray_dist)
        * (1.0 - smoothstep(0.15, 0.55, clouds_params.low_shape.z))
        * (1.0 - smoothstep(0.15, 0.55, fractus_boost));
    float cov_use = mix(cov, cov * smoothstep(0.14, 0.32, cov), 0.90 * far_clean);
    float d = hzd_remap01(base * gradient, 1.0 - cov_use, 1.0);
    if (d <= 0.0) return 0.0;

    float fade_k = mix(0.35, 1.0, clamp(h / 0.18, 0.0, 1.0));
    return clamp(d * fade_k, 0.0, 1.0);
}

// Convex adiabatic liquid-water-content curve (bounded <= 0.95).
float cloud_lwc_from_density(float d, float h, float regime_lwc) {
    float adiabatic = mix(0.28, 0.95, smoothstep(0.0, 0.68, h));
    return d * (0.38 + 0.62 * d) * adiabatic * regime_lwc;
}

// Tropospheric cloud density:
//   detail_mode = -1: empty-space probe (no detail noise)
//   detail_mode =  0: macro base + mean erosion (cache and sun taps)
//   detail_mode =  1: macro base + detail noise (primary raymarch)
//   cb_cache        : hoisted Cb cell (w == 0 skips Cb when cb_is_cached is true)
float n3_density_world_cb(vec2 world_xz, CloudNdf n, float h_m, float ray_dist, int detail_mode, vec4 cb_cache, bool cb_is_cached) {
    float max_depth = troposphere_max_depth();
    if (h_m <= 0.0 || h_m >= max_depth) return 0.0;

    float layer_span = troposphere_layer_span();
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    vec4 morph_3d = clouds_unpack_morph_3d(clouds_params);
    float asperitas = morph_3d.x;
    float cb_massive = morph_3d.y;
    float fractus_boost = clamp(
        morph_3d.w * CLOUDS_FRACTUS_STRENGTH + max0(CLOUDS_FRACTUS_STRENGTH - 1.0) * 0.45,
        0.0, 1.8
    );

    float bottom_m = n.min_h * layer_span;
    float base_top_m = n.max_h * layer_span;
    float cov_eff = n.coverage;
    float top_m = hzd_column_top(bottom_m, base_top_m, cov_eff, n.h_from_cov);

    float P = 0.0;
    float h = 0.0;
    vec4 A = vec4(0.5);
    float table_cu = n.table_cu;

    // Wave-rolled ceiling relief for asperitas.
    if (asperitas > 0.01 && cov_eff > 0.085) {
        float wave = hzd_asperitas_wave(world_xz, size);
            bottom_m = max(bottom_m + asperitas * mix(80.0, 680.0, wave), 40.0);
        top_m = max(top_m, bottom_m + 950.0);
        n.bottom_type = mix(n.bottom_type, 0.22, 0.65 * asperitas);
    }

    if (cov_eff > 0.085 && h_m < top_m) {
        P = hzd_coarse_eval(world_xz, h_m, bottom_m, top_m, cov_eff, n, table_cu, size, ray_dist, A, h);
    }

    // Sparse cumulonimbus cell
    float anvil = (cb_cache.w != 0.0) ? clouds_params.convection.y : 0.0;
    float anvil_band = 0.0;
    float anvil_plume_t = 0.0;
    float cb_tower_w = 0.0;
    float cb_dom_w = 0.0;
    if (anvil > 0.02 && !(detail_mode == 0 && h_m < layer_span && P > 0.38)) {
        vec4 cb = cb_is_cached
            ? clouds_storm_cell_from_cache(world_xz, cb_cache, size)
            : clouds_storm_cell(world_xz, anvil, size);
        if (cb.w > 0.005) {
            float a_share, p_t, t_w;
            vec4 cb_A;
            float P_cb = hzd_cb_incus_coarse(
                world_xz, cb, h_m, n.min_h * layer_span, max_depth, anvil, size,
                cb_massive, n.warp_xz, a_share, p_t, t_w, cb_A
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

    if (P <= 0.004) return 0.0;
    if (detail_mode == -1) return P;

    float base_type = clouds_unpack_optics_detail(clouds_params).x;
    float stratus = clouds_params.low_shape.z;
    float morph_erosion_mul = mix(1.0, 1.38, fractus_boost)
        * mix(1.0, 0.78, asperitas * (1.0 - smoothstep(0.08, 0.36, h)));

    // Base detail type T: wispy undersides/stratiform -> billowy cauliflower cumulus domes
    float type_billow = mix(0.45, 1.0, smoothstep(0.22, 0.58, n.top_type));
    float T = base_type * type_billow * smoothstep(0.04, 0.30, h)
            * mix(0.45, 1.0, smoothstep(0.05, 0.42, P));
    T = mix(T, 0.94, cb_tower_w * smoothstep(0.10, 0.35, h));
    T = mix(T, 0.06, anvil_band);

    float d = P;
    if (detail_mode >= 1) {
        float crisp = smoothstep(0.22, 0.70, h);

        T = mix(T * 0.45, mix(T, 1.0, 0.35 * type_billow), crisp);
        T = mix(T, 0.94, cb_tower_w * smoothstep(0.10, 0.35, h));
        T = mix(T, 0.06, anvil_band);
        // Preserve erosion on anvil rims; soften on fair-weather cumulus flanks.
        float edge_e_mul = mix(mix(1.00, 1.18, fractus_boost), 0.86, crisp);
        edge_e_mul = mix(edge_e_mul, mix(1.26, 0.95, P), anvil_band);

        // Detail erosion (colortex6, ~460 m tile) with dual-scale anti-tiling warp.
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

    // Adiabatic LWC with Cb tower precipitation and anvil ice taper.
    float cb_atten = mix(1.0, 0.35, cb_dom_w);
    float regime_lwc = mix(cb_atten, mix(0.32, 0.14, anvil_plume_t), anvil_band);
    float lwc = cloud_lwc_from_density(d, h, regime_lwc);

    if (detail_mode >= 1 && ray_dist > 0.0 && ray_dist < 60.0) {
        lwc *= mix(0.25, 1.0, clamp((ray_dist - 10.0) / 50.0, 0.0, 1.0));
    }
    return lwc;
}

float n3_density_world(vec2 world_xz, float h_m, float ray_dist, bool with_detail) {
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf(world_xz, hzd_shape);
    return n3_density_world_cb(world_xz, n, h_m, ray_dist, with_detail ? 1 : 0, vec4(0.0, 0.0, 0.0, -1.0), false);
}

// Two-height column density pair sharing one NDF evaluation.
float sample_cloud_density_profile_pair_cached(vec2 world_xz, float h0, float h1, vec3 zone_hft, vec4 cb_cache) {
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    return n3_density_world_cb(world_xz, n, h0, 2000.0, 0, cb_cache, true)
         + n3_density_world_cb(world_xz, n, h1, 2000.0, 0, cb_cache, true);
}

// Fast conservative 1-fetch 3D empty check (tests footprint + conservative LUT upper ceiling).
// Uses hoisted cb_cache when cb_is_cached is true.
bool cloud_column_is_empty_impl(vec3 pos, vec4 cb_cache, bool cb_is_cached) {
    float h = troposphere_height(pos);
    float active_depth = troposphere_scatter_depth();
    if (h <= 0.0 || h >= active_depth) return true;
    float spatial_mix = clamp01(clouds_params.convection.z);
    // Completely clear / upper-layers-only days have strictly 0 lower volumetric clouds
    if (clouds_params.low_shape.y <= 0.001 && spatial_mix <= 0.001 && clouds_params.convection.y <= 0.02) return true;
    float layer_span = troposphere_layer_span();
    if (cb_cache.w != 0.0 && clouds_params.convection.y > 0.02) {
        vec2 wxz = troposphere_world_xz(pos);
        if (h < layer_span + 60.0 && sample_cloud_weather_world(wxz).x > 0.085) {
            return false;
        }
        float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
        vec4 cb = cb_is_cached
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

bool cloud_column_is_empty_cb(vec3 pos, vec4 cb_cache) {
    return cloud_column_is_empty_impl(pos, cb_cache, true);
}

bool cloud_column_is_empty(vec3 pos) {
    return cloud_column_is_empty_impl(pos, vec4(0.0, 0.0, 0.0, -1.0), false);
}

vec4 cloud_cb_cache_nearby(vec3 pos, float extra_pad_m) {
    float anvil = clouds_params.convection.y;
    if (anvil <= 0.02) return vec4(0.0);
    return clouds_storm_cell_cache(
        troposphere_world_xz(pos), anvil, max(CLOUDS_VOLUMETRIC_SIZE, 0.25), extra_pad_m
    );
}

// Macro 3D density with hoisted zone_hft and cb_cache.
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
    return n3_density_world_cb(world_xz, n, h, 2000.0, 0, cb_cache, true);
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

// Macro density (detail_mode = 0) for bounce steps and sun marches.
float sample_cloud_macro_density_cached(vec3 pos, float dist_abs, vec3 zone_hft, vec4 cb_cache) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
    vec2 world_xz = troposphere_world_xz(pos);
    vec2 w = sample_cloud_weather_world(world_xz);
    if (w.x <= 0.085 && cb_cache.w == 0.0) return 0.0;
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    return n3_density_world_cb(world_xz, n, h, max(dist_abs, 2000.0), 0, cb_cache, true);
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

float cloud_view_density_mode_cached(vec3 pos, float t, float cam_dist, int view_mode, vec3 zone_hft, vec4 cb_cache) {
    const float limit = CLOUDS_VOLUMETRIC_DISTANCE;
    float fade = 1.0 - smoothstep(0.58 * limit, limit, t);
    if (fade <= 0.0) return 0.0;
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
    vec2 world_xz = troposphere_world_xz(pos);
#if defined PROGRAM_DEFERRED0
    return n3_density_world(world_xz, h, 4000.0, false) * fade;
#elif defined PROGRAM_PREPARE1
    return n3_density_world(world_xz, h, 3000.0, false) * fade;
#else
    vec2 w = sample_cloud_weather_world(world_xz);
    vec4 hzd_shape = clouds_unpack_hzd_shape(clouds_params);
    CloudNdf n = sample_cloud_ndf_with_zone(world_xz, w, hzd_shape, zone_hft);
    bool in_range = cam_dist > 0.0 && cam_dist < 28000.0;
    int mode = (view_mode < 0) ? -1 : (in_range ? view_mode : 0);
    return n3_density_world_cb(world_xz, n, h, cam_dist > 0.0 ? cam_dist : 2000.0, mode, cb_cache, true) * fade;
#endif
}

float cloud_view_density(vec3 pos, float t, float cam_dist) {
    const float limit = CLOUDS_VOLUMETRIC_DISTANCE;
    float fade = 1.0 - smoothstep(0.58 * limit, limit, t);
    if (fade <= 0.0) return 0.0;
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
    vec2 world_xz = troposphere_world_xz(pos);
    bool in_range = cam_dist > 0.0 && cam_dist < 28000.0;
    return n3_density_world(world_xz, h, cam_dist > 0.0 ? cam_dist : 2000.0, in_range) * fade;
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
