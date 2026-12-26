#if !defined INCLUDE_SKY_CLOUDS_UPPER_DENSITY
#define INCLUDE_SKY_CLOUDS_UPPER_DENSITY

// Shared fast, texture-driven density & top-down solar transmittance for the
// mid-tropospheric (~5 km altocumulus/altostratus) and high-tropospheric
// (~8.5 km cirrus/cirrostratus/cirrocumulus) layers.
//
// Zero atmosphere-LUT uniform dependencies so this header can be included
// directly by cloud_scatter.csh, cloud_shadows.glsl, troposphere.glsl,
// altocumulus.glsl, cirrus.glsl, and tools/offline/clouds_pt.comp.
//
// Uses only hardware-bilinear textureLod(noisetex, ..., 0.0).rga (never white-
// noise noisetex.b, never implicit texture() derivatives in compute shaders,
// and never heavy curl2D hash loops).

#include "/include/sky/clouds/constants.glsl"
#include "/include/sky/clouds/parameters.glsl"
#include "/include/utility/geometry.glsl"

vec2 upper_clouds_mid_amounts() {
#ifdef CLOUDS_CIRRUS
    vec2 mid = clouds_unpack_mid_wave(clouds_params).xy;
    return vec2(mid.x * CLOUDS_CIRROCUMULUS_COVERAGE, mid.y * CLOUDS_CIRRUS_COVERAGE);
#else
    return vec2(0.0);
#endif
}

// Returns vec4(cirrus_cov, cirrocumulus_cov, uncinus_flag, cirrostratus_veil)
vec4 upper_clouds_high_amounts() {
#ifdef CLOUDS_CIRRUS
    vec2 ice = clouds_unpack_org_ice(clouds_params).zw;
    return vec4(
        clouds_params.high_and_rays.x,
        clouds_params.high_and_rays.y,
        ice.x,
        ice.y * CLOUDS_CIRRUS_COVERAGE
    );
#else
    return vec4(0.0);
#endif
}

bool upper_clouds_mid_active(vec2 mid_amt) {
    return (mid_amt.x > eps) || (mid_amt.y > eps);
}

bool upper_clouds_high_active(vec4 high_amt) {
    return (high_amt.x > eps) || (high_amt.y > eps) || (high_amt.w > eps);
}

bool upper_clouds_active() {
#ifdef CLOUDS_CIRRUS
    return upper_clouds_mid_active(upper_clouds_mid_amounts())
        || upper_clouds_high_active(upper_clouds_high_amounts());
#else
    return false;
#endif
}

// Mid-tropospheric (~5 km) vertical optical depth tau_vert at world_xz (atmospheric metres).
// Physical calibration:
//   - Altocumulus puffs  : peak vertical tau ~ 0.55 .. 1.55 (20..60% zenith sun transmission)
//   - Altostratus veil   : peak vertical tau ~ 0.70 .. 1.85 (15..50% zenith sun transmission)
float upper_mid_tau_vert(vec2 world_xz, vec2 mid_amt, out float out_as_share) {
    out_as_share = 0.0;
    float ac_amt = mid_amt.x;
    float as_amt = mid_amt.y;
    if (ac_amt <= eps && as_amt <= eps) return 0.0;

    const float wind_angle = (CLOUDS_CIRRUS_WIND_ANGLE - 18.0) * degree;
    const vec2 wind_dir = vec2(cos(wind_angle), sin(wind_angle));
    const vec2 wind_vel = (0.65 * CLOUDS_CIRRUS_WIND_SPEED) * wind_dir;

    vec2 coord = world_xz + wind_vel * world_age;
    vec2 along = wind_dir * dot(coord, wind_dir);
    vec2 across = coord - along;

    // Regional patch mask (~35 km drifting sheets with clean clear-sky windows)
    vec3 macro = textureLod(noisetex, coord * 0.0000018 + 0.19, 0.0).rga;
    vec2 warp = macro.rg - vec2(0.5, 0.43);

    float tau_ac = 0.0;
    if (ac_amt > eps) {
        float patch_mask = smoothstep(0.42, 0.78, macro.z + 0.22 * (ac_amt - 0.45));
        if (patch_mask > eps) {
            vec2 wave_uv = (0.45 * across + 1.25 * along) * 0.000013 + 0.045 * warp;
            vec3 w1 = textureLod(noisetex, wave_uv, 0.0).rga;
            vec2 cell_uv = (0.70 * across + 1.15 * along) * 0.000032 + 0.028 * (w1.rg - vec2(0.5, 0.43));
            vec3 w2 = textureLod(noisetex, cell_uv, 0.0).rga;
            const mat2 rot41 = mat2(0.7547, -0.6561, 0.6561, 0.7547);
            float w3 = textureLod(noisetex, (rot41 * coord) * 0.000052 + 0.016 * (w2.rg - vec2(0.5, 0.43)), 0.0).a;

            float puffs = 0.52 * w1.z + 0.34 * w2.z + 0.14 * w3;
            float core_cluster = smoothstep(0.62, 0.90, macro.z) * ac_amt;
            float seam = abs(w2.r - 0.5) * 0.14 + abs(w2.g - 0.43) * 0.08;
            float cells = puffs - seam * mix(1.0, 0.45, core_cluster);

            float thresh = mix(0.64, 0.48, ac_amt) - 0.03 * core_cluster;
            float d_ac = smoothstep(thresh, thresh + 0.24, cells)
                * patch_mask * (0.50 + 0.50 * ac_amt);
            tau_ac = 1.50 * d_ac;
        }
    }

    float tau_as = 0.0;
    if (as_amt > eps) {
        vec2 veil_uv = (0.65 * across + 1.15 * along) * 0.0000055 + 0.06 * warp;
        float v1 = textureLod(noisetex, veil_uv + 0.37, 0.0).r;
        float v2 = textureLod(noisetex, veil_uv * 2.6 + 0.11, 0.0).g;
        float sheet = smoothstep(0.24, 0.80, 0.68 * v1 + 0.32 * v2);
        float env = smoothstep(0.18, 0.70, macro.z + 0.28 * as_amt);
        tau_as = 1.65 * as_amt * sheet * env;
    }

    float tau_mid = tau_ac + tau_as * (1.0 - 0.35 * clamp01(tau_ac));
    out_as_share = (tau_mid > 1e-5) ? clamp01(tau_as / tau_mid) : 0.0;
    return tau_mid;
}

// High-tropospheric (~8.5 km) vertical optical depth tau_vert at world_xz (atmospheric metres).
// Physical calibration (default CLOUDS_CIRRUS_DENSITY = 0.50):
//   - Cirrus / uncinus filaments : vertical tau ~ 0.08 .. 0.30 (75..92% zenith sun transmission)
//   - Cirrostratus ice veil      : vertical tau ~ 0.25 .. 0.65 (50..75% zenith sun transmission)
//   - Cirrocumulus ice tufts     : vertical tau ~ 0.12 .. 0.45
float upper_high_tau_vert(vec2 world_xz, vec4 high_amt, out float out_veil_share) {
    out_veil_share = 0.0;
    float ci_amt = high_amt.x;
    float cc_amt = high_amt.y;
    float uncinus = high_amt.z;
    float veil_amt = high_amt.w;
    if (ci_amt <= eps && cc_amt <= eps && veil_amt <= eps) return 0.0;

    const float wind_angle = CLOUDS_CIRRUS_WIND_ANGLE * degree;
    const vec2 wind_dir = vec2(cos(wind_angle), sin(wind_angle));
    const vec2 wind_vel = CLOUDS_CIRRUS_WIND_SPEED * wind_dir;

    vec2 coord = world_xz + wind_vel * world_age;
    // Fast zero-hash domain flow from smooth noisetex.rga (replaces 3x curl2D = 12 hashes!)
    vec3 flow0 = textureLod(noisetex, coord * 0.0000014 + vec2(0.11, 0.27), 0.0).rga;
    vec2 flow1 = textureLod(noisetex, coord * 0.0000048 + 0.08 * (flow0.rg - 0.5), 0.0).rg;
    vec2 shear = (flow0.rg - vec2(0.5, 0.43)) * 0.72 + (flow1 - vec2(0.5, 0.43)) * 0.38;

    float ci_density_scale = CLOUDS_CIRRUS_DENSITY * 2.0; // 1.0 at default 0.50
    float tau_ci = 0.0;
    float tau_veil = 0.0;

    if (ci_amt > eps || veil_amt > eps) {
        vec2 streak_coord = coord - (0.58 + 0.24 * uncinus) * wind_dir * dot(coord, wind_dir);
        float curl_k = CLOUDS_CIRRUS_CURL_STRENGTH * (1.0 + 0.55 * uncinus);
        vec2 base_uv = (0.0000024 / max(CLOUDS_CIRRUS_SIZE, 0.1)) * streak_coord + (0.095 * curl_k) * shear;

        if (ci_amt > eps) {
            vec3 c0 = textureLod(noisetex, base_uv, 0.0).rga;
            vec3 c1 = textureLod(noisetex, base_uv * 2.65 + (0.14 * curl_k) * (c0.rg - 0.5) + vec2(0.17, 0.53), 0.0).rga;
            float f2 = textureLod(noisetex, base_uv * 6.4 + (0.22 * curl_k) * (c1.rg - 0.5), 0.0).r;

            // Long wispy mares'-tail ribbons carved with fine fibrous striations
            float macro_ci = 0.65 * c0.r + 0.35 * c1.r;
            float cov_gate = linear_step(0.64 - 0.56 * ci_amt, 0.96, macro_ci);
            float fibre = cov_gate - (0.26 * c1.z + 0.16 * f2) * (1.0 - 0.35 * cov_gate);
            float d_ci = sqr(max0(fibre)) * smoothstep(0.0, 0.08, ci_amt);
            tau_ci = 0.34 * d_ci * ci_density_scale;
        }

        if (veil_amt > eps) {
            float v_macro = flow0.z;
            float v_fibre = textureLod(noisetex, base_uv * 1.85 + vec2(0.31, 0.13), 0.0).g;
            float veil = veil_amt * smoothstep(0.24, 0.78, v_macro) * (0.68 + 0.64 * v_fibre);
            tau_veil = 0.58 * veil * ci_density_scale;
        }
    }

    float tau_cc = 0.0;
    if (cc_amt > eps) {
        vec2 p = coord / max(CLOUDS_CIRROCUMULUS_SIZE, 0.1);
        vec3 ice = textureLod(noisetex, 0.0000026 * p + 0.25, 0.0).rga;
        float coverage = linear_step(0.245, 0.415, cc_amt * ice.z);
        if (coverage > 0.0) {
            vec2 trail = p - 0.61 * wind_dir * dot(p, wind_dir);
            vec2 flow = (0.11 * (ice.rg - vec2(0.5, 0.43)) + 0.055 * shear)
                * CLOUDS_CIRROCUMULUS_CURL_STRENGTH;
            vec3 band = textureLod(noisetex, 0.000022 * trail + flow, 0.0).rga;
            vec2 bend = flow * 2.4 + 0.075 * CLOUDS_CIRROCUMULUS_CURL_STRENGTH
                * (band.rg - vec2(0.5, 0.43));
            vec3 tufts = textureLod(noisetex, 0.000079 * trail + bend, 0.0).rga;
            float fine = textureLod(noisetex, 0.00019 * trail + 2.0 * bend, 0.0).g;
            float body = coverage * 0.66 - 0.28 + 0.85 * (band.r - 0.5)
                + 0.70 * (band.z - 0.535);
            float detail = 0.64 * (tufts.z - 0.535) + 0.39 * (tufts.g - 0.43)
                + 0.21 * (fine - 0.43);
            float ice_c = max0(body + CLOUDS_CIRROCUMULUS_DETAIL_STRENGTH * detail);
            tau_cc = 0.42 * coverage * sqr(ice_c) * CLOUDS_CIRROCUMULUS_DENSITY;
        }
    }

    float tau_high = tau_ci + tau_veil + tau_cc;
    out_veil_share = (tau_high > 1e-5) ? clamp01(tau_veil / tau_high) : 0.0;
    return tau_high;
}

// Top-down solar transmittance of the high (~8.5 km) cirrus/cirrostratus/cirrocumulus deck
// evaluated from planet-centered position planet_pos (camera at xz=0) along +light_dir.
float upper_high_sun_transmittance(vec3 planet_pos, vec3 light_dir) {
#ifdef CLOUDS_CIRRUS
    vec4 high_amt = upper_clouds_high_amounts();
    if (!upper_clouds_high_active(high_amt) || light_dir.y <= -0.02) return 1.0;
    float r = length(planet_pos);
    if (r >= clouds_cirrus_radius - 50.0) return 1.0;
    vec2 hit_t = intersect_sphere(planet_pos, light_dir, clouds_cirrus_radius);
    if (hit_t.y <= 0.0) return 1.0;
    vec3 p_hi = planet_pos + light_dir * hit_t.y;
    float mu_hi = dot(p_hi, light_dir) * inversesqrt(dot(p_hi, p_hi));
    float slant = min(rcp(max(mu_hi, 0.0) + 0.09), 7.5);
    float dummy_veil;
    float tau_v = upper_high_tau_vert(p_hi.xz + camera_world_xz() * CLOUDS_SCALE, high_amt, dummy_veil);
    return exp(-tau_v * slant);
#else
    return 1.0;
#endif
}

// Combined top-down solar transmittance through mid (~5 km) + high (~8.5 km) upper decks
// from planet-centered position planet_pos (camera at xz=0) along +light_dir.
float upper_cloud_sun_transmittance(vec3 planet_pos, vec3 light_dir) {
#ifdef CLOUDS_CIRRUS
    vec2 mid_amt = upper_clouds_mid_amounts();
    vec4 high_amt = upper_clouds_high_amounts();
    bool has_mid = upper_clouds_mid_active(mid_amt);
    bool has_high = upper_clouds_high_active(high_amt);
    if ((!has_mid && !has_high) || light_dir.y <= -0.02) return 1.0;

    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    float r = length(planet_pos);
    float tau_total = 0.0;

    if (has_mid && r < clouds_altocumulus_radius - 50.0) {
        vec2 tm = intersect_sphere(planet_pos, light_dir, clouds_altocumulus_radius);
        if (tm.y > 0.0) {
            vec3 p_mid = planet_pos + light_dir * tm.y;
            float mu_m = dot(p_mid, light_dir) * inversesqrt(dot(p_mid, p_mid));
            float slant_m = min(rcp(max(mu_m, 0.0) + 0.11), 6.5);
            float dummy_as;
            tau_total += upper_mid_tau_vert(p_mid.xz + cam_xz, mid_amt, dummy_as) * slant_m;
        }
    }
    if (has_high && r < clouds_cirrus_radius - 50.0) {
        vec2 th = intersect_sphere(planet_pos, light_dir, clouds_cirrus_radius);
        if (th.y > 0.0) {
            vec3 p_hi = planet_pos + light_dir * th.y;
            float mu_h = dot(p_hi, light_dir) * inversesqrt(dot(p_hi, p_hi));
            float slant_h = min(rcp(max(mu_h, 0.0) + 0.09), 7.5);
            float dummy_v;
            tau_total += upper_high_tau_vert(p_hi.xz + cam_xz, high_amt, dummy_v) * slant_h;
        }
    }
    return exp(-tau_total);
#else
    return 1.0;
#endif
}

// World-XZ variant for cloud_scatter.csh (where world_xz is already in world atmospheric metres
// and alt_m is altitude above planet_radius in metres), using exact curved-Earth sphere intersections
// matching upper_cloud_sun_transmittance().
float upper_cloud_sun_transmittance_world(vec2 world_xz, float alt_m, vec3 light_dir) {
#ifdef CLOUDS_CIRRUS
    vec2 mid_amt = upper_clouds_mid_amounts();
    vec4 high_amt = upper_clouds_high_amounts();
    bool has_mid = upper_clouds_mid_active(mid_amt);
    bool has_high = upper_clouds_high_active(high_amt);
    if ((!has_mid && !has_high) || light_dir.y <= -0.02) return 1.0;

    vec3 p0 = vec3(0.0, planet_radius + alt_m, 0.0);
    float tau_total = 0.0;
    if (has_mid && alt_m < clouds_altocumulus_altitude - 50.0) {
        vec2 tm = intersect_sphere(p0, light_dir, clouds_altocumulus_radius);
        if (tm.y > 0.0) {
            vec3 p_mid = p0 + light_dir * tm.y;
            float mu_m = dot(p_mid, light_dir) * inversesqrt(dot(p_mid, p_mid));
            float slant_m = min(rcp(max(mu_m, 0.0) + 0.11), 6.5);
            float dummy_as;
            tau_total += upper_mid_tau_vert(world_xz + p_mid.xz, mid_amt, dummy_as) * slant_m;
        }
    }
    if (has_high && alt_m < CLOUDS_CIRRUS_ALTITUDE - 50.0) {
        vec2 th = intersect_sphere(p0, light_dir, clouds_cirrus_radius);
        if (th.y > 0.0) {
            vec3 p_hi = p0 + light_dir * th.y;
            float mu_h = dot(p_hi, light_dir) * inversesqrt(dot(p_hi, p_hi));
            float slant_h = min(rcp(max(mu_h, 0.0) + 0.09), 7.5);
            float dummy_v;
            tau_total += upper_high_tau_vert(world_xz + p_hi.xz, high_amt, dummy_v) * slant_h;
        }
    }
    return exp(-tau_total);
#else
    return 1.0;
#endif
}

#endif // INCLUDE_SKY_CLOUDS_UPPER_DENSITY
