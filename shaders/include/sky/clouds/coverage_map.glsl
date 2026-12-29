#if !defined INCLUDE_SKY_CLOUDS_COVERAGE_MAP
#define INCLUDE_SKY_CLOUDS_COVERAGE_MAP

// Guerrilla HZD / Nubis 2017 NDF weather map (1:1 N17 recipe + W2 post-gate biases),
// cached in colortex8.ba across four 256^2 world-grid-snapped clipmap levels
// (64 m / 160 m / 400 m / 1024 m pitch -> +/-127 km, zero camera-motion drift).
//
// Channels stored in colortex8.zw (16-bit UNORM, hardware bilinear filtered):
//   .x (colortex8.z) = coverage [0, 1] : N17 Perlin / Perlin-Worley * synoptic gate + W2 post-gate bias
//   .y (colortex8.w) = topType  [0, 1] : N17 low-frequency type cells + W2 typeBias
//                                        (mapped via hzd_table_type 0.14 / 0.27 / table_cu in density.glsl)

const vec4 coverage_pitch = vec4(64.0, 160.0, 400.0, 1024.0);

#include "base.glsl"

uint cf_hash_u(ivec2 p, uint salt) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u + salt * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

vec2 cf_hash2(ivec2 p, uint salt) {
    uint h1 = cf_hash_u(p, salt);
    uint h2 = cf_hash_u(p, h1 ^ 0x9e3779b9u);
    return vec2(float(h1), float(h2)) * (1.0 / 4294967295.0);
}

// Branchless 8-direction unit Perlin gradient dot (0 arrays, 0 scratch spill, 0 cos/sin!)
float cf_grad_dot(ivec2 p, vec2 f, uint salt) {
    uint h = cf_hash_u(p, salt);
    float u = ((h & 2u) == 0u) ? f.x : f.y;
    float v = ((h & 2u) == 0u) ? f.y : f.x;
    float su = ((h & 1u) == 0u) ? u : -u;
    float sv = ((h & 4u) == 0u) ? v : -v;
    return ((h & 8u) == 0u) ? su : (0.70710678 * (su + sv));
}

// Smooth C2 quintic 2D Perlin gradient noise in [-0.7, +0.7], zero axis bias, zero trig/spill
float cf_perlin2(vec2 p, uint salt) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float n00 = cf_grad_dot(i,               f,                  salt);
    float n10 = cf_grad_dot(i + ivec2(1, 0), f - vec2(1.0, 0.0), salt);
    float n01 = cf_grad_dot(i + ivec2(0, 1), f - vec2(0.0, 1.0), salt);
    float n11 = cf_grad_dot(i + ivec2(1, 1), f - vec2(1.0, 1.0), salt);

    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

// Rotated multi-octave Perlin fBm (signed, centered at 0.0)
float cf_pfbm(vec2 p, int octaves, uint salt) {
    const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float sum = 0.0;
    float norm = 0.0;
    float amp = 1.0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * cf_perlin2(p, salt + uint(i) * 19u);
        norm += amp;
        p = rot * p * 2.03 + vec2(17.3, 9.1);
        amp *= 0.5;
    }
    return sum / norm;
}

// 2D Worley F1 distance in cell units (for N17 Perlin-Worley "islands with connective tissue")
float cf_worley2(vec2 p, uint salt) {
    ivec2 c = ivec2(floor(p));
    vec2 f = fract(p);
    float best = 9.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 d = vec2(float(x), float(y)) + cf_hash2(c + ivec2(x, y), salt) - f;
            best = min(best, dot(d, d));
        }
    }
    return sqrt(best);
}

// Sparse solo Cumulonimbus lookup (124 km constant rotated jittered grid, 2x2 exact).
// Places 1 monumental titan at ~20-77 km median 51 km while pushing neighbors to ~90-124 km
// (no repeating row of clones, zero 2x2 boundary clipping up to 84 km, zero phase shear).
// extra_pad_m expands the bounding box for ray/sun-ray hoisting (0.0 for exact evaluation).
// Returns vec4(along_m, across_m, core_radius_m, cell_act):
//   cell_act == 0.0 when outside every active Cb bounding envelope.
vec4 clouds_storm_cell_padded(vec2 world_xz, float anvil, float size, float extra_pad_m) {
    const float CB_CELL_PITCH = 124000.0;
    const mat2 cb_rot = mat2(0.8746197, -0.4848096, 0.4848096, 0.8746197);
    vec2 adv = world_xz - 0.5 * clouds_wind * world_age;
    float pitch = CB_CELL_PITCH * size;
    vec2 gp = (cb_rot * adv) / pitch + vec2(0.45, 0.45);
    ivec2 base = ivec2(floor(gp - 0.5));

    vec2 wd_r = cb_rot * clouds_wind_dir;
    vec2 sd_r = cb_rot * vec2(clouds_wind_dir.y, -clouds_wind_dir.x);
    vec4 morph_3d = clouds_unpack_morph_3d(clouds_params);
    float w_cbm = morph_3d.y;
    float w_std = 1.0 - w_cbm;
    float max_r = mix(mix(0.65, 0.94, clamp01(anvil)), 0.94, w_cbm);
    float warp_pad = (3800.0 + 700.0 * w_cbm) * size + extra_pad_m;
    float along_lo_k = mix(1.85, 2.35, w_cbm);
    float along_hi_k = mix(3.65, 4.25, w_cbm);
    float across_hi_k = mix(2.15, 2.85, w_cbm);

    vec4 best = vec4(0.0);
    float best_d2 = 1e9;
    for (int idx = 0; idx < 4; ++idx) {
        ivec2 c = base + ivec2(idx & 1, idx >> 1);
        uint h0 = cf_hash_u(c, 8231u);
        float r_sp = float(h0 & 65535u) * (1.0 / 65535.0);
        if (r_sp >= max_r) continue;
        float cell_act = smoothstep(max_r, max_r - 0.14, r_sp);

        uint h1 = cf_hash_u(c, 8243u);
        vec2 j = 0.32 + 0.36 * (vec2(float(h1 & 65535u), float(h1 >> 16u)) * (1.0 / 65535.0));
        vec2 dr = (gp - (vec2(c) + j)) * pitch;
        float r_u = float(h0 >> 16u) * (1.0 / 65535.0);
        // Isolated Cb keeps its calibrated footprint; D2 Massive Cb is ~35% wider horizontally.
        float rad_std = mix(6800.0, 9600.0, r_u);
        float rad_cbm = mix(11800.0, 14800.0, r_u);
        float rad = (w_std * rad_std + w_cbm * rad_cbm) * size;

        float along = dot(dr, wd_r);
        float across = dot(dr, sd_r);
        if (along < -(along_lo_k * rad + warp_pad) || along > (along_hi_k * rad + warp_pad)
            || abs(across) > (across_hi_k * rad + warp_pad)) {
            continue;
        }
        vec2 q = vec2((along - 0.85 * rad) / (2.75 * rad), across / (1.85 * rad));
        float d2 = dot(q, q);
        if (d2 < best_d2) {
            best_d2 = d2;
            best = vec4(along, across, rad, cell_act);
        }
    }
    return best;
}

vec4 clouds_storm_cell(vec2 world_xz, float anvil, float size) {
    return clouds_storm_cell_padded(world_xz, anvil, size, 0.0);
}

// Hoisted sparse Cb cell cache for a 2.4 km ray stride + 5.2 km sun ray:
// Stores vec4(center_along, center_across, core_radius_m, cell_act) in wind coordinates,
// reducing ~200 4-cell hash loops per pixel to 2 dot products per sample (100% exact).
vec4 clouds_storm_cell_cache(vec2 world_xz, float anvil, float size, float extra_pad_m) {
    vec4 cb = clouds_storm_cell_padded(world_xz, anvil, size, extra_pad_m);
    if (cb.w <= 0.005) return vec4(0.0);
    vec2 wd = clouds_wind_dir;
    vec2 sd = vec2(wd.y, -wd.x);
    return vec4(dot(world_xz, wd) - cb.x, dot(world_xz, sd) - cb.y, cb.z, cb.w);
}

vec4 clouds_storm_cell_from_cache(vec2 world_xz, vec4 cb_cache, float size) {
    if (cb_cache.w <= 0.005) return vec4(0.0);
    vec2 wd = clouds_wind_dir;
    vec2 sd = vec2(wd.y, -wd.x);
    float along = dot(world_xz, wd) - cb_cache.x;
    float across = dot(world_xz, sd) - cb_cache.y;
    float rad = cb_cache.z;
    vec4 morph_3d = clouds_unpack_morph_3d(clouds_params);
    float w_cbm = morph_3d.y;
    float warp_pad = (3800.0 + 700.0 * w_cbm) * size;
    float along_lo_k = mix(1.85, 2.35, w_cbm);
    float along_hi_k = mix(3.65, 4.25, w_cbm);
    float across_hi_k = mix(2.15, 2.85, w_cbm);
    if (along < -(along_lo_k * rad + warp_pad) || along > (along_hi_k * rad + warp_pad)
        || abs(across) > (across_hi_k * rad + warp_pad)) {
        return vec4(0.0);
    }
    return vec4(along, across, rad, cb_cache.w);
}

// 2D convective base footprint [0..1] for weather map & cloud shadows around each sparse Cb cell.
float clouds_storm_mask(vec2 world_xz) {
    float anvil = clouds_params.convection.y;
    if (anvil <= 0.02) return 0.0;
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);
    vec4 cb = clouds_storm_cell(world_xz, anvil, size);
    if (cb.w <= 0.005) return 0.0;
    vec2 adv = world_xz - 0.5 * clouds_wind * world_age;
    vec2 wn = textureLod(noisetex, adv / (42000.0 * size) + vec2(0.19, 0.73), 0.0).rg - 0.5;
    vec2 rel_w = cb.xy + 2200.0 * size * wn;
    float d = length(rel_w) / max(cb.z * 1.45, 1.0);
    return (1.0 - smoothstep(0.30, 1.15, d)) * cb.w;
}

// Mesoscale ~52 km spatial weather cell grid (rotated 33 deg + organic smooth Perlin warp)
// calibrated for the 100 km cloud draw radius (2-3 broad weather masses across the sky).
// Drifts at 5/3 * clouds_wind (~50 km per Minecraft day at 25 m/s wind) independently of
// individual cloud puff advection, so weather regimes evolve dynamically within a single day
// instead of parking overhead for 3+ days.
// Shared identically between coverage_map.glsl (2D weather field) and density.glsl (3D heights).
// Uses 1 hardware-bilinear noisetex.rg fetch instead of 2 analytic cf_perlin2 (8 hashes) -> -0.7 ms!
const float cloud_zone_drift_scale = 5.0 / 3.0;

vec2 cloud_zone_adv(vec2 world_xz) {
    return world_xz - cloud_zone_drift_scale * clouds_wind * world_age;
}

vec4 cloud_zone_cell_weights(vec2 zone_adv, float size, out ivec2 c00) {
    const mat2 zone_rot = mat2(0.84, -0.54, 0.54, 0.84);
    vec2 zp = (zone_rot * zone_adv) / (52000.0 * size);
    vec2 zw = (textureLod(noisetex, zp * 0.065 + vec2(0.17, 0.43), 0.0).rg - 0.5) * 1.45;
    vec2 zc = zp + 0.34 * zw;
    c00 = ivec2(floor(zc));
    vec2 f = fract(zc);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return vec4(
        (1.0 - u.x) * (1.0 - u.y),
        u.x * (1.0 - u.y),
        (1.0 - u.x) * u.y,
        u.x * u.y
    );
}

// Corner archetype selector for mesoscale ~52 km spatial weather cells:
// Only clean, approved regimes + dry/clear-corridor sectors (no towering slabs or narrow streets):
//   0 = dry mesoscale sector (widens meandering clear corridors), 1 = day's dominant regime,
//   2 = gathered cumulus banks, 3 = B2/B3 stratocumulus undulatus.
int cloud_zone_corner_id(ivec2 cell) {
    float r = float(cf_hash_u(cell, 1543u)) * (1.0 / 4294967295.0);
    if (r < 0.22) return 0;
    if (r < 0.64) return 1;
    if (r < 0.82) return 2;
    return 3;
}

// Corner vertical-shape tuple (max_h, h_from_cov, table_cu) for a mesoscale cell corner.
vec3 cloud_zone_corner_shape(ivec2 cell, vec3 base_hft) {
    int id = cloud_zone_corner_id(cell);
    if (id <= 1) return base_hft;
    if (id == 2) return vec3(0.88, 0.42, 0.50); // gathered cumulus banks
    return vec3(0.46, 0.40, 0.40);              // B2/B3 stratocumulus undulatus
}

// Lightweight 4-corner mesoscale vertical shape lookup for density.glsl (0 extra hashes).
vec3 sample_cloud_spatial_shape(vec2 world_xz, float size, vec3 base_hft, float spatial_mix) {
    if (spatial_mix <= 0.005) return base_hft;
    ivec2 c00;
    vec4 w = cloud_zone_cell_weights(cloud_zone_adv(world_xz), size, c00);
    vec3 s = w.x * cloud_zone_corner_shape(c00, base_hft)
           + w.y * cloud_zone_corner_shape(c00 + ivec2(1, 0), base_hft)
           + w.z * cloud_zone_corner_shape(c00 + ivec2(0, 1), base_hft)
           + w.w * cloud_zone_corner_shape(c00 + ivec2(1, 1), base_hft);
    return mix(base_hft, s, spatial_mix);
}

// Strictly constant-scale Guerrilla N17 evaluator:
// stretch_c and bank_scale_c MUST be spatially constant (uniform or compile-time constants)
// so dividing world coordinates never induces phase shearing at large world_xz / world_age.
vec2 clouds_eval_n17_const(
    vec2 adv,
    vec2 drift,
    vec2 wd,
    vec2 side,
    float size,
    float cell_n,
    float stretch_c,
    float bank_scale_c,
    float footprint,
    float cov_bias,
    float type_bias,
    float scattered
) {
    vec2 adv_bank = wd * (dot(adv, wd) / stretch_c) + side * dot(adv, side);
    float macro_scale = size * bank_scale_c;

    float foot_lo = mix(-0.40, -0.34, scattered);
    float foot_hi = mix( 0.60,  0.58, scattered);
    float island_gain = mix(1.00, 1.15, scattered);

    float fp = cf_pfbm(adv_bank / (1778.0 * macro_scale), 4, 17u);
    float cov = clamp01((fp - foot_lo) / (foot_hi - foot_lo));

    if (footprint > 0.01) {
        vec2 p_w = adv_bank / (2667.0 * macro_scale);
        float f1 = cf_worley2(p_w, 101u);
        float f2 = cf_worley2(p_w * 2.0 + vec2(5.3, 11.7), 211u);
        float w_isl = clamp01(1.0 - (0.70 * f1 + 0.30 * f2));
        float pw = clamp01(cov + island_gain * (w_isl - 0.5));
        cov = mix(cov, pw, footprint);
    }

    float gathered = smoothstep(1.15, 1.75, bank_scale_c) * (1.0 - scattered);
    // Tighten synoptic gate slightly on gathered cumulus banks so clouds group into cleaner,
    // broader banks with open sky lanes instead of wall-to-wall low-coverage shred halos.
    float gate_lo = mix(mix(-0.20, -0.15, scattered), -0.09, gathered);
    float gate_hi = mix(0.05, 0.13, gathered);
    vec2 adv_gate = adv_bank + 0.15 * (wd * (dot(drift, wd) / stretch_c) + side * dot(drift, side));
    float gate_n = cf_pfbm(adv_gate / (5333.0 * macro_scale), 4, 307u);
    float gate = smoothstep(gate_lo, gate_hi, gate_n);
    // On scattered fractus-on-steroids, a broad sweeping wind-aligned synoptic wave gathers
    // dense elongated masses on one side while letting detached stretched shreds trail across blue sky.
    if (scattered > 0.01) {
        vec2 scat_band_p = vec2(
            dot(adv_gate, wd) / (18000.0 * size),
            dot(adv_gate, side) / (10500.0 * size)
        );
        float scat_band = cf_pfbm(scat_band_p + vec2(4.7, 11.3), 3, 419u);
        float scat_gate = smoothstep(-0.14, 0.24, scat_band);
        gate = mix(gate, gate * mix(0.24, 1.22, scat_gate), scattered);
    }
    // On broken cumulus skies (low cov_bias), gate positive cov_bias so it never creates a
    // thin 0.08..0.15 shred-spawning floor across clear blue sky lanes; overcast/stratus decks
    // (cov_bias >= 0.20) remain completely ungated.
    float bias_gate = (cov_bias > 0.0)
        ? mix(smoothstep(0.0, 0.35, gate), 1.0, smoothstep(0.16, 0.36, cov_bias))
        : 1.0;
    cov = clamp01(cov * gate + cov_bias * bias_gate);
    // Coalesce weak detached perimeter fringes (0.06..0.24) into cohesive main cloud bodies
    // on gathered convective banks (never alters scattered shreds, overcast, or stratus).
    if (gathered > 0.01 && cov_bias < 0.25) {
        float coal_w = gathered * (1.0 - smoothstep(0.12, 0.25, cov_bias));
        float fringe_cut = smoothstep(0.12, 0.30, cov);
        float core_gather = clamp01(cov * mix(1.0, 1.16, smoothstep(0.22, 0.52, cov)));
        cov = mix(cov, fringe_cut * core_gather, 0.85 * coal_w);
    }

    float type_min = mix(0.40, 0.46, scattered);
    float top_raw = mix(type_min, 1.0, clamp01(0.5 + 3.2 * cell_n));
    // Broad towering banks (bank_scale >= 1.85) get stronger peak-vs-field height contrast
    // so monumental turrets rise out of lower cumulus bases instead of wall-to-wall tall slabs.
    if (bank_scale_c > 1.80) {
        float peak_n = clamp01(0.5 + 2.8 * cell_n);
        top_raw = mix(0.36, 1.0, peak_n * peak_n);
    }
    return vec2(cov, clamp01(top_raw + type_bias));
}

// A3 Cloud Streets (zero periodic cos/sin rails):
// Wind-aligned convective updraft lanes built from strongly anisotropic Perlin fBm (3.5:1 along wind)
// filled with nearly isotropic cumulus puffs so streets naturally meander, branch, and terminate.
vec2 clouds_a3_streets_eval(
    vec2 adv,
    vec2 wd,
    vec2 side,
    float size,
    float cell_n,
    float cov_slider_bias
) {
    float u_along = dot(adv, wd);
    float u_across = dot(adv, side);
    float meander = 1350.0 * size * cf_pfbm(
        vec2(u_along / (15000.0 * size), u_across / (10500.0 * size)), 2, 1301u
    );
    float s_across = u_across + meander;

    // Organic wind-aligned street corridors with wider clean blue lanes
    vec2 lane_p = vec2(u_along / (11500.0 * size), s_across / (3200.0 * size));
    float lane_n = cf_pfbm(lane_p, 2, 1307u);
    float lane = smoothstep(-0.04, 0.22, lane_n);

    // Individual cumulus puffs lining up along each street (broad cohesive puffs)
    vec2 puff_p = vec2(u_along / (2800.0 * size), s_across / (2150.0 * size));
    float puff_fp = clamp01((cf_pfbm(puff_p, 4, 1319u) + 0.34) / 0.76);
    float w1 = cf_worley2(puff_p * 0.82, 1361u);
    float puff_isl = clamp01(1.0 - w1);
    float puffs = clamp01(mix(puff_fp, puff_fp + 0.65 * (puff_isl - 0.44), 0.30));

    // Macro patch envelope so street fields naturally start and fade
    float env = smoothstep(-0.24, 0.18, cf_pfbm(
        vec2(u_along / (16500.0 * size), u_across / (10500.0 * size)), 2, 1327u
    ));
    float cov = lane * mix(0.48, 1.0, puffs) * (0.62 + 0.38 * env);
    cov = clamp01(cov + cov_slider_bias * smoothstep(0.10, 0.48, lane));
    // Gather weak street-edge shreds cleanly into the main convective street puffs
    cov *= smoothstep(0.14, 0.30, cov);

    float top_raw = mix(0.45, 1.0, clamp01(0.5 + 3.2 * cell_n));
    float top_type = clamp01(top_raw + 0.05 + mix(-0.10, 0.12, lane));
    return vec2(cov, top_type);
}

// B2/B3 Stratocumulus undulatus (zero periodic cos/sin rails):
// Oblique transverse billow rolls built from anisotropic Perlin fBm (2.8:1 along crests)
// with organic bifurcations, undulating breaks, and sunlit gaps between rolls.
vec2 clouds_b2_undulatus_eval(
    vec2 adv,
    vec2 wd,
    vec2 side,
    float size,
    float cell_n,
    float cov_slider_bias
) {
    vec2 u_dir = normalize(wd * 0.92 + side * 0.39);
    vec2 u_perp = vec2(u_dir.y, -u_dir.x);
    float w_along = dot(adv, u_dir);
    float w_crest = dot(adv, u_perp);

    // Gentle organic warp bends the rolls smoothly without creating straight bars
    float warp = 950.0 * size * cf_pfbm(
        vec2(w_along / (9000.0 * size), w_crest / (12000.0 * size)), 2, 1409u
    );
    vec2 billow_p = vec2((w_along + warp) / (2100.0 * size), w_crest / (5800.0 * size));
    float billow_n = cf_pfbm(billow_p, 3, 1423u);
    float rolls = smoothstep(-0.18, 0.16, billow_n);

    // Secondary medium breakup along crests + broad stratocumulus sheet envelope
    float breakup = clamp01(0.72 + 0.85 * cf_pfbm(
        vec2(w_along / (3600.0 * size), w_crest / (4400.0 * size)), 3, 1433u
    ));
    float sheet_env = smoothstep(-0.38, 0.10, cf_pfbm(adv / (10500.0 * size), 2, 1447u));
    float cov = clamp01((0.18 + 0.72 * rolls) * breakup * (0.42 + 0.58 * sheet_env) + 0.12 * sheet_env + cov_slider_bias);

    float top_raw = mix(0.40, 1.0, clamp01(0.5 + 3.2 * cell_n));
    float top_type = clamp01(top_raw - 0.42 + mix(-0.14, 0.14, rolls));
    return vec2(cov, top_type);
}

// World-space Guerrilla N17 NDF weather & type field (pos in atmospheric metres).
vec2 clouds_world_weather_field(vec2 pos) {
    float low_active = smoothstep(0.0, 0.04, clouds_params.low_shape.y);
    float spatial_mix = clamp01(clouds_params.convection.z);
    float anvil = clouds_params.convection.y;
    if ((low_active <= 1e-4 && spatial_mix <= 1e-4 && anvil <= 0.02) || CLOUDS_VOLUMETRIC_COVERAGE <= 0.01) {
        return vec2(0.0, 0.0);
    }

    // HZD ndfDrift = 0.5: weather map drifts at half the 3D shape wind speed for organic evolution
    vec2 drift = clouds_wind * world_age;
    vec2 adv = pos - 0.5 * drift;
    float size = max(CLOUDS_VOLUMETRIC_SIZE, 0.25);

    vec4 hzd_ndf = clouds_unpack_hzd_ndf(clouds_params);
    vec2 custom_ctrl = clouds_unpack_mid_wave(clouds_params).zw;
    float rain_open = clouds_unpack_optics_detail(clouds_params).w;
    vec4 morph_3d = clouds_unpack_morph_3d(clouds_params);
    float asperitas = morph_3d.x;
    float cov_slider_bias = (CLOUDS_VOLUMETRIC_COVERAGE - 1.0) * 0.45;

    float footprint = hzd_ndf.x;
    float cov_bias = hzd_ndf.y;
    float type_bias = hzd_ndf.z;
    float scattered = hzd_ndf.w;
    float base_streets = custom_ctrl.x;
    float base_undul = custom_ctrl.y;

#ifdef BIOME_WEATHER_VARIATION
    vec2 climate = cloud_region(noisetex, pos * rcp(CLOUDS_SCALE));
    vec2 weights = cloud_region_weights(climate) * smoothstep(0.0, 1.0, rainStrength);
    float reg_bias = clamp(
        0.25 * (climate.x - 0.5) - 0.10 * (climate.y - 0.43),
        -region_coverage_limit, region_coverage_limit
    );
    cov_bias = clamp(cov_bias + reg_bias, -0.60, 0.60);
    float w_sum = clamp01(weights.x + weights.y);
    if (w_sum > 1e-4) {
        vec4 reg_ndf = profile_arid.hzd_ndf * weights.x + profile_snow.hzd_ndf * weights.y;
        footprint = mix(footprint, reg_ndf.x / w_sum, w_sum);
        cov_bias = mix(cov_bias, reg_ndf.y / w_sum, w_sum);
        type_bias = mix(type_bias, reg_ndf.z / w_sum, w_sum);
    }
#endif

    // Accumulate mesoscale ~52 km spatial archetype weights (blend OUTPUTS, never coordinate scales!)
    float w_dry   = 0.0;
    float w_base  = 1.0;
    float w_cu    = 0.0;
    float w_a3    = 0.0;
    float w_b2    = 0.0;
    float max_zone_w = 1.0;

    vec2 zone_adv = cloud_zone_adv(pos);

    if (spatial_mix > 0.005) {
        ivec2 c00;
        vec4 cw = cloud_zone_cell_weights(zone_adv, size, c00);
        w_base = 1.0 - spatial_mix;
        float c_base = 0.0;
        float c_cu = 0.0;
        float c_b2 = 0.0;

        for (int ci = 0; ci < 4; ++ci) {
            ivec2 cc = c00 + ivec2(ci & 1, ci >> 1);
            int id = cloud_zone_corner_id(cc);
            float w = cw[ci] * spatial_mix;
            if (id == 0) {
                w_dry += w;
                c_base += cw[ci];
                w_base += w; // keep day's regime coherent on surviving banks inside dry sectors
            } else if (id == 1) {
                c_base += cw[ci];
                w_base += w;
            } else if (id == 2) {
                c_cu += cw[ci];
                w_cu += w;
            } else {
                c_b2 += cw[ci];
                w_b2 += w;
            }
        }
        max_zone_w = max(c_base, max(c_cu, c_b2));
    }

    vec2 wd = clouds_wind_dir;
    vec2 side = vec2(wd.y, -wd.x);

    // Organic meandering clear-sky corridors & inter-cell dry slots (constant scale, zero phase shear).
    // Moves coherently with the 52 km mesoscale cells (zone_adv, ~50 km/day) while individual cloud
    // formations underneath drift at their unchanged wind speed (adv), letting clouds organically
    // grow, reshape, and dissolve as weather fronts pass overhead.
    float clear_cut = 1.0;
    if (spatial_mix > 0.005) {
        vec2 c_dir = normalize(wd * 0.88 - side * 0.47);
        vec2 c_perp = vec2(c_dir.y, -c_dir.x);
        float ca = dot(zone_adv, c_dir);
        float cp = dot(zone_adv, c_perp);
        float c_warp = 7500.0 * size * cf_pfbm(
            vec2(ca / (38000.0 * size), cp / (28000.0 * size)) + vec2(3.1, 8.7), 2, 1901u
        );
        float corr_n = cf_pfbm(
            vec2(ca / (72000.0 * size), (cp + c_warp) / (24000.0 * size)) + vec2(11.4, 5.2), 3, 1913u
        );
        float bay_n = cf_pfbm(zone_adv / (13500.0 * size) + vec2(6.3, 14.9), 2, 1931u);
        float seam = smoothstep(0.88, 0.50, max_zone_w);
        float dry_field = corr_n + 0.34 * bay_n
            + 0.30 * (w_dry - 0.30)
            + 0.16 * seam;
        float corr_cut = 1.0 - smoothstep(0.06, 0.26, dry_field);
        clear_cut = mix(1.0, corr_cut, spatial_mix);
        if (clear_cut <= 1e-4 && anvil <= 0.02) {
            return vec2(0.0, 0.0);
        }
    }

    float cell_n = cf_pfbm(adv / (8000.0 * size) + vec2(19.3, 7.1), 2, 607u);

    // Strictly constant-scale archetype evaluation (blend OUTPUTS, never divide world_xz / world_age
    // by time-varying or weather-blended stretch/bank_scale — prevents jerky phase-shearing during
    // weather transitions and diurnal/front blends!).
    float w_base_n17 = w_base * max0(1.0 - clamp01(base_streets + base_undul));
    float w_base_scat = w_base_n17 * clamp01(scattered);
    float w_base_bank = w_base_n17 * (1.0 - clamp01(scattered));
    w_a3 += w_base * base_streets;
    w_b2 += w_base * base_undul;

    vec2 acc = vec2(0.0);
    float active_w = 0.0;

    if (w_base_bank > 0.005) {
        acc += w_base_bank * clouds_eval_n17_const(
            adv, drift, wd, side, size, cell_n,
            1.75, 1.60, footprint, cov_bias, type_bias, 0.0
        );
        active_w += w_base_bank;
    }
    if (w_base_scat > 0.005) {
        acc += w_base_scat * clouds_eval_n17_const(
            adv, drift, wd, side, size, cell_n,
            2.15, 1.45, footprint, cov_bias, type_bias, 1.0
        );
        active_w += w_base_scat;
    }
    if (w_cu > 0.005) {
        acc += w_cu * clouds_eval_n17_const(
            adv, drift, wd, side, size, cell_n,
            mix(1.0, 2.35, 0.60), 1.65, 0.0, clamp(0.03 + cov_slider_bias, -0.60, 0.60), 0.0, 0.0
        );
        active_w += w_cu;
    }
    if (w_a3 > 0.005) {
        acc += w_a3 * clouds_a3_streets_eval(adv, wd, side, size, cell_n, cov_slider_bias);
        active_w += w_a3;
    }
    if (w_b2 > 0.005) {
        acc += w_b2 * clouds_b2_undulatus_eval(adv, wd, side, size, cell_n, cov_slider_bias);
        active_w += w_b2;
    }

    vec2 res = active_w > 1e-4 ? (acc / active_w) : vec2(0.0);
    float coverage = clamp01(res.x * clear_cut * mix(low_active, 1.0, spatial_mix));
    // Clean up mesoscale zone-boundary fade fringes (0.06..0.24) on fair-weather convective skies
    // so clear-window transitions don't spawn belts of detached floating shreds.
    float zone_clean = (1.0 - smoothstep(0.15, 0.50, clouds_params.low_shape.z))
        * (1.0 - smoothstep(0.15, 0.50, scattered))
        * (1.0 - smoothstep(0.15, 0.50, morph_3d.w))
        * (1.0 - smoothstep(0.05, 0.35, rainStrength));
    if (zone_clean > 0.01) {
        float c_fringe = smoothstep(0.10, 0.26, coverage);
        float c_core = clamp01(coverage * mix(1.0, 1.08, smoothstep(0.24, 0.55, coverage)));
        coverage = mix(coverage, c_fringe * c_core, 0.80 * zone_clean);
    }
    float top_type = clamp01(res.y);

    // Solid gap-free blanket for Stratus only (Asperitas keeps rolling thin glowing crests
    // so low sunset light physically illuminates wave faces!).
    float solid_deck = smoothstep(0.86, 0.96, clouds_params.low_shape.z)
        * smoothstep(0.45, 0.56, cov_bias) * (1.0 - asperitas);
    if (solid_deck > 0.01) {
        coverage = mix(coverage, 0.90 + 0.08 * coverage, solid_deck);
    }
    if (asperitas > 0.01) {
        // Dramatic rolling wave bands: thick dark troughs (0.96) alternating with thin glowing crests (0.46)
        vec2 u_dir = normalize(wd * 0.85 + side * 0.52);
        vec2 u_perp = vec2(u_dir.y, -u_dir.x);
        float wa = dot(adv, u_dir);
        float wc = dot(adv, u_perp);
        float w_warp = 1800.0 * size * cf_pfbm(vec2(wa / (12000.0 * size), wc / (16000.0 * size)), 2, 1709u);
        float roll = smoothstep(-0.24, 0.24, cf_pfbm(vec2((wa + w_warp) / (2600.0 * size), wc / (8800.0 * size)), 3, 1723u));
        float asp_cov = mix(0.46, 0.98, roll);
        coverage = mix(coverage, asp_cov, asperitas);
        top_type = mix(top_type, mix(0.18, 0.48, roll), asperitas);
    }

    // Solid gap-free nimbostratus floor under active rain (overcast / storm / thunder Cb),
    // while broken convective showers (rain_open > 0) preserve dramatic sunlit breaks.
    if (rainStrength > 0.01) {
        float rain_w = smoothstep(0.15, 0.85, rainStrength);
        float solid_cov = 0.78 + 0.20 * coverage;
        float shower_cov = clamp01(0.16 + 0.88 * coverage);
        float target_cov = mix(solid_cov, shower_cov, rain_open);
        coverage = mix(coverage, target_cov, rain_w);
    }

    // Convective storm cores in storm weather (surrounding sky keeps its normal regime)
    if (anvil > 0.05) {
        float cb = clouds_storm_mask(pos);
        float se = cb * anvil;
        top_type = mix(top_type, 1.0, se);
        coverage = mix(coverage, max(coverage, 0.78 * cb), se);
    }

    return vec2(clamp01(coverage), clamp01(top_type));
}

vec2 clouds_local_weather_field(vec2 pos) {
    return clouds_world_weather_field(camera_world_xz() * CLOUDS_SCALE + pos);
}

vec2 render_clouds_coverage_map(vec2 uv) {
    ivec2 tile = ivec2(uv * 2.0);
    float pitch = coverage_pitch[tile.x + 2 * tile.y];
    vec2 origin = floor(camera_world_xz() * CLOUDS_SCALE / pitch) * pitch;
    vec2 pos = (fract(uv * 2.0) - 0.5) * (256.0 * pitch);
    return clouds_world_weather_field(origin + pos);
}

#ifdef CLOUDS_USE_LOCAL_COVERAGE_MAP
vec2 sample_coverage_level(vec2 pos, int level) {
    float pitch = coverage_pitch[level];
    vec2 center = vec2(ivec2(level & 1, level >> 1)) * 0.5 + 0.25;
    vec2 offset = mod(camera_world_xz() * CLOUDS_SCALE, pitch);
    vec2 uv = center + (pos + offset) / (512.0 * pitch);
    vec2 lo = center - vec2(0.246);
    vec2 hi = center + vec2(0.246);
    return textureLod(colortex8, clamp(uv, lo, hi), 0.0).zw;
}

vec2 sample_clouds_coverage_map(vec2 pos) {
    // Level 3 of colortex8 already spans +/-127 km (124 * 1024 m > CLOUDS_VOLUMETRIC_DISTANCE = 100 km).
    // Never inline the 400-line clouds_world_weather_field into d1_clouds / cloud_scatter!
    float radius = max(abs(pos.x), abs(pos.y));
    const vec4 ends = 124.0 * coverage_pitch;
    const vec4 starts = 96.0 * coverage_pitch;
    int level = radius <= starts.x ? 0 : (radius <= starts.y ? 1 : (radius <= starts.z ? 2 : 3));
    vec2 column = sample_coverage_level(pos, level);
    if (level == 0) return column;
    int finer = level - 1;
    if (radius >= ends[finer]) return column;
    float weight = smoothstep(starts[finer], ends[finer], radius);
    return mix(sample_coverage_level(pos, finer), column, weight);
}
#endif

#endif // INCLUDE_SKY_CLOUDS_COVERAGE_MAP
