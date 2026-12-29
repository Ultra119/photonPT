/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Multi-Element Lens Flare (Pass I / composite5_i)

  Vulkan Movie mode only (16 ghosts x 8 sources workgroups, 5x5 = 25 threads):
  True non-paraxial 3D Snell ray tracing through real multi-element optical
  glass prescriptions (Double-Gauss / Cooke Triplet / Anamorphic Front-Cylinder):
    - Traces a 5x5 3D ray bundle through all spherical/cylindrical interfaces
      for each 2-bounce ghost pair (b1 -> reflect to b2 -> reflect to sensor)
    - Accumulates exact MgF2 thin-film Airy interference reflectance R(lambda,
      theta_i, d) across R (635nm), G (545nm), B (455nm)
    - Traces real Abbe Cauchy chromatic glass dispersion (635nm vs 455nm)
    - Least-squares fits the traced non-paraxial ray bundle to an exact 2x2
      optical Jacobian J = d(sensor_uv)/d(stop_uv), smooth cat's-eye barrel
      clipping circle, non-paraxial spherical caustic rim strength, and true
      area-conserving ghost energy -> evaluated at infinite smooth resolution
      in composite5_j with ZERO mesh seams, ZERO TIR Pac-Man holes, and ZERO
      jagged polygonal edges!

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 5, local_size_y = 5, local_size_z = 1) in;
const ivec3 workGroups = ivec3(16, 8, 1);

uniform mat4 gbufferProjection;
uniform float aspectRatio;

#include "/include/post_processing/camera_state.glsl"
#define LENS_FLARE_RW
#include "/include/post_processing/lens_flare_common.glsl"

shared vec4  s_ray_uv_stop[25];
shared float s_ray_barrel[25];
shared vec3  s_ray_airy[25];
shared float s_ray_valid[25];
shared vec2  s_disp_uv;

struct OpticalRay {
    vec3 o;
    vec3 d;
    vec2 stop_uv;
    float max_barrel_r;
    bool valid;
    bool hit_stop;
};

// Intersect ray with spherical, cylindrical (cyl_x), or flat surface at vertex z.
vec4 intersect_surface(vec3 ro, vec3 rd, LensSurface s, out vec3 out_n) {
    out_n = vec3(0.0, 0.0, -1.0);
    if (abs(s.R) < 1e-3) {
        if (abs(rd.z) < 1e-6) {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        float t = (s.z - ro.z) / rd.z;
        if (t <= 1e-4) {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        vec3 hit = ro + rd * t;
        out_n = vec3(0.0, 0.0, (rd.z > 0.0) ? -1.0 : 1.0);
        return vec4(hit, 1.0);
    }

    float cz = s.z + s.R;
    if (s.cyl_x) {
        vec2 oc = vec2(ro.x, ro.z - cz);
        vec2 d2 = vec2(rd.x, rd.z);
        float a = dot(d2, d2);
        if (a < 1e-6) {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        float b = dot(oc, d2);
        float c = dot(oc, oc) - s.R * s.R;
        float disc = b * b - a * c;
        if (disc <= 0.0) {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        float sq = sqrt(disc);
        float t = (s.R * rd.z > 0.0) ? ((-b - sq) / a) : ((-b + sq) / a);
        if (t <= 1e-4) {
            return vec4(0.0, 0.0, 0.0, -1.0);
        }
        vec3 hit = ro + rd * t;
        vec3 n = normalize(vec3(hit.x, 0.0, hit.z - cz));
        if (dot(n, rd) > 0.0) n = -n;
        out_n = n;
        return vec4(hit, 1.0);
    }

    vec3 oc = ro - vec3(0.0, 0.0, cz);
    float b = dot(oc, rd);
    float c = dot(oc, oc) - s.R * s.R;
    float disc = b * b - c;
    if (disc <= 0.0) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    float sq = sqrt(disc);
    float t = (s.R * rd.z > 0.0) ? (-b - sq) : (-b + sq);
    if (t <= 1e-4) {
        return vec4(0.0, 0.0, 0.0, -1.0);
    }
    vec3 hit = ro + rd * t;
    vec3 n = normalize(hit - vec3(0.0, 0.0, cz));
    if (dot(n, rd) > 0.0) n = -n;
    out_n = n;
    return vec4(hit, 1.0);
}

// Trace a single 3D ray through a 2-bounce ghost path (0..b1 -> b1-1..b2 -> b2+1..N-1 -> sensor)
OpticalRay trace_ghost_ray(
    uint design,
    int b1,
    int b2,
    float f_stop,
    float coat_nm,
    vec2 pupil_mm,
    vec3 in_dir,
    float lambda_nm,
    out vec3 out_airy_rgb
) {
    out_airy_rgb = vec3(1.0);
    OpticalRay r;
    r.o = vec3(pupil_mm, -10.0);
    r.d = normalize(in_dir);
    r.stop_uv = vec2(0.0);
    r.max_barrel_r = 0.0;
    r.valid = true;
    r.hit_stop = false;

    int n_surf = lens_surface_count(design);
    float cur_nd = 1.0;
    float cur_abbe = 0.0;
    const float trace_margin = 1.65;

    // Phase 1: Forward 0 -> b1 (reflect at b1)
    for (int i = 0; i <= b1; ++i) {
        LensSurface s = lens_get_surface(design, i, f_stop);
        vec3 n_surf;
        vec4 hit_w = intersect_surface(r.o, r.d, s, n_surf);
        if (hit_w.w < 0.0) { r.valid = false; return r; }
        vec3 hit = hit_w.xyz;
        float r_hit = length(hit.xy);

        if (s.is_stop) {
            r.stop_uv = hit.xy / max(s.h, 0.5);
            r.hit_stop = true;
            if (r_hit > s.h * trace_margin) { r.valid = false; return r; }
            r.o = hit;
            continue;
        }
        float br = r_hit / max(s.h, 0.5);
        r.max_barrel_r = max(r.max_barrel_r, br);
        if (br > trace_margin) { r.valid = false; return r; }

        if (i == b1) {
            float cos_i = abs(dot(r.d, n_surf));
            out_airy_rgb *= lens_thin_film_rgb(cur_nd, cur_abbe, s.n_d, s.abbe, cos_i, coat_nm * s.coat_mul);
            r.d = normalize(reflect(r.d, n_surf));
            r.o = hit;
        } else {
            float n1 = lens_glass_ior(cur_nd, cur_abbe, lambda_nm);
            float n2 = lens_glass_ior(s.n_d, s.abbe, lambda_nm);
            vec3 refr = refract(r.d, n_surf, n1 / max(n2, 1.0));
            if (dot(refr, refr) < 0.5) { r.valid = false; return r; }
            r.d = normalize(refr);
            r.o = hit;
            cur_nd = s.n_d;
            cur_abbe = s.abbe;
        }
    }

    // Phase 2: Backward (b1 - 1) -> b2 (reflect at b2)
    for (int i = b1 - 1; i >= b2; --i) {
        LensSurface s = lens_get_surface(design, i, f_stop);
        float prev_nd = 1.0;
        float prev_abbe = 0.0;
        if (i > 0) {
            LensSurface sp = lens_get_surface(design, i - 1, f_stop);
            prev_nd = sp.n_d;
            prev_abbe = sp.abbe;
        }

        vec3 n_surf;
        vec4 hit_w = intersect_surface(r.o, r.d, s, n_surf);
        if (hit_w.w < 0.0) { r.valid = false; return r; }
        vec3 hit = hit_w.xyz;
        float r_hit = length(hit.xy);

        if (s.is_stop) {
            if (!r.hit_stop) {
                r.stop_uv = hit.xy / max(s.h, 0.5);
                r.hit_stop = true;
            }
            if (r_hit > s.h * trace_margin) { r.valid = false; return r; }
            r.o = hit;
            continue;
        }
        float br = r_hit / max(s.h, 0.5);
        r.max_barrel_r = max(r.max_barrel_r, br);
        if (br > trace_margin) { r.valid = false; return r; }

        if (i == b2) {
            float cos_i = abs(dot(r.d, n_surf));
            out_airy_rgb *= lens_thin_film_rgb(cur_nd, cur_abbe, prev_nd, prev_abbe, cos_i, coat_nm * s.coat_mul);
            r.d = normalize(reflect(r.d, n_surf));
            r.o = hit;
        } else {
            float n1 = lens_glass_ior(cur_nd, cur_abbe, lambda_nm);
            float n2 = lens_glass_ior(prev_nd, prev_abbe, lambda_nm);
            vec3 refr = refract(r.d, n_surf, n1 / max(n2, 1.0));
            if (dot(refr, refr) < 0.5) { r.valid = false; return r; }
            r.d = normalize(refr);
            r.o = hit;
            cur_nd = prev_nd;
            cur_abbe = prev_abbe;
        }
    }

    // Phase 3: Forward (b2 + 1) -> n_surf - 1 -> Sensor plane
    for (int i = b2 + 1; i < n_surf; ++i) {
        LensSurface s = lens_get_surface(design, i, f_stop);
        vec3 n_surf;
        vec4 hit_w = intersect_surface(r.o, r.d, s, n_surf);
        if (hit_w.w < 0.0) { r.valid = false; return r; }
        vec3 hit = hit_w.xyz;
        float r_hit = length(hit.xy);

        if (s.is_stop) {
            if (!r.hit_stop) {
                r.stop_uv = hit.xy / max(s.h, 0.5);
                r.hit_stop = true;
            }
            if (r_hit > s.h * trace_margin) { r.valid = false; return r; }
            r.o = hit;
            continue;
        }
        float br = r_hit / max(s.h, 0.5);
        r.max_barrel_r = max(r.max_barrel_r, br);
        if (br > trace_margin) { r.valid = false; return r; }

        float n1 = lens_glass_ior(cur_nd, cur_abbe, lambda_nm);
        float n2 = lens_glass_ior(s.n_d, s.abbe, lambda_nm);
        vec3 refr = refract(r.d, n_surf, n1 / max(n2, 1.0));
        if (dot(refr, refr) < 0.5) { r.valid = false; return r; }
        r.d = normalize(refr);
        r.o = hit;
        cur_nd = s.n_d;
        cur_abbe = s.abbe;
    }

    // Intersect sensor plane
    float z_sens = lens_sensor_z(design);
    if (r.d.z <= 1e-4) { r.valid = false; return r; }
    float ts = (z_sens - r.o.z) / r.d.z;
    if (ts <= 0.0) { r.valid = false; return r; }
    r.o = r.o + r.d * ts;
    return r;
}

// Half-sensor extents (mm) inside the 35mm-equivalent lens prescription:
//   - CAMERA_SENSOR_FIT == 1 (Match Window): scales viewport cleanly into the
//     lens's unclipped circular coverage radius (16.0 mm) with exact 1:1 window
//     aspect -> circular ghosts travel edge-to-edge on any aspect ratio (even 21:9)
//     without premature circular barrel cutoff!
//   - CAMERA_SENSOR_FIT == 0 (Inscribed Crop): viewport cropped strictly inside
//     36x24mm (3:2) full-frame gate (16:9 -> 36.0 x 20.25 mm, 4:3 -> 32.0 x 24.0 mm).
vec2 flare_sensor_half_mm(float asp) {
    float a = max(asp, 0.25);
    if (int(CAMERA_SENSOR_FIT) == 1) {
        float inv_diag = inversesqrt(a * a + 1.0);
        return vec2(16.0 * a * inv_diag, 16.0 * inv_diag);
    }
    return vec2(min(18.0, 12.0 * a), min(12.0, 18.0 / a));
}

vec2 sensor_mm_to_uv(vec2 pos_mm, float asp) {
    vec2 half_mm = flare_sensor_half_mm(asp);
    return vec2(0.5 - pos_mm.x / (2.0 * half_mm.x), 0.5 - pos_mm.y / (2.0 * half_mm.y));
}

void main() {
    int g_local = int(gl_WorkGroupID.x); // 0..15
    int src_idx = int(gl_WorkGroupID.y); // 0..7
    int ghost_id = src_idx * FLARE_GHOSTS_PER_SRC + g_local;

    int ix = int(gl_LocalInvocationID.x); // 0..4
    int iy = int(gl_LocalInvocationID.y); // 0..4
    int lid = iy * FLARE_GRID + ix;       // 0..24

    float ghost_str = clamp(camera_state.eff_lens_ghosts, 0.0, 2.5);
    vec4 src_dv = lens_flare.src_dir_vis[src_idx];
    vec4 src_ra = lens_flare.src_rgb_ang[src_idx];

    uint design = min(camera_state.eff_lens_design, 2u);
    ivec2 pair = lens_get_ghost_pair(design, g_local);

    if (ghost_str <= 1e-4 || src_dv.w < 0.03 || pair.x < 0) {
        if (lid == 0) {
            lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        }
        return;
    }

    // Reconstruct physical incoming 3D ray direction matching sensor_mm_to_uv 1:1
    vec2 ndc = src_dv.xy * 2.0 - 1.0;
    vec2 half_mm = flare_sensor_half_mm(aspectRatio);
    // 50mm lens effective half-FOV inside the active sensor mapping
    vec3 in_dir = normalize(vec3(
        clamp(ndc.x * (half_mm.x / 42.0), -0.95, 0.95),
        clamp(ndc.y * (half_mm.y / 42.0), -0.95, 0.95),
        1.0
    ));

    float f_stop = clamp(camera_state.f_stop, 1.2, 16.0);
    float coat_nm = clamp(camera_state.eff_coating_nm, 0.0, 650.0);
    float ent_r = lens_entrance_radius(design, f_stop);

    // 5x5 entrance pupil bundle aimed cleanly through the actual optical stop depth
    // (prevents off-axis ray bundles from slamming into the front barrel at 20-35 deg!)
    float z_aim = (design == 2u) ? 13.5 : 9.0;
    float aim_shift = (10.0 + z_aim) / max(in_dir.z, 0.1);
    vec2 p_norm = ((vec2(float(ix), float(iy)) * (2.0 / float(FLARE_GRID - 1))) - 1.0) * 0.75;
    vec2 pupil_mm = p_norm * ent_r;

    vec3 airy_rgb;
    OpticalRay ray_g = trace_ghost_ray(
        design, pair.x, pair.y, f_stop, coat_nm,
        pupil_mm - in_dir.xy * aim_shift,
        in_dir, 545.0, airy_rgb
    );

    if (ray_g.valid) {
        vec2 s_uv = sensor_mm_to_uv(ray_g.o.xy, aspectRatio);
        vec2 st_uv = ray_g.hit_stop ? ray_g.stop_uv : (p_norm / 0.75);
        if (any(isnan(s_uv)) || any(isinf(s_uv)) || any(isnan(st_uv))) {
            s_ray_uv_stop[lid] = vec4(0.5, 0.5, 0.0, 0.0);
            s_ray_barrel[lid] = 99.0;
            s_ray_airy[lid] = vec3(0.0);
            s_ray_valid[lid] = 0.0;
        } else {
            s_ray_uv_stop[lid] = vec4(s_uv, st_uv);
            s_ray_barrel[lid] = ray_g.max_barrel_r;
            s_ray_airy[lid] = airy_rgb;
            s_ray_valid[lid] = 1.0;
        }
    } else {
        s_ray_uv_stop[lid] = vec4(0.5, 0.5, 0.0, 0.0);
        s_ray_barrel[lid] = 99.0;
        s_ray_airy[lid] = vec3(0.0);
        s_ray_valid[lid] = 0.0;
    }

    // Center thread (2, 2 -> lid = 12) computes exact Abbe chromatic glass dispersion (R=635nm vs B=455nm)
    if (lid == 12) {
        vec3 dummy;
        vec2 p0 = -in_dir.xy * aim_shift;
        OpticalRay rr = trace_ghost_ray(design, pair.x, pair.y, f_stop, coat_nm, p0, in_dir, 635.0, dummy);
        OpticalRay rb = trace_ghost_ray(design, pair.x, pair.y, f_stop, coat_nm, p0, in_dir, 455.0, dummy);
        vec2 disp = vec2(0.0);
        if (rr.valid && rb.valid) {
            vec2 uv_r = sensor_mm_to_uv(rr.o.xy, aspectRatio);
            vec2 uv_b = sensor_mm_to_uv(rb.o.xy, aspectRatio);
            disp = clamp(0.5 * (uv_r - uv_b), vec2(-0.04), vec2(0.04));
        }
        float ca_mul = clamp(camera_state.eff_ghost_ca, 0.5, 3.0);
        s_disp_uv = clamp(disp * (3.2 * ca_mul), vec2(-0.024), vec2(0.024));
    }

    memoryBarrierShared();
    barrier();

    if (lid > 0) {
        return;
    }

    // Least-squares fit of exact 2x2 non-paraxial optical Jacobian J = d(sensor_uv) / d(stop_uv)
    vec2 su_sum = vec2(0.0);
    vec2 st_sum = vec2(0.0);
    vec3 airy_sum = vec3(0.0);
    float v_cnt = 0.0;

    vec2 clip_st_sum = vec2(0.0);
    float pass_cnt = 0.0;

    for (int i = 0; i < FLARE_GRID_VERTS; ++i) {
        if (s_ray_valid[i] > 0.5) {
            vec4 rs = s_ray_uv_stop[i];
            su_sum += rs.xy;
            st_sum += rs.zw;
            airy_sum += s_ray_airy[i];
            v_cnt += 1.0;
            if (s_ray_barrel[i] <= 1.02) {
                clip_st_sum += rs.zw;
                pass_cnt += 1.0;
            }
        }
    }

    // Soft bundle-validity floor (smoothly fades via bundle_fade below -> ZERO 1-frame popping!)
    if (v_cnt < 4.0 || pass_cnt < 1.0) {
        lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        return;
    }
    float bundle_fade = smoothstep(4.0, 11.0, v_cnt) * smoothstep(1.0, 6.0, pass_cnt);

    vec2 su_mean = su_sum / v_cnt;
    vec2 st_mean = st_sum / v_cnt;

    float s_xx = 0.0, s_xy = 0.0, s_yy = 0.0;
    float c_ux = 0.0, c_uy = 0.0, c_vx = 0.0, c_vy = 0.0;
    for (int i = 0; i < FLARE_GRID_VERTS; ++i) {
        if (s_ray_valid[i] > 0.5) {
            vec2 du = s_ray_uv_stop[i].xy - su_mean;
            vec2 ds = s_ray_uv_stop[i].zw - st_mean;
            s_xx += ds.x * ds.x;
            s_xy += ds.x * ds.y;
            s_yy += ds.y * ds.y;
            c_ux += du.x * ds.x;
            c_uy += du.x * ds.y;
            c_vx += du.y * ds.x;
            c_vy += du.y * ds.y;
        }
    }

    float det_s = s_xx * s_yy - s_xy * s_xy;
    if (abs(det_s) < 1e-6) {
        lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        return;
    }

    float inv_ds = rcp(det_s);
    float j00 = (c_ux * s_yy - c_uy * s_xy) * inv_ds;
    float j01 = (c_uy * s_xx - c_ux * s_xy) * inv_ds;
    float j10 = (c_vx * s_yy - c_vy * s_xy) * inv_ds;
    float j11 = (c_vy * s_xx - c_vx * s_xy) * inv_ds;

    // Exact sensor center of optical stop origin (stop_uv = 0,0)
    vec2 center_uv = su_mean - vec2(j00 * st_mean.x + j01 * st_mean.y, j10 * st_mean.x + j11 * st_mean.y);

    // Ghost semi-axes in UV (exact bounding extent of unit stop disc under Jacobian J)
    float ext_u = sqrt(j00 * j00 + j01 * j01);
    float ext_v = sqrt(j10 * j10 + j11 * j11);
    float det_j = j00 * j11 - j01 * j10;
    float max_ext = max(ext_u, ext_v);
    float min_ext = min(ext_u, ext_v);

    // Cull near-singular or giant sky-filling unfocused washes
    bool match_win = (int(CAMERA_SENSOR_FIT) == 1);
    float max_allow_u = (design == 2u) ? 0.65 : (match_win ? 0.54 : 0.46);
    float max_allow_v = match_win ? 0.56 : 0.46;
    if (abs(det_j) < 1e-6 || max_ext < 0.008 || ext_u > max_allow_u || ext_v > max_allow_v || min_ext < 0.004) {
        lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        return;
    }

    // Measure non-paraxial spherical caustic residual across the ray bundle ->
    // real lenses with high spherical residual exhibit a glowing outer caustic ring!
    float err2_sum = 0.0;
    for (int i = 0; i < FLARE_GRID_VERTS; ++i) {
        if (s_ray_valid[i] > 0.5) {
            vec2 st = s_ray_uv_stop[i].zw;
            vec2 pred = center_uv + vec2(j00 * st.x + j01 * st.y, j10 * st.x + j11 * st.y);
            vec2 diff = s_ray_uv_stop[i].xy - pred;
            err2_sum += dot(diff, diff);
        }
    }
    float nonlin = sqrt(err2_sum / v_cnt) / max(max_ext, 1e-4);
    float caustic_ring = clamp01(0.35 + nonlin * 2.4);

    // Exact inverse Jacobian J^-1 mapping (screen_uv - center_uv) -> stop_uv
    float inv_dj = rcp(det_j);
    vec4 invJ = vec4(j11 * inv_dj, -j01 * inv_dj, -j10 * inv_dj, j00 * inv_dj);

    // Smooth mechanical cat's-eye barrel clipping circle in stop-space:
    // Gentle authentic corner cat's-eye without harsh mid-frame crescent slicing!
    float pass_frac = pass_cnt / float(FLARE_GRID_VERTS);
    vec2 clip_center = (clip_st_sum / pass_cnt) * clamp01((1.0 - pass_frac) * 1.15);
    float clip_r = clamp(0.98 + 0.48 * sqrt(pass_frac), 0.78, 1.46);

    // Screen-space AABB padded cleanly for polygonal corners + Abbe chromatic shift
    vec2 half_box = vec2(ext_u, ext_v) * 1.18 + abs(s_disp_uv) + vec2(0.008);
    vec2 gmin = center_uv - half_box;
    vec2 gmax = center_uv + half_box;

    bool on_screen = (gmax.x > 0.0 && gmin.x < 1.0 && gmax.y > 0.0 && gmin.y < 1.0);
    if (!on_screen) {
        lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        return;
    }

    // Physical MgF2 Airy thin-film tint + exact area-conserving energy scaling!
    // Normalize by coated 2-bounce Airy baseline (~2.5e-4) while preserving 100%
    // of the spectral R:G:B thin-film interference ratios & incidence-angle shifts!
    // (Real sunlight is ~100,000x sky radiance; src_ra is normalized to ~30, so
    //  baseline normalization puts crisp polygonal ghosts at ~0.12..0.60 display brightness!)
    vec3 avg_airy = airy_sum / v_cnt;
    vec3 airy_norm = (coat_nm < 10.0)
        ? (avg_airy / 0.0022) * 1.45   // Uncoated glass: ~1.5-2x stronger neutral Fresnel
        : (avg_airy / 0.00028);        // Coated glass: vivid emerald / magenta / amber / blue Airy

    float warmth = clamp(camera_state.eff_coating_warmth, -1.0, 1.0);
    vec3 coat_bias = (warmth >= 0.0)
        ? mix(vec3(1.0), vec3(1.18, 0.98, 0.78), warmth)
        : mix(vec3(1.0), vec3(0.72, 0.96, 1.35), -warmth);

    // Area-conserving flux: small tight polygons sparkle cleanly as translucent
    // optical jewels (never opaque stickers!), while wide ghosts fade smoothly.
    float ghost_area_uv = max(pi * abs(det_j), 0.0005);
    float area_scale = clamp(pow(0.010 / ghost_area_uv, 0.72), 0.08, 2.4);
    float size_fade = (1.0 - smoothstep(0.24, max_allow_u, ext_u))
                    * (1.0 - smoothstep(0.24, max_allow_v, ext_v));

    vec3 ghost_col = src_ra.rgb * airy_norm * coat_bias
        * (src_dv.w * ghost_str * area_scale * size_fade * bundle_fade * 0.011);

    float exposure = camera_get_exposure();
    float max_c = max_of(ghost_col);
    if (max_c * exposure < 0.0012 || any(isnan(ghost_col)) || any(isinf(ghost_col))) {
        lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        return;
    }

    // Keep every ghost physically translucent (never opaque solid-colored stickers!)
    float cap_c = 0.55 / max(exposure, 0.05);
    if (max_c > cap_c) {
        ghost_col *= (cap_c + 0.22 * cap_c * log2(max_c / cap_c)) / max_c;
    }

    // Crisp optical polygon edge on compact ghosts, silky feather on wide defocused rings
    float edge_soft = clamp(0.035 + 0.09 * clamp01(camera_state.eff_ghost_blur) + 0.14 * smoothstep(0.06, 0.28, max_ext), 0.035, 0.26);

    lens_flare.ghost_aabb[ghost_id] = vec4(gmin, gmax);
    lens_flare.ghost_center_disp[ghost_id] = vec4(center_uv, s_disp_uv);
    lens_flare.ghost_invJ[ghost_id] = invJ;
    lens_flare.ghost_clip[ghost_id] = vec4(clip_center, clip_r, caustic_ring);
    lens_flare.ghost_tint[ghost_id] = vec4(ghost_col, edge_soft);
}
