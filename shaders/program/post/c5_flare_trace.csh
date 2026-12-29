/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Multi-Element Lens Flare (Pass I / composite5_i)

  Vulkan Movie mode only (16 ghosts x 8 sources workgroups, 9x9 = 81 threads):
  True non-paraxial 3D Snell ray tracing through real multi-element optical
  glass prescriptions (Double-Gauss / Cooke Triplet / Anamorphic Front-Cylinder):
    - Exact spherical & cylindrical 3D ray-surface intersection
    - Exact 3D Snell refraction & reflection across all elements and 2-bounce
      ghost pairs (b1 -> reflect back to b2 -> reflect forward to sensor)
    - Exact MgF2 thin-film Airy interference reflectance R(lambda, theta_i, d)
      across R (635nm), G (545nm), B (455nm) at both reflection interfaces
    - Real Abbe Cauchy glass chromatic dispersion n(lambda) computing per-ghost
      R-vs-B sensor dispersion shift disp_uv
    - Records exact normalized iris-stop coordinates (stop_uv) and 3D barrel
      clipping -> polygonal aperture shapes & cat's-eye emerge physically!
    - Builds tight ghost AABB & 4x4 macro-block AABBs in LDS -> bufferObject.12

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 13, local_size_y = 13, local_size_z = 1) in;
const ivec3 workGroups = ivec3(16, 8, 1);

uniform mat4 gbufferProjection;
uniform float aspectRatio;

#include "/include/post_processing/camera_state.glsl"
#define LENS_FLARE_RW
#include "/include/post_processing/lens_flare_common.glsl"

shared vec4  s_grid[169];
shared float s_barrel_r[169];
shared float s_caustic_raw[169];
shared float s_caustic_smooth[169];
shared vec3  s_airy[169];
shared float s_valid[169];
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
// Returns vec4(hit_pos, hit_ok > 0.0) by value (zero uninitialized out params!).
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
// at wavelength lambda_nm, accumulating thin-film Airy reflectance at b1 and b2.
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

    // Track current medium (n_d, abbe)
    float cur_nd = 1.0;
    float cur_abbe = 0.0;

    // Soft barrel trace margin (1.38x): allows rays just outside the mechanical
    // lens barrel to finish tracing so edge quads stay continuous and get clipped
    // to a 100% razor-smooth circular/cat's-eye arc per pixel in composite5_j!
    const float trace_margin = 1.38;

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

vec2 sensor_mm_to_uv(vec2 pos_mm, float asp) {
    // 35mm full-frame sensor: 24 mm height (semi-height = 12 mm), inverted by lens!
    // Map sensor (-12*asp..+12*asp, -12..+12) to screen UV [0..1]^2
    float half_h = 12.0;
    float half_w = half_h * max(asp, 0.25);
    return vec2(0.5 - pos_mm.x / (2.0 * half_w), 0.5 - pos_mm.y / (2.0 * half_h));
}

void main() {
    int g_local = int(gl_WorkGroupID.x); // 0..15
    int src_idx = int(gl_WorkGroupID.y); // 0..7
    int ghost_id = src_idx * FLARE_GHOSTS_PER_SRC + g_local;

    int ix = int(gl_LocalInvocationID.x); // 0..8
    int iy = int(gl_LocalInvocationID.y); // 0..8
    int lid = iy * FLARE_GRID + ix;       // 0..80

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

    // Reconstruct physical incoming 3D ray direction (optical +z points into lens!)
    vec2 ndc = src_dv.xy * 2.0 - 1.0;
    float fov_scale_x = rcp(max(gbufferProjection[0][0], 0.15));
    float fov_scale_y = rcp(max(gbufferProjection[1][1], 0.15));
    // Clamp extreme wide-angle projection slightly so off-screen rays stay inside lens acceptance cone
    vec3 in_dir = normalize(vec3(
        clamp(ndc.x * fov_scale_x, -1.25, 1.25),
        clamp(ndc.y * fov_scale_y, -1.25, 1.25),
        1.0
    ));

    float f_stop = clamp(camera_state.f_stop, 1.2, 16.0);
    float coat_nm = clamp(camera_state.eff_coating_nm, 0.0, 650.0);
    float ent_r = lens_entrance_radius(design, f_stop);

    // Entrance pupil 9x9 sample grid padded slightly to [-1.06, +1.06]^2 so the
    // circular unit pupil boundary (|p_norm| == 1.0) lies strictly inside the mesh!
    vec2 p_norm = ((vec2(float(ix), float(iy)) * (2.0 / float(FLARE_GRID - 1))) - 1.0) * 1.06;
    vec2 pupil_mm = p_norm * ent_r;

    // Aim ray so it passes through pupil_mm at z = 0
    vec3 airy_rgb;
    OpticalRay ray_g = trace_ghost_ray(
        design, pair.x, pair.y, f_stop, coat_nm,
        pupil_mm - in_dir.xy * (10.0 / max(in_dir.z, 0.1)),
        in_dir, 545.0, airy_rgb
    );

    if (ray_g.valid) {
        vec2 s_uv = sensor_mm_to_uv(ray_g.o.xy, aspectRatio);
        vec2 st_uv = ray_g.hit_stop ? ray_g.stop_uv : p_norm;
        // Combine mechanical lens barrel clipping AND circular entrance pupil boundary!
        // Guarantees 100% round/polygonal ghosts — NEVER a square 9x9 grid edge!
        float br_out = max(ray_g.max_barrel_r, length(p_norm));
        if (any(isnan(s_uv)) || any(isinf(s_uv)) || any(isnan(st_uv))) {
            s_grid[lid] = vec4(0.5, 0.5, 99.0, 99.0);
            s_barrel_r[lid] = 99.0;
            s_airy[lid] = vec3(0.0);
            s_valid[lid] = 0.0;
        } else {
            s_grid[lid] = vec4(s_uv, st_uv);
            s_barrel_r[lid] = br_out;
            s_airy[lid] = airy_rgb;
            s_valid[lid] = 1.0;
        }
    } else {
        s_grid[lid] = vec4(0.5, 0.5, 99.0, 99.0);
        s_barrel_r[lid] = 99.0;
        s_airy[lid] = vec3(0.0);
        s_valid[lid] = 0.0;
    }

    // Center thread (6, 6 -> lid = 84) computes exact Abbe chromatic glass dispersion (R=635nm vs B=455nm)
    if (lid == 84) {
        vec3 dummy;
        vec2 p0 = -in_dir.xy * (10.0 / max(in_dir.z, 0.1));
        OpticalRay rr = trace_ghost_ray(design, pair.x, pair.y, f_stop, coat_nm, p0, in_dir, 635.0, dummy);
        OpticalRay rb = trace_ghost_ray(design, pair.x, pair.y, f_stop, coat_nm, p0, in_dir, 455.0, dummy);
        vec2 disp = vec2(0.0);
        if (rr.valid && rb.valid) {
            vec2 uv_r = sensor_mm_to_uv(rr.o.xy, aspectRatio);
            vec2 uv_b = sensor_mm_to_uv(rb.o.xy, aspectRatio);
            disp = clamp(0.5 * (uv_r - uv_b), vec2(-0.045), vec2(0.045));
        }
        float ca_mul = clamp(camera_state.eff_ghost_ca, 0.5, 3.0);
        s_disp_uv = clamp(disp * (4.2 * ca_mul), vec2(-0.028), vec2(0.028));
    }

    memoryBarrierShared();
    barrier();

    // Compute smooth central-difference Jacobian intensity at EVERY vertex (ix, iy)
    // -> eliminates flat-shaded per-triangle brightness jumps completely!
    float cell_mm = (2.12 * ent_r) / float(FLARE_GRID - 1);
    float pupil_cell_area_uv = (cell_mm * cell_mm) / (24.0 * 24.0 * max(aspectRatio, 0.25));

    float v_caustic = 0.0;
    if (s_valid[lid] > 0.5) {
        int xm = max(ix - 1, 0);
        int xp = min(ix + 1, FLARE_GRID - 1);
        int ym = max(iy - 1, 0);
        int yp = min(iy + 1, FLARE_GRID - 1);

        int id_l = iy * FLARE_GRID + xm;
        int id_r = iy * FLARE_GRID + xp;
        int id_d = ym * FLARE_GRID + ix;
        int id_u = yp * FLARE_GRID + ix;

        vec2 p_c = s_grid[lid].xy;
        vec2 p_l = (s_valid[id_l] > 0.5) ? s_grid[id_l].xy : p_c;
        vec2 p_r = (s_valid[id_r] > 0.5) ? s_grid[id_r].xy : p_c;
        vec2 p_d = (s_valid[id_d] > 0.5) ? s_grid[id_d].xy : p_c;
        vec2 p_u = (s_valid[id_u] > 0.5) ? s_grid[id_u].xy : p_c;

        float sx = (s_valid[id_l] > 0.5 && s_valid[id_r] > 0.5 && xp > xm) ? float(xp - xm) : 1.0;
        float sy = (s_valid[id_d] > 0.5 && s_valid[id_u] > 0.5 && yp > ym) ? float(yp - ym) : 1.0;
        vec2 du_dx = (p_r - p_l) / sx;
        vec2 du_dy = (p_u - p_d) / sy;

        float abs_det = abs(du_dx.x * du_dy.y - du_dx.y * du_dy.x);
        // Smooth physical solar-disc-convolved caustic ceiling (prevents razor-sharp fold creases!)
        float raw_c = pupil_cell_area_uv / max(abs_det, pupil_cell_area_uv * 0.25);
        // Gently feather singular caustic folds where det collapses toward 0
        float fold_feather = smoothstep(0.0, pupil_cell_area_uv * 0.08, abs_det);
        v_caustic = ((raw_c * 2.4) / (raw_c + 2.4)) * mix(0.45, 1.0, fold_feather);
    }
    s_caustic_raw[lid] = v_caustic;

    memoryBarrierShared();
    barrier();

    // 1-pass 3x3 binomial smoothing of vertex caustic intensity across the pupil grid
    // guarantees silky C1-like optical transitions with zero piecewise-linear facets!
    float c_sum = 0.0;
    float w_sum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = iy + dy;
        if (ny < 0 || ny >= FLARE_GRID) continue;
        float wy = (dy == 0) ? 2.0 : 1.0;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = ix + dx;
            if (nx < 0 || nx >= FLARE_GRID) continue;
            int nid = ny * FLARE_GRID + nx;
            if (s_valid[nid] > 0.5) {
                float w = wy * ((dx == 0) ? 2.0 : 1.0);
                c_sum += s_caustic_raw[nid] * w;
                w_sum += w;
            }
        }
    }
    s_caustic_smooth[lid] = (w_sum > 1e-4) ? (c_sum / w_sum) : 0.0;

    // Write vertex grid & smooth (barrel_r, caustic) to SSBO (1 thread per vertex)
    int vert_dst = ghost_id * FLARE_GRID_VERTS + lid;
    lens_flare.grid_uv_stop[vert_dst] = s_grid[lid];
    lens_flare.grid_br_caustic[vert_dst] = vec2(s_barrel_r[lid], s_caustic_smooth[lid]);

    // Threads 0..15 build the 4x4 = 16 macro-block AABBs (each covers 3x3 quads = 4x4 vertices)
    if (lid < FLARE_MACRO_BLOCKS) {
        int mx = lid & 3;
        int my = lid >> 2;
        vec2 bmin = vec2( 1e5);
        vec2 bmax = vec2(-1e5);
        int ok_cnt = 0;
        for (int dy = 0; dy <= 3; ++dy) {
            for (int dx = 0; dx <= 3; ++dx) {
                int vidx = (my * 3 + dy) * FLARE_GRID + (mx * 3 + dx);
                if (s_valid[vidx] > 0.5) {
                    vec2 u = s_grid[vidx].xy;
                    bmin = min(bmin, u);
                    bmax = max(bmax, u);
                    ok_cnt++;
                }
            }
        }
        vec2 pad = abs(s_disp_uv) + vec2(0.005);
        if (ok_cnt >= 3) {
            lens_flare.macro_aabb[ghost_id * FLARE_MACRO_BLOCKS + lid] = vec4(bmin - pad, bmax + pad);
        } else {
            lens_flare.macro_aabb[ghost_id * FLARE_MACRO_BLOCKS + lid] = vec4(2.0, 2.0, -2.0, -2.0);
        }
    }

    // Thread 0 reduces overall ghost AABB and average MgF2 thin-film Airy tint
    if (lid == 0) {
        vec2 gmin = vec2( 1e5);
        vec2 gmax = vec2(-1e5);
        vec3 airy_sum = vec3(0.0);
        float v_cnt = 0.0;
        for (int i = 0; i < FLARE_GRID_VERTS; ++i) {
            if (s_valid[i] > 0.5) {
                vec2 u = s_grid[i].xy;
                gmin = min(gmin, u);
                gmax = max(gmax, u);
                airy_sum += s_airy[i];
                v_cnt += 1.0;
            }
        }

        vec2 pad = abs(s_disp_uv) + vec2(0.006);
        gmin -= pad;
        gmax += pad;

        float max_span_x = (design == 2u) ? 1.45 : 0.92;
        bool on_screen = (v_cnt >= 4.0)
            && (gmax.x > 0.0 && gmin.x < 1.0 && gmax.y > 0.0 && gmin.y < 1.0)
            && (gmax.x - gmin.x < max_span_x && gmax.y - gmin.y < 0.92);

        if (!on_screen) {
            lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
        } else {
            vec3 avg_airy = airy_sum / max(v_cnt, 1.0);
            float warmth = clamp(camera_state.eff_coating_warmth, -1.0, 1.0);
            vec3 coat_bias = (warmth >= 0.0)
                ? mix(vec3(1.0), vec3(1.22, 0.98, 0.74), warmth)
                : mix(vec3(1.0), vec3(0.70, 0.96, 1.38), -warmth);

            // Physically calibrated 2-bounce Airy energy: keeps polygonal ghosts crisp
            // & jewel-like without washing out the scene!
            vec3 ghost_col = src_ra.rgb * avg_airy * coat_bias * (src_dv.w * ghost_str * 1.15);
            float max_c = max_of(ghost_col);
            float exposure = camera_get_exposure();
            if (max_c * exposure < 0.0012) {
                lens_flare.ghost_aabb[ghost_id] = vec4(2.0, 2.0, -2.0, -2.0);
            } else {
                float cap_c = 1.8 / max(exposure, 0.05);
                if (max_c > cap_c) {
                    ghost_col *= (cap_c + 0.35 * cap_c * log2(max_c / cap_c)) / max_c;
                }
                lens_flare.ghost_aabb[ghost_id] = vec4(gmin, gmax);
                lens_flare.ghost_meta[ghost_id] = vec4(s_disp_uv, pupil_cell_area_uv, float(src_idx));
                lens_flare.ghost_tint[ghost_id] = vec4(ghost_col, 1.0);
            }
        }
    }
}
