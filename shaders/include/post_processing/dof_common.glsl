#if !defined INCLUDE_POST_PROCESSING_DOF_COMMON
#define INCLUDE_POST_PROCESSING_DOF_COMMON

// Shared physical thin-lens Depth of Field math (composite2_a / 2_b / 2_c / 2_d / 2).
//   - Exact thin-lens signed Circle of Confusion in vertical screen UV units
//     (negative = near foreground in front of focus, positive = far background).
//   - Petzval field curvature (curved diopter focal surface toward frame corners).
//   - Conformal polygonal N-blade iris warp + anamorphic squeeze + Petzval/Helios
//     Swirly Bokeh tangential stretch + mechanical cat's-eye corner vignetting.
//   - Physically sign-flipping Spherical Aberration bokeh profile (creamy portrait
//     core vs vintage Trioplan/Helios soap-bubble ring, exact unit-disc energy = 1).
//   - Longitudinal chromatic aberration (LoCA: green-cyan far / magenta near).

const float DOF_MAX_COC_UV = 0.042; // ~45 px radius (~90 px bokeh diameter) at 1080p

#ifdef INCLUDE_UTILITY_SPACE_CONVERSION
// Compute linear positive view-space distance in meters (handling both held hand
// and Distant Horizons / Voxy LoD terrain seamlessly).
float dof_linear_depth_m(
    sampler2D depth_tex,
    ivec2 texel,
    vec2 uv_full,
    out bool is_sky
) {
    float depth = texelFetch(depth_tex, texel, 0).x;
    is_sky = false;

    if (depth < 1.0 - 1e-6) {
        bool is_hand;
        fix_hand_depth(depth, is_hand);
        float z_m = screen_to_view_space_depth(gbufferProjectionInverse, depth);
        return clamp(z_m, 0.22, 10000.0);
    }

#ifdef LOD_MOD_ACTIVE
    ivec2 lod_size = textureSize(lod_depth_tex, 0);
    ivec2 lod_texel = clamp(
        ivec2(uv_full * vec2(lod_size) * lod_depth_tex_scale),
        ivec2(0),
        max(lod_size - 1, ivec2(0))
    );
    float depth_lod = texelFetch(lod_depth_tex, lod_texel, 0).x;
    if (is_lod_terrain(depth, depth_lod)) {
        return clamp(
            screen_to_view_space_depth(lod_projection_matrix_inverse, depth_lod),
            0.22,
            10000.0
        );
    }
#endif

    is_sky = true;
    return 10000.0;
}
#endif // INCLUDE_UTILITY_SPACE_CONVERSION

// Signed physical Thin-Lens CoC in vertical screen height units with Petzval
// field curvature (in Movie mode, focal surface curves inward toward corners):
//   CoC_uv = (f_m * f_mm) / (N * sensor_h_mm * max(z_focus - f_m, 0.05))
//            * (z - z_focus) / z
// Negative = foreground (near), Positive = background (far).
float dof_signed_coc_uv_at(float z_m, vec2 screen_uv) {
    float z_focus = clamp(camera_state.focus_distance_m, 0.20, 250.0);
    float f_m = clamp(camera_state.focal_length_mm, 8.0, 400.0) * 0.001;
    float coc_scale = clamp(camera_state.coc_scale, 1e-5, 2.0);

#if POSTFX_MODE == POSTFX_MODE_MOVIE
    float curv = clamp01(camera_state.eff_field_curvature);
    if (curv > 1e-4) {
        vec2 d = camera_sensor_norm_pos(screen_uv);
        float r2 = dot(d, d); // 0 at optical axis, <= 1 inside lens image circle
        // Physical diopter shift along a Petzval sphere (stronger wide open)
        float wide_open = 1.0 - smoothstep(1.4, 8.0, clamp(camera_state.f_stop, 1.0, 22.0));
        float inv_zf = rcp(z_focus) + curv * (0.35 + 0.65 * wide_open) * r2 * 0.095;
        z_focus = clamp(rcp(inv_zf), 0.20, 250.0);
    }
#endif

    float denom = max(z_focus - f_m, 0.05);
    float raw_coc = (coc_scale / denom) * ((z_m - z_focus) / max(z_m, 0.20));
    raw_coc *= float(DOF_INTENSITY);

    return clamp(raw_coc, -DOF_MAX_COC_UV, DOF_MAX_COC_UV);
}

float dof_signed_coc_uv(float z_m) {
    return dof_signed_coc_uv_at(z_m, vec2(0.5));
}

// Disjoint quadrant layout inside full-res colortex13 (RGBA16F):
//   BL [0 .. half_res)                                  : half-res (HDR rgb, signed_coc_uv) [Mip0]
//   BR [half_max.x + 0 .. half_res.x, 0 .. half_res.y)  : Far-field bokeh (rgb, far_conf)
//   TL [0 .. half_res.x, half_max.y + 0 .. half_res.y)  : Near-field bokeh (rgb, alpha)
//   TR bottom-left [half_max + tile]                    : 16x16 tile max (near_norm, far_norm)
//   TR upper-left  [mip1_orig + (hpos >> 1)]            : Quarter-res Far-only prefilter (Mip1)
//   TR upper-right [mip2_orig + (hpos >> 2)]            : Eighth-res Far-only prefilter (Mip2)
void dof_quadrant_sizes(ivec2 full_res, out ivec2 half_max, out ivec2 half_res) {
    half_max = max(full_res >> 1, ivec2(1));
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));
    half_res = clamp(act_res >> 1, ivec2(1), half_max);
}

void dof_far_mip_layout(
    ivec2 half_max,
    ivec2 half_res,
    out ivec2 mip1_orig,
    out ivec2 mip1_res,
    out ivec2 mip2_orig,
    out ivec2 mip2_res
) {
    int tiles_y = (half_res.y + 15) >> 4;
    mip1_res = max((half_res + 1) >> 1, ivec2(1));
    mip2_res = max((half_res + 3) >> 2, ivec2(1));
    int mip_y0 = half_max.y + tiles_y + 2;
    mip1_orig = ivec2(half_max.x, mip_y0);
    mip2_orig = ivec2(half_max.x + mip1_res.x + 2, mip_y0);
}

// Radius of an N-bladed curved polygonal iris along angle of vector p.
float dof_polygon_bound_r(vec2 p, float blades, float curvature) {
    float ang = atan(p.y, p.x) + 0.190809; // Matches FFT iris orientation (~11 deg)
    float sector = tau / max(blades, 5.0);
    float local_ang = mod(ang + 0.5 * sector, sector) - 0.5 * sector;
    float r_poly = cos(0.5 * sector) / max(cos(local_ang), 1e-4);
    return mix(r_poly, 1.0, clamp01(curvature));
}

// Warp unit-disc sample p (|p| <= 1) smoothly into an N-bladed curved polygonal
// camera iris diaphragm with optional anamorphic squeeze.
vec2 dof_warp_aperture(vec2 p, float blades, float curvature, float anamorphic) {
    float r = length(p);
    if (r < 1e-5) {
        return vec2(0.0);
    }
    float r_bound = dof_polygon_bound_r(p, blades, curvature);
    vec2 warped = p * r_bound;

    // Anamorphic front element stretches bokeh vertically (squeezes horizontally)
    warped.x *= rcp(clamp(anamorphic, 1.0, 2.0));
    return warped;
}

// Petzval / Helios-44 Swirly Bokeh tangential astigmatism warp:
// Compresses off-axis bokeh discs radially and elongates them tangentially
// around the optical center when shooting wide open.
vec2 dof_warp_swirly(vec2 p, vec2 screen_uv, float f_stop, float swirl_str) {
    if (swirl_str <= 1e-4) {
        return p;
    }
    vec2 d = camera_sensor_norm_pos(screen_uv);
    float r_scr = length(d);
    if (r_scr < 0.06) {
        return p;
    }
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float s = clamp01(swirl_str * wide_open * smoothstep(0.08, 0.96, r_scr));
    if (s <= 1e-4) {
        return p;
    }
    vec2 r_hat = d / r_scr;
    vec2 t_hat = vec2(-r_hat.y, r_hat.x);
    float pr = dot(p, r_hat);
    float pt = dot(p, t_hat);
    float squeeze = mix(1.0, 0.50, s);
    float stretch = mix(1.0, 1.26, s);
    return r_hat * (pr * squeeze) + t_hat * (pt * stretch);
}

// Exact inverse of dof_warp_swirly (used by full-res analytic bokeh splatting).
vec2 dof_unwarp_swirly(vec2 p, vec2 screen_uv, float f_stop, float swirl_str) {
    if (swirl_str <= 1e-4) {
        return p;
    }
    vec2 d = camera_sensor_norm_pos(screen_uv);
    float r_scr = length(d);
    if (r_scr < 0.06) {
        return p;
    }
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float s = clamp01(swirl_str * wide_open * smoothstep(0.08, 0.96, r_scr));
    if (s <= 1e-4) {
        return p;
    }
    vec2 r_hat = d / r_scr;
    vec2 t_hat = vec2(-r_hat.y, r_hat.x);
    float pr = dot(p, r_hat);
    float pt = dot(p, t_hat);
    float inv_squeeze = rcp(mix(1.0, 0.50, s));
    float inv_stretch = rcp(mix(1.0, 1.26, s));
    return r_hat * (pr * inv_squeeze) + t_hat * (pt * inv_stretch);
}

// Mechanical barrel vignetting ("cat's-eye" bokeh clipping toward screen corners).
// Stronger at wide apertures (f/1.4..f/2.8), fades naturally when stopped down.
float dof_catseye_weight(vec2 unit_p, vec2 screen_uv, float f_stop, float strength) {
    if (strength <= 1e-4) {
        return 1.0;
    }
    vec2 from_center = camera_sensor_norm_pos(screen_uv);
    float r_scr = length(from_center);
    if (r_scr < 0.05) {
        return 1.0;
    }
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float shift = strength * wide_open * 0.68 * smoothstep(0.08, 0.96, r_scr);
    vec2 clip_center = (from_center / r_scr) * shift;
    float d = length(unit_p - clip_center);
    return 1.0 - smoothstep(0.88, 1.04, d);
}

// Physical Spherical Aberration radial energy distribution across unit bokeh disc.
// Exact integral normalization over unit disc: \int_0^1 2r * w(r) dr == 1.0!
// Flips sign physically across the focal plane:
//   - Over-corrected (sa_profile > 0, Trioplan/Helios):
//       Far bokeh  -> bright outer soap-bubble ring (hollow center)
//       Near bokeh -> creamy bright core with soft melting rim
//   - Under-corrected (sa_profile < 0, Cooke/Portrait):
//       Far bokeh  -> creamy bright core with melting edges
//       Near bokeh -> crisp outlined outer ring
float dof_sa_weight(float r_norm, float signed_coc, float sa_profile) {
    if (abs(sa_profile) <= 1e-4) {
        return 1.0;
    }
    float r = clamp01(r_norm);
    float r2 = r * r;
    float sa_eff = clamp(sa_profile, -1.0, 1.0) * ((signed_coc >= 0.0) ? 1.0 : -1.0);
    if (sa_eff > 0.0) {
        // Soap-bubble ring: \int_0^1 2r (0.42 + 1.74 r^4) dr = 0.42 + 0.58 = 1.00
        float ring = 0.42 + 1.74 * (r2 * r2);
        return mix(1.0, ring, sa_eff);
    } else {
        // Creamy portrait core: \int_0^1 2r (1.65 - 1.30 r^2) dr = 1.65 - 0.65 = 1.00
        float cream = 1.65 - 1.30 * r2;
        return mix(1.0, cream, -sa_eff);
    }
}

// Subtle longitudinal chromatic aberration (LoCA) on bokeh disc rims:
//   - Far background bokeh rims shift gently green-cyan
//   - Near foreground bokeh rims shift gently magenta-purple
// Energy-neutral on average across the bokeh disc!
vec3 dof_loca_tint(float r_norm, float signed_coc, float strength) {
    if (strength <= 1e-4) {
        return vec3(1.0);
    }
    float rim = smoothstep(0.45, 1.0, r_norm) * strength * 0.26;
    if (signed_coc > 0.0) {
        return vec3(1.0 - 0.55 * rim, 1.0 + 0.45 * rim, 1.0 + 0.10 * rim);
    } else {
        return vec3(1.0 + 0.45 * rim, 1.0 - 0.55 * rim, 1.0 + 0.25 * rim);
    }
}

#endif // INCLUDE_POST_PROCESSING_DOF_COMMON
