#if !defined INCLUDE_POST_PROCESSING_DOF_COMMON
#define INCLUDE_POST_PROCESSING_DOF_COMMON

// Shared physical thin-lens Depth of Field math (composite2_a / 2_b / 2).
//   - Exact thin-lens signed Circle of Confusion in vertical screen UV units
//     (negative = near foreground in front of focus, positive = far background).
//   - Full camera optics including foreground hand depth (via fix_hand_depth).
//   - Conformal polygonal N-blade iris warp + anamorphic squeeze + cat's-eye
//     mechanical vignetting + subtle longitudinal chromatic aberration (LoCA).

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

// Signed physical Thin-Lens CoC in vertical screen height units:
//   CoC_uv = (f_m * f_mm) / (N * sensor_h_mm * max(z_focus - f_m, 0.05))
//            * (z - z_focus) / z
// Negative = foreground (near), Positive = background (far).
float dof_signed_coc_uv(float z_m) {
    float z_focus = clamp(camera_state.focus_distance_m, 0.20, 250.0);
    float f_m = clamp(camera_state.focal_length_mm, 8.0, 400.0) * 0.001;
    float coc_scale = clamp(camera_state.coc_scale, 1e-5, 2.0);

    float denom = max(z_focus - f_m, 0.05);
    float raw_coc = (coc_scale / denom) * ((z_m - z_focus) / max(z_m, 0.20));
    raw_coc *= float(DOF_INTENSITY);

    // Dead-zone sub-half-pixel transition keeps the in-focus plane razor sharp
    return clamp(raw_coc, -DOF_MAX_COC_UV, DOF_MAX_COC_UV);
}

// Disjoint quadrant layout inside full-res colortex13 (RGBA16F):
//   [0 .. half_res)                     : half-res (HDR rgb, signed_coc_uv)
//   [half_max.x + 0 .. half_res.x, 0..) : Far-field bokeh (rgb, weight)
//   [0.., half_max.y + 0 .. half_res.y) : Near-field bokeh (rgb, alpha)
void dof_quadrant_sizes(ivec2 full_res, out ivec2 half_max, out ivec2 half_res) {
    half_max = max(full_res >> 1, ivec2(1));
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));
    half_res = clamp(act_res >> 1, ivec2(1), half_max);
}

// Warp unit-disc sample p (|p| <= 1) smoothly into an N-bladed curved polygonal
// camera iris diaphragm with optional anamorphic squeeze.
vec2 dof_warp_aperture(vec2 p, float blades, float curvature, float anamorphic) {
    float r = length(p);
    if (r < 1e-5) {
        return vec2(0.0);
    }
    float ang = atan(p.y, p.x) + 0.190809; // Matches FFT iris orientation (~11 deg)
    float sector = tau / max(blades, 5.0);
    float local_ang = mod(ang + 0.5 * sector, sector) - 0.5 * sector;
    float r_poly = cos(0.5 * sector) / max(cos(local_ang), 1e-4);

    // Normalize polygon radius so its area matches the unit circle
    float r_bound = mix(r_poly, 1.0, clamp01(curvature));
    vec2 warped = p * r_bound;

    // Anamorphic front element stretches bokeh vertically (squeezes horizontally)
    warped.x *= rcp(clamp(anamorphic, 1.0, 2.0));
    return warped;
}

// Mechanical barrel vignetting ("cat's-eye" bokeh clipping toward screen corners).
// Stronger at wide apertures (f/1.4..f/2.8), fades naturally when stopped down.
float dof_catseye_weight(vec2 unit_p, vec2 screen_uv, float f_stop, float strength) {
    if (strength <= 1e-4) {
        return 1.0;
    }
    vec2 from_center = (screen_uv - 0.5) * 2.0;
    float r_scr = length(from_center);
    if (r_scr < 0.05) {
        return 1.0;
    }
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float shift = strength * wide_open * 0.72 * smoothstep(0.10, 1.25, r_scr);
    vec2 clip_center = (from_center / r_scr) * shift;
    float d = length(unit_p - clip_center);
    return 1.0 - smoothstep(0.88, 1.04, d);
}

// Subtle longitudinal chromatic aberration (LoCA) on bokeh disc rims:
//   - Far background bokeh rims shift gently green-cyan
//   - Near foreground bokeh rims shift gently magenta-purple
// Energy-neutral on average across the bokeh disc!
vec3 dof_loca_tint(float r_norm, float signed_coc, float strength) {
    if (strength <= 1e-4) {
        return vec3(1.0);
    }
    float rim = smoothstep(0.45, 1.0, r_norm) * strength * 0.24;
    if (signed_coc > 0.0) {
        // Far background: subtle green-cyan outer rim, warm inner balance
        return vec3(1.0 - 0.55 * rim, 1.0 + 0.45 * rim, 1.0 + 0.10 * rim);
    } else {
        // Near foreground: subtle magenta outer rim
        return vec3(1.0 + 0.45 * rim, 1.0 - 0.55 * rim, 1.0 + 0.25 * rim);
    }
}

#endif // INCLUDE_POST_PROCESSING_DOF_COMMON
