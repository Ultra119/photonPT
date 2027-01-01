#ifndef INCLUDE_POST_PROCESSING_MORPH_AA
#define INCLUDE_POST_PROCESSING_MORPH_AA

// Single-pass local morphological edge anti-aliasing shared by composite21
// (MLAA, LDR Rec.709) and composite4 (held-item AA in HDR Rec.2020).

vec3 morph_karis_fwd(vec3 rgb, float exposure) {
    float l = dot(max0(rgb), luminance_weights_rec2020) * exposure;
    return max0(rgb) * rcp(1.0 + l);
}

vec3 morph_karis_inv(vec3 rgb, float exposure) {
    float l = dot(max0(rgb), luminance_weights_rec2020) * exposure;
    return max0(rgb) * rcp(max(1.0 - l, 1e-4));
}

float morph_perceptual_luma_ldr(vec3 rgb) {
    return sqrt(max0(dot(max0(rgb), luminance_weights_rec709)));
}

float morph_perceptual_luma_hdr(vec3 rgb, float exposure) {
    float l = dot(max0(rgb), luminance_weights_rec2020) * exposure;
    return sqrt(l * rcp(1.0 + l));
}

float morph_step_scale(int iter) {
    // Arithmetic schedule (1, 1, 1, 1.5, 2, 2, 4, 4) up to 16.5 px each side.
    if (iter < 3) return 1.0;
    if (iter == 3) return 1.5;
    if (iter < 6) return 2.0;
    return 4.0;
}

vec3 morph_aa_core(
    sampler2D color_tex,
    ivec2 texel,
    ivec2 active_size,
    ivec2 tex_size,
    bool is_hdr,
    float exposure
) {
    ivec2 last_texel = max(active_size - 1, ivec2(0));
    ivec2 c_px = clamp(texel, ivec2(0), last_texel);

    vec3 c_raw = max0(texelFetch(color_tex, c_px, 0).rgb);
    vec3 n_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2( 0,  1), ivec2(0), last_texel), 0).rgb);
    vec3 s_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2( 0, -1), ivec2(0), last_texel), 0).rgb);
    vec3 w_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2(-1,  0), ivec2(0), last_texel), 0).rgb);
    vec3 e_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2( 1,  0), ivec2(0), last_texel), 0).rgb);

    float l_c = is_hdr ? morph_perceptual_luma_hdr(c_raw, exposure) : morph_perceptual_luma_ldr(c_raw);
    float l_n = is_hdr ? morph_perceptual_luma_hdr(n_raw, exposure) : morph_perceptual_luma_ldr(n_raw);
    float l_s = is_hdr ? morph_perceptual_luma_hdr(s_raw, exposure) : morph_perceptual_luma_ldr(s_raw);
    float l_w = is_hdr ? morph_perceptual_luma_hdr(w_raw, exposure) : morph_perceptual_luma_ldr(w_raw);
    float l_e = is_hdr ? morph_perceptual_luma_hdr(e_raw, exposure) : morph_perceptual_luma_ldr(e_raw);

    float l_min = min(l_c, min(min(l_n, l_s), min(l_w, l_e)));
    float l_max = max(l_c, max(max(l_n, l_s), max(l_w, l_e)));
    float l_range = l_max - l_min;

    // Fast cross early-out before fetching corners or walking edge spans.
    // Include subtle chroma edge awareness for isoluminant colored block borders.
    vec3 c_ref = is_hdr ? morph_karis_fwd(c_raw, exposure) : c_raw;
    vec3 n_ref = is_hdr ? morph_karis_fwd(n_raw, exposure) : n_raw;
    vec3 s_ref = is_hdr ? morph_karis_fwd(s_raw, exposure) : s_raw;
    vec3 w_ref = is_hdr ? morph_karis_fwd(w_raw, exposure) : w_raw;
    vec3 e_ref = is_hdr ? morph_karis_fwd(e_raw, exposure) : e_raw;

    float chroma_delta = max(
        max(max_of(abs(n_ref - c_ref)), max_of(abs(s_ref - c_ref))),
        max(max_of(abs(w_ref - c_ref)), max_of(abs(e_ref - c_ref)))
    );
    float edge_signal = max(l_range, 0.45 * chroma_delta);
    float edge_thresh = max(0.036, l_max * 0.125);
    if (edge_signal < edge_thresh) {
        return c_raw;
    }

    // Fetch 4 diagonal corners only for active edge pixels
    vec3 nw_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2(-1,  1), ivec2(0), last_texel), 0).rgb);
    vec3 ne_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2( 1,  1), ivec2(0), last_texel), 0).rgb);
    vec3 sw_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2(-1, -1), ivec2(0), last_texel), 0).rgb);
    vec3 se_raw = max0(texelFetch(color_tex, clamp(c_px + ivec2( 1, -1), ivec2(0), last_texel), 0).rgb);

    float l_nw = is_hdr ? morph_perceptual_luma_hdr(nw_raw, exposure) : morph_perceptual_luma_ldr(nw_raw);
    float l_ne = is_hdr ? morph_perceptual_luma_hdr(ne_raw, exposure) : morph_perceptual_luma_ldr(ne_raw);
    float l_sw = is_hdr ? morph_perceptual_luma_hdr(sw_raw, exposure) : morph_perceptual_luma_ldr(sw_raw);
    float l_se = is_hdr ? morph_perceptual_luma_hdr(se_raw, exposure) : morph_perceptual_luma_ldr(se_raw);

    float l_ns = l_n + l_s;
    float l_we = l_w + l_e;
    float l_west_c = l_sw + l_nw;
    float l_east_c = l_se + l_ne;
    float l_south_c = l_sw + l_se;
    float l_north_c = l_nw + l_ne;

    float edge_h = abs(-2.0 * l_w + l_west_c)
        + abs(-2.0 * l_c + l_ns) * 2.0
        + abs(-2.0 * l_e + l_east_c);
    float edge_v = abs(-2.0 * l_n + l_north_c)
        + abs(-2.0 * l_c + l_we) * 2.0
        + abs(-2.0 * l_s + l_south_c);
    bool is_horiz = edge_h >= edge_v;

    float l_neg = is_horiz ? l_s : l_w;
    float l_pos = is_horiz ? l_n : l_e;
    float g_neg = l_neg - l_c;
    float g_pos = l_pos - l_c;
    bool neg_steepest = abs(g_neg) >= abs(g_pos);

    float grad_thresh = 0.25 * max(abs(g_neg), abs(g_pos));
    float l_local_avg = 0.5 * ((neg_steepest ? l_neg : l_pos) + l_c);

    vec2 inv_tex = vec2(rcp(float(max(tex_size.x, 1))), rcp(float(max(tex_size.y, 1))));
    vec2 uv_min = 0.5 * inv_tex;
    vec2 uv_max = (vec2(active_size) - 0.5) * inv_tex;
    vec2 center_uv = (vec2(c_px) + 0.5) * inv_tex;

    float perp_step = is_horiz ? inv_tex.y : inv_tex.x;
    if (neg_steepest) {
        perp_step = -perp_step;
    }

    vec2 cur_uv = center_uv;
    if (is_horiz) {
        cur_uv.y += perp_step * 0.5;
    } else {
        cur_uv.x += perp_step * 0.5;
    }

    vec2 tangent = is_horiz ? vec2(inv_tex.x, 0.0) : vec2(0.0, inv_tex.y);
    vec2 uv1 = cur_uv - tangent;
    vec2 uv2 = cur_uv + tangent;

    float l_end1 = 0.0;
    float l_end2 = 0.0;
    bool done1 = false;
    bool done2 = false;

    for (int iter = 0; iter < 8; ++iter) {
        if (!done1) {
            vec3 s1 = max0(textureLod(color_tex, clamp(uv1, uv_min, uv_max), 0.0).rgb);
            l_end1 = (is_hdr ? morph_perceptual_luma_hdr(s1, exposure) : morph_perceptual_luma_ldr(s1)) - l_local_avg;
            done1 = abs(l_end1) >= grad_thresh;
        }
        if (!done2) {
            vec3 s2 = max0(textureLod(color_tex, clamp(uv2, uv_min, uv_max), 0.0).rgb);
            l_end2 = (is_hdr ? morph_perceptual_luma_hdr(s2, exposure) : morph_perceptual_luma_ldr(s2)) - l_local_avg;
            done2 = abs(l_end2) >= grad_thresh;
        }
        if (done1 && done2) {
            break;
        }
        float step_mul = morph_step_scale(iter);
        if (!done1) uv1 -= tangent * step_mul;
        if (!done2) uv2 += tangent * step_mul;
    }

    float dist1 = is_horiz ? (center_uv.x - uv1.x) : (center_uv.y - uv1.y);
    float dist2 = is_horiz ? (uv2.x - center_uv.x) : (uv2.y - center_uv.y);
    bool dir1_closer = dist1 < dist2;
    float dist_min = min(dist1, dist2);
    float span = max(dist1 + dist2, 1e-6);

    float edge_offset = max0(0.5 - dist_min / span);
    bool center_darker = l_c < l_local_avg;
    bool valid_var = ((dir1_closer ? l_end1 : l_end2) < 0.0) != center_darker;
    float final_blend = valid_var ? edge_offset : 0.0;

    // Conservative sub-pixel aliasing blend (0.28 cap vs FXAA's blurry 0.75):
    // smooths thin 1-pixel stair-steps without softening crisp Minecraft textures.
    float l_avg9 = (2.0 * (l_ns + l_we) + l_west_c + l_east_c) * (1.0 / 12.0);
    float sp = clamp01(abs(l_avg9 - l_c) / max(l_range, 1e-4));
    float sp_s = sp * sp * (3.0 - 2.0 * sp);
    float subpixel_blend = sp_s * sp_s * 0.28;
    final_blend = clamp(max(final_blend, subpixel_blend), 0.0, 0.5);

    // Blend directly in registers with the exact steepest perpendicular neighbor
    // (saves a texture fetch, avoids out-of-viewport bleed under RENDER_SCALE < 1,
    // and stays energy-clean in Karis space for HDR held items).
    vec3 neighbor_ref = is_horiz
        ? (neg_steepest ? s_ref : n_ref)
        : (neg_steepest ? w_ref : e_ref);
    vec3 blended_ref = mix(c_ref, neighbor_ref, final_blend);
    return is_hdr ? morph_karis_inv(blended_ref, exposure) : blended_ref;
}

vec3 morph_aa_ldr(sampler2D color_tex, ivec2 texel, ivec2 tex_size) {
    return morph_aa_core(color_tex, texel, tex_size, tex_size, false, 1.0);
}

vec3 morph_aa_hdr(sampler2D color_tex, ivec2 texel, ivec2 active_size, ivec2 tex_size, float exposure) {
    return morph_aa_core(color_tex, texel, active_size, tex_size, true, exposure);
}

#endif // INCLUDE_POST_PROCESSING_MORPH_AA
