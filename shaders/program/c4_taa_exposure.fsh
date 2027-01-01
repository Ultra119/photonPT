// Unified temporal anti-aliasing and upscaling (composite4):
// native and scaled reconstruction, Blackman-Harris edge filter, Karis-space
// Catmull-Rom history, reactive entity/water masks, and held-item edge AA.

#include "/include/global.glsl"

layout(location = 0) out vec4 result;

#ifdef TAA
layout(location = 1) out vec2 depth_and_history;
/* RENDERTARGETS: 5,15 */
#else
/* RENDERTARGETS: 5 */
#endif

in vec2 uv;

// Uniforms

uniform sampler2D colortex0; // Pre-AA HDR scene color (active_size)
#ifdef TAA
uniform sampler2D colortex5; // Persistent scene history (full-res)
uniform sampler2D colortex1; // G-buffer 0 (material_mask + entity tag + flat normal)
uniform sampler2D colortex2; // Optical glass filter (.a >= 0.20)
#if (POSTFX_MODE == POSTFX_MODE_MOVIE && defined CAMERA_DOF) \
    || (POSTFX_MODE != POSTFX_MODE_MOVIE && defined DOF)
#define TAA_DOF_AWARE
uniform sampler2D colortex13; // BL: (rgb, signed_coc), TL: Near bokeh (rgb, alpha)
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
uniform sampler2D colortex7;  // Full-res analytic highlight bokeh splats
#endif
#endif
#ifndef LOD_MOD_ACTIVE
uniform sampler2D colortex15; // R: LoD combined depth, G: resolved TAA depth & class
#endif

uniform sampler2D depthtex0;
uniform sampler2D depthtex1;
uniform sampler2D depthtex2;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform float near;
uniform float far;
uniform int frameCounter;
uniform vec2 taa_offset;

#include "/include/utility/camera_motion.glsl"
#include "/include/misc/lod_mod_support.glsl"
#endif

#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/post_processing/camera_state.glsl"
#ifdef TAA_DOF_AWARE
#include "/include/post_processing/dof_common.glsl"
#endif
#include "/include/utility/color.glsl"
#ifdef TAA
#include "/include/post_processing/morph_aa.glsl"
#include "/include/post_processing/scene_history.glsl"
#endif

vec3 scene_color(ivec2 texel) {
    vec3 color = texelFetch(colortex0, texel, 0).rgb;
    return rtgi_finite(vec4(color, 0.0)) ? max0(color) : vec3(0.0);
}

#ifdef TAA
vec3 clip_aabb(vec3 history_ycocg, vec3 min_c, vec3 max_c, out bool clipped) {
    vec3 p_clip = 0.5 * (max_c + min_c);
    vec3 e_clip = 0.5 * (max_c - min_c);
    vec3 v_clip = history_ycocg - p_clip;
    vec3 v_unit = v_clip / max(e_clip, vec3(1e-4));
    float ma = max_of(abs(v_unit));
    clipped = ma > 1.0;
    return clipped ? (p_clip + v_clip / ma) : history_ycocg;
}

void accumulate_tap(
    ivec2 center_texel,
    ivec2 off,
    ivec2 last_texel,
    vec2 frac_off,
    float bh_k,
    float exposure,
    bool is_cross,
    inout vec3 recon_sum,
    inout float recon_w,
    inout vec3 cross_min,
    inout vec3 cross_max,
    inout vec3 box_min,
    inout vec3 box_max,
    inout vec3 m1,
    inout vec3 m2
) {
    ivec2 tp = clamp(center_texel + off, ivec2(0), last_texel);
    vec3 c_k = taa_karis_fwd(scene_color(tp), exposure);
    vec2 d = vec2(off) + frac_off;
    float w = exp(-bh_k * dot(d, d));
    recon_sum += c_k * w;
    recon_w += w;

    vec3 y = rgb_to_ycocg(c_k);
    if (is_cross) {
        cross_min = min(cross_min, y);
        cross_max = max(cross_max, y);
    }
    box_min = min(box_min, y);
    box_max = max(box_max, y);
    m1 += y;
    m2 += y * y;
}
#endif // TAA

#if (POSTFX_MODE == POSTFX_MODE_MOVIE || AUTO_EXPOSURE == AUTO_EXPOSURE_HISTOGRAM) \
    && DEBUG_VIEW == DEBUG_VIEW_HISTOGRAM
void draw_histogram(ivec2 texel, float exposure) {
    const int width = 512;
    const int height = 256;

    const vec3 white = vec3(1.0);
    const vec3 black = vec3(0.0);
    const vec3 red = vec3(1.0, 0.0, 0.0);
    const vec3 cyan = vec3(0.0, 0.8, 1.0);

    vec2 coord = texel / vec2(width, height);

    if (all(lessThan(texel, ivec2(width, height)))) {
        int index = clamp(int(HISTOGRAM_BINS * coord.x), 0, HISTOGRAM_BINS - 1);
        float threshold = coord.y;

        float pdf_val = camera_state.hist_pdf[index] * (float(HISTOGRAM_BINS) * 0.125);
        result.rgb = pdf_val > threshold ? black : white;

        float bin_f = HISTOGRAM_BINS * coord.x;
        float trim_edge = max(
            max0(1.0 - abs(bin_f - camera_state.hist_low_bin)),
            max0(1.0 - abs(bin_f - camera_state.hist_high_bin))
        );
        float median = max0(1.0 - abs(bin_f - camera_state.selected_bin));

        result.rgb = mix(result.rgb, cyan, 0.65 * trim_edge);
        result.rgb = mix(result.rgb, red, median) / max(exposure, 1e-4);
    }
}
#endif

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float exposure = max(camera_get_exposure(), 1e-4);

#ifdef TAA
    ivec2 size = textureSize(colortex0, 0);
    ivec2 active_size = rtgi_active_size(size);
    ivec2 last_texel = max(active_size - 1, ivec2(0));
    float lod_depth_r = texelFetch(colortex15, pixel, 0).r;

    vec2 jitter = rtgi_raster_jitter(taa_offset, size);
    vec2 raster_pixel = clamp(
        uv * vec2(size) * taau_render_scale + jitter,
        vec2(0.5),
        vec2(last_texel) + 0.5
    );
    ivec2 center_texel = clamp(ivec2(floor(raster_pixel)), ivec2(0), last_texel);

    TaaReceiver receiver = taa_classify_and_dilate(center_texel, last_texel, size, jitter, uv);
    depth_and_history = vec2(lod_depth_r, taa_pack_depth(receiver));

    // Held items (is_hand): independently animated by Minecraft with zero motion
    // vectors -> apply fast in-pass HDR morphological edge AA directly before
    // Bloom, FFT glare, DoF, Motion Blur, and Lens Distortion (0.00 ms composite21).
    if (receiver.kind == taa_hand) {
        vec3 hand_rgb = morph_aa_hdr(colortex0, center_texel, active_size, size, exposure);
        result = vec4(min(hand_rgb, vec3(65504.0)), 1.0);
#if (POSTFX_MODE == POSTFX_MODE_MOVIE || AUTO_EXPOSURE == AUTO_EXPOSURE_HISTOGRAM) \
    && DEBUG_VIEW == DEBUG_VIEW_HISTOGRAM
        draw_histogram(pixel, exposure);
#endif
        return;
    }

    float taa_s = clamp01(TAA_STRENGTH);
    // Split perceptual curve around default 0.50:
    //   0.00 -> ultra-light minimal AA (almost raw crisp frame)
    //   0.50 -> balanced AAA default (crisp block interiors + silky edges)
    //   1.00 -> maximum temporal stability (without motion bilinear blur)
    float taa_low = clamp01(1.0 - 2.0 * taa_s);
    float taa_high = clamp01(2.0 * taa_s - 1.0);

    vec2 previous_uv;
    TaaHistory history = taa_sample_history(receiver, pixel, uv, size, taa_s, exposure, previous_uv);

    float motion_px = history.stationary ? 0.0 : length((uv - previous_uv) * vec2(size));
    float motion_t = smoothstep(0.05, 1.50, motion_px);
    float stationary_w = 1.0 - smoothstep(0.01, 0.25, motion_px);

    // Sub-pixel Blackman-Harris / Gaussian sharpness on edges and upscaling.
    float static_bh_k = mix(mix(2.35, 3.10, taa_low), 2.05, taa_high);
    float moving_bh_k = mix(mix(2.85, 3.40, taa_low), 2.55, taa_high);
    float bh_k = mix(static_bh_k, moving_bh_k, motion_t);
#ifdef TAAU
    bh_k = max(bh_k, 2.55);
#endif
    vec2 frac_off = (vec2(center_texel) + 0.5) - raster_pixel;

    // Center tap initializes streaming 3x3 neighborhood accumulators
    vec3 center_k = taa_karis_fwd(scene_color(center_texel), exposure);
    float center_w = exp(-bh_k * dot(frac_off, frac_off));
    vec3 recon_sum = center_k * center_w;
    float recon_w = center_w;

    vec3 center_y = rgb_to_ycocg(center_k);
    vec3 cross_min = center_y;
    vec3 cross_max = center_y;
    vec3 box_min = center_y;
    vec3 box_max = center_y;
    vec3 m1 = center_y;
    vec3 m2 = center_y * center_y;

    // 4 cardinal taps
    accumulate_tap(center_texel, ivec2( 0,  1), last_texel, frac_off, bh_k, exposure, true,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);
    accumulate_tap(center_texel, ivec2( 0, -1), last_texel, frac_off, bh_k, exposure, true,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);
    accumulate_tap(center_texel, ivec2(-1,  0), last_texel, frac_off, bh_k, exposure, true,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);
    accumulate_tap(center_texel, ivec2( 1,  0), last_texel, frac_off, bh_k, exposure, true,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);

    // 4 corner taps
    accumulate_tap(center_texel, ivec2(-1,  1), last_texel, frac_off, bh_k, exposure, false,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);
    accumulate_tap(center_texel, ivec2( 1,  1), last_texel, frac_off, bh_k, exposure, false,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);
    accumulate_tap(center_texel, ivec2(-1, -1), last_texel, frac_off, bh_k, exposure, false,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);
    accumulate_tap(center_texel, ivec2( 1, -1), last_texel, frac_off, bh_k, exposure, false,
                   recon_sum, recon_w, cross_min, cross_max, box_min, box_max, m1, m2);

    vec3 bh_k_color = recon_sum * rcp(max(recon_w, 1e-5));
    bool is_sky = (receiver.kind == taa_sky);

    float dist_cam = is_sky ? far : length(receiver.view_pos);
    float dist_factor = 1.0 - exp2(-0.025 * dist_cam);

    // Distance-attenuated water reactivity:
    //   - Near animated waves (<= 16 m): strict zero-ghost reactivity (1.0)
    //   - Distant flattened/mirror water (>= 48 m or LoD water): waves are
    //     footprint-filtered flat and distant SSR runs 1-ray dithered march,
    //     so let TAA stabilize reflections cleanly without jitter.
    float water_react = (receiver.is_reactive_water && receiver.kind != taa_lod_translucent)
        ? (1.0 - smoothstep(16.0, 48.0, dist_cam))
        : 0.0;

    // Grazing angle factor: ramps cleanly toward 1.0 on 170-179 deg block faces
    // and distant grazing water planes where reflections/edges shimmer & crawl.
    float grazing = (receiver.has_plane && !receiver.is_entity)
        ? smoothstep(0.36, 0.06, receiver.nov) * (1.0 - water_react)
        : 0.0;

    // Edge-adaptive sub-pixel reconstruction:
    //   - On geometric block edges, 90-deg creases, foliage cutouts & grazing faces:
    //     apply full Blackman-Harris reconstruction (clean, non-crawling edges).
    //   - Inside flat block faces (native resolution): keep 1-tap center_k so
    //     block textures stay sharp.
#ifdef TAAU
    vec3 current_k = bh_k_color;
#else
    float edge_bh_w = max(receiver.geo_edge, grazing);
    float interior_bh_w = 0.25 * taa_high * stationary_w * (is_sky ? 0.0 : 1.0);
    float bh_mix = clamp01(max(edge_bh_w * mix(1.0, 0.35, taa_low), interior_bh_w));
    vec3 current_k = mix(center_k, bh_k_color, bh_mix);
#endif

    if (!history.valid) {
        vec3 init_rgb = taa_karis_inv(current_k, exposure);
        result = vec4(min(init_rgb, vec3(65504.0)), 1.0);
#if (POSTFX_MODE == POSTFX_MODE_MOVIE || AUTO_EXPOSURE == AUTO_EXPOSURE_HISTOGRAM) \
    && DEBUG_VIEW == DEBUG_VIEW_HISTOGRAM
        draw_histogram(pixel, exposure);
#endif
        return;
    }

    // CoC & Analytic Highlight Bokeh Splat aware history rejection (Movie & Gameplay DoF)
    float dof_reject = 0.0;
    float dof_min_alpha = 0.0;
#ifdef TAA_DOF_AWARE
    ivec2 dof_half_max, dof_half_res;
    dof_quadrant_sizes(size, dof_half_max, dof_half_res);
    vec2 dof_inv_full = vec2(rcp(float(size.x)), rcp(float(size.y)));
    vec2 dof_sub_min = 0.5 * dof_inv_full;
    vec2 dof_sub_size = vec2(dof_half_res) * dof_inv_full;
    vec2 dof_local_uv = clamp(uv * dof_sub_size, dof_sub_min, dof_sub_size - dof_sub_min);
    vec2 dof_near_origin = vec2(0.0, float(dof_half_max.y)) * dof_inv_full;

    float dof_signed_coc = textureLod(colortex13, dof_local_uv, 0.0).a;
    float dof_near_alpha = clamp01(textureLod(colortex13, dof_near_origin + dof_local_uv, 0.0).a);
    float dof_coc_px = abs(dof_signed_coc) * float(max(last_texel.y + 1, 1));

    float dof_splat_w = 0.0;
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
    vec3 dof_splat_rgb = max0(texelFetch(colortex7, center_texel, 0).rgb);
    float dof_splat_luma = dot(dof_splat_rgb, luminance_weights_rec2020);
    float dof_curr_luma = max(dot(scene_color(center_texel), luminance_weights_rec2020), 1e-4);
    dof_splat_w = smoothstep(0.06, 0.40, dof_splat_luma / dof_curr_luma);
#endif

    float dof_change = max(motion_t, clamp01(camera_state.focus_vel * 12.0));
    float near_edge = smoothstep(0.04, 0.55, dof_near_alpha);
    float far_defocus = smoothstep(1.5, 9.0, dof_coc_px);

    dof_min_alpha = max(
        near_edge * mix(0.18, 0.90, dof_change),
        max(
            dof_splat_w * mix(0.28, 0.96, dof_change),
            far_defocus * dof_change * 0.55
        )
    );
    dof_reject = max(near_edge * 0.85, max(dof_splat_w, far_defocus * 0.55)) * dof_change;
#endif

    // YCoCg variance clipping:
    //   - Wide & sub-pixel-coverage-preserving when static or on grazing edges
    //   - Always tight & crisp in motion (even at TAA_STRENGTH = 1.0 -> zero smear)
    //   - Strict zero-ghost clamp on entities/mobs/particles & water
    vec3 mu = m1 * (1.0 / 9.0);
    vec3 sigma = sqrt(max0(m2 * (1.0 / 9.0) - mu * mu));
    vec3 soft_min = 0.5 * (cross_min + box_min);
    vec3 soft_max = 0.5 * (cross_max + box_max);

    float static_gamma = mix(mix(1.85, 0.65, taa_low), 3.00, taa_high) * mix(1.0, 1.20, dist_factor);
    float moving_gamma = mix(mix(1.08, 0.55, taa_low), 1.32, taa_high) * mix(1.0, 1.08, dist_factor);
    float gamma = mix(static_gamma, moving_gamma, motion_t);
    gamma += 0.55 * grazing * (1.0 - 0.5 * motion_t) * (1.0 - 0.70 * taa_low);
    gamma = mix(gamma, 1.00, clamp01(dof_reject));
    if (history.disoccluded) {
        gamma = min(gamma, 0.95);
    }

    // Strict zero-ghost reactive clamp on moving entities/mobs/particles & near waves
    if (receiver.is_entity) {
        gamma = min(gamma, 0.85);
    } else if (water_react > 0.01) {
        gamma = mix(gamma, min(gamma, 1.00), water_react);
    }

    vec3 var_min = mu - gamma * sigma;
    vec3 var_max = mu + gamma * sigma;
    // On stationary & grazing block/water edges, allow the clip envelope to span
    // the true 3x3 box_min..box_max so sub-pixel coverage & distant mirror
    // reflections never ping-pong across frames (scales cleanly down to 0 at TAA_STRENGTH=0).
    float strength_env = mix(mix(0.65, 0.0, taa_low), 1.0, taa_high);
    float edge_envelope = (!is_sky && !receiver.is_entity && !history.disoccluded)
        ? max(stationary_w * strength_env, grazing * (1.0 - 0.45 * motion_t) * (1.0 - 0.85 * taa_low))
            * (1.0 - water_react) * (1.0 - clamp01(dof_reject))
        : 0.0;
    vec3 base_min = clamp(var_min, box_min, soft_min);
    vec3 base_max = clamp(var_max, soft_max, box_max);
    vec3 clip_min = mix(base_min, box_min, edge_envelope);
    vec3 clip_max = mix(base_max, box_max, edge_envelope);

    // Pinpoint night/End star protection (1-2 px positive peak above dark sky)
    float star_exempt = 0.0;
    if (is_sky) {
        float bright_z = max0(center_y.x - mu.x) / max(sigma.x, 0.004);
        float dark_sky = 1.0 - smoothstep(0.10, 0.25, soft_min.x);
        star_exempt = dark_sky
            * smoothstep(1.05, 1.85, bright_z)
            * smoothstep(0.002, 0.012, center_y.x - soft_min.x);
        if (star_exempt > 0.25) {
            current_k = mix(current_k, center_k, star_exempt);
        }
    }

    vec3 hist_y = rgb_to_ycocg(history.color_karis);
    bool history_clipped;
    vec3 clipped_y = clip_aabb(hist_y, clip_min, clip_max, history_clipped);
    vec3 history_k = max0(ycocg_to_rgb(clipped_y));

    // Adaptive temporal blend alpha (wide, clearly perceptible TAA_STRENGTH range):
    //   - 0.00: ultra-light minimal AA (0.55 static / 0.72 moving -> near-raw crispness)
    //   - 0.50: balanced AAA default (0.085 static / 0.24 moving)
    //   - 1.00: maximum stability (0.015 static / 0.14 moving + Catmull-Rom -> zero smear)
    float static_alpha = mix(mix(0.085, 0.55, taa_low), 0.015, taa_high);
    float moving_alpha = mix(mix(0.24, 0.72, taa_low), 0.14, taa_high);
    float base_alpha = mix(static_alpha, moving_alpha, motion_t);

    // Always compensate fractional sub-pixel resampling in motion (even at TAA_STRENGTH=1.0)
    vec2 sub_align = 1.0 - abs(2.0 * fract(vec2(size) * previous_uv) - 1.0);
    float center_align = sqrt(sub_align.x * sub_align.y);
    float resamp_boost = mix(mix(0.14, 0.28, taa_low), 0.09, taa_high) * sqrt(max0(1.0 - center_align)) * (1.0 - stationary_w);
    base_alpha = max(base_alpha, resamp_boost);

#ifdef TAAU
    float sample_conf = clamp01(center_w);
    float upscaling_scale = mix(0.45, 1.35, sample_conf);
    base_alpha = clamp(base_alpha * upscaling_scale, mix(mix(0.045, 0.22, taa_low), 0.020, taa_high), 0.78);
#endif

    float alpha = max(rcp(history.age + 1.0), base_alpha);

    // Anti-shimmer & grazing-edge stabilization (Karis distance-to-clamp):
    //   - Scales cleanly from 0.0 (disabled at TAA_STRENGTH = 0.00) to strong
    //     sub-pixel lock at 0.50..1.00.
    if (!is_sky && !receiver.is_entity) {
        float stab_scale = 1.0 - water_react;
        float luma_span = max(clip_max.x - clip_min.x, 1e-4);
        float luma_margin = min(clipped_y.x - clip_min.x, clip_max.x - clipped_y.x) / luma_span;
        float edge_flicker = history_clipped ? 1.0 : (1.0 - smoothstep(0.0, 0.35, luma_margin));

        float center_z = abs(center_y.x - mu.x) / max(sigma.x, 0.02);
        float pinhole = smoothstep(1.55, 2.55, center_z);

        // Stationary anti-shimmer damping
        float damp_gain = mix(mix(0.52, 0.0, taa_low), 0.88, taa_high) * stab_scale;
        float damp_floor = mix(mix(0.032, 0.35, taa_low), 0.010, taa_high);
        float locked_alpha = max(alpha * (1.0 - damp_gain * max(edge_flicker, 0.65 * pinhole)), damp_floor);
        alpha = mix(alpha, locked_alpha, stationary_w);
        alpha = max(alpha * (1.0 - 0.50 * pinhole * stab_scale * (1.0 - taa_low)), damp_floor);

        // Grazing-angle (170+ deg) anti-crawl & distant water SSR stabilization:
        // Only engages on validated, unclipped history so moving textures stay sharp.
        if (grazing > 0.01 && !history_clipped && !history.disoccluded) {
            float contrast = smoothstep(0.02, 0.16, box_max.x - box_min.x);
            float graze_lock = grazing * contrast * mix(mix(0.68, 0.10, taa_low), 0.90, taa_high) * (1.0 - 0.35 * motion_t);
            float graze_floor = mix(mix(0.020, 0.20, taa_low), mix(0.065, 0.30, taa_low), motion_t);
            alpha = max(alpha * (1.0 - graze_lock), graze_floor);
        }
    } else if (is_sky) {
        float curr_l = dot(current_k, luminance_weights_rec2020);
        float hist_l = dot(history_k, luminance_weights_rec2020);
        float dark_sky = 1.0 - smoothstep(0.10, 0.25, soft_min.x);
        float star_trail = dark_sky * smoothstep(0.003, 0.015, hist_l - curr_l * 1.35);
        float star_motion = smoothstep(0.02, 0.30, motion_px);
        alpha = mix(alpha, 1.0, max(star_exempt * mix(0.55, 1.0, star_motion), star_trail * star_motion));
    }

    if (history.disoccluded) {
        alpha = max(alpha, 0.60);
    }

    // Strict zero-ghost reactive floors on entities/mobs/particles & near waves
    if (receiver.is_entity) {
        alpha = max(alpha, 0.38);
    } else if (water_react > 0.01) {
        alpha = max(alpha, 0.28 * water_react);
    }

    alpha = clamp(max(alpha, dof_min_alpha), 0.01, 1.0);

    vec3 blended_k = mix(history_k, current_k, alpha);
    vec3 out_rgb = taa_karis_inv(blended_k, exposure);

    float next_age = history.disoccluded
        ? 1.0
        : (history_clipped
            ? min(history.age + 1.0, mix(6.0, 20.0, taa_s))
            : min(history.age + 1.0, 64.0));
    if (receiver.is_entity) {
        next_age = min(next_age, 3.0);
    } else if (water_react > 0.01) {
        next_age = min(next_age, mix(64.0, 5.0, water_react));
    }

    result = vec4(min(out_rgb, vec3(65504.0)), next_age);
#else // Temporal AA disabled (AA_MODE_OFF or AA_MODE_MLAA)
    vec3 out_rgb = scene_color(pixel);
    result = vec4(min(out_rgb, vec3(65504.0)), 1.0);
#endif

#if (POSTFX_MODE == POSTFX_MODE_MOVIE || AUTO_EXPOSURE == AUTO_EXPOSURE_HISTOGRAM) \
    && DEBUG_VIEW == DEBUG_VIEW_HISTOGRAM
    draw_histogram(pixel, exposure);
#endif
}
