/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/c4_taa_exposure:
  TAA and auto exposure

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 bloom_input;
layout(location = 1) out vec4 result;

/* RENDERTARGETS: 0,5 */

#ifdef TAA
layout(location = 2) out vec2 depth_and_history;
/* RENDERTARGETS: 0,5,15 */
#endif

in vec2 uv;

// ------------
//   Uniforms
// ------------

uniform sampler2D colortex0; // Scene color
#ifdef TAA
uniform sampler2D colortex5; // Scene history
#if (POSTFX_MODE == POSTFX_MODE_MOVIE && defined CAMERA_DOF) \
    || (POSTFX_MODE != POSTFX_MODE_MOVIE && defined DOF)
#define TAA_DOF_AWARE
uniform sampler2D colortex13; // BL: (rgb, signed_coc), TL: Near bokeh (rgb, alpha)
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
uniform sampler2D colortex7;  // Full-res analytic highlight bokeh splats
#endif
#endif
#ifndef LOD_MOD_ACTIVE
uniform sampler2D colortex15; // G: scene history guide on the resolved lattice
#endif // LoD declares colortex15 in lod_mod_support.glsl.
uniform sampler2D colortex1; // G-buffer, or TAAU minimum color and flat normal
uniform sampler2D colortex2; // Optical glass filter (!TAAU), or TAAU max color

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
#include "/include/utility/bicubic.glsl"
#endif
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/post_processing/camera_state.glsl"
#ifdef TAA_DOF_AWARE
#include "/include/post_processing/dof_common.glsl"
#endif
#include "/include/utility/color.glsl"

#define TAA_VARIANCE_CLIPPING // More aggressive neighborhood clipping method
                              // which further reduces ghosting but can
                              // introduce flickering artifacts
#define TAA_OFFCENTER_REJECTION \
    0.09 // Gentle bicubic resampling compensation on fractional reprojection
#define TAAU_CONFIDENCE_REJECTION \
    3.5 // Controls the impact of the "confidence-of-quality" factor on temporal
        // upscaling. Tradeoff between image clarity and time taken to converge
#define TAAU_FLICKER_REDUCTION \
    1.0 // Increases ghosting but reduces flickering caused by aggressive
        // clipping

vec3 scene_color(ivec2 texel) {
    vec3 color = texelFetch(colortex0, texel, 0).rgb;
    return rtgi_finite(vec4(color, 0.0)) ? max0(color) : vec3(0.0);
}

#ifdef TAA
vec3 min_of(vec3 a, vec3 b, vec3 c, vec3 d, vec3 f) {
    return min(a, min(b, min(c, min(d, f))));
}

vec3 max_of(vec3 a, vec3 b, vec3 c, vec3 d, vec3 f) {
    return max(a, max(b, max(c, max(d, f))));
}

// Invertible tonemapping operator (Reinhard) applied before blending the
// current and previous frames Improves the appearance of emissive objects
vec3 reinhard(vec3 rgb) { return rgb / (rgb + 1.0); }

vec3 reinhard_inverse(vec3 rgb) {
    return clamp01(rgb) / max(vec3(1.0 / 65504.0), 1.0 - rgb);
}

#include "/include/post_processing/scene_history.glsl"

// AABB clipping from "Temporal Reprojection Anti-Aliasing in INSIDE"
vec3 clip_aabb(
    vec3 history_color,
    vec3 min_color,
    vec3 max_color,
    out bool history_clipped
) {
    vec3 p_clip = 0.5 * (max_color + min_color);
    vec3 e_clip = 0.5 * (max_color - min_color);

    vec3 v_clip = history_color - p_clip;
    vec3 v_unit = v_clip / max(e_clip, 1e-3);
    vec3 a_unit = abs(v_unit);
    float ma_unit = max_of(a_unit);
    history_clipped = ma_unit > 1.0;

    return history_clipped ? p_clip + v_clip / ma_unit : history_color;
}

vec3 clip_aabb(vec3 history_color, vec3 min_color, vec3 max_color) {
    bool history_clipped;
    return clip_aabb(history_color, min_color, max_color, history_clipped);
}

// Flicker reduction using the "distance to clamp" method from "High Quality
// Temporal Supersampling" by Brian Karis. Only used for TAAU
float get_flicker_reduction(
    vec3 history_color,
    vec3 min_color,
    vec3 max_color,
    float exposure
) {
    const float flicker_sensitivity = 5.0;

    vec3 min_offset = (history_color - min_color);
    vec3 max_offset = (max_color - history_color);

    float distance_to_clip
        = length(min(min_offset, max_offset)) * flicker_sensitivity * exposure;
    return clamp01(distance_to_clip);
}

vec3 neighborhood_clipping(
    ivec2 texel,
    ivec2 last_texel,
    vec3 current_color,
    vec3 history_color,
    float distance_factor,
    float motion_pixels,
    float dof_reject,
    bool is_sky_pixel,
    out bool history_clipped,
    out vec2 out_luma_minmax,
    out float pixel_outlier,
    out float bright_pinpoint,
    out vec3 out_gaussian_rgb
) {
    // Stream 3x3 neighborhood in YCoCg to avoid holding all 9 vec3 taps live
    // simultaneously (keeps Wave64 composite4 within <=64 VGPR / 16W).
    vec3 e = rgb_to_ycocg(current_color);
    vec3 cross_min = e;
    vec3 cross_max = e;
    vec3 box_min = e;
    vec3 box_max = e;
    vec3 m1 = e;
    vec3 m2 = e * e;
    vec3 gauss_ycocg = 4.0 * e;

    // Cardinal taps (weight 2 in 1-2-1 Gaussian, included in cross & box min/max)
    vec3 t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(0, 1), ivec2(0), last_texel))));
    cross_min = min(cross_min, t); cross_max = max(cross_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += 2.0 * t;

    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(-1, 0), ivec2(0), last_texel))));
    cross_min = min(cross_min, t); cross_max = max(cross_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += 2.0 * t;

    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(1, 0), ivec2(0), last_texel))));
    cross_min = min(cross_min, t); cross_max = max(cross_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += 2.0 * t;

    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(0, -1), ivec2(0), last_texel))));
    cross_min = min(cross_min, t); cross_max = max(cross_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += 2.0 * t;

    box_min = cross_min;
    box_max = cross_max;

    // Corner taps (weight 1 in 1-2-1 Gaussian, included in box min/max)
    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(-1, 1), ivec2(0), last_texel))));
    box_min = min(box_min, t); box_max = max(box_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += t;

    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(1, 1), ivec2(0), last_texel))));
    box_min = min(box_min, t); box_max = max(box_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += t;

    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(-1, -1), ivec2(0), last_texel))));
    box_min = min(box_min, t); box_max = max(box_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += t;

    t = rgb_to_ycocg(reinhard(scene_color(clamp(texel + ivec2(1, -1), ivec2(0), last_texel))));
    box_min = min(box_min, t); box_max = max(box_max, t);
    m1 += t; m2 += t * t; gauss_ycocg += t;

    vec3 min_color = 0.5 * (cross_min + box_min);
    vec3 max_color = 0.5 * (cross_max + box_max);

    pixel_outlier = 0.0;
    bright_pinpoint = 0.0;
#ifdef TAA_VARIANCE_CLIPPING
    vec3 mu = (1.0 / 9.0) * m1;
    vec3 m2_avg = (1.0 / 9.0) * m2;

    // Strictness parameter: wider AABB reduces sub-pixel ping-pong flicker on
    // foliage, distant edges, and water sparkles while still clipping ghosts.
    float taa_s = clamp01(TAA_STRENGTH);
    float taa_low = clamp01(1.0 - 2.0 * taa_s);
    float taa_high = clamp01(2.0 * taa_s - 1.0);
    float static_gamma = mix(2.35, 2.75, linear_step(0.20, 1.0, distance_factor));
    float moving_gamma = mix(1.50, 1.90, linear_step(0.20, 1.0, distance_factor));
    static_gamma *= mix(mix(1.0, 0.60, taa_low), 3.00, taa_high);
    moving_gamma *= mix(mix(1.0, 0.60, taa_low), 3.00, taa_high);
    float gamma = mix(static_gamma, moving_gamma, smoothstep(0.05, 1.25, motion_pixels));
    // Tighten neighborhood clamp on defocused bokeh boundaries / analytic splats
    // during motion or focus pulls so polygonal bokeh edges never smear.
    gamma = mix(gamma, 1.12, clamp01(dof_reject));

    vec3 sigma = sqrt(max0(m2_avg - mu * mu));

    // Detect isolated 1-pixel pinholes / foliage cutout gaps (straight edges
    // have z <= 1.41, isolated 1-pixel gaps reach z = 2.83).
    float center_z = abs(e.x - mu.x) / max(sigma.x, 0.02);
    pixel_outlier = smoothstep(1.55, 2.55, center_z);

    // Detect bright pinpoint stars on dark sky (1-2 px positive peak above local sky mean)
    float bright_z = max0(e.x - mu.x) / max(sigma.x, 0.004);
    float dark_sky = 1.0 - smoothstep(0.10, 0.25, min_color.x);
    bright_pinpoint = dark_sky
        * smoothstep(1.05, 1.85, bright_z)
        * smoothstep(0.002, 0.012, e.x - min_color.x);

    // At default/low strength, intersect variance AABB with the soft 3x3 min/max;
    // above 0.50, allow the widened variance box to actually expand beyond the
    // tight 3x3 min/max so stronger TAA retains much more temporal history.
    vec3 var_min = mu - gamma * sigma;
    vec3 var_max = mu + gamma * sigma;
    vec3 tight_min = max(min_color, var_min);
    vec3 tight_max = min(max_color, var_max);
    min_color = mix(tight_min, min(min_color, var_min), taa_high);
    max_color = mix(tight_max, max(max_color, var_max), taa_high);
#endif

    // 3x3 Gaussian (1-2-1) in Reinhard YCoCg from already-fetched taps (0 extra fetches)
    out_gaussian_rgb = max0(ycocg_to_rgb(gauss_ycocg * (1.0 / 16.0)));

    // Perform AABB clipping in YCoCg space, which results in a tighter AABB
    // because luminance (Y) is separated from chrominance (CoCg) as its own
    // axis
    vec3 raw_history = rgb_to_ycocg(history_color);
    history_color = clip_aabb(raw_history, min_color, max_color, history_clipped);
    if (taa_high > 1e-4 && !is_sky_pixel) {
        history_color = mix(history_color, raw_history, 0.65 * taa_high * (1.0 - clamp01(dof_reject)));
    }
    out_luma_minmax = vec2(min_color.x, max_color.x);

    return history_color;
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

        // Scale normalized PDF vertically so 64/128-bin histograms remain readable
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
    float exposure = camera_get_exposure();

#ifdef TAA
    ivec2 size = textureSize(colortex0, 0);
    ivec2 last_texel = max(rtgi_active_size(size) - 1, ivec2(0));
    vec2 jitter = rtgi_raster_jitter(taa_offset, size);
    vec2 raster_pixel = clamp(uv * vec2(size) * taau_render_scale + jitter,
                              vec2(0.5), vec2(last_texel) + 0.5);
    ivec2 texel = ivec2(raster_pixel);
    TaaReceiver receiver = taa_receiver(texel, size, jitter, uv);
    depth_and_history = vec2(texelFetch(colortex15, pixel, 0).r,
                             taa_pack_depth(receiver));
    vec2 previous_uv;
    TaaHistory history = taa_history(receiver, uv, size, previous_uv);

    vec3 current_color = scene_color(texel);
#ifdef TAAU
    float confidence = 1.0;
    vec2 pos = raster_pixel / vec2(size);
    ivec2 base = ivec2(floor(raster_pixel - 0.5));
    if (all(greaterThanEqual(base, ivec2(1))) && all(lessThanEqual(base + 2, last_texel))) {
        current_color = catmull_rom_filter(colortex0, pos, confidence).rgb;
    } else {
        current_color = texture(colortex0, pos).rgb;
    }
    if (min_of(current_color) < 0.0 || !rtgi_finite(vec4(current_color, 0.0))) {
        current_color = scene_color(texel);
    }
#endif

    vec3 display_color = current_color;
    if (history.support > 0.0) {
        float taa_s = clamp01(TAA_STRENGTH);
        float taa_low = clamp01(1.0 - 2.0 * taa_s);
        float taa_high = clamp01(2.0 * taa_s - 1.0);
        float distance_to_camera = receiver.kind == taa_sky ? far : length(receiver.view_pos);
        float distance_factor = 1.0 - exp2(-0.025 * distance_to_camera);
        float motion_pixels = length((uv - previous_uv) * vec2(size));
        float motion_t = smoothstep(0.05, 1.25, motion_pixels);
        float stationary_w = 1.0 - smoothstep(0.01, 0.25, motion_pixels);
        vec2 pixel_offset = 1.0 - abs(2.0 * fract(vec2(size) * previous_uv) - 1.0);
        float center_align = sqrt(pixel_offset.x * pixel_offset.y);
#ifndef TAAU
        float static_alpha = mix(mix(0.032, 0.14, taa_low), 0.008, taa_high);
        float moving_alpha = mix(mix(mix(0.12, 0.11, distance_factor), 0.65, taa_low), 0.012, taa_high);
        float min_alpha = mix(static_alpha, moving_alpha, motion_t);
        // Gentle sub-pixel resampling compensation during slow motion /
        // deceleration so foliage stays consistent without losing AA smoothness.
        float resamp_gain = mix(mix(0.11, 0.35, taa_low), 0.008, taa_high);
        float resamp_alpha = resamp_gain * sqrt(max0(1.0 - center_align)) * (1.0 - stationary_w);
        min_alpha = max(min_alpha, resamp_alpha);
#else
        float min_alpha = mix(
            mix(mix(0.22, 0.60, taa_low), 0.03, taa_high),
            mix(mix(0.07, 0.35, taa_low), 0.010, taa_high),
            distance_factor
        );
#endif
        float alpha = max(1.0 / (history.age + 1.0), min_alpha);

        // CoC- & Highlight-Splat-aware history rejection:
        //   - Preserves free temporal Vogel convergence when static & in focus
        //   - Rejects stale history on near-field foreground bleed edges, crisp
        //     analytic highlight bokeh polygons (colortex7), and active focus pulls
        float dof_reject = 0.0;
        float dof_min_alpha = 0.0;
#ifdef TAA_DOF_AWARE
        ivec2 dof_half_max, dof_half_res;
        dof_quadrant_sizes(size, dof_half_max, dof_half_res);
        vec2 dof_inv_full = vec2(rcp(float(size.x)), rcp(float(size.y)));
        vec2 dof_sub_min = vec2(0.5) * dof_inv_full;
        vec2 dof_sub_size = vec2(dof_half_res) * dof_inv_full;
        vec2 dof_local_uv = clamp(uv * dof_sub_size, dof_sub_min, dof_sub_size - dof_sub_min);
        vec2 dof_near_origin = vec2(0.0, float(dof_half_max.y)) * dof_inv_full;

        float dof_signed_coc = textureLod(colortex13, dof_local_uv, 0.0).a;
        float dof_near_alpha = clamp01(textureLod(colortex13, dof_near_origin + dof_local_uv, 0.0).a);
        float dof_coc_px = abs(dof_signed_coc) * float(max(last_texel.y + 1, 1));

        float dof_splat_w = 0.0;
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
        vec3 dof_splat_rgb = max0(texelFetch(colortex7, clamp(texel, ivec2(0), last_texel), 0).rgb);
        float dof_splat_luma = dot(dof_splat_rgb, luminance_weights_rec2020);
        float dof_curr_luma = max(dot(max0(current_color), luminance_weights_rec2020), 1e-4);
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

        current_color = reinhard(current_color);
        vec3 history_color = reinhard(history.color);
        bool is_sky_pixel = (receiver.kind == taa_sky);
        float pixel_outlier = 0.0;
        float star_exempt = 0.0;

#ifndef TAAU
        bool history_clipped;
        vec2 luma_minmax;
        vec3 gaussian_rgb;
        history_color = neighborhood_clipping(texel, last_texel, current_color,
                                              history_color, distance_factor,
                                              motion_pixels, dof_reject,
                                              is_sky_pixel,
                                              history_clipped, luma_minmax,
                                              pixel_outlier, star_exempt,
                                              gaussian_rgb);
        // Damp sub-pixel shimmer only when truly stationary (zero resampling
        // blur) so moving/decelerating foliage never enters a blur feedback loop.
        float luma_span = max(luma_minmax.y - luma_minmax.x, 1e-4);
        float luma_margin = min(history_color.x - luma_minmax.x,
                                luma_minmax.y - history_color.x) / luma_span;
        float edge_flicker = history_clipped ? 1.0 : (1.0 - smoothstep(0.0, 0.35, luma_margin));
        history_color = ycocg_to_rgb(history_color);

        float curr_luma = dot(current_color, luminance_weights_rec2020);
        float hist_luma = dot(history_color, luminance_weights_rec2020);
        float luma_diff = abs(curr_luma - hist_luma) / max(max(curr_luma, hist_luma), 0.15);
        float luma_flicker = smoothstep(0.10, 0.50, luma_diff);

        float flicker_damp = max(edge_flicker, 0.50 * luma_flicker);
        float damp_gain = mix(mix(0.55, 0.20, taa_low), 0.78, taa_high);
        float damp_floor = mix(mix(0.020, 0.080, taa_low), 0.010, taa_high);
        float damped_alpha = max(alpha * (1.0 - damp_gain * flicker_damp), damp_floor);
        alpha = mix(alpha, damped_alpha, stationary_w);
        // Suppress isolated 1-pixel pinhole flashes in near foliage cutout gaps
        // without softening normal leaf textures, solid moving edges, or sky stars.
        if (!is_sky_pixel) {
            alpha = max(alpha * (1.0 - 0.65 * pixel_outlier), damp_floor);
        } else {
            // Exempt pinpoint night/End stars from TAA dimming & smear in motion
            float dark_sky = 1.0 - smoothstep(0.10, 0.25, luma_minmax.x);
            float star_trail = dark_sky
                * smoothstep(0.003, 0.015, hist_luma - curr_luma * 1.35);
            float star_motion = smoothstep(0.02, 0.30, motion_pixels);
            alpha = mix(alpha, 1.0, max(star_exempt * mix(0.55, 1.0, star_motion), star_trail * star_motion));
        }
#else
        vec3 min_color = texture(colortex1, pos).rgb * 2.0 - 1.0;
        vec3 max_color = texture(colortex2, pos).rgb * 2.0 - 1.0;
        bool history_clipped;
        history_color = clip_aabb(rgb_to_ycocg(history_color), min_color, max_color, history_clipped);
        float flicker_reduction = history_clipped ? 0.0
            : get_flicker_reduction(history_color, min_color, max_color, exposure);
        history_color = ycocg_to_rgb(history_color);

        float curr_luma = dot(current_color, luminance_weights_rec2020);
        float hist_luma = dot(history_color, luminance_weights_rec2020);
        float luma_diff = abs(curr_luma - hist_luma) / max(max(curr_luma, hist_luma), 0.15);
        float luma_flicker = smoothstep(0.10, 0.50, luma_diff);

        alpha *= pow(confidence, TAAU_CONFIDENCE_REJECTION);
        alpha *= 1.0 - TAAU_FLICKER_REDUCTION * flicker_reduction;
        alpha *= 1.0 - 0.35 * luma_flicker * stationary_w;
        alpha = max(alpha, mix(0.04, 0.025, stationary_w));

        if (is_sky_pixel) {
            float dark_sky = 1.0 - smoothstep(0.10, 0.25, min_color.x);
            float taau_star = dark_sky
                * smoothstep(0.003, 0.015, curr_luma - min_color.x)
                * smoothstep(0.45, 0.80, (curr_luma - min_color.x) / max(max_color.x - min_color.x, 1e-4));
            float star_trail = dark_sky
                * smoothstep(0.003, 0.015, hist_luma - curr_luma * 1.35);
            float star_motion = smoothstep(0.02, 0.30, motion_pixels);
            alpha = mix(alpha, 1.0, max(taau_star * mix(0.55, 1.0, star_motion), star_trail * star_motion));
        }
#endif

        alpha = max(alpha, dof_min_alpha);
        float offcenter_reject = mix(mix(TAA_OFFCENTER_REJECTION, 0.30, taa_low), 0.0, taa_high);
        float offcenter = mix(1.0 - offcenter_reject * (1.0 - pixel_outlier), 1.0, center_align);
        float history_weight = (1.0 - alpha) * history.support * offcenter;
        vec3 blended_reinhard = mix(current_color, history_color, history_weight);
        current_color = reinhard_inverse(blended_reinhard);
        // Progressive post-resolve Gaussian AA softening above default (0.50..1.00)
        // applied strictly to displayed output (bloom_input) so dragging TAA_STRENGTH
        // softens edges immediately without recursive history-buffer smearing.
#ifndef TAAU
        float soft_w = 0.85 * taa_high * (is_sky_pixel ? (1.0 - star_exempt) : 1.0);
        display_color = (soft_w > 1e-4)
            ? reinhard_inverse(mix(blended_reinhard, gaussian_rgb, soft_w))
            : current_color;
#else
        display_color = current_color;
#endif
    }
    result = vec4(min(current_color, vec3(65504.0)), min(history.age + 1.0, 64.0));
#else // TAA disabled
    vec3 display_color = scene_color(pixel);
    result = vec4(display_color, 1.0);
#endif

    // Store exposure in the alpha component of the bottom left texel of the
    // history buffer
    if (pixel == ivec2(0)) {
        result.a = exposure;
    }

#if (POSTFX_MODE == POSTFX_MODE_MOVIE || AUTO_EXPOSURE == AUTO_EXPOSURE_HISTOGRAM) \
    && DEBUG_VIEW == DEBUG_VIEW_HISTOGRAM
    draw_histogram(pixel, exposure);
#endif

    bloom_input = min(display_color, vec3(65504.0));
}
