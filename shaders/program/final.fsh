/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge (+ Physical Camera Optics in Movie Mode)

  program/final.fsh:
  Optical lens distortion, lateral chromatic aberration, CAS, physical ISO
  sensor/film grain, 8-bit dithering, and debug views.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 fragment_color;

in vec2 uv;

// ------------
//   Uniforms
// ------------

uniform sampler2D colortex0; // Scene color

#if DEBUG_VIEW == DEBUG_VIEW_SAMPLER
uniform sampler2D DEBUG_SAMPLER;
#endif

uniform float viewWidth;
uniform float viewHeight;
uniform float aspectRatio;
uniform float frameTimeCounter;
uniform int frameCounter;

#if defined WORLD_NETHER
uniform sampler2D shadowtex0;
#endif

#include "/include/utility/bicubic.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/dithering.glsl"
#include "/include/utility/text_rendering.glsl"
#include "/include/post_processing/camera_state.glsl"
#if POSTFX_MODE == POSTFX_MODE_MOVIE
#include "/include/post_processing/camera_hud.glsl"
#endif

#if DEBUG_VIEW == DEBUG_VIEW_GI
uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform vec2 view_res;
uniform vec2 taa_offset;

uniform float near;
uniform float far;

uniform vec3 cameraPosition;
uniform sampler2D depthtex0;
uniform sampler2D depthtex1;

#include "/include/utility/space_conversion.glsl"

#include "/include/lighting/rt/voxel_samplers.glsl"

uniform sampler2D rtgi_raw_sampler;
uniform sampler2D rtgi_history_sampler;
uniform sampler2D rtgi_accum_sampler;
uniform sampler2D rtgi_filtered_sampler;
#if GI_DEBUG == GI_DEBUG_HIT
uniform sampler2D rtgi_hit_sampler;
#elif GI_DEBUG == GI_DEBUG_EMITTER
uniform sampler2D rtgi_emitter_debug_sampler;
#endif
#if GI_DEBUG == GI_DEBUG_REJECT
uniform sampler2D rtgi_reject_sampler;
#endif
#if GI_DEBUG == GI_DEBUG_VARIANCE || GI_DEBUG == GI_DEBUG_SPP || GI_DEBUG == GI_DEBUG_BYPASS
uniform sampler2D rtgi_stats_even_sampler;
uniform sampler2D rtgi_stats_odd_sampler;
#endif
#if GI_DEBUG == GI_DEBUG_RESET
uniform sampler2D rtgi_state_sampler;
#endif

#include "/include/debug/gi_debug.glsl"
#endif

const int debug_text_scale = 2;
ivec2 debug_text_position = ivec2(0, int(viewHeight) / debug_text_scale);

#if DEBUG_VIEW == DEBUG_VIEW_WEATHER
#include "/include/misc/debug_weather.glsl"
#endif

vec3 min_of(vec3 a, vec3 b, vec3 c, vec3 d, vec3 f) {
    return min(a, min(b, min(c, min(d, f))));
}

vec3 max_of(vec3 a, vec3 b, vec3 c, vec3 d, vec3 f) {
    return max(a, max(b, max(c, max(d, f))));
}

// Unified single-resample physical camera geometric warp (strictly maps [0,1]^2 -> [0,1]^2):
//   1. Normalized Brown-Conrady radial lens distortion (k < 0 barrel, k > 0 pincushion)
//   2. Physical thin-lens Focus Breathing (subtle zoom-in at close focus distances)
//   3. Anamorphic Mumps (peripheral horizontal scale broadening on front-anamorphic glass)
//   4. Top-to-bottom CMOS Rolling Shutter scanline skew during rapid camera pans
vec2 apply_optical_geometry(
    vec2 p_uv,
    float k,
    float breath_scale,
    float mumps_str,
    float rs_dt,
    vec2 rot_vel_uv
) {
    vec2 p = p_uv;

    if (abs(k) > 1e-4) {
        vec2 d = (p - 0.5) * 2.0;
        float asp2 = aspectRatio * aspectRatio;
        float r2 = (d.x * d.x * asp2 + d.y * d.y) * rcp(asp2 + 1.0); // [0 .. 1]
        float scale;
        if (k < 0.0) {
            float a = -k;
            scale = (1.0 + a * r2) * rcp(1.0 + a);
        } else {
            scale = 1.0 - k * r2;
        }
        p = 0.5 + 0.5 * d * scale;
    }

    if (breath_scale < 0.9999) {
        p = 0.5 + (p - 0.5) * clamp(breath_scale, 0.92, 1.0);
    }

    if (mumps_str > 1e-4) {
        vec2 d = (p - 0.5) * 2.0;
        float close_boost = 1.0 + 0.65 * clamp01(1.8 / max(camera_state.focus_distance_m, 0.5));
        float m = clamp(mumps_str * close_boost * 0.032, 0.0, 0.075);
        d.x *= (1.0 - m * d.x * d.x);
        p = 0.5 + 0.5 * d;
    }

    if (rs_dt > 1e-4) {
        float scan_t = (p.y - 0.5) * rs_dt;
        vec2 rs_shift = clamp(rot_vel_uv * scan_t, vec2(-0.009), vec2(0.009));
        // Pure scanline shear without dynamic screen-zoom pumping
        p = p - rs_shift;
    }

    return clamp01(p);
}

// Sample linear scene color with unified optical geometry warp and radial
// lateral chromatic aberration (zero at optical axis, cubic prism dispersion
// toward corners).
vec3 sample_optical_linear(
    vec2 sample_uv,
    float k1,
    float breath_scale,
    float mumps_str,
    float rs_dt,
    vec2 rot_vel_uv,
    float ca_str
) {
    vec2 base_uv = apply_optical_geometry(sample_uv, k1, breath_scale, mumps_str, rs_dt, rot_vel_uv);
    if (ca_str <= 1e-4) {
        return textureLod(colortex0, base_uv, 0.0).rgb;
    }

    vec2 d = base_uv - 0.5;
    vec2 d_asp = vec2(d.x * aspectRatio, d.y);
    float r2 = dot(d_asp, d_asp);
    // Subtle real apochromatic prime lateral shift (~1.5 px at extreme corners at 1.0)
    vec2 shift = d * (r2 * ca_str * 0.0022);

    float r = textureLod(colortex0, clamp01(base_uv + shift), 0.0).r;
    float g = textureLod(colortex0, base_uv, 0.0).g;
    float b = textureLod(colortex0, clamp01(base_uv - shift), 0.0).b;
    return vec3(r, g, b);
}

// FidelityFX contrast-adaptive sharpening filter
// https://github.com/GPUOpen-Effects/FidelityFX-CAS
vec3 cas_filter_uv(
    vec2 center_uv,
    float k1,
    float breath_scale,
    float mumps_str,
    float rs_dt,
    vec2 rot_vel_uv,
    float ca_str,
    float sharpness
) {
    vec2 px = vec2(rcp(max(viewWidth, 1.0)), rcp(max(viewHeight, 1.0)));

#ifndef CAS
    return display_eotf(sample_optical_linear(center_uv, k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, ca_str));
#endif

    // Fetch 3x3 unshifted neighborhood in display-encoded sRGB so CAS sharpening
    // never clashes with Lateral CA shifts on R/B channels!
    vec3 a = display_eotf(sample_optical_linear(center_uv + vec2(-px.x, -px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 b = display_eotf(sample_optical_linear(center_uv + vec2( 0.0,  -px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 c = display_eotf(sample_optical_linear(center_uv + vec2( px.x, -px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 d = display_eotf(sample_optical_linear(center_uv + vec2(-px.x,  0.0 ), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 e = display_eotf(sample_optical_linear(center_uv,                       k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 f = display_eotf(sample_optical_linear(center_uv + vec2( px.x,  0.0 ), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 g = display_eotf(sample_optical_linear(center_uv + vec2(-px.x,  px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 h = display_eotf(sample_optical_linear(center_uv + vec2( 0.0,   px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 i = display_eotf(sample_optical_linear(center_uv + vec2( px.x,  px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));

    vec3 min_color = min_of(d, e, f, b, h);
    min_color += min_of(min_color, a, c, g, i);

    vec3 max_color = max_of(d, e, f, b, h);
    max_color += max_of(max_color, a, c, g, i);

    vec3 w = clamp01(min(min_color, 2.0 - max_color) / max(max_color, vec3(1e-5)));
    w = 1.0 - sqr(1.0 - w);
    w *= -1.0 / mix(8.0, 5.0, sharpness);

    vec3 weight_sum = 1.0 + 4.0 * w;
    vec3 cas_rgb = clamp01(((b + d + f + h) * w + e) / weight_sum);
    if (ca_str <= 1e-4) {
        return cas_rgb;
    }
    vec3 e_ca = display_eotf(sample_optical_linear(center_uv, k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, ca_str));
    return clamp01(e_ca + (cas_rgb - e));
}

// PCG3D (Jarzynski & Olano, JCGT 2020): full 32-bit avalanche from (x, y, frame)
// into all 3 output channels so luminance grain (n.x) animates cleanly every frame!
uvec3 pcg3d_grain(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= (v >> 16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Fast Gaussian-like spatiotemporal film grain (zero static pattern, zero scratch)
vec3 film_grain_noise(ivec2 texel, int frame) {
    uvec3 p = uvec3(uint(texel.x), uint(texel.y), uint(frame));
    uvec3 h1 = pcg3d_grain(p);
    uvec3 h2 = pcg3d_grain(p ^ uvec3(0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u));

    // Triangular PDF in [-1, 1] approximates Gaussian photographic grain cleanly
    vec3 u1 = vec3(h1 >> 8u) * (1.0 / 16777216.0);
    vec3 u2 = vec3(h2 >> 8u) * (1.0 / 16777216.0);
    return (u1 + u2) - 1.0;
}

#if POSTFX_MODE == POSTFX_MODE_MOVIE
// Physical ISO-coupled sensor & cinema film grain:
//   - 35mm film stocks (halation > 0) keep subtle organic stock texture at ISO 100
//   - Pure digital sensors (halation == 0, e.g. Smartphone) are clean at ISO 50-100
//     and ramp dynamically with Auto-ISO in dim rooms, caves, and night
//   - Universal Digital Sensor Degradation (eff_digital_degrade) adds authentic
//     photo/video CMOS artifacts at elevated ISO: additive deep-shadow readout noise,
//     coarse 2x2/3x3 Bayer/4:2:0 color chroma blotches, faint CMOS horizontal row
//     banding, and realistic high-ISO dark-room black-level pedestal lift!
vec3 apply_physical_film_grain(vec3 srgb, ivec2 texel) {
    float user_grain = clamp(camera_state.eff_film_grain, 0.0, 2.5);
    float dig_deg = clamp(camera_state.eff_digital_degrade, 0.0, 2.5);
    if (user_grain <= 1e-4 && dig_deg <= 1e-4) {
        return srgb;
    }

    float iso = clamp(camera_state.iso, 50.0, 25600.0);
    // Perceptual log2 ISO ramp matches sRGB display space (0 @ ISO 100 -> 6 @ ISO 6400)
    float iso_stops = log2(max(iso * 0.01, 1.0));
    float luma = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
    vec3 out_rgb = srgb;

    // 1. Fine per-pixel ISO photon shot / film grain
    if (user_grain > 1e-4) {
        float film_stock_w = smoothstep(0.0, 0.15, clamp(camera_state.eff_halation, 0.0, 1.0));
        float base_grain = mix(0.001, 0.015, film_stock_w);
        float iso_slope = mix(0.0085, 0.0065, film_stock_w);
        float amp = user_grain * (base_grain + iso_slope * iso_stops);
        vec3 n = film_grain_noise(texel, frameCounter);

        float chroma_start = mix(250.0, 600.0, film_stock_w);
        float chroma_mix = clamp01((iso - chroma_start) / 2800.0) * mix(0.55, 0.38, film_stock_w);
        vec3 grain_vec = mix(vec3(n.x), n, chroma_mix);

        // Readable shadow grain with clean highlight roll-off
        float shadow_floor = mix(0.28, 0.14, film_stock_w);
        float response = sqrt(clamp01(luma * 2.8 + shadow_floor)) * (1.0 - 0.78 * luma * luma);
        out_rgb += grain_vec * (amp * response);
    }

    // 2. Universal Digital Camera CMOS Degradation (clean at daylight ISO <= 180,
    //    grows smoothly across ISO 400 -> 6400+ in dark rooms, caves & night!)
    if (dig_deg > 1e-4 && iso > 150.0) {
        float iso_hi = clamp01(log2(max(iso / 160.0, 1.0)) * rcp(5.3)); // 0 @ ISO 160 -> 1 @ ISO 6400
        float dig_str = dig_deg * iso_hi;
        float shadow_w = 1.0 - smoothstep(0.03, 0.55, luma);
        float deep_shadow = 1.0 - smoothstep(0.00, 0.22, luma);

        // (a) Fine 1x1 additive CMOS shadow readout noise (restrained -> zero strobing)
        vec3 n_fine = film_grain_noise(texel + ivec2(17, 53), frameCounter);
        float read_amp = dig_str * (0.007 + 0.019 * shadow_w);
        vec3 read_noise = mix(vec3(n_fine.x), n_fine, 0.58) * read_amp;

        // (b) Bayer/4:2:0 color chroma mottling with gentle ISP-like temporal smoothing
        //     on coarse 4x4 blocks (eliminates 60 Hz whole-screen boiling in dark rooms!)
        vec3 n_c2 = film_grain_noise(texel >> 1, frameCounter);
        int slow_f = frameCounter >> 2;
        float slow_t = float(frameCounter & 3) * 0.25;
        vec3 n_c4 = mix(
            film_grain_noise(texel >> 2, slow_f ^ 0x5a3c),
            film_grain_noise(texel >> 2, (slow_f + 1) ^ 0x5a3c),
            slow_t
        );
        vec3 blotch = 0.50 * n_c2 + 0.50 * n_c4;
        float blotch_l = dot(blotch, vec3(0.2126, 0.7152, 0.0722));
        vec3 chroma_blotch = (blotch - vec3(blotch_l)) * vec3(1.15, 0.85, 1.22);
        float blotch_amp = dig_str * (0.010 + 0.028 * shadow_w);

        // (c) Subtle dark-room CMOS black-level pedestal lift (slightly warm-magenta/gray
        //     digital sensor floor instead of pure pitch #000000 at ISO 3200+)
        vec3 pedestal = vec3(0.010, 0.009, 0.012) * (dig_str * iso_hi * deep_shadow);

        out_rgb += pedestal + read_noise + chroma_blotch * blotch_amp;
    }

    return clamp01(out_rgb);
}
#endif

// Fast direct texelFetch CAS path for Gameplay mode (zero distortion/CA overhead)
vec3 cas_filter_fast(sampler2D tex_sampler, ivec2 texel, float sharpness) {
    ivec2 max_p = max(textureSize(tex_sampler, 0) - 1, ivec2(0));
    ivec2 c_tex = clamp(texel, ivec2(0), max_p);
#ifndef CAS
    return display_eotf(texelFetch(tex_sampler, c_tex, 0).rgb);
#endif

    vec3 a = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2(-1, -1), ivec2(0), max_p), 0).rgb);
    vec3 b = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2( 0, -1), ivec2(0), max_p), 0).rgb);
    vec3 c = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2( 1, -1), ivec2(0), max_p), 0).rgb);
    vec3 d = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2(-1,  0), ivec2(0), max_p), 0).rgb);
    vec3 e = display_eotf(texelFetch(tex_sampler, c_tex,                                          0).rgb);
    vec3 f = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2( 1,  0), ivec2(0), max_p), 0).rgb);
    vec3 g = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2(-1,  1), ivec2(0), max_p), 0).rgb);
    vec3 h = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2( 0,  1), ivec2(0), max_p), 0).rgb);
    vec3 i = display_eotf(texelFetch(tex_sampler, clamp(texel + ivec2( 1,  1), ivec2(0), max_p), 0).rgb);

    vec3 min_color = min_of(d, e, f, b, h);
    min_color += min_of(min_color, a, c, g, i);

    vec3 max_color = max_of(d, e, f, b, h);
    max_color += max_of(max_color, a, c, g, i);

    vec3 w = clamp01(min(min_color, 2.0 - max_color) / max(max_color, vec3(1e-5)));
    w = 1.0 - sqr(1.0 - w);
    w *= -1.0 / mix(8.0, 5.0, sharpness);

    vec3 weight_sum = 1.0 + 4.0 * w;
    return clamp01(((b + d + f + h) * w + e) / weight_sum);
}

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

#if POSTFX_MODE == POSTFX_MODE_MOVIE
    float k1 = clamp(camera_state.eff_distortion, -0.35, 0.35);
    float ca_str = clamp(camera_state.eff_lateral_ca, 0.0, 2.5);
    float breath_scale = (camera_state.focus_breathing_scale > 0.5)
        ? clamp(camera_state.focus_breathing_scale, 0.92, 1.0)
        : 1.0;
    float mumps_str = clamp01(camera_state.eff_anamorphic_mumps);
    float rs_dt = clamp(camera_state.rolling_shutter_dt, 0.0, 0.45);
    vec2 rot_vel = camera_state.cam_rot_vel_uv;
    if (any(isnan(rot_vel)) || any(isinf(rot_vel))) {
        rot_vel = vec2(0.0);
    }

    // Roll off CAS sharpness gently toward corners to respect wide-open optical MTF
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    float mtf_corner = clamp01(camera_state.eff_mtf_softness) * wide_open
        * smoothstep(0.42, 1.32, length((uv - 0.5) * 2.0));
    float cas_sharp = mix(CAS_INTENSITY * 2.0 - 1.0, -0.85, 0.55 * mtf_corner);

    bool optical_warp = (abs(k1) > 1e-4) || (ca_str > 1e-4)
        || (breath_scale < 0.9995) || (mumps_str > 1e-4)
        || (rs_dt > 1e-4 && dot(rot_vel, rot_vel) > 1e-8);

    if (abs(MC_RENDER_QUALITY - 1.0) < 0.01) {
        if (optical_warp) {
            fragment_color = cas_filter_uv(uv, k1, breath_scale, mumps_str, rs_dt, rot_vel, ca_str, cas_sharp);
        } else {
            fragment_color = cas_filter_fast(colortex0, texel, cas_sharp);
        }
    } else {
        vec2 d_uv = apply_optical_geometry(uv, k1, breath_scale, mumps_str, rs_dt, rot_vel);
        vec3 base_lin = catmull_rom_filter_fast_rgb(colortex0, d_uv, 0.6);
        if (ca_str > 1e-4) {
            vec2 d = d_uv - 0.5;
            vec2 d_asp = vec2(d.x * aspectRatio, d.y);
            vec2 shift = d * (dot(d_asp, d_asp) * ca_str * 0.0022);
            base_lin.r = catmull_rom_filter_fast_rgb(colortex0, clamp01(d_uv + shift), 0.6).r;
            base_lin.b = catmull_rom_filter_fast_rgb(colortex0, clamp01(d_uv - shift), 0.6).b;
        }
        fragment_color = display_eotf(base_lin);
    }

    fragment_color = apply_physical_film_grain(fragment_color, texel);
#else
    if (abs(MC_RENDER_QUALITY - 1.0) < 0.01) {
        fragment_color = cas_filter_fast(colortex0, texel, CAS_INTENSITY * 2.0 - 1.0);
    } else {
        fragment_color = catmull_rom_filter_fast_rgb(colortex0, uv, 0.6);
        fragment_color = display_eotf(fragment_color);
    }
#endif

    fragment_color = dither_8bit(fragment_color, bayer16(vec2(texel)));

#if POSTFX_MODE == POSTFX_MODE_MOVIE
    render_camera_hud(fragment_color, texel, int(CAMERA_HUD));
#endif

#if DEBUG_VIEW == DEBUG_VIEW_SAMPLER
    if (clamp(texel, ivec2(0), ivec2(textureSize(DEBUG_SAMPLER, 0))) == texel) {
        fragment_color = texelFetch(DEBUG_SAMPLER, texel, 0).rgb;
        fragment_color = display_eotf(fragment_color);
    }
#elif DEBUG_VIEW == DEBUG_VIEW_WEATHER
    debug_weather(fragment_color);
#elif DEBUG_VIEW == DEBUG_VIEW_GI
    fragment_color = gi_debug_view(texel, uv, fragment_color);
    fragment_color = gi_debug_stamp_swatch(fragment_color, texel);
#endif

#if defined WORLD_NETHER
    // Must sample shadowtex0 so that the shadow map is rendered
    if (uv.x < 0.0) {
        fragment_color = texture(shadowtex0, uv).rgb;
    }
#endif
}

#include "/include/buffers.glsl"
