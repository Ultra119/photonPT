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

    // Fetch 3x3 neighborhood in display-encoded sRGB
    vec3 a = display_eotf(sample_optical_linear(center_uv + vec2(-px.x, -px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 b = display_eotf(sample_optical_linear(center_uv + vec2( 0.0,  -px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 c = display_eotf(sample_optical_linear(center_uv + vec2( px.x, -px.y), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 d = display_eotf(sample_optical_linear(center_uv + vec2(-px.x,  0.0 ), k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, 0.0));
    vec3 e = display_eotf(sample_optical_linear(center_uv,                       k1, breath_scale, mumps_str, rs_dt, rot_vel_uv, ca_str));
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
    return clamp01(((b + d + f + h) * w + e) / weight_sum);
}

// Fast integer-hash Gaussian-like spatiotemporal noise (zero pattern, zero scratch)
vec3 film_grain_noise(ivec2 texel, int frame) {
    uvec3 p = uvec3(uint(texel.x), uint(texel.y), uint(frame & 1023));
    uvec3 h1 = p * uvec3(1597334677u, 3812015801u, 2798796415u);
    h1 ^= (h1.yzx >> 13u);
    h1 *= 2246822519u;
    h1 ^= (h1.zxy >> 16u);

    uvec3 h2 = (p + uvec3(37u, 91u, 17u)) * uvec3(3266489917u, 668265263u, 374761393u);
    h2 ^= (h2.yzx >> 14u);
    h2 *= 2246822519u;
    h2 ^= (h2.zxy >> 16u);

    // Triangular PDF in [-1, 1] approximates Gaussian photographic grain cleanly
    vec3 u1 = vec3(h1) * (1.0 / 4294967295.0);
    vec3 u2 = vec3(h2) * (1.0 / 4294967295.0);
    return (u1 + u2) - 1.0;
}

#if POSTFX_MODE == POSTFX_MODE_MOVIE
// Physical ISO-coupled sensor & cinema film grain:
//   - Base subtle organic stock texture at ISO 100
//   - Scales physically with sqrt(ISO / 100) in dim scenes / high manual ISO
//   - Signal-dependent midtone/shadow envelope (clean deep blacks & pure white)
//   - Luminance-dominant with subtle color chroma noise emerging only > ISO 800
vec3 apply_physical_film_grain(vec3 srgb, ivec2 texel) {
    float user_grain = clamp(camera_state.eff_film_grain, 0.0, 2.5);
    if (user_grain <= 1e-4) {
        return srgb;
    }

    float iso_gain = clamp(camera_state.grain_scale, 0.0, 12.0);
    float iso = clamp(camera_state.iso, 50.0, 25600.0);

    // Base subtle cinema grain (0.014 at ISO 100) + realistic high-ISO shot noise
    float amp = user_grain * (0.014 + 0.011 * iso_gain);
    vec3 n = film_grain_noise(texel, frameCounter);

    // Luminance-dominant grain; chroma sensor noise appears organically at high ISO
    float chroma_mix = clamp01((iso - 600.0) / 3600.0) * 0.42;
    vec3 grain_vec = mix(vec3(n.x), n, chroma_mix);

    // Photographic grain density peaks in shadows/midtones and rolls off cleanly
    // at clipped white (1.0) and pure black (0.0)
    float luma = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
    float response = sqrt(clamp01(luma * 3.5 + 0.08)) * (1.0 - 0.75 * luma * luma);

    return clamp01(srgb + grain_vec * (amp * response));
}
#endif

// Fast direct texelFetch CAS path for Gameplay mode (zero distortion/CA overhead)
vec3 cas_filter_fast(sampler2D tex_sampler, ivec2 texel, float sharpness) {
#ifndef CAS
    return display_eotf(texelFetch(tex_sampler, texel, 0).rgb);
#endif

    vec3 a = display_eotf(texelFetch(tex_sampler, texel + ivec2(-1, -1), 0).rgb);
    vec3 b = display_eotf(texelFetch(tex_sampler, texel + ivec2( 0, -1), 0).rgb);
    vec3 c = display_eotf(texelFetch(tex_sampler, texel + ivec2( 1, -1), 0).rgb);
    vec3 d = display_eotf(texelFetch(tex_sampler, texel + ivec2(-1,  0), 0).rgb);
    vec3 e = display_eotf(texelFetch(tex_sampler, texel,                 0).rgb);
    vec3 f = display_eotf(texelFetch(tex_sampler, texel + ivec2( 1,  0), 0).rgb);
    vec3 g = display_eotf(texelFetch(tex_sampler, texel + ivec2(-1,  1), 0).rgb);
    vec3 h = display_eotf(texelFetch(tex_sampler, texel + ivec2( 0,  1), 0).rgb);
    vec3 i = display_eotf(texelFetch(tex_sampler, texel + ivec2( 1,  1), 0).rgb);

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
        fragment_color = display_eotf(catmull_rom_filter_fast_rgb(colortex0, d_uv, 0.6));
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
