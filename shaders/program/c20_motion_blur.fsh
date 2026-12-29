/*
--------------------------------------------------------------------------------

  Photon Shader — Physical PostFX

  program/c20_motion_blur:
  Centered symmetric, blue-noise-jittered, depth-aware Shutter-Angle Motion Blur.
  In Movie mode, blur duration scales physically with solved shutter_speed from
  CameraState (short crisp 1/400s daylight shutter, silky 1/48s cinema dim shutter).

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 scene_color;

/* RENDERTARGETS: 0 */

in vec2 uv;

uniform sampler2D colortex0; // Tone-mapped scene color
uniform sampler2D depthtex0;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform vec3 cameraPosition;
uniform vec3 previousCameraPosition;

uniform float frameTime;
uniform float near;
uniform float far;
uniform int frameCounter;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

#define TEMPORAL_REPROJECTION
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/post_processing/camera_state.glsl"

#define MOTION_BLUR_SAMPLES 16

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);
    ivec2 view_texel = ivec2(gl_FragCoord.xy * taau_render_scale);

    float depth = texelFetch(depthtex0, view_texel, 0).x;
    bool is_hand = depth < hand_depth;

#if POSTFX_MODE != POSTFX_MODE_MOVIE
    if (is_hand) {
        scene_color = texelFetch(colortex0, texel, 0).rgb;
        return;
    }
#endif

    vec3 center_color = texelFetch(colortex0, texel, 0).rgb;

    // Reproject world velocity (including Distant Horizons / Voxy LoD terrain!)
    bool is_lod = false;
    float rep_depth = depth;
    float center_z = is_hand ? 0.5 : 10000.0;
    if (!is_hand && depth < 1.0 - 1e-6) {
        center_z = screen_to_view_space_depth(gbufferProjectionInverse, depth);
    }
#ifdef LOD_MOD_ACTIVE
    else if (!is_hand) {
        ivec2 lod_size = textureSize(lod_depth_tex, 0);
        ivec2 lod_tex = clamp(ivec2(uv * vec2(lod_size) * lod_depth_tex_scale), ivec2(0), max(lod_size - 1, ivec2(0)));
        float d_lod = texelFetch(lod_depth_tex, lod_tex, 0).x;
        if (is_lod_terrain(depth, d_lod)) {
            is_lod = true;
            rep_depth = d_lod;
            center_z = screen_to_view_space_depth(lod_projection_matrix_inverse, d_lod);
        }
    }
#endif

    vec2 velocity = vec2(0.0);
    if (!is_hand) {
        velocity = uv - reproject(vec3(uv, rep_depth), is_lod).xy;
    }

    // Physical shutter-angle scaling in Movie mode; artist slider in Gameplay mode
#if POSTFX_MODE == POSTFX_MODE_MOVIE
    float shutter_scale = clamp(camera_state.shutter_blur_scale, 0.08, 1.0)
        * float(MOTION_BLUR_INTENSITY);
#else
    float shutter_scale = 0.5 * float(MOTION_BLUR_INTENSITY);
#endif

    vec2 blur_vec = velocity * shutter_scale;
    // Clamp extreme camera snaps to 4.5% of screen to avoid tearing artifacts
    float speed = length(blur_vec);
    if (speed > 0.045) {
        blur_vec *= 0.045 / speed;
        speed = 0.045;
    }

    // Fast skip when stationary (< 0.35 px total motion)
    if (speed * view_res.y < 0.35) {
        scene_color = center_color;
        return;
    }

    // Spatiotemporal Interleaved Gradient Noise (replaces white noisetex.b)
    float ign = fract(52.9829189 * fract(dot(vec2(texel), vec2(0.06711056, 0.00583715))));
    float dither = fract(ign + float(frameCounter & 63) * 0.6180339887) - 0.5;

    vec3 color_sum = center_color * 0.5;
    float weight_sum = 0.5;

    float inv_n = rcp(float(MOTION_BLUR_SAMPLES));
    for (int i = 0; i < MOTION_BLUR_SAMPLES; ++i) {
        // Centered symmetric shutter interval [-0.5, +0.5]
        float t = (float(i) + 0.5 + dither) * inv_n - 0.5;
        vec2 sample_uv = uv + blur_vec * t;
        if (any(lessThan(sample_uv, vec2(0.0))) || any(greaterThan(sample_uv, vec2(1.0)))) {
            continue;
        }

        ivec2 view_tap = clamp(
            ivec2(sample_uv * view_res * taau_render_scale),
            ivec2(0),
            max(ivec2(view_res * taau_render_scale) - 1, ivec2(0))
        );
        float tap_depth = texelFetch(depthtex0, view_tap, 0).x;
        bool tap_hand = tap_depth < hand_depth;
        if (tap_hand && !is_hand) {
            continue;
        }

        float tap_z = tap_hand
            ? 0.5
            : (tap_depth >= 1.0 - 1e-6 ? 10000.0 : screen_to_view_space_depth(gbufferProjectionInverse, tap_depth));

        // Soft depth-aware weight: prevents distant sky/background from bleeding
        // across sharp foreground silhouettes while still blurring edges cleanly
        float depth_diff = abs(tap_z - center_z) / max(min(tap_z, center_z), 1.0);
        float w = (tap_z <= center_z * 1.15) ? 1.0 : exp(-2.5 * depth_diff);

        vec3 tap_col = textureLod(colortex0, sample_uv, 0.0).rgb;
        color_sum += tap_col * w;
        weight_sum += w;
    }

    scene_color = color_sum * rcp(max(weight_sum, eps));
}

#if POSTFX_MODE == POSTFX_MODE_MOVIE
#ifndef CAMERA_MOTION_BLUR
#error "This program should be disabled if Camera Motion Blur is disabled"
#endif
#else
#ifndef MOTION_BLUR
#error "This program should be disabled if Motion Blur is disabled"
#endif
#endif
