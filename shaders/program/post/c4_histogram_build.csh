/*
--------------------------------------------------------------------------------

  Photon Shader — Physical PostFX

  program/post/c4_histogram_build.csh (composite4_a):
  Quarter-resolution compute luminance histogram (with Evaluative/Spot/Uniform
  metering) and center-zone multi-sample Auto-Focus depth accumulator.
  Eliminates per-frame colortex0 hardware mipmap generation.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(0.25, 0.25);

uniform sampler2D colortex0; // HDR scene color (pre-TAA, scaled by taau_render_scale)
uniform sampler2D depthtex0;

uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform float near;
uniform float far;
uniform float aspectRatio;
uniform vec2 taa_offset;

#include "/include/utility/color.glsl"
#include "/include/utility/space_conversion.glsl"

#define CAMERA_STATE_RW
#include "/include/post_processing/camera_state.glsl"

shared uint s_bins[HISTOGRAM_BINS];
shared uint s_weight_sum;
shared uint s_af_depth_sum_mm;
shared uint s_af_weight_sum;

float metering_weight(vec2 uv) {
#if CAMERA_METERING_MODE == CAMERA_METERING_SPOT
    vec2 d = (uv - 0.5) * vec2(aspectRatio, 1.0);
    return 0.04 + 0.96 * exp(-18.0 * dot(d, d));
#elif CAMERA_METERING_MODE == CAMERA_METERING_UNIFORM
    return 1.0;
#else
    // Evaluative center-weighted metering (suppresses sky-horizon tipping)
    vec2 d = (uv - 0.5) * vec2(aspectRatio, 1.0);
    return 0.30 + 0.70 * exp(-2.8 * dot(d, d));
#endif
}

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid < uint(HISTOGRAM_BINS)) {
        s_bins[lid] = 0u;
    }
    if (lid == 0u) {
        s_weight_sum = 0u;
        s_af_depth_sum_mm = 0u;
        s_af_weight_sum = 0u;
    }
    barrier();

    ivec2 full_size = textureSize(colortex0, 0);
    ivec2 dispatch_size = max(ivec2(ceil(vec2(full_size) * 0.25)), ivec2(1));
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);

    if (all(lessThan(gid, dispatch_size))) {
        vec2 uv = (vec2(gid) + 0.5) / vec2(dispatch_size);
        ivec2 active_size = max(ivec2(round(vec2(full_size) * taau_render_scale)), ivec2(1));
        ivec2 texel = clamp(ivec2(uv * vec2(active_size)), ivec2(0), active_size - 1);

        vec3 rgb = texelFetch(colortex0, texel, 0).rgb;
        bool valid = !any(isnan(rgb)) && !any(isinf(rgb));
        rgb = valid ? max0(rgb) : vec3(0.0);

        float luma = dot(rgb, luminance_weights_rec2020);
        float bin = camera_hist_bin_from_luma(luma);
        uint bin0 = min(uint(bin), uint(HISTOGRAM_BINS - 1));
        uint bin1 = min(bin0 + 1u, uint(HISTOGRAM_BINS - 1));

        // Integer weight [1..16] guarantees zero uint32 overflow even at 8K
        float w = metering_weight(uv) * 16.0;
        float frac_w = fract(bin);
        uint w1 = uint(round(w * frac_w));
        uint w0 = max(1u, uint(round(w)) - w1);

        atomicAdd(s_bins[bin0], w0);
        if (w1 > 0u) {
            atomicAdd(s_bins[bin1], w1);
        }
        atomicAdd(s_weight_sum, w0 + w1);

        // Multi-sample center-zone Auto-Focus depth probe (radius ~4.5% of screen height)
        vec2 af_d = (uv - 0.5) * vec2(aspectRatio, 1.0);
        float af_r2 = dot(af_d, af_d);
        if (af_r2 < 0.002025) { // 0.045^2
            float depth = texelFetch(depthtex0, texel, 0).x;
            float dist_m = -1.0;

            if (depth < 1.0 - 1e-6) {
                bool is_hand;
                fix_hand_depth(depth, is_hand);
                dist_m = screen_to_view_space_depth(gbufferProjectionInverse, depth);
            }
#ifdef LOD_MOD_ACTIVE
            else {
                ivec2 lod_size = textureSize(lod_depth_tex, 0);
                ivec2 lod_texel = clamp(
                    ivec2(uv * vec2(lod_size) * lod_depth_tex_scale),
                    ivec2(0),
                    max(lod_size - 1, ivec2(0))
                );
                float depth_lod = texelFetch(lod_depth_tex, lod_texel, 0).x;
                if (is_lod_terrain(depth, depth_lod)) {
                    dist_m = screen_to_view_space_depth(lod_projection_matrix_inverse, depth_lod);
                }
            }
#endif
            if (dist_m > 0.05 && !isnan(dist_m) && !isinf(dist_m)) {
                float af_w = exp(-900.0 * af_r2);
                uint iw = max(1u, uint(round(af_w * 16.0)));
                uint mm = uint(round(clamp(dist_m, 0.15, 250.0) * 1000.0));
                atomicAdd(s_af_depth_sum_mm, mm * iw);
                atomicAdd(s_af_weight_sum, iw);
            }
        }
    }

    barrier();

    if (lid < uint(HISTOGRAM_BINS)) {
        uint c = s_bins[lid];
        if (c > 0u) {
            atomicAdd(camera_state.hist_bins[lid], c);
        }
    }
    if (lid == 0u) {
        if (s_weight_sum > 0u) {
            atomicAdd(camera_state.hist_weight_sum, s_weight_sum);
        }
        if (s_af_weight_sum > 0u) {
            atomicAdd(camera_state.af_depth_sum_mm, s_af_depth_sum_mm);
            atomicAdd(camera_state.af_weight_sum, s_af_weight_sum);
        }
    }
}
