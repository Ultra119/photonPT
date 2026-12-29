/*
--------------------------------------------------------------------------------

  Photon Shader — Physical 2-Layer Thin-Lens DoF (Pass B / composite2_b)

  Half-resolution 2-layer (Near / Far) physical polygonal bokeh gather:
    - 3x3 tile CoC dilation read from colortex13 TR quadrant (zero colortex6 touch!)
    - Exact zero-cost early-out for razor-sharp in-focus tiles
    - Polygonal N-bladed curved iris + anamorphic oval bokeh
    - Petzval / Helios-44 Swirly Bokeh tangential corner rotation
    - Physically sign-flipping Spherical Aberration bokeh profile (creamy core
      vs soap-bubble ring with opposite sign near vs far)
    - Mechanical cat's-eye corner bokeh vignetting (f-stop coupled)
    - Subtle longitudinal chromatic aberration (LoCA: green far / magenta near)
    - Strict Far-layer foreground rejection + Near-layer foreground bleed alpha

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(0.5, 0.5);

// BL: input Mip0 (rgb, CoC); BR: Far; TL: Near; TR: tile max + Far Mip1/Mip2
layout(rgba16f) uniform image2D colorimg13;

uniform float aspectRatio;
uniform int frameCounter;

#include "/include/utility/random.glsl"
#include "/include/utility/sampling.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"

void main() {
    ivec2 full_res = imageSize(colorimg13);
    ivec2 half_max, half_res;
    dof_quadrant_sizes(full_res, half_max, half_res);

    ivec2 hpos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(hpos, half_res))) {
        return;
    }

    ivec2 far_dst = ivec2(half_max.x + hpos.x, hpos.y);
    ivec2 near_dst = ivec2(hpos.x, half_max.y + hpos.y);

    vec4 center_data = imageLoad(colorimg13, hpos);
    float center_coc = center_data.a;

    // 3x3 tile CoC dilation from colortex13 TR quadrant (each tile = 16x16 half-res px)
    ivec2 tile = hpos >> 4;
    ivec2 max_tile = min(max(((half_res + 15) >> 4) - 1, ivec2(0)), max(full_res - half_max - 1, ivec2(0)));
    float dil_near = 0.0;
    float dil_far = 0.0;
    for (int ty = -1; ty <= 1; ++ty) {
        for (int tx = -1; tx <= 1; ++tx) {
            ivec2 tc = clamp(tile + ivec2(tx, ty), ivec2(0), max_tile);
            vec2 tval = imageLoad(colorimg13, half_max + tc).rg;
            dil_near = max(dil_near, tval.x);
            dil_far = max(dil_far, tval.y);
        }
    }
    dil_near *= DOF_MAX_COC_UV;
    dil_far *= DOF_MAX_COC_UV;

    float px_coc = 1.0 / float(max(half_res.y, 1));
    // Exact zero-cost early-out when the entire 3x3 tile neighborhood is in focus.
    // Store far_conf = 0.0 so c2_dof.fsh's 3x3 tent post-filter NEVER leaks
    // sharp in-focus foreground pixels into adjacent defocused background!
    if (dil_near < 0.35 * px_coc && center_coc < 0.35 * px_coc) {
        imageStore(colorimg13, far_dst, vec4(center_data.rgb, 0.0));
        imageStore(colorimg13, near_dst, vec4(0.0));
        return;
    }

    // Strictly decouple Far & Near gather radii so distant bright sky NEVER
    // punches past center_coc onto closer dark surfaces near foreground edges,
    // and 100% of samples always cover each active layer's true disc!
    float far_r = max0(center_coc);
    float near_r = dil_near;
    bool do_far = (far_r > 0.25 * px_coc);
    bool do_near = (near_r > 0.25 * px_coc);

    ivec2 mip1_orig, mip1_res, mip2_orig, mip2_res;
    dof_far_mip_layout(half_max, half_res, mip1_orig, mip1_res, mip2_orig, mip2_res);

    // Camera optical parameters from solved CameraState
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
    float curvature = clamp01(camera_state.aperture_curvature);
    float anamorphic = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    float catseye_str = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? clamp01(camera_state.eff_catseye) : 0.25;
    float loca_str = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? clamp01(camera_state.eff_loca) : 0.0;
    float sa_profile = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? clamp(camera_state.eff_sa_profile, -1.0, 1.0) : 0.0;
    float swirl_str = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? clamp01(camera_state.eff_swirly_bokeh) : 0.0;

    vec2 screen_uv = (vec2(hpos) + 0.5) / vec2(half_res);
    vec2 aspect_scale = vec2(rcp(max(aspectRatio, 0.25)), 1.0);
    ivec2 max_hpos = half_res - 1;
    ivec2 max_m1 = mip1_res - 1;
    ivec2 max_m2 = mip2_res - 1;

    // Spatiotemporal Interleaved Gradient Noise (IGN) — anti-correlated 3x3
    // spatial spectrum replaces white noisetex.b so c2_dof.fsh's 3x3 tent
    // post-filter cancels sampling variance cleanly in a single frame!
    float ign = fract(52.9829189 * fract(dot(vec2(hpos), vec2(0.06711056, 0.00583715))));
    float phi = fract(ign + float(frameCounter & 63) * 0.6180339887) * tau;

    int sample_count = clamp(int(DOF_SAMPLES), 12, 80);
    float inv_samples = rcp(float(sample_count));

    // Adaptive Far mip selection matching sample spacing across the bokeh disc:
    // eliminates Poisson dithering on high-contrast sky/foliage borders!
    float far_r_px = far_r * float(half_res.y);
    float tap_spacing = far_r_px * sqrt(pi * inv_samples);
    int far_mip = (tap_spacing >= 2.40) ? 2 : ((tap_spacing >= 1.25) ? 1 : 0);

    vec3 far_sum = vec3(0.0);
    vec3 far_wsum = vec3(0.0);
    vec3 near_sum = vec3(0.0);
    vec3 near_wsum = vec3(0.0);
    float near_cov_sum = 0.0;

    // Center tap anchors far-field stability on tiny CoCs
    if (do_far) {
        float w_c = 0.5 * inv_samples * dof_sa_weight(0.0, center_coc, sa_profile);
        far_sum += center_data.rgb * w_c;
        far_wsum += vec3(w_c);
    }

    for (int i = 0; i < sample_count; ++i) {
        vec2 disc = vogel_disc_sample(i, sample_count, phi);
        float r_unit = length(disc);

        // Mechanical cat's-eye corner bokeh clipping
        float w_cat = dof_catseye_weight(disc, screen_uv, f_stop, catseye_str);
        if (w_cat <= 1e-4) {
            continue;
        }

        // Polygonal N-bladed iris + anamorphic vertical oval + Petzval Swirly Bokeh
        vec2 shaped = dof_warp_aperture(disc, blades, curvature, anamorphic);
        shaped = dof_warp_swirly(shaped, screen_uv, f_stop, swirl_str);
        vec2 dir_uv = shaped * aspect_scale;

        // 1. Far-field layer: strictly bounded to center pixel's own CoC (far_r)
        //    and sampled from footprint-matched CoC-safe Mip0/Mip1/Mip2!
        if (do_far) {
            vec2 far_uv = screen_uv + dir_uv * far_r;
            vec4 ftap;
            if (far_mip == 2) {
                ivec2 mc = clamp(ivec2(far_uv * vec2(mip2_res)), ivec2(0), max_m2);
                ftap = imageLoad(colorimg13, mip2_orig + mc);
            } else if (far_mip == 1) {
                ivec2 mc = clamp(ivec2(far_uv * vec2(mip1_res)), ivec2(0), max_m1);
                ftap = imageLoad(colorimg13, mip1_orig + mc);
            } else {
                ivec2 tc = clamp(ivec2(far_uv * vec2(half_res)), ivec2(0), max_hpos);
                ftap = imageLoad(colorimg13, tc);
            }

            float s_coc = ftap.a;
            if (s_coc > 0.0) {
                float dist_coc = r_unit * far_r;
                float far_reach = smoothstep(dist_coc - px_coc, dist_coc + px_coc, s_coc);
                float behind_gate = smoothstep(center_coc - 2.0 * px_coc, center_coc + 1.0 * px_coc, s_coc);
                float area_w = rcp(max(s_coc * s_coc, px_coc * px_coc));
                float r_in_disc = clamp01(dist_coc / max(s_coc, px_coc));
                float w_sa = dof_sa_weight(r_in_disc, s_coc, sa_profile);
                float wf = w_cat * w_sa * far_reach * behind_gate * min(area_w * (px_coc * px_coc) * 16.0, 1.0);
                if (wf > 1e-5) {
                    vec3 loca = dof_loca_tint(r_in_disc, s_coc, loca_str);
                    far_sum += ftap.rgb * (loca * wf);
                    far_wsum += loca * wf;
                }
            }
        }

        // 2. Near-field layer: blurred foreground objects (leaves, pillars, hand)
        //    expand smoothly OVER sharp background surfaces!
        if (do_near) {
            vec2 near_uv = screen_uv + dir_uv * near_r;
            ivec2 ntc = clamp(ivec2(near_uv * vec2(half_res)), ivec2(0), max_hpos);
            vec4 ntap = imageLoad(colorimg13, ntc);
            float s_coc = ntap.a;
            if (s_coc < 0.0) {
                float s_near = -s_coc;
                float dist_coc = r_unit * near_r;
                float near_reach = smoothstep(dist_coc - px_coc, dist_coc + px_coc, s_near);
                float r_in_disc = clamp01(dist_coc / max(s_near, px_coc));
                float w_sa = dof_sa_weight(r_in_disc, s_coc, sa_profile);
                float wn = w_cat * w_sa * near_reach;
                if (wn > 1e-5) {
                    vec3 loca = dof_loca_tint(r_in_disc, s_coc, loca_str);
                    near_sum += ntap.rgb * (loca * wn);
                    near_wsum += loca * wn;
                    near_cov_sum += (w_cat * near_reach) * smoothstep(0.35 * px_coc, 1.8 * px_coc, s_near);
                }
            }
        }
    }

    // Resolve Far layer: far_conf is 0.0 on sharp/near pixels so c2_dof.fsh's
    // CoC-safe 3x3 tent post-filter never leaks sharp foreground edges!
    vec3 far_rgb = (min_of(far_wsum) > 1e-5)
        ? (far_sum / far_wsum)
        : center_data.rgb;
    float far_conf = smoothstep(0.25 * px_coc, 1.2 * px_coc, center_coc) * clamp01(max_of(far_wsum) * 8.0);
    imageStore(colorimg13, far_dst, vec4(min(max0(far_rgb), vec3(60000.0)), far_conf));

    // Resolve Near layer with physically smooth foreground opacity alpha
    vec3 near_rgb = (min_of(near_wsum) > 1e-5)
        ? (near_sum / near_wsum)
        : vec3(0.0);
    float near_alpha = clamp01(near_cov_sum * inv_samples * 2.4);
    imageStore(colorimg13, near_dst, vec4(min(max0(near_rgb), vec3(60000.0)), near_alpha));
}
