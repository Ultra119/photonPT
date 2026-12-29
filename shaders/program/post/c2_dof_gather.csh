/*
--------------------------------------------------------------------------------

  Photon Shader — Physical 2-Layer Thin-Lens DoF (Pass B / composite2_b)

  Half-resolution 2-layer (Near / Far) polygonal bokeh gather:
    - 3x3 tile CoC dilation (covers +/- 48 full-res px near-field bleed!)
    - Exact zero-cost early-out for razor-sharp in-focus tiles
    - Polygonal N-bladed curved iris + anamorphic oval bokeh
    - Mechanical cat's-eye corner bokeh vignetting (f-stop coupled)
    - Subtle longitudinal chromatic aberration (LoCA: green far / magenta near)
    - Strict Far-layer foreground rejection + Near-layer foreground bleed alpha

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(0.5, 0.5);

layout(rgba16f) uniform image2D colorimg13; // BL: input (rgb, CoC); BR: Far; TL: Near

uniform sampler2D colortex6;  // 16x16 tile max (near_coc_norm, far_coc_norm)
uniform sampler2D noisetex;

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

    // 3x3 tile CoC dilation (each tile = 16x16 half-res px -> covers full MAX_COC!)
    ivec2 tile = hpos >> 4;
    ivec2 max_tile = max(((half_res + 15) >> 4) - 1, ivec2(0));
    float dil_near = 0.0;
    float dil_far = 0.0;
    for (int ty = -1; ty <= 1; ++ty) {
        for (int tx = -1; tx <= 1; ++tx) {
            ivec2 tc = clamp(tile + ivec2(tx, ty), ivec2(0), max_tile);
            vec2 tval = texelFetch(colortex6, tc, 0).rg;
            dil_near = max(dil_near, tval.x);
            dil_far = max(dil_far, tval.y);
        }
    }
    dil_near *= DOF_MAX_COC_UV;
    dil_far *= DOF_MAX_COC_UV;

    float px_coc = 1.0 / float(max(half_res.y, 1));
    // Exact zero-cost early-out when the entire 3x3 tile neighborhood is in focus
    if (dil_near < 0.35 * px_coc && center_coc < 0.35 * px_coc) {
        imageStore(colorimg13, far_dst, vec4(center_data.rgb, 1.0));
        imageStore(colorimg13, near_dst, vec4(0.0));
        return;
    }

    // Gather radius covers max(center Far CoC, dilated Near CoC)
    float far_r = max0(center_coc);
    float near_r = dil_near;
    float gather_r = max(far_r, near_r);

    // Camera optical parameters from solved CameraState
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
    float curvature = clamp01(camera_state.aperture_curvature);
    float anamorphic = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    float catseye_str = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? clamp01(camera_state.eff_catseye) : 0.25;
    float loca_str = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? clamp01(camera_state.eff_loca) : 0.0;

    vec2 screen_uv = (vec2(hpos) + 0.5) / vec2(half_res);
    vec2 aspect_scale = vec2(rcp(max(aspectRatio, 0.25)), 1.0);
    ivec2 max_hpos = half_res - 1;

    // Blue-noise temporal spiral angle for TAA-clean smooth bokeh
    float phi = texelFetch(noisetex, hpos & 511, 0).b;
    phi = r1(frameCounter, phi) * tau;

    int sample_count = clamp(int(DOF_SAMPLES), 12, 80);
    float inv_samples = rcp(float(sample_count));

    vec3 far_sum = vec3(0.0);
    vec3 far_wsum = vec3(0.0);
    vec3 near_sum = vec3(0.0);
    vec3 near_wsum = vec3(0.0);
    float near_cov_sum = 0.0;

    // Center tap anchors far-field stability on tiny CoCs
    if (center_coc >= 0.0) {
        float w_c = 0.5 * inv_samples;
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

        // Polygonal N-bladed iris + anamorphic vertical oval bokeh warp
        vec2 shaped = dof_warp_aperture(disc, blades, curvature, anamorphic);
        vec2 sample_uv = screen_uv + shaped * (gather_r * aspect_scale);
        ivec2 tap_coord = clamp(ivec2(sample_uv * vec2(half_res)), ivec2(0), max_hpos);

        vec4 tap = imageLoad(colorimg13, tap_coord);
        float s_coc = tap.a;
        float dist_coc = r_unit * gather_r;

        // 1. Far-field layer: strictly reject foreground samples that are closer
        //    than the center pixel (eliminates sharp-foreground bleeding onto bokeh!)
        if (far_r > 0.25 * px_coc && s_coc > 0.0) {
            float far_reach = smoothstep(dist_coc - px_coc, dist_coc + px_coc, s_coc);
            // Allow sample to contribute only if it is at or behind center depth
            float behind_gate = smoothstep(center_coc - 1.5 * px_coc, center_coc + 0.5 * px_coc, s_coc);
            // Weight inversely by bokeh disc area so small sharp regions don't get
            // drowned out while bright defocused highlights keep crisp bokeh edges
            float area_w = rcp(max(s_coc * s_coc, px_coc * px_coc));
            float wf = w_cat * far_reach * behind_gate * min(area_w * (px_coc * px_coc) * 16.0, 1.0);
            if (wf > 1e-5) {
                vec3 loca = dof_loca_tint(r_unit, s_coc, loca_str);
                far_sum += tap.rgb * (loca * wf);
                far_wsum += loca * wf;
            }
        }

        // 2. Near-field layer: blurred foreground objects (leaves, pillars, hand)
        //    expand smoothly OVER sharp background surfaces!
        if (near_r > 0.25 * px_coc && s_coc < 0.0) {
            float s_near = -s_coc;
            float near_reach = smoothstep(dist_coc - px_coc, dist_coc + px_coc, s_near);
            float wn = w_cat * near_reach;
            if (wn > 1e-5) {
                vec3 loca = dof_loca_tint(r_unit, s_coc, loca_str);
                near_sum += tap.rgb * (loca * wn);
                near_wsum += loca * wn;
                // Coverage proportional to how much this near disc covers center
                near_cov_sum += wn * smoothstep(0.35 * px_coc, 1.8 * px_coc, s_near);
            }
        }
    }

    // Resolve Far layer
    vec3 far_rgb = (min_of(far_wsum) > 1e-5)
        ? (far_sum / far_wsum)
        : center_data.rgb;
    float far_conf = clamp01(max_of(far_wsum) * 8.0);
    imageStore(colorimg13, far_dst, vec4(min(max0(far_rgb), vec3(60000.0)), far_conf));

    // Resolve Near layer with physically smooth foreground opacity alpha
    vec3 near_rgb = (min_of(near_wsum) > 1e-5)
        ? (near_sum / near_wsum)
        : vec3(0.0);
    float near_alpha = clamp01(near_cov_sum * inv_samples * 2.4);
    imageStore(colorimg13, near_dst, vec4(min(max0(near_rgb), vec3(60000.0)), near_alpha));
}
