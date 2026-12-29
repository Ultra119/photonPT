/*
--------------------------------------------------------------------------------

  Photon Shader — Physical 2-Layer Thin-Lens DoF (Pass A / composite2_a)

  Half-resolution presort, 16x16 tile max-CoC reduction, & Hybrid Bokeh Splat
  highlight candidate extraction:
    - Computes exact signed thin-lens CoC with Petzval field curvature
    - Stores depth-consistent half-res (HDR rgb, signed CoC) in colortex13 BL
    - Reduces per-tile (max_near_coc, max_far_coc) into colortex13 TR quadrant
      (preserving colortex6 RT-AO temporal history completely!)
    - On Vulkan Movie mode: isolates high-contrast HDR point highlights (torches,
      lanterns, stars, water glints), appends them to bufferObject.11, and
      subtracts exact extracted excess energy from the gather input so total
      photometric energy is conserved 1:1.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const vec2 workGroupsRender = vec2(0.5, 0.5);

layout(rgba16f) writeonly uniform image2D colorimg13;

uniform sampler2D colortex0;
uniform sampler2D depthtex0;

uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform float near;
uniform float far;
uniform vec2 taa_offset;

#include "/include/utility/color.glsl"
#include "/include/utility/space_conversion.glsl"
#include "/include/post_processing/camera_state.glsl"
#include "/include/post_processing/dof_common.glsl"
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
#define BOKEH_SPLAT_RW
#include "/include/post_processing/bokeh_splat_common.glsl"
#endif

shared uint s_max_near_u;
shared uint s_max_far_u;
shared vec4 s_half_tile[16][16];
shared vec4 s_mip1_tile[8][8];

void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) {
        s_max_near_u = 0u;
        s_max_far_u = 0u;
    }
    barrier();

    ivec2 full_res = textureSize(colortex0, 0);
    ivec2 act_res = max(ivec2(round(vec2(full_res) * taau_render_scale)), ivec2(2));
    ivec2 half_max, half_res;
    dof_quadrant_sizes(full_res, half_max, half_res);

    ivec2 hpos = ivec2(gl_GlobalInvocationID.xy);
    int lx = int(gl_LocalInvocationID.x);
    int ly = int(gl_LocalInvocationID.y);
    vec4 half_val = vec4(0.0);

    if (all(lessThan(hpos, half_res))) {
        ivec2 base = min(hpos * 2, act_res - 1);
        ivec2 p00 = base;
        ivec2 p10 = min(base + ivec2(1, 0), act_res - 1);
        ivec2 p01 = min(base + ivec2(0, 1), act_res - 1);
        ivec2 p11 = min(base + ivec2(1, 1), act_res - 1);

        vec2 inv_act = vec2(rcp(float(act_res.x)), rcp(float(act_res.y)));
        vec2 uv00 = (vec2(p00) + 0.5) * inv_act;
        vec2 uv10 = (vec2(p10) + 0.5) * inv_act;
        vec2 uv01 = (vec2(p01) + 0.5) * inv_act;
        vec2 uv11 = (vec2(p11) + 0.5) * inv_act;

        bool sky00, sky10, sky01, sky11;
        float z00 = dof_linear_depth_m(depthtex0, p00, uv00, sky00);
        float z10 = dof_linear_depth_m(depthtex0, p10, uv10, sky10);
        float z01 = dof_linear_depth_m(depthtex0, p01, uv01, sky01);
        float z11 = dof_linear_depth_m(depthtex0, p11, uv11, sky11);

        float coc00 = dof_signed_coc_uv_at(z00, uv00);
        float coc10 = dof_signed_coc_uv_at(z10, uv10);
        float coc01 = dof_signed_coc_uv_at(z01, uv01);
        float coc11 = dof_signed_coc_uv_at(z11, uv11);

        vec3 c00 = max0(texelFetch(colortex0, p00, 0).rgb);
        vec3 c10 = max0(texelFetch(colortex0, p10, 0).rgb);
        vec3 c01 = max0(texelFetch(colortex0, p01, 0).rgb);
        vec3 c11 = max0(texelFetch(colortex0, p11, 0).rgb);

        if (any(isnan(c00)) || any(isinf(c00))) c00 = vec3(0.0);
        if (any(isnan(c10)) || any(isinf(c10))) c10 = vec3(0.0);
        if (any(isnan(c01)) || any(isinf(c01))) c01 = vec3(0.0);
        if (any(isnan(c11)) || any(isinf(c11))) c11 = vec3(0.0);

#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
        // Hybrid Highlight Bokeh Splatting candidate extraction:
        // Pick brightest pixel in the 2x2 full-res block; extract its excess HDR
        // highlight flux if meaningfully defocused and locally prominent (torches,
        // lanterns, stars, water glints — never floods on uniform daytime sky!).
        float l00 = dot(c00, luminance_weights_rec2020);
        float l10 = dot(c10, luminance_weights_rec2020);
        float l01 = dot(c01, luminance_weights_rec2020);
        float l11 = dot(c11, luminance_weights_rec2020);

        int best_idx = 0;
        float best_l = l00;
        vec3 best_c = c00;
        float best_coc = coc00;
        float best_z = z00;
        vec2 best_uv = uv00;
        bool best_sky = sky00;

        if (l10 > best_l) { best_idx = 1; best_l = l10; best_c = c10; best_coc = coc10; best_z = z10; best_uv = uv10; best_sky = sky10; }
        if (l01 > best_l) { best_idx = 2; best_l = l01; best_c = c01; best_coc = coc01; best_z = z01; best_uv = uv01; best_sky = sky01; }
        if (l11 > best_l) { best_idx = 3; best_l = l11; best_c = c11; best_coc = coc11; best_z = z11; best_uv = uv11; best_sky = sky11; }

        float exposure = camera_get_exposure();
        float luma_ev = best_l * exposure;
        float px_coc_full = 1.0 / float(max(act_res.y, 1));
        float abs_coc = abs(best_coc);

        if (luma_ev > 3.80 && abs_coc > 2.2 * px_coc_full) {
            // Check 4-tap wider neighborhood (+/-3 px) to reject flat bright surfaces
            // AND daytime sky gaps peeking behind dark foliage (which are NOT stars!).
            ivec2 bp = (best_idx == 0) ? p00 : ((best_idx == 1) ? p10 : ((best_idx == 2) ? p01 : p11));
            ivec2 np0 = clamp(bp + ivec2( 3,  0), ivec2(0), act_res - 1);
            ivec2 np1 = clamp(bp + ivec2(-3,  0), ivec2(0), act_res - 1);
            ivec2 np2 = clamp(bp + ivec2( 0,  3), ivec2(0), act_res - 1);
            ivec2 np3 = clamp(bp + ivec2( 0, -3), ivec2(0), act_res - 1);

            float n0 = dot(max0(texelFetch(colortex0, np0, 0).rgb), luminance_weights_rec2020);
            float n1 = dot(max0(texelFetch(colortex0, np1, 0).rgb), luminance_weights_rec2020);
            float n2 = dot(max0(texelFetch(colortex0, np2, 0).rgb), luminance_weights_rec2020);
            float n3 = dot(max0(texelFetch(colortex0, np3, 0).rgb), luminance_weights_rec2020);
            float local_avg = 0.25 * (n0 + n1 + n2 + n3);
            float contrast_ratio = best_l / max(local_avg, 1e-4);

            // Sky pixels ONLY splat genuine pinpoint night stars surrounded by dark sky
            // (never bright daytime sky/clouds peeking through tree canopy leaves!).
            bool pass_contrast = false;
            if (best_sky) {
                float d0 = texelFetch(depthtex0, np0, 0).x;
                float d1 = texelFetch(depthtex0, np1, 0).x;
                float d2 = texelFetch(depthtex0, np2, 0).x;
                float d3 = texelFetch(depthtex0, np3, 0).x;
                bool all_sky_nbr = (min(min(d0, d1), min(d2, d3)) >= 1.0 - 1e-5);
                bool dark_sky_bg = (local_avg * exposure < 0.75);
                pass_contrast = all_sky_nbr && dark_sky_bg && (contrast_ratio > 2.20);
            } else {
                // World geometry: strictly true HDR emitters / specular glints (never diffuse sunlit leaves!)
                pass_contrast = (contrast_ratio > 1.65);
            }

            if (pass_contrast) {
                float ramp_l = smoothstep(3.80, 7.50, luma_ev);
                float ramp_c = smoothstep(2.2 * px_coc_full, 4.8 * px_coc_full, abs_coc);
                float contrast_gate = best_sky
                    ? smoothstep(2.20, 3.50, contrast_ratio)
                    : smoothstep(1.65, 2.60, contrast_ratio);
                float extract_frac = clamp01(ramp_l * ramp_c * contrast_gate) * 0.85;

                if (extract_frac > 0.02) {
                    uint slot = atomicAdd(bokeh_splat.sprite_count, 1u);
                    if (slot < BOKEH_MAX_SPRITES) {
                        // Soft-cap single-pixel firefly flux so one 50k-nit pixel doesn't blow out an entire bokeh disc
                        vec3 c_capped = best_c;
                        float cap_luma = 65.0 / max(exposure, 0.05);
                        if (best_l > cap_luma) {
                            float soft_l = cap_luma * (1.0 + 0.35 * log2(best_l / cap_luma));
                            c_capped *= soft_l / best_l;
                        }
                        vec3 rgb_extract = c_capped * extract_frac;
                        bokeh_splat.sprite_pos_coc_z[slot] = vec4(best_uv, best_coc, best_z);
                        bokeh_splat.sprite_rgb_meta[slot] = vec4(min(rgb_extract, vec3(60000.0)), luma_ev);

                        // Subtract exact extracted energy from the source pixel before
                        // bilateral gather downsample -> 1:1 photometric conservation!
                        if (best_idx == 0)      c00 = max0(c00 - rgb_extract);
                        else if (best_idx == 1) c10 = max0(c10 - rgb_extract);
                        else if (best_idx == 2) c01 = max0(c01 - rgb_extract);
                        else                    c11 = max0(c11 - rgb_extract);
                    }
                }
            }
        }
#endif

        // Bilateral CoC-weighted 2x2 downsample: prevents sharp foreground colors
        // from bleeding into blurred background texels across depth edges.
        float c_min = min(min(coc00, coc10), min(coc01, coc11));
        float c_max = max(max(coc00, coc10), max(coc01, coc11));
        float coc_rep = (abs(c_min) > abs(c_max)) ? c_min : c_max;

        float w00 = rcp(0.002 + abs(coc00 - coc_rep));
        float w10 = rcp(0.002 + abs(coc10 - coc_rep));
        float w01 = rcp(0.002 + abs(coc01 - coc_rep));
        float w11 = rcp(0.002 + abs(coc11 - coc_rep));
        float wsum = w00 + w10 + w01 + w11;

        vec3 rgb = (w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11) / wsum;
        float coc_avg = (w00 * coc00 + w10 * coc10 + w01 * coc01 + w11 * coc11) / wsum;

        if (any(isnan(rgb)) || any(isinf(rgb))) {
            rgb = vec3(0.0);
        }

        half_val = vec4(min(rgb, vec3(60000.0)), coc_avg);
        imageStore(colorimg13, hpos, half_val);

        // Track tile max Near and Far CoC across the 2x2 full-res footprint
        float near_c = max0(-c_min);
        float far_c = max0(c_max);
        uint near_u = uint(round(clamp01(near_c / DOF_MAX_COC_UV) * 65535.0));
        uint far_u = uint(round(clamp01(far_c / DOF_MAX_COC_UV) * 65535.0));
        if (near_u > 0u) atomicMax(s_max_near_u, near_u);
        if (far_u > 0u)  atomicMax(s_max_far_u, far_u);
    }

    s_half_tile[ly][lx] = half_val;
    memoryBarrierShared();
    barrier();

    ivec2 mip1_orig, mip1_res, mip2_orig, mip2_res;
    dof_far_mip_layout(half_max, half_res, mip1_orig, mip1_res, mip2_orig, mip2_res);
    float px_coc_half = 1.0 / float(max(half_res.y, 1));

    // Build CoC-safe Far-only Mip1 (quarter-res, 2x2 half-res avg) in unused TR quadrant:
    // excludes sharp/in-focus foreground pixels (coc <= 0.15 px) so foreground trunks
    // NEVER bleed dark halos into distant sky, while pre-averaging bright sky & dark
    // defocused background to eliminate sparse-gather Poisson dithering!
    if ((lx & 1) == 0 && (ly & 1) == 0) {
        vec4 q00 = s_half_tile[ly][lx];
        vec4 q10 = s_half_tile[ly][lx + 1];
        vec4 q01 = s_half_tile[ly + 1][lx];
        vec4 q11 = s_half_tile[ly + 1][lx + 1];

        float w00 = smoothstep(0.15 * px_coc_half, 1.0 * px_coc_half, q00.a);
        float w10 = smoothstep(0.15 * px_coc_half, 1.0 * px_coc_half, q10.a);
        float w01 = smoothstep(0.15 * px_coc_half, 1.0 * px_coc_half, q01.a);
        float w11 = smoothstep(0.15 * px_coc_half, 1.0 * px_coc_half, q11.a);
        float wsum = w00 + w10 + w01 + w11;

        vec4 m1 = vec4(0.0);
        if (wsum > 1e-4) {
            vec3 rgb_m1 = (w00 * q00.rgb + w10 * q10.rgb + w01 * q01.rgb + w11 * q11.rgb) / wsum;
            float coc_m1 = (w00 * q00.a + w10 * q10.a + w01 * q01.a + w11 * q11.a) / wsum;
            m1 = vec4(min(max0(rgb_m1), vec3(60000.0)), coc_m1);
        }
        s_mip1_tile[ly >> 1][lx >> 1] = m1;

        ivec2 m1_pos = hpos >> 1;
        if (all(lessThan(m1_pos, mip1_res))) {
            ivec2 dst1 = mip1_orig + m1_pos;
            if (all(lessThan(dst1, full_res))) {
                imageStore(colorimg13, dst1, m1);
            }
        }
    }

    memoryBarrierShared();
    barrier();

    // Build CoC-safe Far-only Mip2 (eighth-res, 4x4 half-res avg) for wide cinema bokeh
    if ((lx & 3) == 0 && (ly & 3) == 0) {
        int mx = lx >> 1;
        int my = ly >> 1;
        vec4 p00 = s_mip1_tile[my][mx];
        vec4 p10 = s_mip1_tile[my][mx + 1];
        vec4 p01 = s_mip1_tile[my + 1][mx];
        vec4 p11 = s_mip1_tile[my + 1][mx + 1];

        float w00 = step(1e-5, p00.a);
        float w10 = step(1e-5, p10.a);
        float w01 = step(1e-5, p01.a);
        float w11 = step(1e-5, p11.a);
        float wsum = w00 + w10 + w01 + w11;

        vec4 m2 = vec4(0.0);
        if (wsum > 0.5) {
            vec3 rgb_m2 = (w00 * p00.rgb + w10 * p10.rgb + w01 * p01.rgb + w11 * p11.rgb) / wsum;
            float coc_m2 = (w00 * p00.a + w10 * p10.a + w01 * p01.a + w11 * p11.a) / wsum;
            m2 = vec4(min(max0(rgb_m2), vec3(60000.0)), coc_m2);
        }

        ivec2 m2_pos = hpos >> 2;
        if (all(lessThan(m2_pos, mip2_res))) {
            ivec2 dst2 = mip2_orig + m2_pos;
            if (all(lessThan(dst2, full_res))) {
                imageStore(colorimg13, dst2, m2);
            }
        }
    }

    if (lid == 0u) {
        // Store 16x16 half-res tile max CoC in bottom-left of colortex13 TR quadrant
        ivec2 tile_coord = ivec2(gl_WorkGroupID.xy);
        ivec2 dst_tile = half_max + tile_coord;
        if (all(lessThan(dst_tile, full_res))) {
            float tile_near = float(s_max_near_u) / 65535.0;
            float tile_far = float(s_max_far_u) / 65535.0;
            imageStore(colorimg13, dst_tile, vec4(tile_near, tile_far, 0.0, 1.0));
        }
    }
}
