/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass G / composite5_g)

  Per-frame Pass 3 of 3:
    1. Horizontal 512-pt Inverse FFT in LDS -> physical Polychromatic Diffraction
       + Optical Veil
    2. Baked Optical Lens Dirt illumination (intensified naturally in rain)
    3. Writes clean optical glare into colorimg13 [0..active_w+1, 0..active_h+1]
       (Smooth multi-element lens ghosts sample this already-convolved field in
        c19_color_grading with zero sparse-tap stamping artifacts!)

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

layout(rgba16f) writeonly uniform image2D colorimg13;

uniform sampler2D lens_dirt_tex; // Baked 512x512 optical lens dust/moisture bokeh

uniform float rainStrength;
uniform float wetness;

#include "/include/utility/color.glsl"
#include "/include/post_processing/camera_state.glsl"

#define FFT_USE_RGB_LDS
#include "/include/post_processing/fft_glare_common.glsl"

void main() {
    uint tid = gl_LocalInvocationID.x;
    int y = int(gl_WorkGroupID.y);
    uint base = tid << 2u;

    int row_off = y * FFT_N;
    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        int idx = row_off + int(x);
        uint br = bitrev9(x);
        s_fft_r[br] = fft_glare.work_r[idx];
        s_fft_g[br] = fft_glare.work_g[idx];
        s_fft_b[br] = fft_glare.work_b[idx];
    }

    // Final Horizontal Inverse 512-pt FFT
    fft512_rgb_lds(tid, true);

    int act_w = int(fft_glare.active_w);
    int act_h = int(fft_glare.active_h);
    int px = int(fft_glare.pad_x);
    int py = int(fft_glare.pad_y);

    // Write [0 .. act_w + 1, 0 .. act_h + 1] (2-texel margin for clean bicubic upsample)
    int gy = y - py;
    if (gy < 0 || gy > act_h + 1) {
        return;
    }

    ivec2 img_size = imageSize(colorimg13);
    if (gy >= img_size.y) {
        return;
    }

    float exposure = camera_get_exposure();
    float veil_mix = clamp(0.11 * float(BLOOM_INTENSITY), 0.0, 0.45);
    float dirt_str = clamp(camera_state.eff_lens_dirt, 0.0, 2.5)
        * (1.0 + 0.70 * clamp01(wetness) + 0.55 * clamp01(rainStrength));
    vec2 inv_act = vec2(rcp(float(max(act_w, 1))), rcp(float(max(act_h, 1))));

    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        int gx = int(x) - px;
        if (gx < 0 || gx > act_w + 1 || gx >= img_size.x) {
            continue;
        }

        // Physical FFT convolved radiance (energy-conserving Fraunhofer diffraction + veil)
        vec3 fft_rgb = max0(vec3(s_fft_r[x].x, s_fft_g[x].x, s_fft_b[x].x));
        if (any(isnan(fft_rgb)) || any(isinf(fft_rgb))) {
            fft_rgb = vec3(0.0);
        }

        vec2 uv = clamp((vec2(float(gx), float(gy)) + 0.5) * inv_act, vec2(0.0), vec2(1.0));

        // Baked optical lens dirt illuminated exclusively by real optical glare
        vec3 dirt_rgb = vec3(0.0);
        if (dirt_str > 1e-4) {
            vec3 dirt_mask = sqr(textureLod(lens_dirt_tex, uv, 0.0).rgb);
            float glare_ev = dot(fft_rgb, luminance_weights_rec2020) * exposure;
            float dirt_gate = smoothstep(0.45, 2.20, glare_ev);
            dirt_rgb = fft_rgb * dirt_mask * (0.26 * dirt_str * veil_mix * dirt_gate);
        }

        vec3 glare_out = min(fft_rgb * veil_mix + dirt_rgb, vec3(60000.0));
        imageStore(colorimg13, ivec2(gx, gy), vec4(glare_out, veil_mix));
    }
}
