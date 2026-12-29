/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass F / composite5_f)

  Per-frame Pass 2 of 3 (Fused):
    1. Load column x from work_r/g/b -> Vertical 512-pt Forward FFT in LDS
    2. Complex multiply by cached Polychromatic OTF * inv_psf_sum
    3. Bit-reverse in LDS -> Vertical 512-pt Inverse FFT
    4. Store back to work_r/g/b

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

#define FFT_GLARE_RW
#define FFT_USE_RGB_LDS
#include "/include/post_processing/fft_glare_common.glsl"

void main() {
    uint tid = gl_LocalInvocationID.x;
    int x = int(gl_WorkGroupID.y);
    uint base = tid << 2u;

    for (uint t = 0u; t < 4u; ++t) {
        uint y = base + t;
        int idx = int(y) * FFT_N + x;
        uint br = bitrev9(y);
        s_fft_r[br] = fft_glare.work_r[idx];
        s_fft_g[br] = fft_glare.work_g[idx];
        s_fft_b[br] = fft_glare.work_b[idx];
    }

    // 1. Vertical Forward 512-pt FFT
    fft512_rgb_lds(tid, false);

    // 2. Multiply by cached Polychromatic OTF with exact DC normalization
    float norm_r = fft_glare.inv_psf_sum_r;
    float norm_g = fft_glare.inv_psf_sum_g;
    float norm_b = fft_glare.inv_psf_sum_b;

    vec2 tr0, tr1, tr2, tr3;
    vec2 tg0, tg1, tg2, tg3;
    vec2 tb0, tb1, tb2, tb3;

    {
        uint y = base + 0u;
        int idx = int(y) * FFT_N + x;
        tr0 = cmul(s_fft_r[y], unpackHalf2x16(fft_glare.otf_r[idx]) * norm_r);
        tg0 = cmul(s_fft_g[y], unpackHalf2x16(fft_glare.otf_g[idx]) * norm_g);
        tb0 = cmul(s_fft_b[y], unpackHalf2x16(fft_glare.otf_b[idx]) * norm_b);
    }
    {
        uint y = base + 1u;
        int idx = int(y) * FFT_N + x;
        tr1 = cmul(s_fft_r[y], unpackHalf2x16(fft_glare.otf_r[idx]) * norm_r);
        tg1 = cmul(s_fft_g[y], unpackHalf2x16(fft_glare.otf_g[idx]) * norm_g);
        tb1 = cmul(s_fft_b[y], unpackHalf2x16(fft_glare.otf_b[idx]) * norm_b);
    }
    {
        uint y = base + 2u;
        int idx = int(y) * FFT_N + x;
        tr2 = cmul(s_fft_r[y], unpackHalf2x16(fft_glare.otf_r[idx]) * norm_r);
        tg2 = cmul(s_fft_g[y], unpackHalf2x16(fft_glare.otf_g[idx]) * norm_g);
        tb2 = cmul(s_fft_b[y], unpackHalf2x16(fft_glare.otf_b[idx]) * norm_b);
    }
    {
        uint y = base + 3u;
        int idx = int(y) * FFT_N + x;
        tr3 = cmul(s_fft_r[y], unpackHalf2x16(fft_glare.otf_r[idx]) * norm_r);
        tg3 = cmul(s_fft_g[y], unpackHalf2x16(fft_glare.otf_g[idx]) * norm_g);
        tb3 = cmul(s_fft_b[y], unpackHalf2x16(fft_glare.otf_b[idx]) * norm_b);
    }

    // 3. Bit-reverse in LDS before Vertical Inverse FFT
    memoryBarrierShared();
    barrier();
    {
        uint br = bitrev9(base + 0u);
        s_fft_r[br] = tr0; s_fft_g[br] = tg0; s_fft_b[br] = tb0;
    }
    {
        uint br = bitrev9(base + 1u);
        s_fft_r[br] = tr1; s_fft_g[br] = tg1; s_fft_b[br] = tb1;
    }
    {
        uint br = bitrev9(base + 2u);
        s_fft_r[br] = tr2; s_fft_g[br] = tg2; s_fft_b[br] = tb2;
    }
    {
        uint br = bitrev9(base + 3u);
        s_fft_r[br] = tr3; s_fft_g[br] = tg3; s_fft_b[br] = tb3;
    }

    fft512_rgb_lds(tid, true);

    // 4. Write column back for final Horizontal Inverse FFT
    for (uint t = 0u; t < 4u; ++t) {
        uint y = base + t;
        int idx = int(y) * FFT_N + x;
        fft_glare.work_r[idx] = s_fft_r[y];
        fft_glare.work_g[idx] = s_fft_g[y];
        fft_glare.work_b[idx] = s_fft_b[y];
    }
}
