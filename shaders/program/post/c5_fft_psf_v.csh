/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass D / composite5_d)

  Vertical 512-pt Forward FFT of the Polychromatic PSF -> stores final cached
  FP16 Polychromatic OTF in otf_r/g/b, records exact DC energy normalization
  (1 / OTF(0,0)) per channel, and publishes cached_hash so c5_a..d skip cleanly
  on all subsequent frames until an aperture parameter changes.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

#include "/include/post_processing/camera_state.glsl"

#define FFT_GLARE_RW
#define FFT_USE_RGB_LDS
#include "/include/post_processing/fft_glare_common.glsl"

void main() {
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
    float curvature = clamp01(camera_state.aperture_curvature);
    float anamorphic = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    float diff_str = clamp(camera_state.eff_glare_diff, 0.0, 2.5);
    float spread = max(float(BLOOM_SPREAD), 0.15);
    float dust_str = clamp(camera_state.eff_pupil_dust, 0.0, 2.5);
    float phase_str = clamp(camera_state.eff_pupil_phase, 0.0, 2.5);
    float sa_profile = clamp(camera_state.eff_sa_profile, -1.0, 1.0);

    uint want_hash = fft_compute_param_hash(
        f_stop, blades, curvature, anamorphic, diff_str, spread, dust_str, phase_str, sa_profile
    );
    if (fft_glare.cached_hash == want_hash) {
        return;
    }

    uint tid = gl_LocalInvocationID.x;
    int x = int(gl_WorkGroupID.y);
    uint base = tid << 2u;

    for (uint t = 0u; t < 4u; ++t) {
        uint y = base + t;
        int idx = int(y) * FFT_N + x;
        uint br = bitrev9(y);
        s_fft_r[br] = fft_glare.work_r[idx];
        s_fft_g[br] = unpackHalf2x16(fft_glare.otf_g[idx]);
        s_fft_b[br] = fft_glare.work_b[idx];
    }

    fft512_rgb_lds(tid, false);

    // Column x == 0, y == 0 holds the EXACT total PSF energy sum per channel!
    // NOTE: Do NOT write cached_hash here! Other workgroups x=1..511 run in
    // parallel and would race on cached_hash and exit early. c5_fft_scene_h
    // publishes cached_hash safely after the full pipeline barrier!
    if (x == 0 && tid == 0u) {
        fft_glare.inv_psf_sum_r = rcp(max(s_fft_r[0].x, 1e-6));
        fft_glare.inv_psf_sum_g = rcp(max(s_fft_g[0].x, 1e-6));
        fft_glare.inv_psf_sum_b = rcp(max(s_fft_b[0].x, 1e-6));
    }

    for (uint t = 0u; t < 4u; ++t) {
        uint y = base + t;
        int idx = int(y) * FFT_N + x;
        fft_glare.otf_r[idx] = packHalf2x16(clamp(s_fft_r[y], vec2(-60000.0), vec2(60000.0)));
        fft_glare.otf_g[idx] = packHalf2x16(clamp(s_fft_g[y], vec2(-60000.0), vec2(60000.0)));
        fft_glare.otf_b[idx] = packHalf2x16(clamp(s_fft_b[y], vec2(-60000.0), vec2(60000.0)));
    }
}
