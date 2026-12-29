/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass B / composite5_b)

  Vertical 512-pt Forward FFT of the aperture pupil -> squared modulus
  |F{A}|^2 / N^3 (monochrome Fraunhofer diffraction PSF), stored in
  fft_glare.work_g[y * 512 + x].x with origin (0, 0) at index 0.
  Exits immediately when aperture parameters have not changed.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

#include "/include/post_processing/camera_state.glsl"

#define FFT_GLARE_RW
#define FFT_USE_MONO_LDS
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
        s_fft_m[bitrev9(y)] = fft_glare.work_r[int(y) * FFT_N + x];
    }

    fft512_mono_lds(tid, false);

    // Unitary Parseval pre-scale (1 / N^3) keeps total PSF sum ~ 10..40 (optimal FP16 range)
    const float inv_n3 = 1.0 / (512.0 * 512.0 * 512.0);
    for (uint t = 0u; t < 4u; ++t) {
        uint y = base + t;
        vec2 c = s_fft_m[y];
        float psf_mono = dot(c, c) * inv_n3;
        fft_glare.work_g[int(y) * FFT_N + x] = vec2(psf_mono, 0.0);
    }
}
