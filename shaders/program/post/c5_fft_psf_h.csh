/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass C / composite5_c)

  Builds the continuous 9-wavelength CIE Polychromatic Fraunhofer Diffraction
  PSF (440..658 nm, true rainbow fringes on every spike & Airy ring) blended
  with physical CIE intra-lens optical veiling glare and wrap-free circular
  windowing, then runs the Horizontal 512-pt Forward FFT into work_r/g/b.
  Exits immediately when aperture parameters have not changed.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

#include "/include/post_processing/camera_state.glsl"

#define FFT_GLARE_RW
#define FFT_USE_RGB_LDS
#include "/include/post_processing/fft_glare_common.glsl"

// Bilinear sample of the wrapped monochrome Fraunhofer PSF stored in work_g.x
float sample_psf_mono_bilinear(vec2 d) {
    vec2 p = mod(d, float(FFT_N));
    ivec2 p0 = ivec2(floor(p));
    vec2 f = p - vec2(p0);
    ivec2 p1 = (p0 + 1) & (FFT_N - 1);

    float v00 = fft_glare.work_g[p0.y * FFT_N + p0.x].x;
    float v10 = fft_glare.work_g[p0.y * FFT_N + p1.x].x;
    float v01 = fft_glare.work_g[p1.y * FFT_N + p0.x].x;
    float v11 = fft_glare.work_g[p1.y * FFT_N + p1.x].x;

    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

// Flux-conserving wavelength sample (scales coordinates by 1/lambda_rel and
// intensity by 1/lambda_rel^2).
void accum_wavelength(vec2 d, float sc, vec3 cie_w, inout vec3 acc) {
    float inv_sc = 1.0 / sc;
    float v = sample_psf_mono_bilinear(d * inv_sc) * (inv_sc * inv_sc);
    acc += v * cie_w;
}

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
    int y = int(gl_WorkGroupID.y);
    uint base = tid << 2u;

    float f_t = clamp01((f_stop - 1.4) / (11.0 - 1.4));
    float r_pupil = mix(0.50, 0.34, f_t);

    // Analytical Parseval energy match between diffraction PSF and CIE optical veil.
    // Tight r0 = 1.6 avoids a flat circular plateau around point sources; gentle
    // wide r1 = 22.0 provides subtle intra-lens atmospheric veiling glare.
    float diff_sum_est = (pi * r_pupil * r_pupil * float(FFT_N)) / (4.0 * anamorphic);
    float r0 = 2.2 * spread;
    float r1 = 24.0 * spread;
    float veil_sum_est = (pi * r0 * r0 / 0.65) + (0.002 * pi * r1 * r1 / 0.25);
    float veil_scale = (diff_sum_est / max(veil_sum_est, 1e-4)) * 0.14;

    // Diffraction spike prominence grows naturally as the iris stops down
    float diff_w = clamp(diff_str * (0.85 + 1.35 * f_t), 0.0, 4.5);
    // Outer-wing Fraunhofer spike contrast envelope: attenuates the redundant
    // [0,0] delta pixel (already present in sharp scene_color) and lifts the
    // real Fraunhofer diffraction rays so lamps, torches, moon, and sun cast
    // crisp rainbow starbursts without washing out ordinary lit surfaces.
    float wing_boost = mix(14.0, 26.0, f_t) * clamp(diff_str, 0.0, 2.0);

    float dy = (y < FFT_HALF_N) ? float(y) : float(y - FFT_N);

    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        float dx = (int(x) < FFT_HALF_N) ? float(x) : float(int(x) - FFT_N);
        vec2 d = vec2(dx, dy);
        float rr = length(d);

        // Unrolled 9-wavelength CIE Rec.2020 spectral integration (440..658 nm,
        // exact (1, 1, 1) white-balanced channel sum, zero const arrays!)
        vec3 psf_diff = vec3(0.0);
        if (diff_w > 1e-4) {
            accum_wavelength(d, 0.8073, vec3(0.03422, 0.01642, 0.33287), psf_diff);
            accum_wavelength(d, 0.8587, vec3(0.02242, 0.05861, 0.36673), psf_diff);
            accum_wavelength(d, 0.9083, vec3(0.01355, 0.13628, 0.21183), psf_diff);
            accum_wavelength(d, 0.9541, vec3(0.03515, 0.21277, 0.07262), psf_diff);
            accum_wavelength(d, 1.0000, vec3(0.08580, 0.24054, 0.01450), psf_diff);
            accum_wavelength(d, 1.0495, vec3(0.16635, 0.19109, 0.00139), psf_diff);
            accum_wavelength(d, 1.1009, vec3(0.23663, 0.10113, 0.00006), psf_diff);
            accum_wavelength(d, 1.1523, vec3(0.23953, 0.03570, 0.00000), psf_diff);
            accum_wavelength(d, 1.2073, vec3(0.16635, 0.00746, 0.00000), psf_diff);
        }

        float core_tame = 0.15 + 0.85 * smoothstep(0.5, 3.0, rr);
        float wing_env = core_tame * (1.0 + max0(wing_boost - 1.0)
            * smoothstep(1.5, 8.5, rr) * pow(1.0 + sqr(rr / 18.0), 0.25));

        // Tight physical optical veil (no flat-top circular halo!)
        float u0 = rr / r0;
        float u1 = rr / r1;
        float veil = pow(1.0 + u0 * u0, -1.65) + 0.002 * pow(1.0 + u1 * u1, -1.25);

        // Smooth circular roll-off at r in [140..232] eliminates periodic wrap-around
        float win = 1.0 - smoothstep(140.0, 232.0, rr);
        vec3 psf_rgb = (psf_diff * (diff_w * wing_env) + vec3(veil * veil_scale)) * win;

        uint br = bitrev9(x);
        s_fft_r[br] = vec2(psf_rgb.r, 0.0);
        s_fft_g[br] = vec2(psf_rgb.g, 0.0);
        s_fft_b[br] = vec2(psf_rgb.b, 0.0);
    }

    fft512_rgb_lds(tid, false);

    // Note: work_g was read by all workgroups before c5_d, wait -- c5_c writes
    // work_r/work_b and CANNOT overwrite work_g while other c5_c workgroups still
    // read work_g! Store G spectrum in otf_g temporarily (FP32? No, pack FP16 or
    // wait: work_b is unused during c5_a/b, work_r is unused after c5_b!).
    // Wait: we need ALL THREE (R, G, B) in FP32 for c5_d!
    // Solution: pack directly into otf_r/g/b in c5_d, and during c5_c write:
    //   work_r = R spectrum (FP32)
    //   work_b = B spectrum (FP32)
    //   otf_g  = G spectrum packed FP16 (max ~40, well within FP16!)
    int row_off = y * FFT_N;
    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        int idx = row_off + int(x);
        fft_glare.work_r[idx] = s_fft_r[x];
        fft_glare.otf_g[idx]  = packHalf2x16(clamp(s_fft_g[x], vec2(-60000.0), vec2(60000.0)));
        fft_glare.work_b[idx] = s_fft_b[x];
    }
}
