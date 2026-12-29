/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass A / composite5_a)

  Synthesizes the real N-bladed curved polygonal camera iris aperture pupil
  A(u, v) (with f-stop scaling and anamorphic squeeze) and runs the Horizontal
  512-pt Forward FFT into fft_glare.work_r.
  Exits immediately (0.002 ms) when aperture parameters have not changed.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

#include "/include/post_processing/camera_state.glsl"

#define FFT_GLARE_RW
#define FFT_USE_MONO_LDS
#include "/include/post_processing/fft_glare_common.glsl"

float eval_aperture_pupil(
    int ix,
    int iy,
    float f_stop,
    float blades,
    float curvature,
    float anamorphic
) {
    float x = (float(ix) - 256.0) * (1.0 / 256.0);
    float y = (float(iy) - 256.0) * (1.0 / 256.0);

    // High-resolution pupil fill [0.50 .. 0.34] keeps the central Airy core
    // razor-tight (~1.5 FFT texels, no fake round halo plateau) while resolving
    // crisp straight polygonal iris edges for long rainbow Fraunhofer starbursts.
    float f_t = clamp01((f_stop - 1.4) / (11.0 - 1.4));
    float r_pupil = mix(0.50, 0.34, f_t);

    // Wide open (f/1.4): softer blades; stopped down (>= f/2.4): crisp polygon
    float blade_engage = clamp01((f_stop - 1.35) / 1.45);
    float eff_curv = mix(0.65, curvature, 0.35 + 0.65 * blade_engage);

    // Rotate iris slightly (~11 deg) so starbursts look naturally framed on horizon
    const float c_rot = 0.981627;
    const float s_rot = 0.190809;
    float xr = x * c_rot - y * s_rot;
    float yr = x * s_rot + y * c_rot;

    // Anamorphic front element squeezes the entrance pupil horizontally
    vec2 p = vec2(xr * anamorphic, yr) / r_pupil;
    float r = length(p);
    float ang = atan(p.y, p.x);

    float sector = tau / max(blades, 5.0);
    float local_ang = mod(ang + 0.5 * sector, sector) - 0.5 * sector;
    float r_poly = cos(0.5 * sector) / max(cos(local_ang), 1e-4);
    float r_bound = mix(r_poly, 1.0, eff_curv);

    // Crisp ~0.65-texel edge produces high-contrast Fraunhofer diffraction spikes
    float edge_w = 0.65 / (256.0 * r_pupil);
    float mask = clamp01((r_bound - r) / edge_w + 0.5);

    // Subtle concentric micro-ripple gives organic ciliary fine streaks
    float ripple = 1.0 + 0.025 * cos(r * 22.0 + 2.0 * cos(ang * 5.0));
    return mask * ripple;
}

void main() {
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
    float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
    float curvature = clamp01(camera_state.aperture_curvature);
    float anamorphic = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    float diff_str = clamp(camera_state.eff_glare_diff, 0.0, 2.5);
    float spread = max(float(BLOOM_SPREAD), 0.15);

    uint want_hash = fft_compute_param_hash(
        f_stop, blades, curvature, anamorphic, diff_str, spread
    );
    if (fft_glare.cached_hash == want_hash) {
        return;
    }

    uint tid = gl_LocalInvocationID.x;
    int y = int(gl_WorkGroupID.y);
    uint base = tid << 2u;

    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        float a = eval_aperture_pupil(int(x), y, f_stop, blades, curvature, anamorphic);
        s_fft_m[bitrev9(x)] = vec2(a, 0.0);
    }

    fft512_mono_lds(tid, false);

    int row_off = y * FFT_N;
    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        fft_glare.work_r[row_off + int(x)] = s_fft_m[x];
    }
}
