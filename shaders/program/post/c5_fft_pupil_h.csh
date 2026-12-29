/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass A / composite5_a)

  Synthesizes the complex entrance pupil function P(u, v) = T(u, v) * exp(i * W):
    - Real N-bladed curved polygonal iris diaphragm with f-stop scaling &
      anamorphic horizontal squeeze
    - Amplitude micro-defects T(u, v): micro-dust from lens_dirt_tex, fine
      lens-cleaning micro-scratches, and radial ciliary filaments -> diffracts
      directly into physical rainbow ciliary corona needles!
    - Wavefront phase W(u, v): Zernike polynomials (primary Spherical Aberration
      coupled to lens SA profile, Astigmatism, Trefoil mount stress, and optical
      polish micro-ripple)
    - Runs Horizontal 512-pt Forward FFT into fft_glare.work_r
    - Exits immediately (0.002 ms) when aperture/pupil parameters are unchanged!

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

uniform sampler2D lens_dirt_tex;

#include "/include/post_processing/camera_state.glsl"

#define FFT_GLARE_RW
#define FFT_USE_MONO_LDS
#include "/include/post_processing/fft_glare_common.glsl"

vec2 eval_complex_aperture_pupil(
    int ix,
    int iy,
    float f_stop,
    float blades,
    float curvature,
    float anamorphic,
    float dust_str,
    float phase_str,
    float sa_profile
) {
    float x = (float(ix) - 256.0) * (1.0 / 256.0);
    float y = (float(iy) - 256.0) * (1.0 / 256.0);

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
    if (mask <= 1e-5) {
        return vec2(0.0);
    }

    // Subtle concentric micro-ripple for organic fine streaks
    float ripple = 1.0 + 0.025 * cos(r * 22.0 + 2.0 * cos(ang * 5.0));

    // Amplitude micro-defects (micro-dust + fine cleaning scratches + ciliary fibers)
    float amp_dust = 1.0;
    float dust_phase = 0.0;
    if (dust_str > 1e-4) {
        vec2 dirt_uv = clamp(p * 0.44 + 0.5, vec2(0.0), vec2(1.0));
        float dirt_v = dot(textureLod(lens_dirt_tex, dirt_uv, 0.0).rgb, vec3(0.3333));
        dust_phase = dirt_v;

        // 4 ultra-fine lens cleaning micro-scratches -> crisp perpendicular diffraction streaks
        float d0 = abs(p.x * 0.92 + p.y * 0.39 - 0.18);
        float d1 = abs(p.x * -0.45 + p.y * 0.89 + 0.27);
        float d2 = abs(p.x * 0.71 - p.y * 0.70 - 0.41);
        float d3 = abs(p.x * 0.22 + p.y * 0.97 + 0.09);
        const float sw = 0.011;
        float scratch = exp(-sqr(d0 / sw)) * 0.45
                      + exp(-sqr(d1 / sw)) * 0.38
                      + exp(-sqr(d2 / sw)) * 0.32
                      + exp(-sqr(d3 / sw)) * 0.28;

        // Fine azimuthal ciliary micro-fibers -> natural rainbow eyelashes
        float ciliary = 0.5 + 0.5 * sin(ang * 37.0 + r * 14.0) * cos(ang * 61.0 - r * 9.0);
        float atten = dust_str * (0.24 * clamp01(dirt_v) + 0.26 * scratch + 0.06 * ciliary);
        amp_dust = clamp(1.0 - atten, 0.28, 1.0);
    }

    // Zernike wavefront phase aberrations W(u, v) on unit pupil disc
    float phi = 0.0;
    if (phase_str > 1e-4) {
        float rc = min(r, 1.0);
        float r2 = rc * rc;
        float r4 = r2 * r2;
        float sa_eff = (abs(sa_profile) > 0.05) ? sa_profile : 0.30;
        // Z_4^0 Primary Spherical Aberration
        float z40 = (6.0 * r4 - 6.0 * r2 + 1.0) * 0.42 * sa_eff;
        // Z_2^2 Primary Astigmatism
        float z22 = r2 * cos(2.0 * ang - 0.4) * 0.26;
        // Z_3^3 Trefoil (3-point lens mount stress)
        float z33 = (r2 * rc) * cos(3.0 * ang + 0.7) * 0.18;
        // Subtle optical glass polish micro-ripple + dust refractive phase
        float polish = 0.12 * sin(rc * 19.0 + 3.0 * cos(ang * 7.0)) + 0.20 * dust_phase;
        phi = clamp(phase_str * (z40 + z22 + z33 + polish), -2.2, 2.2);
    }

    float amp = mask * ripple * amp_dust;
    return vec2(amp * cos(phi), amp * sin(phi));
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

    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        vec2 p_complex = eval_complex_aperture_pupil(
            int(x), y, f_stop, blades, curvature, anamorphic, dust_str, phase_str, sa_profile
        );
        s_fft_m[bitrev9(x)] = p_complex;
    }

    fft512_mono_lds(tid, false);

    int row_off = y * FFT_N;
    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        fft_glare.work_r[row_off + int(x)] = s_fft_m[x];
    }
}
