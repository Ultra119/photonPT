#if !defined INCLUDE_POST_PROCESSING_FFT_GLARE_COMMON
#define INCLUDE_POST_PROCESSING_FFT_GLARE_COMMON

// 512x512 polychromatic 2D FFT glare in bufferObject.10 (64 B header, 3 MiB FP16 OTF, 6 MiB FP32 work).
// OTF is rebuilt only when aperture parameters change; convolution runs in c5_e -> c5_f -> c5_g.

const int FFT_N = 512;
const int FFT_LOG2_N = 9;
const int FFT_HALF_N = 256;
const int FFT_PIXELS = 512 * 512;

#ifdef FFT_GLARE_RW
layout(std430, binding = 10) buffer FftGlareBuffer {
#else
layout(std430, binding = 10) readonly buffer FftGlareBuffer {
#endif
    // 64-byte header (16 x 4B)
    uint cached_hash;
    uint active_w;
    uint active_h;
    uint pad_x;

    uint pad_y;
    uint pad_u0;
    uint pad_u1;
    uint pad_u2;

    float inv_psf_sum_r;
    float inv_psf_sum_g;
    float inv_psf_sum_b;
    float pad_f0;

    uint reserved[4];

    // Cached Polychromatic OTF (|OTF| ~ 0..40, packed FP16 complex per channel)
    uint otf_r[FFT_PIXELS];
    uint otf_g[FFT_PIXELS];
    uint otf_b[FFT_PIXELS];

    // Full FP32 complex ping-pong workspace (512x512 x RGB)
    vec2 work_r[FFT_PIXELS];
    vec2 work_g[FFT_PIXELS];
    vec2 work_b[FFT_PIXELS];
} fft_glare;

// Hash of OTF parameters (f-stop quantized to 0.05 stops).
uint fft_compute_param_hash(
    float f_stop,
    float blades,
    float curvature,
    float anamorphic,
    float diff_strength,
    float spread,
    float pupil_dust,
    float pupil_phase,
    float sa_profile
) {
    uint h = 2166136261u;
    h = (h ^ uint(round(clamp(f_stop, 1.0, 22.0) * 20.0))) * 16777619u;
    h = (h ^ uint(round(clamp(blades, 5.0, 9.0)))) * 16777619u;
    h = (h ^ uint(round(clamp(curvature, 0.0, 1.0) * 100.0))) * 16777619u;
    h = (h ^ uint(round(clamp(anamorphic, 1.0, 2.0) * 100.0))) * 16777619u;
    h = (h ^ uint(round(clamp(diff_strength, 0.0, 2.5) * 100.0))) * 16777619u;
    h = (h ^ uint(round(clamp(spread, 0.0, 2.0) * 100.0))) * 16777619u;
    h = (h ^ uint(round(clamp(pupil_dust, 0.0, 2.5) * 50.0))) * 16777619u;
    h = (h ^ uint(round(clamp(pupil_phase, 0.0, 2.5) * 50.0))) * 16777619u;
    h = (h ^ uint(round((clamp(sa_profile, -1.0, 1.0) + 1.0) * 50.0))) * 16777619u;
    // Non-zero hash ensures initial build on zero-initialized SSBO.
    return (h == 0u) ? 1u : h;
}

// Aspect-preserved viewport rectangle inside 512x512 with >= 64 px padding per side.
void fft_viewport_rect(
    ivec2 full_res,
    out int out_w,
    out int out_h,
    out int out_px,
    out int out_py
) {
    float aspect = float(max(full_res.x, 1)) / float(max(full_res.y, 1));
    if (aspect >= 1.0) {
        out_w = min(384, max(full_res.x, 16));
        out_h = clamp(int(round(float(out_w) / aspect)), 64, min(384, max(full_res.y, 64)));
    } else {
        out_h = min(384, max(full_res.y, 16));
        out_w = clamp(int(round(float(out_h) * aspect)), 64, min(384, max(full_res.x, 64)));
    }
    out_px = (FFT_N - out_w) >> 1;
    out_py = (FFT_N - out_h) >> 1;
}

vec2 cmul(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

uint bitrev9(uint x) {
    return bitfieldReverse(x) >> (32u - uint(FFT_LOG2_N));
}

// In-place 512-pt radix-2 FFT in shared memory (1-channel, 4 KB LDS).
#ifdef FFT_USE_MONO_LDS
shared vec2 s_fft_m[FFT_N];

void fft512_mono_lds(uint tid, bool inverse) {
    float sign = inverse ? 1.0 : -1.0;
    for (int s = 0; s < FFT_LOG2_N; ++s) {
        memoryBarrierShared();
        barrier();
        uint half_len = 1u << uint(s);
        uint step_len = half_len << 1u;
        float angle_base = sign * (tau / float(step_len));

        for (uint b = 0u; b < 2u; ++b) {
            uint k = (tid << 1u) + b;
            uint grp = k >> uint(s);
            uint j = k & (half_len - 1u);
            uint i0 = grp * step_len + j;
            uint i1 = i0 + half_len;

            float ang = angle_base * float(j);
            vec2 w = vec2(cos(ang), sin(ang));
            vec2 u = s_fft_m[i0];
            vec2 v = cmul(s_fft_m[i1], w);
            s_fft_m[i0] = u + v;
            s_fft_m[i1] = u - v;
        }
    }
    memoryBarrierShared();
    barrier();
    if (inverse) {
        float inv_n = 1.0 / float(FFT_N);
        uint base = tid << 2u;
        s_fft_m[base + 0u] *= inv_n;
        s_fft_m[base + 1u] *= inv_n;
        s_fft_m[base + 2u] *= inv_n;
        s_fft_m[base + 3u] *= inv_n;
        memoryBarrierShared();
        barrier();
    }
}
#endif

// In-place 512-pt radix-2 RGB FFT (12 KB LDS, shared twiddle factors).
#ifdef FFT_USE_RGB_LDS
shared vec2 s_fft_r[FFT_N];
shared vec2 s_fft_g[FFT_N];
shared vec2 s_fft_b[FFT_N];

void fft512_rgb_lds(uint tid, bool inverse) {
    float sign = inverse ? 1.0 : -1.0;
    for (int s = 0; s < FFT_LOG2_N; ++s) {
        memoryBarrierShared();
        barrier();
        uint half_len = 1u << uint(s);
        uint step_len = half_len << 1u;
        float angle_base = sign * (tau / float(step_len));

        for (uint b = 0u; b < 2u; ++b) {
            uint k = (tid << 1u) + b;
            uint grp = k >> uint(s);
            uint j = k & (half_len - 1u);
            uint i0 = grp * step_len + j;
            uint i1 = i0 + half_len;

            float ang = angle_base * float(j);
            vec2 w = vec2(cos(ang), sin(ang));

            vec2 ur = s_fft_r[i0];
            vec2 vr = cmul(s_fft_r[i1], w);
            s_fft_r[i0] = ur + vr;
            s_fft_r[i1] = ur - vr;

            vec2 ug = s_fft_g[i0];
            vec2 vg = cmul(s_fft_g[i1], w);
            s_fft_g[i0] = ug + vg;
            s_fft_g[i1] = ug - vg;

            vec2 ub = s_fft_b[i0];
            vec2 vb = cmul(s_fft_b[i1], w);
            s_fft_b[i0] = ub + vb;
            s_fft_b[i1] = ub - vb;
        }
    }
    memoryBarrierShared();
    barrier();
    if (inverse) {
        float inv_n = 1.0 / float(FFT_N);
        uint base = tid << 2u;
        for (uint t = 0u; t < 4u; ++t) {
            uint idx = base + t;
            s_fft_r[idx] *= inv_n;
            s_fft_g[idx] *= inv_n;
            s_fft_b[idx] *= inv_n;
        }
        memoryBarrierShared();
        barrier();
    }
}
#endif

#endif // INCLUDE_POST_PROCESSING_FFT_GLARE_COMMON
