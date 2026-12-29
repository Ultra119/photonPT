/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Wave-Optics Glare (Pass E / composite5_e)

  Per-frame Pass 1 of 3: aspect-preserved padded HDR downsample of colortex5
  with soft exposure-normalized anti-firefly knee -> Horizontal 512-pt Forward
  FFT into fft_glare.work_r/g/b.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 512, 1);

uniform sampler2D colortex5; // TAA-resolved HDR scene color

#include "/include/utility/color.glsl"
#include "/include/post_processing/camera_state.glsl"

#define FFT_GLARE_RW
#define FFT_USE_RGB_LDS
#include "/include/post_processing/fft_glare_common.glsl"

vec3 soft_cap_tap(vec3 c, float max_luma) {
    c = (any(isnan(c)) || any(isinf(c))) ? vec3(0.0) : max0(c);
    float luma = dot(c, luminance_weights_rec2020);
    if (luma > max_luma) {
        float soft_luma = max_luma * (1.0 + 0.40 * log2(luma / max_luma));
        c *= soft_luma / luma;
    }
    return c;
}

vec3 sample_scene_prefilter(vec2 uv, vec2 duv, float exposure) {
    vec3 raw0 = max0(textureLod(colortex5, uv, 0.0).rgb);
    vec3 raw1 = max0(textureLod(colortex5, uv + vec2(-duv.x, -duv.y), 0.0).rgb);
    vec3 raw2 = max0(textureLod(colortex5, uv + vec2( duv.x, -duv.y), 0.0).rgb);
    vec3 raw3 = max0(textureLod(colortex5, uv + vec2(-duv.x,  duv.y), 0.0).rgb);
    vec3 raw4 = max0(textureLod(colortex5, uv + vec2( duv.x,  duv.y), 0.0).rgb);

    if (any(isnan(raw0)) || any(isinf(raw0))) raw0 = vec3(0.0);
    if (any(isnan(raw1)) || any(isinf(raw1))) raw1 = vec3(0.0);
    if (any(isnan(raw2)) || any(isinf(raw2))) raw2 = vec3(0.0);
    if (any(isnan(raw3)) || any(isinf(raw3))) raw3 = vec3(0.0);
    if (any(isnan(raw4)) || any(isinf(raw4))) raw4 = vec3(0.0);

    // Separate 1-pixel specular fireflies from coherent multi-pixel solar-class
    // discs: if at least 2 diagonal neighbors are also blazing bright (e.g. midday
    // Sun = 20,000-48,000 nits), preserve its true physical radiometric flux so
    // the lens scattering PSF naturally blooms the midday Sun into a blinding
    // photographic white core at terrain exposure (while sunset Sun ~1,500-3,000
    // and stopped-down manual exposure naturally reveal the crisp solar disc!).
    float l1 = dot(raw1, luminance_weights_rec2020);
    float l2 = dot(raw2, luminance_weights_rec2020);
    float l3 = dot(raw3, luminance_weights_rec2020);
    float l4 = dot(raw4, luminance_weights_rec2020);
    // 2nd brightest diagonal neighbor measures multi-pixel spatial coherence
    float hi_a = max(l1, l2);
    float lo_a = min(l1, l2);
    float hi_b = max(l3, l4);
    float lo_b = min(l3, l4);
    float nb_coh = max(min(hi_a, hi_b), max(lo_a, lo_b));

    float inv_exp = rcp(max(exposure, 0.05));
    float coh_w = smoothstep(35.0, 260.0, nb_coh * max(exposure, 0.05));
    float max_luma = mix(180.0, 5200.0, coh_w) * inv_exp;

    vec3 c0 = soft_cap_tap(raw0, max_luma);
    vec3 c1 = soft_cap_tap(raw1, max_luma);
    vec3 c2 = soft_cap_tap(raw2, max_luma);
    vec3 c3 = soft_cap_tap(raw3, max_luma);
    vec3 c4 = soft_cap_tap(raw4, max_luma);

    return 0.36 * c0 + 0.16 * (c1 + c2 + c3 + c4);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    int y = int(gl_WorkGroupID.y);
    uint base = tid << 2u;

    ivec2 full_res = textureSize(colortex5, 0);
    int act_w, act_h, px, py;
    fft_viewport_rect(full_res, act_w, act_h, px, py);

    if (y == 0 && tid == 0u) {
        // Safely publish cached_hash AFTER c5_d's pipeline barrier completes!
        float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);
        float blades = clamp(camera_state.aperture_blades, 5.0, 9.0);
        float curvature = clamp01(camera_state.aperture_curvature);
        float anamorphic = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
        float diff_str = clamp(camera_state.eff_glare_diff, 0.0, 2.5);
        float spread = max(float(BLOOM_SPREAD), 0.15);
        float dust_str = clamp(camera_state.eff_pupil_dust, 0.0, 2.5);
        float phase_str = clamp(camera_state.eff_pupil_phase, 0.0, 2.5);
        float sa_profile = clamp(camera_state.eff_sa_profile, -1.0, 1.0);
        fft_glare.cached_hash = fft_compute_param_hash(
            f_stop, blades, curvature, anamorphic, diff_str, spread, dust_str, phase_str, sa_profile
        );
        fft_glare.active_w = uint(act_w);
        fft_glare.active_h = uint(act_h);
        fft_glare.pad_x = uint(px);
        fft_glare.pad_y = uint(py);
    }

    float exposure = camera_get_exposure();
    vec2 inv_act = vec2(rcp(float(act_w)), rcp(float(act_h)));
    vec2 duv = 0.35 * inv_act;

    int gy = y - py;
    bool row_in_bounds = (gy >= 0 && gy < act_h);

    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        int gx = int(x) - px;
        vec3 rgb = vec3(0.0);
        if (row_in_bounds && gx >= 0 && gx < act_w) {
            vec2 uv = (vec2(float(gx), float(gy)) + 0.5) * inv_act;
            rgb = sample_scene_prefilter(uv, duv, exposure);
        }
        uint br = bitrev9(x);
        s_fft_r[br] = vec2(rgb.r, 0.0);
        s_fft_g[br] = vec2(rgb.g, 0.0);
        s_fft_b[br] = vec2(rgb.b, 0.0);
    }

    fft512_rgb_lds(tid, false);

    int row_off = y * FFT_N;
    for (uint t = 0u; t < 4u; ++t) {
        uint x = base + t;
        int idx = row_off + int(x);
        fft_glare.work_r[idx] = s_fft_r[x];
        fft_glare.work_g[idx] = s_fft_g[x];
        fft_glare.work_b[idx] = s_fft_b[x];
    }
}
