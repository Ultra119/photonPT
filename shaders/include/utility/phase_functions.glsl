#if !defined INCLUDE_UTILITY_PHASE_FUNCTIONS
#define INCLUDE_UTILITY_PHASE_FUNCTIONS

#include "fast_math.glsl"

const float isotropic_phase = 0.25 / pi;

vec3 rayleigh_phase(float nu) {
    const vec3 depolarization = vec3(2.786, 2.842, 2.899) * 1e-2;
    const vec3 gamma = depolarization / (2.0 - depolarization);
    const vec3 k = 3.0 / (16.0 * pi * (1.0 + 2.0 * gamma));

    vec3 phase = (1.0 + 3.0 * gamma) + (1.0 - gamma) * sqr(nu);

    return k * phase;
}

float henyey_greenstein_phase(float nu, float g) {
    float gg = g * g;

    return (isotropic_phase - isotropic_phase * gg)
        / pow1d5(1.0 + gg - 2.0 * g * nu);
}

float cornette_shanks_phase(float nu, float g) {
    float gg = g * g;

    float p1 = 1.5 * (1.0 - gg) / (2.0 + gg);
    float p2 = (1.0 + nu * nu) / pow1d5((1.0 + gg - 2.0 * g * nu));

    return p1 * p2 * isotropic_phase;
}

// Far closer to an actual aerosol phase function than Henyey-Greenstein or
// Cornette-Shanks
float klein_nishina_phase(float nu, float e) {
    return e / (tau * (e - e * nu + 1.0) * log(2.0 * e + 1.0));
}

float klein_nishina_phase_area(float nu, float e, float radius) {
    float radius_eff = max(radius, eps); // Prevent divide by 0
    float cosr = cos(radius_eff);
    float sinr = sin(radius_eff);
    // shifted cosine with clamp to avoid dark hole
    float mu = nu * cosr + sqrt(max(0.0, 1.0 - nu * nu)) * sinr;
    if (nu > cosr) {
        mu = 1.0; // keep center bright
    }
    return e / (tau * (e - e * mu + 1.0) * log(2.0 * e + 1.0));
}

float nvidia_phase(float nu, float g, float a) {
    float gg = g * g;
    return ((1 - gg) * (1 + a * nu * nu))
        / (pi * pow1d5(1 + gg - (2 * g * nu)) * 4.0
           * (1 + (a * (1 + 2 * gg)) / 3.0));
}

float nvidia_phase_area(float nu, float g, float a, float radius) {
    float radius_eff = max(radius, eps); // Prevent divide by 0
    float cosr = cos(radius_eff);
    float sinr = sin(radius_eff);
    float mu = nu * cosr + sqrt(max(0.0, 1.0 - nu * nu)) * sinr;
    if (nu > cosr) {
        mu = 1.0; // keep center bright
    }
    float gg = g * g;
    return ((1 - gg) * (1 + a * mu * mu))
        / (pi * pow1d5(1 + gg - (2 * g * mu)) * 4.0
           * (1 + (a * (1 + 2 * gg)) / 3.0));
}

// A phase function specifically designed for leaves. k_d is the diffuse
// reflection, and smaller values returns a brighter phase value. Thanks to
// Jessie for sharing this in the #snippets channel of the shader_l_a_b_s
// discord server
float bilambertian_plate_phase(float nu, float k_d) {
    float phase = 2.0
        * (-pi * nu * k_d + sqrt(clamp01(1.0 - sqr(nu))) + nu * fast_acos(-nu));
    return phase * rcp(3.0 * pi * pi);
}

// Jendersie & d'Eon (NVIDIA, SIGGRAPH 2023): analytical HG + Draine fit to
// Lorenz-Mie water droplet scattering (eq. 4-7, valid for d in [5, 50] um).
// Returns vec4(g_hg, g_draine, alpha, w_draine).
vec4 mie_hg_draine_params(float droplet_diameter_um) {
    float d = clamp(droplet_diameter_um, 5.0, 50.0);
    float g_hg = exp(-0.0990567 / (d - 1.67154));
    float g_d = exp(-2.20679 / (d + 3.91029)) - 0.428934;
    float alpha = exp(3.62489 - 8.29288 / (d + 5.52825));
    float w_d = exp(-0.599085 / (d - 0.641583)) - 0.665888;
    return vec4(g_hg, g_d, alpha, w_d);
}

// Cancellation-free (1 + g^2 - 2*g*u)^1.5 = ((1 - g)^2 + 2*g*(1 - u))^1.5.
float phase_denom_1d5(float g, float one_minus_u) {
    float om = 1.0 - g;
    float q = max(om * om + 2.0 * g * one_minus_u, 1e-8);
    return q * sqrt(q);
}

float henyey_greenstein_phase_safe(float nu, float g) {
    float omu = max0(1.0 - nu);
    return (isotropic_phase * (1.0 - g * g)) / phase_denom_1d5(g, omu);
}

float draine_phase_safe(float nu, float g, float alpha) {
    float gg = g * g;
    float omu = max0(1.0 - nu);
    float norm = 1.0 + alpha * (1.0 + 2.0 * gg) * rcp(3.0);
    return isotropic_phase * (1.0 - gg) * (1.0 + alpha * nu * nu)
        / (norm * phase_denom_1d5(g, omu));
}

// Normalized HG + Draine blend (sr^-1). Peak clamp emulates solar-disc angular
// convolution and prevents sub-pixel temporal aliasing / FP16 overflow.
float mie_hg_draine_phase(float nu, vec4 params, float peak_clamp) {
    float p_hg = henyey_greenstein_phase_safe(nu, params.x);
    float p_d = draine_phase_safe(nu, params.y, params.z);
    return min(mix(p_hg, p_d, params.w), peak_clamp);
}

#endif // INCLUDE_UTILITY_PHASE_FUNCTIONS
