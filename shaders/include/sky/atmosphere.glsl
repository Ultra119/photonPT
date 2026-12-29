#if !defined INCLUDE_SKY_ATMOSPHERE
#define INCLUDE_SKY_ATMOSPHERE

#include "/include/post_processing/aces/matrices.glsl"
#include "/include/sky/rayleigh.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/geometry.glsl"
#include "/include/utility/phase_functions.glsl"

// These have to be macros so that they can be used by constant expressions
#define cone_angle_to_solid_angle(theta) (tau * (1.0 - cos(theta)))
#define solid_angle_to_cone_angle(theta) acos(1.0 - (theta) / tau)

const vec3 sunlight_color = vec3(
    1.051,
    0.985,
    0.940
); // Color of sunlight in space, obtained from AM0 solar irradiance spectrum
   // from https://www.nrel.gov/grid/solar-resource/spectra-astm-e490.html using
   // the CIE (2006) 2-deg LMS cone fundamentals

const float sun_angular_radius = SUN_ANGULAR_RADIUS * degree;
const float moon_angular_radius = MOON_ANGULAR_RADIUS * degree;

const ivec2 transmittance_res = ivec2(/* mu */ 256, /* r */ 64);
const ivec3 scattering_res = ivec3(/* nu */ 16, /* mu */ 64, /* mu_s */ 32);

const float min_mu_s = -0.35;

// Atmosphere boundaries

const float planet_radius = 6371e3; // m

const float atmosphere_inner_radius = planet_radius - 1e3; // m
const float atmosphere_outer_radius = planet_radius + 110e3; // m

const float planet_radius_sq = planet_radius * planet_radius;
const float atmosphere_thickness
    = atmosphere_outer_radius - atmosphere_inner_radius;
const float atmosphere_inner_radius_sq
    = atmosphere_inner_radius * atmosphere_inner_radius;
const float atmosphere_outer_radius_sq
    = atmosphere_outer_radius * atmosphere_outer_radius;

// Atmosphere coefficients

const float air_mie_albedo = 0.9;
const float air_mie_energy_parameter
    = 3000.0; // Energy parameter for the Klein-Nishina phase function
const float air_mie_g
    = 0.77; // Anisotropy parameter for Henyey-Greenstein phase function

const vec2 air_scale_heights = vec2(8.4e3, 1.25e3); // m

// Coefficients for Rec. 709 primaries transformed to Rec. 2020
const vec3 air_mie_coefficient
    = vec3(1.666442358e-06, 1.812685127e-06, 1.958927896e-06)
    * rec709_to_rec2020;
const vec3 air_ozone_coefficient
    = vec3(8.304280072e-07, 1.314911970e-06, 5.440679729e-08)
    * rec709_to_rec2020;

const mat2x3 air_scattering_coefficients
    = mat2x3(air_rayleigh_coefficient, air_mie_albedo* air_mie_coefficient);
const mat3x3 air_extinction_coefficients = mat3x3(
    air_rayleigh_coefficient,
    air_mie_coefficient,
    air_ozone_coefficient
);

uniform float atmosphere_saturation_boost_amount;

float atmosphere_mie_phase(float nu, bool use_klein_nishina_phase) {
    return use_klein_nishina_phase
        ? klein_nishina_phase_area(
              nu,
              air_mie_energy_parameter,
              moon_angular_radius
          )
        : henyey_greenstein_phase(nu, air_mie_g);
}

vec3 atmosphere_mie_phase_sun(float nu) {
    float r = nvidia_phase_area(nu, 0.85, 1.0, sun_angular_radius);
    float g = nvidia_phase_area(nu, 0.86, 1.0, sun_angular_radius);
    float b = nvidia_phase_area(nu, 0.87, 1.0, sun_angular_radius);
    vec3 nvidiaRGB = vec3(r, g, b);
    return nvidiaRGB * 0.2; // artistic scale
}

vec3 atmosphere_mie_phase_moon(float nu) {
    // Match atmospheric aerosol scattering scale to sun Mie (0.20) with a
    // slightly softer forward lobe and true lunar disc radius so night
    // exposure yields a natural atmospheric aureole instead of fake bloom.
    const float moon_mie_scale = 0.22;

    float t = float(moonPhase) / 4.0;
    t = t > 1.0 ? 2.0 - t : t;
    t = sqr(1.0 - t) * 0.04 + 0.96; // small phase difference

    float r = nvidia_phase_area(nu, 0.815 * t, 1.0, moon_angular_radius);
    float g = nvidia_phase_area(nu, 0.825 * t, 1.0, moon_angular_radius);
    float b = nvidia_phase_area(nu, 0.835 * t, 1.0, moon_angular_radius);
    return vec3(r, g, b) * moon_mie_scale;
}

// Post-processing applied to the atmosphere color (no-op at physical defaults)
vec3 atmosphere_post_processing(vec3 atmosphere) {
    float sat = (1.0 + ATMOSPHERE_SATURATION_BOOST_INTENSITY * atmosphere_saturation_boost_amount)
        * (1.0 - rainStrength * ATMOSPHERE_RAIN_DESATURATION_INTENSITY);
    if (abs(sat - 1.0) > 1e-4) {
        atmosphere = mix(
            vec3(dot(atmosphere, luminance_weights_rec2020)),
            atmosphere,
            sat
        );
    }

    return max0(atmosphere);
}

/*
 * Mapping functions from Eric Bruneton's 2020 atmosphere implementation
 * https://ebruneton.github.io/precomputed_atmospheric_scattering/atmosphere/functions.glsl.html
 *
 * License:
 * Copyright (c) 2017 Eric Bruneton
 * All rights reserved.
 * 
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 * 
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 * 
 * 3. Neither the name of the copyright holder nor the names of its contributors
 * may be used to endorse or promote products derived from this software without
 * specific prior written permission.
 * 
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * Parameters are:
 * nu: cos view-light angle
 * mu: cos view-zenith angle
 * mu_s: cos light-zenith angle
 * r: distance to planet centre
 */

vec3 atmosphere_density(float r) {
    const vec2 rcp_scale_heights = rcp(air_scale_heights);
    const vec2 scaled_planet_radius = planet_radius * rcp_scale_heights;

    vec2 rayleigh_mie = exp(r * -rcp_scale_heights + scaled_planet_radius);

    // Ozone density distribution from Jessie -
    // https://www.desmos.com/calculator/b66xr8madc
    float altitude_km = r * 1e-3 - (planet_radius * 1e-3);
    float o1 = 12.5 * exp(rcp(8.0) * (0.0 - altitude_km));
    float o2
        = 30.0 * exp(rcp(80.0) * (18.0 - altitude_km) * (altitude_km - 18.0));
    float o3
        = 75.0 * exp(rcp(50.0) * (23.5 - altitude_km) * (altitude_km - 23.5));
    float o4
        = 50.0 * exp(rcp(150.0) * (30.0 - altitude_km) * (altitude_km - 30.0));
    float ozone = 7.428e-3 * (o1 + o2 + o3 + o4);

    return vec3(rayleigh_mie, ozone);
}

#if defined ATMOSPHERE_SCATTERING_LUT
vec3 atmosphere_scattering_uv(float nu, float mu, float mu_s) {
    // Improved mapping for nu from Spectrum by Zombye

    float half_range_nu = sqrt((1.0 - mu * mu) * (1.0 - mu_s * mu_s));
    float nu_min = mu * mu_s - half_range_nu;
    float nu_max = mu * mu_s + half_range_nu;

    float u_nu
        = (nu_min == nu_max) ? 0.5 : clamp01((nu - nu_min) / (nu_max - nu_min));
    u_nu = get_uv_from_unit_range(u_nu, scattering_res.x);

    // Stretch the sky near the horizon upwards (to make it easier to admire the
    // sunset without zooming in)

    if (mu > 0.0) {
        mu *= sqrt(sqrt(mu));
    }

    // Mapping for mu

    const float r = planet_radius; // distance to the planet centre
    const float H = sqrt(
        atmosphere_outer_radius_sq - atmosphere_inner_radius_sq
    ); // distance to the atmosphere upper limit for a horizontal ray at ground
       // level
    const float rho = sqrt(
        max0(planet_radius * planet_radius - atmosphere_inner_radius_sq)
    ); // distance to the horizon

    // Discriminant of the quadratic equation for the intersections of the ray
    // (r, mu) with the ground
    float rmu = r * mu;
    float discriminant = rmu * rmu - r * r + atmosphere_inner_radius_sq;

    float u_mu;
    if (mu < 0.0 && discriminant >= 0.0) { // Ray (r, mu) intersects ground
        // Distance to the ground for the ray (r, mu) and its minimum and
        // maximum values over all mu
        float d = -rmu - sqrt(max0(discriminant));
        float d_min = r - atmosphere_inner_radius;
        float d_max = rho;

        u_mu = d_max == d_min ? 0.0 : (d - d_min) / (d_max - d_min);
        u_mu = get_uv_from_unit_range(u_mu, scattering_res.y / 2);
        u_mu = 0.5 - 0.5 * u_mu;
    } else {
        // Distance to exit the atmosphere outer limit for the ray (r, mu) and
        // its minimum and maximum values over all mu
        float d = -rmu + sqrt(discriminant + H * H);
        float d_min = atmosphere_outer_radius - r;
        float d_max = rho + H;

        u_mu = (d - d_min) / (d_max - d_min);
        u_mu = get_uv_from_unit_range(u_mu, scattering_res.y / 2);
        u_mu = 0.5 + 0.5 * u_mu;
    }

    // Mapping for mu_s

    // Distance to the atmosphere outer limit for the ray
    // (atmosphere_inner_radius, mu_s)
    float d = intersect_sphere(
                  mu_s,
                  atmosphere_inner_radius,
                  atmosphere_outer_radius
    )
                  .y;
    float d_min = atmosphere_thickness;
    float d_max = H;
    float a = (d - d_min) / (d_max - d_min);

    // Distance to the atmosphere upper limit for the ray
    // (atmosphere_inner_radius, min_mu_s)
    float D = intersect_sphere(
                  min_mu_s,
                  atmosphere_inner_radius,
                  atmosphere_outer_radius
    )
                  .y;
    float A = (D - d_min) / (d_max - d_min);

    // An ad-hoc function equal to 0 for mu_s = min_mu_s (because then d = D and
    // thus a = A, equal to 1 for mu_s = 1 (because then d = d_min and thus a =
    // 0), and with a large slope around mu_s = 0, to get more texture samples
    // near the horizon
    float u_mu_s = get_uv_from_unit_range(
        max0(1.0 - a / A) / (1.0 + a),
        scattering_res.z
    );

    return vec3(u_nu, u_mu, u_mu_s);
}

// C-infinity smooth lower clamp so the horizon never forms a hard Mach-band crease
float smooth_horizon_mu(float mu, float horizon_mu) {
    const float width = 0.025;
    float d = mu - horizon_mu;
    return min(horizon_mu + 0.5 * (d + sqrt(d * d + width * width)), 1.0);
}

vec3 atmosphere_scattering(
    float nu,
    float mu,
    float mu_s,
    bool use_klein_nishina_phase
) {
    float horizon_mu = mix(-0.01, 0.03, smoothstep(-0.05, 0.1, mu_s));
    mu = smooth_horizon_mu(mu, horizon_mu);

    vec3 uv = atmosphere_scattering_uv(nu, mu, mu_s);

    float mie_phase = atmosphere_mie_phase(nu, use_klein_nishina_phase);

    vec3 scattering;

    // Rayleigh + multiple scattering
    uv.x *= 0.5;
    scattering = texture(ATMOSPHERE_SCATTERING_LUT, uv).rgb;

    // Single mie scattering
    uv.x += 0.5;
    scattering += texture(ATMOSPHERE_SCATTERING_LUT, uv).rgb * mie_phase;

    return atmosphere_post_processing(scattering);
}

vec3 atmosphere_scattering(
    vec3 ray_dir,
    vec3 light_dir,
    bool use_klein_nishina_phase
) {
    float nu = dot(ray_dir, light_dir);
    float mu = ray_dir.y;
    float mu_s = light_dir.y;

    return atmosphere_scattering(nu, mu, mu_s, use_klein_nishina_phase);
}

// Samples atmospheric scattering LUT for both sun and moon together
// Prevents a few repeated calculations
vec3 atmosphere_scattering_scaled(
    vec3 ray_dir,
    vec3 sun_color,
    vec3 sun_dir,
    vec3 moon_color,
    vec3 moon_dir,
    bool use_klein_nishina_phase,
    vec3 local_up,
    vec3 molecular_scale,
    vec3 mie_scale
) {
    // Calculate nu, mu, mu_s

    float mu = dot(ray_dir, local_up);

    float nu_sun = dot(ray_dir, sun_dir);
    float nu_moon = dot(ray_dir, moon_dir);

    float mu_sun = clamp(dot(sun_dir, local_up), -1.0, 1.0);
    float mu_moon = clamp(dot(moon_dir, local_up), -1.0, 1.0);

    float horizon_mu = mix(
        -0.01,
        0.03,
        clamp01(smoothstep(-0.05, 0.1, mu_sun) + smoothstep(0.05, 0.1, mu_moon))
    );
    mu = smooth_horizon_mu(mu, horizon_mu);

    // Improved mapping for nu from Spectrum by Zombye

    float half_range_nu, nu_min, nu_max;

    half_range_nu = sqrt((1.0 - mu * mu) * (1.0 - mu_sun * mu_sun));
    nu_min = mu * mu_sun - half_range_nu;
    nu_max = mu * mu_sun + half_range_nu;

    float u_nu_sun = (nu_min == nu_max)
        ? 0.5
        : clamp01((nu_sun - nu_min) / (nu_max - nu_min));
    u_nu_sun = get_uv_from_unit_range(u_nu_sun, scattering_res.x);

    half_range_nu = sqrt((1.0 - mu * mu) * (1.0 - mu_moon * mu_moon));
    nu_min = mu * mu_moon - half_range_nu;
    nu_max = mu * mu_moon + half_range_nu;

    float u_nu_moon = (nu_min == nu_max)
        ? 0.5
        : clamp01((nu_moon - nu_min) / (nu_max - nu_min));
    u_nu_moon = get_uv_from_unit_range(u_nu_moon, scattering_res.x);

    // Stretch the sky near the horizon upwards (to make it easier to admire the
    // sunset without zooming in)

    if (mu > 0.0) {
        mu *= sqrt(sqrt(mu));
    }

    // Mapping for mu

    const float r = planet_radius; // distance to the planet centre
    const float H = sqrt(
        atmosphere_outer_radius_sq - atmosphere_inner_radius_sq
    ); // distance to the atmosphere upper limit for a horizontal ray at ground
       // level
    const float rho = sqrt(
        max0(planet_radius * planet_radius - atmosphere_inner_radius_sq)
    ); // distance to the horizon

    // Discriminant of the quadratic equation for the intersections of the ray
    // (r, mu) with the ground
    float rmu = r * mu;
    float discriminant = rmu * rmu - r * r + atmosphere_inner_radius_sq;

    float u_mu;
    if (mu < 0.0 && discriminant >= 0.0) { // Ray (r, mu) intersects ground
        // Distance to the ground for the ray (r, mu) and its minimum and
        // maximum values over all mu
        float d = -rmu - sqrt(max0(discriminant));
        float d_min = r - atmosphere_inner_radius;
        float d_max = rho;

        u_mu = d_max == d_min ? 0.0 : (d - d_min) / (d_max - d_min);
        u_mu = get_uv_from_unit_range(u_mu, scattering_res.y / 2);
        u_mu = 0.5 - 0.5 * u_mu;
    } else {
        // Distance to exit the atmosphere outer limit for the ray (r, mu) and
        // its minimum and maximum values over all mu
        float d = -rmu + sqrt(discriminant + H * H);
        float d_min = atmosphere_outer_radius - r;
        float d_max = rho + H;

        u_mu = (d - d_min) / (d_max - d_min);
        u_mu = get_uv_from_unit_range(u_mu, scattering_res.y / 2);
        u_mu = 0.5 + 0.5 * u_mu;
    }

    // Mapping for mu_s

    float d, a;

    const float d_min = atmosphere_thickness;
    const float d_max = H;

    // Distance to the atmosphere upper limit for the ray
    // (atmosphere_inner_radius, min_mu_s)
    float D = intersect_sphere(
                  min_mu_s,
                  atmosphere_inner_radius,
                  atmosphere_outer_radius
    )
                  .y;
    float A = (D - d_min) / (d_max - d_min);

    // Distance to the atmosphere outer limit for the ray
    // (atmosphere_inner_radius, mu_s)
    d = intersect_sphere(
            mu_sun,
            atmosphere_inner_radius,
            atmosphere_outer_radius
    )
            .y;
    a = (d - d_min) / (d_max - d_min);

    // An ad-hoc function equal to 0 for mu_s = min_mu_s (because then d = D and
    // thus a = A, equal to 1 for mu_s = 1 (because then d = d_min and thus a =
    // 0), and with a large slope around mu_s = 0, to get more texture samples
    // near the horizon
    float u_mu_sun = get_uv_from_unit_range(
        max0(1.0 - a / A) / (1.0 + a),
        scattering_res.z
    );

    d = intersect_sphere(
            mu_moon,
            atmosphere_inner_radius,
            atmosphere_outer_radius
    )
            .y;
    a = (d - d_min) / (d_max - d_min);

    float u_mu_moon = get_uv_from_unit_range(
        max0(1.0 - a / A) / (1.0 + a),
        scattering_res.z
    );

    // Sample atmosphere LUT

    vec3 uv_sc = vec3(
        u_nu_sun * 0.5,
        u_mu,
        u_mu_sun
    ); // Rayleigh + multiple scattering, sunlight
    vec3 uv_sm = vec3(
        u_nu_sun * 0.5 + 0.5,
        u_mu,
        u_mu_sun
    ); // Mie scattering, sunlight
    vec3 uv_mc = vec3(
        u_nu_moon * 0.5,
        u_mu,
        u_mu_moon
    ); // Rayleigh + multiple scattering, moonlight
    vec3 uv_mm = vec3(
        u_nu_moon * 0.5 + 0.5,
        u_mu,
        u_mu_moon
    ); // Mie scattering, moonlight

    vec3 scattering_sc = texture(ATMOSPHERE_SCATTERING_LUT, uv_sc).rgb;
    vec3 scattering_sm = texture(ATMOSPHERE_SCATTERING_LUT, uv_sm).rgb;
    vec3 scattering_mc = texture(ATMOSPHERE_SCATTERING_LUT, uv_mc).rgb;
    vec3 scattering_mm = texture(ATMOSPHERE_SCATTERING_LUT, uv_mm).rgb;

    vec3 mie_phase_sun = atmosphere_mie_phase_sun(nu_sun);
    vec3 mie_phase_moon = atmosphere_mie_phase_moon(nu_moon);

    // Physical Chappuis ozone rose-gold twilight (active only in low-sun window
    // mu_sun in [-0.10, +0.14], fading out in rain so storms remain cool/grey).
    float sunset_w = smoothstep(-0.10, -0.02, mu_sun)
        * (1.0 - smoothstep(0.02, 0.14, mu_sun))
        * (1.0 - 0.85 * rainStrength);
    vec3 sunset_ozone_tint = mix(vec3(1.0), vec3(1.14, 0.90, 1.07), sunset_w);
    vec3 sunset_mie_tint = mix(vec3(1.0), vec3(1.16, 1.00, 0.80), sunset_w);

    // Deep dark night sky dome scaled by lunar phase (near-black indigo zenith
    // on moonless nights, soft moonlit blue on full moon) while direct terrain
    // moonlight (get_moon_exposure) stays playable.
    float phase_illum = 0.5 + 0.5 * cos(float(moonPhase) * (0.25 * pi));
    float night_dome_scale = mix(0.18, 0.44, phase_illum);
    float zenith_deepen = mix(1.0, 0.62, smoothstep(0.05, 0.65, max0(mu)));
    float moon_halo_scale = mix(0.24, 0.52, phase_illum);

    vec3 atmosphere
        = (scattering_sc * (molecular_scale * sunset_ozone_tint)
           + scattering_sm * mie_phase_sun * (mie_scale * sunset_mie_tint)) * sun_color
        + (scattering_mc * (molecular_scale * night_dome_scale * zenith_deepen)
           + scattering_mm * mie_phase_moon * (mie_scale * moon_halo_scale)) * moon_color;

    if (sunset_w > 1e-4) {
        float luma = dot(atmosphere, luminance_weights_rec2020);
        atmosphere = max0(mix(vec3(luma), atmosphere, 1.0 + 0.20 * sunset_w));
    }

    return atmosphere_post_processing(atmosphere);
}

vec3 atmosphere_scattering(
    vec3 ray_dir,
    vec3 sun_color,
    vec3 sun_dir,
    vec3 moon_color,
    vec3 moon_dir,
    bool use_klein_nishina_phase
) {
    return atmosphere_scattering_scaled(
        ray_dir,
        sun_color,
        sun_dir,
        moon_color,
        moon_dir,
        use_klein_nishina_phase,
        vec3(0.0, 1.0, 0.0),
        vec3(1.0),
        vec3(1.0)
    );
}

// 12-sample cosine-weighted upper-hemisphere integral of clear atmospheric
// scattering in 2*pi (tau) irradiance units for cloud illumination.
vec3 atmosphere_upper_hemisphere_irradiance(
    vec3 sun_color,
    vec3 sun_dir,
    vec3 moon_color,
    vec3 moon_dir
) {
    const int samples = 12;
    const float golden_angle = 2.39996323;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < samples; ++i) {
        float u = (float(i) + 0.5) / float(samples);
        float y = sqrt(u);
        float r = sqrt(max0(1.0 - u));
        float phi = float(i) * golden_angle;
        vec3 dir = vec3(r * cos(phi), y, r * sin(phi));
        sum += atmosphere_scattering(
            dir,
            sun_color,
            sun_dir,
            moon_color,
            moon_dir,
            /* use_klein_nishina_phase */ false
        );
    }
    return (tau / float(samples)) * sum;
}

// Decomposes upper-hemisphere clear atmospheric radiance into 3 strictly
// non-negative partition-of-unity lobes aligned with the active light's
// horizontal azimuth (b_zen + b_fwd + b_back == 1 pointwise):
//   sky_zen  : overhead zenith cap (b_zen = z^2)
//   sky_fwd  : solar-side horizon/mid-sky (0.5 * (1 - z^2) * (1 + cos_az))
//   sky_back : anti-solar horizon/mid-sky (0.5 * (1 - z^2) * (1 - cos_az))
void atmosphere_cloud_sky_lobes(
    vec3 sun_color,
    vec3 sun_dir,
    vec3 moon_color,
    vec3 moon_dir,
    out vec3 sky_zen,
    out vec3 sky_fwd,
    out vec3 sky_back
) {
    vec3 active_dir = (sun_dir.y < -0.04) ? moon_dir : sun_dir;
    float hl = length(active_dir.xz);
    vec2 light_h = (hl > 1e-4) ? (active_dir.xz / hl) : vec2(1.0, 0.0);

    vec3 sum_z = vec3(0.0);
    vec3 sum_f = vec3(0.0);
    vec3 sum_b = vec3(0.0);
    float wz = 0.0;
    float wf = 0.0;
    float wb = 0.0;

    const int samples = 128;
    const float golden_angle = 2.39996323;
    for (int i = 0; i < samples; ++i) {
        float z = (float(i) + 0.5) / float(samples);
        float a = float(i) * golden_angle;
        float r = sqrt(max0(1.0 - z * z));
        vec2 horiz = vec2(cos(a), sin(a));
        vec3 d = vec3(horiz.x * r, z, horiz.y * r);
        vec3 L = atmosphere_scattering(
            d, sun_color, sun_dir, moon_color, moon_dir, false
        );
        float w = 0.55 + 0.45 * z;
        float cos_az = dot(horiz, light_h);
        float bz = z * z;
        float bh = 1.0 - bz;
        float fwd_mask = smoothstep(-0.25, 0.25, cos_az);
        float bf = bh * fwd_mask;
        float bb = bh - bf;
        sum_z += L * (w * bz);
        sum_f += L * (w * bf);
        sum_b += L * (w * bb);
        wz += w * bz;
        wf += w * bf;
        wb += w * bb;
    }

    sky_zen = sum_z / max(wz, 1e-6);
    sky_fwd = sum_f / max(wf, 1e-6);
    sky_back = sum_b / max(wb, 1e-6);
}
#else
vec3 atmosphere_scattering(vec3 ray_dir, vec3 light_dir) { return vec3(0.0); }
#endif

#if defined ATMOSPHERE_TRANSMITTANCE_LUT || defined ATMOSPHERE_IRRADIANCE_LUT
vec2 atmosphere_transmittance_uv(float mu, float r) {
    // Distance to the atmosphere outer limit for a horizontal ray at ground
    // level
    const float H
        = sqrt(max(atmosphere_outer_radius_sq - atmosphere_inner_radius_sq, 0));

    // Distance to the horizon
    float rho = sqrt(max0(r * r - atmosphere_inner_radius_sq));

    // Distance to the atmosphere upper limit and its minimum and maximum values
    // over all mu
    float d = intersect_sphere(mu, r, atmosphere_outer_radius).y;
    float d_min = atmosphere_outer_radius - r;
    float d_max = rho + H;

    float u_mu = get_uv_from_unit_range(
        (d - d_min) / (d_max - d_min),
        transmittance_res.x
    );
    float u_r = get_uv_from_unit_range(rho / H, transmittance_res.y);

    return vec2(u_mu, u_r);
}
#endif

#if defined ATMOSPHERE_TRANSMITTANCE_LUT
vec3 atmosphere_transmittance(float mu, float r) {
    if (intersect_sphere(mu, r, planet_radius).x >= 0.0) {
        return vec3(0.0);
    }

    vec2 uv = atmosphere_transmittance_uv(mu, r);
    return texture(ATMOSPHERE_TRANSMITTANCE_LUT, uv).rgb;
}
#else
// Source: http://www.thetenthplanet.de/archives/4519
float chapman_function_approx(float x, float cos_theta) {
    float c = sqrt(half_pi * x);

    if (cos_theta >= 0.0) { // => theta <= 90 deg
        return c / ((c - 1.0) * cos_theta + 1.0);
    } else {
        float sin_theta = sqrt(clamp01(1.0 - sqr(cos_theta)));
        return c / ((c - 1.0) * cos_theta - 1.0)
            + 2.0 * c * exp(x - x * sin_theta) * sqrt(sin_theta);
    }
}

vec3 atmosphere_transmittance(float mu, float r) {
    if (intersect_sphere(mu, max(r, planet_radius + 10.0), planet_radius).x
        >= 0.0) {
        return vec3(0.0);
    }

    // Rayleigh and mie density at r
    const vec2 rcp_scale_heights = rcp(air_scale_heights);
    const vec2 scaled_planet_radius = planet_radius * rcp_scale_heights;
    vec2 density = exp(r * -rcp_scale_heights + scaled_planet_radius);

    // Estimate airmass along ray using chapman function approximation
    vec2 airmass = air_scale_heights * density;
    airmass.x *= chapman_function_approx(r * rcp_scale_heights.x, mu);
    airmass.y *= chapman_function_approx(r * rcp_scale_heights.y, mu);

    // Approximate ozone density as rayleigh density
    return clamp01(exp(-air_extinction_coefficients * airmass.xyx));
}
#endif

vec3 atmosphere_transmittance(vec3 ray_origin, vec3 ray_dir) {
    float r_sq = dot(ray_origin, ray_origin);
    float rcp_r = inversesqrt(r_sq);
    float mu = dot(ray_origin, ray_dir) * rcp_r;
    float r = r_sq * rcp_r;

    return atmosphere_transmittance(mu, r);
}

// Exact analytic exponential airmass along a finite curved-Earth segment
// [ray_origin, ray_origin + ray_dir * segment_length]. Avoids the ~57% slope
// spike at mu = 0 and planet-intersection blackouts from subtracting two
// Chapman infinite-ray transmittances.
vec2 atmosphere_segment_airmass(
    vec3 ray_origin,
    vec3 ray_dir,
    float segment_length,
    out float min_altitude
) {
    float r0 = length(ray_origin);
    float h0 = max0(r0 - planet_radius);
    float mu0 = dot(ray_origin, ray_dir) / max(r0, 1.0);

    float u_mid = (0.5 * segment_length) / r0;
    float q_mid = u_mid * (2.0 * mu0 + u_mid);
    float h_mid = max0(h0 + r0 * q_mid / (1.0 + sqrt(max(1.0 + q_mid, 0.0))));

    float u_end = segment_length / r0;
    float q_end = u_end * (2.0 * mu0 + u_end);
    float h_end = max0(h0 + r0 * q_end / (1.0 + sqrt(max(1.0 + q_end, 0.0))));

    min_altitude = min(h0, min(h_mid, h_end));

    const vec2 rcp_sh = rcp(air_scale_heights);
    float half_len = 0.5 * segment_length;

    // Bounded in [0, 1] for all altitudes (including 80 km noctilucent clouds):
    // integral_0^L exp(-h(t)/H) dt = L * exp(-min(ha,hb)/H) * (1 - exp(-x)) / x
    vec2 x0 = abs(h_mid - h0) * rcp_sh;
    vec2 f0 = mix(
        (1.0 - exp(-x0)) / max(x0, vec2(1e-4)),
        1.0 - 0.5 * x0 + (1.0 / 6.0) * x0 * x0,
        lessThan(x0, vec2(1e-2))
    );
    vec2 am0 = half_len * exp(-min(h0, h_mid) * rcp_sh) * f0;

    vec2 x1 = abs(h_end - h_mid) * rcp_sh;
    vec2 f1 = mix(
        (1.0 - exp(-x1)) / max(x1, vec2(1e-4)),
        1.0 - 0.5 * x1 + (1.0 / 6.0) * x1 * x1,
        lessThan(x1, vec2(1e-2))
    );
    vec2 am1 = half_len * exp(-min(h_mid, h_end) * rcp_sh) * f1;

    return am0 + am1;
}

#endif // INCLUDE_SKY_ATMOSPHERE
