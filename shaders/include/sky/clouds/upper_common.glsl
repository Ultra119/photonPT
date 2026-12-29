#if !defined INCLUDE_SKY_CLOUDS_UPPER_COMMON
#define INCLUDE_SKY_CLOUDS_UPPER_COMMON

// Unified optical shading engine for upper cloud layers (altocumulus/altostratus
// at ~5 km and cirrus/cirrostratus/cirrocumulus at ~8.5 km).
//
// Shares the exact same physical radiance scale, 3-lobe directional sky ambient
// (cloud_sky_zenith / fwd / back), Jendersie & d'Eon HG+Draine Mie phase,
// two-stream similarity multiple scattering, and curved-Earth twilight terminator
// as troposphere.glsl — strictly top-down (no lower-cloud bounce, no overcast
// factor mutation).

#include "/include/sky/clouds/common.glsl"
#include "/include/sky/clouds/upper_density.glsl"

// Evaluate unified radiance + transmittance for a thin upper cloud sheet at layer_pos.
//   tau_view     : view-slant optical depth through the layer
//   tau_sun      : solar-slant self-shadow optical depth inside the layer
//   above_trans  : top-down solar transmittance from any layer above (1.0 for cirrus)
//   droplet_um   : effective particle diameter (10.0 water mid-layer, 18.0 ice high-layer)
//   g_sim_scale  : similarity transport scale (1 - g_eff) / (1 - 0.55)
//   halo_22_w    : 22-deg hexagonal ice-crystal halo weight (cirrostratus)
//   corona_w     : milky broad solar corona/aureole weight (altostratus)
CloudsResult upper_cloud_shade_layer(
    vec3 air_viewer_pos,
    vec3 layer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float dist_to_layer,
    float tau_view,
    float tau_sun,
    float above_trans,
    float droplet_um,
    float g_sim_scale,
    float halo_22_w,
    float corona_w
) {
    float view_transmittance = exp(-tau_view);
    float opacity = 1.0 - view_transmittance;
    if (opacity <= 1e-5) {
        return clouds_not_hit;
    }

    bool moonlit = sun_dir.y < -0.045;
    vec3 light = moonlit ? moon_dir : sun_dir;
    vec3 active_light_color = moonlit ? moon_color : sun_color;
    float cos_vl = dot(ray_dir, light);

    // 1. Primary Mie phase (HG + Draine) + optional 22-deg ice halo + altostratus milky corona
    // Use smooth rational peak roll-off instead of hard min() clamp so forward
    // ice/water scattering never forms a sharp flat circular pancake around the moon/sun.
    vec4 mie_p = mie_hg_draine_params(droplet_um);
    float raw_phase1 = mie_hg_draine_phase(cos_vl, mie_p, 64.0);
    float phase_cap = moonlit ? 2.4 : 16.0;
    float phase1 = (raw_phase1 * phase_cap) / (raw_phase1 + phase_cap);
    if (corona_w > 0.01) {
        // Soft milky forward solar corona through translucent altostratus veil
        float corona = henyey_greenstein_phase_safe(cos_vl, 0.90);
        phase1 = mix(phase1, max(phase1, 0.55 * corona), 0.65 * corona_w);
    }

    vec3 phase1_rgb = vec3(phase1);
    if (halo_22_w > 0.01) {
        // Subtle physically dispersed 22-deg hexagonal ice halo (n_ice ~ 1.307..1.317):
        // reddish inner rim (~21.6 deg), pale outer tail (~22.3+ deg), softer and
        // nearly achromatic under moonlight.
        float theta = fast_acos(clamp(cos_vl, -1.0, 1.0));
        vec3 da = vec3(theta) - vec3(0.3775, 0.3835, 0.3900);
        vec3 width = mix(vec3(0.00022), vec3(0.00125), step(vec3(0.0), da));
        vec3 halo_rgb = exp(-(da * da) / width);
        float halo_luma = dot(halo_rgb, vec3(0.2627, 0.6780, 0.0593));
        halo_rgb = mix(vec3(halo_luma), halo_rgb, moonlit ? 0.25 : 0.70);
        float halo_amp = halo_22_w * (moonlit ? 0.045 : 0.085);
        phase1_rgb += halo_amp * halo_rgb;
    }

    // 2. Two-stream similarity multi-order scattering (matched energy scale to troposphere.glsl)
    float albedo = mix(0.9999, 0.97, rainStrength * (1.0 - step(14.0, droplet_um)));
    vec3 direct_w = albedo * phase1_rgb * exp(-tau_sun);

    float tau_sim = tau_sun * g_sim_scale;
    float oct2_ph = henyey_greenstein_phase_safe(cos_vl, 0.62);
    float oct2_w = 0.52 * oct2_ph * exp(-0.55 * tau_sim) * (1.0 - exp(-1.15 * tau_sun));
    // Smooth diffusive multi-scatter tail inside thicker altocumulus/altostratus/cirrostratus
    float sun_elev = mix(0.38, 1.0, smoothstep(0.0, 0.30, light.y));
    float diff_tail = 0.68 * isotropic_phase * exp(-0.22 * tau_sim)
        * (1.0 - exp(-0.85 * tau_sun)) * sun_elev;
    vec3 solar_weight = (direct_w + (oct2_w + diff_tail)) * above_trans;

    // 3. Curved-Earth twilight terminator (exact same law as troposphere.glsl)
    float hit_r = length(layer_pos);
    float hit_mu = dot(layer_pos, light) / max(hit_r, 1.0);
    float twilight_w = 1.0 - smoothstep(0.03, 0.20, abs(light.y));
    float curve_sky_scale = clamp(exp(14.0 * (hit_mu - light.y) * twilight_w), 0.32, 1.65);

    // 4. 3-lobe directional upper-sky ambient (matches troposphere.glsl chromaticity)
    float light_hl = length(light.xz);
    vec2 light_h = (light_hl > 1e-4) ? (light.xz / light_hl) : vec2(1.0, 0.0);
    float dir_hl = length(ray_dir.xz);
    vec2 dir_h = (dir_hl > 1e-4) ? (ray_dir.xz / dir_hl) : light_h;
    float view_solar_side = 0.5 + 0.5 * dot(dir_h, light_h);

    float light_above = smoothstep(-0.02, 0.08, light.y);
    float sun_open = mix(1.0, exp(-0.35 * tau_sun), light_above) * above_trans;
    float sky_frac = albedo * rcp(1.0 + 0.22 * tau_sim);
    float w_zen = mix(0.46, 0.80, (1.0 - sun_open) * 0.65);
    float f_fwd = clamp01(mix(0.20, 0.92, view_solar_side) * mix(0.60, 1.0, sun_open));
    float w_horiz = 1.0 - w_zen;
    float w_fwd = w_horiz * f_fwd;
    float w_back = w_horiz - w_fwd;

#ifdef CLOUD_HAS_SKY_RADIANCE
    vec3 sky_rad = (w_zen * cloud_sky_zenith + w_fwd * cloud_sky_fwd + w_back * cloud_sky_back)
        * curve_sky_scale;
#else
    vec3 sky_rad = (sky_color * (1.40 / tau)) * curve_sky_scale;
#endif

    // Subtle terrain bounce for optically thicker mid-level sheets (strictly terrain, no lower-cloud bounce)
    vec3 incident = sunlight_color * active_light_color;
    vec3 direct_col = incident * atmosphere_transmittance(layer_pos, light);
    vec3 terrain_irrad = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    vec3 terrain_rad = (vec3(0.19, 0.20, 0.17) / pi)
        * (0.5 * sky_color + terrain_irrad * max0(light.y) * 0.55) * curve_sky_scale;
    float ground_w = clamp01(1.0 - sky_frac) * 0.45;
    float sky_w = sky_frac * 0.58;

    vec3 scattering = (solar_weight * direct_col + sky_w * sky_rad + ground_w * terrain_rad) * opacity;
    scattering = clouds_aerial_perspective(
        scattering,
        view_transmittance,
        air_viewer_pos,
        layer_pos,
        ray_dir,
        clear_sky
    );

    return CloudsResult(
        vec4(scattering, (sky_w + ground_w) * opacity),
        view_transmittance,
        dist_to_layer,
        false
    );
}

#endif // INCLUDE_SKY_CLOUDS_UPPER_COMMON
