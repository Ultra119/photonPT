#if !defined INCLUDE_SKY_CLOUDS_UPPER_COMMON
#define INCLUDE_SKY_CLOUDS_UPPER_COMMON

// Optical shading for upper cloud layers (~5 km mid, ~8.5 km high).
// Shares radiance scale, 3-lobe sky ambient, HG+Draine phase, and twilight terminator with troposphere.glsl.

#include "/include/sky/clouds/common.glsl"
#include "/include/sky/clouds/upper_density.glsl"

// Evaluate radiance and transmittance for a thin upper cloud sheet.
//   droplet_um: ~10 water / ~18 ice; halo_22_w: 22-deg halo; corona_w: solar corona.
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

    // Primary phase with optional halo/corona
    // Smooth rational cap prevents a flat disc around the moon/sun.
    vec4 mie_p = mie_hg_draine_params(droplet_um);
    float raw_phase1 = mie_hg_draine_phase(cos_vl, mie_p, 64.0);
    float phase_cap = moonlit ? 2.4 : 16.0;
    float phase1 = (raw_phase1 * phase_cap) / (raw_phase1 + phase_cap);
    if (corona_w > 0.01) {
            float corona = henyey_greenstein_phase_safe(cos_vl, 0.90);
        phase1 = mix(phase1, max(phase1, 0.55 * corona), 0.65 * corona_w);
    }

    vec3 phase1_rgb = vec3(phase1);
    if (halo_22_w > 0.01) {
        // Dispersed 22-deg ice halo (~21.6..22.3 deg), softer under moonlight.
        float theta = fast_acos(clamp(cos_vl, -1.0, 1.0));
        vec3 da = vec3(theta) - vec3(0.3775, 0.3835, 0.3900);
        vec3 width = mix(vec3(0.00022), vec3(0.00125), step(vec3(0.0), da));
        vec3 halo_rgb = exp(-(da * da) / width);
        float halo_luma = dot(halo_rgb, vec3(0.2627, 0.6780, 0.0593));
        halo_rgb = mix(vec3(halo_luma), halo_rgb, moonlit ? 0.25 : 0.70);
        float halo_amp = halo_22_w * (moonlit ? 0.045 : 0.085);
        phase1_rgb += halo_amp * halo_rgb;
    }

    // Two-stream multiple scattering
    float albedo = mix(0.9999, 0.97, rainStrength * (1.0 - step(14.0, droplet_um)));
    vec3 direct_w = albedo * phase1_rgb * exp(-tau_sun);

    float tau_sim = tau_sun * g_sim_scale;
    float oct2_ph = henyey_greenstein_phase_safe(cos_vl, 0.62);
    float oct2_w = 0.52 * oct2_ph * exp(-0.55 * tau_sim) * (1.0 - exp(-1.15 * tau_sun));
    float sun_elev = mix(0.38, 1.0, smoothstep(0.0, 0.30, light.y));
    float diff_tail = 0.68 * isotropic_phase * exp(-0.22 * tau_sim)
        * (1.0 - exp(-0.85 * tau_sun)) * sun_elev;
    vec3 solar_weight = (direct_w + (oct2_w + diff_tail)) * above_trans;

    // Curved-Earth twilight terminator
    float hit_r = length(layer_pos);
    float hit_mu = dot(layer_pos, light) / max(hit_r, 1.0);
    float twilight_w = 1.0 - smoothstep(0.03, 0.20, abs(light.y));
    float curve_sky_scale = clamp(exp(14.0 * (hit_mu - light.y) * twilight_w), 0.32, 1.65);

    // Three-lobe upper-sky ambient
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

    // Terrain bounce for thicker mid-level sheets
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
