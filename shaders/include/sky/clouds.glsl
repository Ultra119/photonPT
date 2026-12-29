#if !defined INCLUDE_SKY_CLOUDS
#define INCLUDE_SKY_CLOUDS

#include "clouds/altocumulus.glsl"
#include "clouds/cirrus.glsl"
#include "clouds/noctilucent.glsl"
#include "clouds/troposphere.glsl"

CloudsResult draw_clouds(
    vec3 air_viewer_pos,
    vec3 ray_dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
    CloudsResult result = clouds_not_hit;
    float r = length(air_viewer_pos);
    vec3 fwd_weight = vec3(0.0);
    vec3 fwd_sky = clear_sky;

#ifdef CLOUDS_VOLUMETRIC
    result = draw_troposphere_clouds(
        air_viewer_pos,
        ray_dir,
        clear_sky,
        distance_to_terrain,
        dither,
        light_dither,
        fwd_weight,
        fwd_sky
    );
    // Fade only the virtual extension, including its deferred forward light.
    if (ray_dir.y < 0.0 && r < troposphere_bottom()) {
        float extent = min(
            cloud_horizon_skirt,
            (troposphere_bottom() - r) * (4.0 / cloud_horizon_target_dist)
        );
        float coverage = 1.0 - smoothstep(0.5 * extent, extent, -ray_dir.y);
        result.scattering *= coverage;
        result.transmittance = mix(1.0, result.transmittance, coverage);
        fwd_weight *= coverage;
    }
    bool has_fwd = max_of(fwd_weight) > 1e-4;
    if (result.transmittance < 1e-3 && !has_fwd && r < troposphere_bottom()
        && length(air_viewer_pos + ray_dir * result.apparent_distance)
            < clouds_altocumulus_radius) {
        return result;
    }
#endif

    CloudsResult upper = clouds_not_hit;
#ifdef CLOUDS_CIRRUS
    upper = draw_altocumulus_clouds(
        air_viewer_pos,
        ray_dir,
        clear_sky,
        distance_to_terrain,
        dither
    );
    if (upper.transmittance >= 1e-3 || r >= clouds_cirrus_radius) {
        CloudsResult result_ci = draw_cirrus_clouds(
            air_viewer_pos,
            ray_dir,
            clear_sky,
            distance_to_terrain,
            dither
        );
        upper = blend_layers(upper, result_ci);
    }
#endif

#ifdef CLOUDS_VOLUMETRIC
    if (has_fwd) {
        // Forward-diffracted Delta-M energy along ray_dir sees the true
        // background behind the cumulus (upper clouds + attenuated sky),
        // preventing cold blue clear-sky halos against bright upper veils.
        bool upper_behind = upper.apparent_distance >= result.apparent_distance;
        vec3 bg_fwd = upper_behind
            ? (upper.scattering.rgb + upper.transmittance * fwd_sky)
            : fwd_sky;
        result.scattering.rgb += fwd_weight * bg_fwd;
    }
#endif

#ifdef CLOUDS_CIRRUS
    result = blend_layers(result, upper);
    if (result.transmittance < 1e-3) {
        return result;
    }
#endif

#ifdef CLOUDS_NOCTILUCENT
    vec4 result_nlc
        = draw_noctilucent_clouds(air_viewer_pos, ray_dir, clear_sky);
    result.scattering.rgb += result_nlc.xyz * result.transmittance;
    result.transmittance *= result_nlc.w;
#endif

    return result;
}

#endif // INCLUDE_SKY_CLOUDS
