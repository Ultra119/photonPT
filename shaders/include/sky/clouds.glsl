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

#ifdef CLOUDS_VOLUMETRIC
    result = draw_troposphere_clouds(
        air_viewer_pos,
        ray_dir,
        clear_sky,
        distance_to_terrain,
        dither,
        light_dither
    );
    if (result.transmittance < 1e-3 && r < troposphere_bottom()
        && length(air_viewer_pos + ray_dir * result.apparent_distance)
            < clouds_altocumulus_radius) {
        return result;
    }
#endif

#ifdef CLOUDS_CIRRUS
    CloudsResult result_ac = draw_altocumulus_clouds(
        air_viewer_pos,
        ray_dir,
        clear_sky,
        distance_to_terrain,
        dither
    );
    result = blend_layers(result, result_ac);
    if (result.transmittance < 1e-3 && r < clouds_cirrus_radius
        && length(air_viewer_pos + ray_dir * result.apparent_distance)
            < clouds_cirrus_radius) {
        return result;
    }

    CloudsResult result_ci = draw_cirrus_clouds(
        air_viewer_pos,
        ray_dir,
        clear_sky,
        distance_to_terrain,
        dither
    );
    result = blend_layers(result, result_ci);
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
