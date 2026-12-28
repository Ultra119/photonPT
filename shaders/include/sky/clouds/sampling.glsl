#if !defined INCLUDE_SKY_CLOUDS_SAMPLING
#define INCLUDE_SKY_CLOUDS_SAMPLING

#ifdef PROGRAM_DEFERRED4
#include "air_blur.glsl"
#endif

// Sample filtered clouds
vec4 read_clouds_and_aurora(vec2 uv, out float apparent_distance, bool sky_pixel) {
#if defined WORLD_OVERWORLD
    // Soften clouds for new pixels
    float pixel_age
        = texelFetch(colortex12, ivec2(uv * view_res * taau_render_scale), 0).y;
    // Only gently soften freshly disoccluded frame-0 pixels while checkerboard
    // refills; keep mip 0 crisp during motion and stationary viewing.
    const float checkerboard_frames
        = float(CLOUDS_TEMPORAL_UPSCALING * CLOUDS_TEMPORAL_UPSCALING);
    float settle = smoothstep(0.0, checkerboard_frames, pixel_age);
    float ld = mix(0.45, 0.0, settle);

    apparent_distance
        = min_of(textureGather(colortex12, uv * taau_render_scale, 0));
    vec4 result = textureLod(colortex11, uv * taau_render_scale, ld);
#ifdef PROGRAM_DEFERRED4
    if (sky_pixel) {
        result = cloud_air_blur(colortex11, colortex12, uv * taau_render_scale,
            vec2(taau_render_scale), apparent_distance * CLOUDS_SCALE, CLOUDS_SCALE, result);
    }
#endif

    if (LIGHTNING_FLASH_UNIFORM > 0.01) {
        float ambient_scattering
            = texture(colortex12, uv * taau_render_scale).z;
        result.xyz += LIGHTNING_FLASH_UNIFORM * lightning_flash_intensity
            * ambient_scattering;
    }

    result.xyz *= clamp01(1.0 - blindness - darknessFactor);

    return result;
#else
    return vec4(0.0, 0.0, 0.0, 1.0);
#endif
}

#endif // INCLUDE_SKY_CLOUDS_SAMPLING
