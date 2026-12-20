#if !defined INCLUDE_SKY_CLOUDS_SAMPLING
#define INCLUDE_SKY_CLOUDS_SAMPLING

// Sample filtered clouds
vec4 read_clouds_and_aurora(vec2 uv, out float apparent_distance) {
#if defined WORLD_OVERWORLD
    // Soften clouds for new pixels
    float pixel_age
        = texelFetch(colortex12, ivec2(uv * view_res * taau_render_scale), 0).y;
    // Soften freshly disoccluded tiles while the checkerboard fills in; keep a
    // light footprint match while moving to suppress checkerboard stipple, then
    // settle to full native mip 0 once stationary Fibonacci accumulation kicks in.
    const float checkerboard_frames
        = float(CLOUDS_TEMPORAL_UPSCALING * CLOUDS_TEMPORAL_UPSCALING);
    const float moving_lod = 0.55 * log2(float(CLOUDS_TEMPORAL_UPSCALING));
    float settle = smoothstep(
        checkerboard_frames,
        max(checkerboard_frames * 4.0, 8.0),
        pixel_age
    );
    float still_settle = smoothstep(
        float(CLOUDS_ACCUMULATION_LIMIT),
        float(CLOUDS_ACCUMULATION_LIMIT) + 12.0,
        pixel_age
    );
    float target_lod = mix(moving_lod, 0.0, still_settle);
    float ld = mix(1.35, target_lod, settle);

    apparent_distance
        = min_of(textureGather(colortex12, uv * taau_render_scale, 0));
    vec4 result = textureLod(colortex11, uv * taau_render_scale, ld);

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
