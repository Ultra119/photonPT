#ifndef INCLUDE_SKY_CLOUDS_AIR_BLUR
#define INCLUDE_SKY_CLOUDS_AIR_BLUR

// Cloud history stores distance in blocks and saturates at 60k. The last
// bin includes empty sky, so reject taps from sharper foreground clouds.
vec4 cloud_air_blur(
    sampler2D radiance, sampler2D metadata, vec2 uv, vec2 active_scale,
    float distance_m, float meters_per_block, vec4 center
) {
    vec2 size = vec2(textureSize(radiance, 0));
    float radius = clamp((distance_m - 8000.0) * 0.0001, 0.0, 7.0);
    radius *= size.y * active_scale.y / 1080.0;
    if (radius <= 0.0) return center;

    vec2 lo = 0.5 / size;
    vec2 hi = active_scale - lo;
    vec4 sum = center * 3.0;
    float total = 3.0;
    // Two concentric rings. Apply identical weights to premultiplied
    // scattering and transmission before compositing over the atmosphere.
    vec2 offset = vec2(0.42, 0.0);
    for (int i = 0; i < 12; ++i) {
        if (i == 4) offset = vec2(0.9238795, 0.3826834);
        vec2 p = clamp(uv + offset * radius / size, lo, hi);
        float d = texelFetch(metadata, ivec2(p * size), 0).x * meters_per_block;
        float w = (i < 4 ? 2.0 : 1.0) * smoothstep(8000.0, max(8001.0, distance_m), d);
        sum += w * textureLod(radiance, p, 0.0);
        total += w;
        offset = i < 4 ? vec2(-offset.y, offset.x)
            : (offset + vec2(-offset.y, offset.x)) * 0.70710678;
    }
    return sum / total;
}

#endif
