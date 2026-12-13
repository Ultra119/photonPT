#if !defined INCLUDE_LIGHTING_CLOUD_SHADOW_PROJECTION
#define INCLUDE_LIGHTING_CLOUD_SHADOW_PROJECTION

const float cloud_shadow_extent = 2560.0 / CLOUDS_SCALE;
const float cloud_height_range = 16384.0;

vec2 project_cloud_shadow_offset(vec2 offset) {
    return 0.5 + 0.5 * offset / (1.0 + length(offset));
}

vec2 unproject_cloud_shadow_offset(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    return p / max(1.0 - length(p), eps);
}

float cloud_intercept_height(vec2 shadow) {
    return shadow.y * cloud_height_range / max(1.0 - shadow.x, 1.0 / 255.0);
}

#endif
