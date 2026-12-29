#ifndef INCLUDE_SKY_CLOUD_HORIZON
#define INCLUDE_SKY_CLOUD_HORIZON

// Compress only the lowest few degrees of the low deck into a shallow skirt
// below the horizon so distant (~60-70 km) cloud bases meet flat ground around
// 16 chunks without pulling closer clouds down onto the horizon. Keep the real
// view direction for the atmospheric path and sky.
const float cloud_horizon_target_dist = 70000.0;
const float cloud_horizon_max_width = 0.10;
const float cloud_horizon_skirt = 0.028;

vec3 cloud_horizon_direction(vec3 dir, float base_height) {
    // At the horizon, aim for a base intersection around ~58-64 km away.
    // A quadratic joins the unmodified ray with matching slope at dir.y = width.
    float width = min(
        cloud_horizon_max_width,
        max(base_height, 0.0) * (4.0 / cloud_horizon_target_dist)
    );
    if (dir.y >= width || width <= 0.0 || dir.y <= -min(width, cloud_horizon_skirt)) return dir;
    float mu = sqr(max(0.0, dir.y + width)) / (4.0 * width);
    return vec3(dir.xz * sqrt((1.0 - mu * mu) / (1.0 - dir.y * dir.y)), mu).xzy;
}

#endif
