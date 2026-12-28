#ifndef INCLUDE_SKY_CLOUD_HORIZON
#define INCLUDE_SKY_CLOUD_HORIZON

// Compress the last few degrees of the low deck into a skirt below the
// horizon. Keep the real view direction for the atmospheric path and sky.
vec3 cloud_horizon_direction(vec3 dir, float base_height) {
    // At the horizon, aim for a base intersection around 35 km away.
    // A quadratic joins the unmodified ray with matching slope.
    float width = min(0.16, max(base_height, 0.0) * (4.0 / 35000.0));
    if (dir.y >= width || width <= 0.0 || dir.y <= -min(width, 0.07)) return dir;
    float mu = sqr(max(0.0, dir.y + width)) / (4.0 * width);
    return vec3(dir.xz * sqrt((1.0 - mu * mu) / (1.0 - dir.y * dir.y)), mu).xzy;
}

#endif
