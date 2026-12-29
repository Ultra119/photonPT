#if !defined INCLUDE_SKY_STARS
#define INCLUDE_SKY_STARS

// Crisp, equal-angle cubemap pinpoint starfield (zero polar stretching, zero
// blurry 2x2 square grid blobs, anti-aliased against fwidth(ray_dir)).

vec3 eval_pinpoint_star_layer(
    vec2 star_uv,
    float face_id,
    float grid_scale,
    float density,
    float px_rad,
    float brightness_scale,
    float min_r,
    float max_r,
    float horizon_scint,
    float seed_offset
) {
    vec2 g = star_uv * grid_scale;
    vec2 cell = floor(g);
    vec2 f = fract(g);

    // Independent 4D hashes per cell on this cube face
    vec3 key = vec3(cell, face_id * 17.3 + seed_offset);
    vec4 h0 = hash4(key);
    if (h0.x > density) {
        return vec3(0.0);
    }

    // Safe jitter inside [0.28, 0.72] guarantees pinpoint disc never clips cell walls
    vec2 center = mix(vec2(0.28), vec2(0.72), h0.yz);
    float dist = length(f - center);

    // Power-law stellar magnitude distribution: few bright stars, many crisp pinpoints
    float mag_u = clamp01(1.0 - h0.x / max(density, 1e-4));
    float lum = mix(0.05, 1.0, pow(mag_u, 4.5)) * brightness_scale * STARS_INTENSITY;
    float star_r = mix(min_r, max_r, pow(mag_u, 2.2));

    // Seam-free anti-aliased angular footprint from continuous sphere derivative
    float px_cells = px_rad * grid_scale * (4.0 / pi);
    float r_eff = max(star_r, 0.55 * px_cells);
    if (dist >= r_eff) {
        return vec3(0.0);
    }

    float disc = 1.0 - smoothstep(0.0, r_eff, dist);
    disc = disc * disc;
    // Conserve visual star energy when sub-pixel AA widens the disc
    float aa_norm = clamp(sqr(star_r / max(r_eff, 1e-4)), 0.20, 1.0);

    vec4 h1 = hash4(key + vec3(31.7, 19.3, 7.1));
    // Realistic stellar temperature spectrum (3600 K warm K/M -> 11000 K blue-white B/A)
    float temp = mix(3600.0, 11000.0, h1.x * h1.x * 0.75 + h1.x * 0.25);
    vec3 color = blackbody(temp);

    // Subtle atmospheric scintillation (gentler at zenith, livelier near horizon)
    float twinkle_speed = mix(1.4, 3.4, h1.y);
    float twinkle_amp = mix(0.10, 0.28, h1.z) * (0.55 + 0.75 * horizon_scint);
    float twinkle = 1.0 - twinkle_amp * sin(frameTimeCounter * twinkle_speed + tau * h1.w);

    return color * (lum * disc * aa_norm * twinkle);
}

vec3 draw_stars(vec3 ray_dir, float galaxy_luminance) {
#if defined WORLD_OVERWORLD
    // Reveal stars cleanly as twilight deepens after sunset
    float night_stars = smoothstep(0.01, 0.16, -sun_dir.y);
    if (night_stars <= 0.0) {
        return vec3(0.0);
    }
    float horizon_scint = 1.0 - smoothstep(0.05, 0.55, max0(ray_dir.y));
#else
    const float night_stars = 1.0;
    const float horizon_scint = 0.3;
#endif

    // Equal-angle 6-face cubemap projection: uniform pinpoint star size across the sky
    vec3 ad = abs(ray_dir);
    vec2 face_uv;
    float face_id;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        face_uv = ray_dir.yz / max(ad.x, 1e-5);
        face_id = ray_dir.x > 0.0 ? 0.0 : 1.0;
    } else if (ad.y >= ad.z) {
        face_uv = ray_dir.xz / max(ad.y, 1e-5);
        face_id = ray_dir.y > 0.0 ? 2.0 : 3.0;
    } else {
        face_uv = ray_dir.xy / max(ad.z, 1e-5);
        face_id = ray_dir.z > 0.0 ? 4.0 : 5.0;
    }
    vec2 star_uv = atan(face_uv) * (4.0 / pi);

    // Continuous sphere-space pixel footprint (zero derivative spike at cube seams)
    float px_rad = max(
        (length(dFdx(ray_dir)) + length(dFdy(ray_dir))) * 0.5,
        0.0007
    );

#if defined WORLD_OVERWORLD
    float cov = clamp(STARS_COVERAGE, 0.0, 2.0);
    float d0 = clamp(0.11 * cov, 0.0, 0.45);
    float d1 = clamp((0.18 * cov + 0.35 * sqr(clamp01(galaxy_luminance * 3.0))), 0.0, 0.65);

    vec3 stars = eval_pinpoint_star_layer(
        star_uv, face_id, 210.0, d0, px_rad, 1.35, 0.11, 0.23, horizon_scint, 1.0
    );
    stars += eval_pinpoint_star_layer(
        star_uv, face_id, 380.0, d1, px_rad, 0.42, 0.12, 0.20, horizon_scint, 53.0
    );
    return stars * night_stars;
#else
    float cov = clamp(STARS_COVERAGE, 0.0, 2.0);
    vec3 stars = eval_pinpoint_star_layer(
        star_uv, face_id, 230.0, clamp(0.06 * cov, 0.0, 0.35), px_rad,
        1.10, 0.11, 0.21, horizon_scint, 1.0
    );
    stars += eval_pinpoint_star_layer(
        star_uv, face_id, 400.0, clamp(0.10 * cov, 0.0, 0.45), px_rad,
        0.35, 0.12, 0.19, horizon_scint, 53.0
    );
    return stars;
#endif
}

#endif // INCLUDE_SKY_STARS
