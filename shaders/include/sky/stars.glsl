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
    float min_sigma,
    float max_sigma,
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

    // Safe jitter inside [0.36, 0.64] guarantees Gaussian PSF cutoff (<= 0.35) never clips cell walls
    vec2 center = mix(vec2(0.36), vec2(0.64), h0.yz);
    float dist = length(f - center);

    // Power-law stellar magnitude distribution: few bright stars, many crisp pinpoints
    float mag_u = clamp01(1.0 - h0.x / max(density, 1e-4));
    float lum = mix(0.05, 1.0, pow(mag_u, 4.5)) * brightness_scale * STARS_INTENSITY;
    float star_sigma = mix(min_sigma, max_sigma, pow(mag_u, 2.2));

    // Nyquist-stable Gaussian PSF (sigma >= 0.54 px -> < 2% flux variation across pixel
    // centers/corners, eliminating sub-pixel strobe/shimmer during smooth camera pans).
    float px_cells = px_rad * grid_scale * (4.0 / pi);
    float sigma_eff = max(star_sigma, 0.54 * px_cells);
    float cutoff = min(2.4 * sigma_eff, 0.35);
    if (dist >= cutoff) {
        return vec3(0.0);
    }

    float r_norm = dist / max(sigma_eff, 1e-4);
    float edge_fade = 1.0 - smoothstep(0.70 * cutoff, cutoff, dist);
    float psf = exp(-0.5 * r_norm * r_norm) * edge_fade;
    // Conserve visual star energy when Nyquist floor widens a sub-pixel star
#if defined PROGRAM_DEFERRED0
    float aa_norm = clamp(sqr(star_sigma / max(sigma_eff, 1e-4)), 0.03, 1.0);
#else
    float aa_norm = clamp(sqr(star_sigma / max(sigma_eff, 1e-4)), 0.25, 1.0);
#endif

    vec4 h1 = hash4(key + vec3(31.7, 19.3, 7.1));
    // Realistic stellar temperature spectrum (3600 K warm K/M -> 11000 K blue-white B/A)
    float temp = mix(3600.0, 11000.0, h1.x * h1.x * 0.75 + h1.x * 0.25);
    vec3 color = blackbody(temp);

    // Subtle atmospheric scintillation (gentler at zenith, livelier near horizon)
    float twinkle_speed = mix(1.4, 3.4, h1.y);
    float twinkle_amp = mix(0.08, 0.24, h1.z) * (0.55 + 0.75 * horizon_scint);
    float twinkle = 1.0 - twinkle_amp * sin(frameTimeCounter * twinkle_speed + tau * h1.w);

    return color * (lum * psf * aa_norm * twinkle);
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
#if defined PROGRAM_DEFERRED0
    // Coarser reflection-scale starfield for colortex4 so bright constellations
    // stay crisp in water & mirrors without sub-pixel noise in the sky dome.
    float d0 = clamp(0.10 * cov, 0.0, 0.35);
    vec3 stars = eval_pinpoint_star_layer(
        star_uv, face_id, 64.0, d0, px_rad, 1.35, 0.09, 0.16, horizon_scint, 1.0
    );
    return stars * night_stars;
#else
    float d0 = clamp(0.14 * cov, 0.0, 0.50);
    float d1 = clamp((0.24 * cov + 0.38 * sqr(clamp01(galaxy_luminance * 3.0))), 0.0, 0.68);

    vec3 stars = eval_pinpoint_star_layer(
        star_uv, face_id, 180.0, d0, px_rad, 1.25, 0.055, 0.115, horizon_scint, 1.0
    );
    stars += eval_pinpoint_star_layer(
        star_uv, face_id, 270.0, d1, px_rad, 0.38, 0.065, 0.105, horizon_scint, 53.0
    );
    return stars * night_stars;
#endif
#else
    float cov = clamp(STARS_COVERAGE, 0.0, 2.0);
#if defined PROGRAM_DEFERRED0
    vec3 stars = eval_pinpoint_star_layer(
        star_uv, face_id, 68.0, clamp(0.07 * cov, 0.0, 0.30), px_rad,
        1.15, 0.09, 0.16, horizon_scint, 1.0
    );
    return stars;
#else
    vec3 stars = eval_pinpoint_star_layer(
        star_uv, face_id, 195.0, clamp(0.08 * cov, 0.0, 0.40), px_rad,
        1.05, 0.055, 0.105, horizon_scint, 1.0
    );
    stars += eval_pinpoint_star_layer(
        star_uv, face_id, 285.0, clamp(0.14 * cov, 0.0, 0.50), px_rad,
        0.32, 0.065, 0.095, horizon_scint, 53.0
    );
    return stars;
#endif
#endif
}

#endif // INCLUDE_SKY_STARS
