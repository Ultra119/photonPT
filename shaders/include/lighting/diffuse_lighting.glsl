#if !defined INCLUDE_LIGHTING_DIFFUSE_LIGHTING
#define INCLUDE_LIGHTING_DIFFUSE_LIGHTING

#include "/include/lighting/bsdf.glsl"
#include "/include/lighting/colors/blocklight_color.glsl"
#include "/include/misc/end_lighting_fix.glsl"
#include "/include/sky/projection.glsl"
#include "/include/surface/material.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/phase_functions.glsl"


#if !defined WORLD_OVERWORLD
#undef CLOUD_SHADOWS
#endif

#if defined PROGRAM_DEFERRED4
#define DIFFUSE_USE_RTGI
uniform sampler2D rtgi_filtered_sampler;
uniform usampler2D rtgi_guide_even_sampler;
uniform usampler2D rtgi_guide_odd_sampler;
#include "/include/lighting/rt/rtgi_surface.glsl"
#include "/include/lighting/voxel/voxel_constants.glsl"
#endif

const float sss_density = 6.5;
const float sss_scale = 2.15 * SSS_INTENSITY;
const float night_vision_scale = 1.5;
#ifdef PT_REFLECTIONS
const float metal_diffuse_amount
    = 0.15; // Physical conductor diffuse floor under 360-deg PT reflections
#else
const float metal_diffuse_amount
    = 0.5; // Scales diffuse lighting on metals, ideally this would be zero but
           // purely specular metals don't play well with SSR
#endif

#if defined SHADOW_PCF || defined SHADOW_VPS
vec3 sss_approx(
    vec3 albedo,
    float sss_amount,
    float sheen_amount,
    float sss_depth,
    float LoV,
    float NoL,
    float shadow
) {
    // Transmittance-based SSS
    if (sss_amount < eps) {
        return vec3(0.0);
    }

    // get_diffuse_lighting() already multiplies by material.albedo, so keep
    // Beer-Lambert chromatic spread gentle (0.28) to avoid double-squaring
    // Rec.2020 foliage green into neon oversaturation while preserving natural
    // warm translucent canopy penetration.
    float albedo_peak = max(max_of(albedo), eps);
    vec3 norm_albedo = mix(vec3(0.65), clamp01(albedo / albedo_peak), 0.42);
    vec3 coeff = (1.0 - 0.58 * norm_albedo) * sss_density / sss_amount;

    float front_lit = clamp01(shadow * smoothstep(0.0, 0.35, NoL));
    float phase
        = mix(isotropic_phase, henyey_greenstein_phase(-LoV, 0.28), 0.22);

    vec3 transmittance = exp2(-coeff * sss_depth);
    float trans_luma = dot(transmittance, luminance_weights_rec2020);
    transmittance = mix(vec3(trans_luma), transmittance, 0.48);

    vec3 sss = sss_scale * phase * transmittance * dampen(sss_amount) * pi
        * mix(1.0, 0.20, front_lit);

#ifdef SSS_SHEEN
    vec3 sheen = (0.22 * SSS_INTENSITY) * rcp(max(albedo, vec3(0.12)))
        * transmittance * henyey_greenstein_phase(-LoV, 0.30)
        * linear_step(-0.6, 0.4, -LoV);
    sss += sheen * sheen_amount * mix(1.0, 0.4, front_lit * (1.0 - sheen_amount));
#endif

    return sss;
}
#else
vec3 sss_approx(
    vec3 albedo,
    float sss_amount,
    float sheen_amount,
    float sss_depth,
    float LoV,
    float NoL,
    float shadow
) {
    // Blur-based SSS
    float front_lit = clamp01(shadow * smoothstep(0.0, 0.35, NoL));
    float sss = 0.06 * sss_scale * pi * mix(1.0, 0.25, front_lit);
    vec3 sheen = 0.8 * rcp(albedo + eps) * henyey_greenstein_phase(-LoV, 0.5)
        * linear_step(-0.8, -0.2, -LoV) * shadow;

    return sss + sheen * sheen_amount;
}
#endif

vec3 rtgi_fallback_radiance(
    vec2 light_levels, vec3 flat_normal, float cloud_shadows, float sun_visibility
) {
    // Reuse the underlying lightmap falloff only where traced diffuse has no
    // compatible support (or for forward translucent callers). Keep the
    // fallback deterministic, unified across D4 and forward passes, and in E/pi units.
    float blocklight = light_levels.x;
    float falloff = pow8(blocklight) + 0.18 * sqr(blocklight) + 0.16 * dampen(blocklight);
    // blocklight_color already includes EMISSION_STRENGTH (blocklight_color.glsl).
    vec3 block = (rcp_pi * blocklight_scale * falloff) * blocklight_color;

    float sl = clamp01(light_levels.y);
    // Steeper skylight curve keeps open flat ground (sl = 1.0 -> 1.0) intact
    // while darkening under-forest canopies and cavities to match traced PT.
    float sky_vis = sl * sl * sl * sqrt(sl);

#if defined WORLD_OVERWORLD
#if defined PROGRAM_DEFERRED4
    vec3 sky_up = sky_fallback_color * SKYLIGHT_I;
    vec3 sky_sh = eval_sky_irradiance_sh(
        sky_fallback_color, sky_sh_side, sky_sh_x, sky_sh_z, flat_normal
    ) * SKYLIGHT_I;
#else
    vec3 raw_sky_up;
    vec3 sky_sh = sample_sky_irradiance_sh(colortex4, flat_normal, raw_sky_up) * SKYLIGHT_I;
    vec3 sky_up = raw_sky_up * SKYLIGHT_I;
#endif
    // Lower-hemisphere ground bounce complements upper-hemisphere L1 sky SH
    // with an exact cosine partition: 0 at +Y, 0.5 at walls, 1.0 at overhangs.
    // Gate sunlit ground bounce by local shadow visibility so shadowed cliffs
    // and canyons stay matched to traced PT instead of turning warm outside the clipmap.
    float ground_weight = 0.5 * (1.0 - clamp(flat_normal.y, -1.0, 1.0));
    float ground_sun_vis = mix(0.18 * sky_vis, 0.85, clamp01(sun_visibility));
    vec3 ground_bounce = 0.16 * (
        sky_up * 0.75
        + max0(light_color) * (ground_sun_vis * cloud_shadows * max0(light_dir.y) * rcp_pi)
    );
    vec3 environment = (sky_sh + ground_weight * ground_bounce) * sky_vis;
#elif defined WORLD_NETHER
    vec3 environment = ambient_color;
#else
#if defined PROGRAM_DEFERRED4
    vec3 sky_up = sky_fallback_color;
    vec3 sky_sh = eval_sky_irradiance_sh(
        sky_fallback_color, sky_sh_side, sky_sh_x, sky_sh_z, flat_normal
    );
#else
    vec3 sky_up;
    vec3 sky_sh = sample_sky_irradiance_sh(colortex4, flat_normal, sky_up);
#endif
    float ground_weight = 0.5 * (1.0 - clamp(flat_normal.y, -1.0, 1.0));
    vec3 environment = sky_sh + (0.12 * ground_weight) * sky_up;
#endif
    return block + environment;
}

vec3 rtgi_fallback_radiance(vec2 light_levels) {
    return rtgi_fallback_radiance(light_levels, vec3(0.0, 1.0, 0.0), 1.0, 1.0);
}

#ifdef DIFFUSE_USE_RTGI
#ifdef RTGI_WORLD_CACHE
vec3 sample_hand_world_cache(vec3 flat_normal, float skylight, vec3 fallback) {
    bool has_split = cameraPositionInt != ivec3(0) || cameraPositionFract != vec3(0.0);
    ivec3 cam_cell = has_split ? cameraPositionInt : ivec3(floor(cameraPosition));

    // Strictly world-axis-symmetric, camera-rotation-invariant 12-probe grid
    // around cam_cell (zero dependence on camera forward yaw/pitch so turning
    // the camera never teleports probes across blocks or snaps face brightness).
    //   0..1  : floor directly beneath player (+Y)
    //   2..5  : 4 cardinal floor neighbors (+Y)
    //   6..9  : 4 eye-level adjacent walls (+/-X, +/-Z inward)
    //   10..11: overhead ceiling (-Y)
    vec3 rad_sum = vec3(0.0);
    float w_sum = 0.0;
    float geom_w_sum = 0.0;
    float sky_aniso = smoothstep(0.10, 0.80, skylight);
    int n_probes = 12 + int(frameCounter < -1);
    for (int i = 0; i < n_probes; ++i) {
        ivec3 probe_offset;
        vec3 probe_normal;
        float dist_w;
        if (i < 2) {
            probe_offset = ivec3(0, i - 2, 0);
            probe_normal = vec3(0.0, 1.0, 0.0);
            dist_w = 1.0;
        } else if (i < 6) {
            int d = i - 2;
            int s = (d & 1) == 0 ? 1 : -1;
            bool is_x = (d & 2) == 0;
            probe_offset = is_x ? ivec3(s, -2, 0) : ivec3(0, -2, s);
            probe_normal = vec3(0.0, 1.0, 0.0);
            dist_w = 0.55;
        } else if (i < 10) {
            int d = i - 6;
            int s = (d & 1) == 0 ? 1 : -1;
            bool is_x = (d & 2) == 0;
            probe_offset = is_x ? ivec3(s, 0, 0) : ivec3(0, 0, s);
            probe_normal = is_x ? vec3(-float(s), 0.0, 0.0) : vec3(0.0, 0.0, -float(s));
            dist_w = 0.75;
        } else {
            probe_offset = ivec3(0, i - 9, 0);
            probe_normal = vec3(0.0, -1.0, 0.0);
            dist_w = 0.75;
        }
        vec3 rad;
        float age;
        if (world_cache_query_with_age(cam_cell + probe_offset, probe_normal, rad, age)) {
            float age_w = min(age * 0.25, 1.0);
            float nd = dot(flat_normal, probe_normal);
            float align = 0.45 + 0.55 * max0(nd);
            // Outdoors, upward +Y floor probes carry full zenith sky irradiance;
            // smoothly preserve hemisphere contrast on vertical/underside faces
            // while keeping indoor colored emitters isotropic.
            float hemi_scale = (probe_normal.y > 0.5)
                ? mix(1.0, 0.65 + 0.35 * clamp(nd, -1.0, 1.0), sky_aniso)
                : 1.0;
            float w = align * dist_w * age_w;
            rad_sum += (w * hemi_scale) * rad;
            w_sum += w;
            geom_w_sum += dist_w * age_w;
        }
    }
    if (w_sum <= 1e-4) {
        return fallback;
    }
    vec3 cached = rad_sum / w_sum;
    // Normal-independent confidence so all faces of a held block blend evenly
    // with zero angle-dependent jumps across yaw/pitch rotation.
    float conf = clamp01(geom_w_sum * 0.55);
    return mix(fallback, cached, conf);
}
#endif

float rtgi_upsample_weight(
    ivec2 tap, RtgiGrid grid, vec2 jitter, bool even, vec3 view_pos,
    vec3 normal, uint material, float footprint, float max_chord
) {
    if (!rtgi_in_bounds(tap, grid.gi_active)) {
        return 0.0;
    }

    uvec4 guide = even ? texelFetch(rtgi_guide_even_sampler, tap, 0)
                       : texelFetch(rtgi_guide_odd_sampler, tap, 0);
    vec3 tap_view;
    if (!rtgi_guide_matches(guide, material)
        || !rtgi_view_from_guide(guide, grid.full_size, jitter, gbufferProjection, tap_view)) {
        return 0.0;
    }
    vec3 tap_normal = mat3(gbufferModelView) * rtgi_guide_normal(guide);
    if (rtgi_is_foliage(material)) {
        return rtgi_foliage_weight(tap_view - view_pos, normal, tap_normal, material, 0.75);
    }
    return rtgi_geometry_weight(tap_view - view_pos, normal, tap_normal, footprint, max_chord);
}

vec3 sample_rtgi_diffuse(
    ivec2 pixel, ivec2 full_size, vec3 view_pos, vec3 scene_pos,
    vec3 flat_normal, uint material, uint kind, vec2 light_levels,
    float cloud_shadows, float sun_visibility,
    bool need_occlusion, out float contact_occlusion
) {
    contact_occlusion = 1.0;
    vec3 fallback = rtgi_fallback_radiance(light_levels, flat_normal, cloud_shadows, sun_visibility);
    if (kind == rtgi_hand) {
#ifdef RTGI_WORLD_CACHE
        return sample_hand_world_cache(flat_normal, light_levels.y, fallback);
#else
        return fallback;
#endif
    }
    if (kind != rtgi_world || !rtgi_finite(vec4(scene_pos, view_pos.z)) || view_pos.z >= 0.0) {
        return fallback;
    }

    vec3 local = scene_to_voxel_space(scene_pos);
    vec3 edge = min(local, rt_voxel_size_f - local);
    float fade_xz = clamp(0.10 * rt_voxel_size_f.x, 12.0, 24.0);
    float fade_y = min(12.0, 0.25 * rt_voxel_size_f.y);
    float coverage = smoothstep(0.0, fade_xz, min(edge.x, edge.z))
        * smoothstep(0.0, fade_y, edge.y);
    RtgiGrid grid = rtgi_grid(full_size, textureSize(rtgi_filtered_sampler, 0));
    if (coverage <= 0.0 || !rtgi_in_bounds(pixel, grid.full_active)
        || any(equal(grid.gi_active, ivec2(0)))) {
        return fallback;
    }

    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 normal = mat3(gbufferModelView) * flat_normal;
    float footprint = rtgi_view_footprint(-view_pos.z, grid.gi_active, gbufferProjection);
    float grazing = max(abs(dot(normal, normalize(view_pos))), 0.02);
    float max_chord = min(6.0, 0.05 + 2.5 * footprint / grazing);
    bool even = (frameCounter & 1) == 0;

#if RTGI_RESOLUTION == 2
    float weight = rtgi_upsample_weight(pixel, grid, jitter, even, view_pos,
                                        normal, material, footprint, max_chord);
    if (weight > 0.0) {
        vec4 sample_value = texelFetch(rtgi_filtered_sampler, pixel, 0);
        if (sample_value.a >= 0.0) {
            return mix(fallback, sample_value.rgb, coverage);
        }
    }
#if defined RTGI_WORLD_CACHE && defined INCLUDE_UTILITY_CAMERA_MOTION
    ivec3 wc_cell = ivec3(floor(local - 0.02 * flat_normal));
    vec3 cached_rad;
    float cache_age;
    if (is_inside_voxel_grid(wc_cell)
        && world_cache_query_with_age(world_cache_cell_from_voxel(wc_cell),
                                      flat_normal, cached_rad, cache_age)
        && rtgi_finite(vec4(cached_rad, cache_age))) {
        return mix(fallback, cached_rad, coverage);
    }
#endif
#else
    vec2 center = vec2(pixel) + 0.5;
    ivec2 base;
    vec2 fraction;
    rtgi_footprint(center, grid, base, fraction);

    vec3 sum = vec3(0.0);
    float sum_weight = 0.0;
#if RTGI_RESOLUTION == 1
    float occ_sum = 0.0;
    float occ_weight = 0.0;
    bool fuse_occ = need_occlusion && RT_AO_STRENGTH > 0.0;
#endif
    int bi_n = 4 + int(frameCounter < -1);
    for (int k = 0; k < bi_n; ++k) {
        ivec2 offset = ivec2(k & 1, k >> 1);
        ivec2 tap = base + offset;
        float weight = rtgi_bilinear_weight(offset, fraction);
        if (weight <= 0.0) {
            continue;
        }
        weight *= rtgi_upsample_weight(tap, grid, jitter, even, view_pos,
                                       normal, material, footprint, max_chord);
        if (weight > 0.0) {
            vec4 sample_value = texelFetch(rtgi_filtered_sampler, tap, 0);
            if (sample_value.a >= 0.0) {
                sum += weight * sample_value.rgb;
                sum_weight += weight;
            }
#if RTGI_RESOLUTION == 1
            if (fuse_occ) {
                occ_sum += weight * texelFetch(colortex6, tap, 0).r;
                occ_weight += weight;
            }
#endif
        }
    }
    if (sum_weight > 1e-4) {
#if RTGI_RESOLUTION == 1
        if (fuse_occ && occ_weight > 1e-4) {
            contact_occlusion = occ_sum / occ_weight;
        }
#endif
        return mix(fallback, sum / sum_weight, coverage);
    }

    // A thin receiver may have no compatible anchor in the primary four.
    // Try the nearby independent anchors with the same plane and chord gates.
    ivec2 cell = rtgi_cell(pixel, grid);
    vec3 nearest = fallback;
    float best_score = 0.0;
    int fb_n = 9 + int(frameCounter < -1);
    for (int k = 0; k < fb_n; ++k) {
        int x = (k % 3) - 1;
        int y = (k / 3) - 1;
        ivec2 tap = cell + ivec2(x, y);
        ivec2 offset = tap - base;
        if (all(greaterThanEqual(offset, ivec2(0))) && all(lessThanEqual(offset, ivec2(1)))
            && rtgi_bilinear_weight(offset, fraction) > 0.0) {
            continue;
        }
        float weight = rtgi_upsample_weight(tap, grid, jitter, even, view_pos,
                                            normal, material, footprint, max_chord);
        if (weight <= 0.0) {
            continue;
        }
        vec2 delta = vec2(rtgi_anchor(tap, grid) - pixel);
        float score = weight / (1.0 + dot(delta, delta));
        if (score > best_score) {
            vec4 sample_value = texelFetch(rtgi_filtered_sampler, tap, 0);
            if (sample_value.a >= 0.0) {
                nearest = sample_value.rgb;
                best_score = score;
#if RTGI_RESOLUTION == 1
                if (fuse_occ) {
                    contact_occlusion = texelFetch(colortex6, tap, 0).r;
                }
#endif
            }
        }
    }
#if defined RTGI_WORLD_CACHE && defined INCLUDE_UTILITY_CAMERA_MOTION
    // Thin grazing walls (~180 deg) can miss every half-res anchor; fall back
    // to the traced 3D world radiance cache instead of bright unoccluded sky SH.
    if (best_score <= 0.0) {
        ivec3 wc_cell = ivec3(floor(local - 0.02 * flat_normal));
        vec3 cached_rad;
        float cache_age;
        if (is_inside_voxel_grid(wc_cell)
            && world_cache_query_with_age(world_cache_cell_from_voxel(wc_cell),
                                          flat_normal, cached_rad, cache_age)
            && rtgi_finite(vec4(cached_rad, cache_age))) {
            nearest = cached_rad;
        }
    }
#endif
    return mix(fallback, nearest, coverage);
#endif
    return fallback;
}
#endif


vec3 get_diffuse_lighting(
    Material material,
    vec3 scene_pos,
    vec3 normal,
    vec3 flat_normal,
    vec3 bent_normal,
    vec3 shadows,
    vec2 light_levels,
    float ao,
    float sss_depth,
#ifdef CLOUD_SHADOWS
    float cloud_shadows,
#endif
    float shadow_distance_fade,
    float NoL,
    float NoV,
    float NoH,
    float LoV,
    vec3 indirect_radiance
) {
#if defined PROGRAM_GBUFFERS_WATER
    // Small optimization, don't calculate diffuse lighting when albedo and
    // emission are both 0 (eg water)
    if (max_of(material.albedo) < eps && max_of(material.emission) < eps) {
        return vec3(0.0);
    }
#endif

    vec3 direct_lighting = vec3(0.0);

    // Arbitrary directional shading to make faces easier to distinguish
    float directional_lighting
        = (0.9 + 0.1 * normal.x) * (0.8 + 0.2 * abs(flat_normal.y));

    // Negative SSS depth => SSS blocked by occluder (SSRT SSS)
    bool sss_blocked = sss_depth < 0.0 || light_levels.y < 0.1;
    sss_depth = max0(sss_depth);

#if defined WORLD_OVERWORLD || defined WORLD_END

    // Sunlight/moonlight

#ifndef NO_SHADOW_MAP
    vec3 diffuse = vec3(
        lift(max0(NoL), 0.25)
        * (1.0 - 0.20 * material.sss_amount)
    );

    vec3 sss = sss_approx(
                   material.albedo,
                   material.sss_amount,
                   material.sheen_amount,
                   mix(sss_depth, 0.0, shadow_distance_fade),
                   LoV,
                   NoL,
                   shadows.x
               )
        * float(!sss_blocked);

    // Adjust SSS outside of shadow distance
    // RT contact AO may soften distant direct SSS, but never supplies an
    // ambient irradiance term.
    sss *= mix(1.0, ao * (clamp01(NoL) * 0.8 + 0.2), clamp01(shadow_distance_fade));

#if defined SHADOW_PCF || defined SHADOW_VPS
    // Add SSS and diffuse
    direct_lighting += diffuse * shadows + sss;
#else
    // Blend SSS and diffuse
    direct_lighting += mix(diffuse, sss, material.sss_amount) * shadows;
#endif
#else
    // Simple shading for passes without shadow-map sampling (e.g. Voxy translucents).
    // Keep the direct terminator aligned with the main path; indirect sky/ground
    // lighting is supplied by rtgi_fallback_radiance() so no +0.4 floor is added.
    vec3 diffuse = vec3(
        lift(max0(NoL), 0.25)
        * (1.0 - 0.20 * material.sss_amount)
    );
    vec3 sss = (0.08 * sss_scale * pi
        + 0.5 * material.sheen_amount * rcp(material.albedo + eps)
            * henyey_greenstein_phase(-LoV, 0.5)
            * linear_step(-0.8, -0.2, -LoV))
        * material.sss_amount * float(!sss_blocked);

    direct_lighting += (diffuse + max0(sss)) * shadows;
#endif

    direct_lighting *= light_color;

#ifdef CLOUD_SHADOWS
    direct_lighting *= cloud_shadows;
#endif
#endif

#if defined WORLD_OVERWORLD
    // Cave/indoor ambient
    direct_lighting += 0.25 * CAVE_LIGHTING_I * directional_lighting * ao
        * (1.0 - light_levels.y * light_levels.y)
        * (1.0 - 0.7 * darknessFactor);
    direct_lighting += nightVision * night_vision_scale * directional_lighting * ao;
#endif

#if defined PROGRAM_DEFERRED4 && defined WORLD_OVERWORLD
    // Gentle overhead skylight transmission through translucent foliage so
    // shaded tree backsides and undersides stay smooth like stock Photon
    // without extra ray traces (naturally masked out indoors by light_levels.y).
    // Keep contact AO out of indirect foliage fill so rtgi_world and rtgi_lod match.
    if (material.sss_amount > eps) {
        vec3 foliage_sky_fill = sky_fallback_color
            * (0.26 * SKYLIGHT_I * material.sss_amount * sqr(light_levels.y));
        indirect_radiance = mix(
            indirect_radiance,
            max(indirect_radiance, foliage_sky_fill),
            0.50 * material.sss_amount
        );
    }
#endif

    // The raster term is irradiance, and RTGI already includes the diffuse 1/pi.
    // Outgoing surface emission Le is already tinted in linear Rec.2020 and
    // must not be multiplied by diffuse albedo or metallic attenuation again.
    vec3 outgoing_emission = max0(material.emission) * (emission_scale * rcp_pi);
    vec3 final_diffuse = (max0(direct_lighting) * rcp_pi + indirect_radiance)
        * material.albedo * mix(1.0, metal_diffuse_amount, material.metalness);
    return conserve_diffuse_energy(final_diffuse, material.f0, NoV)
        + outgoing_emission;
}

// Forward callers have no opaque RTGI receiver and use the shared coverage fallback.
vec3 get_diffuse_lighting(
    Material material,
    vec3 scene_pos,
    vec3 normal,
    vec3 flat_normal,
    vec3 bent_normal,
    vec3 shadows,
    vec2 light_levels,
    float ao,
    float sss_depth,
#ifdef CLOUD_SHADOWS
    float cloud_shadows,
#endif
    float shadow_distance_fade,
    float NoL,
    float NoV,
    float NoH,
    float LoV
) {
    return get_diffuse_lighting(
        material,
        scene_pos,
        normal,
        flat_normal,
        bent_normal,
        shadows,
        light_levels,
        ao,
        sss_depth,
#ifdef CLOUD_SHADOWS
        cloud_shadows,
#endif
        shadow_distance_fade,
        NoL,
        NoV,
        NoH,
        LoV,
        rtgi_fallback_radiance(
            light_levels,
            flat_normal,
#ifdef CLOUD_SHADOWS
            cloud_shadows,
#else
            1.0,
#endif
            max_of(shadows)
        ) * RTGI_INTENSITY
    );
}

#ifdef DIFFUSE_USE_RTGI
#undef DIFFUSE_USE_RTGI
#endif

#endif // INCLUDE_LIGHTING_DIFFUSE_LIGHTING
