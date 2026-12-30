#ifndef INCLUDE_LIGHTING_RT_PATH_TRACE
#define INCLUDE_LIGHTING_RT_PATH_TRACE

#include "/include/utility/geometry.glsl"
#include "/include/utility/random.glsl"
#include "/include/sky/projection.glsl"
#include "voxel_dda.glsl"

#ifdef VOXEL_DDA_USE_SHADOWMAP
#include "/include/lighting/shadows/distortion.glsl"
#endif
#ifdef RTGI_EMITTER_SAMPLING
#include "rtgi_emitters.glsl"
#endif

const int rtgi_hit_none = 0;
const int rtgi_hit_voxel = 1;
const int rtgi_hit_volume_exit = 2;
const int rtgi_hit_distance_limit = 3;
const int rtgi_hit_invalid = 4;

vec3 sample_cosine_hemisphere(vec3 normal, vec2 u) {
    float r = sqrt(u.x);
    float phi = tau * u.y;
    vec3 local_dir = vec3(r * cos(phi), r * sin(phi), sqrt(1.0 - u.x));
    return normalize(build_orthonormal_basis(normal) * local_dir);
}

vec3 voxel_sun_visibility(usampler3D grid, vec3 origin, vec3 direction) {
    float reach = 32.0;
    float macro_visibility = 1.0;
    vec3 shadow_tint = vec3(1.0);
#ifdef VOXEL_DDA_USE_SHADOWMAP
    vec3 near_scene = voxel_to_scene_space(origin) + direction * 2.5;
    vec3 shadow_clip = project_ortho(shadowProjection, transform(shadowModelView, near_scene));
    if (all(lessThan(abs(shadow_clip), vec3(0.99)))) {
        vec3 screen = distort_shadow_space(shadow_clip) * 0.5 + 0.5;
        float depth_bias = 0.5 * abs(shadowProjection[2].z) * (SHADOW_DEPTH_SCALE * 0.5);
        macro_visibility = texture(shadowtex1, vec3(screen.xy, screen.z - depth_bias));
        if (macro_visibility < 0.01) {
            return vec3(0.0);
        }
#ifdef SHADOW_COLOR
        ivec2 shadow_size = textureSize(shadowtex0, 0);
        ivec2 shadow_texel = clamp(ivec2(screen.xy * vec2(shadow_size)), ivec2(0), shadow_size - 1);
        if (texelFetch(shadowtex0, shadow_texel, 0).x < screen.z - depth_bias) {
            vec4 sc4 = texelFetch(shadowcolor0, shadow_texel, 0);
            if (sc4.a < 0.5 && max_of(sc4.rgb) > eps) {
                shadow_tint = clamp(sc4.rgb * 4.0, vec3(0.0), vec3(1.0));
            }
        }
#endif
        reach = 4.5;
    }
#endif
    VoxelHit blocker = trace_voxel_visibility_compact(grid, origin, direction, reach);
    if (blocker.status != voxel_volume_exit && blocker.status != voxel_distance_limit) {
        return vec3(0.0);
    }
    // Prefer voxel glass transmittance within `reach` to avoid double-tinting;
    // fall back to shadowcolor0 for distant stained glass beyond `reach`.
    vec3 transmittance = any(lessThan(blocker.transmittance, vec3(0.999)))
        ? blocker.transmittance
        : shadow_tint;
    return macro_visibility * transmittance;
}

vec3 voxel_environment(
    sampler2D sky_map, vec3 direction, vec3 endpoint, float receiver_skylight
) {
    // The sky map models incoming radiance beyond the represented segment.
    // Smoothly suppress false underground sky leaks beneath shadow-map roofs
    // or low-angle exits below sea level without creating a sharp skylight==0
    // cut line across wide open cave entrances.
    float env_weight = 1.0;
#if defined WORLD_OVERWORLD
    float cave_mask = 1.0 - smoothstep(0.0, 3.0 / 15.0, receiver_skylight);
    if (cave_mask > 0.0) {
        vec3 exit_scene = voxel_to_scene_space(endpoint);
        float exit_world_y = exit_scene.y + cameraPosition.y;
        bool shadow_checked = false;
        bool under_roof = false;
#ifdef VOXEL_DDA_USE_SHADOWMAP
        vec3 shadow_clip = project_ortho(shadowProjection, transform(shadowModelView, exit_scene));
        if (all(lessThan(abs(shadow_clip), vec3(0.99)))) {
            shadow_checked = true;
            vec3 screen = distort_shadow_space(shadow_clip) * 0.5 + 0.5;
            float depth_bias = 0.5 * abs(shadowProjection[2].z) * (SHADOW_DEPTH_SCALE * 0.5);
            under_roof = texture(shadowtex1, vec3(screen.xy, screen.z - depth_bias)) < 0.01;
        }
#endif
        if (under_roof) {
            env_weight *= (1.0 - cave_mask);
        } else if (exit_world_y < SEA_LEVEL - 4.0) {
            // Unchecked underground exits or low-angle horizontal exits below
            // sea level cannot reach open sky, while steep upward rays through
            // an open cave hole (not under a roof) smoothly retain real sky.
            float upward_open = shadow_checked ? smoothstep(0.10, 0.40, direction.y) : 0.0;
            env_weight *= mix(1.0, upward_open, cave_mask);
        }
        if (env_weight <= 1e-4) {
            return vec3(0.0);
        }
    }
#endif
    vec3 sky = texture(sky_map, project_sky(direction)).rgb;
    sky = (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
#if defined WORLD_OVERWORLD
    // Soft-compress only extreme peaks above 4.5x dome average while preserving 99.5%+
    // of sky/horizon/cloud radiance untouched.
    vec3 dome_up = texelFetch(sky_map, ivec2(sky_map_res.x, sky_sh_up_row), 0).rgb;
    float dome_y = rtgi_finite(vec4(dome_up, 0.0))
        ? max(dot(max0(dome_up), luminance_weights), 0.15)
        : 0.5;
    float sky_y = dot(sky, luminance_weights);
    float sky_cap = 3.0 * dome_y;
    if (sky_y > sky_cap) {
        float excess = sky_y - sky_cap;
        float clamped_y = sky_cap + excess / (1.0 + excess / sky_cap);
        sky *= clamped_y / max(sky_y, 1e-5);
    }
    // Wire SKYLIGHT_I into traced sky GI and share the exact night sky dome
    // calibration with d0_sky_map.fsh so PT and L1 SH fallback stay locked.
    sky = apply_night_sky_grade(sky, time_midnight) * (SKYLIGHT_I * env_weight);
#endif
    return sky;
}

uint pt_pack_emitter_cell(ivec3 cell) {
    if (!is_inside_voxel_grid(cell)) {
        return 0u;
    }
    return (uint(cell.x) & 1023u) | ((uint(cell.y) & 255u) << 10u)
        | ((uint(cell.z) & 1023u) << 18u) | (1u << 30u);
}

ivec3 pt_unpack_emitter_cell(uint packed_cell) {
    if ((packed_cell & (1u << 30u)) == 0u) {
        return ivec3(-1);
    }
    return ivec3(
        int(packed_cell & 1023u),
        int((packed_cell >> 10u) & 255u),
        int((packed_cell >> 18u) & 1023u)
    );
}

struct PathTraceSample {
    f16vec3 direct_rgb;
    f16vec3 indirect_radiance;
    f16vec3 primary_transmittance;
    vec3 first_pos_or_dir;
    f16vec3 first_normal;
    f16 primary_distance;
    int hit_source;
    uint bounce_emitter_packed;
};

vec3 clamp_bounce_radiance(vec3 rad, int bounce) {
    if (RTGI_MAX_RADIANCE <= 0.0) {
        return rad;
    }
    // Progressive indirect luminance cap (path regularization) so rare bounce-2/3
    // outliers cannot hijack ReSTIR GI, while leaving direct light unconstrained.
    // Scale headroom in Overworld auto-exposure mode for 4x physical sun bounces.
#if defined WORLD_OVERWORLD && (POSTFX_MODE == POSTFX_MODE_MOVIE || AUTO_EXPOSURE != AUTO_EXPOSURE_OFF)
    float max_rad = RTGI_MAX_RADIANCE * 2.5;
#else
    float max_rad = RTGI_MAX_RADIANCE;
#endif
    float cap = bounce == 0 ? 0.30 * max_rad
              : bounce == 1 ? 0.18 * max_rad
                            : 0.08 * max_rad;
    float lum = dot(rad, luminance_weights);
    return lum > cap ? rad * (cap / lum) : rad;
}

// Traces one primary cosine-hemisphere path, splitting direct-emitter MIS
// (`direct_rgb`) from un-tinted first-bounce indirect radiance for ReSTIR GI.
PathTraceSample evaluate_path_trace(
    vec3 receiver, vec3 receiver_origin, vec3 receiver_normal, float receiver_skylight,
    usampler3D grid, sampler2D sky_map, vec3 direct_sun_color, vec3 light_direction,
    uint seed, vec2 primary_u, bool sample_emitters, bool receiver_two_sided, int max_bounces
) {
    PathTraceSample result = PathTraceSample(
        f16vec3(0.0), f16vec3(0.0), f16vec3(1.0), vec3(0.0), f16vec3(0.0), f16(-1.0), rtgi_hit_none, 0u
    );
    f16vec3 throughput = f16vec3(1.0);
    f16vec3 safe_sun_h = f16vec3(min(max0(direct_sun_color), vec3(65000.0)));
    vec3 origin = receiver_origin;
    f16vec3 normal = f16vec3(receiver_normal);
#if defined RTGI_EMITTER_SAMPLING && PT_BOUNCES <= 2
    // Bit 31: has_deferred_nee, Bit 30: can_witness, Bits 0..23: RGB8 albedo
    uint deferred_nee_packed = 0u;
#endif

    for (int b = 0; b < max_bounces; ++b) {
        vec2 u = b == 0 ? primary_u
                        : vec2(random_dimension(seed, 3 * b), random_dimension(seed, 3 * b + 1));
        vec3 hemi_normal = vec3(normal);
        if (b == 0 && receiver_two_sided
            && random_dimension(seed, 12) >= rtgi_leaf_front_prob) {
            hemi_normal = -hemi_normal;
        }
        vec3 direction = sample_cosine_hemisphere(hemi_normal, u);
        float reach = b == 0 ? rt_primary_max_distance : rt_bounce_max_distance;
        VoxelHit hit = trace_voxel_segment(grid, origin, direction, reach, voxel_ray_path);
        if (b == 0) {
            result.direct_rgb += f16vec3(min(max0(hit.passed_emission), vec3(65000.0)));
        } else {
            result.indirect_radiance += f16vec3(min(max0(clamp_bounce_radiance(hit.passed_emission * vec3(throughput), b)), vec3(65000.0)));
        }
        vec3 endpoint = origin + hit.distance * direction;

        if (hit.status != voxel_hit_surface) {
            if (hit.status == voxel_step_limit || hit.status == voxel_invalid_ray
                || (b == 0 && hit.status == voxel_inside_solid)) {
                result.hit_source = rtgi_hit_invalid;
            } else if (hit.status != voxel_inside_solid) {
                vec3 environment = voxel_environment(sky_map, direction, endpoint, receiver_skylight);
                if (b == 0) {
                    result.primary_transmittance = f16vec3(clamp01(hit.transmittance));
                    result.indirect_radiance = f16vec3(min(max0(environment), vec3(65000.0)));
                    result.first_pos_or_dir = direction;
                    result.hit_source = hit.status == voxel_volume_exit
                        ? rtgi_hit_volume_exit : rtgi_hit_distance_limit;
                } else {
#if defined WORLD_OVERWORLD
                    if (hit.status == voxel_distance_limit) {
                        // Bounce-1+ distance-limit exits rely on voxel_environment's
                        // roof/exit check plus a gentle non-zero skylight floor so
                        // cave-mouth bounce light does not shear at skylight == 0.
                        float sl = clamp01(receiver_skylight);
                        float sl_curve = sl * sl * sl * sqrt(sl);
                        environment *= mix(0.25 * smoothstep(0.15, 0.50, direction.y), 1.0, sl_curve);
                    }
#endif
                    result.indirect_radiance += f16vec3(min(max0(clamp_bounce_radiance(
                        environment * hit.transmittance * vec3(throughput), b
                    )), vec3(65000.0)));
                }
            }
            break;
        }

        if (b == 0) {
            result.hit_source = rtgi_hit_voxel;
            result.primary_distance = f16(min(length(endpoint - receiver), 65000.0));
            result.primary_transmittance = f16vec3(clamp01(hit.transmittance));
            result.first_pos_or_dir = endpoint;
            result.first_normal = f16vec3(hit.normal);
        }

        VoxelSample sample_data = unpack_voxel_data(hit.payload);
        VoxelMaterial material = get_voxel_material(
            sample_data.block_id, sample_data.color, sample_data.emitter_box
        );
        vec3 emission = material.emission;
        if (max_of(emission) > 0.0 && (hit.payload >> 31u) != 0u) {
            int hit_axis = abs(hit.normal.x) > 0.5 ? 0 : (abs(hit.normal.y) > 0.5 ? 1 : 2);
            ivec3 hit_nb = hit.cell;
            hit_nb[hit_axis] += hit.normal[hit_axis] > 0.0 ? 1 : -1;
            if (voxel_occludes_emitter_face(
                    grid, hit_nb, sample_data.block_id, hit_axis, hit.normal[hit_axis], sample_data.emitter_box)) {
                emission = vec3(0.0);
            }
        }
#ifdef RTGI_EMITTER_SAMPLING
        if (sample_emitters && max_of(emission) > 0.0
            && (b == 0 || hit.distance < rt_bounce_max_distance)) {
#ifdef RTGI_RESTIR_DI
            // Under decoupled 3-channel full-res Direct Blocklight, 100% of
            // bounce-0 direct emission from indexed emitters is evaluated in
            // Channel 3 (deferred3_h..j) so Indirect GI stays pure & smooth.
            if (b == 0 && emitter_index_member(hit.payload)) {
                emission = vec3(0.0);
            } else {
#endif
            bool ts_bounce = (b == 0) && receiver_two_sided;
            float light_pdf = primary_emitter_pdf(
                grid, hit, origin, ts_bounce ? vec3(0.0) : vec3(normal), direction, reach
            );
            if (light_pdf > 0.0) {
                float bsdf_pdf = rtgi_receiver_cos(vec3(normal), direction, ts_bounce) * rcp_pi;
                float mis_rays = b == 0 ? float(RTGI_RAY_COUNT) : 1.0;
                emission *= power_mis(mis_rays * bsdf_pdf, emitter_nee_mis_bias * light_pdf);
            }
#ifdef RTGI_RESTIR_DI
            }
#endif
        }
        if ((b >= 1 || !sample_emitters) && max_of(emission) > 0.0 && emitter_index_member(hit.payload)
            && result.bounce_emitter_packed == 0u) {
            result.bounce_emitter_packed = pt_pack_emitter_cell(hit.cell);
        }
#endif

        vec3 next_origin = endpoint + voxel_bounce_bias * hit.normal;
        vec3 sun = vec3(0.0);
        float sun_cosine = dot(hit.normal, light_direction);
        bool hit_foliage = sample_data.block_id == 5u;
        vec3 safe_sun_color = vec3(safe_sun_h);
        if ((sun_cosine > 0.0 || (hit_foliage && sun_cosine < 0.0))
            && max_of(safe_sun_color) > 0.0) {
            bool sun_trans = sun_cosine < 0.0;
            vec3 sun_origin = sun_trans
                ? (endpoint - voxel_bounce_bias * hit.normal)
                : next_origin;
            float eff_cos = sun_trans ? (0.38 * (-sun_cosine)) : sun_cosine;
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS && defined RTGI_CLOUD_SHADOWS
            float cloud_vis
                = get_cloud_shadows_fast(colortex8, voxel_to_scene_space(sun_origin));
#else
            const float cloud_vis = 1.0;
#endif
            if (cloud_vis > 0.005) {
                vec3 sun_ray_dir = light_direction;
#if INFO >= 3
                if (b == 0) {
                    float cloud_scatter = clamp01(1.0 - cloud_vis);
                    float sun_half_angle
                        = (radians(SUN_ANGULAR_RADIUS) + 0.14 * sqr(cloud_scatter))
                        * max(SHADOW_PENUMBRA_SCALE, 0.0);
                    if (sun_half_angle > 1e-4) {
                        float r_u = sqrt(random_dimension(seed, 16 + 2 * b));
                        float phi_u = tau * random_dimension(seed, 17 + 2 * b);
                        mat3 sun_basis = build_orthonormal_basis(light_direction);
                        float tan_r = tan(min(sun_half_angle, 0.35)) * r_u;
                        vec3 cand_dir = normalize(
                            light_direction
                            + tan_r * (cos(phi_u) * sun_basis[0] + sin(phi_u) * sun_basis[1])
                        );
                        if ((sun_trans ? -dot(hit.normal, cand_dir) : dot(hit.normal, cand_dir)) > 0.0) {
                            sun_ray_dir = cand_dir;
                        }
                    }
                }
#endif
                vec3 visibility
                    = voxel_sun_visibility(grid, sun_origin, sun_ray_dir) * cloud_vis;
                // Cap sunlight bounce boost so bright surfaces never exceed unit
                // reflectance in corners while dark stone/foliage keeps cave reach.
                float albedo_peak = max_of(material.albedo);
                float sun_boost = albedo_peak > 0.0
                    ? min(SUN_INDIRECT_BOOST, max(1.0, 0.92 / albedo_peak))
                    : 1.0;
                sun = material.albedo * safe_sun_color * visibility
                    * (sun_boost * rcp_pi * eff_cos);
            }
        }

        // Non-terminal bounce emitter NEE paired with BSDF MIS on the next bounce
        // to eliminate un-MIS'd emitter fireflies at PT_BOUNCES >= 2.
        vec3 bounce_emitter = vec3(0.0);
#ifdef RTGI_EMITTER_SAMPLING
        if (b < max_bounces - 1 && sample_emitters && max_of(material.albedo) > 0.0) {
#if PT_BOUNCES <= 2
            // On 2-bounce gameplay tiers, b == 0 is the only NEE bounce;
            // running it after the bounce loop avoids overlapping emitter-tree
            // + visibility DDA VGPRs with the main path loop (100% identical math).
            deferred_nee_packed = (1u << 31u)
                | ((result.bounce_emitter_packed == 0u ? 1u : 0u) << 30u)
                | (packUnorm4x8(vec4(clamp01(material.albedo), 0.0)) & 0x00FFFFFFu);
#else
            ivec3 b_cell;
            uint nee_seed = lowbias32(seed ^ (0x9e3779b9u + uint(b) * 0x85ebca6bu));
            vec4 b_sample = sample_direct_emitter_ex(
                grid, next_origin, hit.normal,
                nee_seed,
                1.0, rt_bounce_max_distance, b_cell
            );
            if (b_sample.a > 1.5) {
                bounce_emitter = clamp_bounce_radiance(material.albedo * b_sample.rgb, b);
                if (result.bounce_emitter_packed == 0u) {
                    result.bounce_emitter_packed = pt_pack_emitter_cell(b_cell);
                }
            }
#endif
        }
#endif

        if (b == 0) {
            if (sample_emitters) {
                // Keep primary MIS-weighted direct emission out of ReSTIR GI
                // so ReSTIR DI and ReSTIR GI remain cleanly separated and unbiased.
                result.direct_rgb += f16vec3(min(max0(emission * hit.transmittance), vec3(65000.0)));
                result.indirect_radiance += f16vec3(min(max0(sun + bounce_emitter), vec3(65000.0)));
            } else {
                result.indirect_radiance += f16vec3(min(max0(emission + sun + bounce_emitter), vec3(65000.0)));
            }
        } else {
            throughput *= f16vec3(clamp01(hit.transmittance));
            result.indirect_radiance += f16vec3(min(max0(clamp_bounce_radiance(
                (emission + sun + bounce_emitter) * vec3(throughput), b
            )), vec3(65000.0)));
        }
        if (b == max_bounces - 1) {
#ifdef RTGI_WORLD_CACHE
            // Query face-oriented world-space residual radiance cache (D_block +
            // D_indirect, excluding sun) for multi-bounce GI without double-counting.
            vec3 cached_d_gi;
            if (world_cache_query(world_cache_cell_from_voxel(hit.cell), hit.normal, cached_d_gi)) {
                vec3 safe_albedo = min(material.albedo, vec3(0.88));
                result.indirect_radiance += f16vec3(min(max0(safe_albedo * cached_d_gi * vec3(throughput)), vec3(65000.0)));
            }
#endif
            break;
        }

        throughput *= f16vec3(clamp01(material.albedo));
        if (max_of(vec3(throughput)) < 0.01) {
            break;
        }
        origin = next_origin;
        normal = f16vec3(hit.normal);
    }

#if defined RTGI_EMITTER_SAMPLING && PT_BOUNCES <= 2
    if ((deferred_nee_packed & (1u << 31u)) != 0u) {
        ivec3 b_cell;
        uint nee_seed = lowbias32(seed ^ 0x9e3779b9u);
        vec3 def_normal = vec3(result.first_normal);
        vec3 def_orig = result.first_pos_or_dir + voxel_bounce_bias * def_normal;
        vec4 b_sample = sample_direct_emitter_ex(
            grid, def_orig, def_normal,
            nee_seed, 1.0, rt_bounce_max_distance, b_cell
        );
        if (b_sample.a > 1.5) {
            vec3 def_albedo = unpackUnorm4x8(deferred_nee_packed & 0x00FFFFFFu).rgb;
            result.indirect_radiance += f16vec3(min(max0(clamp_bounce_radiance(def_albedo * b_sample.rgb, 0)), vec3(65000.0)));
            if ((deferred_nee_packed & (1u << 30u)) != 0u) {
                result.bounce_emitter_packed = pt_pack_emitter_cell(b_cell);
            }
        }
    }
#endif

    return result;
}

#endif
