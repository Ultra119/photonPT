#ifndef INCLUDE_LIGHTING_PT_REFLECTIONS
#define INCLUDE_LIGHTING_PT_REFLECTIONS

// Full-Res 2-Bounce Path-Traced Textured Voxel Specular Reflections library.
// Reuses the active PT stack:
//   - voxel_sampler + voxel_shape_sampler (cubes, slabs, stairs, doors, emitter AABBs)
//   - bufferObject.7 (persistent World-Space Face Cache + exact 3-bit D4 orientation)
//   - customTexture.block_atlas (live 4096x4096 Minecraft block texture atlas)
//   - bufferObject.1 (persistent WorldCache GI)
//   - bufferObject.4 (rtgi_emitter_index octree NEE on cold/unvisited walls)
//   - shadowtex1 + shadowcolor0 (direct sun + colored stained-glass shadows)
//   - 2nd specular bounce (mirror-in-mirror) when hitting metals/gems/obsidian/ice

#include "/include/utility/bicubic.glsl"
#include "/include/utility/color.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/sky/projection.glsl"
#include "/include/lighting/bsdf.glsl"
#include "/include/lighting/rt/voxel_dda.glsl"
#include "/include/lighting/voxel/voxel_face_cache.glsl"

#ifdef RTGI_WORLD_CACHE
#define RTGI_WORLD_CACHE_READONLY
#include "/include/lighting/rt/rtgi_world_cache.glsl"
#endif

#if defined RTGI_EMITTER_SAMPLING && !defined PT_REFL_WATER_FAST
#include "/include/lighting/rt/rtgi_emitters.glsl"
#endif

#if defined WORLD_OVERWORLD || defined WORLD_END
#include "/include/lighting/shadows/distortion.glsl"
#endif

const float pt_refl_sky_distance = 256.0;

bool pt_refl_is_cutout(uint block_id, uint shape_class) {
    return shape_class == VOXEL_SHAPE_PLANT
        || block_id == 5u
        || block_id == 14u
        || block_id == 15u
        || (block_id >= 2u && block_id <= 4u)
        || block_id == 31u
        || block_id == 58u
        || block_id == 102u
        || block_id == 126u
        || block_id == 127u;
}

// Sample textured linear Rec.2020 albedo (and raw sRGB + alpha) for a voxel hit
// from block_atlas using bufferObject.7's per-face UV rect, tint, and D4 orient.
vec3 pt_refl_sample_atlas_albedo(
    ivec3 voxel_cell,
    uint block_id,
    uint shape_class,
    vec3 hit_voxel,
    vec3 hit_normal,
    float ray_dist,
    float roughness,
    vec3 fallback_albedo,
    out vec3 out_tex_srgb,
    out bool is_textured,
    out float out_tex_alpha,
    out uint out_pbr_meta
) {
    is_textured = false;
    out_tex_srgb = vec3(1.0);
    out_tex_alpha = 1.0;
    out_pbr_meta = 0u;
#ifdef VOXEL_FACE_CACHE_ACTIVE
    bool is_plant = (shape_class == VOXEL_SHAPE_PLANT);
    bool is_iso_cutout = voxel_face_is_isotropic_cutout(block_id, shape_class);
    uint hit_face = voxel_face_from_normal(hit_normal);
    uint cache_face = is_iso_cutout ? 0u : hit_face;
    ivec3 world_cell = voxel_face_world_cell_from_voxel(voxel_cell);
    VoxelFaceEntry entry;
    bool found = voxel_face_cache_query(world_cell, cache_face, entry);
    if (!found && !is_iso_cutout && block_id == 102u) {
        found = voxel_face_cache_query(world_cell, hit_face ^ 1u, entry);
    }
    if (found) {
        out_pbr_meta = entry.pbr_meta;
        if (entry.has_atlas_uv) {
            vec3 hit_local = clamp(hit_voxel - vec3(voxel_cell), vec3(0.0), vec3(1.0));
            vec2 atlas_uv;
            if (is_plant) {
                float u = clamp01((hit_local.x - 0.146447) * 1.4142136);
                float v = clamp01(1.0 - hit_local.y);
                vec2 inset = entry.tile_extent_uv * 0.015625;
                atlas_uv = entry.tile_min_uv
                    + clamp(vec2(u, v) * entry.tile_extent_uv, inset, max(entry.tile_extent_uv - inset, vec2(0.0)));
            } else {
                uint orient = is_iso_cutout ? 0u : entry.uv_orient;
                atlas_uv = voxel_face_map_uv(
                    hit_local, hit_face, orient, entry.tile_min_uv, entry.tile_extent_uv
                );
            }
            vec2 atlas_dim = vec2(textureSize(block_atlas, 0));
            float tile_px = max(min_of(entry.tile_extent_uv * atlas_dim), 8.0);
            float rough_cone = max(roughness - 0.025, 0.0);
            float block_footprint = max(ray_dist * 0.0025, ray_dist * rough_cone * 0.28);
            float raw_mip = clamp(log2(max(block_footprint * tile_px, 1.0)), 0.0, 4.0);
            bool cutout = pt_refl_is_cutout(block_id, shape_class);
            float mip = cutout ? min(raw_mip, 0.5) : raw_mip;
            vec4 tex_s = textureLod(block_atlas, atlas_uv, mip);
            if (!any(isnan(tex_s)) && !any(isinf(tex_s))) {
                is_textured = true;
                out_tex_alpha = tex_s.a;
                if (tex_s.a > 0.08) {
                    vec3 srgb_tinted = clamp01(tex_s.rgb * entry.tint_srgb);
                    vec3 lin709 = srgb_eotf_inv(srgb_tinted);
                    out_tex_srgb = srgb_tinted;
                    return max0(lin709 * rec709_to_working_color);
                }
                if (block_id == 5u) {
                    return fallback_albedo * 0.55;
                }
            }
        }
    }
#endif
    return fallback_albedo;
}

// Direct-view specular emitter radiance matched 1:1 to raster outgoing_emission
// (omitting diffuse PT's small-box area_scale boost up to 48x).
vec3 pt_refl_emitter_radiance(uint block_id) {
    if (!voxel_emitter_id(block_id)) {
        return vec3(0.0);
    }
    uint palette_id = emitter_palette_id(block_id);
    float level = (block_id == voxel_magma_block_id)
        ? 3.0
        : voxel_light_level(palette_id - 32u);
    vec3 color = max0(get_voxel_light_color(palette_id) * rec709_to_rec2020);
    float coverage = emitter_coverage_scale(block_id);
    return color * (voxel_emission_anchor * 0.42 * EMISSION_STRENGTH * voxel_light_response(level) * coverage);
}

// Direct sun/moon visibility with optional SHADOW_COLOR stained-glass tint.
vec3 pt_refl_sun_visibility(vec3 hit_scene) {
#if defined WORLD_OVERWORLD || defined WORLD_END
    vec3 shadow_clip = project_ortho(shadowProjection, transform(shadowModelView, hit_scene));
    if (all(lessThan(abs(shadow_clip), vec3(0.99)))) {
        vec3 screen = distort_shadow_space(shadow_clip) * 0.5 + 0.5;
        float depth_bias = 0.75 * abs(shadowProjection[2].z) * (SHADOW_DEPTH_SCALE * 0.5);
        float vis = texture(shadowtex1, vec3(screen.xy, screen.z - depth_bias));
        if (vis < 0.01) {
            return vec3(0.0);
        }
        vec3 tint = vec3(1.0);
#ifdef SHADOW_COLOR
        ivec2 shadow_size = textureSize(shadowtex0, 0);
        ivec2 shadow_texel = clamp(ivec2(screen.xy * vec2(shadow_size)), ivec2(0), shadow_size - 1);
        if (texelFetch(shadowtex0, shadow_texel, 0).x < screen.z - depth_bias) {
            vec4 sc4 = texelFetch(shadowcolor0, shadow_texel, 0);
            if (sc4.a < 0.5 && max_of(sc4.rgb) > eps) {
                tint = clamp(sc4.rgb * 4.0, vec3(0.0), vec3(1.0));
            }
        }
#endif
        return vis * tint;
    }
    return vec3(1.0);
#else
    return vec3(0.0);
#endif
}

// Sky/environment fallback for reflection rays exiting open air (or underwater
// scattering when the camera is submerged). Uses the same physical roof/cave
// guard as path_trace.glsl::voxel_environment() so indoor mirrors looking out
// windows, doorways, or overhangs reflect full sky while sealed giant caves
// (> max_dist) under shadow-map roofs stay leak-free.
vec3 pt_refl_sky_fallback(vec3 ray_dir, vec3 endpoint_voxel, float receiver_skylight) {
#if defined WORLD_OVERWORLD
    if (isEyeInWater == 1) {
        const vec3 abs_c = vec3(
            WATER_ABSORPTION_R_UNDERWATER,
            WATER_ABSORPTION_G_UNDERWATER,
            WATER_ABSORPTION_B_UNDERWATER
        ) * rec709_to_working_color;
        const vec3 ext_c = abs_c + vec3(WATER_SCATTERING_UNDERWATER);
        vec3 s_alb = vec3(WATER_SCATTERING_UNDERWATER) / max(ext_c, vec3(eps));
        vec3 amb = max0(texelFetch(colortex4, ivec2(191, 2), 0).rgb * pi);
        float grazing = clamp01(1.0 + ray_dir.y);
        vec3 uw = amb * (s_alb * (0.30 + 0.95 * sqr(grazing)) * max(receiver_skylight, 0.15) * isotropic_phase);
        return (!any(isnan(uw)) && !any(isinf(uw))) ? max0(uw) : vec3(0.0);
    }

    float env_weight = 1.0;
    float cave_mask = 1.0 - smoothstep(0.0, 3.0 / 15.0, receiver_skylight);
    if (cave_mask > 0.0) {
        vec3 exit_scene = voxel_to_scene_space(endpoint_voxel);
        float exit_world_y = exit_scene.y + cameraPosition.y;
        bool shadow_checked = false;
        bool under_roof = false;
        vec3 shadow_clip = project_ortho(shadowProjection, transform(shadowModelView, exit_scene));
        if (all(lessThan(abs(shadow_clip), vec3(0.99)))) {
            shadow_checked = true;
            vec3 screen = distort_shadow_space(shadow_clip) * 0.5 + 0.5;
            float depth_bias = 0.5 * abs(shadowProjection[2].z) * (SHADOW_DEPTH_SCALE * 0.5);
            under_roof = texture(shadowtex1, vec3(screen.xy, screen.z - depth_bias)) < 0.01;
        }
        if (under_roof) {
            env_weight *= (1.0 - cave_mask);
        } else if (exit_world_y < SEA_LEVEL - 4.0) {
            float upward_open = shadow_checked ? smoothstep(0.10, 0.40, ray_dir.y) : 0.0;
            env_weight *= mix(1.0, upward_open, cave_mask);
        }
        if (env_weight <= 1e-4) {
            return vec3(0.0);
        }
    }
    vec3 sky = bicubic_filter(colortex4, project_sky(ray_dir)).rgb;
    sky = (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
    return sky * env_weight;
#else
    vec3 sky = texture(colortex4, project_sky(ray_dir)).rgb;
    return (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
#endif
}

// Lightweight distance aerial perspective / fog on reflected surface hits so
// distant reflected walls blend naturally in rain, underwater, and the Nether.
vec3 pt_refl_apply_hit_fog(vec3 rad, float dist, float receiver_skylight) {
#if defined WORLD_OVERWORLD
    if (isEyeInWater == 1) {
        const vec3 abs_c = vec3(
            WATER_ABSORPTION_R_UNDERWATER,
            WATER_ABSORPTION_G_UNDERWATER,
            WATER_ABSORPTION_B_UNDERWATER
        ) * rec709_to_working_color;
        const vec3 ext_c = abs_c + vec3(WATER_SCATTERING_UNDERWATER);
        vec3 trans = exp(-ext_c * dist);
        vec3 amb = max0(texelFetch(colortex4, ivec2(191, 2), 0).rgb * pi);
        vec3 s_alb = vec3(WATER_SCATTERING_UNDERWATER) / max(ext_c, vec3(eps));
        vec3 uw_in = amb * (s_alb * max(receiver_skylight, 0.15) * isotropic_phase);
        return rad * trans + uw_in * (vec3(1.0) - trans);
    }
#ifndef PT_REFL_EXTERNAL_OVERWORLD_FOG
    float fog_dens = (0.00045 + 0.0045 * rainStrength * biome_may_rain) * OVERWORLD_FOG_INTENSITY;
    float trans = exp(-fog_dens * dist);
    if (trans < 0.998 && receiver_skylight > 0.15) {
        vec3 fog_amb = max0(texelFetch(colortex4, ivec2(191, 2), 0).rgb) * receiver_skylight;
        return mix(fog_amb, rad, trans);
    }
#endif
    return rad;
#elif defined WORLD_NETHER
    float trans = exp(-0.0055 * NETHER_FOG_INTENSITY * dist);
    vec3 fog_amb = max0(texelFetch(colortex4, ivec2(191, 1), 0).rgb) * 0.82;
    return mix(fog_amb, rad, trans);
#else
    float trans = exp(-0.0018 * dist);
    vec3 fog_amb = max0(texelFetch(colortex4, ivec2(191, 1), 0).rgb) * 0.15;
    return mix(fog_amb, rad, trans);
#endif
}

// Shade a resolved voxel hit with textured block_atlas, WorldCache GI,
// shadowtex1+SHADOW_COLOR sun, and emitters. Rare cold-wall octree emitter NEE
// is deferred via out_nee_* so sample_direct_emitter_ex() runs in lockstep
// AFTER the 2-bounce loop exits (eliminating live-range overlap with DDA).
vec3 pt_refl_shade_surface(
    VoxelHit hit,
    VoxelSample sample_data,
    vec3 hit_voxel,
    vec3 hit_normal,
    vec3 albedo,
    vec3 tex_srgb,
    bool is_textured,
    uint pbr_meta,
    vec3 sun_light_dir,
    float receiver_skylight,
    bool allow_nee,
    out uint out_nee_normal_p,
    out uvec2 out_nee_weight_p
) {
    out_nee_normal_p = 0u;
    out_nee_weight_p = uvec2(0u);

    bool has_pbr = (pbr_meta & (1u << 9u)) != 0u;

    // Texture-masked specular emitter radiance (plus U1 exact LabPBR/OldPBR emission).
    vec3 emission = pt_refl_emitter_radiance(sample_data.block_id);
    if (max_of(emission) > 0.0) {
        if ((hit.payload >> 31u) != 0u) {
            int hit_axis = abs(hit_normal.x) > 0.5 ? 0 : (abs(hit_normal.y) > 0.5 ? 1 : 2);
            ivec3 hit_nb = hit.cell;
            hit_nb[hit_axis] += hit_normal[hit_axis] > 0.0 ? 1 : -1;
            if (voxel_occludes_emitter_face(
                    voxel_sampler, hit_nb, sample_data.block_id, hit_axis,
                    hit_normal[hit_axis], sample_data.emitter_box)) {
                emission = vec3(0.0);
            }
        }
        if (is_textured && max_of(emission) > 0.0) {
            float tex_peak = max_of(tex_srgb);
            float em_mask = smoothstep(0.18, 0.58, tex_peak);
            float tex_lum = dot(albedo, luminance_weights);
            vec3 tex_tint = clamp(albedo / max(tex_lum, 0.20), vec3(0.45), vec3(1.55));
            emission *= em_mask * mix(vec3(1.0), tex_tint, 0.55);
        }
    } else if (has_pbr) {
        uint pbr_e4 = (pbr_meta >> 5u) & 0xFu;
        if (pbr_e4 > 0u) {
            emission = albedo * (float(pbr_e4) * (1.0 / 15.0) * voxel_emission_anchor * 0.42 * EMISSION_STRENGTH);
        }
    }

    // Metallic blocks (vanilla metals/copper + U1 LabPBR/OldPBR metals) keep
    // darker diffuse (specular energy comes from the 2nd mirror-in-mirror bounce).
    bool is_hit_metal = has_pbr
        ? (((pbr_meta >> 4u) & 1u) != 0u)
        : (sample_data.block_id == 12u || sample_data.block_id == 18u
            || sample_data.block_id == 27u || sample_data.block_id == 28u);
    float diff_scale = is_hit_metal ? (allow_nee ? 0.25 : 0.50) : 1.0;

    // Indirect GI from persistent WorldCache (converged, noise-free D_block + D_indirect).
    vec3 indirect_irrad = vec3(0.0);
    bool wc_hit = false;
    float wc_age = 0.0;
#ifdef RTGI_WORLD_CACHE
#ifdef PT_REFL_WATER_FAST
    wc_hit = world_cache_query_with_age(
        world_cache_cell_from_voxel(hit.cell), hit_normal, indirect_irrad, wc_age
    );
#else
    wc_hit = world_cache_query_bilinear(hit_voxel, hit_normal, indirect_irrad, wc_age);
    if (!wc_hit) {
        wc_hit = world_cache_query_with_age(
            world_cache_cell_from_voxel(hit.cell), hit_normal, indirect_irrad, wc_age
        );
    }
#endif
    if (wc_hit) {
        indirect_irrad *= RTGI_INTENSITY;
    }
#endif

    // Defer PT octree emitter NEE (bufferObject.4) when WorldCache is cold/unvisited.
    // Gate Overworld outdoor sky ambient fallback by receiver_skylight so dark
    // caves and sealed interiors never inject fake sky light onto cold cells.
    if (!wc_hit || wc_age < 2.0) {
#if defined WORLD_OVERWORLD
        float sky_amb_gate = smoothstep(0.05, 0.45, receiver_skylight);
#else
        const float sky_amb_gate = 1.0;
#endif
        vec3 fallback_amb = texelFetch(colortex4, ivec2(191, 2), 0).rgb * (pi * sky_amb_gate);
        fallback_amb = (!any(isnan(fallback_amb)) && !any(isinf(fallback_amb)))
            ? max0(fallback_amb) : vec3(0.0);
        vec3 fallback_gi = fallback_amb * 0.18;
#if defined RTGI_EMITTER_SAMPLING && !defined PT_REFL_WATER_FAST
        float nee_blend = wc_hit ? (1.0 - clamp01(wc_age * 0.5)) : 1.0;
        if (allow_nee && nee_blend > 1e-3 && has_voxel_emitters()) {
            out_nee_normal_p = packUnorm2x16(clamp01(encode_unit_vector(hit_normal)));
            vec3 nee_w = albedo * hit.transmittance * (diff_scale * nee_blend);
            out_nee_weight_p = uvec2(packHalf2x16(nee_w.rg), packHalf2x16(vec2(nee_w.b, 1.0)));
        }
#endif
        if (!wc_hit) {
            vec3 bl_col = vec3(1.0, 0.66, 0.34) * rec709_to_working_color;
            indirect_irrad = fallback_gi + bl_col * (sqr(sample_data.block_light) * 0.25);
        } else {
            indirect_irrad = mix(fallback_gi, indirect_irrad, clamp01(wc_age * 0.5));
        }
    }

    vec3 total_rad = emission + albedo * indirect_irrad * diff_scale;

    // Direct sun/moon lighting with colored stained-glass shadow tint
    // (evaluated after emission/indirect_irrad die to shorten VGPR live ranges).
#if defined WORLD_OVERWORLD || defined WORLD_END
    vec3 direct_sun_color = texelFetch(colortex4, ivec2(191, 0), 0).rgb;
    vec3 safe_sun = (!any(isnan(direct_sun_color)) && !any(isinf(direct_sun_color)))
        ? max0(direct_sun_color) : vec3(0.0);
    float NoL = dot(hit_normal, sun_light_dir);
    bool hit_foliage = sample_data.block_id == 5u
        || sample_data.block_id == 14u
        || (sample_data.block_id >= 2u && sample_data.block_id <= 4u)
        || sample_data.block_id == 15u;
    if ((NoL > 1e-3 || (hit_foliage && NoL < -1e-3)) && max_of(safe_sun) > 1e-4) {
        float eff_cos = NoL > 0.0 ? NoL : (0.38 * (-NoL));
        vec3 hit_scene = voxel_to_scene_space(hit_voxel) + hit_normal * 0.08;
#if defined WORLD_OVERWORLD && defined CLOUD_SHADOWS
        float cloud_vis = get_cloud_shadows_fast(colortex8, hit_scene);
#else
        const float cloud_vis = 1.0;
#endif
        if (cloud_vis > 0.005) {
            vec3 shadow_vis = pt_refl_sun_visibility(hit_scene);
            total_rad += albedo * (safe_sun * shadow_vis * (cloud_vis * eff_cos * rcp_pi * diff_scale));
        }
    }
#endif

    return total_rad;
}

// Trace one Path-Traced specular reflection ray with a single flat loop
// handling alpha-cutout continuation (leaves, vines, X-cross grass/flowers,
// grates, roots) and 2nd mirror-in-mirror specular bounce (single DDA, single
// atlas fetch, and single shading call site for minimal VGPR & I-cache cost),
// plus lockstep post-loop cold-wall emitter NEE.
vec3 pt_refl_trace(
    vec3 origin_voxel,
    vec3 ray_dir,
    float max_dist,
    float roughness,
    vec3 sun_light_dir,
    float receiver_skylight,
    uint texel_p,
    out float hit_dist
) {
    uvec2 accum_hd_p = uvec2(packHalf2x16(vec2(0.0)), packHalf2x16(vec2(0.0, pt_refl_sky_distance)));
    uvec2 tp_p = uvec2(packHalf2x16(vec2(1.0)), packHalf2x16(vec2(1.0, 0.0)));
    vec3 cur_origin = origin_voxel;
    vec3 cur_dir = ray_dir;

    uint defer_nee_normal_p = 0u;
    uvec2 defer_nee_weight_p = uvec2(0u);

    int bounce = 0;
    int cutout_skips = 0;
    float rem_dist = max_dist;
    float seg_dist = 0.0;

    int max_iters = 5 + int(frameCounter < -1);
    for (int iter = 0; iter < max_iters; ++iter) {
        VoxelHit hit = trace_voxel_segment(
            voxel_sampler, cur_origin, cur_dir, rem_dist, voxel_ray_specular
        );
        vec3 accum = vec3(unpackHalf2x16(accum_hd_p.x), unpackHalf2x16(accum_hd_p.y).x);
        float hd = unpackHalf2x16(accum_hd_p.y).y;
        vec3 throughput = vec3(unpackHalf2x16(tp_p.x), unpackHalf2x16(tp_p.y).x);

        if (hit.status != voxel_hit_surface) {
            vec3 exit_voxel = cur_origin + cur_dir * hit.distance;
            vec3 env = pt_refl_sky_fallback(cur_dir, exit_voxel, receiver_skylight);
            accum += throughput * (env * hit.transmittance + hit.passed_emission);
            accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                               packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
            break;
        }

        vec3 hit_voxel = cur_origin + cur_dir * hit.distance;
        vec3 hit_normal = dot(hit.normal, hit.normal) > 0.5 ? hit.normal : -cur_dir;
        VoxelSample sample_data = unpack_voxel_data(hit.payload);
        VoxelMaterial vmat = get_voxel_material(
            sample_data.block_id, sample_data.color, sample_data.emitter_box
        );

        float total_seg_dist = seg_dist + hit.distance;
        float cur_rough = (bounce == 0) ? roughness : max(roughness, 0.08);
        vec3 tex_srgb = vec3(1.0);
        bool is_textured = false;
        float tex_alpha = 1.0;
        uint hit_pbr = 0u;
        vec3 hit_albedo = pt_refl_sample_atlas_albedo(
            hit.cell, sample_data.block_id, sample_data.shape_class,
            hit_voxel, hit_normal, total_seg_dist, cur_rough, vmat.albedo,
            tex_srgb, is_textured, tex_alpha, hit_pbr
        );

        // Alpha-cutout pass-through: transparent gaps in leaves, vines, X-cross
        // grass/flowers, grates, and roots let the reflection ray continue.
        // Also skip through untextured non-solid plants/decals until loaded so
        // unvisited grass blades never punch black 1x1 boxes in reflections.
        bool is_thin_untextured_plant = !is_textured
            && (sample_data.shape_class == VOXEL_SHAPE_PLANT
                || (sample_data.block_id >= 2u && sample_data.block_id <= 4u)
                || sample_data.block_id == 14u
                || sample_data.block_id == 15u
                || sample_data.block_id == 58u
                || sample_data.block_id == 102u
                || sample_data.block_id == 127u);
        if ((is_thin_untextured_plant
                || (pt_refl_is_cutout(sample_data.block_id, sample_data.shape_class)
                    && is_textured && tex_alpha < 0.45))
            && cutout_skips < 3) {
            float step_eps = (sample_data.shape_class == VOXEL_SHAPE_PLANT) ? 0.015 : 0.025;
            float adv = hit.distance + step_eps;
            accum += throughput * hit.passed_emission;
            throughput *= hit.transmittance;
            rem_dist -= adv;
            seg_dist += adv;
            cur_origin = hit_voxel + cur_dir * step_eps;
            if (rem_dist <= 0.05
                || any(lessThan(cur_origin, vec3(0.0)))
                || any(greaterThanEqual(cur_origin, rt_voxel_size_f))) {
                vec3 env = pt_refl_sky_fallback(cur_dir, hit_voxel, receiver_skylight);
                accum += throughput * env;
                accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                                   packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
                break;
            }
            accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                               packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
            tp_p = uvec2(packHalf2x16(throughput.rg), packHalf2x16(vec2(throughput.b, 0.0)));
            ++cutout_skips;
            continue;
        }

        if (bounce == 0) {
            hd = max(total_seg_dist, 0.05);
        }

        uint hit_bid = sample_data.block_id;
        // Skip reflecting untextured/unloaded solid blocks until the player
        // loads their face cache status (keeps occlusion so caves never leak
        // sky, while eliminating flat colorless blocks & fake light in the dark).
        if (!is_textured) {
            if (!voxel_emitter_id(hit_bid)) {
                accum += throughput * max0(hit.passed_emission);
                accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                                   packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
                break;
            }
            // Keep physical colored emitter glow, zero out untextured diffuse albedo.
            hit_albedo = vec3(0.0);
        }

        uint b_nee_norm_p;
        uvec2 b_nee_w_p;
        vec3 surf_rad = pt_refl_shade_surface(
            hit, sample_data, hit_voxel, hit_normal,
            hit_albedo, tex_srgb, is_textured, hit_pbr,
            sun_light_dir, receiver_skylight,
            bounce == 0 && total_seg_dist <= rt_primary_max_distance,
            b_nee_norm_p, b_nee_w_p
        );
        if (bounce == 0) {
            // Reuse cur_origin for both 2nd bounce and post-loop cold-wall NEE
            // (cur_origin is never modified on bounce == 1 -> saves 3 live VGPRs).
            cur_origin = hit_voxel + hit_normal * 0.04;
            if (b_nee_w_p.y != 0u) {
                defer_nee_normal_p = b_nee_norm_p;
                defer_nee_weight_p = b_nee_w_p;
            }
        }
        vec3 bounce_rad = pt_refl_apply_hit_fog(
            surf_rad * hit.transmittance + hit.passed_emission,
            total_seg_dist,
            receiver_skylight
        );
        accum += throughput * max0(bounce_rad);
        accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                           packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));

        // Continue to 2nd specular bounce (mirror-in-mirror) when primary ray
        // hits a reflective block (vanilla metals/gems/obsidian/ice OR any U1
        // LabPBR/OldPBR smooth/metallic block) within 24 blocks.
#if defined PT_REFL_WATER_FAST || !defined PT_REFL_SECOND_BOUNCE
        break;
#else
        bool hit_has_pbr = (hit_pbr & (1u << 9u)) != 0u;
        bool b2_metal = hit_has_pbr
            ? (((hit_pbr >> 4u) & 1u) != 0u)
            : (hit_bid == 12u || hit_bid == 18u || hit_bid == 27u || hit_bid == 28u);
        float hit_rough = hit_has_pbr
            ? (float(hit_pbr & 0xFu) * (1.0 / 15.0))
            : ((b2_metal || hit_bid == 8u || hit_bid == 11u || hit_bid == 13u) ? 0.14 : 0.85);
        float b2_rough_w = 1.0 - smoothstep(0.16, 0.42, hit_rough);
        bool glossy_hit = (bounce == 0)
            && b2_rough_w > 0.05
            && total_seg_dist < 24.0
            && roughness < 0.22;
        if (!glossy_hit) {
            break;
        }

        if (any(lessThan(cur_origin, vec3(0.0)))
            || any(greaterThanEqual(cur_origin, rt_voxel_size_f))) {
            break;
        }

        float NoV2 = clamp01(dot(hit_normal, -cur_dir));
        vec3 f2 = b2_metal
            ? fresnel_schlick(NoV2, max(hit_albedo, vec3(0.16)))
            : fresnel_dielectric(NoV2, hit_bid == 13u ? 0.08 : 0.045);
        throughput *= hit.transmittance * f2 * (b2_rough_w * (b2_metal ? 0.90 : 0.78));
        tp_p = uvec2(packHalf2x16(throughput.rg), packHalf2x16(vec2(throughput.b, 0.0)));
        cur_dir = reflect(cur_dir, hit_normal);
        bounce = 1;
        cutout_skips = 0;
        rem_dist = 24.0;
        seg_dist = 0.0;
#endif
    }

    vec3 accum_out = vec3(unpackHalf2x16(accum_hd_p.x), unpackHalf2x16(accum_hd_p.y).x);
    hit_dist = unpackHalf2x16(accum_hd_p.y).y;

#if defined RTGI_EMITTER_SAMPLING && !defined PT_REFL_WATER_FAST
    if (defer_nee_weight_p.y != 0u) {
        vec3 nee_n = decode_unit_vector(unpackUnorm2x16(defer_nee_normal_p));
        vec3 nee_w = vec3(
            unpackHalf2x16(defer_nee_weight_p.x),
            unpackHalf2x16(defer_nee_weight_p.y).x
        );
        uint seed = lowbias32(texel_p)
            ^ lowbias32(uint(frameCounter) * 0x9e3779b9u + 0xc2b2ae35u);
        ivec3 b_cell;
        vec4 nee_s = sample_direct_emitter_ex(
            voxel_sampler, cur_origin, nee_n, seed, 1.0, 24.0, b_cell
        );
        if (nee_s.a > 1.5 && !any(isnan(nee_s.rgb)) && !any(isinf(nee_s.rgb))) {
            accum_out += nee_w * min(max0(nee_s.rgb), vec3(8.0));
        }
    }
#endif

    return (!any(isnan(accum_out)) && !any(isinf(accum_out))) ? max0(accum_out) : vec3(0.0);
}

#endif // INCLUDE_LIGHTING_PT_REFLECTIONS
