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

#ifdef RTGI_EMITTER_SAMPLING
#include "/include/lighting/rt/rtgi_emitters.glsl"
#endif

#if defined WORLD_OVERWORLD || defined WORLD_END
#include "/include/lighting/shadows/distortion.glsl"
#endif

const float pt_refl_sky_distance = 256.0;

// Sample textured linear Rec.2020 albedo (and raw sRGB) for a voxel hit from
// block_atlas using bufferObject.7's per-face UV rect, tint, and D4 orientation.
vec3 pt_refl_sample_atlas_albedo(
    ivec3 voxel_cell,
    vec3 hit_voxel,
    vec3 hit_normal,
    float ray_dist,
    float roughness,
    vec3 fallback_albedo,
    out vec3 out_tex_srgb,
    out bool is_textured
) {
    is_textured = false;
    out_tex_srgb = vec3(1.0);
#ifdef VOXEL_FACE_CACHE_ACTIVE
    uint face = voxel_face_from_normal(hit_normal);
    ivec3 world_cell = voxel_face_world_cell_from_voxel(voxel_cell);
    VoxelFaceEntry entry;
    if (voxel_face_cache_query(world_cell, face, entry) && entry.has_atlas_uv) {
        vec3 hit_local = clamp(hit_voxel - vec3(voxel_cell), vec3(0.0), vec3(1.0));
        vec2 atlas_uv = voxel_face_map_uv(
            hit_local, face, entry.uv_orient, entry.tile_min_uv, entry.tile_extent_uv
        );
        vec2 atlas_dim = vec2(textureSize(block_atlas, 0));
        float tile_px = max(min_of(entry.tile_extent_uv * atlas_dim), 8.0);
        float rough_cone = max(roughness - 0.09, 0.0);
        float block_footprint = max(ray_dist * 0.0025, ray_dist * rough_cone * 0.25);
        float mip = clamp(log2(max(block_footprint * tile_px, 1.0)), 0.0, 4.0);
        vec4 tex_s = textureLod(block_atlas, atlas_uv, mip);
        if (tex_s.a > 0.08 && !any(isnan(tex_s.rgb)) && !any(isinf(tex_s.rgb))) {
            vec3 srgb_tinted = clamp01(tex_s.rgb * entry.tint_srgb);
            vec3 lin709 = srgb_eotf_inv(srgb_tinted);
            out_tex_srgb = srgb_tinted;
            is_textured = true;
            return max0(lin709 * rec709_to_working_color);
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
        : voxel_light_level_table[palette_id - 32u];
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
            vec3 sc = texelFetch(shadowcolor0, shadow_texel, 0).rgb * 4.0;
            if (max_of(sc) > eps) {
                tint = clamp(sc, vec3(0.0), vec3(1.0));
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

// Sky/environment fallback for reflection rays exiting open air.
vec3 pt_refl_sky_fallback(vec3 ray_dir, float receiver_skylight) {
#if defined WORLD_OVERWORLD
    float sl_falloff = pow12(linear_step(0.0, 0.75, receiver_skylight));
    if (sl_falloff <= 1e-4) {
        return vec3(0.0);
    }
    vec3 sky = texture(colortex4, project_sky(ray_dir)).rgb;
    sky = (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
    return sky * sl_falloff;
#else
    vec3 sky = texture(colortex4, project_sky(ray_dir)).rgb;
    return (!any(isnan(sky)) && !any(isinf(sky))) ? max0(sky) : vec3(0.0);
#endif
}

// Shade a resolved voxel hit with textured block_atlas, WorldCache GI, PT octree
// emitter NEE on cold/unvisited faces, shadowtex1+SHADOW_COLOR sun, and emitters.
vec3 pt_refl_shade_surface(
    VoxelHit hit,
    vec3 origin_voxel,
    vec3 ray_dir,
    float roughness,
    vec3 direct_sun_color,
    vec3 sun_light_dir,
    vec3 fallback_ambient,
    uint nee_seed,
    bool allow_nee,
    out vec3 out_albedo,
    out uint out_block_id
) {
    vec3 hit_voxel = origin_voxel + ray_dir * hit.distance;
    vec3 hit_normal = dot(hit.normal, hit.normal) > 0.5 ? hit.normal : -ray_dir;
    VoxelSample sample_data = unpack_voxel_data(hit.payload);
    out_block_id = sample_data.block_id;
    VoxelMaterial vmat = get_voxel_material(
        sample_data.block_id, sample_data.color, sample_data.emitter_box
    );

    vec3 tex_srgb = vec3(1.0);
    bool is_textured = false;
    vec3 albedo = pt_refl_sample_atlas_albedo(
        hit.cell, hit_voxel, hit_normal, hit.distance, roughness, vmat.albedo, tex_srgb, is_textured
    );
    out_albedo = albedo;

    // Texture-masked specular emitter radiance (crying obsidian dark parts stay dark).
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
    }

    // Indirect GI from persistent WorldCache (converged, noise-free D_block + D_indirect).
    vec3 indirect_irrad = vec3(0.0);
    bool wc_hit = false;
    float wc_age = 0.0;
#ifdef RTGI_WORLD_CACHE
    wc_hit = world_cache_query_bilinear(hit_voxel, hit_normal, indirect_irrad, wc_age);
    if (!wc_hit) {
        wc_hit = world_cache_query_with_age(
            world_cache_cell_from_voxel(hit.cell), hit_normal, indirect_irrad, wc_age
        );
    }
    if (wc_hit) {
        indirect_irrad *= RTGI_INTENSITY;
    }
#endif

    // PT octree emitter NEE (bufferObject.4) when WorldCache is cold/unvisited.
    if (!wc_hit || wc_age < 2.0) {
        vec3 fallback_gi = fallback_ambient * 0.18;
#ifdef RTGI_EMITTER_SAMPLING
        if (allow_nee && has_voxel_emitters()) {
            ivec3 b_cell;
            vec3 nee_origin = hit_voxel + hit_normal * 0.035;
            vec4 nee_s = sample_direct_emitter_ex(
                voxel_sampler, nee_origin, hit_normal, nee_seed, 1.0, 24.0, b_cell
            );
            if (nee_s.a > 1.5 && !any(isnan(nee_s.rgb)) && !any(isinf(nee_s.rgb))) {
                fallback_gi += min(max0(nee_s.rgb), vec3(8.0));
            }
        }
#endif
        if (!wc_hit) {
            vec3 bl_col = vec3(1.0, 0.66, 0.34) * rec709_to_working_color;
            indirect_irrad = fallback_gi + bl_col * (sqr(sample_data.block_light) * 0.25);
        } else {
            indirect_irrad = mix(fallback_gi, indirect_irrad, clamp01(wc_age * 0.5));
        }
    }

    // Direct sun/moon lighting with colored stained-glass shadow tint.
    vec3 direct_irrad = vec3(0.0);
#if defined WORLD_OVERWORLD || defined WORLD_END
    vec3 safe_sun = max0(direct_sun_color);
    float NoL = dot(hit_normal, sun_light_dir);
    bool hit_foliage = sample_data.block_id == 5u;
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
            direct_irrad = safe_sun * shadow_vis * (cloud_vis * eff_cos * rcp_pi);
        }
    }
#endif

    // Metallic blocks keep physically darker diffuse (energy comes from 2nd specular bounce).
    bool is_hit_metal = (sample_data.block_id == 12u || sample_data.block_id == 13u);
    vec3 diffuse_part = albedo * (indirect_irrad + direct_irrad) * (is_hit_metal ? 0.35 : 1.0);
    return emission + diffuse_part;
}

// Trace one Path-Traced specular reflection ray with unified 2nd mirror-in-mirror
// bounce loop (single DDA & shading call site for minimal I-cache footprint).
vec3 pt_refl_trace(
    vec3 origin_voxel,
    vec3 ray_dir,
    float max_dist,
    float roughness,
    vec3 direct_sun_color,
    vec3 sun_light_dir,
    vec3 fallback_ambient,
    float receiver_skylight,
    uint seed,
    out float hit_dist
) {
    hit_dist = pt_refl_sky_distance;
    vec3 accum = vec3(0.0);
    vec3 throughput = vec3(1.0);
    vec3 cur_origin = origin_voxel;
    vec3 cur_dir = ray_dir;
    float cur_max_dist = max_dist;
    float cur_rough = roughness;

    int max_bounces = 2 + int(frameCounter < -1);
    for (int b = 0; b < max_bounces; ++b) {
        VoxelHit hit = trace_voxel_segment(
            voxel_sampler, cur_origin, cur_dir, cur_max_dist, voxel_ray_path
        );
        if (hit.status != voxel_hit_surface) {
            vec3 env = pt_refl_sky_fallback(cur_dir, receiver_skylight);
            accum += throughput * (env * hit.transmittance + hit.passed_emission);
            break;
        }

        if (b == 0) {
            hit_dist = max(hit.distance, 0.05);
        }

        vec3 hit_voxel = cur_origin + cur_dir * hit.distance;
        vec3 hit_normal = dot(hit.normal, hit.normal) > 0.5 ? hit.normal : -cur_dir;

        vec3 hit_albedo;
        uint hit_bid;
        vec3 surf_rad = pt_refl_shade_surface(
            hit, cur_origin, cur_dir, cur_rough,
            direct_sun_color, sun_light_dir, fallback_ambient,
            seed, b == 0, hit_albedo, hit_bid
        );
        vec3 bounce_rad = surf_rad * hit.transmittance + hit.passed_emission;
        accum += throughput * max0(bounce_rad);

        // Continue to 2nd specular bounce (mirror-in-mirror) only when primary
        // ray hits a reflective block (metal/gem/obsidian/ice) within 24 blocks.
        bool glossy_hit = (b == 0)
            && (hit_bid == 12u || hit_bid == 13u || hit_bid == 11u || hit_bid == 8u)
            && hit.distance < 24.0
            && roughness < 0.35;
        if (!glossy_hit) {
            break;
        }

        vec3 next_origin = hit_voxel + hit_normal * 0.04;
        if (any(lessThan(next_origin, vec3(0.0)))
            || any(greaterThanEqual(next_origin, rt_voxel_size_f))) {
            break;
        }

        float NoV2 = clamp01(dot(hit_normal, -cur_dir));
        bool b2_metal = (hit_bid == 12u || hit_bid == 13u);
        vec3 f2 = b2_metal
            ? fresnel_schlick(NoV2, max(hit_albedo, vec3(0.15)))
            : fresnel_dielectric(NoV2, 0.04);
        throughput *= hit.transmittance * f2 * (b2_metal ? 0.85 : 0.70);
        cur_origin = next_origin;
        cur_dir = reflect(cur_dir, hit_normal);
        cur_max_dist = 24.0;
        cur_rough = max(roughness, 0.08);
    }

    return (!any(isnan(accum)) && !any(isinf(accum))) ? max0(accum) : vec3(0.0);
}

#endif // INCLUDE_LIGHTING_PT_REFLECTIONS
