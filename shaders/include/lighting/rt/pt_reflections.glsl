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
#include "/include/utility/phase_functions.glsl"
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

struct PtReflAtlasSample {
    vec3 albedo;
    vec3 tex_srgb;
    float tex_alpha;
    uint pbr_meta;
    bool is_textured;
};

// Sample textured linear Rec.2020 albedo (and raw sRGB + alpha) for a voxel hit
// from block_atlas using bufferObject.7's per-face UV rect, tint, and D4 orient.
// Returns by value (0 out params) to prevent SPIR-V OpUndef OpPhi in loops.
PtReflAtlasSample pt_refl_sample_atlas_albedo(
    ivec3 voxel_cell,
    uint block_id,
    uint shape_class,
    vec3 hit_voxel,
    vec3 hit_normal,
    float ray_dist,
    float roughness,
    vec3 fallback_albedo
) {
    PtReflAtlasSample res = PtReflAtlasSample(fallback_albedo, vec3(1.0), 1.0, 0u, false);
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
        res.pbr_meta = entry.pbr_meta;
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
                res.is_textured = true;
                res.tex_alpha = tex_s.a;
                if (tex_s.a > 0.08) {
                    vec3 srgb_tinted = clamp01(tex_s.rgb * entry.tint_srgb);
                    vec3 lin709 = srgb_eotf_inv(srgb_tinted);
                    res.tex_srgb = srgb_tinted;
                    res.albedo = max0(lin709 * rec709_to_working_color);
                    return res;
                }
                if (block_id == 5u) {
                    res.albedo = fallback_albedo * 0.55;
                    return res;
                }
            }
        }
    }
#endif
    return res;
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

// Ultra-lean single-exit exact 3D voxel DDA (up to 8 steps / 4.5 blocks):
// visits every crossed cell without tunneling past 1cm corner grazes, closing
// shadowtex1 depth-bias leaks through 1-block corners without inlining stair
// quadrant loops into pt_refl_trace.
bool pt_refl_voxel_sun_blocked(vec3 origin, vec3 direction) {
    bool blocked = false;
    if (all(greaterThanEqual(origin, vec3(0.0))) && all(lessThan(origin, rt_voxel_size_f))) {
        bvec3 parallel = equal(direction, vec3(0.0));
        vec3 inv_dir = clamp(1.0 / mix(direction, vec3(1.0), parallel), -voxel_infinity, voxel_infinity);
        ivec3 istep = ivec3(sign(direction));
        ivec3 cell = clamp_to_voxel_grid(ivec3(floor(origin)));
        vec3 plane0 = vec3(cell) + vec3(greaterThan(direction, vec3(0.0)));
        vec3 boundary = mix((plane0 - origin) * inv_dir, vec3(voxel_infinity), parallel);
        vec3 delta_t = abs(inv_dir);
        float t = 0.0;
        for (int step = 0; step < 8; ++step) {
            float crossing = min_of(boundary);
            float cell_end = min(crossing, 4.5);
            if (step > 0 && cell_end > t) {
                uint payload = texelFetch(voxel_sampler, cell, 0).r;
                if (voxel_is_exact_sun_occluder(payload)) {
                    uint shape = (payload >> 31u) != 0u ? VOXEL_SHAPE_CUBE : ((payload >> 19u) & 15u);
                    if (shape == VOXEL_SHAPE_CUBE) {
                        blocked = true;
                        break;
                    }
                    float fy = origin.y + direction.y * (0.5 * (t + cell_end)) - float(cell.y);
                    bool top_half = (shape == VOXEL_SHAPE_SLAB_TOP || shape == VOXEL_SHAPE_STAIRS_T_N
                        || shape >= VOXEL_SHAPE_STAIRS_T_E);
                    if (top_half ? (fy >= 0.5) : (fy <= 0.5)) {
                        blocked = true;
                        break;
                    }
                }
            }
            if (crossing >= 4.5) {
                break;
            }
            bvec3 axes = equal(boundary, vec3(crossing));
            cell += ivec3(axes) * istep;
            if (!is_inside_voxel_grid(cell)) {
                break;
            }
            boundary += vec3(axes) * delta_t;
            t = max(t, crossing);
        }
    }
    return blocked;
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
        vec3 amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * pi);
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
        vec3 amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * pi);
        vec3 s_alb = vec3(WATER_SCATTERING_UNDERWATER) / max(ext_c, vec3(eps));
        vec3 uw_in = amb * (s_alb * max(receiver_skylight, 0.15) * isotropic_phase);
        return rad * trans + uw_in * (vec3(1.0) - trans);
    }
#ifndef PT_REFL_EXTERNAL_OVERWORLD_FOG
    float fog_dens = (0.00045 + 0.0045 * rainStrength * biome_may_rain) * OVERWORLD_FOG_INTENSITY;
    float trans = exp(-fog_dens * dist);
    if (trans < 0.998 && receiver_skylight > 0.15) {
        vec3 fog_amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb) * receiver_skylight;
        return mix(fog_amb, rad, trans);
    }
#endif
    return rad;
#elif defined WORLD_NETHER
    float trans = exp(-0.0055 * NETHER_FOG_INTENSITY * dist);
    vec3 fog_amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb) * 0.82;
    return mix(fog_amb, rad, trans);
#else
    float trans = exp(-0.0018 * dist);
    vec3 fog_amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb) * 0.15;
    return mix(fog_amb, rad, trans);
#endif
}

// U6: Analytic line-segment phase/inverse-square integral for reflected local
// emitter mist halos (matches froxel_inject.csh::froxel_segment_phase_atten).
// Returns vec3(seg_atten, dist_near, s_near) by value (0 out params).
vec3 pt_refl_segment_phase_atten(
    vec3 to_emit, vec3 ray_dir, float d1
) {
    float t_rel = dot(to_emit, ray_dir);
    float dist_sq = dot(to_emit, to_emit);
    float perp_sq = max(dist_sq - t_rel * t_rel, 0.0);
    float s_near = clamp(t_rel, 0.0, d1);
    float dist_near = sqrt(max(perp_sq + sqr(s_near - t_rel), 1e-6));

    float h = sqrt(perp_sq + 0.75);
    float inv_h = rcp(h);
    float a = -t_rel;
    float b = d1 - t_rel;
    float af = min(a, 0.0);
    float bf = min(b, 0.0);
    float ab = max(a, 0.0);
    float bb = max(b, 0.0);

    float sum = 0.0;
    if (bf > af) {
        float sf = clamp(0.5 * (af + bf), bf - h, bf);
        float cos_f = -sf * inversesqrt(sf * sf + perp_sq + 0.06);
        float ph = 0.80 * henyey_greenstein_phase(cos_f, 0.55) + 0.20 * isotropic_phase;
        sum += (atan(bf * inv_h) - atan(af * inv_h)) * ph;
    }
    if (bb > ab) {
        float sb = clamp(0.5 * (ab + bb), ab, ab + h);
        float cos_b = -sb * inversesqrt(sb * sb + perp_sq + 0.06);
        float ph = 0.80 * henyey_greenstein_phase(cos_b, 0.55) + 0.20 * isotropic_phase;
        sum += (atan(bb * inv_h) - atan(ab * inv_h)) * ph;
    }
    return vec3(max0(sum) * inv_h, dist_near, s_near);
}

// U6: Post-loop reflected volumetric sunbeams (godrays + stained-glass shafts)
// and local emitter mist halos (bufferObject.4). Evaluated after DDA exits so
// 0 extra VGPRs stay live across the 2-bounce DDA loop.
vec3 pt_refl_volumetric_fog(
    vec3 origin_voxel,
    vec3 ray_dir,
    float hit_dist,
    vec3 sun_light_dir,
    float receiver_skylight,
    uint texel_p
) {
#ifndef VL
    return vec3(0.0);
#else
    if (isEyeInWater == 1 || hit_dist < 0.75) {
        return vec3(0.0);
    }

    vec3 in_scatter = vec3(0.0);
    uint rng = lowbias32(texel_p ^ (uint(frameCounter) * 0x9e3779b9u + 0x85ebca6bu));

#if defined WORLD_OVERWORLD
    // 1. Reflected volumetric sunbeams (3 jittered steps along [0, min(hit_dist, 48)])
    float fog_base = (0.0010 + 0.0055 * rainStrength * biome_may_rain) * OVERWORLD_FOG_INTENSITY;
    vec3 sun_col = max0(texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb);
    if (fog_base > 1e-5 && receiver_skylight > 0.05
        && sun_light_dir.y > -0.02 && max_of(sun_col) > 1e-4) {
        float march_dist = min(hit_dist, 48.0);
        float phase = 0.72 * henyey_greenstein_phase(dot(ray_dir, sun_light_dir), 0.65)
            + 0.28 * isotropic_phase;
#ifdef PT_REFL_WATER_FAST
        const float beam_gain = 0.65;
#else
        const float beam_gain = 0.85;
#endif
        // Exact conservative upper bound: skip 3x shadow + cloud taps when
        // maximum possible in-scatter is strictly below visual threshold (< 0.0025).
        float max_sunbeam = fog_base * march_dist * phase * beam_gain
            * receiver_skylight * max_of(sun_col);
        if (max_sunbeam > 0.0025) {
            float ds = march_dist * (1.0 / 3.0);
            float j = float(rng & 0xFFFFu) * (1.0 / 65536.0);
            vec3 beam = vec3(0.0);
            int n_steps = 3 + int(frameCounter < -1);
            for (int k = 0; k < n_steps; ++k) {
                float s = (float(k) + j) * ds;
                vec3 p_scene = voxel_to_scene_space(origin_voxel + ray_dir * s);
                float h_fade = exp(-max0((p_scene.y + cameraPosition.y) - SEA_LEVEL) * 0.018);
#ifdef CLOUD_SHADOWS
                float c_vis = get_cloud_shadows_fast(colortex8, p_scene);
#else
                const float c_vis = 1.0;
#endif
                if (c_vis > 0.005) {
                    vec3 s_vis = pt_refl_sun_visibility(p_scene) * c_vis;
                    beam += s_vis * (h_fade * fog_base * ds * exp(-fog_base * s));
                }
            }
            in_scatter += beam * sun_col * (phase * beam_gain * receiver_skylight);
        }
    }
#endif

#ifdef RTGI_EMITTER_SAMPLING
    // 2. Reflected local emitter mist halos (1 analytic segment sample from bufferObject.4)
#if defined WORLD_OVERWORLD
    float halo_dens = (0.0012 + 0.0065 * rainStrength * biome_may_rain) * OVERWORLD_FOG_INTENSITY;
#elif defined WORLD_NETHER
    float halo_dens = 0.0040 * NETHER_FOG_INTENSITY;
#else
    float halo_dens = 0.0014;
#endif
    if (halo_dens > 1e-5 && has_voxel_emitters()) {
        float halo_d1 = min(hit_dist, 24.0);
        vec3 p_mid = origin_voxel + ray_dir * (halo_d1 * 0.42);
        ivec3 l1_size = emitter_level_size(1);
        ivec3 p_l1 = clamp(ivec3(floor(p_mid)) >> 4, ivec3(0), max(l1_size - 1, ivec3(0)));
        uint cnt = load_emitter_word(
            emitter_level_offset(0) + emitter_leaf_count + emitter_flatten(p_l1, l1_size)
        );
        if (cnt > 0u) {
            ivec3 e_cell = sample_emitter_in_l1(p_l1, cnt, rng, 3);
            if (e_cell.x >= 0 && is_inside_voxel_grid(e_cell)) {
                uint ep = texelFetch(voxel_sampler, e_cell, 0).r;
                if ((ep >> 31u) != 0u) {
                    EmitterBox e_box = voxel_emitter_box_from_payload(ep);
                    vec3 e_pos = vec3(e_cell) + 0.5 * (e_box.lo + e_box.hi);
                    vec3 seg_res = pt_refl_segment_phase_atten(
                        e_pos - origin_voxel, ray_dir, halo_d1
                    );
                    float seg_int = seg_res.x;
                    float dist_near = seg_res.y;
                    float s_near = seg_res.z;
                    if (dist_near < 12.0 && seg_int > 1e-4) {
                        // Cheap 1-tap midpoint occlusion prevents halos leaking through walls.
                        vec3 p_near = origin_voxel + ray_dir * s_near;
                        ivec3 mid_cell = ivec3(floor(0.5 * (p_near + e_pos)));
                        bool blocked = false;
                        if (mid_cell != e_cell && is_inside_voxel_grid(mid_cell)) {
                            uint mp = texelFetch(voxel_sampler, mid_cell, 0).r;
                            blocked = (mp != 0u) && !voxel_empty_for_transport(voxel_block_id(mp));
                        }
                        if (!blocked) {
                            float t_rad = clamp01(1.0 - dist_near * (1.0 / 12.0));
                            float r_fade = t_rad * t_rad;
                            vec3 e_rad = pt_refl_emitter_radiance(voxel_block_id(ep));
                            vec3 halo = e_rad * (halo_dens * seg_int * r_fade * min(float(cnt), 16.0) * 0.55);
                            in_scatter += min(max0(halo), vec3(1.5));
                        }
                    }
                }
            }
        }
    }
#endif

    return (!any(isnan(in_scatter)) && !any(isinf(in_scatter))) ? max0(in_scatter) : vec3(0.0);
#endif
}

struct PtReflShadeResult {
    vec3 rad;
    uint nee_normal_p;
    uvec2 nee_weight_p;
};

// Shade a resolved voxel hit with textured block_atlas, WorldCache GI,
// shadowtex1+SHADOW_COLOR sun, and emitters. Rare cold-wall octree emitter NEE
// is deferred via PtReflShadeResult so sample_direct_emitter_ex() runs in lockstep
// AFTER the 2-bounce loop exits (eliminating live-range overlap with DDA & UPhi).
PtReflShadeResult pt_refl_shade_surface(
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
    bool allow_nee
) {
    PtReflShadeResult sres = PtReflShadeResult(vec3(0.0), 0u, uvec2(0u));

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

    f16vec3 emission_h = f16vec3(min(emission, vec3(65504.0)));
    f16vec3 albedo_h = f16vec3(min(albedo, vec3(65504.0)));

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

    // When WorldCache is active, never synthesize fake sky-ambient gray lighting
    // onto uncached/unvisited cells (`!wc_hit`): leave indirect_irrad = 0 and
    // rely strictly on physical emitter NEE (if emitters exist) + direct sun.
#ifdef RTGI_WORLD_CACHE
#if defined RTGI_EMITTER_SAMPLING && !defined PT_REFL_WATER_FAST
    if (!wc_hit && allow_nee && has_voxel_emitters()) {
        sres.nee_normal_p = packUnorm2x16(clamp01(encode_unit_vector(hit_normal)));
        vec3 nee_w = vec3(albedo_h) * hit.transmittance * diff_scale;
        sres.nee_weight_p = uvec2(packHalf2x16(nee_w.rg), packHalf2x16(vec2(nee_w.b, 1.0)));
    }
#endif
#else
#if defined WORLD_OVERWORLD
    float sky_amb_gate = smoothstep(0.05, 0.45, receiver_skylight);
#else
    const float sky_amb_gate = 1.0;
#endif
    vec3 fallback_amb = texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb * (pi * sky_amb_gate);
    fallback_amb = (!any(isnan(fallback_amb)) && !any(isinf(fallback_amb)))
        ? max0(fallback_amb) : vec3(0.0);
    vec3 bl_col = vec3(1.0, 0.66, 0.34) * rec709_to_working_color;
    indirect_irrad = fallback_amb * 0.18 + bl_col * (sqr(sample_data.block_light) * 0.25);
#if defined RTGI_EMITTER_SAMPLING && !defined PT_REFL_WATER_FAST
    if (allow_nee && has_voxel_emitters()) {
        sres.nee_normal_p = packUnorm2x16(clamp01(encode_unit_vector(hit_normal)));
        vec3 nee_w = vec3(albedo_h) * hit.transmittance * diff_scale;
        sres.nee_weight_p = uvec2(packHalf2x16(nee_w.rg), packHalf2x16(vec2(nee_w.b, 1.0)));
    }
#endif
#endif

    vec3 total_rad = vec3(emission_h) + vec3(albedo_h) * indirect_irrad * diff_scale;

    // Direct sun/moon lighting with colored stained-glass shadow tint
    // (evaluated after emission/indirect_irrad die to shorten VGPR live ranges).
#if defined WORLD_OVERWORLD || defined WORLD_END
    vec3 direct_sun_color = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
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
            if (max_of(shadow_vis) > 0.01
                && pt_refl_voxel_sun_blocked(hit_voxel + hit_normal * 0.015, sun_light_dir)) {
                shadow_vis = vec3(0.0);
            }
            total_rad += vec3(albedo_h) * (safe_sun * shadow_vis * (cloud_vis * eff_cos * rcp_pi * diff_scale));
        }
    }
#endif

    sres.rad = total_rad;
    return sres;
}

// Trace one Path-Traced specular reflection ray with a single flat loop
// handling alpha-cutout continuation (leaves, vines, X-cross grass/flowers,
// grates, roots) and 2nd mirror-in-mirror specular bounce (single DDA, single
// atlas fetch, single shading site, and hoisted post-loop sky fallback for
// minimal VGPR & I-cache cost), plus lockstep post-loop cold-wall emitter NEE.
// Returns vec4(radiance, hit_dist) by value (0 out params).
// Callers invoke pt_refl_volumetric_fog() after this returns so origin_voxel
// and ray_dir never stay live across the DDA loop.
vec4 pt_refl_trace(
    vec3 origin_voxel,
    vec3 ray_dir,
    float max_dist,
    float roughness,
    vec3 sun_light_dir,
    float receiver_skylight,
    uint texel_p,
    bool skip_water
) {
    uvec2 accum_hd_p = uvec2(packHalf2x16(vec2(0.0)), packHalf2x16(vec2(0.0, pt_refl_sky_distance)));
    // tp_p.y high half packs in_water flag (1.0 = already submerged) -> 0 extra VGPRs
    uvec2 tp_p = uvec2(packHalf2x16(vec2(1.0)), packHalf2x16(vec2(1.0, float(isEyeInWater == 1))));
    vec3 cur_origin = origin_voxel;
    vec3 cur_dir = ray_dir;

    uint defer_nee_normal_p = 0u;
    uvec2 defer_nee_weight_p = uvec2(0u);

    // Pack roughness + receiver_skylight into 1 uint and loop flags into 1 uint
    // (bits 0: bounce, bits 1..3: cutout_skips, bits 4..5: exit_env_mode)
    // to keep live VGPRs across trace_voxel_segment minimal.
    uint r_sl_p = packHalf2x16(vec2(roughness, receiver_skylight));
    uint loop_state = 0u;
    float rem_dist = max_dist;
    float seg_dist = 0.0;
    int dda_mode = skip_water ? voxel_ray_specular_water : voxel_ray_specular;

    int max_iters = 5 + int(frameCounter < -1);
    for (int iter = 0; iter < max_iters; ++iter) {
        VoxelHit hit = trace_voxel_segment(
            voxel_sampler, cur_origin, cur_dir, rem_dist, dda_mode
        );
        vec3 accum = vec3(unpackHalf2x16(accum_hd_p.x), unpackHalf2x16(accum_hd_p.y).x);
        float hd = unpackHalf2x16(accum_hd_p.y).y;
        vec2 tp_bw = unpackHalf2x16(tp_p.y);
        vec3 throughput = vec3(unpackHalf2x16(tp_p.x), tp_bw.x);
        bool in_water = tp_bw.y > 0.5;
        vec2 r_sl = unpackHalf2x16(r_sl_p);
        uint bounce = loop_state & 1u;
        uint cutout_skips = (loop_state >> 1u) & 7u;

        if (hit.status != voxel_hit_surface) {
            accum += throughput * hit.passed_emission;
            accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                               packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
            vec3 exit_tp = throughput * hit.transmittance;
            tp_p = uvec2(packHalf2x16(clamp(exit_tp.rg, vec2(0.0), vec2(65000.0))),
                         packHalf2x16(vec2(clamp(exit_tp.b, 0.0, 65000.0), 0.0)));
            cur_origin = cur_origin + cur_dir * hit.distance;
            loop_state = (loop_state & 0xFu) | ((bounce != 0u ? 2u : 1u) << 4u);
            break;
        }

        vec3 hit_voxel = cur_origin + cur_dir * hit.distance;
        vec3 hit_normal = dot(hit.normal, hit.normal) > 0.5 ? hit.normal : -cur_dir;
        VoxelSample sample_data = unpack_voxel_data(hit.payload);
        float total_seg_dist = seg_dist + hit.distance;

        // U4-B: Water surfaces (1u) & clear/stained/tinted glass (80..96, 99)
        // inside mirrors, water, and windows: apply physical Fresnel reflection
        // + submerged water absorption / crisp glass transmission, then continue.
        bool is_w = (sample_data.block_id == 1u);
        bool is_g = (sample_data.block_id >= 80u && sample_data.block_id <= 96u)
            || sample_data.block_id == 99u;
        if (is_w || is_g) {
            accum += throughput * max0(hit.passed_emission);
            throughput *= hit.transmittance;
            vec3 wg_sky = vec3(0.0);
            if (!is_w || !in_water) {
                vec3 wg_refl = reflect(cur_dir, hit_normal);
                wg_sky = pt_refl_sky_fallback(wg_refl, hit_voxel, r_sl.y);
            }
            if (is_w) {
                const vec3 w_abs = vec3(
                    WATER_ABSORPTION_R,
                    WATER_ABSORPTION_G,
                    WATER_ABSORPTION_B
                ) * rec709_to_working_color;
                if (!in_water) {
                    float NoV_w = clamp01(dot(hit_normal, -cur_dir));
                    float fw = fresnel_dielectric(max(NoV_w, 0.02), 0.02).x;
                    vec3 w_amb = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb);
                    vec3 w_scatter = (vec3(0.025, 0.11, 0.14) * rec709_to_working_color)
                        * w_amb * smoothstep(0.05, 0.50, r_sl.y);
                    accum += throughput * (wg_sky * fw + w_scatter * (1.0 - fw));
                    if (bounce == 0u && hd >= pt_refl_sky_distance - 1.0) {
                        hd = max(total_seg_dist, 0.05);
                    }
                    throughput *= (1.0 - fw) * exp(-w_abs * 2.5);
                    in_water = true;
                } else {
                    throughput *= exp(-w_abs * 1.0);
                }
            } else {
                float NoV_g = clamp01(dot(hit_normal, -cur_dir));
                float fg = fresnel_dielectric(
                    max(NoV_g, 0.02),
                    sample_data.block_id == 99u ? 0.045 : 0.04
                ).x;
                accum += throughput * wg_sky * (fg * 0.72);
                if (sample_data.block_id == 99u) {
                    vec3 amb_g = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb);
                    vec3 t_tint = vec3(0.22, 0.16, 0.26) * rec709_to_rec2020;
                    accum += throughput * t_tint * amb_g
                        * (0.10 * (1.0 - fg) * smoothstep(0.05, 0.45, r_sl.y));
                    throughput *= (1.0 - fg * 0.85) * vec3(0.28, 0.22, 0.32);
                } else if (sample_data.block_id != 80u) {
                    vec3 g_tint = clamp01(voxel_tint_color(sample_data.block_id - 81u) * rec709_to_rec2020);
                    vec3 g_trans = mix(vec3(1.0), pow(max(g_tint, vec3(0.02)), vec3(0.55)), 0.85);
                    vec3 amb_g = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb);
                    accum += throughput * g_tint * amb_g
                        * (0.14 * (1.0 - fg) * smoothstep(0.05, 0.45, r_sl.y));
                    throughput *= (1.0 - fg * 0.85) * g_trans;
                } else {
                    throughput *= (1.0 - fg * 0.85);
                }
            }

            float step_eps = is_w ? 0.045 : 0.03;
            float adv = hit.distance + step_eps;
            rem_dist -= adv;
            seg_dist += adv;
            cur_origin = hit_voxel + cur_dir * step_eps;
            accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                               packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
            if (cutout_skips >= 3u || rem_dist <= 0.05 || max_of(throughput) < 0.02
                || any(lessThan(cur_origin, vec3(0.0)))
                || any(greaterThanEqual(cur_origin, rt_voxel_size_f))) {
                tp_p = uvec2(packHalf2x16(clamp(throughput.rg, vec2(0.0), vec2(65000.0))),
                             packHalf2x16(vec2(clamp(throughput.b, 0.0, 65000.0), 0.0)));
                cur_origin = hit_voxel;
                loop_state = (loop_state & 0xFu) | (1u << 4u);
                break;
            }
            tp_p = uvec2(packHalf2x16(throughput.rg), packHalf2x16(vec2(throughput.b, float(in_water))));
            loop_state = bounce | ((cutout_skips + 1u) << 1u);
            continue;
        }

        VoxelMaterial vmat = get_voxel_material(
            sample_data.block_id, sample_data.color, sample_data.emitter_box
        );

        float cur_rough = (bounce == 0u) ? r_sl.x : max(r_sl.x, 0.08);
        PtReflAtlasSample atlas = pt_refl_sample_atlas_albedo(
            hit.cell, sample_data.block_id, sample_data.shape_class,
            hit_voxel, hit_normal, total_seg_dist, cur_rough, vmat.albedo
        );
        vec3 hit_albedo = atlas.albedo;
        vec3 tex_srgb = atlas.tex_srgb;
        bool is_textured = atlas.is_textured;
        float tex_alpha = atlas.tex_alpha;
        uint hit_pbr = atlas.pbr_meta;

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
            && cutout_skips < 3u) {
            float step_eps = (sample_data.shape_class == VOXEL_SHAPE_PLANT) ? 0.015 : 0.025;
            float adv = hit.distance + step_eps;
            accum += throughput * hit.passed_emission;
            throughput *= hit.transmittance;
            rem_dist -= adv;
            seg_dist += adv;
            cur_origin = hit_voxel + cur_dir * step_eps;
            accum_hd_p = uvec2(packHalf2x16(clamp(accum.rg, vec2(0.0), vec2(65000.0))),
                               packHalf2x16(vec2(clamp(accum.b, 0.0, 65000.0), hd)));
            if (rem_dist <= 0.05
                || any(lessThan(cur_origin, vec3(0.0)))
                || any(greaterThanEqual(cur_origin, rt_voxel_size_f))) {
                tp_p = uvec2(packHalf2x16(clamp(throughput.rg, vec2(0.0), vec2(65000.0))),
                             packHalf2x16(vec2(clamp(throughput.b, 0.0, 65000.0), 0.0)));
                cur_origin = hit_voxel;
                loop_state = (loop_state & 0xFu) | (1u << 4u);
                break;
            }
            tp_p = uvec2(packHalf2x16(throughput.rg), packHalf2x16(vec2(throughput.b, float(in_water))));
            loop_state = bounce | ((cutout_skips + 1u) << 1u);
            continue;
        }

        if (bounce == 0u) {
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

        PtReflShadeResult shaded = pt_refl_shade_surface(
            hit, sample_data, hit_voxel, hit_normal,
            hit_albedo, tex_srgb, is_textured, hit_pbr,
            sun_light_dir, r_sl.y,
            bounce == 0u && total_seg_dist <= rt_primary_max_distance
        );
        vec3 surf_rad = shaded.rad;
        if (bounce == 0u) {
            // Reuse cur_origin for both 2nd bounce and post-loop cold-wall NEE
            // (cur_origin is never modified on bounce == 1 -> saves 3 live VGPRs).
            cur_origin = hit_voxel + hit_normal * 0.04;
            if (shaded.nee_weight_p.y != 0u) {
                defer_nee_normal_p = shaded.nee_normal_p;
                defer_nee_weight_p = shaded.nee_weight_p;
            }
        }
        vec3 bounce_rad = pt_refl_apply_hit_fog(
            surf_rad * hit.transmittance + hit.passed_emission,
            total_seg_dist,
            r_sl.y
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
        bool glossy_hit = (bounce == 0u)
            && b2_rough_w > 0.05
            && total_seg_dist < 24.0
            && r_sl.x < 0.22;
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
        tp_p = uvec2(packHalf2x16(throughput.rg), packHalf2x16(vec2(throughput.b, float(in_water))));
        cur_dir = reflect(cur_dir, hit_normal);
        loop_state = 1u; // bounce = 1, cutout_skips = 0
        rem_dist = 24.0;
        seg_dist = 0.0;
#endif
    }

    uint exit_env_mode = (loop_state >> 4u) & 3u;

    // Single post-loop sky fallback site reusing cur_origin and tp_p (0 extra loop VGPRs).
    if (exit_env_mode != 0u) {
        vec2 r_sl = unpackHalf2x16(r_sl_p);
        vec3 env = pt_refl_sky_fallback(cur_dir, cur_origin, r_sl.y);
#if (defined WORLD_OVERWORLD || defined WORLD_END) && !defined PT_REFL_WATER_FAST
        // Analytic 2nd-bounce sun disc (kept out of colortex4 so primary
        // reflections never double-count direct GGX sun highlights).
        if (exit_env_mode == 2u && sun_light_dir.y > 0.0) {
            const float b2_sun_rad = SUN_ANGULAR_RADIUS * degree * 1.35;
            float nu = dot(cur_dir, sun_light_dir);
            if (nu > cos(b2_sun_rad)) {
                vec3 s_col = max0(texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb);
                float edge = smoothstep(cos(b2_sun_rad), cos(b2_sun_rad * 0.45), nu);
                env += min(s_col * (edge * 18.0), vec3(24.0));
            }
        }
#endif
        vec3 exit_tp = vec3(unpackHalf2x16(tp_p.x), unpackHalf2x16(tp_p.y).x);
        vec2 a_bh = unpackHalf2x16(accum_hd_p.y);
        vec3 a_sum = vec3(unpackHalf2x16(accum_hd_p.x), a_bh.x) + exit_tp * env;
        accum_hd_p = uvec2(packHalf2x16(clamp(a_sum.rg, vec2(0.0), vec2(65000.0))),
                           packHalf2x16(vec2(clamp(a_sum.b, 0.0, 65000.0), a_bh.y)));
    }

#if defined RTGI_EMITTER_SAMPLING && !defined PT_REFL_WATER_FAST
    // Keep accum_hd_p and defer_nee_weight_p packed across sample_direct_emitter_ex
    // so cold-wall NEE never pushes deferred4_a over the 96-VGPR (10W) bucket.
    if (defer_nee_weight_p.y != 0u) {
        vec3 nee_n = decode_unit_vector(unpackUnorm2x16(defer_nee_normal_p));
        uint seed = lowbias32(texel_p)
            ^ lowbias32(uint(frameCounter) * 0x9e3779b9u + 0xc2b2ae35u);
        ivec3 b_cell;
        vec4 nee_s = sample_direct_emitter_ex(
            voxel_sampler, cur_origin, nee_n, seed, 1.0, 24.0, b_cell
        );
        if (nee_s.a > 1.5 && !any(isnan(nee_s.rgb)) && !any(isinf(nee_s.rgb))) {
            vec3 nee_w = vec3(
                unpackHalf2x16(defer_nee_weight_p.x),
                unpackHalf2x16(defer_nee_weight_p.y).x
            );
            vec2 a_bh = unpackHalf2x16(accum_hd_p.y);
            vec3 a_sum = vec3(unpackHalf2x16(accum_hd_p.x), a_bh.x)
                + nee_w * min(max0(nee_s.rgb), vec3(8.0));
            accum_hd_p = uvec2(packHalf2x16(clamp(a_sum.rg, vec2(0.0), vec2(65000.0))),
                               packHalf2x16(vec2(clamp(a_sum.b, 0.0, 65000.0), a_bh.y)));
        }
    }
#endif

    vec2 out_bh = unpackHalf2x16(accum_hd_p.y);
    vec3 accum_out = vec3(unpackHalf2x16(accum_hd_p.x), out_bh.x);
    float hit_dist = out_bh.y;
    vec3 safe_out = (!any(isnan(accum_out)) && !any(isinf(accum_out))) ? max0(accum_out) : vec3(0.0);
    return vec4(safe_out, hit_dist);
}

#endif // INCLUDE_LIGHTING_PT_REFLECTIONS
