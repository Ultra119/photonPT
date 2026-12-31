#if !defined INCLUDE_LIGHTING_VOXEL_UPDATE
#define INCLUDE_LIGHTING_VOXEL_UPDATE

#include "voxel_constants.glsl"
#include "voxel_storage.glsl"
#include "voxel_face_cache.glsl"
#include "/include/utility/color.glsl"

#ifdef RTGI_EMITTER_SAMPLING
#include "emitter_index_layout.glsl"
layout(r32ui) uniform uimage2D rtgi_emitter_marks_img;
#endif

// Voxel volume + live 1/16th-block AABB volume for non-full-cube blocks.
// Iris clears both images at frame start; terrain/block/shadow draws repopulate them.
layout(r32ui) uniform uimage3D voxel_img;
layout(r32ui) uniform uimage3D voxel_shape_img;

#if defined PROGRAM_SHADOW || defined PROGRAM_GBUFFERS_TERRAIN || defined PROGRAM_GBUFFERS_WATER || defined PROGRAM_GBUFFERS_BLOCK

// Only terrain and block-entity draws update voxels; in PROGRAM_SHADOW,
// renderStage excludes mobs/particles from overwriting world geometry.
bool is_voxel_terrain_stage() {
#if defined PROGRAM_GBUFFERS_TERRAIN || defined PROGRAM_GBUFFERS_WATER || defined PROGRAM_GBUFFERS_BLOCK
    return true;
#elif defined COLORWHEEL
    return true;
#elif defined PROGRAM_SHADOW
    if (renderStage == MC_RENDER_STAGE_BLOCK_ENTITIES) return true;
    return any(equal(
        ivec4(renderStage),
        ivec4(
            MC_RENDER_STAGE_TERRAIN_SOLID,
            MC_RENDER_STAGE_TERRAIN_CUTOUT_MIPPED,
            MC_RENDER_STAGE_TERRAIN_CUTOUT,
            MC_RENDER_STAGE_TERRAIN_TRANSLUCENT
        )
    ));
#else
    return false;
#endif
}

uint get_voxel_fixed_shape(uint block_id, out bool is_fixed_shape) {
    is_fixed_shape = true;
    if (block_id == 98u) return VOXEL_SHAPE_STAIRS_B_N;
    if (block_id == 105u) return VOXEL_SHAPE_STAIRS_B_E;
    if (block_id == 106u) return VOXEL_SHAPE_STAIRS_B_S;
    if (block_id == 107u) return VOXEL_SHAPE_STAIRS_B_W;
    if (block_id == 104u) return VOXEL_SHAPE_STAIRS_T_N;
    if (block_id == 108u) return VOXEL_SHAPE_STAIRS_T_E;
    if (block_id == 109u) return VOXEL_SHAPE_STAIRS_T_S;
    if (block_id == 110u) return VOXEL_SHAPE_STAIRS_T_W;
    if (block_id == 112u) return VOXEL_SHAPE_SLAB_BOTTOM;
    if (block_id == 113u) return VOXEL_SHAPE_SLAB_TOP;
    // Guaranteed full 1x1x1 cube block classes in block.properties (plus water
    // 1u whose exact 14/16 height is handled analytically in voxel_dda.glsl):
    // skip per-vertex voxel_shape_img atomics and execute once per quad.
    if (block_id == 1u || block_id == 5u || block_id == 6u || block_id == 7u || block_id == 8u
        || block_id == 9u || block_id == 10u
        || block_id == 11u || block_id == 12u || block_id == 13u || block_id == 17u
        || (block_id >= 19u && block_id <= 27u)
        || block_id == 29u || block_id == 97u || block_id == 99u || block_id == 103u) {
        return VOXEL_SHAPE_CUBE;
    }
    is_fixed_shape = false;
    return VOXEL_SHAPE_CUBE;
}

bool should_voxelize(uint block_id) {
    // Only skip air and end-portal; water (1u) and clear glass (80u) are
    // voxelized for specular reflections (U4-B) while voxel_empty_for_transport()
    // keeps RTGI/AO/shadows 100% unchanged.
    bool is_transparent_block = (block_id == 0u || block_id == 63u);
    return !is_transparent_block && is_voxel_terrain_stage();
}

void update_rt_voxel_grid(
    uint block_id,
    vec3 vertex_tint,
    vec3 mid_block_attr,
    vec2 light_levels,
    vec2 mid_tex_coord,
    vec2 tex_coord,
    vec4 tangent_attr
) {
    // Decoupled shape + material encoding from block.properties:
    //   low 8 bits  : canonical PBR material_id (0..255)
    //   high bits   : shape_code
    //     0       = default full-cube / auto-AABB
    //     1..8    = straight stairs (bottom N/E/S/W, top N/E/S/W)
    //     9..24   = corner stairs (bottom/top outer & inner quadrants)
    //     25..26  = bottom / top slabs
    //     27      = partial non-cube auto-AABB override (walls, fences, carpets, etc.)
    uint shape_code = block_id >> 8u;
    block_id = block_id & 0xFFu;

    // Remap 0u (default unassigned terrain like stone, dirt, deepslate) to
    // the generic solid ID 111
#if !defined PROGRAM_GBUFFERS_WATER
    if (block_id == 0u) {
        block_id = 111u;
    }
#endif

    // Decode explicit stair/slab/partial shape override before 7-bit voxel_img
    // block_id clamping so architectural blocks keep BOTH exact voxel geometry
    // and their real PBR material class in colortex1.
    uint corner_stair_shape = 0u;
    bool has_explicit_shape = false;
    bool explicit_fixed_shape = false;
    uint explicit_shape = VOXEL_SHAPE_CUBE;

    if (shape_code >= 1u && shape_code <= 8u) {
        has_explicit_shape = true;
        explicit_fixed_shape = true;
        if (shape_code == 1u) explicit_shape = VOXEL_SHAPE_STAIRS_B_N;
        else if (shape_code == 2u) explicit_shape = VOXEL_SHAPE_STAIRS_B_E;
        else if (shape_code == 3u) explicit_shape = VOXEL_SHAPE_STAIRS_B_S;
        else if (shape_code == 4u) explicit_shape = VOXEL_SHAPE_STAIRS_B_W;
        else if (shape_code == 5u) explicit_shape = VOXEL_SHAPE_STAIRS_T_N;
        else if (shape_code == 6u) explicit_shape = VOXEL_SHAPE_STAIRS_T_E;
        else if (shape_code == 7u) explicit_shape = VOXEL_SHAPE_STAIRS_T_S;
        else explicit_shape = VOXEL_SHAPE_STAIRS_T_W;
    } else if (shape_code >= 9u && shape_code <= 24u) {
        has_explicit_shape = true;
        explicit_fixed_shape = true;
        bool top_corner = shape_code >= 17u;
        uint ci = (shape_code - 9u) & 7u;
        uint qmask = (ci < 4u) ? (1u << ci) : (0xFu ^ (1u << (7u - ci)));
        corner_stair_shape = (1u << 29u) | qmask;
        explicit_shape = top_corner ? VOXEL_SHAPE_STAIRS_T_N : VOXEL_SHAPE_STAIRS_B_N;
    } else if (shape_code == 25u || shape_code == 26u) {
        has_explicit_shape = true;
        explicit_fixed_shape = true;
        explicit_shape = (shape_code == 25u) ? VOXEL_SHAPE_SLAB_BOTTOM : VOXEL_SHAPE_SLAB_TOP;
    } else if (shape_code == 27u) {
        has_explicit_shape = true;
        explicit_fixed_shape = false;
    } else if (block_id >= 128u && block_id <= 143u) {
        // Legacy fallback for corner stairs in 128..143.
        bool top_corner = block_id >= 136u;
        uint ci = (block_id - 128u) & 7u;
        uint qmask = (ci < 4u) ? (1u << ci) : (0xFu ^ (1u << (7u - ci)));
        corner_stair_shape = (1u << 29u) | qmask;
        block_id = top_corner ? 104u : 98u;
    }

    // Guaranteed full-cube PBR material classes (144..155) keep the 1-vertex-
    // per-quad full-cube fast path in voxel_img when shape_code == 0 (while
    // stairs/slabs/walls in 144..155 use their decoded explicit shape above).
    if (block_id >= 144u && block_id <= 155u) {
        block_id = 103u;
    }

    // The packed voxel payload has a 7-bit block ID
    if (block_id > 127u) {
        block_id = 111u;
    }

    if (!should_voxelize(block_id)) {
        return;
    }

    bool is_emitter = voxel_emitter_id(block_id);
    bool is_fixed_shape = false;
    uint fixed_shape = VOXEL_SHAPE_CUBE;
    if (!is_emitter) {
        if (has_explicit_shape) {
            is_fixed_shape = explicit_fixed_shape;
            fixed_shape = explicit_shape;
        } else {
            fixed_shape = get_voxel_fixed_shape(block_id, is_fixed_shape);
        }
    }

    // Stairs, vanilla slabs, and guaranteed full cubes keep their exact shape
    // without per-vertex voxel_shape_img AABB capture: reject 3/4 vertices
    // immediately before any matrix transform, clipmap check, or texture fetch.
    if (is_fixed_shape && (gl_VertexID & 3) != 0) {
        return;
    }

    vec3 v_view = (gl_ModelViewMatrix * vec4(gl_Vertex.xyz, 1.0)).xyz;
#ifdef PROGRAM_SHADOW
    // Exact clipmap AABB early-out in voxel space before normal transforms,
    // mid-block offsets, texture fetches, or atomic image accesses.
    vec3 scene_v = (shadowModelViewInverse * vec4(v_view, 1.0)).xyz;
    vec3 local_v0 = scene_to_voxel_space(scene_v);
    if (any(lessThan(local_v0, vec3(-1.5))) || any(greaterThanEqual(local_v0, rt_voxel_size_f + 1.5))) {
        return;
    }
#endif

    bool has_mid_block = dot(mid_block_attr, mid_block_attr) > 1e-4;
    vec3 local;
    ivec3 cell;
    vec3 local_v;
    vec3 v_offset = vec3(0.0);
    float n_len = 0.0;
    vec3 world_normal = vec3(0.0, 1.0, 0.0);
    if (has_mid_block) {
        vec3 c_offset_view = mat3(gl_ModelViewMatrix) * (mid_block_attr * (1.0 / 64.0));
#ifdef PROGRAM_SHADOW
        v_offset = mat3(shadowModelViewInverse) * (-c_offset_view);
        vec3 scene_pos = scene_v - v_offset;
#else
        vec3 view_pos = v_view + c_offset_view;
        vec3 scene_pos = (gbufferModelViewInverse * vec4(view_pos, 1.0)).xyz;
        v_offset = mat3(gbufferModelViewInverse) * (-c_offset_view);
#endif
        local = scene_to_voxel_space(scene_pos);
        if (any(lessThan(local, vec3(0.0))) || any(greaterThanEqual(local, rt_voxel_size_f))) {
            return;
        }
        cell = ivec3(local);
        local_v = clamp((local - vec3(cell)) + v_offset, vec3(0.0), vec3(1.0));

        vec3 view_normal = mat3(gl_ModelViewMatrix) * gl_Normal;
#ifdef PROGRAM_SHADOW
        vec3 raw_normal = mat3(shadowModelViewInverse) * view_normal;
#else
        vec3 raw_normal = mat3(gbufferModelViewInverse) * view_normal;
#endif
        n_len = length(raw_normal);
        world_normal = n_len > 1e-4 ? (raw_normal / n_len) : vec3(0.0, 1.0, 0.0);
    } else {
        vec3 view_normal = mat3(gl_ModelViewMatrix) * gl_Normal;
#ifdef PROGRAM_SHADOW
        vec3 raw_normal = mat3(shadowModelViewInverse) * view_normal;
#else
        vec3 raw_normal = mat3(gbufferModelViewInverse) * view_normal;
#endif
        n_len = length(raw_normal);
        world_normal = n_len > 1e-4 ? (raw_normal / n_len) : vec3(0.0, 1.0, 0.0);

        // Block entities (signs, chests, banners, bells) have no at_midBlock:
        // locate the owning cell by nudging 0.002 inward from the face normal.
#ifdef PROGRAM_SHADOW
        vec3 scene_pos = scene_v;
#else
        vec3 scene_pos = (gbufferModelViewInverse * vec4(v_view, 1.0)).xyz;
#endif
        local = scene_to_voxel_space(scene_pos) - world_normal * 0.002;
        if (any(lessThan(local, vec3(0.0))) || any(greaterThanEqual(local, rt_voxel_size_f))) {
            return;
        }
        cell = ivec3(floor(local));
        local_v = clamp(local - vec3(cell), vec3(0.0), vec3(1.0));
        v_offset = local_v - vec3(0.5);
    }

    if (is_emitter) {
        bool force_non_full = (shape_code == 27u) || voxel_non_full_emitter(block_id);
        float max_axis = n_len > 1e-4 ? max_of(abs(world_normal)) : 1.0;
        // Automatically detect diagonal cross-quads (amethyst clusters, glow
        // berries, fire, torchflowers, lantern chains, modded cross models;
        // ~0.707), full-span tilted flame sheets (~0.924), and explicit non-cube
        // flames (fire/soul_fire via shape_code == 27) and pull them inward from
        // cell boundaries so they never turn into fake 1x1x1 solid cubes.
        if (shape_code == 27u || max_axis < 0.85 || (max_axis < 0.98 && max_of(abs(v_offset)) >= 0.45)) {
            local_v = clamp(vec3(0.5) + v_offset * 0.625, vec3(0.0), vec3(1.0));
        }
        vec3 scaled = local_v * 16.0;
        uvec3 v_lo = uvec3(clamp(floor(scaled + 0.02), vec3(0.0), vec3(15.0)));
        uvec3 v_hi_m1 = uvec3(clamp(ceil(scaled - 0.02) - 1.0, vec3(0.0), vec3(15.0)));
        uint hdr = (1u << 31u) | ((block_id & 0x7Fu) << 24u);

        uint cur = imageLoad(voxel_img, cell).r;
        uint previous = cur;
        uint final_data = cur;
        bool wrote = false;
        for (int iter = 0; iter < 16; ++iter) {
            uint desired;
            if ((cur >> 31u) == 0u) {
                uvec3 i_lo = v_lo;
                uvec3 i_hi = v_hi_m1;
                if (force_non_full && i_lo == uvec3(0u) && i_hi == uvec3(15u)) {
                    i_lo = uvec3(1u);
                    i_hi = uvec3(14u);
                }
                desired = hdr | pack_emitter_aabb(i_lo, i_hi);
            } else {
                uvec3 cur_lo = uvec3(cur & 15u, (cur >> 4u) & 15u, (cur >> 8u) & 15u);
                uvec3 cur_hi = uvec3((cur >> 12u) & 15u, (cur >> 16u) & 15u, (cur >> 20u) & 15u);
                uvec3 m_lo = min(cur_lo, v_lo);
                uvec3 m_hi = max(cur_hi, v_hi_m1);
                if (force_non_full && m_lo == uvec3(0u) && m_hi == uvec3(15u)) {
                    m_lo = uvec3(1u);
                    m_hi = uvec3(14u);
                }
                uint merged_hdr = max(cur & 0xFF000000u, hdr);
                desired = merged_hdr | pack_emitter_aabb(m_lo, m_hi);
            }
            if (desired == cur) {
                break;
            }
            uint observed = imageAtomicCompSwap(voxel_img, cell, cur, desired);
            if (observed == cur) {
                previous = cur;
                final_data = desired;
                wrote = true;
                break;
            }
            cur = observed;
        }
#ifdef RTGI_EMITTER_SAMPLING
        if (wrote) {
            uint mark_bits = 0u;
#if INFO >= 4
            if (previous == 0u) {
                ivec3 sub = (cell >> 2) & 1;
                mark_bits |= 1u << (8u + uint(sub.x | (sub.y << 1) | (sub.z << 2)));
            }
#endif
            if (emitter_index_member(final_data) && !emitter_index_member(previous)) {
                mark_bits |= 1u;
            }
            if (mark_bits != 0u) {
                ivec2 mark_texel = emitter_mark_texel(cell >> 3);
                if ((imageLoad(rtgi_emitter_marks_img, mark_texel).r & mark_bits) != mark_bits) {
                    imageAtomicOr(rtgi_emitter_marks_img, mark_texel, mark_bits);
                }
            }
        }
#endif
#ifdef VOXEL_FACE_CACHE_ACTIVE
        if ((gl_VertexID & 3) == 0 && final_data != 0u
#ifdef PROGRAM_SHADOW
            && (((cell.x + cell.y + cell.z + frameCounter) & 7) == 0)
#endif
            && max_of(abs(cell - (rt_voxel_size >> 1))) <= voxel_face_cache_radius) {
            uint face = voxel_face_from_normal(world_normal);
#ifdef PROGRAM_SHADOW
            if (voxel_face_cache_is_fresh_shadow(cell, face, final_data, 0u)) {
                return;
            }
#endif
            vec2 uv_half = abs(tex_coord - mid_tex_coord);
            bool has_uv = mid_tex_coord != vec2(0.0) && all(greaterThan(uv_half, vec2(1e-6)));
            vec2 tile_min = has_uv ? (mid_tex_coord - uv_half) : vec2(0.0);
            vec2 tile_ext = has_uv ? (2.0 * uv_half) : vec2(0.0);
            vec3 view_t = mat3(gl_ModelViewMatrix) * tangent_attr.xyz;
#ifdef PROGRAM_SHADOW
            vec3 raw_t = mat3(shadowModelViewInverse) * view_t;
            uint src_prio = 1u;
#else
            vec3 raw_t = mat3(gbufferModelViewInverse) * view_t;
            uint src_prio = 2u;
#endif
            float t_len = length(raw_t);
            vec3 world_t = t_len > 1e-4 ? (raw_t / t_len) : vec3(1.0, 0.0, 0.0);
            vec3 world_b = cross(world_t, world_normal) * (tangent_attr.w < 0.0 ? -1.0 : 1.0);
            uint orient = voxel_face_encode_orient(face, world_t, world_b);
            voxel_face_cache_deposit(
                cell, face, final_data, 0u,
                tile_min, tile_ext, vertex_tint, orient, src_prio, has_uv
            );
        }
#endif
        return;
    }

    // Detect partial non-cube blocks automatically: a full 1x1x1 cube only has
    // vertices at {0, 1}^3 even after Sodium face culling, whereas any partial
    // block (door, trapdoor, anvil, candle, chain, glass pane, bars, sign, slab,
    // fence, carpet, chest, bamboo, vine, modded decor) has at least one interior
    // coordinate. Diagonal cross-quads (grass, flowers, sugar cane, ferns,
    // dripstone) get VOXEL_SHAPE_PLANT for exact X-plane intersection while still
    // recording exact Y-height bounds in voxel_shape_img.
    bool is_cross_quad = !is_fixed_shape && n_len > 1e-4 && max_of(abs(world_normal)) < 0.85;
    // Opposite diagonal vertices (0 and 2) of a planar cross-quad span its exact
    // (min, max) AABB: skip odd vertices to halve foliage voxel_shape_img atomics.
    if (is_cross_quad && (gl_VertexID & 1) != 0) {
        return;
    }
    bool has_interior = !is_fixed_shape
        && (is_cross_quad || any(greaterThan(min(local_v, 1.0 - local_v), vec3(0.02))));
    uint final_shape = corner_stair_shape;
    if (corner_stair_shape != 0u) {
        if (imageLoad(voxel_shape_img, cell).r != corner_stair_shape) {
            imageAtomicMax(voxel_shape_img, cell, corner_stair_shape);
        }
    } else if (!is_fixed_shape) {
        // Nudge 0.5/16 inward along the face normal so single-sided faces whose
        // neighbors were culled by Sodium (e.g. dirt_path/farmland top at 15/16,
        // carpets/vines at 1/16) quantize into the solid side of the face instead
        // of extruding a phantom 1/16th-block lip above the surface.
        vec3 inner_v = is_cross_quad
            ? local_v
            : clamp(local_v - world_normal * (0.5 / 16.0), vec3(0.0), vec3(1.0));
        vec3 scaled = inner_v * 16.0;
        uvec3 v_lo = uvec3(clamp(floor(scaled + 0.02), vec3(0.0), vec3(15.0)));
        uvec3 v_hi_m1 = uvec3(clamp(ceil(scaled - 0.02) - 1.0, vec3(0.0), vec3(15.0)));
        uint partial_bit = has_interior ? (1u << 30u) : 0u;
#if defined BLOCK_ENTITY_SHADOWS && defined BLOCKLIGHT_ENTITY_SHADOWS && defined RTGI_EMITTER_SAMPLING && defined RTGI_RESTIR_DI
#if defined PROGRAM_GBUFFERS_BLOCK || defined PROGRAM_SHADOW_BLOCK
        uint be_bit = (1u << 28u);
#elif defined PROGRAM_SHADOW
        uint be_bit = (renderStage == MC_RENDER_STAGE_BLOCK_ENTITIES) ? (1u << 28u) : 0u;
#else
        uint be_bit = 0u;
#endif
#else
        uint be_bit = 0u;
#endif
        uint sc = imageLoad(voxel_shape_img, cell).r;
        final_shape = sc;
        for (int iter = 0; iter < 16; ++iter) {
            uint desired;
            if ((sc >> 31u) == 0u) {
                desired = (1u << 31u) | partial_bit | be_bit | pack_emitter_aabb(v_lo, v_hi_m1);
            } else {
                uvec3 cur_lo = uvec3(sc & 15u, (sc >> 4u) & 15u, (sc >> 8u) & 15u);
                uvec3 cur_hi = uvec3((sc >> 12u) & 15u, (sc >> 16u) & 15u, (sc >> 20u) & 15u);
                uvec3 m_lo = min(cur_lo, v_lo);
                uvec3 m_hi = max(cur_hi, v_hi_m1);
                desired = (1u << 31u) | (sc & ((1u << 30u) | (1u << 28u))) | partial_bit | be_bit | pack_emitter_aabb(m_lo, m_hi);
            }
            if (desired == sc) {
                final_shape = sc;
                break;
            }
            uint observed = imageAtomicCompSwap(voxel_shape_img, cell, sc, desired);
            if (observed == sc) {
                final_shape = desired;
                break;
            }
            sc = observed;
            final_shape = sc;
        }
    }

    // Write voxel_img albedo once per quad for full cubes/stairs; also write
    // when an interior vertex upgrades a partial block to VOXEL_SHAPE_OTHER.
    if (!has_interior && (gl_VertexID & 3) != 0) {
        return;
    }

    bool is_translucent = (block_id == 1u || block_id == 5u || block_id == 14u || block_id == 15u
        || block_id == 2u || block_id == 3u || block_id == 4u
        || block_id == 31u || block_id == 126u
        || (80u <= block_id && block_id <= 96u));

    uint shape_class = is_fixed_shape
        ? fixed_shape
        : (is_cross_quad
            ? VOXEL_SHAPE_PLANT
            : (has_interior
                ? VOXEL_SHAPE_OTHER
                : ((81u <= block_id && block_id <= 96u) ? VOXEL_SHAPE_GLASS : VOXEL_SHAPE_CUBE)));
    uint face_priority = (world_normal.y > 0.5)
        ? 2u
        : ((world_normal.y < -0.5) ? 0u : 1u);

    // Skip redundant atlas texture fetches and atomic contention when the cell
    // already holds an emitter, a higher-ID/shape voxel, or a face of equal or
    // higher priority (e.g. shadow pass + gbuffer pass or duplicate side faces).
    uint header_bits = ((face_priority & 0x3u) << 17u)
        | ((shape_class & 0xFu) << 19u)
        | ((is_translucent ? 1u : 0u) << 23u)
        | ((block_id & 0x7Fu) << 24u);
    uint existing_voxel = imageLoad(voxel_img, cell).r;
    uint voxel_for_face = existing_voxel;
    if (existing_voxel < header_bits) {
        vec2 sample_uv = (mid_tex_coord != vec2(0.0)) ? mid_tex_coord : tex_coord;
        vec4 tex_sample = textureLod(tex, sample_uv, 0.0);
#if !defined PROGRAM_SHADOW_SOLID
        if (tex_sample.a < 0.1) {
            tex_sample = textureLod(tex, sample_uv, 2.0);
        }
        if (tex_sample.a < 0.1 && sample_uv != tex_coord) {
            tex_sample = textureLod(tex, tex_coord, 0.0);
        }
#endif
        vec3 albedo_srgb = (tex_sample.a > 0.05) ? (tex_sample.rgb * vertex_tint) : vertex_tint;
        vec3 linear_albedo = srgb_eotf_inv(clamp01(albedo_srgb));

        uint packed_data = pack_voxel_data(
            block_id,
            0.0,
            shape_class,
            linear_albedo,
            is_translucent,
            false,
            face_priority
        );
        voxel_for_face = max(existing_voxel, packed_data);

        uint previous = imageAtomicMax(voxel_img, cell, packed_data);
#if defined RTGI_EMITTER_SAMPLING && INFO >= 4
        // Bits 8..15 conservatively mark occupied 4x4x4 sub-bricks for 2-level
        // empty-space DDA skipping (used on screenshot tier INFO >= 4).
        if (previous == 0u) {
            ivec3 sub = (cell >> 2) & 1;
            uint mark_bits = 1u << (8u + uint(sub.x | (sub.y << 1) | (sub.z << 2)));
            ivec2 mark_texel = emitter_mark_texel(cell >> 3);
            if ((imageLoad(rtgi_emitter_marks_img, mark_texel).r & mark_bits) != mark_bits) {
                imageAtomicOr(rtgi_emitter_marks_img, mark_texel, mark_bits);
            }
        }
#endif
    }

#ifdef VOXEL_FACE_CACHE_ACTIVE
    // Water (1u) and clear glass (80u) use analytical Fresnel/absorption in
    // PT reflections and do not need block_atlas face-cache slots.
    if ((gl_VertexID & 3) == 0 && voxel_for_face != 0u
        && block_id != 1u && block_id != 80u
#ifdef PROGRAM_SHADOW
        && (((cell.x + cell.y + cell.z + frameCounter) & 7) == 0)
#endif
        && max_of(abs(cell - (rt_voxel_size >> 1))) <= voxel_face_cache_radius) {
        uint face = voxel_face_is_isotropic_cutout(block_id, shape_class)
            ? 0u
            : voxel_face_from_normal(world_normal);
#ifdef PROGRAM_SHADOW
        if (voxel_face_cache_is_fresh_shadow(cell, face, voxel_for_face, final_shape)) {
            return;
        }
#endif
        vec2 uv_half = abs(tex_coord - mid_tex_coord);
        bool has_uv = mid_tex_coord != vec2(0.0) && all(greaterThan(uv_half, vec2(1e-6)));
        vec2 tile_min = has_uv ? (mid_tex_coord - uv_half) : vec2(0.0);
        vec2 tile_ext = has_uv ? (2.0 * uv_half) : vec2(0.0);
        vec3 view_t = mat3(gl_ModelViewMatrix) * tangent_attr.xyz;
#ifdef PROGRAM_SHADOW
        vec3 raw_t = mat3(shadowModelViewInverse) * view_t;
        uint src_prio = 1u;
#else
        vec3 raw_t = mat3(gbufferModelViewInverse) * view_t;
        uint src_prio = 2u;
#endif
        float t_len = length(raw_t);
        vec3 world_t = t_len > 1e-4 ? (raw_t / t_len) : vec3(1.0, 0.0, 0.0);
        vec3 world_b = cross(world_t, world_normal) * (tangent_attr.w < 0.0 ? -1.0 : 1.0);
        uint orient = voxel_face_encode_orient(face, world_t, world_b);
        voxel_face_cache_deposit(
            cell, face, voxel_for_face, final_shape,
            tile_min, tile_ext, vertex_tint, orient, src_prio, has_uv
        );
    }
#endif
}

#endif // PROGRAM_SHADOW || PROGRAM_GBUFFERS_TERRAIN || PROGRAM_GBUFFERS_WATER || PROGRAM_GBUFFERS_BLOCK

#endif // INCLUDE_LIGHTING_VOXEL_UPDATE

