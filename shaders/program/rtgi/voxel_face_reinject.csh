// Persistent ceiling & behind-camera geometry re-injection + frame-1 frustum
// eviction for World-Space Face Cache SSBO (bufferObject.7).
//
// Runs right after gbuffers_terrain/shadow and before deferred_b (emitter
// index) and deferred1_a (RTGI trace), so thick -Y ceilings and behind-camera
// rooms persist automatically for BOTH RTGI and PT Reflections with 0 changes
// to DDA hot loops.

#include "/include/global.glsl"

#if defined RTGI_WORLD_CACHE || defined PT_REFLECTIONS

const ivec3 workGroups = ivec3(8192, 1, 1);
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

uniform sampler2D depthtex1;
uniform sampler2D colortex1;
#ifdef SPECULAR_MAPPING
uniform sampler2D colortex2;
#endif

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform vec3 cameraPosition;
uniform int frameCounter;
uniform float near;
uniform float far;

#include "/include/utility/encoding.glsl"
#include "/include/surface/material.glsl"
#include "/include/lighting/voxel/voxel_storage.glsl"
#include "/include/lighting/voxel/voxel_face_cache.glsl"

#ifdef RTGI_WORLD_CACHE
#include "/include/lighting/rt/rtgi_world_cache.glsl"
#endif

layout(r32ui) uniform uimage3D voxel_img;
layout(r32ui) uniform uimage3D voxel_shape_img;

#ifdef RTGI_EMITTER_SAMPLING
#include "/include/lighting/voxel/emitter_index_layout.glsl"
layout(r32ui) uniform uimage2D rtgi_emitter_marks_img;
#endif

// Project a scene-space point into screen space and compare against depthtex1.
// Returns true when strictly inside the active viewport in front of near plane.
bool project_scene_to_depth(
    vec3 pt_scene, out ivec2 out_px, out float out_pt_z, out float out_scene_z
) {
    out_px = ivec2(0);
    out_pt_z = 0.0;
    out_scene_z = 0.0;

    vec3 pt_view = (gbufferModelView * vec4(pt_scene, 1.0)).xyz;
    if (pt_view.z >= -0.25) {
        return false;
    }
    vec4 clip = gbufferProjection * vec4(pt_view, 1.0);
    if (clip.w <= 1e-4) {
        return false;
    }
    vec3 ndc = clip.xyz / clip.w;
    if (!all(lessThan(abs(ndc.xy), vec2(0.95))) || ndc.z < -1.0 || ndc.z > 1.0) {
        return false;
    }
    vec2 screen_uv = ndc.xy * 0.5 + 0.5;
    ivec2 full_size = textureSize(depthtex1, 0);
    ivec2 active_size = max(ivec2(vec2(full_size) * taau_render_scale), ivec2(1));
    out_px = clamp(ivec2(screen_uv * vec2(active_size)), ivec2(0), active_size - 1);
    float d_raw = texelFetch(depthtex1, out_px, 0).r;
    if (d_raw >= 1.0 - 1e-6) {
        out_scene_z = 1e6;
    } else {
        vec4 sv = gbufferProjectionInverse * vec4(ndc.xy, d_raw * 2.0 - 1.0, 1.0);
        out_scene_z = -sv.z / max(sv.w, 1e-6);
    }
    out_pt_z = -pt_view.z;
    return true;
}

// Project a camera-facing cached face center into screen space (for U1 LabPBR capture).
bool project_face_to_depth(
    ivec3 voxel_cell, uint face, out ivec2 out_px, out float out_face_z, out float out_scene_z
) {
    vec3 face_n = voxel_face_normal(face);
    vec3 face_scene = voxel_to_scene_space(vec3(voxel_cell) + vec3(0.5) + 0.48 * face_n);
    vec3 eye_scene = gbufferModelViewInverse[3].xyz;
    vec3 to_eye = eye_scene - face_scene;
    float dist_sq = dot(to_eye, to_eye);
    if (dist_sq <= 0.25 || dot(face_n, to_eye) <= 0.15 * sqrt(dist_sq)) {
        out_px = ivec2(0);
        out_face_z = 0.0;
        out_scene_z = 0.0;
        return false;
    }
    return project_scene_to_depth(face_scene, out_px, out_face_z, out_scene_z);
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= voxel_face_cache_size || idx >= voxel_face_slots.length()) {
        return;
    }

    uvec4 w0 = voxel_face_slots[idx].w0;
    if (w0.x == 0u) {
        return;
    }

    uint state = voxel_face_slots[idx].w1.w;
    bool seen = (state & voxel_face_cache_seen_bit) != 0u;
    uint stale = state & 0xFFFFu;

    ivec3 cam_int = voxel_face_camera_int();
    uint face;
    ivec3 world_cell = voxel_face_reconstruct_cell(w0.y, cam_int, face);
    ivec3 voxel_cell = world_cell - cam_int + (rt_voxel_size >> 1);

    // Evict entries that moved outside the active clipmap or cache radius.
    if (!is_inside_voxel_grid(voxel_cell)
        || max_of(abs(world_cell - cam_int)) > (voxel_face_cache_radius + 8)) {
        voxel_face_slots[idx].w0 = uvec4(0u);
        voxel_face_slots[idx].w1 = uvec4(0u);
        return;
    }

    if (seen) {
        // Refreshed this frame by shadow/gbuffers_terrain (or by gbuffers_water
        // at the end of the previous frame, after deferred_a). Sync latest
        // voxel_img/voxel_shape_img, clear seen bit, and detect real geometry
        // or emitter edits for U2 WorldCache invalidation + U1 LabPBR capture.
        uint live_vox = imageLoad(voxel_img, voxel_cell).r;
        uint live_shape = imageLoad(voxel_shape_img, voxel_cell).r;
        voxel_face_slots[idx].w1.w = 0u;

        // Slots written by gbuffers_water on the previous frame (stained glass,
        // glass panes) run after deferred_a, so live_vox may be 0u here until
        // gbuffers_water runs later this frame: re-inject cleanly without
        // wiping w0.w or firing a spurious WorldCache invalidation.
        if (live_vox == 0u) {
            if (w0.z != 0u) {
                imageAtomicMax(voxel_img, voxel_cell, w0.z);
                if (w0.w != 0u && live_shape == 0u) {
                    imageAtomicMax(voxel_shape_img, voxel_cell, w0.w);
                }
            }
            return;
        }

        uint old_bid = (w0.z >> 24u) & 0x7Fu;
        uint live_bid = (live_vox >> 24u) & 0x7Fu;
        bool is_translucent_slot = (old_bid == 1u || (old_bid >= 80u && old_bid <= 96u) || old_bid == 99u)
            || (live_bid == 1u || (live_bid >= 80u && live_bid <= 96u) || live_bid == 99u);
        bool id_changed = (live_vox >> 24u) != (w0.z >> 24u);
        bool shape_changed = !is_translucent_slot
            && live_shape != 0u && w0.w != 0u && live_shape != w0.w;
        bool geom_changed = id_changed || shape_changed;
        bool emitter_changed = id_changed && ((w0.z >> 31u) != (live_vox >> 31u));
        if (live_vox != w0.z) {
            voxel_face_slots[idx].w0.z = live_vox;
        }
        if (live_shape != 0u || id_changed) {
            voxel_face_slots[idx].w0.w = live_shape;
        }

#ifdef RTGI_WORLD_CACHE
        if (geom_changed) {
            world_cache_invalidate_neighborhood(world_cell, emitter_changed, frameCounter);
        }
#endif

        // U1 PBR metadata capture into bufferObject.7 w1.z bits 22..31:
        // uses LabPBR/OldPBR colortex2 when authored, falling back cleanly to
        // balanced vanilla hardcoded roughness/metalness from colortex1.
        uint cur_w1z = voxel_face_slots[idx].w1.z;
        if ((cur_w1z & (1u << 31u)) == 0u || geom_changed) {
            ivec2 px;
            float face_z, scene_z;
            if (project_face_to_depth(voxel_cell, face, px, face_z, scene_z)
                && abs(scene_z - face_z) < 0.65) {
                float pbr_rough = 0.85;
                bool pbr_metal = false;
                float pbr_em = 0.0;
                bool has_spec_map = false;
#ifdef SPECULAR_MAPPING
                vec4 g2 = texelFetch(colortex2, px, 0);
                vec4 spec = vec4(unpack_unorm_2x8(g2.z), unpack_unorm_2x8(g2.w));
#if defined POM && defined POM_SHADOW
                spec.a = fract(spec.a * 2.0);
#endif
#if TEXTURE_FORMAT == TEXTURE_FORMAT_LAB
                bool empty_spec = max_of(spec.rgb) < (0.5 / 255.0)
                    && (spec.a < (0.5 / 255.0) || spec.a > (254.5 / 255.0));
                if (!empty_spec) {
                    pbr_rough = max(sqr(1.0 - spec.r), 0.002);
                    pbr_metal = spec.g >= (229.5 / 255.0);
                    pbr_em = (spec.a < (254.5 / 255.0)) ? spec.a : 0.0;
                    has_spec_map = true;
                }
#else
                bool empty_spec = max_of(spec.rgb) < (0.5 / 255.0);
                if (!empty_spec) {
                    pbr_rough = max(sqr(1.0 - spec.r), 0.002);
                    pbr_metal = spec.g > 0.5;
                    pbr_em = spec.b;
                    has_spec_map = true;
                }
#endif
#endif
                if (!has_spec_map) {
                    vec4 g1 = texelFetch(colortex1, px, 0);
                    vec2 gb0 = unpack_unorm_2x8(g1.x);
                    vec2 gb1 = unpack_unorm_2x8(g1.y);
                    vec3 alb_srgb = vec3(gb0, gb1.x);
                    uint mm = uint(round(255.0 * gb1.y));
                    material_vanilla_pbr_summary(mm, alb_srgb, pbr_rough, pbr_metal);
                }
                uint r4 = uint(clamp(round(pbr_rough * 15.0), 0.0, 15.0));
                uint m1 = pbr_metal ? 1u : 0u;
                uint e4 = uint(clamp(round(pbr_em * 15.0), 0.0, 15.0));
                uint pbr_bits = (r4 << 22u) | (m1 << 26u) | (e4 << 27u) | (1u << 31u);
                voxel_face_slots[idx].w1.z = (cur_w1z & 0x003FFFFFu) | pbr_bits;
            }
        }
        return;
    }

    // Keep cached faces inside the active radius alive indefinitely (only evict
    // when moving out of range or when live depthtex1 sees empty air on frame 1),
    // capping stale at 65534 for LRU slot replacement without ever turning
    // overhead ceilings grey after a few seconds.
    stale = min(stale + 1u, 65534u);

    uint cur_voxel = imageLoad(voxel_img, voxel_cell).r;
    bool was_emitter = (w0.z >> 31u) != 0u;

    // Frame-1 eviction of broken blocks / opened doors / removed emitters:
    // Test the BLOCK CENTER (voxel_cell + 0.5) regardless of face normal so
    // back-facing slots cached by shadow.vsh are evicted on the exact same frame
    // as front-facing slots (preventing phantom emitter/cube re-injection!).
    // Guarded by cur_voxel == 0u so live visible partial blocks (torches/fences)
    // whose front face rendered this frame are never falsely evicted.
    if (cur_voxel == 0u) {
        uint slot_bid = (w0.z >> 24u) & 0x7Fu;
        bool is_translucent_glass = (slot_bid >= 80u && slot_bid <= 96u) || slot_bid == 99u;
        bool is_non_solid_plant = (slot_bid >= 2u && slot_bid <= 4u)
            || slot_bid == 14u || slot_bid == 15u
            || slot_bid == 58u || slot_bid == 102u || slot_bid == 127u;
        ivec2 px;
        float center_z, scene_z;
        vec3 center_scene = voxel_to_scene_space(vec3(voxel_cell) + vec3(0.5));
        bool evicted = false;
        if ((!is_translucent_glass || stale >= 2u)
            && project_scene_to_depth(center_scene, px, center_z, scene_z)
            && scene_z > center_z + 0.20) {
            evicted = true;
        } else if (was_emitter && face != 2u) {
            // Non-ceiling emitters are always rendered 360-deg by shadow.vsh
            // (shadow.culling=false); if absent from voxel_img, the light was
            // broken (even if broken off-center or while turning away!).
            evicted = true;
        }
        if (evicted) {
            voxel_face_slots[idx].w0 = uvec4(0u);
            voxel_face_slots[idx].w1 = uvec4(0u);
#ifdef RTGI_WORLD_CACHE
            if (!is_non_solid_plant) {
                world_cache_invalidate_neighborhood(world_cell, was_emitter, frameCounter);
            }
#endif
            return;
        }
    }

    // Persist staleness and re-stamp into voxel_img if this frame's passes
    // skipped the cell (e.g. thick -Y ceiling culled by Sodium shadow pass +
    // frustum-culled while player looks down). Never re-inject non-ceiling
    // emitters (shadow.vsh already renders all live emitters every frame).
    voxel_face_slots[idx].w1.w = stale;

    uint packed_voxel = w0.z;
    if (packed_voxel == 0u || (was_emitter && face != 2u)) {
        return;
    }

    if (cur_voxel == 0u) {
        uint prev = imageAtomicMax(voxel_img, voxel_cell, packed_voxel);
        uint packed_shape = w0.w;
        if (packed_shape != 0u && imageLoad(voxel_shape_img, voxel_cell).r == 0u) {
            imageAtomicMax(voxel_shape_img, voxel_cell, packed_shape);
        }
#ifdef RTGI_EMITTER_SAMPLING
        uint mark_bits = 0u;
#if INFO >= 4
        if (prev == 0u) {
            ivec3 sub = (voxel_cell >> 2) & 1;
            mark_bits |= 1u << (8u + uint(sub.x | (sub.y << 1) | (sub.z << 2)));
        }
#endif
        if (emitter_index_member(packed_voxel) && !emitter_index_member(prev)) {
            mark_bits |= 1u;
        }
        if (mark_bits != 0u) {
            ivec2 mark_texel = emitter_mark_texel(voxel_cell >> 3);
            if ((imageLoad(rtgi_emitter_marks_img, mark_texel).r & mark_bits) != mark_bits) {
                imageAtomicOr(rtgi_emitter_marks_img, mark_texel, mark_bits);
            }
        }
#endif
    }
}

#else

const ivec3 workGroups = ivec3(1, 1, 1);
layout(local_size_x = 1) in;
void main() {}

#endif
