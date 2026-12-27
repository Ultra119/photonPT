// Persistent ceiling & behind-camera geometry re-injection + frame-1 frustum
// eviction for World-Space Face Cache SSBO (bufferObject.7).
//
// Runs right after gbuffers_terrain/shadow and before deferred_b (emitter
// index) and deferred1_a (RTGI trace), so thick -Y ceilings and behind-camera
// rooms persist automatically for BOTH RTGI and PT Reflections with 0 changes
// to DDA hot loops.

#include "/include/global.glsl"

#if defined RTGI_WORLD_CACHE || defined PT_REFLECTIONS

const ivec3 workGroups = ivec3(4096, 1, 1);
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

uniform sampler2D depthtex1;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform vec3 cameraPosition;
uniform float near;
uniform float far;

#include "/include/lighting/voxel/voxel_storage.glsl"
#include "/include/lighting/voxel/voxel_face_cache.glsl"

layout(r32ui) uniform uimage3D voxel_img;
layout(r32ui) uniform uimage3D voxel_shape_img;

#ifdef RTGI_EMITTER_SAMPLING
#include "/include/lighting/voxel/emitter_index_layout.glsl"
layout(r32ui) uniform uimage2D rtgi_emitter_marks_img;
#endif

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
        // Refreshed this frame by shadow or gbuffers_terrain: sync latest
        // voxel_shape_img (handles dynamic corner/straight stair & door changes),
        // clear seen bit, and reset staleness for the next frame.
        voxel_face_slots[idx].w0.w = imageLoad(voxel_shape_img, voxel_cell).r;
        voxel_face_slots[idx].w1.w = 0u;
        return;
    }

    // Keep cached faces inside the active radius alive indefinitely (only evict
    // when moving out of range or when live depthtex1 sees empty air on frame 1),
    // capping stale at 65534 for LRU slot replacement without ever turning
    // overhead ceilings grey after a few seconds.
    stale = min(stale + 1u, 65534u);

    // Frame-1 eviction of broken blocks / opened doors: if a camera-facing
    // cached face projects cleanly inside the current view frustum and the
    // live opaque depth buffer sees empty air strictly past it, evict it now.
    vec3 face_n = voxel_face_normal(face);
    vec3 face_scene = voxel_to_scene_space(vec3(voxel_cell) + vec3(0.5) + 0.48 * face_n);
    vec3 eye_scene = gbufferModelViewInverse[3].xyz;
    vec3 to_eye = eye_scene - face_scene;
    float dist_sq = dot(to_eye, to_eye);
    if (dist_sq > 0.25 && dot(face_n, to_eye) > 0.15 * sqrt(dist_sq)) {
        vec3 face_view = (gbufferModelView * vec4(face_scene, 1.0)).xyz;
        if (face_view.z < -0.25) {
            vec4 clip = gbufferProjection * vec4(face_view, 1.0);
            if (clip.w > 1e-4) {
                vec3 ndc = clip.xyz / clip.w;
                if (all(lessThan(abs(ndc.xy), vec2(0.92))) && ndc.z >= -1.0 && ndc.z <= 1.0) {
                    vec2 screen_uv = ndc.xy * 0.5 + 0.5;
                    ivec2 full_size = textureSize(depthtex1, 0);
                    ivec2 active_size = max(ivec2(vec2(full_size) * taau_render_scale), ivec2(1));
                    ivec2 px = clamp(ivec2(screen_uv * vec2(active_size)), ivec2(0), active_size - 1);
                    float d_raw = texelFetch(depthtex1, px, 0).r;
                    float scene_depth;
                    if (d_raw >= 1.0 - 1e-6) {
                        scene_depth = 1e6;
                    } else {
                        vec4 sv = gbufferProjectionInverse * vec4(ndc.xy, d_raw * 2.0 - 1.0, 1.0);
                        scene_depth = -sv.z / max(sv.w, 1e-6);
                    }
                    // Live opaque depth passes strictly beyond this face -> block
                    // is gone (broken block / opened door / removed ceiling).
                    if (scene_depth > (-face_view.z) + 0.65) {
                        voxel_face_slots[idx].w0 = uvec4(0u);
                        voxel_face_slots[idx].w1 = uvec4(0u);
                        return;
                    }
                }
            }
        }
    }

    // Persist staleness and re-stamp into voxel_img if this frame's passes
    // skipped the cell (e.g. thick -Y ceiling culled by Sodium shadow pass +
    // frustum-culled while player looks down).
    voxel_face_slots[idx].w1.w = stale;

    uint packed_voxel = w0.z;
    if (packed_voxel == 0u) {
        return;
    }

    uint cur_voxel = imageLoad(voxel_img, voxel_cell).r;
    if (cur_voxel == 0u) {
        uint prev = imageAtomicMax(voxel_img, voxel_cell, packed_voxel);
        uint packed_shape = w0.w;
        if (packed_shape != 0u && imageLoad(voxel_shape_img, voxel_cell).r == 0u) {
            imageAtomicMax(voxel_shape_img, voxel_cell, packed_shape);
        }
#ifdef RTGI_EMITTER_SAMPLING
        uint mark_bits = 0u;
        if (prev == 0u) {
            ivec3 sub = (voxel_cell >> 2) & 1;
            mark_bits |= 1u << (8u + uint(sub.x | (sub.y << 1) | (sub.z << 2)));
        }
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
