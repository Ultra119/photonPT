#if !defined INCLUDE_LIGHTING_RT_RT_AO
#define INCLUDE_LIGHTING_RT_RT_AO

// Short-range voxel contact ambient occlusion.

#include "/include/utility/geometry.glsl"
#include "/include/utility/random.glsl"
#include "voxel_dda.glsl"

#ifndef RT_AO_STRENGTH
#define RT_AO_STRENGTH 0.50
#endif
#ifndef RT_AO_RADIUS
#define RT_AO_RADIUS 0.75
#endif
#ifndef RT_AO_RAYS
#define RT_AO_RAYS 4
#endif

float compute_rt_ao(
    vec3 scene_pos,
    vec3 geometric_normal,
    vec2 dither,
    usampler3D voxel_grid
) {
    if (RT_AO_STRENGTH <= 0.0) return 1.0;

    vec3 normal = normalize(geometric_normal);
    vec3 origin = scene_to_voxel_space(scene_pos) + normal * voxel_receiver_bias;
    ivec3 start_cell = ivec3(floor(origin));
    if (!is_inside_voxel_grid(start_cell)) return 1.0;
    uint start_payload = texelFetch(voxel_grid, start_cell, 0).r;
    mat3 basis = build_orthonormal_basis(normal);
    float blocked = 0.0;

    for (int i = 0; i < RT_AO_RAYS + int(dither.x < -1.0); ++i) {
        vec2 u = r2(i, dither);
        float radius = sqrt(u.x);
        float phi = tau * u.y;
        vec3 local_dir = vec3(
            radius * cos(phi),
            radius * sin(phi),
            sqrt(max0(1.0 - u.x))
        );
        vec3 ray_dir = normalize(basis * local_dir);

        float hit_dist;
        if (trace_any_hit_cached(voxel_grid, origin, start_payload,
                                 ray_dir, RT_AO_RADIUS, hit_dist)) {
            // Smooth quadratic physical distance falloff: full occlusion in
            // tight creases (hit_dist -> 0), feathering smoothly to 0 at RT_AO_RADIUS.
            float rel = clamp01(hit_dist / RT_AO_RADIUS);
            blocked += 1.0 - rel * rel;
        }
    }

    return clamp01(1.0 - RT_AO_STRENGTH * blocked / float(RT_AO_RAYS));
}

#endif // INCLUDE_LIGHTING_RT_RT_AO
