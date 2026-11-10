#if !defined INCLUDE_LIGHTING_VOXEL_CONSTANTS
#define INCLUDE_LIGHTING_VOXEL_CONSTANTS

// global.glsl included by parent program
#include "/include/utility/fast_math.glsl"

// Single-volume fine voxel grid layout: 1 block per voxel.
#ifndef RT_CLIPMAP_SIZE
#define RT_CLIPMAP_SIZE 128
#endif

const int rt_voxel_dim = RT_CLIPMAP_SIZE;
const ivec3 rt_voxel_size = ivec3(RT_CLIPMAP_SIZE);
const vec3 rt_voxel_size_f = vec3(float(RT_CLIPMAP_SIZE));

// Legacy aliases for compatibility
const int rt_clipmap_dim = rt_voxel_dim;
const ivec3 rt_clipmap_size = rt_voxel_size;
const vec3 rt_clipmap_size_f = rt_voxel_size_f;

// Voxel shape classification
const uint VOXEL_SHAPE_CUBE          = 0u; // Full 1x1x1 solid block
const uint VOXEL_SHAPE_SLAB_BOTTOM   = 1u; // Bottom half-slab (y in 0.0 .. 0.5)
const uint VOXEL_SHAPE_SLAB_TOP      = 2u; // Top half-slab (y in 0.5 .. 1.0)
// Stairs split by facing and half (4-bit shape field: 3, 9-15)
const uint VOXEL_SHAPE_STAIRS_B_N    = 3u;  // half=bottom, tall side north (z < 0.5)
const uint VOXEL_SHAPE_STAIRS_B_E    = 9u;  // half=bottom, tall side east  (x > 0.5)
const uint VOXEL_SHAPE_STAIRS_B_S    = 10u; // half=bottom, tall side south (z > 0.5)
const uint VOXEL_SHAPE_STAIRS_B_W    = 11u; // half=bottom, tall side west  (x < 0.5)
const uint VOXEL_SHAPE_STAIRS_T_N    = 12u; // half=top, tall side north
const uint VOXEL_SHAPE_STAIRS_T_E    = 13u; // half=top, tall side east
const uint VOXEL_SHAPE_STAIRS_T_S    = 14u; // half=top, tall side south
const uint VOXEL_SHAPE_STAIRS_T_W    = 15u; // half=top, tall side west
const uint VOXEL_SHAPE_PANE_OR_FENCE = 4u; // Thin fence, iron bars, or glass pane
const uint VOXEL_SHAPE_PLANT         = 5u; // Non-solid plant / flower / crop
const uint VOXEL_SHAPE_GLASS         = 6u; // Transparent full cube
const uint VOXEL_SHAPE_OTHER         = 7u; // Non-standard shape
const uint VOXEL_SHAPE_COVER         = 8u; // Thin covers (carpets, pressure plates, snow)

// Grid-snapped world-space origin (1 block per voxel)
vec3 rt_voxel_origin_world() {
    return floor(cameraPosition - vec3(float(rt_voxel_dim) * 0.5));
}

vec3 rt_voxel_origin_scene() {
    return rt_voxel_origin_world() - cameraPosition;
}

// Compatibility overloads
vec3 rt_clip_origin_world() {
    return rt_voxel_origin_world();
}
vec3 rt_clip_origin_world(int level) {
    return rt_voxel_origin_world();
}
vec3 rt_clip_origin_scene() {
    return rt_voxel_origin_scene();
}
vec3 rt_clip_origin_scene(int level) {
    return rt_voxel_origin_scene();
}

// Toroidal addressing
ivec3 rt_clip_texel(ivec3 cell) {
    vec3 wrapped = vec3(cell) - rt_voxel_size_f * floor(vec3(cell) / rt_voxel_size_f);
    return ivec3(wrapped);
}

bool rt_clip_contains_world(vec3 world_pos) {
    vec3 local = world_pos - rt_voxel_origin_world();
    return all(greaterThanEqual(local, vec3(0.0)))
        && all(lessThan(local, rt_voxel_size_f));
}

bool rt_clip_contains_world(vec3 world_pos, int level) {
    return rt_clip_contains_world(world_pos);
}

// Voxel space conversions: 1 block per voxel
vec3 scene_to_voxel_space(vec3 scene_pos) {
    return (scene_pos + cameraPosition - rt_voxel_origin_world());
}

vec3 voxel_to_scene_space(vec3 voxel_pos) {
    return voxel_pos + rt_voxel_origin_scene();
}

bool is_inside_voxel_grid(ivec3 voxel_coord) {
    return all(greaterThanEqual(voxel_coord, ivec3(0)))
        && all(lessThan(voxel_coord, rt_voxel_size));
}

ivec3 clamp_to_voxel_grid(ivec3 pos) {
    return clamp(pos, ivec3(0), rt_voxel_size - 1);
}

const float rt_scene_max_distance =
    float(RT_CLIPMAP_SIZE) * 0.5 * 1.73205080757;

const int voxel_dda_max_steps = (RT_CLIPMAP_SIZE * 7) / 4 + 4;

#endif // INCLUDE_LIGHTING_VOXEL_CONSTANTS
