/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/shadow:
  Render shadow map

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

#if (defined PROGRAM_SHADOW_ENTITIES || defined PROGRAM_SHADOW_BLOCK) && !defined COLORWHEEL
#define SHADOW_HAS_CAPTURE_GSH
#endif

#if defined SHADOW_HAS_CAPTURE_GSH
out vec2 v_uv;
flat out uint v_material_mask;
flat out vec3 v_tint;
out vec3 v_scene_pos;
flat out uint v_ent_flags;
#elif !defined PROGRAM_SHADOW_SOLID || defined COLORWHEEL
out vec2 uv;

flat out uint material_mask;
flat out vec3 tint;
#endif

// --------------
//   Attributes
// --------------

attribute vec3 at_midBlock;
attribute vec4 at_tangent;
attribute vec3 mc_Entity;
attribute vec2 mc_midTexCoord;

// ------------
//   Uniforms
// ------------

uniform sampler2D tex;
uniform sampler2D noisetex;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;

uniform vec3 cameraPosition;

uniform float near;
uniform float far;

uniform float frameTimeCounter;
uniform int frameCounter;
uniform float rainStrength;
uniform float wetness;

uniform vec2 taa_offset;
uniform vec3 light_dir;

uniform float world_age;
uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;
uniform float biome_temperature;
uniform float biome_humidity;

// R32UI supports imageAtomicMax(), which resolves concurrent voxel writes
// from multiple vertices deterministically.

uniform int renderStage;
#if defined PROGRAM_SHADOW_ENTITIES && !defined COLORWHEEL
uniform int entityId;
#elif defined PROGRAM_SHADOW_BLOCK && !defined COLORWHEEL
uniform int blockEntityId;
#endif

// ------------
//   Includes
// ------------

#include "/include/lighting/shadows/distortion.glsl"
#include "/include/vertex/displacement.glsl"

#include "/include/lighting/voxel/voxel_update.glsl"

void main() {
#if defined PROGRAM_SHADOW_SOLID && !defined COLORWHEEL
    vec2 uv = (gl_TextureMatrix[0] * gl_MultiTexCoord0).xy;
    uint raw_material_mask = uint(max0(mc_Entity.x - 10000.0));
    uint material_mask = raw_material_mask & 0xFFu;
    vec3 tint = gl_Color.rgb;
#elif defined SHADOW_HAS_CAPTURE_GSH
    vec2 uv = (gl_TextureMatrix[0] * gl_MultiTexCoord0).xy;
    uint raw_material_mask = uint(max0(mc_Entity.x - 10000.0));
    uint material_mask = raw_material_mask & 0xFFu;
    vec3 tint = gl_Color.rgb;
    v_uv = uv;
    v_material_mask = material_mask;
    v_tint = tint;
#else
    uv = (gl_TextureMatrix[0] * gl_MultiTexCoord0).xy;
    uint raw_material_mask = uint(max0(mc_Entity.x - 10000.0));
    material_mask = raw_material_mask & 0xFFu;
    tint = gl_Color.rgb;
#endif

#if !defined PROGRAM_SHADOW_ENTITIES
    update_rt_voxel_grid(raw_material_mask, tint, at_midBlock, clamp01(gl_MultiTexCoord1.xy * (1.0 / 240.0)), mc_midTexCoord, uv, at_tangent);
#endif

    vec3 pos = transform(gl_ModelViewMatrix, gl_Vertex.xyz);

#if defined SHADOW_HAS_CAPTURE_GSH
    v_scene_pos = (shadowModelViewInverse * vec4(pos, 1.0)).xyz;
#if defined PROGRAM_SHADOW_ENTITIES
    uint ent_skip = (entityId == 10102) ? 1u : 0u; // skip lightning bolts
    uint ent_trans = (entityId == 10064) ? 2u : 0u; // slime translucent shadow
    v_ent_flags = ent_skip | ent_trans | ((uint(max(entityId, 0)) & 0xFFFFu) << 16u);
#else
    uint be_skip = voxel_emitter_id(material_mask) ? 1u : 0u;
    v_ent_flags = be_skip | 4u | ((uint(max(blockEntityId, 0)) & 0xFFFFu) << 16u);
#endif
#endif

#if defined WORLD_NETHER
    // No shadows, discard vertices now (after entity capture inputs are populated)
    gl_Position = vec4(-1.0);
    return;
#endif

    bool is_top_vertex = uv.y < mc_midTexCoord.y;

#if !defined PROGRAM_SHADOW_ENTITIES
    // Skip expensive shadowModelViewInverse/animate_vertex/shadowModelView
    // round-trip for static solid terrain and distant foliage (>96m, where
    // 1cm leaf/plant sway is sub-texel in the distorted shadow map).
    bool has_vertex_animation = false;
    if (dot(pos, pos) < sqr(96.0)) {
#if !defined PROGRAM_SHADOW_SOLID
#ifdef WATER_DISPLACEMENT
        has_vertex_animation = has_vertex_animation || material_mask == MATERIAL_WATER;
#endif
#ifdef WAVING_PLANTS
        has_vertex_animation = has_vertex_animation
            || material_mask == MATERIAL_SMALL_PLANTS
            || material_mask == MATERIAL_OPEN_EYEBLOSSOM
            || material_mask == MATERIAL_TALL_PLANTS_LOWER
            || material_mask == MATERIAL_TALL_PLANTS_UPPER;
#endif
#endif
#ifdef WAVING_LEAVES
        has_vertex_animation = has_vertex_animation || material_mask == MATERIAL_LEAVES;
#endif
    }
    if (has_vertex_animation) {
        pos = transform(shadowModelViewInverse, pos);
        pos = pos + cameraPosition;
        pos = animate_vertex(
            pos,
            is_top_vertex,
            clamp01(rcp(240.0) * gl_MultiTexCoord1.y),
            material_mask
        );
        pos = pos - cameraPosition;
        pos = transform(shadowModelView, pos);
    }
#endif

    vec3 shadow_clip_pos = project_ortho(gl_ProjectionMatrix, pos);
    shadow_clip_pos = distort_shadow_space(shadow_clip_pos);

    gl_Position = vec4(shadow_clip_pos, 1.0);
}
