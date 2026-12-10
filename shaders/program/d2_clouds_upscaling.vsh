/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d2_clouds_upscaling:
  Temporal upscaling for clouds
  Create combined depth buffer (DH)

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

out vec2 uv;

void main() {
    uv = gl_MultiTexCoord0.xy;

#if defined LOD_MOD_ACTIVE && defined TAA
    // Preserve full-resolution scene history while clouds and LoD depth
    // continue to use the lower-left TAAU raster rectangle.
    uv /= taau_render_scale;
    vec2 vertex_pos = gl_Vertex.xy;
#else
    vec2 vertex_pos = gl_Vertex.xy * taau_render_scale;
#endif
    gl_Position = vec4(vertex_pos * 2.0 - 1.0, 0.0, 1.0);
}
