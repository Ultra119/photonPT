// Full-screen LDR morphological edge anti-aliasing (composite21, AA_MODE == MLAA).

#include "/include/global.glsl"

layout(location = 0) out vec3 scene_color;

/* RENDERTARGETS: 0 */

in vec2 uv;

uniform sampler2D colortex0;

#include "/include/utility/color.glsl"
#include "/include/post_processing/morph_aa.glsl"

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);
    ivec2 tex_size = textureSize(colortex0, 0);
    scene_color = morph_aa_ldr(colortex0, texel, tex_size);
}

#if AA_MODE != AA_MODE_MLAA
#error "composite21 (MLAA) should be disabled unless AA_MODE == AA_MODE_MLAA"
#endif
