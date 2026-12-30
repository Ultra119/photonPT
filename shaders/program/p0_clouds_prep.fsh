// Cache the weather field once, before either the shadow or camera march.
#include "/include/global.glsl"
#include "/include/sky/clouds/parameters.glsl"

/* RENDERTARGETS: 8 */
layout(location = 0) out vec4 cloud_map;
in vec2 uv;
flat in CloudsParameters clouds_params;

uniform sampler2D noisetex;
uniform sampler2D colortex8;
#include "/include/utility/camera_motion.glsl"
uniform int frameCounter;
uniform float rainStrength;
uniform float world_age;

#define CLOUD_D1_SETUP_SSBO
#include "/include/sky/clouds/scatter_clipmap.glsl"
#include "/include/sky/clouds/coverage_map.glsl"

void main() {
    vec4 prev = texelFetch(colortex8, ivec2(gl_FragCoord.xy), 0);
    if (frameCounter > 4
        && cloud_state_origin.w > 0.5
        && cloud_state_meta.w > 0.5
        && abs(cloud_state_meta.y - world_age) < 0.02
        && dot(camera_delta(), camera_delta()) < 0.04
        && !any(isnan(prev)) && !any(isinf(prev))) {
        cloud_map = prev;
        return;
    }
    cloud_map = vec4(prev.xy, render_clouds_coverage_map(uv));
}
