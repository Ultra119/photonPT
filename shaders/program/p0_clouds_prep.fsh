// Cache the weather field once, before either the shadow or camera march.
#include "/include/global.glsl"
#include "/include/sky/clouds/parameters.glsl"

/* RENDERTARGETS: 8 */
layout(location = 0) out vec4 cloud_map;
in vec2 uv;
flat in CloudsParameters clouds_params;

uniform sampler2D noisetex;
#include "/include/utility/camera_motion.glsl"
uniform float rainStrength;
uniform float world_age;

#include "/include/sky/clouds/coverage_map.glsl"

void main() {
    cloud_map = vec4(1.0, 0.0, render_clouds_coverage_map(uv));
}
