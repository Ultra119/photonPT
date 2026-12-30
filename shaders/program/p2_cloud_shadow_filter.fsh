// Resolve the angular extent of the light on the completed shadow map.
#include "/include/global.glsl"
#include "/include/lighting/cloud_shadow_projection.glsl"

/* RENDERTARGETS: 8 */
layout(location = 0) out vec4 cloud_map;
in vec2 uv;
uniform sampler2D colortex8;
uniform vec3 light_dir;
uniform float sunAngle;
uniform int frameCounter;
#include "/include/utility/camera_motion.glsl"
#define CLOUD_D1_SETUP_SSBO
#include "/include/sky/clouds/scatter_clipmap.glsl"

void main() {
    // The weather field in BA has a different projection. Copy it exactly.
    cloud_map = texelFetch(colortex8, ivec2(gl_FragCoord.xy), 0);
#ifdef CLOUDS_VOLUMETRIC
    if (frameCounter > 4
        && cloud_state_origin.w > 0.5
        && cloud_state_meta.w > 0.5
        && dot(camera_delta(), camera_delta()) < 0.04
        && !any(isnan(cloud_map)) && !any(isinf(cloud_map))) {
        return;
    }
#endif
    if (light_dir.y <= 0.001 || length_squared(uv * 2.0 - 1.0) >= 1.0) {
        return;
    }

    // Approximate the footprint at sea level. Use the measured interception
    // height inside a shadow and the nominal cloud base across clear gaps.
    float height = mix(
        CLOUDS_VOLUMETRIC_ALTITUDE, cloud_intercept_height(cloud_map.xy),
        smoothstep(0.0, 0.25, 1.0 - cloud_map.x)
    );
    float angle = sunAngle < 0.5 ? SUN_ANGULAR_RADIUS : MOON_ANGULAR_RADIUS;
    // Clamp grazing-sun penumbra radius so the 12-tap Vogel disc never spreads
    // into discrete echoed shadow stripes when light_dir.y -> 0.
    float radius = min(
        height * tan(angle * degree)
            / (CLOUDS_SCALE * cloud_shadow_extent * max(light_dir.y, 0.22)),
        0.06
    );
    vec2 centre = unproject_cloud_shadow_offset(uv);

    // Average transmitted light over equal-area annuli in light space.
    // Opposite pairs preserve the disc centre under camera movement.
    const int pairs = 6;
    vec2 total = vec2(0.0);
    for (int i = 0; i < pairs; ++i) {
        float phi = float(i) * 2.39996323;
        float r = radius * sqrt((float(i) + 0.5) / float(pairs));
        vec2 offset = r * vec2(cos(phi), sin(phi));
        vec2 a = project_cloud_shadow_offset(centre + offset);
        vec2 b = project_cloud_shadow_offset(centre - offset);
        total += textureLod(colortex8, a, 0.0).xy
            + textureLod(colortex8, b, 0.0).xy;
    }
    cloud_map.xy = total / float(2 * pairs);
}
