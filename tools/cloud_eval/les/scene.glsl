// Fixed UCLA-LES close view. No procedural field, weather or game passes.
#define WORLD_OVERWORLD
#define PROGRAM_DEFERRED1
#include "/include/global.glsl"

uniform sampler3D depthtex0;
uniform sampler3D liquid_water;
uniform sampler2D colortex8;
uniform mat4 shadowModelView, shadowModelViewInverse, gbufferModelViewInverse;
uniform float eyeAltitude;
const int moonPhase = 0;
const float rainStrength = 0.0; // Required by the shared atmosphere LUT.
uniform vec3 sun_dir;
uniform vec3 light_dir;
uniform vec3 moon_dir;
const vec3 sun_color = vec3(28.0);
const vec3 moon_color = vec3(1.1437219, 1.2652819, 1.8504258);
uniform vec3 sky_color;
uniform vec3 sky_radiance;

#define ATMOSPHERE_SCATTERING_LUT depthtex0
#include "/include/sky/atmosphere.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/camera_motion.glsl"
#include "/include/lighting/cloud_shadow_projection.glsl"

const float base_radius = planet_radius + 850.0;
const float thickness = 1400.0;
const float extinction_per_density = 0.11;
const vec3 ground_albedo = vec3(0.19, 0.20, 0.17);

// The shell origin is the tangent plane at its bottom. Avoid subtracting
// two planet-sized radii to resolve heights within a 25 m cell.
float cloud_height(vec3 pos) {
    float y = base_radius + pos.y;
    float xz2 = dot(pos.xz, pos.xz);
    return pos.y + xz2 / (sqrt(y * y + xz2) + y);
}

vec3 water_coord(vec3 pos, float h) {
    vec2 world = pos.xz + camera_world_xz() * CLOUDS_SCALE;
    return vec3(world / 6400.0, h / thickness);
}

float sample_cloud_density(vec3 pos, float lod) {
    float h = cloud_height(pos);
    if (h <= 0.0 || h >= thickness) return 0.0;
    return textureLod(liquid_water, water_coord(pos, h), lod).r;
}

float cloud_view_density(vec3 pos, float t) {
    const float limit = CLOUDS_VOLUMETRIC_DISTANCE;
    return sample_cloud_density(pos, 0.0) * (1.0 - smoothstep(0.58 * limit, limit, t));
}

vec2 cloud_view_interval(vec3 eye, vec3 dir) {
    float r = length(eye);
    if (r < base_radius && intersect_sphere(eye, dir, min(r - 10.0, planet_radius)).y >= 0.0) {
        return vec2(0.0);
    }
    return intersect_spherical_shell(eye, dir, base_radius, base_radius + thickness);
}

// Ground visibility only. The camera and secondary rays use the water field directly.
vec2 render_cloud_shadow_map(vec2 uv) {
    if (length_squared(uv * 2.0 - 1.0) >= 1.0) return vec2(1.0, 0.0);
    vec2 offset = unproject_cloud_shadow_offset(uv) * cloud_shadow_extent;
    vec3 origin = transform(shadowModelViewInverse, vec3(offset, 1.0));
    origin.y += eyeAltitude - SEA_LEVEL;
    origin = origin * CLOUDS_SCALE + vec3(0.0, planet_radius, 0.0);
    float first = intersect_sphere(origin, light_dir, base_radius).y;
    float last = intersect_sphere(origin, light_dir, base_radius + thickness).y;
    origin.y -= base_radius;
    vec2 shadow = vec2(1.0, 0.0);
    const int steps = 14;
    float ds = (last - first) / float(steps);
    for (int i = 0; i < steps && shadow.x > 0.005; ++i) {
        vec3 p = origin + light_dir * (first + ds * (float(i) + 0.5));
        float tr = exp(-extinction_per_density * ds * sample_cloud_density(p, 0.0));
        shadow.x *= tr;
        shadow.y = mix((850.0 + cloud_height(p)) / cloud_height_range, shadow.y, tr);
    }
    return shadow;
}

// Approximate in-scattered airlight with the same clear-sky LUT as the background.
vec3 clouds_aerial_perspective(
    vec3 scattering, float transmission, vec3 eye, vec3 hit, vec3 dir, vec3 sky
) {
    float altitude;
    vec2 mass = atmosphere_segment_airmass(eye, dir, length(hit - eye), altitude);
    vec3 tr = clamp01(exp(-air_extinction_coefficients * mass.xyx));
    return scattering * tr + sky * (1.0 - transmission) * (1.0 - tr);
}

// Integrate the finite solar disc in light space for reflected ground light.
vec4 filter_shadow(vec2 uv, ivec2 xy) {
    vec4 center = texelFetch(colortex8, xy, 0);
    if (length_squared(uv * 2.0 - 1.0) >= 1.0) return center;
    float height = mix(850.0, cloud_intercept_height(center.xy), smoothstep(0.0, 0.25, 1.0 - center.x));
    float radius = height * tan(SUN_ANGULAR_RADIUS * degree)
        / (CLOUDS_SCALE * cloud_shadow_extent * sun_dir.y);
    vec2 offset = unproject_cloud_shadow_offset(uv);
    vec2 sum = vec2(0.0);
    for (int i = 0; i < 6; ++i) {
        float phi = float(i) * 2.39996323;
        vec2 d = radius * sqrt((float(i) + 0.5) / 6.0) * vec2(cos(phi), sin(phi));
        sum += textureLod(colortex8, project_cloud_shadow_offset(offset + d), 0.0).xy;
        sum += textureLod(colortex8, project_cloud_shadow_offset(offset - d), 0.0).xy;
    }
    return vec4(sum / 12.0, 0.0, 0.0);
}

// Fixed field provider for the unchanged path transport and resolution stages.
#define CLOUDS_FIXED_VOLUME
void setup_clouds() {}
vec2 render_clouds_coverage_map(vec2 uv) { return vec2(1.0, 0.0); }
vec3 cloud_background(vec3 dir, vec3 sky, vec3 eye) { return sky; }

float pt_eval_density(vec3 pos, float t, float detail, bool fast_path) {
    return cloud_view_density(pos, t);
}

bool pt_is_empty_pos(vec3 pos) {
    float h = cloud_height(pos);
    return h <= 0.0 || h >= thickness;
}
