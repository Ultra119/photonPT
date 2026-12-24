#if !defined INCLUDE_SKY_CLOUDS_DENSITY
#define INCLUDE_SKY_CLOUDS_DENSITY

// Single source of truth for tropospheric cloud shell geometry and density.
// Shared identically by prepare (scatter), cloud_shadows, troposphere, and PT.

#include "/include/utility/geometry.glsl"

const float cloud_planet_radius = 6371e3;

// Phase 1 temporary UCLA-LES 1440 volume for 1:1 live Minecraft parity checks.
// Replaced by the new procedural density + weather field in Phase 3.
#define CLOUDS_PHASE1_LES

#ifdef CLOUDS_PHASE1_LES
uniform sampler3D les_water_tex;
const float les_tile_extent = 6400.0;
const float les_base_altitude = 850.0;
const float les_thickness = 1400.0;
const float les_extinction = 0.11;
#endif

float troposphere_bottom() {
#ifdef CLOUDS_PHASE1_LES
    return cloud_planet_radius + les_base_altitude;
#else
    return clouds_params.geometry.x;
#endif
}

float troposphere_max_depth() {
#ifdef CLOUDS_PHASE1_LES
    return les_thickness;
#else
    return clouds_params.geometry.w;
#endif
}

float troposphere_extinction() {
#ifdef CLOUDS_PHASE1_LES
    return les_extinction;
#else
    return clouds_params.optics.x;
#endif
}

// Local height above the spherical cloud-base tangent plane (avoids planet-radius cancellation).
float troposphere_height(vec3 pos) {
    float base_r = troposphere_bottom();
    float y = base_r + pos.y;
    float xz2 = dot(pos.xz, pos.xz);
    return pos.y + xz2 / (sqrt(y * y + xz2) + y);
}

vec2 troposphere_world_xz(vec3 pos) {
    return pos.xz + camera_world_xz() * CLOUDS_SCALE;
}

#ifdef CLOUDS_PHASE1_LES
vec3 troposphere_water_coord(vec3 pos, float h) {
    vec2 world = troposphere_world_xz(pos);
    return vec3(fract(world / les_tile_extent), clamp(h / les_thickness, 0.0, 1.0));
}
#endif

float sample_cloud_density(vec3 pos, float lod) {
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
#ifdef CLOUDS_PHASE1_LES
    // Iris customTexture has no auto-mipmaps; sample exact level 0 cleanly.
    return textureLod(les_water_tex, troposphere_water_coord(pos, h), 0.0).r;
#else
    return 0.0;
#endif
}

float cloud_view_density(vec3 pos, float t) {
    const float limit = CLOUDS_VOLUMETRIC_DISTANCE;
    return sample_cloud_density(pos, 0.0) * (1.0 - smoothstep(0.58 * limit, limit, t));
}

vec2 troposphere_view_interval(vec3 eye, vec3 dir) {
    float base_r = troposphere_bottom();
    float r = length(eye);
    if (r < base_r && intersect_sphere(eye, dir, min(r - 10.0, cloud_planet_radius)).y >= 0.0) {
        return vec2(0.0);
    }
    return intersect_spherical_shell(eye, dir, base_r, base_r + troposphere_max_depth());
}

#endif // INCLUDE_SKY_CLOUDS_DENSITY
