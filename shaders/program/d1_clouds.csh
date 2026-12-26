/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d1_clouds.csh:
  Wave32 compute shader rendering volumetric clouds, upper layers, crepuscular
  rays, and aurora into colortex9 / colortex10 (colorimg9 / colorimg10).
  Replaces Wave64 fragment deferred1.fsh on Overworld for ~1.7x occupancy &
  lower divergence at 100% identical visual output.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 8, local_size_y = 4, local_size_z = 1) in;

#if CLOUDS_TEMPORAL_UPSCALING == 1
const vec2 workGroupsRender = vec2(1.0, 1.0);
#elif CLOUDS_TEMPORAL_UPSCALING == 2
const vec2 workGroupsRender = vec2(0.5, 0.5);
#elif CLOUDS_TEMPORAL_UPSCALING == 3
const vec2 workGroupsRender = vec2(0.333334, 0.333334);
#elif CLOUDS_TEMPORAL_UPSCALING == 4
const vec2 workGroupsRender = vec2(0.25, 0.25);
#endif

layout(rgba16f) writeonly uniform image2D colorimg9;
layout(rg16f) writeonly uniform image2D colorimg10;

#if defined WORLD_OVERWORLD
vec3 sun_color = vec3(0.0);
vec3 moon_color = vec3(0.0);
vec3 sky_color = vec3(0.0);
vec3 cloud_sky_zenith = vec3(0.0);
vec3 cloud_sky_fwd = vec3(0.0);
vec3 cloud_sky_back = vec3(0.0);
#define CLOUD_HAS_SKY_RADIANCE

float aurora_amount = 0.0;
mat2x3 aurora_colors = mat2x3(0.0);

#include "/include/sky/clouds/parameters.glsl"
CloudsParameters clouds_params = CloudsParameters(
    vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)
);
#endif

// ------------
//   Uniforms
// ------------

uniform sampler3D colortex6; // 3D cloud up-rez (NubisVoxelCloudNoise)
#define SAMPLER_CLOUD_SHAPE colortex6
uniform sampler3D colortex7; // 3D cloud base shape (HZD Perlin-Worley + 3 Worley octaves)
#define SAMPLER_CLOUD_DETAIL colortex7
uniform sampler2D cloud_profile_lut;
uniform sampler3D cloud_light_a_sampler;
#define CLOUD_HAS_LIGHT_VOLUME
#define CLOUD_D1_SETUP_SSBO
uniform sampler3D stbn_tex; // 64^3 Spatiotemporal Blue Noise

uniform sampler2D colortex4; // sky map (reserved horizon radiance texel)
uniform sampler2D colortex8; // cloud shadow map

uniform sampler3D depthtex0; // atmospheric scattering LUT
uniform sampler2D depthtex1;

uniform sampler2D noisetex;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;

#include "/include/utility/camera_motion.glsl"

uniform float near;
uniform float far;

uniform int worldTime;
uniform int moonPhase;
uniform float sunAngle;

uniform int frameCounter;
uniform float frameTimeCounter;

uniform int isEyeInWater;
uniform float eyeAltitude;
uniform float rainStrength;
uniform float wetness;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

uniform float world_age;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

uniform float biome_cave;
uniform float biome_temperate;
uniform float biome_arid;
uniform float biome_snowy;
uniform float biome_taiga;
uniform float biome_jungle;
uniform float biome_swamp;
uniform float biome_may_snow;
uniform float biome_temperature;
uniform float biome_humidity;

// ------------
//   Includes
// ------------

#define ATMOSPHERE_SCATTERING_LUT depthtex0
#define MIE_PHASE_CLAMP
#define CLOUDS_USE_SKY_MAP_HORIZON

#ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
#define CLOUDS_USE_LOCAL_COVERAGE_MAP
#endif

#if defined WORLD_OVERWORLD
#include "/include/sky/clouds/scatter_clipmap.glsl"
#include "/include/sky/atmosphere.glsl"
#include "/include/sky/aurora.glsl"
#include "/include/sky/clouds.glsl"

#ifdef CREPUSCULAR_RAYS
#include "/include/sky/crepuscular_rays.glsl"
#endif
#endif

#include "/include/misc/lod_mod_support.glsl"
#include "/include/utility/checkerboard.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"

const int checkerboard_area
    = CLOUDS_TEMPORAL_UPSCALING * CLOUDS_TEMPORAL_UPSCALING;

float depth_max_4x4(sampler2D depth_sampler, float scale, vec2 uv) {
    vec4 depth_samples_0 = textureGather(
        depth_sampler,
        uv * scale + vec2(1.0 * view_pixel_size.x, 1.0 * view_pixel_size.y)
    );
    vec4 depth_samples_1 = textureGather(
        depth_sampler,
        uv * scale + vec2(-1.0 * view_pixel_size.x, 1.0 * view_pixel_size.y)
    );
    vec4 depth_samples_2 = textureGather(
        depth_sampler,
        uv * scale + vec2(1.0 * view_pixel_size.x, -1.0 * view_pixel_size.y)
    );
    vec4 depth_samples_3 = textureGather(
        depth_sampler,
        uv * scale + vec2(-1.0 * view_pixel_size.x, -1.0 * view_pixel_size.y)
    );

    return max(
        max(max_of(depth_samples_0), max_of(depth_samples_1)),
        max(max_of(depth_samples_2), max_of(depth_samples_3))
    );
}

void main() {
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 out_size = imageSize(colorimg9);
    if (any(greaterThanEqual(texel, out_size))) return;

    vec2 scaled_size = vec2(out_size) * float(taau_render_scale);
    if (any(greaterThan(vec2(texel), ceil(scaled_size)))) return;
    vec2 uv = (vec2(texel) + 0.5) / scaled_size;

    vec4 clouds = vec4(0.0, 0.0, 0.0, 1.0);
    vec2 clouds_data = vec2(0.0);

#if defined WORLD_OVERWORLD
    sun_color          = cloud_d1_sun.rgb;
    aurora_amount      = cloud_d1_sun.a;
    moon_color         = cloud_d1_moon.rgb;
    sky_color          = cloud_d1_sky.rgb;
    cloud_sky_zenith   = cloud_d1_cloud_sky_zen.rgb;
    cloud_sky_fwd      = cloud_d1_cloud_sky_fwd.rgb;
    cloud_sky_back     = cloud_d1_cloud_sky_back.rgb;
    aurora_colors      = mat2x3(cloud_d1_aurora0.rgb, cloud_d1_aurora1.rgb);
    clouds_params      = CloudsParameters(
        cloud_d1_geom, cloud_d1_low, cloud_d1_conv,
        cloud_d1_org, cloud_d1_opt, cloud_d1_high
    );

    ivec2 checkerboard_pos = CLOUDS_TEMPORAL_UPSCALING * texel
        + clouds_checkerboard_offsets[frameCounter % checkerboard_area];

    vec2 new_uv = (vec2(checkerboard_pos) + 0.5) / vec2(view_res)
        * rcp(float(taau_render_scale));

    // Get maximum depth from area covered by this fragment
    float depth_max = depth_max_4x4(depthtex1, taau_render_scale, uv);

    vec3 screen_pos = vec3(new_uv, depth_max);
    vec3 view_pos = screen_to_view_space(screen_pos, false);

    // LoD terrain support
#ifdef LOD_MOD_ACTIVE
    float depth_lod
        = depth_max_4x4(lod_depth_tex_shading, lod_depth_tex_scale, uv);
    bool is_lod = is_lod_terrain(depth_max, depth_lod);

    if (is_lod) {
        screen_pos = vec3(new_uv, depth_lod);
        view_pos = screen_to_view_space(screen_pos, false, true);
    }
#else
    const bool is_lod = false;
#endif

    vec3 ray_origin
        = vec3(
              0.0,
              CLOUDS_SCALE * (eyeAltitude - SEA_LEVEL) + planet_radius,
              0.0
          )
        + CLOUDS_SCALE * gbufferModelViewInverse[3].xyz;
    vec3 ray_dir = mat3(gbufferModelViewInverse) * normalize(view_pos);

    float distance_to_terrain = (depth_max == 1.0 && !is_lod)
        ? -1.0
        : length(view_pos) * CLOUDS_SCALE;

#ifdef SNELLS_WINDOW
    if (isEyeInWater == 1 && distance_to_terrain < 0.0 && ray_dir.y > 0.0) {
        const float water_over_air = 1.333 / 1.000293;
        vec3 refracted
            = refract(ray_dir, vec3(0.0, -1.0, 0.0), water_over_air);
        ray_dir = dot(refracted, refracted) > 0.0
            ? refracted
            : normalize(vec3(ray_dir.x, 0.002, ray_dir.z));
    }
#endif

    // Independent dimensions for view, solar and skylight samples, all from
    // the same STBN fetch. Advance once per visit to this checkerboard pixel.
    vec3 blue_seed = texelFetch(stbn_tex, ivec3(cloud_seed_texel(checkerboard_pos), 0), 0).rgb;
    int cycle = frameCounter / checkerboard_area;
    float dither = r1(cycle, blue_seed.r);

    // Mathematically exact convexity early-out: if both ray endpoints lie strictly below
    // the lowest cloud shell sphere, the segment can never intersect any cloud layer.
    CloudsResult result = clouds_not_hit;
#ifdef CLOUDS_VOLUMETRIC
    float lowest_cloud_r = troposphere_bottom();
#else
    float lowest_cloud_r = clouds_altocumulus_radius;
#endif
    bool below_all_clouds = (distance_to_terrain >= 0.0)
        && (length(ray_origin) < lowest_cloud_r)
        && (length(ray_origin + ray_dir * distance_to_terrain) < lowest_cloud_r);

    if (!below_all_clouds) {
        // Clear-sky airlight is evaluated lazily inside clouds_aerial_perspective
        // on cloud hits so d1_clouds does not hold a vec3 live across the march.
        result = draw_clouds(
            ray_origin,
            ray_dir,
            vec3(0.0),
            distance_to_terrain,
            dither,
            r2(cycle, blue_seed.gb)
        );
    }

    clouds.xyz = result.scattering.xyz;
    clouds.w = result.transmittance;
    // Carry the volumetric vs cirrus wind group in the sign bit of distance.
    float distance_blocks = result.apparent_distance * rcp(CLOUDS_SCALE);
    clouds_data.x = min(distance_blocks, 60000.0) * (result.volumetric_front ? -1.0 : 1.0);
    // Mark fully terrain-occluded tiles with negative y so d2_clouds_upscaling
    // never blends transparent (0,0,0,1) skipped tiles into nearby leaf/sky holes.
    bool terrain_occluded = (distance_to_terrain >= 0.0)
        && (result.apparent_distance >= clouds_not_hit.apparent_distance);
    clouds_data.y = terrain_occluded ? -1.0 : max0(result.scattering.w);

    // Crepuscular rays

#ifdef CREPUSCULAR_RAYS
    float terrain_dist_blocks = distance_to_terrain >= 0.0
        ? distance_to_terrain * rcp(CLOUDS_SCALE)
        : 1e6;
    float cloud_dist_blocks
        = result.apparent_distance < clouds_not_hit.apparent_distance
        ? distance_blocks
        : 1e6;
    vec3 crepuscular_rays = draw_crepuscular_rays(
        colortex8,
        ray_dir,
        min(terrain_dist_blocks, cloud_dist_blocks),
        dither
    );
    // When looking down from the cloud deck the shafts are behind it.
    clouds.rgb += crepuscular_rays
        * (ray_origin.y >= clouds_params.geometry.x ? result.transmittance : 1.0);
#endif

    // Aurora

    clouds.xyz += draw_aurora(ray_dir, dither) * clouds.w;
#endif

    imageStore(colorimg9, texel, clouds);
    imageStore(colorimg10, texel, vec4(clouds_data, 0.0, 0.0));
}
