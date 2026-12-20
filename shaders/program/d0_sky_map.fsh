/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d0_sky_map:
  Render omnidirectional sky map for reflections and SH lighting

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 sky_map;

/* RENDERTARGETS: 4 */

in vec2 uv;

flat in vec3 ambient_color;
flat in vec3 light_color;

#if defined WORLD_OVERWORLD
flat in vec3 sun_color;
flat in vec3 moon_color;
vec3 sky_color;

flat in mat2x4 aurora_data;

float aurora_amount;
mat2x3 aurora_colors;
float rainbow_amount;

#include "/include/sky/clouds/parameters.glsl"
flat in CloudsParameters clouds_params;

#include "/include/fog/overworld/parameters.glsl"
flat in OverworldFogParameters fog_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler3D colortex6; // 3D cloud shape (Perlin-Worley + 3 Worley octaves)
#define SAMPLER_CLOUD_SHAPE colortex6
uniform sampler3D colortex7; // 3D cloud detail (3D curl + fine Worley)
#define SAMPLER_CLOUD_DETAIL colortex7
uniform sampler2D colortex4; // previous frame sky map for hemisphere average

#if defined WORLD_OVERWORLD && defined GALAXY
uniform sampler2D colortex13;
#define galaxy_sampler colortex13
#endif

uniform sampler3D depthtex0; // atmospheric scattering LUT
uniform sampler2D depthtex1;

uniform sampler2D colortex8; // cloud shadow map

uniform sampler2D noisetex;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;
uniform mat4 shadowProjection;
uniform mat4 shadowProjectionInverse;

#include "/include/utility/camera_motion.glsl"

uniform float near;
uniform float far;

uniform int worldTime;
uniform int worldDay;
uniform int moonPhase;
uniform float sunAngle;

uniform int frameCounter;
uniform float frameTime;
uniform float frameTimeCounter;

uniform int isEyeInWater;
uniform float eyeAltitude;
uniform float rainStrength;
uniform float wetness;
uniform float blindness;
uniform float darknessFactor;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;

uniform float world_age;
uniform float eye_skylight;

uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

uniform float biome_cave;
uniform float biome_may_snow;

// ------------
//   Includes
// ------------

#define ATMOSPHERE_SCATTERING_LUT depthtex0
#define CLOUDS_USE_SKY_MAP_HORIZON
#ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
#define CLOUDS_USE_LOCAL_COVERAGE_MAP
#endif

#if defined WORLD_OVERWORLD
#include "/include/fog/overworld/analytic.glsl"
#ifdef CLOUD_SHADOWS
#include "/include/lighting/cloud_shadows.glsl"
#endif
#include "/include/sky/aurora.glsl"
#endif

#include "/include/sky/projection.glsl"
#include "/include/sky/sky.glsl"

#if defined WORLD_OVERWORLD
// The reserved column of the sky map persists across frames. Split the
// clock into two exact half-float integers so even one world tick wakes
// the cloud history, including at midnight and late in the 128-day cycle.
vec2 cloud_clock() {
    int tick = (worldDay % 128) * 24000 + worldTime;
    return vec2(tick % 2048, tick / 2048);
}

vec3 cloud_weather() {
    // Compare the weather inputs. Derived coverage and development also
    // depend on slow biome smoothing that can drift even with ticks paused.
    return vec3(round(1024.0 * vec2(rainStrength, wetness)), float(isEyeInWater));
}

// Thunder can grow inside steady rain with an unchanged world clock.
vec3 cloud_deck_state() {
    return round(256.0 * vec3(clouds_params.low_shape.yz, clouds_params.convection.x));
}

vec3 integrate_sky_map_dome() {
    const int samples = 32;
    const float golden_angle = 2.39996323;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < samples; ++i) {
        float u = (float(i) + 0.5) / float(samples);
        float y = sqrt(u);
        float r = sqrt(max0(1.0 - u));
        float phi = float(i) * golden_angle;
        vec3 dir = vec3(r * cos(phi), y, r * sin(phi));
        vec3 s = textureLod(colortex4, project_sky(dir), 0.0).rgb;
        sum += (!any(isnan(s)) && !any(isinf(s))) ? max0(s) : vec3(0.0);
    }
    return sum / float(samples);
}

vec3 air_fog_ambient_color() {
    // Reuse the previous frame's composite sky+clouds hemisphere integral
    // stored at (191, 101) to avoid looping 32 samples per sky-map pixel.
    vec3 cached = texelFetch(colortex4, ivec2(191, 101), 0).rgb;
    if (!any(isnan(cached)) && !any(isinf(cached)) && max_of(cached) > 1e-6) {
        return max0(cached);
    }
    return ambient_color;
}
#endif

void main() {
#if defined WORLD_OVERWORLD
    sky_color = ambient_color;
    aurora_amount = aurora_data[0].w;
    aurora_colors = mat2x3(aurora_data[0].xyz, aurora_data[1].xyz);
    rainbow_amount = aurora_data[1].w;
#endif

    ivec2 texel = ivec2(gl_FragCoord.xy);

    if (texel.x == sky_map_res.x) { // Store lighting colors
        sky_map = vec3(0.0);
        switch (texel.y) {
#if defined WORLD_OVERWORLD
            case sky_clock_row: {
                vec3 last = texelFetch(colortex4, texel, 0).xyz;
                vec3 weather = texelFetch(colortex4, texel + ivec2(0, 1), 0).xyz;
                vec3 deck = texelFetch(colortex4, texel + ivec2(0, 2), 0).xyz;
                bool still = last.xy == cloud_clock() && weather == cloud_weather()
                    && deck == cloud_deck_state()
                    && camera_delta() == vec3(0.0)
                    && gbufferModelView == gbufferPreviousModelView
                    && gbufferProjection == gbufferPreviousProjection
                    && aurora_amount < 0.01;
                // Wait longer than a normal gap between two world ticks.
                sky_map = vec3(cloud_clock(), still ? min(last.z + frameTime, 1.0) : 0.0);
                break;
            }
            case sky_clock_row + 1:
                sky_map = cloud_weather();
                break;
            case sky_clock_row + 2:
                sky_map = cloud_deck_state();
                break;
#endif
            case 101:
#if defined WORLD_OVERWORLD
                // Under-cloud air-fog ambient from the actual composite
                // sky+clouds hemisphere integral (converted to 2*pi units so
                // 2 * isotropic_phase * air_fog_ambient_color == sky dome radiance).
                {
                    vec3 dome = integrate_sky_map_dome();
                    sky_map = max_of(dome) > 1e-6 ? (tau * dome) : ambient_color;
                }
#endif
                break;

            case 0:
                sky_map = light_color;
                break;

            case 1:
                sky_map = ambient_color;
                break;

            case 2: {
                // 32-sample cosine-weighted upper-hemisphere average of the
                // previous frame's sky map (1 texel/frame = 32 fetches total).
                // Supplies neutral sky+clouds ambient for water fog and RTGI fallback.
#if defined WORLD_OVERWORLD
                vec3 avg = integrate_sky_map_dome();
                float night = clamp01(time_midnight);
                if (night > 0.0) {
                    float sky_luma = dot(avg, luminance_weights_rec2020);
                    vec3 night_sky = mix(avg, vec3(sky_luma), 0.30) * 0.72;
                    avg = mix(avg, night_sky, night);
                }
                sky_map = max_of(avg) > 1e-6 ? avg : ambient_color * rcp_pi;
#elif defined WORLD_END
                const int samples = 32;
                const float golden_angle = 2.39996323;
                vec3 sum = vec3(0.0);
                for (int i = 0; i < samples; ++i) {
                    float u = (float(i) + 0.5) / float(samples);
                    float y = sqrt(u);
                    float r = sqrt(max0(1.0 - u));
                    float phi = float(i) * golden_angle;
                    vec3 dir = vec3(r * cos(phi), y, r * sin(phi));
                    vec3 s = textureLod(colortex4, project_sky(dir), 0.0).rgb;
                    sum += (!any(isnan(s)) && !any(isinf(s))) ? max0(s) : vec3(0.0);
                }
                vec3 avg = sum / float(samples);
                sky_map = max_of(avg) > 1e-6 ? avg : ambient_color * rcp_pi;
#else
                sky_map = ambient_color;
#endif
                break;
            }
            case 3: {
#if defined WORLD_OVERWORLD
                // Frame-constant under-cloud horizon radiance from the actual
                // composite sky+clouds dome (1 texel/frame), shared by draw_sky
                // and cloud aerial perspective.
                vec3 dome = integrate_sky_map_dome();
                sky_map = max_of(dome) > 1e-6
                    ? dome
                    : overcast_horizon_mist(
                          sky_color,
                          sun_color,
                          moon_color,
                          vec3(0.0, 1.0, 0.0)
                      );
#else
                sky_map = ambient_color;
#endif
                break;
            }
        }
    } else { // Sky map with cloud-shadowed analytic fog for reflections
        vec3 ray_dir = unproject_sky(uv);

        sky_map = draw_sky(ray_dir);

#if defined WORLD_OVERWORLD
        vec3 fog_dir = normalize(vec3(ray_dir.x, max(ray_dir.y, 0.01), ray_dir.z));
#ifdef CLOUD_SHADOWS
#ifdef LOD_MOD_ACTIVE
        float fog_end = float(lod_render_distance);
#else
        float fog_end = far;
#endif
        float fog_shadow = (
            get_cloud_shadows_fast(colortex8, fog_dir * (0.20 * fog_end))
            + get_cloud_shadows_fast(colortex8, fog_dir * (0.50 * fog_end))
            + get_cloud_shadows_fast(colortex8, fog_dir * (0.80 * fog_end))
        ) * rcp(3.0);
#else
        const float fog_shadow = 1.0;
#endif
        mat2x3 fog = air_fog_analytic(
            cameraPosition,
            cameraPosition + fog_dir,
            true,
            eye_skylight,
            fog_shadow
        );
        sky_map = sky_map * fog[1] + fog[0];
#endif
    }
}
