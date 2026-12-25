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
vec3 sky_color = vec3(0.0);

flat in mat2x4 aurora_data;

float aurora_amount = 0.0;
mat2x3 aurora_colors = mat2x3(0.0);
float rainbow_amount = 0.0;

#include "/include/sky/clouds/parameters.glsl"
flat in CloudsParameters clouds_params;

#include "/include/fog/overworld/parameters.glsl"
flat in OverworldFogParameters fog_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler3D colortex6; // 3D cloud up-rez (NubisVoxelCloudNoise)
#define SAMPLER_CLOUD_SHAPE colortex6
uniform sampler3D colortex7; // 3D cloud base shape (HZD Perlin-Worley + 3 Worley octaves)
#define SAMPLER_CLOUD_DETAIL colortex7
uniform sampler2D cloud_profile_lut;
#if defined WORLD_OVERWORLD
uniform sampler3D cloud_light_a_sampler;
#define CLOUD_HAS_LIGHT_VOLUME
#endif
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

uniform bool world_age_changed;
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
    // Track rain and convective anvil (not real-time ground wetness decay) so frozen-tick
    // cloud history stays stationary once a weather transition completes.
    return vec3(round(1024.0 * rainStrength), round(256.0 * clouds_params.convection.y), float(isEyeInWater));
}

// Thunder can grow inside steady rain with an unchanged world clock.
vec3 cloud_deck_state() {
    return round(256.0 * vec3(clouds_params.low_shape.yz, clouds_params.convection.x));
}

vec3 integrate_sky_map_dome() {
    const int samples = 128;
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

vec3 smooth_sky_metric(ivec2 texel, vec3 target) {
    vec3 prev = texelFetch(colortex4, texel, 0).rgb;
    if (world_age_changed || any(isnan(prev)) || any(isinf(prev))
        || max_of(prev) <= 1e-6) {
        return target;
    }
    float alpha = clamp(frameTime * 2.5, 0.01, 0.15);
    return mix(prev, target, alpha);
}

vec3 smooth_signed_sky_metric(ivec2 texel, vec3 target) {
    vec3 prev = texelFetch(colortex4, texel, 0).rgb;
    if (frameCounter <= 1 || world_age_changed || any(isnan(prev)) || any(isinf(prev))) {
        return target;
    }
    float alpha = clamp(frameTime * 2.5, 0.01, 0.15);
    return mix(prev, target, alpha);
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

#if defined WORLD_OVERWORLD || defined WORLD_END
// Integrates one hemisphere-split L1 sky SH component from the previous frame's
// composite colortex4 dome using uniform upper-hemisphere Fibonacci sampling:
//   mode 0 -> e_side = (2/(pi*N)) * sum(L(w) * r_xz)
//   mode 1 -> e_x    = (1/N) * sum(L(w) * w.x)
//   mode 2 -> e_z    = (1/N) * sum(L(w) * w.z)
vec3 integrate_sky_map_sh_component(int mode) {
#if defined WORLD_OVERWORLD
    const int samples = 128;
#else
    const int samples = 32;
#endif
    const float golden_angle = 2.39996323;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < samples; ++i) {
        float y = (float(i) + 0.5) / float(samples);
        float r = sqrt(max0(1.0 - y * y));
        float phi = float(i) * golden_angle;
        vec3 dir = vec3(r * cos(phi), y, r * sin(phi));
        vec3 s = textureLod(colortex4, project_sky(dir), 0.0).rgb;
        s = (!any(isnan(s)) && !any(isinf(s))) ? max0(s) : vec3(0.0);
        float w = mode == 0 ? r : (mode == 1 ? dir.x : dir.z);
        sum += s * w;
    }
    vec3 res = sum * (mode == 0 ? (2.0 * rcp_pi / float(samples)) : (1.0 / float(samples)));
#if defined WORLD_OVERWORLD
    res = apply_night_sky_grade(res, time_midnight);
#endif
    return res;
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
                {
                    vec3 dome = integrate_sky_map_dome();
                    vec3 target = max_of(dome) > 1e-6 ? (tau * dome) : ambient_color;
                    // Both analytic and volumetric fog read this irradiance.
                    // Suppress the clear blue moonlight contribution under rain.
                    float wet_night = rainStrength * (1.0 - smoothstep(-0.18, 0.0, sun_dir.y));
                    float luma = dot(target, luminance_weights_rec2020);
                    target = mix(target, mix(target, vec3(luma), 0.52) * 0.76, wet_night);
                    sky_map = smooth_sky_metric(texel, target);
                }
#endif
                break;

            case 0:
                sky_map = light_color;
                break;

            case 1:
                sky_map = ambient_color;
                break;

            case sky_sh_up_row: {
#if defined WORLD_OVERWORLD
                vec3 avg = apply_night_sky_grade(integrate_sky_map_dome(), time_midnight);
                vec3 target = max_of(avg) > 1e-6 ? avg : ambient_color * rcp_pi;
                sky_map = smooth_sky_metric(texel, target);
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
            case sky_sh_side_row: {
#if defined WORLD_OVERWORLD
                vec3 side = integrate_sky_map_sh_component(0);
                vec3 target = max_of(side) > 1e-6 ? side : (0.5 * ambient_color * rcp_pi);
                sky_map = smooth_sky_metric(texel, target);
#elif defined WORLD_END
                vec3 side = integrate_sky_map_sh_component(0);
                sky_map = max_of(side) > 1e-6 ? side : (0.5 * ambient_color * rcp_pi);
#else
                sky_map = 0.5 * ambient_color;
#endif
                break;
            }
            case sky_sh_x_row: {
#if defined WORLD_OVERWORLD
                sky_map = smooth_signed_sky_metric(texel, integrate_sky_map_sh_component(1));
#elif defined WORLD_END
                sky_map = integrate_sky_map_sh_component(1);
#else
                sky_map = vec3(0.0);
#endif
                break;
            }
            case sky_sh_z_row: {
#if defined WORLD_OVERWORLD
                sky_map = smooth_signed_sky_metric(texel, integrate_sky_map_sh_component(2));
#elif defined WORLD_END
                sky_map = integrate_sky_map_sh_component(2);
#else
                sky_map = vec3(0.0);
#endif
                break;
            }
            case 3: {
#if defined WORLD_OVERWORLD
                vec3 dome = integrate_sky_map_dome();
                vec3 target = max_of(dome) > 1e-6
                    ? dome
                    : overcast_horizon_mist(
                          sky_color,
                          sun_color,
                          moon_color,
                          vec3(0.0, 1.0, 0.0)
                      );
                sky_map = smooth_sky_metric(texel, target);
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
