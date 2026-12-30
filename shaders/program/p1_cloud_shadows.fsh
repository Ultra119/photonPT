/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/p1_cloud_shadows:
  Integrate light through the same coverage field used by the view rays

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

/* RENDERTARGETS: 8 */
layout(location = 0) out vec4 fragment_color;

in vec2 uv;

#ifndef IS_IRIS
flat in vec3 sun_dir_fixed;
flat in vec3 moon_dir_fixed;
flat in vec3 light_dir_fixed;
#endif

#include "/include/sky/clouds/parameters.glsl"
flat in CloudsParameters clouds_params;

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;
uniform sampler2D cloud_profile_lut;
uniform sampler3D colortex6;
uniform sampler3D colortex7;
#ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
uniform sampler2D colortex8;
#define CLOUDS_USE_LOCAL_COVERAGE_MAP
#endif
#define SAMPLER_CLOUD_SHAPE colortex6
#define SAMPLER_CLOUD_DETAIL colortex7

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 shadowModelView;
uniform mat4 shadowModelViewInverse;
uniform mat4 shadowProjection;
uniform mat4 shadowProjectionInverse;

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
uniform float blindness;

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

const vec3 sun_color = vec3(0.0);
const vec3 moon_color = vec3(0.0);
const vec3 sky_color = vec3(0.0);

#ifndef IS_IRIS
#define sun_dir sun_dir_fixed
#define moon_dir moon_dir_fixed
#define light_dir light_dir_fixed
#endif

#define CLOUD_D1_SETUP_SSBO
#include "/include/sky/clouds/scatter_clipmap.glsl"
#include "/include/lighting/cloud_shadows.glsl"
#include "/include/misc/lod_mod_support.glsl"

void main() {
#if defined CLOUDS_VOLUMETRIC && defined CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
    vec4 prev = texelFetch(colortex8, ivec2(gl_FragCoord.xy), 0);
    if (frameCounter > 4
        && cloud_state_origin.w > 0.5
        && cloud_state_meta.w > 0.5
        && dot(camera_delta(), camera_delta()) < 0.04
        && !any(isnan(prev)) && !any(isinf(prev))) {
        fragment_color = prev;
        return;
    }
#endif
    fragment_color = vec4(1.0, 0.0, 0.0, 0.0);

#ifdef CLOUD_SHADOWS
    fragment_color.xy = render_cloud_shadow_map(uv);
#endif

#ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
    fragment_color.zw = texelFetch(colortex8, ivec2(gl_FragCoord.xy), 0).zw;
#endif
}
