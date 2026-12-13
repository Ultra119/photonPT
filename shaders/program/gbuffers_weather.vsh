/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/gbuffers_weather:
  Handle rain and snow particles

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

out vec2 uv;

flat out vec4 tint;
#if defined WORLD_OVERWORLD && defined CLOUDS_VOLUMETRIC
out float world_y;
flat out float cloud_base_y;
#endif

// ------------
//   Uniforms
// ------------

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;

uniform vec3 cameraPosition;

uniform int frameCounter;

uniform vec2 taa_offset;
uniform vec2 view_pixel_size;

#if defined WORLD_OVERWORLD && defined CLOUDS_VOLUMETRIC
uniform sampler2D noisetex;
uniform float world_age;
uniform float time_sunrise;
uniform float time_midnight;
uniform float biome_temperature;
uniform float biome_humidity;
uniform float biome_may_rain;
uniform float wetness;
uniform float rainStrength;

#include "/include/sky/clouds/base.glsl"
#include "/include/weather/core.glsl"
#endif

void main() {
    uv = mat2(gl_TextureMatrix[0]) * gl_MultiTexCoord0.xy
        + gl_TextureMatrix[0][3].xy;

    tint = gl_Color;

    vec3 view_pos = transform(gl_ModelViewMatrix, gl_Vertex.xyz);
    vec3 scene_pos = transform(gbufferModelViewInverse, view_pos);
    vec3 world_pos = scene_pos + cameraPosition;

#if defined WORLD_OVERWORLD && defined CLOUDS_VOLUMETRIC
    world_y = world_pos.y;
    float base = clouds_base_altitude(get_weather(), rainStrength)
        + clouds_base_field(noisetex, world_pos.xz, world_age, rainStrength * biome_may_rain).x;
    cloud_base_y = SEA_LEVEL + base * rcp(CLOUDS_SCALE);
#endif

#ifdef SLANTED_RAIN
    const float rain_tilt_amount = 0.25;
    const float rain_tilt_angle = 30.0 * degree;
    const vec2 rain_tilt_offset
        = rain_tilt_amount * vec2(cos(rain_tilt_angle), sin(rain_tilt_angle));

    float tilt_wave = 0.7 + 0.3 * sin(dot(world_pos, vec3(5.0)));
    scene_pos.xz -= rain_tilt_offset * tilt_wave * scene_pos.y;

    view_pos = transform(gbufferModelView, scene_pos);
#endif

    vec4 clip_pos = project(gl_ProjectionMatrix, view_pos);

#if defined TAA && defined TAAU
    clip_pos.xy = clip_pos.xy * taau_render_scale
        + clip_pos.w * (taau_render_scale - 1.0);
    clip_pos.xy += taa_offset * clip_pos.w;
#elif defined TAA
    clip_pos.xy += taa_offset * clip_pos.w * 0.66;
#endif

    gl_Position = clip_pos;
}
