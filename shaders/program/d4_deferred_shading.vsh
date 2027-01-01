/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d4_deferred_shading:
  Shade terrain and entities, draw sky

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

out vec2 uv;

flat out vec3 ambient_color;
flat out vec3 light_color;
flat out vec3 sky_fallback_color;
flat out vec3 sky_sh_side;
flat out vec3 sky_sh_x;
flat out vec3 sky_sh_z;

#if defined WORLD_OVERWORLD
flat out vec3 sun_color;
flat out vec3 moon_color;
flat out float min_cloud_dist;

flat out float rainbow_amount;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler3D depthtex0; // Atmosphere scattering LUT

uniform sampler2D colortex4; // Sky map and environment colors

uniform int worldTime;
uniform int worldDay;
uniform int moonPhase;
uniform float sunAngle;
uniform float rainStrength;
uniform float wetness;

uniform int frameCounter;
uniform float frameTimeCounter;

uniform int isEyeInWater;
uniform float blindness;
uniform float nightVision;
uniform float darknessFactor;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform float biome_cave;
uniform float biome_may_rain;
uniform float biome_may_snow;
uniform float biome_snowy;
uniform float biome_temperate;
uniform float biome_arid;
uniform float biome_taiga;
uniform float biome_jungle;
uniform float biome_swamp;
uniform float biome_temperature;
uniform float biome_humidity;
uniform float desert_sandstorm;

uniform float eyeAltitude;
uniform float world_age;
uniform float time_sunrise;
uniform float time_noon;
uniform float time_sunset;
uniform float time_midnight;

// ------------
//   Includes
// ------------

#define ATMOSPHERE_SCATTERING_LUT depthtex0
#define WEATHER_AURORA

#if defined WORLD_OVERWORLD
#include "/include/lighting/colors/light_color.glsl"
#include "/include/sky/atmosphere.glsl"
#include "/include/weather/clouds.glsl"
#include "/include/weather/rainbow.glsl"
#endif

#include "/include/sky/projection.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/sampling.glsl"

void main() {
    uv = gl_MultiTexCoord0.xy;

    light_color = texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb;
    ambient_color = texelFetch(colortex4, ivec2(sky_meta_x, 1), 0).rgb;
#if defined WORLD_OVERWORLD || defined WORLD_END
    vec3 sh_up = texelFetch(colortex4, ivec2(sky_map_res.x, sky_sh_up_row), 0).rgb;
    vec3 sh_side = texelFetch(colortex4, ivec2(sky_map_res.x, sky_sh_side_row), 0).rgb;
    vec3 sh_x = texelFetch(colortex4, ivec2(sky_map_res.x, sky_sh_x_row), 0).rgb;
    vec3 sh_z = texelFetch(colortex4, ivec2(sky_map_res.x, sky_sh_z_row), 0).rgb;

    sh_up = (!any(isnan(sh_up)) && !any(isinf(sh_up)) && max_of(sh_up) > 1e-6)
        ? max0(sh_up) : (ambient_color * rcp_pi);
    sh_side = (!any(isnan(sh_side)) && !any(isinf(sh_side)) && max_of(sh_side) > 1e-6)
        ? max0(sh_side) : (0.5 * sh_up);
    sh_x = (!any(isnan(sh_x)) && !any(isinf(sh_x))) ? sh_x : vec3(0.0);
    sh_z = (!any(isnan(sh_z)) && !any(isinf(sh_z))) ? sh_z : vec3(0.0);

    sky_fallback_color = sh_up;
    sky_sh_side = sh_side;
    sky_sh_x = sh_x;
    sky_sh_z = sh_z;
#else
    sky_fallback_color = ambient_color;
    sky_sh_side = 0.5 * ambient_color;
    sky_sh_x = vec3(0.0);
    sky_sh_z = vec3(0.0);
#endif

#if defined WORLD_OVERWORLD
    Weather weather = get_weather();
    CloudsParameters clouds_params = get_clouds_parameters();
    float overcast = get_overcast_factor(clouds_params);
    float cloud_light_scale = get_overcast_cloud_light_scale(overcast);

    sun_color = get_sun_exposure() * get_sun_tint() * cloud_light_scale;
    moon_color = get_moon_exposure() * get_moon_tint() * cloud_light_scale;
    // Conservative lower bound on world distance to the lowest possible cloud
    // altitude so near/mid terrain can skip cloud_and_aurora fetches cleanly.
    float cloud_base_mc_y = (clouds_params.geometry.x - planet_radius) * rcp(CLOUDS_SCALE) + SEA_LEVEL;
    min_cloud_dist = max0(cloud_base_mc_y - eyeAltitude - 32.0);

    rainbow_amount = get_rainbow_amount(weather);
#endif

    vec2 vertex_pos = gl_Vertex.xy * taau_render_scale;
    gl_Position = vec4(vertex_pos * 2.0 - 1.0, 0.0, 1.0);
}
