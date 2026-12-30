/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d0_sky_map:
  Render omnidirectional sky map for reflections and SH lighting

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

out vec2 uv;

flat out vec3 ambient_color;
flat out vec3 light_color;

#if defined WORLD_OVERWORLD
flat out vec3 sun_color;
flat out vec3 moon_color;
flat out vec3 cloud_sky_zenith;
flat out vec3 cloud_sky_fwd;
flat out vec3 cloud_sky_back;

// Keep sky-map varyings compact. The sky and ambient colours are identical.
flat out mat2x4 aurora_data;

#include "/include/sky/clouds/parameters.glsl"
flat out CloudsParameters clouds_params;

#include "/include/fog/overworld/parameters.glsl"
flat out OverworldFogParameters fog_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler3D depthtex0; // atmospheric scattering LUT

uniform float blindness;
uniform float eyeAltitude;
uniform float rainStrength;
uniform float wetness;

uniform int worldTime;
uniform int worldDay;
uniform int moonPhase;
uniform float sunAngle;

uniform int frameCounter;
uniform float frameTimeCounter;

uniform int isEyeInWater;

uniform vec3 fogColor;

uniform vec3 light_dir;
uniform vec3 sun_dir;
uniform vec3 moon_dir;

uniform float world_age;
uniform float eye_skylight;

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
uniform float biome_may_rain;
uniform float biome_may_snow;
uniform float biome_temperature;
uniform float biome_humidity;

uniform float desert_sandstorm;

// ------------
//   Includes
// ------------

#define ATMOSPHERE_SCATTERING_LUT depthtex0

#if defined WORLD_OVERWORLD
#include "/include/lighting/colors/light_color.glsl"
#include "/include/lighting/colors/weather_color.glsl"
#include "/include/sky/aurora_colors.glsl"
#include "/include/weather/clouds.glsl"
#include "/include/weather/fog.glsl"
#include "/include/weather/rainbow.glsl"
#endif

#if defined WORLD_NETHER
#include "/include/lighting/colors/nether_color.glsl"
#endif

#if defined WORLD_END
#include "/include/lighting/colors/end_color.glsl"
#endif

#if defined WORLD_OVERWORLD
vec3 get_ambient_color(float overcast) {
    vec3 clear_sun_color = get_sun_exposure() * get_sun_tint();
    vec3 clear_moon_color = get_moon_exposure() * get_moon_tint();

    // Pure clear upper-hemisphere atmospheric integral (no overcast/rain tinting)
    // so clouds receive true ozone-blue zenith and warm-horizon sky illumination.
    vec3 sky_color = atmosphere_upper_hemisphere_irradiance(
        clear_sun_color,
        sun_dir,
        clear_moon_color,
        moon_dir
    );

    atmosphere_cloud_sky_lobes(
        clear_sun_color,
        sun_dir,
        clear_moon_color,
        moon_dir,
        cloud_sky_zenith,
        cloud_sky_fwd,
        cloud_sky_back
    );

    float cloud_light_scale = get_overcast_cloud_light_scale(overcast);
    sun_color = clear_sun_color * cloud_light_scale;
    moon_color = clear_moon_color * cloud_light_scale;

    return sky_color;
}
#endif

void main() {
    uv = gl_MultiTexCoord0.xy;

#if defined WORLD_OVERWORLD
    float aurora_amount = get_aurora_amount();
    mat2x3 aurora_colors = get_aurora_colors();

    Weather weather = get_weather();
    float rainbow_amount = get_rainbow_amount(weather);
    clouds_params = get_clouds_parameters();
    fog_params = get_fog_parameters(weather);

    float overcast = get_overcast_factor(clouds_params);
    light_color = get_light_color() * get_overcast_direct_attenuation(overcast);
    ambient_color = get_ambient_color(overcast);

    aurora_data = mat2x4(
        vec4(aurora_colors[0], aurora_amount),
        vec4(aurora_colors[1], rainbow_amount)
    );

    // Aurora clouds influence (matched 1:1 with d1_clouds_setup.csh)
    vec3 aurora_lighting
        = mix(aurora_colors[0], aurora_colors[1], 0.25) * aurora_amount;
    vec3 aurora_sky = AURORA_CLOUD_LIGHTING * aurora_lighting;
    ambient_color += aurora_sky;
    vec3 aurora_rad = aurora_sky * rcp(tau);
    cloud_sky_zenith += aurora_rad;
    cloud_sky_fwd    += aurora_rad;
    cloud_sky_back   += aurora_rad;
#else
    light_color = get_light_color();
    ambient_color = get_ambient_color();
#endif

    gl_Position = vec4(gl_Vertex.xy * 2.0 - 1.0, 0.0, 1.0);
}
