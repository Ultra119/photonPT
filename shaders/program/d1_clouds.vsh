/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d1_clouds:
  Render clouds and aurora

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

out vec2 uv;

#if defined WORLD_OVERWORLD
flat out vec3 sun_color;
flat out vec3 moon_color;
flat out vec3 sky_color;

flat out float aurora_amount;
flat out mat2x3 aurora_colors;

#include "/include/sky/clouds/parameters.glsl"
flat out CloudsParameters clouds_params;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler3D depthtex0; // atmospheric scattering LUT

uniform int worldTime;
uniform int worldDay;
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
#include "/include/sky/atmosphere.glsl"
#include "/include/sky/aurora_colors.glsl"
#include "/include/weather/clouds.glsl"
#endif

void main() {
    uv = gl_MultiTexCoord0.xy;

#if defined WORLD_OVERWORLD
    clouds_params = get_clouds_parameters(get_weather());
    float overcast = get_overcast_factor(clouds_params);

    vec3 clear_sun_color = get_sun_exposure() * get_sun_tint();
    vec3 clear_moon_color = get_moon_exposure() * get_moon_tint();

    // Sample the clear overhead Rayleigh sky hemisphere illuminating cloud
    // tops and shaded slopes (avoiding horizon Mie washout and under-cloud
    // overcast desaturation so cloud shadows carry true atmospheric sky-blue).
    const vec3 sky_dir_zenith = normalize(vec3(0.0, 1.0, -0.32));
    const vec3 sky_dir_mid = normalize(vec3(0.0, 0.82, 0.57));
    vec3 sky_zenith = atmosphere_scattering(
        sky_dir_zenith,
        clear_sun_color,
        sun_dir,
        clear_moon_color,
        moon_dir,
        /* use_klein_nishina_phase */ false
    );
    vec3 sky_mid = atmosphere_scattering(
        sky_dir_mid,
        clear_sun_color,
        sun_dir,
        clear_moon_color,
        moon_dir,
        /* use_klein_nishina_phase */ false
    );
    sky_color = (tau * 1.15) * mix(sky_zenith, sky_mid, 0.35);
    sky_color = mix(
        sky_color,
        apply_overcast_sky_color(sky_color, tau * get_weather_color(), overcast),
        0.35 * rainStrength
    );

    float cloud_light_scale = get_overcast_cloud_light_scale(overcast);
    sun_color = clear_sun_color * cloud_light_scale;
    moon_color = clear_moon_color * cloud_light_scale;

    aurora_amount = get_aurora_amount();
    aurora_colors = get_aurora_colors();

    sky_color += aurora_amount * AURORA_CLOUD_LIGHTING
        * mix(aurora_colors[0], aurora_colors[1], 0.25);
#endif

    vec2 vertex_pos = gl_Vertex.xy * taau_render_scale;
    gl_Position = vec4(vertex_pos * 2.0 - 1.0, 0.0, 1.0);
}
