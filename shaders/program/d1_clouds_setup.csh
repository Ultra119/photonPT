/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d1_clouds_setup.csh:
  Single-invocation per-frame lighting & weather parameter setup for Wave32
  d1_clouds.csh (replaces d1_clouds.vsh flat varyings via bufferObject.5).

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

#include "/include/sky/clouds/parameters.glsl"

#define CLOUD_SCATTER_SSBO_RW
#include "/include/sky/clouds/scatter_clipmap.glsl"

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
#if defined WORLD_OVERWORLD
    CloudsParameters clouds_params = get_clouds_parameters();
    float overcast = get_overcast_factor(clouds_params);

    vec3 clear_sun_color = get_sun_exposure() * get_sun_tint();
    vec3 clear_moon_color = get_moon_exposure() * get_moon_tint();

    vec3 sky_color = atmosphere_upper_hemisphere_irradiance(
        clear_sun_color,
        sun_dir,
        clear_moon_color,
        moon_dir
    );

    vec3 cloud_sky_radiance;
    {
        vec3 sum = vec3(0.0);
        float wsum = 0.0;
        const int N = 128;
        for (int i = 0; i < N; ++i) {
            float z = (float(i) + 0.5) / float(N);
            float a = float(i) * 2.39996323;
            vec3 d = vec3(vec2(cos(a), sin(a)) * sqrt(max(0.0, 1.0 - z * z)), z).xzy;
            vec3 L = atmosphere_scattering(d, clear_sun_color, sun_dir, clear_moon_color, moon_dir, false);
            float w = 0.32 + 0.68 * z;
            sum += L * w;
            wsum += w;
        }
        cloud_sky_radiance = sum / wsum;
    }

    float cloud_light_scale = get_overcast_cloud_light_scale(overcast);
    vec3 sun_color = clear_sun_color * cloud_light_scale;
    vec3 moon_color = clear_moon_color * cloud_light_scale;

    float aurora_amount = get_aurora_amount();
    mat2x3 aurora_colors = get_aurora_colors();

    sky_color += aurora_amount * AURORA_CLOUD_LIGHTING
        * mix(aurora_colors[0], aurora_colors[1], 0.25);

    cloud_d1_sun       = vec4(sun_color, aurora_amount);
    cloud_d1_moon      = vec4(moon_color, 0.0);
    cloud_d1_sky       = vec4(sky_color, 0.0);
    cloud_d1_cloud_sky = vec4(cloud_sky_radiance, 0.0);
    cloud_d1_aurora0   = vec4(aurora_colors[0], 0.0);
    cloud_d1_aurora1   = vec4(aurora_colors[1], 0.0);
    cloud_d1_geom      = clouds_params.geometry;
    cloud_d1_low       = clouds_params.low_shape;
    cloud_d1_conv      = clouds_params.convection;
    cloud_d1_org       = clouds_params.organization;
    cloud_d1_opt       = clouds_params.optics;
    cloud_d1_high      = clouds_params.high_and_rays;
#endif
}
