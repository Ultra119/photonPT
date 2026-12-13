/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/gbuffers_weather:
  Handle rain and snow particles

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec4 frag_color;

/* RENDERTARGETS: 13 */

in vec2 uv;

flat in vec4 tint;
#if defined WORLD_OVERWORLD && defined CLOUDS_VOLUMETRIC
in float world_y;
flat in float cloud_base_y;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D gtexture;

uniform int moonPhase;
uniform float rainStrength;
uniform int frameCounter;

uniform vec3 sun_dir;

uniform vec2 taa_offset;
uniform vec2 view_pixel_size;

uniform float biome_may_snow;

#include "/include/lighting/colors/weather_color.glsl"
#include "/include/utility/encoding.glsl"

const uint rain_flag = 253u;
const uint snow_flag = 254u;

void main() {
#if defined TAA && defined TAAU
    vec2 coord = gl_FragCoord.xy * view_pixel_size * rcp(taau_render_scale);
    if (clamp01(coord) != coord) {
        discard;
    }
#endif

    vec4 base_color = texture(gtexture, uv);
    if (base_color.a < 0.1) {
        discard;
    }

    float below_clouds = 1.0;
#if defined WORLD_OVERWORLD && defined CLOUDS_VOLUMETRIC
    // Precipitation forms at the cloud base (LCL); fade out smoothly entering
    // the cloud layer so no rain/snow falls inside or above the clouds.
    below_clouds = 1.0 - smoothstep(cloud_base_y - 10.0, cloud_base_y + 2.0, world_y);
    if (below_clouds < eps) {
        discard;
    }
#endif

    bool is_rain = (abs(base_color.r - base_color.b) > eps);

    frag_color = is_rain
        ? vec4(get_rain_color(), RAIN_OPACITY * base_color.a) * tint
        : vec4(get_snow_color(), SNOW_OPACITY * base_color.a) * tint;
    frag_color.a *= below_clouds;
    frag_color.rgb *= frag_color.a;
}
