#if !defined INCLUDE_FOG_OVERWORLD_LIGHTING
#define INCLUDE_FOG_OVERWORLD_LIGHTING

#if defined PROGRAM_DEFERRED0
// The sky-map pass evaluates the current weather directly, before fogging the
// reflection map. Sampling that map here would feed fog back into its lighting.
vec3 air_fog_ambient_color();
#else
#include "/include/sky/projection.glsl"
vec3 air_fog_ambient_color() {
    return texelFetch(colortex4, ivec2(sky_meta_x, 101), 0).rgb;
}
#endif

#endif // INCLUDE_FOG_OVERWORLD_LIGHTING
