#if !defined INCLUDE_LIGHTING_COLORS_BLOCKLIGHT_COLOR
#define INCLUDE_LIGHTING_COLORS_BLOCKLIGHT_COLOR

#include "/include/utility/color.glsl"

const vec3 blocklight_color
    = from_srgb(vec3(1.00, 0.75, 0.63)) * EMISSION_STRENGTH;
const float blocklight_scale = 6.0;
const float emission_scale = 40.0 * EMISSION_STRENGTH;

#endif // INCLUDE_LIGHTING_COLORS_BLOCKLIGHT_COLOR
