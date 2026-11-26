#if !defined INCLUDE_LIGHTING_COLORS_END_COLOR
#define INCLUDE_LIGHTING_COLORS_END_COLOR

#include "/include/utility/color.glsl"

const vec3 end_light_base_color = from_srgb(vec3(1.00, 0.50, 0.25));
const vec3 end_ambient_base_color = from_srgb(vec3(0.75, 0.33, 1.00));

vec3 get_light_color() {
    return end_light_base_color * END_LIGHT_I;
}

vec3 get_ambient_color() {
    return end_ambient_base_color * END_AMBIENT_I;
}

#endif
