#if !defined INCLUDE_SKY_RAYLEIGH
#define INCLUDE_SKY_RAYLEIGH

#include "/include/utility/color.glsl"

// Linear scattering coefficients for Rec. 709 primaries, converted to the
// Rec. 2020 working space. Cross sections are not sRGB display colors.
const vec3 air_rayleigh_coefficient
    = vec3(8.059375432e-06, 1.671209429e-05, 4.080133294e-05)
    * rec709_to_rec2020;

#endif // INCLUDE_SKY_RAYLEIGH
