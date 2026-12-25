#if !defined INCLUDE_SKY_CLOUDS_CONSTANTS
#define INCLUDE_SKY_CLOUDS_CONSTANTS

#include "/include/sky/atmosphere.glsl"

// Nominal tropospheric cloud-base depth (independent of LCL altitude shifts)
const float clouds_volumetric_thickness
    = CLOUDS_VOLUMETRIC_ALTITUDE * CLOUDS_VOLUMETRIC_THICKNESS;

// Mid-altitude planar altocumulus / altostratus layer (~5 km)
// Vertical optical depth at density = 1 is ~1.8 (thin mackerel cells / veil).
const float clouds_altocumulus_altitude = 5000.0;
const float clouds_altocumulus_radius = planet_radius + clouds_altocumulus_altitude;
const float clouds_altocumulus_thickness = 420.0;
const float clouds_altocumulus_extinction_coeff = 0.0042;

// High-altitude planar cirrus / cirrocumulus layer
const float clouds_cirrus_radius = planet_radius + CLOUDS_CIRRUS_ALTITUDE;
const float clouds_cirrus_extinction_coeff = 0.15;
const float clouds_cirrus_scattering_coeff = clouds_cirrus_extinction_coeff;

// Mesospheric noctilucent clouds
const float clouds_noctilucent_altitude = 80000.0;
const float clouds_noctilucent_radius
    = planet_radius + clouds_noctilucent_altitude;

#endif // INCLUDE_SKY_CLOUDS_CONSTANTS
