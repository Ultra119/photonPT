#if !defined INCLUDE_SKY_CLOUDS_PARAMETERS
#define INCLUDE_SKY_CLOUDS_PARAMETERS

// Kept compact to stay well under macOS/OpenGL vertex varying location limits
// in d0_sky_map.vsh.
struct CloudsParameters {
    // Low/convective deck (packed to minimize varying slots)
    // x: base_radius (m), y: base_depth (m), z: tower_height (m), w: max_depth (m)
    vec4 geometry;
    // x: coverage_min, y: coverage_max, z: stratus_blend, w: development
    vec4 low_shape;
    // x: convective_strength, y: anvil_strength, z: front_contrast, w: wind_shear
    vec4 convection;
    // x: mid_coverage_min, y: mid_coverage_max, z: mid_stratus_blend, w: mid_altitude (m above base)
    vec4 mid_layer;
    // x: extinction_coeff, y: scattering_coeff, z: macro_detail_weight, w: micro_detail_weight
    vec4 optics;
    // x: cirrus_amount, y: cirrocumulus_amount, z: noctilucent_amount, w: crepuscular_rays_amount
    vec4 high_and_rays;
};

#endif // INCLUDE_SKY_CLOUDS_PARAMETERS
