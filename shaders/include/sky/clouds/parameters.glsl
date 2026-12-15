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
    // x: regional lift threshold (hi = x + tower_threshold_width),
    // y: packed special (mammatus, virga_shafts, lenticular, supercell),
    // z: packed org_ice (streets, open_cells, cirrus_uncinus, cirrostratus_veil),
    // w: packed mid_wave (altocumulus, altostratus, asperitas, anvil_spread)
    vec4 organization;
    // x: extinction_coeff, y: packed form (base_smooth, base_solid, surf_smooth, edge_soft),
    // z: packed pattern (horiz_mass, flattening, undulation, storm_sculpt), w: micro_detail_weight
    vec4 optics;
    // x: cirrus_amount, y: cirrocumulus_amount, z: noctilucent_amount, w: crepuscular_rays_amount
    vec4 high_and_rays;
};

// Pack/unpack 4 normalized [0, 1] morphology controls into a strictly normal,
// positive IEEE-754 float (byte3 in [2, 124] -> exponent in [4, 249], never
// NaN/Inf/denormal across flat vertex-to-fragment varyings).
float pack_cloud_morph(vec4 v) {
    vec4 q = vec4(
        clamp(v.xyz, 0.0, 1.0),
        mix(2.0 / 255.0, 124.0 / 255.0, clamp(v.w, 0.0, 1.0))
    );
    return uintBitsToFloat(packUnorm4x8(q));
}

vec4 unpack_cloud_morph(float encoded) {
    vec4 u = unpackUnorm4x8(floatBitsToUint(encoded));
    return vec4(
        u.xyz,
        clamp((u.w - 2.0 / 255.0) * (255.0 / 122.0), 0.0, 1.0)
    );
}

vec4 clouds_unpack_special(CloudsParameters p) { return unpack_cloud_morph(p.organization.y); }
vec4 clouds_unpack_org_ice(CloudsParameters p) { return unpack_cloud_morph(p.organization.z); }
vec4 clouds_unpack_mid_wave(CloudsParameters p) { return unpack_cloud_morph(p.organization.w); }

#endif // INCLUDE_SKY_CLOUDS_PARAMETERS
