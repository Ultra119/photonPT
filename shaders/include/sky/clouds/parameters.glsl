#if !defined INCLUDE_SKY_CLOUDS_PARAMETERS
#define INCLUDE_SKY_CLOUDS_PARAMETERS

// Kept compact to stay well under macOS/OpenGL vertex varying location limits
// in d0_sky_map.vsh.
struct CloudsParameters {
    // Low/convective deck (packed to minimize varying slots)
    // x: base_radius (m), y: base_depth (m), z: tower_height (m), w: max_depth (m)
    vec4 geometry;
    // x: approx_cov_min, y: approx_cov_max, z: stratus_blend, w: development
    vec4 low_shape;
    // x: convective_strength, y: anvil_strength, z: spatial_zone_mix [0..1], w: wind_shear
    vec4 convection;
    // x: packed hzd_ndf (footprint, coverage_bias_01, type_bias_01, scattered_mode),
    // y: packed hzd_shape (max_height, height_var_01, height_from_cov, table_type_cu),
    // z: packed org_ice (bank_elong, bank_scale_01, cirrus_uncinus, cirrostratus_veil),
    // w: packed mid_wave (altocumulus, altostratus, streets_a3, undulatus_b2)
    vec4 organization;
    // x: extinction_coeff,
    // y: packed optics_detail (detail_type, erosion_str, reserved, rain_open),
    // z: packed morph_3d (asperitas, cb_massive, supercell, fractus_boost),
    // w: detail_slider (CLOUDS_VOLUMETRIC_DETAIL_STRENGTH)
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

// Decoded HZD NDF controls:
//   x: footprint [0..1] (0 = connected Perlin, 1 = Perlin-Worley islands)
//   y: coverage_bias [-0.6..+0.6] (post-gate W2 bias)
//   z: type_bias [-1.0..+1.0] (W2 NDF topType bias)
//   w: scattered_mode [0..1] (0 = HZD_NDF_DEFAULTS, 1 = LAYOUT_PRESETS.scattered)
vec4 clouds_unpack_hzd_ndf(CloudsParameters p) {
    vec4 u = unpack_cloud_morph(p.organization.x);
    return vec4(u.x, (u.y - 0.5) * 1.2, (u.z - 0.5) * 2.0, u.w);
}

// Decoded HZD shaper controls:
//   x: max_height [0..1] (NDF layer top fraction)
//   y: height_variation [0..0.4] (NDF regional min/max height spread)
//   z: height_from_cov [0..1] (also height_cov_ref; 0.40 default, 0.85 scattered)
//   w: table_type_cu [0..1] (Nubis Evolved LUT cumulus anchor: 0.40..0.75)
vec4 clouds_unpack_hzd_shape(CloudsParameters p) {
    vec4 u = unpack_cloud_morph(p.organization.y);
    return vec4(u.x, u.y * 0.4, u.z, u.w);
}

vec4 clouds_unpack_special(CloudsParameters p) { return unpack_cloud_morph(p.organization.y); }
vec4 clouds_unpack_org_ice(CloudsParameters p) { return unpack_cloud_morph(p.organization.z); }
vec4 clouds_unpack_mid_wave(CloudsParameters p) { return unpack_cloud_morph(p.organization.w); }

// Decoded optics detail & pattern controls (optics.y):
//   x: detail_type [0..1] (0 = wispy, 1 = billowy cauliflower)
//   y: erosion_str [0..1] (Nubis^3 erosion weight anchor; 0.72 baseline)
//   z: reserved
//   w: rain_open   [0..1] (preserves sunlit breaks during rain/supercell)
vec4 clouds_unpack_optics_detail(CloudsParameters p) { return unpack_cloud_morph(p.optics.y); }

// Decoded native 3D morphology controls (optics.z):
//   x: asperitas     [0..1] (turbulent ocean-wave underside base relief)
//   y: cb_massive    [0..1] (colossal single ~60-deg vapor-fringed Cb massif, D2)
//   z: supercell     [0..1] (terraced rotating mothership mesocyclone, D5)
//   w: fractus_boost [0..1] (extra ragged fair-weather / shower fractus wisps)
vec4 clouds_unpack_morph_3d(CloudsParameters p) { return unpack_cloud_morph(p.optics.z); }

#endif // INCLUDE_SKY_CLOUDS_PARAMETERS
