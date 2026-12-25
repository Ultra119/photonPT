#if !defined INCLUDE_WEATHER_PROFILES
#define INCLUDE_WEATHER_PROFILES

// Clean 6-state weather catalog calibrated to real UCLA-LES 1440 cloud physics
// and Nubis, Cubed (Alligator + Curly-Alligator) two-scale 3D volumetric sculpting.
//
//   low    : x=cov_min, y=cov_max, z=stratus [0..1], w=height_scale [0.4..1.4]
//   body   : x=base_depth_m, y=extinction_scale, z=detail_type (0=wispy .. 1=billowy), w=erosion_strength
//   towers : x=convective [0..1], y=anvil [0..1], z=front_contrast [0..1]
//   high   : x=cirrus, y=cirrocumulus, z=noctilucent visibility
//   mid    : x=altocumulus, y=altostratus
struct CloudProfile {
    vec4 low;
    vec4 body;
    vec3 towers;
    vec3 high;
    vec2 mid;
};

// 1. Clear sky (sparse light cumulus scraps, open sky, high ice / noctilucent)
const CloudProfile profile_clear = CloudProfile(
    vec4(0.06, 0.30, 0.00, 0.55),
    vec4( 900.0, 0.90, 0.55, 0.88),
    vec3(0.00, 0.00, 0.65),
    vec3(0.24, 0.06, 1.00),
    vec2(0.00, 0.00)
);

// 2. Fair-weather Cumulus humilis: soft flat LCL base, airy shallow clouds
const CloudProfile profile_humilis = CloudProfile(
    vec4(0.18, 0.56, 0.00, 0.68),
    vec4(1050.0, 0.95, 0.72, 0.84),
    vec3(0.00, 0.00, 0.72),
    vec3(0.22, 0.14, 0.92),
    vec2(0.08, 0.00)
);

// 3. Classic LES Cumulus (mediocris / congestus): broad coherent cloud fields,
//    wide clear-sky corridors, flat LCL, varied billowing domes up to ~1.5 km
const CloudProfile profile_cumulus = CloudProfile(
    vec4(0.24, 0.72, 0.00, 1.00),
    vec4(1450.0, 1.00, 0.82, 0.80),
    vec3(0.12, 0.00, 0.76),
    vec3(0.20, 0.16, 0.85),
    vec2(0.12, 0.00)
);

// 4. Broken Stratocumulus: wide cohesive banks with soft blue-sky breaks
const CloudProfile profile_stratocumulus = CloudProfile(
    vec4(0.44, 0.84, 0.45, 0.82),
    vec4(1250.0, 1.02, 0.62, 0.76),
    vec3(0.00, 0.00, 0.58),
    vec3(0.10, 0.20, 0.45),
    vec2(0.22, 0.06)
);

// 5. Overcast Stratus / Rain Nimbostratus: continuous undulating rain deck
const CloudProfile profile_rain = CloudProfile(
    vec4(0.84, 0.99, 0.92, 0.92),
    vec4(1500.0, 1.15, 0.32, 0.62),
    vec3(0.00, 0.00, 0.20),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.20)
);

// 6. Thunderstorm Cumulonimbus + Anvil: heavy dark deck, deep convective towers, fibrous anvil
const CloudProfile profile_thunder = CloudProfile(
    vec4(0.76, 1.00, 0.58, 1.10),
    vec4(1650.0, 1.22, 0.84, 0.72),
    vec3(1.00, 1.00, 0.65),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);

// Regional climate anchors (BIOME_WEATHER_VARIATION)
const float cloud_region_frequency = 0.000012;
const vec2 region_dry_range = vec2(0.26, 0.44);
const vec2 region_cold_range = vec2(0.17, 0.36);
const float region_coverage_limit = 0.14;

const CloudProfile profile_arid = CloudProfile(
    vec4(0.16, 0.48, 0.12, 0.65),
    vec4(1000.0, 0.92, 0.62, 0.86),
    vec3(0.00, 0.00, 0.65),
    vec3(0.12, 0.14, 0.40),
    vec2(0.00, 0.00)
);

const CloudProfile profile_snow = CloudProfile(
    vec4(0.76, 0.96, 0.90, 0.85),
    vec4(1300.0, 1.00, 0.36, 0.68),
    vec3(0.00, 0.00, 0.22),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.15)
);

// Smooth automatic weather thresholds
const vec2 fair_cloud_range = vec2(0.20, 0.40);
const vec2 cumulus_range = vec2(0.36, 0.60);
const vec2 stratocu_range = vec2(0.56, 0.80);
const vec2 overcast_range = vec2(0.72, 0.92);
const vec2 front_range = vec2(0.60, 0.86);
const vec2 thunder_range = vec2(0.12, 0.90);
const float front_frequency_shift = 0.22;

#endif // INCLUDE_WEATHER_PROFILES
