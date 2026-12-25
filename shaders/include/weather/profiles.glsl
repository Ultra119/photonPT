#if !defined INCLUDE_WEATHER_PROFILES
#define INCLUDE_WEATHER_PROFILES

// Clean 6-regime meteorological scaffold for the 3D cumulus tower constructor
// + v3 two-scale Nubis^3 / LES-adiabatic surface (b22b8fe).
//
// Regimes in scaffold:
//   1a. profile_humilis       (A1: calm flat LCL cushions, shallow soft domes)
//   1b. profile_cumulus       (A2: broken multi-dome cumulus banks, clear corridors)
//   1c. profile_congestus     (A4: tall multi-turret cauliflower towers, strong overhang)
//   2.  profile_streets       (A3 scaffold: wind-aligned cumulus streets)
//   3.  profile_stratocumulus (B2/B3 scaffold: broken undulating deck)
//   4.  profile_rain          (E1 scaffold: cohesive nimbostratus rain deck)
//   5.  profile_thunder       (D1-D4 scaffold: deep Cb towers + overhanging anvil)
//   0.  profile_clear         (sparse high-visibility fair sky)
//
// Field layout:
//   low    : x=cov_min, y=cov_max, z=stratus [0..1], w=tower_strength [0..1]
//   body   : x=base_depth_m (pedestal+dome scale), y=extinction_scale, z=detail_type, w=erosion_str
//   towers : x=tower_height_m (extra 3D turret height), y=anvil [0..1], z=streets_undul [0..1]
//   high   : x=cirrus, y=cirrocumulus, z=noctilucent visibility
//   mid    : x=altocumulus, y=altostratus
struct CloudProfile {
    vec4 low;
    vec4 body;
    vec3 towers;
    vec3 high;
    vec2 mid;
};

// 0. Clear sky (sparse fair-weather cumulus, mostly calm humilis)
const CloudProfile profile_clear = CloudProfile(
    vec4(0.16, 0.36, 0.00, 0.34),
    vec4(2200.0, 0.92, 0.68, 0.80),
    vec3( 200.0, 0.00, 0.00),
    vec3(0.24, 0.06, 1.00),
    vec2(0.00, 0.00)
);

// 1a. A1 Cumulus humilis: calm separated fair-weather pillows biased low, still varied by cells
const CloudProfile profile_humilis = CloudProfile(
    vec4(0.28, 0.52, 0.00, 0.36),
    vec4(2200.0, 1.00, 0.74, 0.76),
    vec3( 200.0, 0.00, 0.00),
    vec3(0.22, 0.14, 0.92),
    vec2(0.08, 0.00)
);

// 1b. A2 Cumulus mediocris / default mixed sunny sky: spatial cells (12-25 km) naturally mix
//     broken stratocumulus, humilis, mediocris domes, and occasional tall congestus towers
const CloudProfile profile_cumulus = CloudProfile(
    vec4(0.36, 0.66, 0.00, 0.62),
    vec4(2850.0, 1.06, 0.82, 0.72),
    vec3( 350.0, 0.00, 0.00),
    vec3(0.20, 0.16, 0.85),
    vec2(0.12, 0.00)
);

// 1c. A4 Cumulus congestus: active convective sky biased toward towering 2.4-3.2 km cathedrals
//     contrasted against lower flanking cumulus and wide blue corridors
const CloudProfile profile_congestus = CloudProfile(
    vec4(0.36, 0.68, 0.00, 0.84),
    vec4(3000.0, 1.12, 0.88, 0.70),
    vec3( 550.0, 0.00, 0.00),
    vec3(0.18, 0.14, 0.78),
    vec2(0.08, 0.00)
);

// 2. A3 Cloud streets (scaffold ready for Step 3 tuning)
const CloudProfile profile_streets = CloudProfile(
    vec4(0.30, 0.58, 0.04, 0.48),
    vec4(2200.0, 0.98, 0.78, 0.76),
    vec3( 300.0, 0.00, 0.85),
    vec3(0.18, 0.14, 0.88),
    vec2(0.08, 0.00)
);

// 3. B2/B3 Stratocumulus / Undulatus (scaffold ready for Step 3 tuning)
const CloudProfile profile_stratocumulus = CloudProfile(
    vec4(0.46, 0.80, 0.48, 0.28),
    vec4(1900.0, 1.02, 0.62, 0.74),
    vec3( 250.0, 0.00, 0.65),
    vec3(0.10, 0.20, 0.45),
    vec2(0.22, 0.06)
);

// 4. E1 Rain Nimbostratus (scaffold ready for Step 3 tuning)
const CloudProfile profile_rain = CloudProfile(
    vec4(0.84, 0.99, 0.92, 0.18),
    vec4(2200.0, 1.15, 0.34, 0.62),
    vec3( 300.0, 0.00, 0.00),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.20)
);

// 5. D1-D4 Thunderstorm Cumulonimbus + Anvil (preserved strong storm depth)
const CloudProfile profile_thunder = CloudProfile(
    vec4(0.74, 1.00, 0.55, 0.94),
    vec4(2400.0, 1.18, 0.84, 0.70),
    vec3(2600.0, 1.00, 0.00),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);

// Regional climate anchors (BIOME_WEATHER_VARIATION)
const float cloud_region_frequency = 0.000012;
const vec2 region_dry_range = vec2(0.26, 0.44);
const vec2 region_cold_range = vec2(0.17, 0.36);
const float region_coverage_limit = 0.14;

const CloudProfile profile_arid = CloudProfile(
    vec4(0.14, 0.44, 0.10, 0.30),
    vec4( 700.0, 0.92, 0.62, 0.86),
    vec3( 300.0, 0.00, 0.00),
    vec3(0.12, 0.14, 0.40),
    vec2(0.00, 0.00)
);

const CloudProfile profile_snow = CloudProfile(
    vec4(0.76, 0.96, 0.90, 0.15),
    vec4(1200.0, 1.00, 0.36, 0.68),
    vec3( 200.0, 0.00, 0.00),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.15)
);

// Smooth automatic weather thresholds
const vec2 fair_cloud_range = vec2(0.18, 0.38);
const vec2 cumulus_range = vec2(0.36, 0.60);
const vec2 stratocu_range = vec2(0.58, 0.82);
const vec2 overcast_range = vec2(0.74, 0.94);
const vec2 front_range = vec2(0.62, 0.88);
const vec2 thunder_range = vec2(0.12, 0.90);
const float front_frequency_shift = 0.22;

#endif // INCLUDE_WEATHER_PROFILES
