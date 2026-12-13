#if !defined INCLUDE_WEATHER_PROFILES
#define INCLUDE_WEATHER_PROFILES

// Endpoints of the continuous weather blend, before user multipliers.
// The low and high decks can evolve independently.
struct CloudProfile {
    vec4 low;    // coverage min, max, stratus fraction, cumulus development
    vec4 body;   // depth scale, extinction scale, front contrast, detail scale
    vec3 towers; // height scale, anvil strength, regional lift threshold
    vec3 high;   // cirrus, cirrocumulus, noctilucent visibility
};

// Low coverage controls the condensation threshold of the noise, not a
// percentage of sky. Higher lift thresholds admit fewer deep updrafts.

// Fair skies and high ice
const CloudProfile profile_clear = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.65, 0.85, 0.10, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.00, 0.00, 1.00)
);
const CloudProfile profile_cirrus = CloudProfile(
    vec4(0.03, 0.18, 0.00, 0.52), vec4(0.66, 0.88, 0.28, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.38, 0.08, 1.00)
);
const CloudProfile profile_cirrocumulus = CloudProfile(
    vec4(0.11, 0.33, 0.05, 0.65), vec4(0.70, 0.90, 0.38, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.09, 0.76, 0.95)
);

// Fair-weather puffs beneath a shallow inversion, then deeper cumulus
const CloudProfile profile_humilis = CloudProfile(
    vec4(0.26, 0.51, 0.00, 0.72), vec4(0.48, 0.94, 0.32, 0.88),
    vec3(0.00, 0.00, 0.56), vec3(0.16, 0.19, 0.95)
);
const CloudProfile profile_cumulus = CloudProfile(
    vec4(0.36, 0.59, 0.00, 0.90), vec4(0.80, 1.00, 0.40, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.17, 0.24, 0.90)
);
const CloudProfile profile_stratocumulus = CloudProfile(
    vec4(0.51, 0.76, 0.42, 0.55), vec4(0.84, 0.96, 0.48, 0.92),
    vec3(0.00, 0.00, 0.56), vec3(0.10, 0.37, 0.55)
);
const CloudProfile profile_stratus = CloudProfile(
    vec4(0.76, 0.94, 0.95, 0.10), vec4(0.75, 0.94, 0.12, 0.84),
    vec3(0.00, 0.00, 0.56), vec3(0.04, 0.00, 0.18)
);

// Localized towers in broken cloud and mature fronts with ice caps
const CloudProfile profile_congestus = CloudProfile(
    vec4(0.32, 0.55, 0.02, 1.00), vec4(0.86, 1.00, 0.66, 1.00),
    vec3(0.52, 0.00, 0.52), vec3(0.18, 0.16, 0.75)
);
const CloudProfile profile_cumulonimbus = CloudProfile(
    vec4(0.36, 0.64, 0.10, 0.94), vec4(0.95, 1.00, 0.86, 0.98),
    vec3(0.94, 0.90, 0.49), vec3(0.11, 0.04, 0.50)
);

// Minecraft precipitation and the trailing deck
const CloudProfile profile_showers = CloudProfile(
    vec4(0.54, 0.80, 0.38, 0.68), vec4(0.97, 1.04, 0.75, 0.98),
    vec3(0.00, 0.00, 0.54), vec3(0.06, 0.12, 0.20)
);
const CloudProfile profile_rain = CloudProfile(
    vec4(0.82, 0.98, 0.84, 0.20), vec4(1.04, 1.08, 0.24, 0.86),
    vec3(0.00, 0.00, 0.52), vec3(0.00, 0.00, 0.00)
);
const CloudProfile profile_thunder = CloudProfile(
    vec4(0.80, 1.00, 0.64, 0.44), vec4(1.12, 1.14, 0.72, 0.95),
    vec3(1.00, 1.00, 0.42), vec3(0.00, 0.00, 0.00)
);
// Region controls. Frequency is in texture repeats per Minecraft block.
// The first range fades dry air out as humidity rises, the second fades
// cold air out as temperature rises. The regions share one sky and tower
// profile, so only .low is used from the two regional presets below.
const float cloud_region_frequency = 0.000012;
const vec2 region_dry_range = vec2(0.26, 0.44);
const vec2 region_cold_range = vec2(0.17, 0.36);
const float region_coverage_limit = 0.12;

const CloudProfile profile_snow = CloudProfile(
    vec4(0.80, 0.96, 0.94, 0.12), vec4(0.90, 0.96, 0.15, 0.78),
    vec3(0.00, 0.00, 0.56), vec3(0.00, 0.00, 0.00)
);
const CloudProfile profile_arid = CloudProfile(
    vec4(0.36, 0.62, 0.26, 0.52), vec4(0.78, 0.88, 0.58, 1.05),
    vec3(0.00, 0.00, 0.56), vec3(0.10, 0.22, 0.20)
);
const CloudProfile profile_clearing = CloudProfile(
    vec4(0.37, 0.63, 0.22, 0.68), vec4(0.83, 0.95, 0.64, 0.96),
    vec3(0.00, 0.00, 0.56), vec3(0.08, 0.32, 0.70)
);

// Lower deck during local rain. Scud hangs below the main sheet. The
// thunderstorm shelf rises over an inflow region with thinner low cloud.
const float rain_scud_strength = 0.47;
const float thunder_scud_strength = 0.65;
const float thunder_shelf_strength = 0.74;
const float thunder_inflow_thinning = 0.59;
// Large storm banks outlive small cells passing through them. All four
// weights are fractions. They do not change Minecraft's weather timer.
const float thunder_bank_strength = 0.64;
const float thunder_bank_drift = 0.46;
const float thunder_shoulder_strength = 0.76;
const float thunder_base_shelter = 0.84;
// Horizontal displacement of upper lobes, in fractions of the deck depth.
const float thunder_lobe_drift = 0.68;

// Smooth thresholds for automatic weather. A front needs both a passing
// pressure wave and warm, humid air. Wet ground alone cannot trigger one.
const vec2 front_range = vec2(0.55, 0.80);
const vec2 storm_range = vec2(0.70, 0.90);
const vec2 warm_range = vec2(0.20, 0.64);
const vec2 moist_range = vec2(0.26, 0.54);
const float front_frequency_shift = 0.22;
const float tower_threshold_width = 0.17;
const vec2 fair_cloud_range = vec2(0.21, 0.38);
const vec2 inversion_range = vec2(0.36, 0.58);
const vec2 broken_deck_range = vec2(0.48, 0.76);
const vec2 overcast_range = vec2(0.60, 0.84);
const vec2 clearing_range = vec2(0.18, 0.92);
const vec2 thunder_range = vec2(0.12, 0.92);
const float upper_moisture_speed = 0.00073;
const float mixing_speed = 0.0019;

#endif // INCLUDE_WEATHER_PROFILES
