#if !defined INCLUDE_WEATHER_PROFILES
#define INCLUDE_WEATHER_PROFILES

// Endpoints of the continuous weather blend, before user multipliers.
// The low, mid and high decks evolve independently.
//
// Universal morphology controls (driven purely from this catalogue):
//   form.x    base_smoothness    : 0 = ragged base, 1 = sleek condensation (LCL) underside
//   form.y    base_solidity      : 0 = airy wispy base, 1 = dense cohesive shaded belly
//   form.z    surface_smoothness : 0 = crisp fine sponge detail, 1 = smooth stepped pillows
//   form.w    edge_softness      : 0 = sharp convective dome rim, 1 = soft misty boundary
//   pattern.x horizontal_mass    : 0 = small isolated puffs, 1 = broad massive slabs & banks
//   pattern.y flattening         : 0 = tall convective domes, 1 = squat capped/layered slabs
//   pattern.z undulation         : 0 = isotropic cells, 1 = organized wave rolls / cloud streets
//   pattern.w storm_sculpt       : 0 = ordinary clouds, 1 = striated storm shelf & deep structure
//   special.x mammatus           : 0 = normal anvil/edge underside, 1 = inverted mammatus pouches
//   special.y virga_shafts       : 0 = clean base, 1 = local rain shafts / slanted virga curtains
//   special.z lenticular         : 0 = convective cells, 1 = smooth stacked aerodynamic wave lenses
//   special.w supercell          : 0 = ordinary storm, 1 = terraced mesocyclone storm disc
//   layers.x  altocumulus        : 0 = off, 1 = mid-altitude (~4.5 km) mackerel cloud cells
//   layers.y  altostratus        : 0 = off, 1 = mid-altitude (~4.5 km) milky translucent veil
//   layers.z  cirrus_uncinus     : 0 = classic cirrus, 1 = hooked mares'-tails wind-shear streaks
//   layers.w  cirrostratus_veil  : 0 = off, 1 = silky high-ice veil with soft 22-deg solar glow
//   extra.x   asperitas          : 0 = normal base relief, 1 = turbulent ocean-wave underside
//   extra.y   anvil_spread       : 0 = compact anvil, 1 = broad fibrous downwind Cb incus cap
struct CloudProfile {
    vec4 low;     // coverage min, max, stratus fraction, cumulus development
    vec4 body;    // depth scale, extinction scale, front contrast, detail scale
    vec3 towers;  // height scale, anvil strength, regional lift threshold
    vec3 high;    // cirrus, cirrocumulus, noctilucent visibility
    vec4 form;    // base_smoothness, base_solidity, surface_smoothness, edge_softness
    vec4 pattern; // horizontal_mass, flattening, undulation, storm_sculpt
    vec4 special; // mammatus, virga_shafts, lenticular, supercell
    vec4 layers;  // altocumulus, altostratus, cirrus_uncinus, cirrostratus_veil
    vec2 extra;   // asperitas, anvil_spread
};

// Low coverage controls the condensation threshold of the noise, not a
// percentage of sky. Higher lift thresholds admit fewer deep updrafts.

// --- Fair skies and high ice ---
const CloudProfile profile_clear = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.65, 0.85, 0.10, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.00, 0.00, 1.00),
    vec4(0.60, 0.40, 0.50, 0.50), vec4(0.45, 0.40, 0.15, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cirrus = CloudProfile(
    vec4(0.03, 0.18, 0.00, 0.52), vec4(0.66, 0.88, 0.28, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.38, 0.08, 1.00),
    vec4(0.62, 0.42, 0.52, 0.52), vec4(0.45, 0.45, 0.20, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.18, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cirrus_uncinus = CloudProfile(
    vec4(0.04, 0.20, 0.00, 0.56), vec4(0.62, 0.88, 0.28, 0.96),
    vec3(0.00, 0.00, 0.56), vec3(0.72, 0.10, 1.00),
    vec4(0.66, 0.48, 0.54, 0.50), vec4(0.50, 0.48, 0.24, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.10, 0.00, 0.92, 0.08),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cirrostratus = CloudProfile(
    vec4(0.08, 0.28, 0.08, 0.44), vec4(0.64, 0.88, 0.24, 0.90),
    vec3(0.00, 0.00, 0.56), vec3(0.52, 0.14, 0.72),
    vec4(0.66, 0.52, 0.60, 0.56), vec4(0.62, 0.64, 0.34, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.12, 0.22, 0.35, 0.92),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cirrocumulus = CloudProfile(
    vec4(0.11, 0.33, 0.05, 0.65), vec4(0.70, 0.90, 0.38, 1.00),
    vec3(0.00, 0.00, 0.56), vec3(0.09, 0.76, 0.95),
    vec4(0.68, 0.50, 0.58, 0.54), vec4(0.54, 0.50, 0.36, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.14, 0.00, 0.08, 0.00),
    vec2(0.00, 0.00)
);

// --- Fair-weather puffs, streets, windy shreds and layered decks ---
const CloudProfile profile_humilis = CloudProfile(
    vec4(0.10, 0.56, 0.00, 0.78), vec4(0.68, 0.92, 0.56, 0.84),
    vec3(0.00, 0.00, 0.56), vec3(0.20, 0.22, 0.95),
    vec4(0.92, 0.78, 0.68, 0.56), vec4(0.80, 0.66, 0.32, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.14, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cumulus = CloudProfile(
    vec4(0.12, 0.70, 0.00, 0.92), vec4(1.06, 1.00, 0.68, 0.90),
    vec3(0.00, 0.00, 0.56), vec3(0.24, 0.24, 0.90),
    vec4(0.90, 0.84, 0.64, 0.52), vec4(0.76, 0.38, 0.22, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.18, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cloud_streets = CloudProfile(
    vec4(0.18, 0.70, 0.04, 0.86), vec4(0.82, 0.98, 0.54, 0.88),
    vec3(0.00, 0.00, 0.56), vec3(0.20, 0.20, 0.92),
    vec4(0.90, 0.78, 0.64, 0.50), vec4(0.68, 0.56, 0.92, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.16, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_fractocumulus = CloudProfile(
    vec4(0.16, 0.62, 0.00, 0.62), vec4(0.60, 0.90, 0.58, 1.04),
    vec3(0.00, 0.00, 0.58), vec3(0.22, 0.24, 0.95),
    vec4(0.26, 0.34, 0.30, 0.66), vec4(0.24, 0.30, 0.28, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.20, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_stratocumulus = CloudProfile(
    vec4(0.42, 0.78, 0.42, 0.58), vec4(0.96, 1.00, 0.54, 0.92),
    vec3(0.00, 0.00, 0.56), vec3(0.14, 0.38, 0.55),
    vec4(0.54, 0.76, 0.46, 0.46), vec4(0.84, 0.64, 0.74, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.12, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_undulatus = CloudProfile(
    vec4(0.58, 0.84, 0.54, 0.44), vec4(0.76, 0.96, 0.46, 0.88),
    vec3(0.00, 0.00, 0.56), vec3(0.08, 0.22, 0.45),
    vec4(0.42, 0.76, 0.52, 0.46), vec4(0.86, 0.78, 1.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.18, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_stratus = CloudProfile(
    vec4(0.76, 0.94, 0.95, 0.10), vec4(0.75, 0.94, 0.12, 0.84),
    vec3(0.00, 0.00, 0.56), vec3(0.04, 0.00, 0.18),
    vec4(0.24, 0.64, 0.40, 0.46), vec4(0.88, 0.84, 0.48, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_asperitas = CloudProfile(
    vec4(0.74, 0.94, 0.72, 0.32), vec4(0.88, 1.02, 0.38, 0.86),
    vec3(0.00, 0.00, 0.56), vec3(0.04, 0.00, 0.15),
    vec4(0.34, 0.80, 0.72, 0.44), vec4(0.92, 0.72, 0.86, 0.25),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.15, 0.00, 0.00),
    vec2(0.95, 0.00)
);

// --- Mid-level decks (~4.5 km) and rare aerodynamic wave lenses ---
const CloudProfile profile_altocumulus = CloudProfile(
    vec4(0.14, 0.36, 0.00, 0.66), vec4(0.48, 0.92, 0.30, 0.90),
    vec3(0.00, 0.00, 0.56), vec3(0.18, 0.26, 0.85),
    vec4(0.88, 0.70, 0.62, 0.48), vec4(0.62, 0.68, 0.42, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.88, 0.08, 0.22, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_altostratus = CloudProfile(
    vec4(0.18, 0.44, 0.32, 0.30), vec4(0.64, 0.88, 0.22, 0.82),
    vec3(0.00, 0.00, 0.56), vec3(0.14, 0.06, 0.25),
    vec4(0.54, 0.64, 0.72, 0.68), vec4(0.84, 0.84, 0.58, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.14, 0.90, 0.10, 0.38),
    vec2(0.00, 0.00)
);
const CloudProfile profile_lenticularis = CloudProfile(
    vec4(0.28, 0.58, 0.00, 0.82), vec4(0.76, 1.04, 0.74, 0.52),
    vec3(0.00, 0.00, 0.58), vec3(0.24, 0.14, 0.95),
    vec4(0.96, 0.86, 0.98, 0.36), vec4(0.72, 0.76, 0.62, 0.00),
    vec4(0.00, 0.00, 0.95, 0.00), vec4(0.15, 0.00, 0.30, 0.00),
    vec2(0.00, 0.00)
);

// --- Localized convective turrets, towers and mature fronts with ice caps ---
const CloudProfile profile_castellanus = CloudProfile(
    vec4(0.36, 0.66, 0.06, 0.94), vec4(0.68, 1.02, 0.64, 1.06),
    vec3(0.36, 0.00, 0.46), vec3(0.22, 0.26, 0.80),
    vec4(0.86, 0.80, 0.36, 0.24), vec4(0.46, 0.16, 0.78, 0.10),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.38, 0.00, 0.25, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_congestus = CloudProfile(
    vec4(0.16, 0.74, 0.02, 1.00), vec4(1.20, 1.14, 0.74, 0.92),
    vec3(0.58, 0.00, 0.50), vec3(0.20, 0.18, 0.75),
    vec4(0.84, 0.86, 0.52, 0.38), vec4(0.68, 0.12, 0.16, 0.15),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.16, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_cumulonimbus = CloudProfile(
    vec4(0.34, 0.64, 0.10, 0.94), vec4(0.98, 1.24, 0.86, 0.94),
    vec3(0.94, 0.90, 0.49), vec3(0.11, 0.04, 0.50),
    vec4(0.74, 0.88, 0.56, 0.36), vec4(0.76, 0.08, 0.14, 0.65),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.45)
);
const CloudProfile profile_isolated_cb = CloudProfile(
    vec4(0.18, 0.44, 0.00, 0.96), vec4(0.84, 1.04, 0.92, 1.00),
    vec3(1.00, 1.00, 0.56), vec3(0.20, 0.08, 0.75),
    vec4(0.82, 0.88, 0.46, 0.28), vec4(0.70, 0.10, 0.12, 0.55),
    vec4(0.12, 0.35, 0.00, 0.00), vec4(0.10, 0.00, 0.35, 0.00),
    vec2(0.00, 1.00)
);

// --- Minecraft precipitation, storm archetypes and trailing deck ---
const CloudProfile profile_showers = CloudProfile(
    vec4(0.54, 0.80, 0.38, 0.68), vec4(0.97, 1.04, 0.75, 0.98),
    vec3(0.00, 0.00, 0.54), vec3(0.06, 0.12, 0.20),
    vec4(0.72, 0.78, 0.66, 0.56), vec4(0.76, 0.46, 0.30, 0.25),
    vec4(0.00, 0.32, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_rain = CloudProfile(
    vec4(0.88, 0.99, 0.92, 0.14), vec4(1.48, 1.18, 0.18, 0.68),
    vec3(0.00, 0.00, 0.52), vec3(0.00, 0.00, 0.00),
    vec4(0.76, 0.82, 0.88, 0.82), vec4(0.94, 0.86, 0.18, 0.14),
    vec4(0.00, 0.14, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_rain_shafts = CloudProfile(
    vec4(0.74, 0.96, 0.78, 0.36), vec4(1.36, 1.14, 0.45, 0.76),
    vec3(0.26, 0.15, 0.48), vec3(0.04, 0.06, 0.10),
    vec4(0.74, 0.84, 0.82, 0.76), vec4(0.88, 0.68, 0.22, 0.28),
    vec4(0.00, 0.68, 0.00, 0.00), vec4(0.00, 0.20, 0.00, 0.00),
    vec2(0.00, 0.20)
);
const CloudProfile profile_thunder = CloudProfile(
    vec4(0.80, 1.00, 0.64, 0.44), vec4(1.12, 1.34, 0.72, 0.95),
    vec3(1.00, 1.00, 0.42), vec3(0.00, 0.00, 0.00),
    vec4(0.56, 0.82, 0.84, 0.76), vec4(0.84, 0.28, 0.22, 0.85),
    vec4(0.00, 0.24, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.45)
);
const CloudProfile profile_squall_arcus = CloudProfile(
    vec4(0.78, 1.00, 0.66, 0.46), vec4(1.10, 1.14, 0.78, 0.92),
    vec3(0.96, 1.00, 0.40), vec3(0.00, 0.00, 0.00),
    vec4(0.62, 0.84, 0.86, 0.74), vec4(0.88, 0.32, 0.48, 1.00),
    vec4(0.00, 0.35, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.85)
);
const CloudProfile profile_supercell = CloudProfile(
    vec4(0.68, 0.96, 0.52, 0.64), vec4(1.16, 1.18, 0.88, 0.96),
    vec3(1.00, 1.00, 0.44), vec3(0.00, 0.00, 0.00),
    vec4(0.66, 0.90, 0.82, 0.66), vec4(0.86, 0.18, 0.28, 1.00),
    vec4(0.32, 0.55, 0.00, 0.95), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 1.00)
);
const CloudProfile profile_mammatus = CloudProfile(
    vec4(0.56, 0.86, 0.52, 0.46), vec4(0.96, 1.04, 0.64, 0.88),
    vec3(0.82, 1.00, 0.44), vec3(0.10, 0.06, 0.30),
    vec4(0.62, 0.80, 0.84, 0.64), vec4(0.84, 0.44, 0.24, 0.55),
    vec4(0.95, 0.25, 0.00, 0.00), vec4(0.00, 0.15, 0.00, 0.00),
    vec2(0.00, 0.95)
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
    vec3(0.00, 0.00, 0.56), vec3(0.00, 0.00, 0.00),
    vec4(0.86, 0.72, 0.86, 0.84), vec4(0.90, 0.86, 0.28, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_arid = CloudProfile(
    vec4(0.36, 0.62, 0.26, 0.52), vec4(0.78, 0.88, 0.58, 1.05),
    vec3(0.00, 0.00, 0.56), vec3(0.10, 0.22, 0.20),
    vec4(0.74, 0.60, 0.52, 0.44), vec4(0.62, 0.52, 0.28, 0.00),
    vec4(0.00, 0.45, 0.00, 0.00), vec4(0.00, 0.00, 0.00, 0.00),
    vec2(0.00, 0.00)
);
const CloudProfile profile_clearing = CloudProfile(
    vec4(0.37, 0.63, 0.22, 0.68), vec4(0.83, 0.95, 0.64, 0.96),
    vec3(0.00, 0.00, 0.56), vec3(0.08, 0.32, 0.70),
    vec4(0.82, 0.72, 0.60, 0.48), vec4(0.68, 0.46, 0.36, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00), vec4(0.18, 0.00, 0.12, 0.00),
    vec2(0.00, 0.00)
);

// LCL excursions in atmospheric metres, bounded inside the shared shell.
const vec2 cloud_base_wave = vec2(108.0, 54.0);

// Lower deck during local rain. Keep steady rain base broad and smooth while
// preserving dramatic gust shelf and scud accents for active thunderstorms.
const float rain_scud_strength = 0.22;
const float thunder_scud_strength = 0.42;
const float thunder_shelf_strength = 0.74;
const float thunder_inflow_thinning = 0.46;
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
