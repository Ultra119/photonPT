#if !defined INCLUDE_WEATHER_PROFILES
#define INCLUDE_WEATHER_PROFILES

// Canonical Guerrilla HZD / Nubis 2017 / Nubis Evolved presets + expanded
// meteorological cloud catalog (high/mid decks, fair-weather humilis & fractus,
// pre-front castellanus, asperitas wave undersides, isolated & multi-cell Cb,
// broken convective showers, rotating supercell, and sunset mammatus pouches)
// on top of the preserved b22b8fe Nubis^3 surface & UCLA-LES physical transport.
//
// Existing Day 10..20 profiles are preserved untouched for benchmark parity;
// new catalog presets occupy anchors Day 21..35 (under CLOUDS_DEBUG_DAY_ANCHORS)
// and integrate smoothly into the 4-phase diurnal weather cycle and 24 km zones.
//
// Field layout:
//   low          : x=approx_cov_min, y=approx_cov_max, z=stratus [0..1], w=tower_strength [0..1]
//   body         : x=base_depth_m (unified 3500 m HZD shell), y=extinction_scale, z=detail_type, w=erosion_str
//   towers       : x=storm_extra_height_m, y=anvil [0..1], z=bank_elong [0..1] (wind-aligned coalescence)
//   high         : x=cirrus_coverage, y=cirrocumulus_coverage, z=noctilucent_vis
//   mid          : x=altocumulus, y=altostratus
//   hzd_ndf      : x=footprint [0..1], y=coverage_bias [-0.6..+0.6], z=type_bias [-1..+1], w=scattered_mode [0..1]
//   hzd_shape    : x=max_height [0..1], y=height_variation [0..0.4], z=height_from_cov [0..1], w=table_type_cu [0..1]
//   cirrus_veil  : cirrostratus veil + 22-deg halo amount [0..1]
//   bank_scale   : horizontal macro footprint/gate scale multiplier [1.0..2.2]
//   custom       : x=streets_a3 [0..1], y=undulatus_b2 [0..1]
//   spatial_mix  : mesoscale ~24 km spatial weather cell strength [0..1]
//   high_style   : x=cirrus_uncinus [0..1] (0 = wind-driven default), y=rain_open [0..1] (sunlit shower breaks)
//   morph        : x=asperitas [0..1], y=cb_massive [0..1], z=reserved (TODO: supercell), w=reserved
//   fractus_boost: extra fair-weather / shower ragged fractus strength [0..1]
struct CloudProfile {
    vec4 low;
    vec4 body;
    vec3 towers;
    vec3 high;
    vec2 mid;
    vec4 hzd_ndf;
    vec4 hzd_shape;
    float cirrus_veil;
    float bank_scale;
    vec2 custom;
    float spatial_mix;
    vec2 high_style;
    vec4 morph;
    float fractus_boost;
};

// =============================================================================
// Core Day 10..20 anchors (preserved untouched)
// =============================================================================

// Day 10 anchor: Stock default cumulus — sparser, gathered, wind-aligned cloud banks
// Connected Perlin footprint elongated along wind into cohesive banks with clean blue sky lanes.
const CloudProfile profile_cumulus = CloudProfile(
    vec4(0.28, 0.52, 0.00, 0.56),
    vec4(3500.0, 3.20, 0.82, 0.72),
    vec3(   0.0, 0.00, 0.60),
    vec3(0.40, 0.12, 0.85),
    vec2(0.10, 0.00),
    vec4(0.00,  0.03,  0.00, 0.00),
    vec4(0.88,  0.18,  0.42, 0.50),
    0.05,
    1.65,
    vec2(0.00, 0.00),
    1.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 11 anchor: Completely clear sky — 0% lower volumetric clouds + subtle trace cirrus (~5%)
const CloudProfile profile_clear = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00),
    vec4(3500.0, 0.96, 0.74, 0.76),
    vec3(   0.0, 0.00, 0.00),
    vec3(0.09, 0.00, 1.00),
    vec2(0.00, 0.00),
    vec4(0.00, -0.60,  0.00, 0.00),
    vec4(0.45,  0.10,  0.42, 0.42),
    0.00,
    1.55,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 12 anchor: Scattered wind-stretched fractus-on-steroids — thin semi-flat, elongated
// ragged bands & trailing shreds transitioning from sweeping clusters into open blue sky.
const CloudProfile profile_scattered = CloudProfile(
    vec4(0.30, 0.62, 0.30, 0.22),
    vec4(3500.0, 2.55, 0.24, 0.86),
    vec3(   0.0, 0.00, 0.78),
    vec3(0.24, 0.08, 0.80),
    vec2(0.08, 0.00),
    vec4(0.42,  0.04, -0.55, 1.00),
    vec4(0.28,  0.06,  0.46, 0.34),
    0.04,
    1.45,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.18, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.90
);

// Day 13 anchor: Towering convection — broad, monumental convective banks & massifs
// Wide 3.5 km footprint scale (bank_scale 1.95) with strong peak-vs-field height contrast and rich density.
const CloudProfile profile_towering = CloudProfile(
    vec4(0.32, 0.58, 0.00, 0.84),
    vec4(3500.0, 3.00, 0.86, 0.70),
    vec3(   0.0, 0.00, 0.48),
    vec3(0.28, 0.12, 0.78),
    vec2(0.08, 0.00),
    vec4(0.00, -0.02,  0.16, 0.00),
    vec4(1.00,  0.18,  0.46, 0.72),
    0.00,
    1.95,
    vec2(0.00, 0.00),
    1.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 14 anchor: Stratocumulus — massive 70+ km continuous rolling overcast deck
// Broad wind-aligned pillow rolls, deep shaded bellies, bright sunlit creases & rare narrow rifts.
const CloudProfile profile_stratocumulus = CloudProfile(
    vec4(0.80, 0.96, 0.72, 0.24),
    vec4(3500.0, 3.10, 0.54, 0.64),
    vec3(   0.0, 0.00, 0.65),
    vec3(0.20, 0.08, 0.15),
    vec2(0.10, 0.18),
    vec4(0.00,  0.44, -0.42, 0.00),
    vec4(0.54,  0.08,  0.36, 0.42),
    0.22,
    1.75,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Dry-day semi-overcast bridge: thin soft broken stratus/stratocumulus veil with gentle sky breaks
// (preserves the light, airy broken-overcast sky between cumulus and heavy rain overcast).
const CloudProfile profile_broken_overcast = CloudProfile(
    vec4(0.76, 0.94, 0.82, 0.16),
    vec4(3500.0, 2.60, 0.42, 0.66),
    vec3(   0.0, 0.00, 0.35),
    vec3(0.55, 0.00, 0.00),
    vec2(0.06, 0.16),
    vec4(0.00,  0.42, -0.72, 0.00),
    vec4(0.38,  0.08,  0.40, 0.40),
    0.50,
    1.55,
    vec2(0.00, 0.00),
    0.45,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 15 anchor: Solid thick nimbostratus rain / heavy overcast deck (zero blue-sky gaps under rain)
const CloudProfile profile_overcast = CloudProfile(
    vec4(0.92, 1.00, 0.92, 0.25),
    vec4(3500.0, 2.80, 0.42, 0.58),
    vec3(   0.0, 0.00, 0.35),
    vec3(0.45, 0.00, 0.00),
    vec2(0.00, 0.22),
    vec4(0.00,  0.58, -0.35, 0.00),
    vec4(0.70,  0.10,  0.35, 0.44),
    0.65,
    1.55,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 16 anchor: Storm / Cumulonimbus + downwind anvil (preserves UCLA-LES physics)
const CloudProfile profile_storm = CloudProfile(
    vec4(0.68, 0.98, 0.50, 0.95),
    vec4(3500.0, 1.35, 0.84, 0.70),
    vec3(2000.0, 1.00, 0.35),
    vec3(0.00, 0.00, 0.00),
    vec2(0.00, 0.00),
    vec4(0.00,  0.22,  0.25, 0.00),
    vec4(1.00,  0.16,  0.40, 0.75),
    0.00,
    1.50,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 17 anchor: A3 Cloud Streets — broad parallel wind-aligned cumulus rows with wide blue lanes
const CloudProfile profile_streets = CloudProfile(
    vec4(0.24, 0.46, 0.00, 0.48),
    vec4(3500.0, 2.95, 0.84, 0.72),
    vec3(   0.0, 0.00, 0.78),
    vec3(0.24, 0.10, 0.88),
    vec2(0.08, 0.00),
    vec4(0.00,  0.00,  0.05, 0.00),
    vec4(0.62,  0.12,  0.45, 0.50),
    0.00,
    1.50,
    vec2(1.00, 0.00),
    1.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 18 anchor: B2/B3 Stratocumulus undulatus — transverse gravity-wave rolls with sunlit gaps
const CloudProfile profile_undulatus = CloudProfile(
    vec4(0.46, 0.74, 0.58, 0.24),
    vec4(3500.0, 4.00, 0.58, 0.72),
    vec3(   0.0, 0.00, 0.35),
    vec3(0.28, 0.18, 0.50),
    vec2(0.24, 0.08),
    vec4(0.00,  0.10, -0.42, 0.00),
    vec4(0.46,  0.09,  0.40, 0.40),
    0.12,
    1.45,
    vec2(0.00, 1.00),
    1.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 19 anchor: Upper layers only — 0% lower cumulus, expressive cirrus + cirrocumulus + altocumulus
const CloudProfile profile_upper_only = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00),
    vec4(3500.0, 0.96, 0.74, 0.76),
    vec3(   0.0, 0.00, 0.00),
    vec3(0.44, 0.34, 0.90),
    vec2(0.48, 0.06),
    vec4(0.00, -0.60,  0.00, 0.00),
    vec4(0.45,  0.10,  0.42, 0.42),
    0.08,
    1.55,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 20 anchor: Multi-zone mesoscale sky showcase (~24 km cells with clear windows & mixed regimes)
const CloudProfile profile_multizone = CloudProfile(
    vec4(0.28, 0.54, 0.10, 0.58),
    vec4(3500.0, 3.20, 0.82, 0.72),
    vec3(   0.0, 0.00, 0.55),
    vec3(0.32, 0.16, 0.85),
    vec2(0.18, 0.04),
    vec4(0.00,  0.02,  0.00, 0.00),
    vec4(0.84,  0.16,  0.42, 0.52),
    0.05,
    1.60,
    vec2(0.00, 0.00),
    1.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// =============================================================================
// Expanded meteorological cloud catalog (Day 21..30 anchors)
// =============================================================================

// --- High & mid ice/water decks ---

// Day 21 anchor: Cirrostratus — silky high-altitude ice veil with soft 22-deg solar halo
const CloudProfile profile_cirrostratus = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00),
    vec4(3500.0, 0.96, 0.68, 0.72),
    vec3(   0.0, 0.00, 0.00),
    vec3(0.50, 0.10, 0.75),
    vec2(0.08, 0.16),
    vec4(0.00, -0.60,  0.00, 0.00),
    vec4(0.42,  0.08,  0.40, 0.40),
    0.94,
    1.55,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.35, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 22 anchor: B4 Altocumulus ("mackerel sky") — crisp mid-tropospheric (~5 km) pufflets
const CloudProfile profile_altocumulus = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00),
    vec4(3500.0, 0.96, 0.72, 0.74),
    vec3(   0.0, 0.00, 0.00),
    vec3(0.10, 0.00, 0.85),
    vec2(0.92, 0.00),
    vec4(0.00, -0.60,  0.00, 0.00),
    vec4(0.42,  0.08,  0.42, 0.42),
    0.00,
    1.55,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.18, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 23 anchor: Altostratus — delicate fibrous translucent mid-level veil with altocumulus ripples & sky breaks
const CloudProfile profile_altostratus = CloudProfile(
    vec4(0.00, 0.00, 0.00, 0.00),
    vec4(3500.0, 0.96, 0.40, 0.66),
    vec3(   0.0, 0.00, 0.00),
    vec3(0.28, 0.06, 0.45),
    vec2(0.30, 0.48),
    vec4(0.00, -0.60, -0.60, 0.00),
    vec4(0.34,  0.08,  0.38, 0.40),
    0.20,
    1.55,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.22, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// --- Wind-shredded fractus, low stratus & wave undersides ---

// Day 24 anchor: Fractocumulus — thin wind-shredded fair-weather rags & trailing wisps
const CloudProfile profile_fractocumulus = CloudProfile(
    vec4(0.16, 0.42, 0.00, 0.28),
    vec4(3500.0, 1.60, 0.16, 0.96),
    vec3(   0.0, 0.00, 0.56),
    vec3(0.20, 0.12, 0.92),
    vec2(0.08, 0.00),
    vec4(0.92,  0.00, -0.22, 0.75),
    vec4(0.42,  0.14,  0.58, 0.40),
    0.00,
    1.05,
    vec2(0.00, 0.00),
    0.90,
    vec2(0.24, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    1.00
);

// Day 25 anchor: C3 Stratus — smooth uniform low stratus blanket / sea-of-clouds deck (zero blue holes)
const CloudProfile profile_stratus = CloudProfile(
    vec4(0.94, 1.00, 0.98, 0.08),
    vec4(3500.0, 2.90, 0.18, 0.48),
    vec3(   0.0, 0.00, 0.35),
    vec3(0.04, 0.00, 0.10),
    vec2(0.00, 0.18),
    vec4(0.00,  0.60, -0.38, 0.00),
    vec4(0.56,  0.05,  0.26, 0.42),
    0.25,
    1.65,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 26 anchor: Undulatus asperitas — rolling sunset-lit storm waves across undulating ceiling
const CloudProfile profile_asperitas = CloudProfile(
    vec4(0.92, 1.00, 0.86, 0.22),
    vec4(3500.0, 2.80, 0.24, 0.52),
    vec3(   0.0, 0.00, 0.55),
    vec3(0.04, 0.00, 0.10),
    vec2(0.00, 0.16),
    vec4(0.00,  0.60, -0.26, 0.00),
    vec4(0.76,  0.06,  0.24, 0.44),
    0.15,
    1.65,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 0.00),
    vec4(1.00, 0.00, 0.00, 0.00),
    0.00
);

// --- Dry convective Cb towers, colossal vapor massif, showers & supercell ---

// Day 27 anchor: D1/C4 Isolated Cumulonimbus incus — lone colossal anvil over 52 km cumulus zones
const CloudProfile profile_isolated_cb = CloudProfile(
    vec4(0.24, 0.48, 0.00, 0.54),
    vec4(3500.0, 3.10, 0.88, 0.72),
    vec3(2200.0, 0.86, 0.45),
    vec3(0.22, 0.06, 0.75),
    vec2(0.06, 0.00),
    vec4(0.00, -0.02,  0.08, 0.00),
    vec4(0.62,  0.14,  0.46, 0.52),
    0.00,
    1.50,
    vec2(0.00, 0.00),
    0.85,
    vec2(0.35, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Day 28 anchor: D2 Massive Cumulonimbus — single widened colossal cloud massif with soft vapor
// fringes rising over 52 km cumulus zones in dry weather (or dark storm floor during thunder)
const CloudProfile profile_cumulonimbus = CloudProfile(
    vec4(0.20, 0.44, 0.00, 0.50),
    vec4(3500.0, 3.20, 0.84, 0.72),
    vec3(2300.0, 0.96, 0.42),
    vec3(0.14, 0.00, 0.60),
    vec2(0.04, 0.00),
    vec4(0.00, -0.06,  0.05, 0.00),
    vec4(0.54,  0.12,  0.46, 0.50),
    0.00,
    1.45,
    vec2(0.00, 0.00),
    0.85,
    vec2(0.15, 0.00),
    vec4(0.00, 1.00, 0.00, 0.00),
    0.00
);

// Day 29 anchor: E4 Convective showers — broken heavy rain clouds with sunlit gaps & rays
const CloudProfile profile_showers = CloudProfile(
    vec4(0.50, 0.82, 0.34, 0.68),
    vec4(3500.0, 2.40, 0.78, 0.76),
    vec3(   0.0, 0.00, 0.45),
    vec3(0.10, 0.08, 0.20),
    vec2(0.10, 0.08),
    vec4(0.30,  0.14, -0.05, 0.00),
    vec4(0.76,  0.16,  0.44, 0.58),
    0.06,
    1.50,
    vec2(0.00, 0.00),
    0.45,
    vec2(0.00, 1.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.65
);

// TODO: Supercell archetype removed for now — placeholder stub mirroring severe Cb storm.
const CloudProfile profile_supercell = CloudProfile(
    vec4(0.18, 0.44, 0.24, 0.98),
    vec4(3500.0, 1.80, 0.82, 0.64),
    vec3(2400.0, 1.00, 0.30),
    vec3(0.06, 0.00, 0.00),
    vec2(0.00, 0.14),
    vec4(0.00, -0.24,  0.15, 0.00),
    vec4(0.58,  0.10,  0.44, 0.56),
    0.00,
    1.50,
    vec2(0.00, 0.00),
    0.00,
    vec2(0.00, 1.00),
    vec4(0.00, 0.00, 0.00, 0.00), // TODO: restore morph.z when supercell is redesigned
    0.00
);

// =============================================================================
// Regional climate anchors (BIOME_WEATHER_VARIATION)
// =============================================================================

const float cloud_region_frequency = 0.000012;
const vec2 region_dry_range = vec2(0.26, 0.44);
const vec2 region_cold_range = vec2(0.17, 0.36);
const float region_coverage_limit = 0.14;

const CloudProfile profile_arid = CloudProfile(
    vec4(0.12, 0.30, 0.05, 0.30),
    vec4(3500.0, 2.20, 0.64, 0.82),
    vec3(   0.0, 0.00, 0.40),
    vec3(0.12, 0.10, 0.40),
    vec2(0.00, 0.00),
    vec4(0.45, -0.20, -0.10, 0.00),
    vec4(0.50,  0.12,  0.40, 0.40),
    0.00,
    1.45,
    vec2(0.00, 0.00),
    0.85,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

const CloudProfile profile_snow = CloudProfile(
    vec4(0.76, 0.96, 0.88, 0.15),
    vec4(3500.0, 2.40, 0.38, 0.68),
    vec3(   0.0, 0.00, 0.30),
    vec3(0.30, 0.00, 0.00),
    vec2(0.00, 0.15),
    vec4(0.00,  0.38, -0.68, 0.00),
    vec4(0.38,  0.08,  0.40, 0.40),
    0.35,
    1.40,
    vec2(0.00, 0.00),
    0.25,
    vec2(0.00, 0.00),
    vec4(0.00, 0.00, 0.00, 0.00),
    0.00
);

// Smooth automatic weather thresholds
const vec2 fair_cloud_range = vec2(0.20, 0.42);
const vec2 stratocu_range = vec2(0.56, 0.80);
const vec2 overcast_range = vec2(0.76, 0.96);
const vec2 front_range = vec2(0.66, 0.90);
const vec2 thunder_range = vec2(0.12, 0.90);
const float front_frequency_shift = 0.22;

#endif // INCLUDE_WEATHER_PROFILES
