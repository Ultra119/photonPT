/*
--------------------------------------------------------------------------------

  Photon Shader — Physical PostFX

  program/post/c4_camera_solve.csh (composite4_b):
  Single-workgroup reduction of the compute luminance histogram into continuous
  trimmed log-mean luminance, EV-space temporal adaptation, physical exposure
  triangle solver (Program Auto / Aperture Priority Av / Manual M), and smooth
  center-zone Auto-Focus distance. Self-clears raw histogram bins for next frame.

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

uniform mat4 gbufferModelView;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferProjection;
uniform mat4 gbufferPreviousProjection;
uniform float aspectRatio;
uniform float frameTime;
uniform float screenBrightness;

#define CAMERA_STATE_RW
#include "/include/post_processing/camera_state.glsl"

shared uint s_counts[128];

float get_exposure_from_ev_100(float ev100) { return exp2(-ev100); }

void main() {
    uint lid = gl_LocalInvocationIndex;

    // Snapshot and immediately zero raw bins so next frame starts clean
    uint raw_count = camera_state.hist_bins[lid];
    s_counts[lid] = (lid < uint(HISTOGRAM_BINS)) ? raw_count : 0u;
    camera_state.hist_bins[lid] = 0u;

    barrier();

    if (lid > 0u) {
        return;
    }

    uint total_weight = camera_state.hist_weight_sum;
    uint af_depth_sum_mm = camera_state.af_depth_sum_mm;
    uint af_weight_sum = camera_state.af_weight_sum;
    camera_state.hist_weight_sum = 0u;
    camera_state.af_depth_sum_mm = 0u;
    camera_state.af_weight_sum = 0u;

    bool initialized = (camera_state.init_magic == CAMERA_STATE_MAGIC);
    camera_state.init_magic = CAMERA_STATE_MAGIC;

    // Sensor & lens style presets (resolved realtime via CAMERA_LENS_PRESET):
    //   0 = Custom (all manual sliders)
    //   1 = Clean Modern          (40mm, 9 round blades, ~0 breathing, clean multi-coat)
    //   2 = Warm 1970s Film       (50mm, creamy under-corrected bokeh, amber single-coat, halation)
    //   3 = Anamorphic Widescreen (50mm, 2.0x oval bokeh, cobalt horizontal streaks, mumps)
    //   4 = Swirly Vintage        (58mm, circular corner swirl, heavy cat's-eye & coma, +pincushion)
    //   5 = Soap-Bubble Bokeh     (85mm, extreme over-corrected hollow soap-bubble rings)
    //   6 = Uncoated Neon / Street(35mm, 6-blade hex, 0nm uncoated Fresnel flares, dirty glass, 10ms CMOS)
    //   7 = Dreamy Lo-Fi          (28mm, 5-blade pentagon, heavy barrel, prism CA, melting glow, 14ms)
    //   8 = Smartphone            (15mm deep focus, fixed round opening, pocket-smudge haze, teal glass dots, 0 halation, 12ms CMOS)
    int lens_preset = (POSTFX_MODE == POSTFX_MODE_MOVIE)
        ? int(CAMERA_LENS_PRESET)
        : 0;

    vec2 native_sensor_mm = camera_native_sensor_mm();
    vec2 crop_sensor_mm = camera_crop_sensor_mm(aspectRatio);
    float sensor_h_mm = crop_sensor_mm.y;
    float sensor_crop_w_mm = crop_sensor_mm.x;
    float sensor_diag_mm = (int(CAMERA_SENSOR_FIT) == 1)
        ? length(crop_sensor_mm)
        : length(native_sensor_mm);
    float focal_mm = camera_focal_length_mm(gbufferProjection[1][1], sensor_h_mm);
    // Physical sensor-format focal multiplier (1.0 on FF35, ~1.61 on MF645, ~2.03 on IMAX65)
    // and telephoto zoom boost (e.g. Spyglass / FOV < 70 deg) for preset prime lenses
    float preset_focal_scale = (length(native_sensor_mm) * rcp(43.266615))
        * max(gbufferProjection[1][1] * rcp(1.428148), 1.0);
    bool auto_focal = (float(CAMERA_FOCAL_OVERRIDE) <= 0.5);
    float anamorphic = (POSTFX_MODE == POSTFX_MODE_MOVIE) ? float(CAMERA_ANAMORPHIC) : 1.0;
    float blades = float(CAMERA_APERTURE_BLADES);
    float blade_curv = float(CAMERA_APERTURE_CURVATURE);

    float eff_glare_diff = float(CAMERA_GLARE_DIFFRACTION);
    float eff_lens_ghosts = float(CAMERA_LENS_GHOSTS);
    float eff_ghost_ca = 1.25;
    float eff_ghost_blur = 0.50;
    float eff_lens_dirt = float(CAMERA_LENS_DIRT);
    float eff_halation = float(CAMERA_HALATION);
    float eff_film_grain = float(CAMERA_FILM_GRAIN);
    float eff_digital_degrade = float(CAMERA_DIGITAL_DEGRADATION);
    float eff_distortion = float(CAMERA_DISTORTION);
    float eff_lateral_ca = float(CAMERA_LATERAL_CA);
    float eff_catseye = float(CAMERA_BOKEH_CATSEYE);
    float eff_loca = float(CAMERA_LOCA);
    float eff_coating_warmth = 0.0;

    // Extended physical lens optics defaults (Custom preset 0)
    float eff_sa_profile = float(CAMERA_BOKEH_SA);
    float eff_swirly_bokeh = float(CAMERA_BOKEH_SWIRL);
    float eff_field_curvature = float(CAMERA_FIELD_CURVATURE);
    float eff_mtf_softness = float(CAMERA_MTF_SOFTNESS);
    float eff_coma = float(CAMERA_COMA);
    float eff_focus_breathing = float(CAMERA_FOCUS_BREATHING);
    float eff_rolling_shutter = float(CAMERA_ROLLING_SHUTTER);
    float eff_anamorphic_mumps = clamp01((anamorphic - 1.0) * 0.85);
    float eff_pupil_dust = float(CAMERA_PUPIL_DEFECTS);
    float eff_pupil_phase = float(CAMERA_PUPIL_DEFECTS) * 0.65;
    float eff_offscreen_glare = float(CAMERA_OFFSCREEN_GLARE);
    float eff_coating_nm = 110.0; // Modern MgF2 quarter-wave (~550nm anti-reflective)
    uint  eff_lens_design = uint(clamp(int(CAMERA_LENS_DESIGN), 0, 2));

    // Per-preset physical sensor & lens limits (Auto-ISO ceiling/floor + Program Auto aperture range)
    float preset_iso_min = 100.0;
    float preset_iso_max = 12800.0;
    float preset_ap_min = 1.4;
    float preset_ap_max = 5.6;

    if (lens_preset == 1) {
        // 1. Clean Modern (40mm crisp rectilinear cinema prime, 9 rounded blades,
        //    near-zero breathing & distortion, clean neutral multi-coating)
        blades = 9.0;
        blade_curv = 0.55;
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(40.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 0.85;
        eff_lens_ghosts = 0.40;
        eff_ghost_ca = 1.10;
        eff_ghost_blur = 0.65;
        eff_lens_dirt = 0.15;
        eff_halation = 0.18;
        eff_film_grain = 0.22;
        eff_digital_degrade = 0.18;
        eff_distortion = 0.00;
        eff_lateral_ca = 0.10;
        eff_catseye = 0.18;
        eff_loca = 0.12;
        eff_coating_warmth = 0.0;
        eff_sa_profile = -0.10;
        eff_swirly_bokeh = 0.00;
        eff_field_curvature = 0.02;
        eff_mtf_softness = 0.04;
        eff_coma = 0.04;
        eff_focus_breathing = 0.02; // Dual-floating-style minimal breathing
        eff_rolling_shutter = 0.0;  // Global shutter
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.20;
        eff_pupil_phase = 0.15;
        eff_offscreen_glare = 0.50;
        eff_coating_nm = 99.0; // Neutral emerald-magenta multi-coat
        eff_lens_design = 0u;
        preset_iso_max = 6400.0;
        preset_ap_min = 1.4;
        preset_ap_max = 5.6;
    } else if (lens_preset == 2) {
        // 2. Warm 1970s Film (50mm creamy portrait glow, 9 curved blades, rich red-orange
        //    35mm emulsion halation, warm amber single-coating, mechanical film shutter)
        blades = 9.0;
        blade_curv = 0.35;
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(50.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 1.35;
        eff_lens_ghosts = 1.45;
        eff_ghost_ca = 1.90;
        eff_ghost_blur = 0.45;
        eff_lens_dirt = 0.75;
        eff_halation = 1.05;
        eff_film_grain = 0.72;
        eff_digital_degrade = 0.00; // Pure 35mm analog film stock (no digital CMOS blotches)
        eff_distortion = -0.02; // Subtle organic barrel (< 1%)
        eff_lateral_ca = 0.65;
        eff_catseye = 0.60;
        eff_loca = 0.60;
        eff_coating_warmth = 0.85;
        eff_sa_profile = -0.58; // Creamy under-corrected portrait core
        eff_swirly_bokeh = 0.22;
        eff_field_curvature = 0.42;
        eff_mtf_softness = 0.48;
        eff_coma = 0.35;
        eff_focus_breathing = 0.55;
        eff_rolling_shutter = 0.0; // 35mm film rotary shutter (no CMOS jello)
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.85;
        eff_pupil_phase = 0.75;
        eff_offscreen_glare = 1.35;
        eff_coating_nm = 82.0; // Warm amber single-layer MgF2
        eff_lens_design = 1u;
        preset_iso_max = 1600.0; // Classic 35mm film stock ceiling (500T pushed to 1600)
        preset_ap_min = 2.0;
        preset_ap_max = 8.0;
    } else if (lens_preset == 3) {
        // 3. Anamorphic Widescreen (50mm true 2.0x squeeze: tall oval bokeh, signature
        //    cobalt-blue horizontal streaks, close-up mumps, gentle barrel wrap)
        blades = 8.0;
        blade_curv = 0.25;
        anamorphic = 2.0;
        if (auto_focal) {
            focal_mm = clamp(50.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 1.50;
        eff_lens_ghosts = 1.55;
        eff_ghost_ca = 1.75;
        eff_ghost_blur = 0.45;
        eff_lens_dirt = 0.55;
        eff_halation = 0.55;
        eff_film_grain = 0.42;
        eff_digital_degrade = 0.12;
        eff_distortion = -0.045;
        eff_lateral_ca = 0.55;
        eff_catseye = 0.75;
        eff_loca = 0.45;
        eff_coating_warmth = -0.85;
        eff_sa_profile = -0.20;
        eff_swirly_bokeh = 0.18;
        eff_field_curvature = 0.32;
        eff_mtf_softness = 0.42;
        eff_coma = 0.32;
        eff_focus_breathing = 0.60;
        eff_rolling_shutter = 0.0;
        eff_anamorphic_mumps = 0.90;
        eff_pupil_dust = 0.60;
        eff_pupil_phase = 0.65;
        eff_offscreen_glare = 1.30;
        eff_coating_nm = 118.0; // Cobalt-cyan anamorphic coating
        eff_lens_design = 2u;   // Front cylinder + core
        preset_iso_max = 3200.0;
        preset_ap_min = 2.0;
        preset_ap_max = 5.6;
    } else if (lens_preset == 4) {
        // 4. Swirly Vintage (58mm dramatic circular corner swirl, heavy cat's-eye &
        //    corner coma, curved focal plane, slight pincushion, outlined bokeh rim)
        blades = 8.0;
        blade_curv = 0.35;
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(58.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 1.35;
        eff_lens_ghosts = 1.50;
        eff_ghost_ca = 1.80;
        eff_ghost_blur = 0.35;
        eff_lens_dirt = 0.65;
        eff_halation = 0.60;
        eff_film_grain = 0.50;
        eff_digital_degrade = 0.00;
        eff_distortion = 0.02; // Authentic mild pincushion (+1.5%)
        eff_lateral_ca = 0.65;
        eff_catseye = 0.95;
        eff_loca = 0.80;
        eff_coating_warmth = 0.55;
        eff_sa_profile = 0.32;  // Authentic outlined bokeh edge (distinct from Soap-Bubble!)
        eff_swirly_bokeh = 0.95;
        eff_field_curvature = 0.82;
        eff_mtf_softness = 0.68;
        eff_coma = 0.82;
        eff_focus_breathing = 0.75;
        eff_rolling_shutter = 0.0;
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.80;
        eff_pupil_phase = 0.95;
        eff_offscreen_glare = 1.40;
        eff_coating_nm = 86.0;
        eff_lens_design = 0u;
        preset_iso_max = 3200.0;
        preset_ap_min = 2.0;
        preset_ap_max = 5.6;
    } else if (lens_preset == 5) {
        // 5. Soap-Bubble Bokeh (85mm portrait telephoto with extreme over-corrected SA:
        //    unmistakable glowing hollow soap-bubble rings on every defocused highlight)
        blades = 7.0;
        blade_curv = 0.55;
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(85.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 1.25;
        eff_lens_ghosts = 1.65;
        eff_ghost_ca = 2.00;
        eff_ghost_blur = 0.28;
        eff_lens_dirt = 0.50;
        eff_halation = 0.55;
        eff_film_grain = 0.38;
        eff_digital_degrade = 0.12;
        eff_distortion = 0.01;
        eff_lateral_ca = 0.55;
        eff_catseye = 0.55;
        eff_loca = 0.70;
        eff_coating_warmth = 0.30;
        eff_sa_profile = 0.95; // Extreme hollow soap-bubble outer ring!
        eff_swirly_bokeh = 0.25;
        eff_field_curvature = 0.55;
        eff_mtf_softness = 0.62;
        eff_coma = 0.55;
        eff_focus_breathing = 0.80;
        eff_rolling_shutter = 0.0;
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.75;
        eff_pupil_phase = 1.15;
        eff_offscreen_glare = 1.25;
        eff_coating_nm = 90.0;
        eff_lens_design = 1u;
        preset_iso_max = 3200.0;
        preset_ap_min = 2.8;
        preset_ap_max = 5.6;
    } else if (lens_preset == 6) {
        // 6. Uncoated Neon / Street (35mm gritty handheld night glass: 6 straight hex
        //    blades, true 0nm uncoated Fresnel reflections, dirty scratched ciliary glare,
        //    vivid prism fringing & 10ms handheld digital CMOS rolling shutter)
        blades = 6.0;
        blade_curv = 0.00; // Crisp hexagonal bokeh & 6-ray starbursts
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(35.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 1.85;
        eff_lens_ghosts = 1.95;
        eff_ghost_ca = 2.35;
        eff_ghost_blur = 0.16;
        eff_lens_dirt = 1.55;
        eff_halation = 0.90;
        eff_film_grain = 0.68;
        eff_digital_degrade = 0.80; // Handheld night digital video camera degradation
        eff_distortion = -0.05;
        eff_lateral_ca = 1.15;
        eff_catseye = 0.55;
        eff_loca = 0.60;
        eff_coating_warmth = 0.15;
        eff_sa_profile = 0.25;
        eff_swirly_bokeh = 0.20;
        eff_field_curvature = 0.35;
        eff_mtf_softness = 0.65;
        eff_coma = 0.72;
        eff_focus_breathing = 0.65;
        eff_rolling_shutter = 10.0; // Handheld digital CMOS readout
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 1.85;      // Heavy micro-dust & scratches -> vivid ciliary corona
        eff_pupil_phase = 1.30;
        eff_offscreen_glare = 1.80;
        eff_coating_nm = 0.0;       // True uncoated glass (~4% Fresnel per bounce!)
        eff_lens_design = 0u;
        preset_iso_max = 12800.0;   // Low-light night street digital sensor
        preset_ap_min = 1.4;
        preset_ap_max = 5.6;
    } else if (lens_preset == 7) {
        // 7. Dreamy Lo-Fi (28mm extreme stylized toy/lo-fi glass: 5-blade pentagon bokeh,
        //    heavy barrel curvature, strong rainbow edge CA, ultra-creamy melting glow,
        //    heavy halation & grain, pronounced 14ms lo-fi shutter skew)
        blades = 5.0;
        blade_curv = 0.00; // Bold pentagon bokeh & 10-point starbursts
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(28.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 1.60;
        eff_lens_ghosts = 1.75;
        eff_ghost_ca = 2.40;
        eff_ghost_blur = 0.22;
        eff_lens_dirt = 1.25;
        eff_halation = 1.45;
        eff_film_grain = 1.15;
        eff_digital_degrade = 1.20; // Heavy lo-fi digicam chroma blotches & readout texture
        eff_distortion = -0.14; // Bold lo-fi barrel curve
        eff_lateral_ca = 1.65;  // Vivid rainbow prism edges
        eff_catseye = 0.85;
        eff_loca = 0.95;
        eff_coating_warmth = 0.70;
        eff_sa_profile = -0.85; // Ultra-dreamy melting soft glow
        eff_swirly_bokeh = 0.60;
        eff_field_curvature = 0.90;
        eff_mtf_softness = 0.92;
        eff_coma = 0.88;
        eff_focus_breathing = 0.95;
        eff_rolling_shutter = 14.0;
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 1.40;
        eff_pupil_phase = 1.45;
        eff_offscreen_glare = 1.55;
        eff_coating_nm = 78.0; // Warm golden-violet tint
        eff_lens_design = 1u;
        preset_iso_max = 6400.0;
        preset_ap_min = 2.0;
        preset_ap_max = 5.6;
    } else if (lens_preset == 8) {
        // 8. Smartphone (tiny-sensor deep focus: 15mm effective DoF, fixed 100% round
        //    aperture with no polygonal starbursts, digitally corrected rectilinear frame,
        //    zero 35mm film halation, pocket-smudged greasy glass haze, signature green-teal
        //    protective cover-glass ghost dots & 12ms mobile CMOS rolling shutter)
        blades = 9.0;
        blade_curv = 1.00; // Fixed circular phone opening (no mechanical iris polygon)
        anamorphic = 1.0;
        if (auto_focal) {
            focal_mm = clamp(15.0 * preset_focal_scale, 8.0, 400.0);
        }
        eff_glare_diff = 0.55;  // Soft pocket-lens smudge bloom, no cinema starbursts
        eff_lens_ghosts = 0.95; // Distinct green-teal cover-glass reflection dots
        eff_ghost_ca = 0.90;
        eff_ghost_blur = 0.25;  // Crisp small mobile-glass reflection dots
        eff_lens_dirt = 1.45;   // Finger-oil & pocket-lint smudges across bright lights
        eff_halation = 0.00;    // Pure digital sensor (zero 35mm film halation!)
        eff_film_grain = 0.65;  // High-ISO mobile shot noise in shadows/night
        eff_digital_degrade = 1.35; // Authentic small-sensor chroma blotches, shadow read noise & row banding
        eff_distortion = 0.00;  // Digitally auto-corrected by phone ISP
        eff_lateral_ca = 0.08;  // Digitally auto-corrected CA
        eff_catseye = 0.05;
        eff_loca = 0.06;
        eff_coating_warmth = -0.35; // Cool green-teal smartphone AR tint
        eff_sa_profile = 0.00;
        eff_swirly_bokeh = 0.00;
        eff_field_curvature = 0.04;
        eff_mtf_softness = 0.05;
        eff_coma = 0.08;
        eff_focus_breathing = 0.08;
        eff_rolling_shutter = 12.0; // Typical 12ms mobile CMOS sensor readout
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 1.50;      // Greasy pocket glass ciliary haze
        eff_pupil_phase = 0.45;
        eff_offscreen_glare = 1.40; // Strong flat cover-glass edge wash in backlight
        eff_coating_nm = 104.0;     // Green-teal smartphone glass reflection spectrum
        eff_lens_design = 0u;
        preset_iso_min = 50.0;      // Base ISO 50 on sunny daylight, up to 6400 in dark
        preset_iso_max = 6400.0;
        preset_ap_min = 1.8;        // Fixed smartphone f/1.8 lens in Program Auto
        preset_ap_max = 1.8;
    }

    // Photometric calibration matched 1:1 to Photon midday radiance (~0.25)
    const float K = 12.5;
    const float iso_base = 100.0;
    const float scene_radiance_scale = 2.38;
    float base_calibration = scene_radiance_scale * K / iso_base / 1.2;
    float calibration = exp2(float(AUTO_EXPOSURE_BIAS)) * base_calibration;

#if defined WORLD_OVERWORLD
    const float ref_exposure = 0.25;
    const float ev_ref = 11.5; // Calibrated to Photon midday exposure (~0.25)
#else
    const float ref_exposure = 1.0;
    const float ev_ref = 9.5;
#endif

    // Compute normalized PDF and continuous trimmed log-mean luminance
    float inv_weight = (initialized && total_weight > 0u) ? rcp(float(total_weight)) : 0.0;

    float target_cdf = clamp(float(HISTOGRAM_TARGET), 0.05, 0.95);
    float half_win = 0.25;
    float low_pct = clamp(target_cdf - half_win, 0.02, 0.85);
    float high_pct = clamp(target_cdf + half_win, low_pct + 0.10, 0.98);

    float cdf = 0.0;
    float trim_log_sum = 0.0;
    float trim_w_sum = 0.0;
    float full_log_sum = 0.0;
    float low_bin_pos = 0.0;
    float high_bin_pos = float(HISTOGRAM_BINS - 1);
    bool found_low = false;
    bool found_high = false;

    for (int i = 0; i < HISTOGRAM_BINS; ++i) {
        float p = float(s_counts[i]) * inv_weight;
        camera_state.hist_pdf[i] = p;

        float bin_log_l = camera_hist_log_luma_from_bin(float(i));
        full_log_sum += p * bin_log_l;

        float cdf_next = cdf + p;
        if (!found_low && cdf_next >= low_pct) {
            float frac = (p > 1e-7) ? clamp01((low_pct - cdf) / p) : 0.0;
            low_bin_pos = float(i) + frac;
            found_low = true;
        }
        if (!found_high && cdf_next >= high_pct) {
            float frac = (p > 1e-7) ? clamp01((high_pct - cdf) / p) : 0.0;
            high_bin_pos = float(i) + frac;
            found_high = true;
        }

        // Exact clipped overlap of [cdf, cdf_next] with [low_pct, high_pct]
        float ov_lo = max(cdf, low_pct);
        float ov_hi = min(cdf_next, high_pct);
        float ov = max0(ov_hi - ov_lo);
        if (ov > 0.0) {
            trim_log_sum += ov * bin_log_l;
            trim_w_sum += ov;
        }

        cdf = cdf_next;
    }
    for (int i = HISTOGRAM_BINS; i < 128; ++i) {
        camera_state.hist_pdf[i] = 0.0;
    }

    float measured_log_luma = 0.0;
    if (initialized && total_weight > 0u) {
#if POSTFX_MODE != POSTFX_MODE_MOVIE && AUTO_EXPOSURE == AUTO_EXPOSURE_SIMPLE
        measured_log_luma = full_log_sum;
#else
        // Movie mode always enforces trimmed histogram metering (immune to Gameplay AUTO_EXPOSURE)
        measured_log_luma = (trim_w_sum > 1e-5)
            ? (trim_log_sum / trim_w_sum)
            : full_log_sum;
#endif
    } else {
        measured_log_luma = log2(max(base_calibration / ref_exposure, 1e-4));
    }

    float luminance = clamp(
        exp2(measured_log_luma),
        exp2(CAMERA_HIST_MIN_LOG_LUMA),
        exp2(CAMERA_HIST_MAX_LOG_LUMA)
    );

    float dt = clamp(frameTime, 0.0, 0.25);

    // Solve exposure + physical exposure triangle
    float target_exposure = ref_exposure;
    float target_ev100 = ev_ref;
    float target_fstop = float(CAMERA_APERTURE);
    float target_shutter = rcp(max(float(CAMERA_SHUTTER_DENOM), 1.0));
    float target_iso = float(CAMERA_ISO);
    bool instant_snap = !initialized;

#if POSTFX_MODE == POSTFX_MODE_MOVIE && CAMERA_EXPOSURE_MODE == CAMERA_EXP_MANUAL
    // Full Physical Manual (M): strict EV100 = log2(N^2 / t) - log2(ISO / 100),
    // completely decoupled from Gameplay AUTO_EXPOSURE_BIAS!
    target_fstop = clamp(float(CAMERA_APERTURE), 1.0, 22.0);
    target_shutter = rcp(clamp(float(CAMERA_SHUTTER_DENOM), 1.0, 8000.0));
    target_iso = clamp(float(CAMERA_ISO), 50.0, 25600.0);
    target_ev100 = log2((target_fstop * target_fstop) / target_shutter)
        - log2(target_iso / iso_base);
    target_exposure = clamp(
        base_calibration * exp2(ev_ref - target_ev100),
        1e-4,
        128.0
    );
    instant_snap = true;
#elif AUTO_EXPOSURE == AUTO_EXPOSURE_OFF && POSTFX_MODE == POSTFX_MODE_GAMEPLAY
    #ifdef MANUAL_EXPOSURE_USE_SCREEN_BRIGHTNESS
    float manual_ev = mix(float(AUTO_EXPOSURE_MIN), float(AUTO_EXPOSURE_MAX), screenBrightness);
    #else
    float manual_ev = float(MANUAL_EXPOSURE_VALUE);
    #endif
    target_exposure = get_exposure_from_ev_100(manual_ev);
    target_ev100 = ev_ref - log2(max(target_exposure / max(calibration, 1e-5), 1e-6));
    instant_snap = true;
#else
    // Auto-Exposure (Gameplay Histogram/Simple, or Movie Program Auto / Av)
    float full_exposure = calibration / max(luminance, 1e-5);
    target_exposure = clamp(
        ref_exposure * pow(max(full_exposure / ref_exposure, 1e-6), 0.65),
        get_exposure_from_ev_100(float(AUTO_EXPOSURE_MAX)),
        get_exposure_from_ev_100(float(AUTO_EXPOSURE_MIN))
    );

    target_ev100 = ev_ref - log2(max(target_exposure / max(calibration, 1e-5), 1e-6));

    // Scene darkness deficit beyond the exposure clamp pulls sensor ISO up
    // realistically in dark rooms, caves & moonless nights while keeping screen mood dark.
    // Photon's cave ambient floor compresses dark rooms to ~8.5 stops below midday
    // (vs ~14 stops physically), so scale deficit by 1.45x into true EV100 space!
    float ev_scene_raw = ev_ref - log2(max(full_exposure / max(calibration, 1e-5), 1e-6));
    float low_light_deficit = max0(target_ev100 - ev_scene_raw) * 1.45;
    float ev_eff = target_ev100 - low_light_deficit;

    #if POSTFX_MODE == POSTFX_MODE_MOVIE && CAMERA_EXPOSURE_MODE == CAMERA_EXP_AUTO
    // Program Auto: opens to preset's widest aperture in dim light and stops down in bright sun
    float ap_u = clamp01((ev_eff - (ev_ref - 4.0)) * 0.25);
    target_fstop = preset_ap_min * pow(max(preset_ap_max / max(preset_ap_min, 1.0), 1.0), ap_u);
    #else
    target_fstop = clamp(float(CAMERA_APERTURE), 1.0, 22.0);
    #endif

    // Solve cinema shutter (1/48s floor, 1/4000s ceiling) & per-preset Auto-ISO
    const float base_shutter = 1.0 / 48.0;
    const float max_shutter = 1.0 / 4000.0;
    float iso_min = preset_iso_min;
    float iso_max = preset_iso_max;

    // Account for base ISO != 100 (e.g. Smartphone ISO 50 on bright sun)
    float solved_t = (target_fstop * target_fstop) * (iso_base / iso_min) * exp2(-ev_eff);
    float solved_iso = iso_min;
    if (solved_t > base_shutter) {
        solved_t = base_shutter;
        solved_iso = clamp(
            iso_base * ((target_fstop * target_fstop) / solved_t) * exp2(-ev_eff),
            iso_min,
            iso_max
        );
    } else if (solved_t < max_shutter) {
        solved_t = max_shutter;
    }
    target_shutter = solved_t;
    target_iso = solved_iso;
#endif

    // EV-space (log2) asymmetric temporal adaptation
    float prev_exp = camera_state.exposure;
    float prev_fstop = camera_state.f_stop;
    float prev_shutter = camera_state.shutter_speed;
    float prev_iso = camera_state.iso;

    if (instant_snap || isnan(prev_exp) || isinf(prev_exp) || prev_exp <= 1e-6) {
        prev_exp = target_exposure;
        prev_fstop = target_fstop;
        prev_shutter = target_shutter;
        prev_iso = target_iso;
    }

    float prev_log_exp = log2(max(prev_exp, 1e-6));
    float tgt_log_exp = log2(max(target_exposure, 1e-6));
    float rate = (tgt_log_exp < prev_log_exp)
        ? float(AUTO_EXPOSURE_RATE_DIM_TO_BRIGHT)
        : float(AUTO_EXPOSURE_RATE_BRIGHT_TO_DIM);
    float blend = instant_snap ? 0.0 : exp(-rate * dt);

    float final_exp = exp2(mix(tgt_log_exp, prev_log_exp, blend));
    float final_fstop = exp2(mix(log2(max(target_fstop, 1.0)), log2(max(prev_fstop, 1.0)), blend));
    float final_shutter = exp2(mix(log2(max(target_shutter, 1e-5)), log2(max(prev_shutter, 1e-5)), blend));
    float final_iso = exp2(mix(log2(max(target_iso, 50.0)), log2(max(prev_iso, 50.0)), blend));
    // Exact self-consistent EV100 matching the solved (f-stop, shutter, ISO) exposure triangle
    float final_ev100 = log2((final_fstop * final_fstop) / max(final_shutter, 1e-5))
        - log2(max(final_iso, 50.0) / iso_base);

    // Smooth center-zone Auto-Focus distance (meters)
    float prev_focus = camera_state.focus_distance_m;
    if (!initialized || isnan(prev_focus) || isinf(prev_focus) || prev_focus <= 0.05) {
        prev_focus = 12.0;
    }
    float target_focus = prev_focus;
    float dof_focus_opt = float(DOF_FOCUS);
    if (dof_focus_opt >= 0.0) {
        target_focus = max(dof_focus_opt, 0.25);
    } else if (initialized && af_weight_sum > 0u) {
        target_focus = clamp(
            (float(af_depth_sum_mm) / float(af_weight_sum)) * 0.001,
            0.20,
            250.0
        );
    } else {
        target_focus = 120.0; // Center is open sky -> focus smoothly toward infinity
    }

    // Log-distance focus pull feels identically smooth at 1 m and at 50 m
    float af_blend = (dof_focus_opt >= 0.0 || !initialized) ? 0.0 : exp(-6.5 * dt);
    float final_focus = exp2(mix(log2(max(target_focus, 0.15)), log2(max(prev_focus, 0.15)), af_blend));
    // Track focus pull + aperture change rate (for DoF-aware TAA history rejection)
    float focus_delta = abs(log2(max(final_focus, 0.15) / max(prev_focus, 0.15)));
    float ap_delta = abs(log2(max(final_fstop, 1.0) / max(prev_fstop, 1.0)));
    float prev_fvel = initialized ? clamp01(camera_state.focus_vel) : 0.0;
    float focus_vel = clamp01(max(max(focus_delta, ap_delta * 1.5), prev_fvel * exp(-14.0 * dt)));

    // Thin-lens physical Circle of Confusion scale:
    // CoC_sensor_mm = (f_mm^2 / (N * (z_focus - f_m))) * |z - z_focus| / z
    // Normalized to vertical screen height: CoC_uv_y = CoC_sensor_mm / sensor_h_mm
    float f_m = focal_mm * 0.001;
    float coc_scale = (f_m * focal_mm) / max(final_fstop * sensor_h_mm, 1e-4);

    // Physical ISO grain scaling (0.0 at base ISO 100, grows as sqrt(ISO/100 - 1))
    float grain_scale = sqrt(max0(final_iso / iso_base - 1.0));

    // Shutter-coupled motion blur scale relative to 180-deg cinema shutter at frameTime
    float shutter_blur_scale = clamp(final_shutter / max(dt, 1.0 / 240.0), 0.08, 1.0);

    // Physical thin-lens Focus Breathing: focusing closer increases image distance
    // v = f * z_f / (z_f - f), gently zooming IN (~2-4.5% at 1m) strictly inside [0,1]^2.
    float breath_amt = clamp(f_m / max(final_focus - f_m, 0.35), 0.0, 0.048) * clamp01(eff_focus_breathing);
    float focus_breathing_scale = rcp(1.0 + breath_amt);

    // Physical top-to-bottom CMOS Rolling Shutter readout fraction & instantaneous
    // camera angular UV velocity (ZERO temporal lag so verticals snap upright the
    // instant a pan stops — no jello catch-up tail!).
    float rolling_shutter_dt = clamp((max0(eff_rolling_shutter) * 0.001) / max(dt, 1.0 / 240.0), 0.0, 0.35);
    vec3 fwd_world = transpose(mat3(gbufferModelView)) * vec3(0.0, 0.0, -1.0);
    vec3 fwd_prev = mat3(gbufferPreviousModelView) * fwd_world;
    vec2 raw_rot_uv = vec2(0.0);
    if (fwd_prev.z < -0.15) {
        vec2 prev_ndc = vec2(
            fwd_prev.x * gbufferPreviousProjection[0][0],
            fwd_prev.y * gbufferPreviousProjection[1][1]
        ) / (-fwd_prev.z);
        // Soft-knee saturation keeps gentle cinema pans 1:1 physical while preventing
        // extreme Minecraft mouse flicks from excessive jello distortion.
        vec2 v = 0.5 * prev_ndc;
        float vl = length(v);
        if (vl > 1e-5) {
            float v_soft = (vl * 0.032) / (vl + 0.032);
            raw_rot_uv = v * (v_soft / vl);
        }
    }
    vec2 smooth_rot_uv = raw_rot_uv;

    // Publish solved CameraState
    camera_state.exposure = final_exp;
    camera_state.ev100 = final_ev100;
    camera_state.f_stop = final_fstop;
    camera_state.shutter_speed = final_shutter;
    camera_state.iso = final_iso;
    camera_state.focal_length_mm = focal_mm;
    camera_state.sensor_height_mm = sensor_h_mm;
    camera_state.focus_distance_m = final_focus;
    camera_state.coc_scale = coc_scale;
    camera_state.anamorphic_ratio = anamorphic;
    camera_state.aperture_blades = blades;
    camera_state.aperture_curvature = blade_curv;
    camera_state.scene_log_luma = measured_log_luma;
    camera_state.selected_bin = camera_hist_bin_from_luma(luminance);
    camera_state.grain_scale = grain_scale;
    camera_state.shutter_blur_scale = shutter_blur_scale;
    camera_state.hist_low_bin = low_bin_pos;
    camera_state.hist_high_bin = high_bin_pos;
    camera_state.focus_vel = focus_vel;
    camera_state.eff_digital_degrade = eff_digital_degrade;

    camera_state.eff_glare_diff = eff_glare_diff;
    camera_state.eff_lens_ghosts = eff_lens_ghosts;
    camera_state.eff_ghost_ca = eff_ghost_ca;
    camera_state.eff_ghost_blur = eff_ghost_blur;
    camera_state.eff_lens_dirt = eff_lens_dirt;
    camera_state.eff_halation = eff_halation;
    camera_state.eff_film_grain = eff_film_grain;
    camera_state.eff_distortion = eff_distortion;
    camera_state.eff_lateral_ca = eff_lateral_ca;
    camera_state.eff_catseye = eff_catseye;
    camera_state.eff_loca = eff_loca;
    camera_state.eff_coating_warmth = eff_coating_warmth;

    camera_state.eff_sa_profile = eff_sa_profile;
    camera_state.eff_swirly_bokeh = eff_swirly_bokeh;
    camera_state.eff_field_curvature = eff_field_curvature;
    camera_state.eff_mtf_softness = eff_mtf_softness;
    camera_state.eff_coma = eff_coma;
    camera_state.eff_focus_breathing = eff_focus_breathing;
    camera_state.eff_rolling_shutter = eff_rolling_shutter;
    camera_state.eff_anamorphic_mumps = eff_anamorphic_mumps;
    camera_state.eff_pupil_dust = eff_pupil_dust;
    camera_state.eff_pupil_phase = eff_pupil_phase;
    camera_state.eff_offscreen_glare = eff_offscreen_glare;
    camera_state.eff_coating_nm = eff_coating_nm;
    camera_state.eff_lens_design = eff_lens_design;
    camera_state.pad_ext_u0 = 0u;
    camera_state.focus_breathing_scale = focus_breathing_scale;
    camera_state.rolling_shutter_dt = rolling_shutter_dt;
    camera_state.cam_rot_vel_uv = smooth_rot_uv;
    camera_state.sensor_crop_w_mm = sensor_crop_w_mm;
    camera_state.sensor_diag_mm = sensor_diag_mm;
}
