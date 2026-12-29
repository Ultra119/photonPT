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

    // Sensor & lens geometry (resolved via realtime CAMERA_LENS_PRESET)
    //   0 = Custom (all manual sliders)
    //   1 = Modern Cinema Prime (ARRI / Zeiss)
    //   2 = Vintage 1970s (Cooke / Canon K35)
    //   3 = Anamorphic 2x (Panavision C-Series)
    //   4 = Dirty Street (Uncoated / Neon)
    //   5 = Telephoto Prime (65mm Portrait)
    //   6 = Helios-44 58mm f/2 (Soviet Swirly Biotar)
    int lens_preset = (POSTFX_MODE == POSTFX_MODE_MOVIE)
        ? int(CAMERA_LENS_PRESET)
        : 0;

    vec2 native_sensor_mm = camera_native_sensor_mm();
    vec2 crop_sensor_mm = camera_crop_sensor_mm(aspectRatio);
    float sensor_h_mm = crop_sensor_mm.y;
    float sensor_crop_w_mm = crop_sensor_mm.x;
    float sensor_diag_mm = length(native_sensor_mm);
    float focal_mm = camera_focal_length_mm(gbufferProjection[1][1], sensor_h_mm);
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

    if (lens_preset == 1) {
        // Modern Cinema Prime (ARRI Master Prime: clean multi-coated Double-Gauss)
        blades = 8.0;
        blade_curv = 0.04;
        anamorphic = 1.0;
        eff_glare_diff = 1.15;
        eff_lens_ghosts = 0.70;
        eff_ghost_ca = 1.35;
        eff_ghost_blur = 0.60;
        eff_lens_dirt = 0.25;
        eff_halation = 0.30;
        eff_film_grain = 0.25;
        eff_distortion = 0.00;
        eff_lateral_ca = 0.22;
        eff_catseye = 0.35;
        eff_loca = 0.22;
        eff_coating_warmth = 0.0;
        eff_sa_profile = -0.20;
        eff_swirly_bokeh = 0.05;
        eff_field_curvature = 0.05;
        eff_mtf_softness = 0.10;
        eff_coma = 0.12;
        eff_focus_breathing = 0.40;
        eff_rolling_shutter = 0.0; // Global Shutter
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.32;
        eff_pupil_phase = 0.25;
        eff_offscreen_glare = 0.85;
        eff_coating_nm = 99.0;  // 4*n*d = 546nm -> neutral emerald-magenta modern multi-coat
        eff_lens_design = 0u;   // Double-Gauss
    } else if (lens_preset == 2) {
        // Vintage 1970s (Cooke Speed Panchro: creamy triplet, warm single-coat)
        blades = 6.0;
        blade_curv = 0.00;
        anamorphic = 1.0;
        eff_glare_diff = 1.40;
        eff_lens_ghosts = 1.55;
        eff_ghost_ca = 2.00;
        eff_ghost_blur = 0.42;
        eff_lens_dirt = 0.85;
        eff_halation = 0.90;
        eff_film_grain = 0.60;
        eff_distortion = -0.05;
        eff_lateral_ca = 0.85;
        eff_catseye = 0.80;
        eff_loca = 0.75;
        eff_coating_warmth = 0.85;
        eff_sa_profile = -0.55; // Creamy under-corrected portrait core
        eff_swirly_bokeh = 0.28;
        eff_field_curvature = 0.48;
        eff_mtf_softness = 0.55;
        eff_coma = 0.45;
        eff_focus_breathing = 0.75;
        eff_rolling_shutter = 6.0; // Subtle 6ms cinema readout
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.95;
        eff_pupil_phase = 0.85;
        eff_offscreen_glare = 1.35;
        eff_coating_nm = 82.0;  // 4*n*d = 453nm (cancels blue) -> warm amber vintage MgF2
        eff_lens_design = 1u;   // Cooke Triplet
    } else if (lens_preset == 3) {
        // Anamorphic 2x (Panavision C-Series: front cylinder + blue streaks & mumps)
        blades = 7.0;
        blade_curv = 0.04;
        anamorphic = 1.85;
        eff_glare_diff = 1.45;
        eff_lens_ghosts = 1.45;
        eff_ghost_ca = 1.70;
        eff_ghost_blur = 0.48;
        eff_lens_dirt = 0.55;
        eff_halation = 0.55;
        eff_film_grain = 0.40;
        eff_distortion = -0.07;
        eff_lateral_ca = 0.65;
        eff_catseye = 0.75;
        eff_loca = 0.45;
        eff_coating_warmth = -0.80;
        eff_sa_profile = -0.25;
        eff_swirly_bokeh = 0.20;
        eff_field_curvature = 0.35;
        eff_mtf_softness = 0.48;
        eff_coma = 0.38;
        eff_focus_breathing = 0.65;
        eff_rolling_shutter = 0.0;
        eff_anamorphic_mumps = 0.85;
        eff_pupil_dust = 0.65;
        eff_pupil_phase = 0.70;
        eff_offscreen_glare = 1.25;
        eff_coating_nm = 118.0; // 4*n*d = 651nm (cancels red) -> cobalt-cyan anamorphic coating
        eff_lens_design = 2u;   // Anamorphic Cylinder + Double-Gauss
    } else if (lens_preset == 4) {
        // Dirty Street / Uncoated Neon Glass (vivid Fresnel ghosts & ciliary dust)
        blades = 7.0;
        blade_curv = 0.00;
        anamorphic = 1.0;
        eff_glare_diff = 1.70;
        eff_lens_ghosts = 1.90;
        eff_ghost_ca = 2.30;
        eff_ghost_blur = 0.18;
        eff_lens_dirt = 1.50;
        eff_halation = 0.70;
        eff_film_grain = 0.50;
        eff_distortion = -0.04;
        eff_lateral_ca = 0.95;
        eff_catseye = 0.55;
        eff_loca = 0.55;
        eff_coating_warmth = 0.20;
        eff_sa_profile = 0.35;
        eff_swirly_bokeh = 0.22;
        eff_field_curvature = 0.32;
        eff_mtf_softness = 0.62;
        eff_coma = 0.65;
        eff_focus_breathing = 0.65;
        eff_rolling_shutter = 8.0; // Street CMOS 8ms readout
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 1.75; // Strong micro-dust & scratches -> vivid ciliary corona
        eff_pupil_phase = 1.15;
        eff_offscreen_glare = 1.65;
        eff_coating_nm = 0.0;   // True uncoated glass (high Fresnel reflectivity!)
        eff_lens_design = 0u;   // Double-Gauss
    } else if (lens_preset == 5) {
        // Telephoto Prime (65mm fast portrait prime: creamy SA, clean MTF, Global Shutter)
        blades = 8.0;
        blade_curv = 0.22;
        anamorphic = 1.0;
        if (float(CAMERA_FOCAL_OVERRIDE) <= 0.5) {
            focal_mm = 65.0;
        }
        eff_glare_diff = 0.95;
        eff_lens_ghosts = 0.80;
        eff_ghost_ca = 1.30;
        eff_ghost_blur = 0.75;
        eff_lens_dirt = 0.22;
        eff_halation = 0.35;
        eff_film_grain = 0.25;
        eff_distortion = 0.03;
        eff_lateral_ca = 0.20;
        eff_catseye = 0.65;
        eff_loca = 0.45;
        eff_coating_warmth = 0.25;
        eff_sa_profile = -0.45; // Portrait creamy under-corrected core
        eff_swirly_bokeh = 0.08;
        eff_field_curvature = 0.10;
        eff_mtf_softness = 0.14;
        eff_coma = 0.15;
        eff_focus_breathing = 0.40;
        eff_rolling_shutter = 0.0; // Global Shutter
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.28;
        eff_pupil_phase = 0.28;
        eff_offscreen_glare = 0.75;
        eff_coating_nm = 100.0;
        eff_lens_design = 0u;   // Double-Gauss
    } else if (lens_preset == 6) {
        // Helios-44 58mm f/2 (Soviet Biotar: iconic Swirly + Soap-Bubble SA + Curvature + Coma)
        blades = 8.0;
        blade_curv = 0.05;
        anamorphic = 1.0;
        if (float(CAMERA_FOCAL_OVERRIDE) <= 0.5) {
            focal_mm = 58.0;
        }
        eff_glare_diff = 1.35;
        eff_lens_ghosts = 1.65;
        eff_ghost_ca = 1.85;
        eff_ghost_blur = 0.32;
        eff_lens_dirt = 0.65;
        eff_halation = 0.65;
        eff_film_grain = 0.45;
        eff_distortion = -0.04;
        eff_lateral_ca = 0.70;
        eff_catseye = 0.92;
        eff_loca = 0.80;
        eff_coating_warmth = 0.65;
        eff_sa_profile = 0.68;  // Iconic Soap-Bubble ring in far bokeh (creamy in near!)
        eff_swirly_bokeh = 0.92; // Legendary Petzval/Biotar corner swirl
        eff_field_curvature = 0.78;
        eff_mtf_softness = 0.65;
        eff_coma = 0.78;        // Pronounced corner coma on night stars & torches
        eff_focus_breathing = 0.85;
        eff_rolling_shutter = 6.0;
        eff_anamorphic_mumps = 0.0;
        eff_pupil_dust = 0.85;
        eff_pupil_phase = 1.05;
        eff_offscreen_glare = 1.45;
        eff_coating_nm = 85.0;  // 4*n*d = 469nm -> warm golden-amber vintage Soviet MgF2
        eff_lens_design = 0u;   // Biotar Double-Gauss
    }

    // Photometric calibration matched 1:1 to Photon midday radiance (~0.25)
    const float K = 12.5;
    const float iso_base = 100.0;
    const float scene_radiance_scale = 2.38;
    float calibration = exp2(float(AUTO_EXPOSURE_BIAS)) * scene_radiance_scale * K / iso_base / 1.2;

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
#if AUTO_EXPOSURE == AUTO_EXPOSURE_SIMPLE
        measured_log_luma = full_log_sum;
#else
        measured_log_luma = (trim_w_sum > 1e-5)
            ? (trim_log_sum / trim_w_sum)
            : full_log_sum;
#endif
    } else {
        measured_log_luma = log2(max(calibration / ref_exposure, 1e-4));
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
    // Full Physical Manual (M): strict EV100 = log2(N^2 / t) - log2(ISO / 100)
    target_fstop = clamp(float(CAMERA_APERTURE), 1.0, 22.0);
    target_shutter = rcp(clamp(float(CAMERA_SHUTTER_DENOM), 1.0, 8000.0));
    target_iso = clamp(float(CAMERA_ISO), 50.0, 25600.0);
    target_ev100 = log2((target_fstop * target_fstop) / target_shutter)
        - log2(target_iso / iso_base);
    target_exposure = clamp(
        calibration * exp2(ev_ref - target_ev100),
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
    // realistically in deep caves & moonless nights while keeping screen mood dark.
    float ev_scene_raw = ev_ref - log2(max(full_exposure / max(calibration, 1e-5), 1e-6));
    float low_light_deficit = max0(target_ev100 - ev_scene_raw) * 0.5;
    float ev_eff = target_ev100 - low_light_deficit;

    #if POSTFX_MODE == POSTFX_MODE_MOVIE && CAMERA_EXPOSURE_MODE == CAMERA_EXP_AUTO
    // Program Auto: opens aperture in dim light (f/1.8) and stops down in bright sun (f/5.6)
    float ap_u = clamp01((target_ev100 - (ev_ref - 3.5)) * 0.25);
    target_fstop = 1.8 * pow(5.6 / 1.8, ap_u);
    #else
    target_fstop = clamp(float(CAMERA_APERTURE), 1.0, 22.0);
    #endif

    // Solve cinema shutter (1/48s floor, 1/4000s ceiling) & auto-ISO
    const float base_shutter = 1.0 / 48.0;
    const float max_shutter = 1.0 / 4000.0;
    const float iso_min = 100.0;
    const float iso_max = 12800.0;

    float solved_t = (target_fstop * target_fstop) * exp2(-ev_eff);
    float solved_iso = iso_min;
    if (solved_t > base_shutter) {
        solved_t = base_shutter;
        solved_iso = clamp(
            iso_min * ((target_fstop * target_fstop) / solved_t) * exp2(-ev_eff),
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
    float final_ev100 = ev_ref - log2(max(final_exp / max(calibration, 1e-5), 1e-6));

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
