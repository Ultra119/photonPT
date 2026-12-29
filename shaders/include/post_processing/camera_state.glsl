#if !defined INCLUDE_POST_PROCESSING_CAMERA_STATE
#define INCLUDE_POST_PROCESSING_CAMERA_STATE

// Physical Camera & Auto-Exposure State (bufferObject.9 = 2048 bytes).
// Populated every frame by composite4_a (histogram + AF gather) and
// composite4_b (trimmed log-mean + physical exposure triangle solver),
// then consumed by composite2 (DoF), composite4 (TAA), composite5..19
// (Bloom/Glare/Grading), composite20 (Motion Blur), and final.

const uint CAMERA_STATE_MAGIC = 0x50484331u; // "PHC1"

// Wide 15-stop histogram range: L in [2^-9, 2^6] = [0.00195, 64.0]
const float CAMERA_HIST_MIN_LOG_LUMA = -9.0;
const float CAMERA_HIST_MAX_LOG_LUMA = 6.0;
const float CAMERA_HIST_LOG_RANGE = CAMERA_HIST_MAX_LOG_LUMA - CAMERA_HIST_MIN_LOG_LUMA;

#ifdef CAMERA_STATE_RW
layout(std430, binding = 9) buffer CameraStateBuffer {
#else
layout(std430, binding = 9) readonly buffer CameraStateBuffer {
#endif
    // Raw atomic accumulation buffers (zeroed each frame by composite4_b)
    uint hist_bins[128];
    uint hist_weight_sum;
    uint af_depth_sum_mm;
    uint af_weight_sum;
    uint init_magic;

    // Solved physical camera state (read by downstream post passes)
    float exposure;
    float ev100;
    float f_stop;
    float shutter_speed;
    float iso;
    float focal_length_mm;
    float sensor_height_mm;
    float focus_distance_m;
    float coc_scale;
    float anamorphic_ratio;
    float aperture_blades;
    float aperture_curvature;
    float scene_log_luma;
    float selected_bin;
    float grain_scale;
    float shutter_blur_scale;

    // Histogram trim window bounds for DEBUG_VIEW_HISTOGRAM [0..HISTOGRAM_BINS]
    float hist_low_bin;
    float hist_high_bin;
    float focus_vel;           // |log2(focus_now / focus_prev)| per frame for DoF-aware TAA
    float eff_digital_degrade; // [0..2]: ISO-coupled CMOS digital sensor degradation (chroma blotches, read noise, row banding)

    // Normalized PDF [0..1] for DEBUG_VIEW_HISTOGRAM
    float hist_pdf[128];

    // Effective resolved lens optics (populated by c4_camera_solve from
    // CAMERA_LENS_PRESET or Custom sliders; instant realtime lens swap!)
    float eff_glare_diff;
    float eff_lens_ghosts;
    float eff_ghost_ca;
    float eff_ghost_blur;

    float eff_lens_dirt;
    float eff_halation;
    float eff_film_grain;
    float eff_distortion;

    float eff_lateral_ca;
    float eff_catseye;
    float eff_loca;
    float eff_coating_warmth; // -1 = cool anamorphic blue, 0 = neutral, +1 = warm vintage amber

    // Extended physical lens optics (resolved per-frame by c4_camera_solve from
    // CAMERA_LENS_PRESET or Custom realtime sliders; fits well inside 2048 B)
    float eff_sa_profile;       // [-1..+1]: <0 creamy under-corrected, >0 soap-bubble over-corrected
    float eff_swirly_bokeh;     // [0..1]: Petzval / Helios tangential corner swirl
    float eff_field_curvature;  // [0..1]: Petzval spherical focal plane curvature
    float eff_mtf_softness;     // [0..1]: radial wide-open corner MTF softness

    float eff_coma;             // [0..1]: comatic aberration on corner point lights
    float eff_focus_breathing;  // [0..1]: focus-pull FOV breathing intensity
    float eff_rolling_shutter;  // [0..20]: CMOS readout duration in ms (0 = Global Shutter)
    float eff_anamorphic_mumps; // [0..1]: anamorphic horizontal corner scale distortion

    float eff_pupil_dust;       // [0..2]: complex FFT pupil micro-dust/scratches (ciliary corona)
    float eff_pupil_phase;      // [0..2]: complex FFT pupil Zernike wavefront phase aberrations
    float eff_offscreen_glare;  // [0..2]: off-screen Sun/Moon front-element veiling glare
    float eff_coating_nm;       // [0..700]: MgF2 optical coating thickness in nm (0 = uncoated)

    uint  eff_lens_design;      // 0 = Double-Gauss, 1 = Cooke Triplet, 2 = Anamorphic Cylinder + Double-Gauss
    uint  pad_ext_u0;
    float focus_breathing_scale;// Solved per-frame geometric UV zoom from focus pull (<= 1.0)
    float rolling_shutter_dt;   // Solved frame readout fraction [0..0.45]

    vec2  cam_rot_vel_uv;       // Smoothed center-screen UV delta per frame from camera rotation
    float sensor_crop_w_mm;     // Inscribed viewport crop width (mm) inside physical sensor
    float sensor_diag_mm;       // Native physical sensor image-circle diameter (mm: 43.3 / 69.7 / 87.9)
} camera_state;

// Native physical sensor rectangle (width, height) in mm:
//   35mm Full-Frame (3:2) : 36.0 x 24.0 mm (image circle = 43.27 mm)
//   Medium Format 645     : 56.0 x 41.5 mm (image circle = 69.70 mm)
//   IMAX 65mm 15-perf     : 70.4 x 52.6 mm (image circle = 87.88 mm)
vec2 camera_native_sensor_mm() {
#if CAMERA_SENSOR_FORMAT == CAMERA_SENSOR_MF645
    return vec2(56.0, 41.5);
#elif CAMERA_SENSOR_FORMAT == CAMERA_SENSOR_IMAX65
    return vec2(70.4, 52.6);
#else
    return vec2(36.0, 24.0);
#endif
}

// Effective sensor dimensions (width, height) in mm:
//   - CAMERA_SENSOR_FIT == 1 (Match Window): matches window aspect directly
//     at native physical sensor height (e.g. 45.8 x 24.0 mm at 1920x1006 FF35)
//   - CAMERA_SENSOR_FIT == 0 (Inscribed Crop): crops viewport strictly INSIDE
//     the fixed physical 3:2 / 4:3 sensor rectangle (e.g. 36.0 x 18.85 mm)
vec2 camera_crop_sensor_mm(float aspect) {
    vec2 native = camera_native_sensor_mm();
    float asp = max(aspect, 0.25);
    if (int(CAMERA_SENSOR_FIT) == 1) {
        return vec2(native.y * asp, native.y);
    }
    float native_asp = native.x / native.y;
    if (asp >= native_asp) {
        return vec2(native.x, native.x / asp);
    } else {
        return vec2(native.y * asp, native.y);
    }
}

// Physical radial coordinate normalized to the native lens image-circle radius [0..1]
// (always circular on screen, never stretched by widescreen/ultrawide aspect ratio!)
vec2 camera_sensor_norm_pos(vec2 screen_uv) {
    float crop_w = max(camera_state.sensor_crop_w_mm, 12.0);
    float crop_h = max(camera_state.sensor_height_mm, 8.0);
    float half_diag = 0.5 * max(camera_state.sensor_diag_mm, 24.0);
    return ((screen_uv - 0.5) * vec2(crop_w, crop_h)) / half_diag;
}

float camera_sensor_height_mm() {
    return camera_native_sensor_mm().y;
}

float camera_focal_length_mm(float proj11, float sensor_h_mm) {
    float override_mm = float(CAMERA_FOCAL_OVERRIDE);
    if (override_mm > 0.5) {
        return override_mm;
    }
    // Exact perspective match: proj11 = 1 / tan(fov_y / 2) = 2 * f / sensor_h
    return clamp(0.5 * sensor_h_mm * max(proj11, 0.25), 8.0, 400.0);
}

float camera_hist_bin_from_luma(float luma) {
    float bins = float(HISTOGRAM_BINS);
    float min_luma = exp2(CAMERA_HIST_MIN_LOG_LUMA);
    if (luma <= min_luma) {
        return 0.0;
    }
    float t = clamp01((log2(luma) - CAMERA_HIST_MIN_LOG_LUMA) * rcp(CAMERA_HIST_LOG_RANGE));
    return min(t * (bins - 1.0), bins - 1.0);
}

float camera_hist_log_luma_from_bin(float bin_center) {
    float bins = float(HISTOGRAM_BINS);
    float t = bin_center * rcp(max(bins - 1.0, 1.0));
    return CAMERA_HIST_MIN_LOG_LUMA + t * CAMERA_HIST_LOG_RANGE;
}

float camera_exposure_fallback() {
#if defined WORLD_OVERWORLD
    return 0.25;
#else
    return 1.0;
#endif
}

float camera_get_exposure() {
    float e = camera_state.exposure;
    if (isnan(e) || isinf(e) || e <= 1e-6) {
        return camera_exposure_fallback();
    }
    return e;
}

#endif // INCLUDE_POST_PROCESSING_CAMERA_STATE
