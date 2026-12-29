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
    float reserved_f0;
    float reserved_f1;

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
} camera_state;

float camera_sensor_height_mm() {
#if CAMERA_SENSOR_FORMAT == CAMERA_SENSOR_MF645
    return 41.5; // Medium Format 645 (56 x 41.5 mm)
#elif CAMERA_SENSOR_FORMAT == CAMERA_SENSOR_IMAX65
    return 52.6; // IMAX 65mm 15-perf (70.4 x 52.6 mm)
#else
    return 24.0; // 35mm Full-Frame (36 x 24 mm)
#endif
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
