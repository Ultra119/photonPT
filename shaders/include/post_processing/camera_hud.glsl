#if !defined INCLUDE_POST_PROCESSING_CAMERA_HUD
#define INCLUDE_POST_PROCESSING_CAMERA_HUD

// Realtime Cinema Camera Viewfinder HUD (rendered in final.fsh when CAMERA_HUD > 0):
//   - CAMERA_HUD == 1 (Compact): 1-line ARRI/RED-style exposure & focus bar
//   - CAMERA_HUD == 2 (Full):    3-line live optical telemetry displaying EVERY
//                                resolved preset parameter (Bokeh, Glass, Body)
//                                updating instantaneously as you swap CAMERA_LENS_PRESET!
// Uses direct print_char() calls instead of array-creating print((...)) macros ->
// ZERO OpVariable Function arrays (FArr == 0) and minimal I-cache footprint on RADV!

const uint _hud_slash = 0x08884440u; // '/'

void hud_c2(uint a, uint b) {
    print_char(a); print_char(b);
}

void hud_c3(uint a, uint b, uint c) {
    print_char(a); print_char(b); print_char(c);
}

void hud_c4(uint a, uint b, uint c, uint d) {
    print_char(a); print_char(b); print_char(c); print_char(d);
}

void hud_kv_f(uint a, uint b, uint c, float v) {
    print_char(_space); print_char(_space);
    hud_c3(a, b, c);
    print_char(_space);
    print_float(v);
}

void hud_kv4_f(uint a, uint b, uint c, uint d, float v) {
    print_char(_space); print_char(_space);
    hud_c4(a, b, c, d);
    print_char(_space);
    print_float(v);
}

void hud_print_preset_name(int p) {
    if (p == 1) {
        hud_c4(_A, _R, _R, _I); print_char(_space); hud_c4(_M, _A, _S, _T); hud_c2(_E, _R);
    } else if (p == 2) {
        hud_c4(_C, _O, _O, _K); hud_c2(_E, _space); hud_c4(_1, _9, _7, _0); print_char(_s);
    } else if (p == 3) {
        hud_c4(_A, _N, _A, _M); hud_c4(_O, _R, _P, _H); hud_c4(_I, _C, _space, _2); print_char(_x);
    } else if (p == 4) {
        hud_c4(_D, _I, _R, _T); hud_c2(_Y, _space); hud_c4(_S, _T, _R, _E); hud_c2(_E, _T);
    } else if (p == 5) {
        hud_c4(_T, _E, _L, _E); print_char(_space); hud_c4(_6, _5, _m, _m);
    } else if (p == 6) {
        hud_c4(_H, _E, _L, _I); hud_c4(_O, _S, _minus, _4); print_char(_4);
    } else {
        hud_c4(_C, _U, _S, _T); hud_c2(_O, _M);
    }
}

void hud_print_design_tag(uint d) {
    if (d == 1u) {
        hud_c4(_C, _O, _O, _K); print_char(_E);
    } else if (d == 2u) {
        hud_c4(_A, _N, _A, _M); hud_c4(_minus, _C, _Y, _L);
    } else {
        hud_c4(_D, _B, _L, _minus); hud_c4(_G, _A, _U, _S); print_char(_S);
    }
}

void render_camera_hud(inout vec3 srgb, ivec2 texel, int hud_mode) {
    if (hud_mode <= 0) {
        return;
    }

    const int scale = 2;
    int max_y = (hud_mode >= 2) ? 62 : 26;
    if (texel.y > max_y) {
        return;
    }

    float bar_alpha = (hud_mode >= 2) ? 0.52 : 0.44;
    srgb = mix(srgb, vec3(0.02, 0.025, 0.03), bar_alpha);

    ivec2 frag_s = texel / scale;
    int top_row_y = (hud_mode >= 2) ? 28 : 11;
    begin_text(frag_s, ivec2(6, top_row_y));
    text.bg_col = vec4(0.0);

    // Line 1: Preset | Exposure Triangle | Focal & Crop | AF & EV100
    text.fg_col = vec4(1.0, 0.84, 0.36, 1.0);
    hud_print_preset_name(int(CAMERA_LENS_PRESET));

    text.fg_col = vec4(0.94, 0.96, 1.0, 1.0);
    hud_c4(_space, _space, _f, _hud_slash);
    text.fp_precision = 1;
    print_float(clamp(camera_state.f_stop, 1.0, 22.0));

    hud_c4(_space, _space, _1, _hud_slash);
    print_int(int(round(rcp(max(camera_state.shutter_speed, 1e-4)))));
    print_char(_s);

    hud_c2(_space, _space); hud_c4(_I, _S, _O, _space);
    print_int(int(round(clamp(camera_state.iso, 50.0, 25600.0))));

    hud_c2(_space, _space);
    print_float(clamp(camera_state.focal_length_mm, 8.0, 400.0));
    hud_c4(_m, _m, _space, _open_bracket);
    print_int(int(round(clamp(camera_state.sensor_crop_w_mm, 12.0, 90.0))));
    print_char(_x);
    print_int(int(round(clamp(camera_state.sensor_height_mm, 8.0, 80.0))));
    print_char(_close_bracket);

    hud_c2(_space, _space); hud_c3(_A, _F, _space);
    print_float(clamp(camera_state.focus_distance_m, 0.2, 250.0));
    hud_c3(_m, _space, _space); hud_c3(_E, _V, _space);
    print_float(camera_state.ev100);

    if (hud_mode >= 2) {
        text.fp_precision = 2;

        // Line 2: Bokeh & Field Aberrations
        print_line();
        text.fg_col = vec4(0.66, 0.92, 1.0, 1.0);
        hud_c4(_B, _L, _D, _space);
        print_int(int(round(camera_state.aperture_blades)));
        hud_kv_f(_A, _N, _M, camera_state.anamorphic_ratio);
        hud_c4(_space, _space, _S, _A); print_char(_space); print_float(camera_state.eff_sa_profile);
        hud_kv4_f(_S, _W, _R, _L, camera_state.eff_swirly_bokeh);
        hud_kv_f(_C, _R, _V, camera_state.eff_field_curvature);
        hud_kv_f(_C, _A, _T, camera_state.eff_catseye);
        hud_kv4_f(_L, _O, _C, _A, camera_state.eff_loca);
        hud_kv4_f(_C, _O, _M, _A, camera_state.eff_coma);
        hud_kv_f(_M, _T, _F, camera_state.eff_mtf_softness);

        // Line 3: Glass Prescription, Coating, Glare, Emulsion & Shutter
        print_line();
        text.fg_col = vec4(0.86, 0.98, 0.72, 1.0);
        hud_print_design_tag(camera_state.eff_lens_design);
        hud_c2(_space, _space); hud_c4(_C, _O, _A, _T); print_char(_space);
        print_int(int(round(camera_state.eff_coating_nm)));
        hud_c2(_n, _m);
        hud_kv4_f(_G, _H, _S, _T, camera_state.eff_lens_ghosts);
        hud_kv4_f(_D, _I, _F, _F, camera_state.eff_glare_diff);
        hud_kv4_f(_D, _U, _S, _T, camera_state.eff_pupil_dust);
        hud_kv_f(_H, _A, _L, camera_state.eff_halation);
        hud_kv_f(_G, _R, _N, camera_state.eff_film_grain);
        hud_kv_f(_D, _S, _T, camera_state.eff_distortion);
        hud_c4(_space, _space, _R, _S); print_char(_space);
        text.fp_precision = 1;
        print_float(camera_state.eff_rolling_shutter);
        hud_c2(_m, _s);
    }

    end_text(srgb);
}

#endif // INCLUDE_POST_PROCESSING_CAMERA_HUD
