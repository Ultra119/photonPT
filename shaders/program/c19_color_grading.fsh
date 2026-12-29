/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/c19_color_grading:
  Apply bloom, color grading and tone mapping then convert to rec. 709

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec3 scene_color;

/* RENDERTARGETS: 0 */

in vec2 uv;

#if GRADE_WHITE_BALANCE != 6500 || defined WORLD_OVERWORLD
flat in mat3 white_balance_matrix;
#endif

// ------------
//   Uniforms
// ------------

uniform sampler2D colortex0; // bloom tiles
uniform sampler2D colortex3; // fog transmittance
uniform sampler2D colortex5; // scene color
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE && defined BLOOM
uniform sampler2D colortex7;  // Half-res 3D Snell Multi-Element Lens Flare + Off-Screen Glare
uniform sampler2D colortex13; // 512x512 FFT wave-optics glare + lens dirt
#endif

uniform float aspectRatio;
uniform float blindness;
uniform float darknessFactor;
uniform float frameTimeCounter;

uniform float biome_cave;
uniform float time_noon;
uniform float eye_skylight;

uniform vec2 view_pixel_size;

#include "/include/post_processing/camera_state.glsl"
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE && defined BLOOM
#include "/include/post_processing/fft_glare_common.glsl"
#endif
#include "/include/post_processing/tonemap_operators.glsl"
#include "/include/utility/bicubic.glsl"
#include "/include/utility/color.glsl"

#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE && defined BLOOM
vec4 get_fft_glare(out vec2 sub_scale, out vec2 half_px) {
    ivec2 full_res = textureSize(colortex13, 0);
    int act_w = max(int(fft_glare.active_w), 16);
    int act_h = max(int(fft_glare.active_h), 16);
    sub_scale = vec2(float(act_w), float(act_h)) / vec2(full_res);
    half_px = 0.5 / vec2(full_res);
    vec2 uv_glare = clamp(uv * sub_scale, half_px, sub_scale - half_px);
    return max0(bicubic_filter(colortex13, uv_glare));
}

// Sample smooth convolved FFT glare field with lens-preset-controlled defocus
// disc radius (blur_amt in [0..1]: crisp uncoated street ghosts -> silky cinema orbs).
vec3 sample_smooth_ghost(vec2 g_uv, vec2 sub_scale, vec2 half_px, float exposure, float blur_amt) {
    if (any(lessThan(g_uv, vec2(0.02))) || any(greaterThan(g_uv, vec2(0.98)))) {
        return vec3(0.0);
    }
    vec2 base_tex = g_uv * sub_scale;
    vec4 g;
    if (blur_amt > 0.05) {
        float r_uv = 0.024 * blur_amt;
        vec2 disc_r = vec2(r_uv / max(aspectRatio, 0.5), r_uv) * sub_scale;
        g = 0.28 * max0(textureLod(colortex13, clamp(base_tex, half_px, sub_scale - half_px), 0.0))
          + 0.18 * max0(textureLod(colortex13, clamp(base_tex + vec2( disc_r.x,  disc_r.y), half_px, sub_scale - half_px), 0.0))
          + 0.18 * max0(textureLod(colortex13, clamp(base_tex + vec2(-disc_r.x,  disc_r.y), half_px, sub_scale - half_px), 0.0))
          + 0.18 * max0(textureLod(colortex13, clamp(base_tex + vec2( disc_r.x, -disc_r.y), half_px, sub_scale - half_px), 0.0))
          + 0.18 * max0(textureLod(colortex13, clamp(base_tex + vec2(-disc_r.x, -disc_r.y), half_px, sub_scale - half_px), 0.0));
    } else {
        g = max0(textureLod(colortex13, clamp(base_tex, half_px, sub_scale - half_px), 0.0));
    }
    vec3 rad = g.rgb * rcp(max(g.a, 0.02));

    float luma_ev = dot(rad, luminance_weights_rec2020) * exposure;
    const float knee_start = 1.50;
    const float knee_width = 1.35;
    float excess = max0(luma_ev - knee_start);
    float soft = (excess * excess) / (excess + knee_width);
    float capped = min(soft, 10.0 + 2.5 * log2(1.0 + max0(soft - 10.0)));
    float gain = (luma_ev > 1e-4) ? (capped / luma_ev) : 0.0;

    float edge_r = length(g_uv - 0.5) * 2.0;
    float edge_fade = pow(clamp01(1.0 - edge_r * 0.92), 1.5);
    return rad * (gain * edge_fade);
}

vec3 sample_chromatic_ghost_smooth(
    vec2 base_uv,
    float scale,
    float ca_shift,
    vec3 coating_tint,
    vec2 sub_scale,
    vec2 half_px,
    float exposure,
    float blur_amt
) {
    vec2 d = base_uv - 0.5;
    float r = sample_smooth_ghost(0.5 + d * (scale * (1.0 + ca_shift)), sub_scale, half_px, exposure, blur_amt).r;
    float g = sample_smooth_ghost(0.5 + d * scale,                      sub_scale, half_px, exposure, blur_amt).g;
    float b = sample_smooth_ghost(0.5 + d * (scale * (1.0 - ca_shift)), sub_scale, half_px, exposure, blur_amt).b;
    return vec3(r, g, b) * coating_tint;
}

vec3 get_snell_lens_flare() {
    ivec2 full_res = textureSize(colortex7, 0);
    ivec2 half_res = max(full_res >> 1, ivec2(1));
    vec2 sub_scale = vec2(half_res) / vec2(full_res);
    vec2 half_px = 0.5 / vec2(full_res);
    vec2 uv_c = clamp(uv * sub_scale, half_px, sub_scale - half_px);

    // Subtle 5-tap solar-disc optical defocus (2.5..4.5 full-res px radius)
    // softens caustic fold edges authentically like real finite-angular-size light!
    float blur_r = mix(1.4, 2.8, clamp01(camera_state.eff_ghost_blur));
    vec2 off = (blur_r / vec2(full_res));
    vec3 c0 = max0(textureLod(colortex7, uv_c, 0.0).rgb);
    vec3 c1 = max0(textureLod(colortex7, clamp(uv_c + vec2( off.x,  off.y), half_px, sub_scale - half_px), 0.0).rgb);
    vec3 c2 = max0(textureLod(colortex7, clamp(uv_c + vec2(-off.x,  off.y), half_px, sub_scale - half_px), 0.0).rgb);
    vec3 c3 = max0(textureLod(colortex7, clamp(uv_c + vec2( off.x, -off.y), half_px, sub_scale - half_px), 0.0).rgb);
    vec3 c4 = max0(textureLod(colortex7, clamp(uv_c + vec2(-off.x, -off.y), half_px, sub_scale - half_px), 0.0).rgb);
    return 0.32 * c0 + 0.17 * (c1 + c2 + c3 + c4);
}

// Soft wide internal diffuse halo (22% ambient supplement for extended area
// sources like lava lakes & sunlit windows) + horizontal anamorphic streak.
// Discrete multi-element ghosts are now 100% physically ray-traced via 3D Snell
// glass prescriptions in composite5_h..j -> colortex7!
vec3 eval_ambient_internal_halo(vec2 base_uv, vec2 sub_scale, vec2 half_px, float exposure) {
    float ghost_str = clamp(camera_state.eff_lens_ghosts, 0.0, 2.5);
    if (ghost_str <= 1e-4) {
        return vec3(0.0);
    }

    float ca_mul = clamp(camera_state.eff_ghost_ca, 0.5, 3.0);
    float blur_amt = max(clamp01(camera_state.eff_ghost_blur), 0.55);
    float warmth = clamp(camera_state.eff_coating_warmth, -1.0, 1.0);
    vec3 coat_shift = (warmth >= 0.0)
        ? mix(vec3(1.0), vec3(1.22, 0.98, 0.72), warmth)
        : mix(vec3(1.0), vec3(0.72, 0.96, 1.32), -warmth);

    // Soft diffuse wide internal veil for extended area emitters
    vec3 halo = 0.22 * sample_chromatic_ghost_smooth(
        base_uv, -0.62, 0.045 * ca_mul, vec3(0.95, 1.00, 1.08), sub_scale, half_px, exposure, blur_amt
    );

    // Physically circular chromatic lens-barrel halo ring (22% subtle ambient ring)
    vec2 aspect_vec = vec2(max(aspectRatio, 0.25), 1.0);
    vec2 axis_phys = (0.5 - base_uv) * aspect_vec;
    float axis_len = length(axis_phys);
    if (axis_len > 1e-4) {
        const float ring_r = 0.44;
        vec2 halo_dir_uv = (axis_phys / axis_len) / aspect_vec;
        vec2 halo_uv = base_uv + halo_dir_uv * ring_r;
        float ring_w = pow(clamp01(1.0 - abs(axis_len - ring_r) * 3.8), 2.4);
        if (ring_w > 1e-3) {
            float h_ca = 0.015 * ca_mul;
            vec3 h_rgb = vec3(
                sample_smooth_ghost(halo_uv + halo_dir_uv * h_ca, sub_scale, half_px, exposure, blur_amt * 0.85).r,
                sample_smooth_ghost(halo_uv,                      sub_scale, half_px, exposure, blur_amt * 0.85).g,
                sample_smooth_ghost(halo_uv - halo_dir_uv * h_ca, sub_scale, half_px, exposure, blur_amt * 0.85).b
            );
            halo += 0.14 * ring_w * h_rgb * vec3(0.95, 1.00, 1.12);
        }
    }

    // Classic horizontal anamorphic streak flare when anamorphic squeeze > 1.0
    float anam = clamp(camera_state.anamorphic_ratio, 1.0, 2.0);
    if (anam > 1.05) {
        float anam_w = clamp01((anam - 1.0) * 1.25);
        vec3 streak = 0.35 * sample_smooth_ghost(vec2(1.0 - base_uv.x, base_uv.y), sub_scale, half_px, exposure, 0.25)
                    + 0.25 * sample_smooth_ghost(vec2(0.5 + (base_uv.x - 0.5) * 0.35, base_uv.y), sub_scale, half_px, exposure, 0.35);
        halo += anam_w * streak * vec3(0.55, 0.90, 1.45);
    }

    float center_r = length(base_uv - 0.5) * 2.0;
    float radial_mod = smoothstep(0.05, 0.24, center_r) * (1.0 - 0.30 * smoothstep(0.85, 1.35, center_r));
    return halo * coat_shift * (0.042 * ghost_str * radial_mod);
}
#endif

vec3 get_bloom() {
    // Upsample last bloom tile. 

    vec2 pad_amount = 6.0 * view_pixel_size;
    vec2 uv_src = clamp(uv, pad_amount, 1.0 - pad_amount) * 0.5;

    return BLOOM_UPSAMPLING_FILTER(colortex0, uv_src).rgb;
}

// Color grading

vec3 gain(vec3 x, float k) {
    vec3 a = 0.5 * pow(2.0 * mix(x, 1.0 - x, step(0.5, x)), vec3(k));
    return mix(a, 1.0 - a, step(0.5, x));
}

// Color grading applied before tone mapping
// rgb := color in acescg [0, inf]
vec3 grade_input(vec3 rgb) {
    float brightness = 0.83 * GRADE_BRIGHTNESS;
    float contrast = 1.00 * GRADE_CONTRAST;
    float saturation = 0.98 * GRADE_SATURATION;

    // Brightness
    rgb *= brightness;

    // Contrast
    const float log_midpoint = log2(0.18);
    rgb = log2(rgb + eps);
    rgb = contrast * (rgb - log_midpoint) + log_midpoint;
    rgb = max0(exp2(rgb) - eps);

    // Saturation
    float lum = dot(rgb, luminance_weights);
    rgb = max0(mix(vec3(lum), rgb, saturation));

    // White balance (pre-baked Rec.2020 Bradford adaptation matrix)
#if GRADE_WHITE_BALANCE != 6500 || defined WORLD_OVERWORLD
    rgb = rgb * white_balance_matrix;
#endif

    rgb = max0(rgb);

    return rgb;
}

// Color grading applied after tone mapping
// rgb := color in linear rec.709 [0, 1]
vec3 grade_output(vec3 rgb) {
    // Convert to roughly perceptual RGB for color grading
    rgb = sqrt(rgb);

    // HSL color grading inspired by Tech's color grading setup in Lux Shaders

    const float orange_sat_boost = GRADE_ORANGE_SAT_BOOST;
    const float teal_sat_boost = GRADE_TEAL_SAT_BOOST;
    const float green_sat_boost = GRADE_GREEN_SAT_BOOST;
    const float green_hue_shift = GRADE_GREEN_HUE_SHIFT / 360.0;

    vec3 hsl = rgb_to_hsl(rgb);

    // Oranges
    float orange = isolate_hue(hsl, 30.0, 20.0);
    hsl.y *= 1.0 + orange_sat_boost * orange;

    // Teals
    float teal = isolate_hue(hsl, 210.0, 20.0);
    hsl.y *= 1.0 + teal_sat_boost * teal;

    // Greens
    float green = isolate_hue(hsl, 90.0, 44.0);
    hsl.x += green_hue_shift * green;
    hsl.y *= 1.0 + green_sat_boost * green;

    rgb = hsl_to_rgb(hsl);

    rgb = gain(rgb, 1.05);

    return sqr(rgb);
}

#if POSTFX_MODE == POSTFX_MODE_MOVIE
// Soft per-tap halation highlight extractor (prevents a tiny 48,000-nit solar
// disc from stamping discrete square/diamond tap silhouettes at any FOV!).
float halation_tap_excess(vec2 sample_uv, float exposure) {
    vec3 c = max0(textureLod(colortex5, clamp01(sample_uv), 0.0).rgb);
    float ev = dot(c, luminance_weights_rec2020) * exposure;
    const float thresh = 1.35;
    float ex = max0(ev - thresh);
    float soft = (ex * ex) / (ex + 1.8);
    return min(soft, 4.5 + 1.2 * log2(1.0 + max0(soft - 4.5)));
}

// Physical 35mm film emulsion halation: intense light passes through the film
// layers, reflects off the acetate backing at a shallow grazing angle, and
// re-exposes primarily the red-sensitive emulsion around high-contrast bright
// edges (torches, lava, sun edges, lanterns).
vec3 compute_film_halation(
    vec2 uv_coord,
    vec3 center_rgb,
    vec3 wide_glare_rgb,
    float exposure
) {
    float str = clamp(camera_state.eff_halation, 0.0, 2.5);
    if (str <= 1e-4) {
        return vec3(0.0);
    }

    // Smooth 12-tap concentric circular kernel (6 taps @ 2.0 px + 6 taps @ 4.2 px,
    // rotated 30 deg) with per-tap soft compression -> 100% circular, zero square
    // stamping even on a small 5 px sun disc at wide FOV!
    vec2 px = view_pixel_size;
    float inner = (
        halation_tap_excess(uv_coord + px * vec2( 2.000,  0.000), exposure) +
        halation_tap_excess(uv_coord + px * vec2( 1.000,  1.732), exposure) +
        halation_tap_excess(uv_coord + px * vec2(-1.000,  1.732), exposure) +
        halation_tap_excess(uv_coord + px * vec2(-2.000,  0.000), exposure) +
        halation_tap_excess(uv_coord + px * vec2(-1.000, -1.732), exposure) +
        halation_tap_excess(uv_coord + px * vec2( 1.000, -1.732), exposure)
    ) * (1.0 / 6.0);

    float outer = (
        halation_tap_excess(uv_coord + px * vec2( 3.637,  2.100), exposure) +
        halation_tap_excess(uv_coord + px * vec2( 0.000,  4.200), exposure) +
        halation_tap_excess(uv_coord + px * vec2(-3.637,  2.100), exposure) +
        halation_tap_excess(uv_coord + px * vec2(-3.637, -2.100), exposure) +
        halation_tap_excess(uv_coord + px * vec2( 0.000, -4.200), exposure) +
        halation_tap_excess(uv_coord + px * vec2( 3.637, -2.100), exposure)
    ) * (1.0 / 6.0);

    // Broad emulsion wing sourced cleanly from the smooth wide optical glare field
    float wide_ev = dot(max0(wide_glare_rgb), luminance_weights_rec2020) * exposure;
    float wide_ex = max0(wide_ev - 1.15);
    float wide_soft = min((wide_ex * wide_ex) / (wide_ex + 1.8), 4.5);

    float local_excess = 0.42 * inner + 0.38 * outer + 0.35 * wide_soft;
    float center_ev = dot(max0(center_rgb), luminance_weights_rec2020) * exposure;

    // Favor edge spill (dark neighbor beside bright emitter) while keeping a
    // subtle warm emulsion glow around bright cores
    float edge_factor = mix(0.25, 1.0, clamp01((local_excess + 1.35 - center_ev * 0.70) / max(local_excess + 1.35, 0.25)));
    float halation_energy = (local_excess / max(exposure, 0.05)) * edge_factor;

    // Kodak Vision3 / CineStill spectral emulsion backing reflection (deep red-orange)
    const vec3 halation_spectrum = vec3(1.00, 0.22, 0.035);
    return halation_spectrum * (halation_energy * 0.048 * str);
}
#endif

float vignette(vec2 uv) {
    float darkness_pulse = 1.0 - dampen(abs(cos(2.0 * frameTimeCounter)));
    float extra_dark = 0.1 * biome_cave + 0.3 * blindness
        + 0.2 * darkness_pulse * darknessFactor;

#if POSTFX_MODE == POSTFX_MODE_MOVIE
    // True optical lens vignetting:
    //   1. Natural cos^4(theta) illumination falloff: tan(theta) = r_sensor / f
    //   2. Mechanical barrel vignetting stronger at wide apertures (f/1.4..f/2.8)
    float sensor_h = clamp(camera_state.sensor_height_mm, 12.0, 80.0);
    float focal_mm = clamp(camera_state.focal_length_mm, 8.0, 400.0);
    float f_stop = clamp(camera_state.f_stop, 1.0, 22.0);

    vec2 sensor_pos = (uv - 0.5) * vec2(sensor_h * aspectRatio, sensor_h);
    float tan_theta_sq = dot(sensor_pos, sensor_pos) * rcp(focal_mm * focal_mm);
    // Moderated physical cos^4 falloff (modern retrofocus cinema primes are
    // ~cos^2.8..cos^3.5 rather than raw pinhole cos^4 at ultra-wide 17mm)
    float cos2 = rcp(1.0 + 0.45 * tan_theta_sq);
    float natural_falloff = pow(cos2, 1.6 * VIGNETTE_INTENSITY);

    // Mechanical barrel clipping fades cleanly as aperture stops down (f/1.4 -> f/5.6)
    float wide_open = 1.0 - smoothstep(1.4, 5.6, f_stop);
    vec2 norm_d = (uv - 0.5) * vec2(aspectRatio, 1.0) * 2.0;
    float mech = exp(-0.14 * wide_open * VIGNETTE_INTENSITY * dot(norm_d, norm_d));

    float optical_vig = natural_falloff * mech;
    if (extra_dark > 1e-4) {
        float r2 = dot((uv - 0.5) * 2.0, (uv - 0.5) * 2.0);
        optical_vig *= pow(clamp01(1.0 - 0.38 * r2), extra_dark * 2.5);
    }
    return clamp01(optical_vig);
#else
    // Upgraded smooth radial optical falloff (replaces boxy rectangular corners)
    vec2 d = (uv - 0.5) * vec2(mix(1.0, aspectRatio, 0.5), 1.0) * 2.0;
    float r2 = dot(d, d);
    float power = 0.22 * VIGNETTE_INTENSITY + extra_dark * 1.4;
    return clamp01(pow(rcp(1.0 + 0.55 * r2), power * 1.8));
#endif
}

void main() {
    ivec2 texel = ivec2(gl_FragCoord.xy);

    vec3 raw_center = texelFetch(colortex5, texel, 0).rgb;
    scene_color = raw_center;

    float exposure = camera_get_exposure();
    vec3 wide_glare_rad = vec3(0.0);

#ifdef BLOOM
#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE
    vec2 sub_scale, half_px;
    vec4 fft_g = get_fft_glare(sub_scale, half_px);
    float veil_mix = clamp01(fft_g.a);
    wide_glare_rad = fft_g.rgb * rcp(max(veil_mix, 0.02));
    vec3 snell_flare = get_snell_lens_flare();
    vec3 ambient_halo = eval_ambient_internal_halo(uv, sub_scale, half_px, exposure);
    scene_color = scene_color * (1.0 - veil_mix) + fft_g.rgb + snell_flare + ambient_halo;

#ifdef BLOOMY_FOG
    float fog_transmittance = texture(colortex3, uv * taau_render_scale).x;
    scene_color = mix(
        wide_glare_rad,
        scene_color,
        pow(fog_transmittance, BLOOMY_FOG_INTENSITY)
    );
#endif
#else
    vec3 bloom = get_bloom();
    wide_glare_rad = bloom;
    float bloom_intensity = 0.12 * BLOOM_INTENSITY;

    scene_color = mix(scene_color, bloom, bloom_intensity);

#ifdef BLOOMY_FOG
    float fog_transmittance = texture(colortex3, uv * taau_render_scale).x;
    scene_color = mix(
        bloom,
        scene_color,
        pow(fog_transmittance, BLOOMY_FOG_INTENSITY)
    );
#endif
#endif
#endif

#if POSTFX_MODE == POSTFX_MODE_MOVIE
    scene_color += compute_film_halation(uv, raw_center, wide_glare_rad, exposure);
#endif

    scene_color *= exposure;

#ifdef VIGNETTE
    scene_color *= vignette(uv);
#endif

    scene_color = grade_input(scene_color);

    scene_color = tonemap(scene_color);

    scene_color = clamp01(scene_color * working_to_display_color);
    scene_color = grade_output(scene_color);

#if 0 // Tonemap plot
	const float scale = 2.0;
	vec2 uv_scaled = uv * scale * vec2(1.0, 1.0 / aspectRatio);
	float x = uv_scaled.x;
	float y = tonemap(vec3(x)).x;

	if (abs(uv_scaled.x - 1.0) < 0.001 * scale) scene_color = vec3(1.0, 0.0, 0.0);
	if (abs(uv_scaled.y - 1.0) < 0.001 * scale) scene_color = vec3(1.0, 0.0, 0.0);
	if (abs(uv_scaled.y - y) < 0.001 * scale) scene_color = vec3(1.0);
#endif
}
