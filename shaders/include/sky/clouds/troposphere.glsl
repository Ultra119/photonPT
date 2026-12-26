#if !defined INCLUDE_SKY_CLOUDS_TROPOSPHERE
#define INCLUDE_SKY_CLOUDS_TROPOSPHERE

// Physically based volumetric cloud path tracer:
//   - Primary raymarch: exact Nubis, Cubed (pmndrs/clouds + VoxelCloudSampler.cg)
//     with conservative analytical empty-space skipping and exact transmittance.
//   - Multiple scattering: Progressive Wiscombe Delta-M cached volumetric path tracing
//     (CLOUDS_PT_BOUNCES explicit orders: exact Mie bounce 0, reduced-extinction bounces 1..N-1)
//     closed cleanly into the two-cascade 3D World-Space Radiance Cache (cloud_scatter.csh).
//   - Sky map (PROGRAM_DEFERRED0): noise-free single-frame cache evaluator for reflections & SH.

#ifndef CLOUDS_PT_BOUNCES
#define CLOUDS_PT_BOUNCES 2
#endif

#include "/include/lighting/cloud_shadow_projection.glsl"
#include "/include/sky/clouds/common.glsl"
#include "/include/sky/clouds/density.glsl"
#include "/include/sky/clouds/parameters.glsl"
#include "/include/sky/clouds/scatter_clipmap.glsl"
#include "/include/sky/clouds/upper_density.glsl"

const float cloud_albedo = 0.9999;
const vec3 cloud_ground_albedo = vec3(0.19, 0.20, 0.17);
const float cloud_skin_step = 28.0;
const float cloud_deep_growth = 1.65;
// Exact similarity transport scale matching cloud_scatter.csh (SCATTER_G = 0.60):
// (1 - g_eff) / (1 - SCATTER_G) = (1 - 0.8903) / (1 - 0.60) = 0.27425
const float cloud_scatter_transport_scale = 0.27425;

// Low-VGPR 8-tap clamped trilinear fetch from packed 96x96x24 fine radiance cache inside 128x128x72
// (Iris creates custom image.* samplers with GL_NEAREST).
//   z in [0..23]  -> field  (x: beam, y: multi_sun, z: sky_zen, w: water)
//   z in [24..47] -> moment (xyz: solar_flux [world x,z,y], w: sky_flux_y)
//   z in [48..71] -> sky_h  (x: sky_fwd, y: sky_back)
void sample_fine_light_volume(vec3 uv, out vec4 field, out vec4 flux, out vec2 sky_h) {
#ifdef CLOUD_HAS_LIGHT_VOLUME
    vec3 p = vec3(
        clamp(uv.xy, 0.0, 1.0) * float(CLOUD_FINE_SIZE.x) - 0.5,
        clamp(uv.z, 0.0, 1.0) * float(CLOUD_FINE_SIZE.z) - 0.5
    );
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(CLOUD_FINE_SIZE.x - 1));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(CLOUD_FINE_SIZE.y - 1));
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(CLOUD_FINE_SIZE.z - 1));

    vec4 s0 = mix(
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, z01.x), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, z01.x), 0), f.x),
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, z01.x), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, z01.x), 0), f.x),
        f.y
    );
    vec4 s1 = mix(
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, z01.y), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, z01.y), 0), f.x),
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, z01.y), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, z01.y), 0), f.x),
        f.y
    );
    field = mix(s0, s1, f.z);
    if (field.a <= 1e-5) {
        flux = vec4(0.0);
        sky_h = vec2(0.0);
        return;
    }

    ivec2 mz01 = z01 + CLOUD_MOMENT_Z_OFFSET;
    vec4 m0 = mix(
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, mz01.x), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, mz01.x), 0), f.x),
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, mz01.x), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, mz01.x), 0), f.x),
        f.y
    );
    vec4 m1 = mix(
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, mz01.y), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, mz01.y), 0), f.x),
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, mz01.y), 0),
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, mz01.y), 0), f.x),
        f.y
    );
    flux = mix(m0, m1, f.z);

    ivec2 sz01 = z01 + CLOUD_SKY_H_Z_OFFSET;
    vec2 h0 = mix(
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, sz01.x), 0).xy,
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, sz01.x), 0).xy, f.x),
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, sz01.x), 0).xy,
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, sz01.x), 0).xy, f.x),
        f.y
    );
    vec2 h1 = mix(
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, sz01.y), 0).xy,
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, sz01.y), 0).xy, f.x),
        mix(texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, sz01.y), 0).xy,
            texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, sz01.y), 0).xy, f.x),
        f.y
    );
    sky_h = mix(h0, h1, f.z);
#else
    field = vec4(0.5, 0.0, 0.35, 1.0);
    flux = vec4(0.0);
    sky_h = vec2(0.08, 0.07);
#endif
}

// Directional physical multi-order fallback beyond the 40 km coarse radiance cache.
// Returns vec4(multi_sun, sky_zen, sky_fwd, sky_back).
vec4 cloud_horizon_incident_fallback(
    float h_m,
    float scatter_depth_m,
    vec3 light,
    vec3 dir,
    float sun_tau,
    float view_solar_side,
    float overcast
) {
    float hf = clamp(h_m / max(scatter_depth_m, 1.0), 0.0, 1.0);
    float sky_total = mix(0.48, 0.88, pow(hf, 0.68));

    float cos_t = dot(dir, light);
    const float g = 0.45;
    float ms_phase = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cos_t, 0.10), 1.5);
    float tau_sim = sun_tau * (cloud_scatter_transport_scale * 0.80);
    float low_ord = exp(-0.46 * tau_sim) * ms_phase;
    float high_ord = 0.36 * exp(-0.16 * tau_sim) + 0.64 * mix(0.52, 0.96, pow(hf, 0.55));
    float mu_s = max0(light.y);
    float sun_elev = mix(0.54, 1.34, pow(mu_s, 0.72));
    float fwd_mix = mix(0.48, 0.20, smoothstep(0.08, 0.55, mu_s));
    float multi_fb = 1.28 * mix(0.58, 1.00, pow(hf, 0.75)) * mix(high_ord, low_ord, fwd_mix) * sun_elev;

    float light_above = smoothstep(-0.02, 0.08, light.y);
    float sun_open = mix(1.0, exp(-0.28 * sun_tau), light_above);
    float confined = max(overcast, (1.0 - sun_open) * 0.65);
    float w_zen = mix(0.50, 0.86, confined);
    float f_fwd = clamp01(mix(0.18, 0.92, view_solar_side) * mix(0.55, 1.0, sun_open));
    float w_h = 1.0 - w_zen;
    return vec4(multi_fb, sky_total * w_zen, sky_total * w_h * f_fwd, sky_total * w_h * (1.0 - f_fwd));
}

// Anti-aliased solar optical depth with exact Delta-M reduced extinction scaling (ext_scale).
float cloud_sun_depth(
    vec3 pos,
    vec3 dir,
    float jitter,
    float cam_dist,
    float view_trans,
    float ext_scale,
    vec3 zone_hft,
    vec4 cb_cache
) {
#if defined PROGRAM_DEFERRED0
    const int count = 4;
    const float growth = 2.05;
    const float init_k = (growth - 1.0) / (pow(growth, float(count)) - 1.0);
#else
    const int base_count = clamp(CLOUDS_VOLUMETRIC_LIGHTING_STEPS + 2, 6, 10);
    bool coarse_sun = (cam_dist > 14000.0) || (view_trans < 0.30);
    int count = coarse_sun ? min(base_count, 6) : base_count;
    float growth = coarse_sun ? 1.65 : 1.62;
    float init_k = (growth - 1.0) / (pow(growth, float(count)) - 1.0);
#endif
    float depth_max = troposphere_scatter_depth();
    float ext_eff = troposphere_extinction() * ext_scale;
    float height = troposphere_height(pos);
    // Curved-Earth local solar elevation at pos (accounts for +/-1 deg drop/rise over +/-100 km)
    vec3 planet_pos = pos + vec3(0.0, troposphere_bottom(), 0.0);
    float mu_local = dot(planet_pos, dir) * inversesqrt(dot(planet_pos, planet_pos));
    float vertical = mu_local >= 0.0 ? max(depth_max - height, 0.0) : height;
    if (vertical <= 1.0) return 0.0;

    float low_sun = 1.0 - smoothstep(0.04, 0.32, abs(mu_local));
    float total_limit = min(vertical / max(abs(mu_local), 0.01), mix(5200.0, 20000.0, low_sun));
    float near_limit = min(total_limit, 5200.0);
    float ds = near_limit * init_k;
    float t = 0.0;
    float depth = 0.0;
    float far_sun = smoothstep(18000.0, 34000.0, cam_dist);
    float j_w = mix(1.0, 0.0, far_sun);
    float inv_ext = 1.0 / max(ext_eff, 1e-4);
    float max_depth = ((cam_dist < 20000.0) ? 6.5 : 8.5) * inv_ext;

    for (int i = 0; i < count && depth < max_depth; ++i) {
        float dist = t + ds * mix(0.5, jitter, j_w);
        vec3 p = pos + dir * dist;
        float tap_dist = (i == 0 && cam_dist < 9000.0 && view_trans >= 0.30)
            ? (cam_dist + dist)
            : -(cam_dist + dist);
        depth += ds * sample_cloud_sun_density_cached(p, tap_dist, zone_hft, cb_cache);
        t += ds;
        ds *= growth;
        j_w *= 0.64;
    }
#if !defined PROGRAM_DEFERRED0
    if (total_limit > near_limit + 200.0 && depth < max_depth) {
        float rem = total_limit - near_limit;
        int far_taps = coarse_sun ? 2 : 3;
        float ds_far = rem / float(far_taps);
        for (int k = 0; k < far_taps && depth < max_depth; ++k) {
            float dist = near_limit + (float(k) + 0.5) * ds_far;
            depth += ds_far * sample_cloud_sun_macro_2d(pos + dir * dist);
        }
    }
#endif
    return depth * ext_eff;
}

vec3 cloud_ground_radiance(vec2 xz, vec3 light, vec3 irradiance) {
    float overcast = clouds_overcast_factor();
    float base_vis = mix(0.85, 0.20, overcast);
    float visibility = base_vis;
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
    if (light.y > 0.025) {
        vec3 ground = vec3(xz.x, 0.0, xz.y) / CLOUDS_SCALE;
        vec3 scene = gbufferModelViewInverse[3].xyz + ground;
        vec2 offset = transform(shadowModelView, scene).xy / cloud_shadow_extent;
        const float spread = 0.09;
        float sum = 0.0;
        float wsum = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec2 uv = project_cloud_shadow_offset(offset + vec2(dx, dy) * spread);
                float r2 = length_squared(uv * 2.0 - 1.0);
                if (r2 < 0.85) {
                    float w = 1.0 - smoothstep(0.55, 0.85, r2);
                    sum += textureLod(colortex8, uv, 0.0).x * w;
                    wsum += w;
                }
            }
        }
        float local_vis = wsum > 1e-4 ? (sum / wsum) : base_vis;
        visibility = mix(base_vis, local_vis, clamp01(wsum * 0.25));
    }
#endif
    vec3 direct_ground = irradiance * max0(light.y) * visibility;
    vec3 sky_ground = 0.5 * sky_color * mix(1.0, 0.42, overcast);
    return (cloud_ground_albedo / pi) * (sky_ground + direct_ground);
}

// Physical lower-troposphere Rayleigh/Mie airlight between cloud bounce point and ground
// (matches clouds_pt.comp pt_eval_environment without an extra atmosphere LUT fetch).
vec3 cloud_ground_with_airlight(
    vec3 ground_base,
    vec3 world_pos,
    vec3 down_dir,
    vec2 light_h,
    float curve_sky_scale
) {
    float alt_m = max(length(world_pos) - planet_radius, 100.0);
    float gnd_dist = clamp(alt_m / max(-down_dir.y, 0.14), 100.0, 26000.0);
    float min_alt;
    vec2 am = atmosphere_segment_airmass(world_pos, down_dir, gnd_dist, min_alt);
    vec3 air_tr = clamp01(exp(-air_extinction_coefficients * am.xyx));
#ifdef CLOUD_HAS_SKY_RADIANCE
    float hl = length(down_dir.xz);
    vec2 dh = (hl > 1e-4) ? (down_dir.xz / hl) : light_h;
    float f_fwd = smoothstep(-0.25, 0.25, dot(dh, light_h));
    vec3 air_sky = mix(cloud_sky_back, cloud_sky_fwd, f_fwd) * curve_sky_scale;
#else
    vec3 air_sky = (sky_color * (1.40 / tau)) * curve_sky_scale;
#endif
    return ground_base * air_tr + air_sky * (1.0 - air_tr);
}

// Evaluate exact physical sky radiance for a directional escaping bounce ray.
vec3 cloud_pt_eval_sky_dir(vec3 dir_out, vec2 light_h, float curve_sky_scale) {
#if defined ATMOSPHERE_SCATTERING_LUT && !defined PROGRAM_DEFERRED0
    vec3 sky_rad = atmosphere_scattering(
        dir_out, sun_color, sun_dir, moon_color, moon_dir, false
    );
    if (aurora_amount > 0.0) {
        sky_rad += aurora_amount * AURORA_CLOUD_LIGHTING
            * mix(aurora_colors[0], aurora_colors[1], 0.25) * rcp(tau);
    }
    return sky_rad * curve_sky_scale;
#elif defined CLOUD_HAS_SKY_RADIANCE
    float bz = dir_out.y * dir_out.y;
    float bh = 1.0 - bz;
    float hl = length(dir_out.xz);
    vec2 dh = (hl > 1e-4) ? (dir_out.xz / hl) : light_h;
    float bf = bh * smoothstep(-0.25, 0.25, dot(dh, light_h));
    float bb = bh - bf;
    return (bz * cloud_sky_zenith + bf * cloud_sky_fwd + bb * cloud_sky_back) * curve_sky_scale;
#else
    return (sky_color * (1.40 / tau)) * curve_sky_scale;
#endif
}

// Evaluate 3-lobe sky + ground-with-airlight ambient radiance from cache lobe weights (zen, fwd, back).
vec3 cloud_pt_eval_sky_lobes(vec3 sky_lobe, vec3 ground_air, float curve_sky_scale) {
    float gnd_p = max0(1.0 - (sky_lobe.x + sky_lobe.y + sky_lobe.z));
#ifdef CLOUD_HAS_SKY_RADIANCE
    vec3 sky_rad = (sky_lobe.x * cloud_sky_zenith
        + sky_lobe.y * cloud_sky_fwd
        + sky_lobe.z * cloud_sky_back) * curve_sky_scale;
#else
    vec3 sky_rad = (sky_lobe.x + sky_lobe.y + sky_lobe.z) * (sky_color * (1.40 / tau)) * curve_sky_scale;
#endif
    return sky_rad + gnd_p * ground_air;
}

// Sample the two-cascade 3D World-Space Radiance Cache for bounce >= N closure.
// Uses circular cascade transitions (Fine -> Coarse -> Horizon fallback) so no square
// box boundary can ever appear across uniform overcast or storm cloud decks.
void cloud_pt_sample_cache(
    vec3 pos,
    vec3 dir_b,
    vec2 fine_origin,
    vec2 coarse_origin,
    float scatter_depth_m,
    float z_pow,
    out float lv_sun,
    out vec3 lv_sky,
    out float lv_w
) {
    lv_sun = 0.0;
    lv_sky = vec3(0.0);
    lv_w = 0.0;
#ifdef CLOUD_HAS_LIGHT_VOLUME
    float h = troposphere_height(pos);
    vec2 world_xz = troposphere_world_xz(pos);
    float uz = cloud_height_to_u(h, scatter_depth_m, z_pow);

    vec2 fuv = (world_xz - fine_origin) / CLOUD_FINE_EXTENT + 0.5;
    float f_rad = length(fuv - 0.5);

    float f_sun = 0.0;
    vec3 f_sky = vec3(0.0);
    float f_w = 0.0;
    if (f_rad < 0.47) {
        vec4 ff, fm;
        vec2 f_sh;
        sample_fine_light_volume(vec3(fuv, uz), ff, fm, f_sh);
        if (ff.a < 0.0025) {
            vec4 ffu, fmu;
            vec2 fshu;
            sample_fine_light_volume(vec3(fuv, min(uz + 2.0 / float(CLOUD_FINE_SIZE.z), 1.0)), ffu, fmu, fshu);
            if (ffu.a > ff.a) { ff = ffu; fm = fmu; f_sh = fshu; }
        }
        if (ff.a > 1e-5) {
            float inv_a = 1.0 / ff.a;
            float sun_d = dot(dir_b.xzy, fm.xyz) * inv_a;
            f_sun = max0(ff.y * inv_a + sun_d * 0.72);
            vec3 sky_raw = max0(vec3(ff.z, f_sh.x, f_sh.y) * inv_a);
            float sky_sum = sky_raw.x + sky_raw.y + sky_raw.z;
            float sky_aniso = clamp(sky_sum + dir_b.y * fm.w * inv_a, 0.0, 1.0);
            f_sky = (sky_sum > 1e-5) ? (sky_raw * (sky_aniso / sky_sum)) : vec3(0.0);
            f_w = smoothstep(0.0, 0.005, ff.a);
        }
    }
    if (f_rad <= 0.36 && f_w > 0.995) {
        lv_sun = f_sun;
        lv_sky = f_sky;
        lv_w = f_w;
        return;
    }

    vec2 cuv = (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
    float c_rad = length(cuv - 0.5);
    float c_sun = 0.0;
    vec3 c_sky = vec3(0.0);
    float c_w = 0.0;
    if (c_rad < 0.48) {
        vec4 cf, cm;
        vec2 c_sh;
        sample_coarse_ssbo_trilinear(vec3(cuv, uz), cf, cm, c_sh);
        if (cf.a < 0.0025) {
            vec4 cfu, cmu;
            vec2 cshu;
            sample_coarse_ssbo_trilinear(vec3(cuv, min(uz + 1.5 / float(CLOUD_COARSE_SIZE.z), 1.0)), cfu, cmu, cshu);
            if (cfu.a > cf.a) { cf = cfu; cm = cmu; c_sh = cshu; }
        }
        if (cf.a > 1e-5) {
            float inv_a = 1.0 / cf.a;
            float sun_d = dot(dir_b.xzy, cm.xyz) * inv_a;
            c_sun = max0(cf.y * inv_a + sun_d * 0.72);
            vec3 sky_raw = max0(vec3(cf.z, c_sh.x, c_sh.y) * inv_a);
            float sky_sum = sky_raw.x + sky_raw.y + sky_raw.z;
            float sky_aniso = clamp(sky_sum + dir_b.y * cm.w * inv_a, 0.0, 1.0);
            c_sky = (sky_sum > 1e-5) ? (sky_raw * (sky_aniso / sky_sum)) : vec3(0.0);
            c_w = smoothstep(0.0, 0.005, cf.a) * (1.0 - smoothstep(0.36, 0.48, c_rad));
        }
    }

    if (f_rad < 0.47) {
        float t_fc = smoothstep(0.36, 0.47, f_rad);
        lv_sun = mix(f_sun, c_sun, t_fc);
        lv_sky = mix(f_sky, c_sky, t_fc);
        lv_w = mix(f_w, c_w, t_fc);
    } else {
        lv_sun = c_sun;
        lv_sky = c_sky;
        lv_w = c_w;
    }
#endif
}

// Close remaining path throughput `thru` into the 3D radiance cache (or horizon fallback beyond 20 km).
void cloud_pt_close_cache(
    vec3 pos,
    vec3 dir_b,
    float thru,
    float sun_tau_ref,
    vec3 light,
    float view_solar_side,
    float overcast,
    vec2 fine_origin,
    vec2 coarse_origin,
    float scatter_depth_m,
    float z_pow,
    vec3 ground_air,
    float curve_sky_scale,
    inout float lv_sun,
    inout float local_sun,
    inout vec3 ambient_rad
) {
    float cache_sun;
    vec3 cache_sky;
    float lv_w;
    cloud_pt_sample_cache(pos, dir_b, fine_origin, coarse_origin, scatter_depth_m, z_pow, cache_sun, cache_sky, lv_w);
    float lv_use = (lv_w > 0.995) ? 1.0 : lv_w;
    vec4 fb = (lv_use < 1.0)
        ? cloud_horizon_incident_fallback(troposphere_height(pos), scatter_depth_m, light, dir_b, sun_tau_ref, view_solar_side, overcast)
        : vec4(0.0);
    lv_sun += thru * (cache_sun * lv_use) * isotropic_phase;
    local_sun += thru * (fb.x * (1.0 - lv_use)) * isotropic_phase;
    vec3 sky_lobe = mix(fb.yzw, cache_sky, lv_use);
    ambient_rad += thru * cloud_pt_eval_sky_lobes(sky_lobe, ground_air, curve_sky_scale);
}

#if defined PROGRAM_DEFERRED0
// Compact, noise-free single-frame cache evaluator for the 192x108 omnidirectional sky map
// (used for water/glossy reflections & hemisphere ambient SH without temporal accumulation).
CloudsResult draw_troposphere_clouds(
    vec3 eye,
    vec3 dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
    if (clouds_params.low_shape.y <= 0.001
        && clouds_params.convection.z <= 0.001
        && clouds_params.convection.y <= 0.02) {
        return clouds_not_hit;
    }
    vec2 interval = troposphere_view_interval(eye, dir);
    float span = min(interval.y - interval.x, CLOUDS_VOLUMETRIC_DISTANCE);
    if (distance_to_terrain >= 0.0) span = min(span, distance_to_terrain - interval.x);
    if (span <= 0.0) return clouds_not_hit;

    float base_r = troposphere_bottom();
    float extinction = troposphere_extinction();
    vec3 origin = eye - vec3(0.0, base_r, 0.0) + dir * interval.x;

#ifdef CLOUD_HAS_LIGHT_VOLUME
    bool valid_state = cloud_state_origin.w > 0.5;
    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    vec2 coarse_origin = valid_state ? cloud_state_origin.xy : cloud_coarse_origin(cam_xz);
    vec2 fine_origin = valid_state ? cloud_state_fine.xy : cloud_fine_origin(cam_xz);
    float scatter_depth_m = valid_state ? max(cloud_state_origin.z, 200.0) : troposphere_scatter_depth();
    float z_pow = valid_state ? max(cloud_state_fine.z, 1.0) : cloud_z_power(scatter_depth_m);
#else
    vec2 coarse_origin = vec2(0.0);
    vec2 fine_origin = vec2(0.0);
    float scatter_depth_m = troposphere_scatter_depth();
    float z_pow = cloud_z_power(scatter_depth_m);
#endif

    float scale = clamp(450.0 + 0.22 * interval.x, 450.0, 6000.0);
    float growth = exp2(log2(1.0 + span / scale) / 16.0) - 1.0;
    float t = 0.0;
    float transmission = 1.0;
    float moment = 0.0;
    bool has_cb_global = (clouds_params.convection.y > 0.02);
    vec4 cb_cache = has_cb_global ? cloud_cb_cache_nearby(origin, 5600.0) : vec4(0.0);
    vec3 zone_hft = sample_cloud_zone_hft(origin);
    float cache_check_t = 0.0;

    for (int i = 0; i < 48 && t < span && transmission > 0.02; ++i) {
        float ds = min(max((scale + t) * growth, 72.0), span - t);
        if ((t - cache_check_t) > 2500.0) {
            vec3 cp = origin + dir * t;
            if (has_cb_global) cb_cache = cloud_cb_cache_nearby(cp, 5600.0);
            zone_hft = sample_cloud_zone_hft(cp);
            cache_check_t = t;
        }
        float sample_t = t + 0.5 * ds;
        vec3 pos = origin + dir * sample_t;
        if (!cloud_column_is_empty_cb(pos, cb_cache)) {
            float lh;
            float d = cloud_view_density_mode_cached(pos, sample_t, interval.x + sample_t, 0, zone_hft, cb_cache, lh);
            if (d > 0.0) {
                float st_t = exp(-extinction * d * ds);
                moment += transmission * (1.0 - st_t) * sample_t;
                transmission *= st_t;
            }
        }
        t += ds;
    }

    if (transmission >= 1.0) return clouds_not_hit;
    if (transmission < 0.025) {
        moment /= (1.0 - transmission);
        transmission = 0.0;
    }
    float opacity = 1.0 - transmission;
    float mean_t = moment / opacity;
    float apparent_distance = interval.x + mean_t;
    vec3 p_hit = origin + dir * mean_t;

    bool moonlit = sun_dir.y < -0.04;
    vec3 light = moonlit ? moon_dir : sun_dir;
    vec3 active_light_color = moonlit ? moon_color : sun_color;
    float light_hl = length(light.xz);
    vec2 light_h = (light_hl > 1e-4) ? (light.xz / light_hl) : vec2(1.0, 0.0);
    float dir_hl = length(dir.xz);
    vec2 dir_h = (dir_hl > 1e-4) ? (dir.xz / dir_hl) : light_h;
    float view_solar_side = 0.5 + 0.5 * dot(dir_h, light_h);
    float overcast = clouds_overcast_factor();

    vec3 hit = eye + dir * apparent_distance;
    float hit_mu = dot(hit, light) / max(length(hit), 1.0);
    vec3 incident = sunlight_color * active_light_color;
    vec3 direct_col = incident * atmosphere_transmittance(hit, light);
    float upper_trans = upper_cloud_sun_transmittance(hit, light);
    vec3 terrain_irrad = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    float twilight_w = 1.0 - smoothstep(0.03, 0.20, abs(light.y));
    float curve_sky_scale = clamp(exp(14.0 * (hit_mu - light.y) * twilight_w), 0.32, 1.65);
    vec3 ground_base = cloud_ground_radiance(hit.xz, light, terrain_irrad) * curve_sky_scale;
    vec3 ground_air = cloud_ground_with_airlight(ground_base, hit, vec3(0.0, -0.5, 0.0), light_h, curve_sky_scale);

    float sun_tau = cloud_sun_depth(p_hit, light, 0.5, apparent_distance, 1.0, 1.0, zone_hft, cb_cache);
    float phase0 = mie_hg_draine_phase(dot(dir, light), mie_hg_draine_params(12.0), 14.0);
    float local_sun = phase0 * exp(-sun_tau);
    float lv_sun = 0.0;
    vec3 ambient_rad = vec3(0.0);
    cloud_pt_close_cache(
        p_hit, dir, cloud_albedo, sun_tau, light, view_solar_side, overcast,
        fine_origin, coarse_origin, scatter_depth_m, z_pow, ground_air, curve_sky_scale,
        lv_sun, local_sun, ambient_rad
    );

    vec3 scattering = cloud_albedo * opacity * ((lv_sun + local_sun * upper_trans) * direct_col + ambient_rad);
    vec3 radiance = clouds_aerial_perspective(scattering, transmission, eye, hit, dir, clear_sky);
    return CloudsResult(vec4(radiance, opacity * opacity), transmission, apparent_distance, true);
}

#else

uint cloud_pt_pcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float cloud_pt_rand(inout uint state) {
    return float(cloud_pt_pcg(state)) * (1.0 / 4294967296.0);
}

// Low-discrepancy HG importance sampling using stratified (xi_cos, xi_phi) in [0, 1)
vec3 cloud_pt_sample_hg_u(vec3 wi, float g, float xi_cos, float xi_phi) {
    float cos_t;
    if (abs(g) < 1e-3) {
        cos_t = 2.0 * xi_cos - 1.0;
    } else {
        float t = (1.0 - g * g) / max(1.0 - g + 2.0 * g * xi_cos, 1e-5);
        cos_t = clamp((1.0 + g * g - t * t) / (2.0 * g), -1.0, 1.0);
    }
    float sin_t = sqrt(max0(1.0 - cos_t * cos_t));
    float phi = tau * xi_phi;
    float s = (wi.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + wi.z);
    float b = wi.x * wi.y * a;
    vec3 u = vec3(1.0 + s * wi.x * wi.x * a, s * b, -s * wi.x);
    vec3 v = vec3(b, s + wi.y * wi.y * a, -wi.y);
    return normalize(wi * cos_t + (u * cos(phi) + v * sin(phi)) * sin_t);
}

// Progressive Wiscombe Delta-M Cached Volumetric Path Tracer:
//   - Primary raymarch: exact noiseless transmittance + antithetic 2-vertex reservoir (4 scalars live in loop)
//   - Bounce 0: antithetic 2-vertex NEE with exact Mie HG+Draine phase & exact extinction
//   - Bounces 1 .. CLOUDS_PT_BOUNCES-1: exact progressive Delta-M reduced-extinction free-flight + NEE
//       * b == 1: dual-lobe 0.74*HG(0.88) + 0.26*HG(0.16), ext_scale = 0.3572 (matches clouds_pt.comp)
//       * b == 2: Stage-2 similarity HG(0.72), ext_scale = 0.3918
//       * b >= 3: Stage-3 diffusive similarity HG(0.30), ext_scale = 0.1568
//   - Curved-Earth environment escape (exact 3-lobe sky / ground with lower-troposphere Rayleigh airlight)
//   - Remaining deep orders closed into the 3D World-Space Radiance Cache (multi_sun + 3-lobe sky)
CloudsResult draw_troposphere_clouds(
    vec3 eye,
    vec3 dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
    if (clouds_params.low_shape.y <= 0.001
        && clouds_params.convection.z <= 0.001
        && clouds_params.convection.y <= 0.02) {
        return clouds_not_hit;
    }
    vec2 interval = troposphere_view_interval(eye, dir);
    float span = min(interval.y - interval.x, CLOUDS_VOLUMETRIC_DISTANCE);
    if (distance_to_terrain >= 0.0) {
        span = min(span, distance_to_terrain - interval.x);
    }
    if (span <= 0.0) return clouds_not_hit;

    float base_r = troposphere_bottom();
    float extinction = troposphere_extinction();
    vec3 origin = eye - vec3(0.0, base_r, 0.0) + dir * interval.x;

#ifdef CLOUD_HAS_LIGHT_VOLUME
    bool valid_state = cloud_state_origin.w > 0.5;
    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    vec2 coarse_origin = valid_state ? cloud_state_origin.xy : cloud_coarse_origin(cam_xz);
    vec2 fine_origin = valid_state ? cloud_state_fine.xy : cloud_fine_origin(cam_xz);
    float scatter_depth_m = valid_state ? max(cloud_state_origin.z, 200.0) : troposphere_scatter_depth();
    float z_pow = valid_state ? max(cloud_state_fine.z, 1.0) : cloud_z_power(scatter_depth_m);
#else
    vec2 coarse_origin = vec2(0.0);
    vec2 fine_origin = vec2(0.0);
    float scatter_depth_m = troposphere_scatter_depth();
    float z_pow = cloud_z_power(scatter_depth_m);
#endif

    float steps = mix(
        float(CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H) * (72.0 / 28.0),
        float(CLOUDS_VOLUMETRIC_PRIMARY_STEPS_Z) * (32.0 / 14.0),
        abs(dir.y)
    );
    float scale = clamp(300.0 + 0.16 * interval.x, 300.0, 6000.0);
    float growth = exp2(log2(1.0 + span / scale) / steps) - 1.0;
    float t = 0.0;
    int empty = 0;
    bool fine = false;
    const float skin_init = cloud_skin_step;
    float skin = skin_init;
    int budget = max(int(ceil(steps)) * 6, 192);

    bool has_cb_global = (clouds_params.convection.y > 0.02);
    float cache_check_t = -1e9;
    vec4 cb_cache = vec4(0.0);
    vec3 zone_hft = sample_cloud_zone_hft(origin);

    float transmission = 1.0;
    float moment = 0.0;
    float w_sum = 0.0;
    // Antithetic pair of stratified free-flight vertices (only 4 floats live across primary loop!)
    float p0a_t = 0.0, p0a_lh = 0.5;
    float p0b_t = 0.0, p0b_lh = 0.5;

    // 1. Primary raymarch: exact noiseless transmittance + antithetic R1 reservoir sampling
    for (int i = 0; i < budget && t < span && transmission > 0.02; ++i) {
        float coarse = max((scale + t) * growth, skin_init * 1.8);
        float cam_dist = interval.x + t;
        if ((t - cache_check_t) > 2000.0) {
            vec3 cache_pos = origin + dir * t;
            if (has_cb_global) cb_cache = cloud_cb_cache_nearby(cache_pos, 5600.0);
            zone_hft = sample_cloud_zone_hft(cache_pos);
            cache_check_t = t;
        }
        if (!fine) {
            float step_c = min(min(coarse, 160.0 + 0.026 * cam_dist), span - t);
            if (cloud_column_is_empty_cb(origin + dir * (t + 0.5 * step_c), cb_cache)
                && cloud_column_is_empty_cb(origin + dir * (t + step_c), cb_cache)) {
                t += step_c;
                continue;
            }
        }
        bool probe = !fine;
        float ds = probe
            ? min(min(coarse, 2.2 * skin_init + 0.018 * cam_dist), span - t)
            : min(min(coarse, skin + 0.006 * cam_dist), span - t);
        float sample_t = t + dither * ds;
        vec3 pos = origin + dir * sample_t;
        float local_h;
        int view_mode = probe ? -1 : ((transmission < 0.35) ? 1 : 2);
        float density = cloud_view_density_mode_cached(pos, sample_t, interval.x + sample_t, view_mode, zone_hft, cb_cache, local_h);
        if (probe) {
            if (density <= 0.0) { t += ds; continue; }
            fine = true;
            empty = -1;
            skin = skin_init;
            continue;
        }
        t += ds;
        if (density <= 0.0) {
            if (++empty >= 2) fine = false;
            else skin = min(skin * 1.25, coarse);
            continue;
        }
        empty = 0;
        float step_t = exp(-extinction * density * ds);
        float w_step = transmission * (1.0 - step_t);
        moment += w_step * sample_t;
        transmission *= step_t;
        w_sum += w_step;
        float u_a = fract(light_dither.x + float(i) * 0.61803399);
        if (u_a * w_sum < w_step) { p0a_t = sample_t; p0a_lh = local_h; }
        float u_b = fract(u_a + 0.5);
        if (u_b * w_sum < w_step) { p0b_t = sample_t; p0b_lh = local_h; }
        if (transmission <= 0.25) skin *= cloud_deep_growth;
        else skin = min(skin * 1.18, coarse);
    }

    if (transmission >= 1.0 || w_sum <= 1e-6) return clouds_not_hit;
    if (transmission < 0.025) {
        moment /= (1.0 - transmission);
        transmission = 0.0;
    }
    float opacity = 1.0 - transmission;
    float apparent_distance = interval.x + moment / opacity;

    // Reconstruct true 3D p0a / p0b positions AFTER primary loop (keeps primary loop VGPR low).
    // Never teleport fractus vertices +180 m up into empty sky before bounce marching —
    // cloud_pt_sample_cache already probes 1-2 voxels upward when reading the 3D cache!
    vec3 p0a = origin + dir * p0a_t;
    vec3 p0b = origin + dir * p0b_t;
    vec3 p0_zone = sample_cloud_zone_hft(p0a);
    vec4 p0_cb = has_cb_global ? cloud_cb_cache_nearby(p0a, 5600.0) : vec4(0.0);

    bool moonlit = sun_dir.y < -0.04;
    vec3 light = moonlit ? moon_dir : sun_dir;
    vec3 active_light_color = moonlit ? moon_color : sun_color;
    float light_hl = length(light.xz);
    vec2 light_h = (light_hl > 1e-4) ? (light.xz / light_hl) : vec2(1.0, 0.0);
    float dir_hl = length(dir.xz);
    vec2 dir_h = (dir_hl > 1e-4) ? (dir.xz / dir_hl) : light_h;
    float view_solar_side = 0.5 + 0.5 * dot(dir_h, light_h);
    float overcast = clouds_overcast_factor();

    vec3 hit = eye + dir * apparent_distance;
    float hit_mu = dot(hit, light) / max(length(hit), 1.0);
    vec3 incident = sunlight_color * active_light_color;
    vec3 terrain_irrad = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    float twilight_w = 1.0 - smoothstep(0.03, 0.20, abs(light.y));
    float curve_sky_scale = clamp(exp(14.0 * (hit_mu - light.y) * twilight_w), 0.32, 1.65);
    vec3 ground_base = cloud_ground_radiance(hit.xz, light, terrain_irrad) * curve_sky_scale;

    // 2. Antithetic 2-vertex Bounce 0 NEE (Order 1 Mie, exact extinction)
    float p0a_dist = interval.x + p0a_t;
    float p0b_dist = interval.x + p0b_t;
    float sun_tau0a = cloud_sun_depth(p0a, light, fract(light_dither.y + 0.23), p0a_dist, 1.0, 1.0, p0_zone, p0_cb);
    float sun_tau0b = (abs(p0b_t - p0a_t) > 12.0)
        ? cloud_sun_depth(p0b, light, fract(light_dither.y + 0.73), p0b_dist, 1.0, 1.0, p0_zone, p0_cb)
        : sun_tau0a;
    vec4 mie_p = mie_hg_draine_params(12.0);
    float phase0 = mie_hg_draine_phase(dot(dir, light), mie_p, 14.0);
    float local_sun = 0.5 * phase0 * (exp(-sun_tau0a) + exp(-sun_tau0b));
    float lv_sun = 0.0;
    vec3 ambient_rad = vec3(0.0);

    vec3 close_pos = p0a;
    vec3 close_dir = dir;
    float close_tau = 0.5 * (sun_tau0a + sun_tau0b);
    float close_thru = 0.0;

#if CLOUDS_PT_BOUNCES <= 1
    // Low preset (1 explicit order): close deep bounces immediately into the 3D radiance cache at p0
    close_thru = cloud_albedo;
#else
    // 3. Exact Progressive Wiscombe Delta-M Multi-Bounce Integrator (matches clouds_pt.comp!):
    //   - Truncate ONLY the singular forward diffraction lobe g_hg (~0.9905 -> g_red = 0.92).
    //   - Bounce 1 uses a 3-branch Deterministic Delta-M + Antithetic Split (zero 65%/35% coin-flip
    //     dithering on foreground fractus / backlit clouds, and cancels UP/DOWN sky-vs-ground noise!):
    //       * br == 0 (weight f_tot ~ 65.4%): forward continuation along dir (continues to b >= 2 on ultra/screenshot)
    //       * br == 1, 2 (weight 0.5*rem ~ 17.3% each): antithetic (+phi, +cos) & (phi+0.5, 1-cos) wide mie_p_dm pair
    const float g_red1 = 0.92;
    float f_hg = max0((mie_p.x - g_red1) / (1.0 - g_red1));
    float f_tot = (1.0 - mie_p.w) * f_hg;
    float rem = max(1.0 - f_tot, 1e-5);
    float wd_star = clamp01(mie_p.w / rem);
    vec4 mie_p_dm = vec4(g_red1, mie_p.y, mie_p.z, wd_star);
    float ext_scale_dm1 = 1.0 - cloud_albedo * f_tot;
    float albedo_dm1 = (cloud_albedo * rem) / max(ext_scale_dm1, 1e-6);

    float gd2 = mie_p.y * mie_p.y;
    float g_draine = mie_p.y * (1.0 + mie_p.z * (3.0 + 2.0 * gd2) * 0.2)
        / (1.0 + mie_p.z * (1.0 + 2.0 * gd2) * rcp(3.0));
    float g_eff = mix(mie_p.x, g_draine, mie_p.w);
    const float g_red2 = 0.72;
    float f2 = clamp((g_eff - g_red2) / (1.0 - g_red2), 0.0, 0.95);
    float ext_scale_dm2 = 1.0 - cloud_albedo * f2;
    float albedo_dm2 = (cloud_albedo * (1.0 - f2)) / max(ext_scale_dm2, 1e-6);

    const float g_red3 = 0.30;
    float f3 = clamp((g_eff - g_red3) / (1.0 - g_red3), 0.0, 0.95);
    float ext_scale_dm3 = 1.0 - cloud_albedo * f3;
    float albedo_dm3 = (cloud_albedo * (1.0 - f3)) / max(ext_scale_dm3, 1e-6);

    float u_lobe = fract(dither + light_dither.x * 0.75487766);
    float u_cos  = fract(light_dither.y + dither * 0.56984029);
    float u_phi  = fract(light_dither.x * 0.61803399 + light_dither.y * 0.38196601);
    uint rng = floatBitsToUint(dither) ^ (floatBitsToUint(light_dither.x) * 747796405u) ^ (floatBitsToUint(light_dither.y) * 2891336453u);

    vec3 b1_orig = (u_lobe < 0.5) ? p0a : p0b;
    float b1_t = (u_lobe < 0.5) ? p0a_t : p0b_t;
    float b1_dist = (u_lobe < 0.5) ? p0a_dist : p0b_dist;
    float b1_tau = (u_lobe < 0.5) ? sun_tau0a : sun_tau0b;
    float max_depth_m = troposphere_max_depth();
    vec3 ground_air_avg = cloud_ground_with_airlight(
        ground_base, hit, vec3(dir_h.x * 0.5, -0.5, dir_h.y * 0.5), light_h, curve_sky_scale
    );

    // Bounce 1: 3-branch deterministic split (forward continuation + antithetic wide pair)
    vec3 cur_pos = b1_orig;
    vec3 cur_dir = dir;
    float cur_dist = b1_dist;
    float cur_sun_tau = b1_tau;
    float thru = 0.0;
    float ext_b1 = extinction * ext_scale_dm1;
    float g_s1 = (u_lobe < wd_star) ? g_draine : g_red1;

    for (int br = 0; br < 3; ++br) {
        vec3 w;
        float br_w;
        int br_steps;
        if (br == 0) {
            w = dir;
            br_w = cloud_albedo * f_tot;
            br_steps = 7;
        } else {
            float phi_u = (br == 1) ? u_phi : fract(u_phi + 0.5);
            float cos_u = (br == 1) ? u_cos : (1.0 - u_cos);
            w = cloud_pt_sample_hg_u(dir, g_s1, cos_u, phi_u);
            br_w = cloud_albedo * (0.5 * rem);
            br_steps = 5;
        }
        float tb = 0.0;
        float dsb = 65.0;
        float Tb = 1.0;
        float wb_sum = 0.0;
        float pb_st = 0.0;
        bool escaped = false;
        bool last_empty = true;
        vec3 q_end = b1_orig;
        for (int k = 0; k < br_steps && Tb > 0.02; ++k) {
            float uk = fract(u_phi + float(k) * 0.61803399 + float(br) * 0.31);
            float st = tb + dsb * uk;
            vec3 q = b1_orig + w * st;
            float qh = troposphere_height(q);
            if (qh <= 0.0 || qh >= max_depth_m) {
                escaped = true;
                q_end = q;
                break;
            }
            float d1 = sample_cloud_sun_density_cached(q, -(b1_dist + st), p0_zone, p0_cb);
            last_empty = (d1 <= 1e-4);
            if (d1 > 0.0) {
                float st_t = exp(-ext_b1 * d1 * dsb);
                float ws = Tb * (1.0 - st_t);
                Tb *= st_t;
                wb_sum += ws;
                if (fract(u_cos + float(k) * 0.75487766 + float(br) * 0.27) * wb_sum < ws) pb_st = st;
            }
            q_end = q;
            tb += dsb;
            dsb *= (br == 0) ? 1.68 : 1.75;
        }
        if (last_empty) escaped = true;

        // Forward continuation (br == 0, w == dir) cannot escape to clear blue sky when the
        // primary ray along dir already hit an opaque background cloud further down the ray!
        bool blocked_behind = (br == 0) && (transmission < 0.05) && (max(p0a_t, p0b_t) > b1_t + tb * 0.5);
        if (blocked_behind) {
            escaped = false;
            q_end = (p0b_t > p0a_t) ? p0b : p0a;
        }

        float br_close_thru = 0.0;
        vec3 br_close_pos = q_end;
        float br_close_tau = b1_tau;
        if (Tb > 1e-4) {
            if (escaped) {
                vec3 pl_p = q_end + vec3(0.0, base_r, 0.0);
                float b_pl = dot(pl_p, w);
                bool hits_ground = (b_pl < 0.0) && ((dot(pl_p, pl_p) - b_pl * b_pl) < planet_radius * planet_radius);
                vec3 env_rad = hits_ground
                    ? cloud_ground_with_airlight(ground_base, pl_p, w, light_h, curve_sky_scale)
                    : cloud_pt_eval_sky_dir(w, light_h, curve_sky_scale);
                ambient_rad += br_w * Tb * env_rad;
            } else {
                br_close_thru += br_w * Tb;
            }
        }

        float scat_b = br_w * (1.0 - Tb) * albedo_dm1;
        if (scat_b > 1e-4 && wb_sum > 1e-6) {
            vec3 pb = b1_orig + w * pb_st;
            float pb_dist = b1_dist + pb_st;
            float stau = cloud_sun_depth(pb, light, fract(u_lobe + 0.37 + float(br) * 0.29), pb_dist, 0.25, ext_scale_dm1, p0_zone, p0_cb);
            float ph1 = mie_hg_draine_phase(dot(w, light), mie_p_dm, 6.0);
            local_sun += scat_b * ph1 * exp(-stau);
#if CLOUDS_PT_BOUNCES >= 3
            if (br == 0) {
                // Forward continuation carries 65.4% of energy deeper into the cloud -> trace explicit b >= 2!
                cur_pos = pb;
                cur_dir = w;
                cur_dist = pb_dist;
                cur_sun_tau = stau;
                thru = scat_b;
            } else {
                br_close_pos = pb;
                br_close_tau = stau;
                br_close_thru += scat_b;
            }
#else
            br_close_pos = pb;
            br_close_tau = stau;
            br_close_thru += scat_b;
#endif
        }
        if (br_close_thru > 1e-4) {
            cloud_pt_close_cache(
                br_close_pos, w, br_close_thru, br_close_tau, light, view_solar_side, overcast,
                fine_origin, coarse_origin, scatter_depth_m, z_pow, ground_air_avg, curve_sky_scale,
                lv_sun, local_sun, ambient_rad
            );
        }
    }

#if CLOUDS_PT_BOUNCES >= 3
    // Bounces 2 .. CLOUDS_PT_BOUNCES - 1 on the deep forward-continuation path
    for (int b = 2; b < CLOUDS_PT_BOUNCES && thru > 1e-4; ++b) {
        float ul = cloud_pt_rand(rng);
        float uc = cloud_pt_rand(rng);
        float up = cloud_pt_rand(rng);

        vec3 w;
        float ext_scale, albedo_b;
        if (b == 2) {
            float g_s = (ul < wd_star) ? g_draine : g_red1;
            w = cloud_pt_sample_hg_u(cur_dir, g_s, uc, up);
            ext_scale = ext_scale_dm2;
            albedo_b = albedo_dm2;
        } else {
            float g_s = (b == 3) ? g_red2 : g_red3;
            w = cloud_pt_sample_hg_u(cur_dir, g_s, uc, up);
            ext_scale = ext_scale_dm3;
            albedo_b = albedo_dm3;
        }
        float ext_b = extinction * ext_scale;

        float tb = 0.0;
        float dsb = 95.0;
        float Tb = 1.0;
        float wb_sum = 0.0;
        float pb_st = 0.0;
        bool escaped = false;
        bool last_empty = true;
        vec3 q_end = cur_pos;
        for (int k = 0; k < 6 && Tb > 0.02; ++k) {
            float uk = fract(up + float(k) * 0.61803399);
            float st = tb + dsb * uk;
            vec3 q = cur_pos + w * st;
            float qh = troposphere_height(q);
            if (qh <= 0.0 || qh >= max_depth_m) {
                escaped = true;
                q_end = q;
                break;
            }
            float d1 = sample_cloud_sun_density_cached(q, -(cur_dist + st), p0_zone, p0_cb);
            last_empty = (d1 <= 1e-4);
            if (d1 > 0.0) {
                float st_t = exp(-ext_b * d1 * dsb);
                float ws = Tb * (1.0 - st_t);
                Tb *= st_t;
                wb_sum += ws;
                if (fract(uc + float(k) * 0.75487766) * wb_sum < ws) pb_st = st;
            }
            q_end = q;
            tb += dsb;
            dsb *= 1.68;
        }
        if (last_empty) escaped = true;

        if (Tb > 1e-4) {
            if (escaped) {
                vec3 pl_p = q_end + vec3(0.0, base_r, 0.0);
                float b_pl = dot(pl_p, w);
                bool hits_ground = (b_pl < 0.0) && ((dot(pl_p, pl_p) - b_pl * b_pl) < planet_radius * planet_radius);
                vec3 env_rad = hits_ground
                    ? cloud_ground_with_airlight(ground_base, pl_p, w, light_h, curve_sky_scale)
                    : cloud_pt_eval_sky_dir(w, light_h, curve_sky_scale);
                ambient_rad += thru * Tb * env_rad;
            } else {
                close_pos = q_end;
                close_dir = w;
                close_tau = cur_sun_tau;
                close_thru += thru * Tb;
            }
        }

        float scat_b = thru * (1.0 - Tb) * albedo_b;
        if (scat_b <= 1e-4 || wb_sum <= 1e-6) break;

        cur_pos = cur_pos + w * pb_st;
        cur_dir = w;
        cur_dist += pb_st;
        cur_sun_tau = cloud_sun_depth(cur_pos, light, fract(ul + 0.37), cur_dist, 0.25, ext_scale, p0_zone, p0_cb);

        float cos_bl = dot(w, light);
        float phase_b = (b == 2)
            ? henyey_greenstein_phase_safe(cos_bl, g_red2)
            : henyey_greenstein_phase_safe(cos_bl, g_red3);
        local_sun += scat_b * phase_b * exp(-cur_sun_tau);
        thru = scat_b;

        if (b == CLOUDS_PT_BOUNCES - 1) {
            close_pos = cur_pos;
            close_dir = cur_dir;
            close_tau = cur_sun_tau;
            close_thru += thru;
        }
    }
#endif
#endif

    // Single unified 3D radiance cache closure outside the bounce loop (keeps ACO Code Size & VGPR compact!)
    if (close_thru > 1e-4) {
        vec3 ground_air_avg = cloud_ground_with_airlight(
            ground_base, hit, vec3(dir_h.x * 0.5, -0.5, dir_h.y * 0.5), light_h, curve_sky_scale
        );
        cloud_pt_close_cache(
            close_pos, close_dir, close_thru, close_tau, light, view_solar_side, overcast,
            fine_origin, coarse_origin, scatter_depth_m, z_pow, ground_air_avg, curve_sky_scale,
            lv_sun, local_sun, ambient_rad
        );
    }

    vec3 direct_col = incident * atmosphere_transmittance(hit, light);
    float upper_trans = upper_cloud_sun_transmittance(hit, light);
    vec3 scattering = cloud_albedo * opacity * ((lv_sun + local_sun * upper_trans) * direct_col + ambient_rad);
    vec3 radiance = clouds_aerial_perspective(scattering, transmission, eye, hit, dir, clear_sky);
    float ambient_w = opacity * opacity;
    return CloudsResult(vec4(radiance, ambient_w), transmission, apparent_distance, true);
}
#endif

#endif // INCLUDE_SKY_CLOUDS_TROPOSPHERE
