#if !defined INCLUDE_SKY_CLOUDS_TROPOSPHERE
#define INCLUDE_SKY_CLOUDS_TROPOSPHERE

// Physically based volumetric cloud renderer:
//   - Transport & multiple scattering: calibrated Phase 1 two-cascade solver
//     (8 km fine 128x128x28 + 28 km coarse 64x64x16 SSBO + analytic horizon)
//   - Shape & up-rez: exact Nubis, Cubed (pmndrs/clouds + VoxelCloudSampler.cg)
//     with conservative analytical empty-space skipping and crisp near-surface sun taps.

// Uncomment to enable experimental real-time 2-bounce cached volumetric path tracing:
#define CLOUDS_PT_EXPERIMENTAL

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

// Low-VGPR 8-tap clamped trilinear fetch from packed 96x96x24 fine light volume inside 128x128x56
// (Iris creates custom image.* samplers with GL_NEAREST).
//   z in [0..23]  -> diffuse_field (x: beam, y: multi_sun, z: sky_prob, a: water)
//   z in [28..51] -> angular moments (xyz: solar_flux, w: sky_flux_y)
void sample_fine_light_volume(vec3 uv, out vec4 field, out vec4 flux) {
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
    // Skip 8 moment 3D texelFetches on empty light-volume voxels (100% lossless)
    if (field.a <= 1e-5) {
        flux = vec4(0.0);
        return;
    }

    ivec2 mz01 = z01 + 28;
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
#else
    field = vec4(0.5, 0.0, 0.5, 1.0);
    flux = vec4(0.0);
#endif
}

// Directional physical multi-order scattering fallback beyond the 48 km coarse clipmap or on billow edges.
// Includes forward-peaked low-order Mie phase (matches PT both facing-sun and away-from-sun horizons)
// plus conservative top-down vertical diffusion so distant backlit clouds never collapse to dark blotches.
vec2 cloud_horizon_incident_fallback(float local_h, float h_m, float scatter_depth_m, vec3 light, vec3 dir, float sun_tau) {
    float lh = clamp01(local_h);
    float hf = clamp(h_m / max(scatter_depth_m, 1.0), 0.0, 1.0);
    float h_eff = mix(lh, max(lh, hf), 0.25);
    // Match Coarse LV sky_prob (~0.58-0.68 on cumulus) so distant clouds keep warm ground bounce
    // instead of saturating into dark blue zenith sky.
    float sky_fb = mix(0.48, 0.88, pow(h_eff, 0.68));

    float cos_t = dot(dir, light);
    const float g = 0.45;
    float ms_phase = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cos_t, 0.10), 1.5);
    float tau_sim = sun_tau * (cloud_scatter_transport_scale * 0.80);
    float low_ord = exp(-0.46 * tau_sim) * ms_phase;
    float high_ord = 0.36 * exp(-0.16 * tau_sim) + 0.64 * mix(0.52, 0.96, pow(h_eff, 0.55));
    float mu_s = max0(light.y);
    float sun_elev = mix(0.54, 1.34, pow(mu_s, 0.72));
    float fwd_mix = mix(0.48, 0.20, smoothstep(0.08, 0.55, mu_s));
    float multi_fb = 1.28 * mix(0.58, 1.00, pow(h_eff, 0.75)) * mix(high_ord, low_ord, fwd_mix) * sun_elev;
    return vec2(multi_fb, sky_fb);
}

// Extract normalized (multi_sun, sky_prob) with smooth blend on thin billow edges.
vec2 cloud_extract_incident(vec4 field, vec4 flux, vec3 dir, vec2 fallback) {
    if (field.a <= 1e-5) return fallback;
    vec2 angular = vec2(dot(dir.xzy, flux.xyz), dir.y * flux.w);
    vec2 inc = (field.yz + angular) / field.a;
    vec2 clamped = vec2(max0(inc.x), clamp01(inc.y));
    return mix(fallback, clamped, smoothstep(0.0, 0.005, field.a));
}

float cloud_sun_depth(vec3 pos, vec3 dir, float jitter, float cam_dist, float view_trans, vec3 zone_hft, vec4 cb_cache) {
#if defined PROGRAM_DEFERRED0
    const int count = 4;
    const float growth = 2.05;
    const float init_k = (growth - 1.0) / (pow(growth, float(count)) - 1.0);
#else
    const int base_count = clamp(CLOUDS_VOLUMETRIC_LIGHTING_STEPS + 2, 6, 10);
    bool coarse_sun = (cam_dist > 14000.0) || (view_trans < 0.30);
    int count = coarse_sun ? min(base_count, 4) : base_count;
    float growth = coarse_sun ? 1.92 : 1.68;
    float init_k = (growth - 1.0) / (pow(growth, float(count)) - 1.0);
#endif
    float depth_max = troposphere_scatter_depth();
    float extinction = troposphere_extinction();
    float height = troposphere_height(pos);
    // Curved-Earth local solar elevation at pos (accounts for +/-1 deg drop/rise over +/-100 km)
    vec3 planet_pos = pos + vec3(0.0, troposphere_bottom(), 0.0);
    float mu_local = dot(planet_pos, dir) * inversesqrt(dot(planet_pos, planet_pos));
    float vertical = mu_local >= 0.0 ? max(depth_max - height, 0.0) : height;
    if (vertical <= 1.0) return 0.0;
    // Two-zone anti-aliased solar optical depth (matches 080b90d/80105bc quality):
    //   0 .. 5.2 km: crisp 3D march (max ds ~ 1.3 km, zero multi-km 3D point-sampling noise!)
    //   5.2 .. 20 km (low sun only): 2-3 smooth 2D colortex8 macro taps (0 3D texture fetches)
    float low_sun = 1.0 - smoothstep(0.04, 0.32, abs(mu_local));
    float total_limit = min(vertical / max(abs(mu_local), 0.01), mix(5200.0, 20000.0, low_sun));
    float near_limit = min(total_limit, 5200.0);
    float ds = near_limit * init_k;
    float t = 0.0;
    float depth = 0.0;
    // Zero out random step jitter on far (>18..34 km) 4-tap clouds so tiny distant horizon puffs
    // stay smooth and clean instead of sparkling with 1-spp 4-tap Worley noise.
    float far_sun = smoothstep(18000.0, 34000.0, cam_dist);
    float j_w = mix(1.0, 0.0, far_sun);
    float inv_ext = 1.0 / max(extinction, 1e-4);
    float max_depth = ((cam_dist < 20000.0) ? 6.5 : 8.5) * inv_ext;

    for (int i = 0; i < count && depth < max_depth; ++i) {
        float dist = t + ds * mix(0.5, jitter, j_w);
        vec3 p = pos + dir * dist;
        // First near-surface tap uses crisp Nubis^3 erosion (Nubis^3 s113) without
        // tricubic/P2.5d/fractus overhead; deeper/far taps pass -(cam_dist + dist) so
        // detail_mode=0 applies matched Nyquist far-LOD band-limiting on distant clouds.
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
    return depth * extinction;
}

vec3 cloud_ground_radiance(vec2 xz, vec3 light, vec3 irradiance) {
    float overcast = clouds_overcast_factor();
    float base_vis = mix(0.65, 0.18, overcast);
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

vec4 cloud_source_weights(
    float sigma_t_local,
    vec3 pos,
    vec3 light,
    float phase,
    vec3 dir,
    float jitter,
    float cam_dist,
    float local_h,
    float view_trans,
    vec3 zone_hft,
    vec4 cb_cache,
    vec2 fine_origin,
    vec2 coarse_origin,
    float scatter_depth_m,
    float z_pow,
    float view_solar_side,
    out float out_lv_sun
) {
    bool is_fractus = local_h < 0.0;
    float lh = abs(local_h);
    // Fractus wisps hanging under cloud bellies inherit solar optical depth and multiple-scattered
    // radiance directly from the overhead main cloud base across both fine and coarse cascades.
    vec3 lit_pos = is_fractus ? (pos + vec3(0.0, 180.0, 0.0)) : pos;
    float h = troposphere_height(lit_pos);

    // Sample the two-cascade light volume FIRST and immediately reduce to 5 live floats
    // (lv_inc, lv_sun_d, lv_w, lv_beam) so ff/fm/cf/cm are 100% dead before cloud_sun_depth!
    vec2 lv_inc = vec2(0.0);
    float lv_sun_d = 0.0;
    float lv_w = 0.0;
    float lv_beam = 1.0;
    bool in_fine_lv = false;

#ifdef CLOUD_HAS_LIGHT_VOLUME
    vec2 world_xz = troposphere_world_xz(lit_pos);
    float uz = cloud_height_to_u(h, scatter_depth_m, z_pow);
    vec2 fuv = (world_xz - fine_origin) / CLOUD_FINE_EXTENT + 0.5;
    float f_edge = max(abs(fuv.x - 0.5), abs(fuv.y - 0.5));

    vec2 inc_f = vec2(0.0);
    float sd_f = 0.0;
    float wf = 0.0;
    float bf = 1.0;
    if (f_edge < 0.48) {
        vec4 ff, fm;
        sample_fine_light_volume(vec3(fuv, uz), ff, fm);
        if (ff.a < 0.0025) {
            vec4 ffu, fmu;
            sample_fine_light_volume(vec3(fuv, min(uz + 2.0 / float(CLOUD_FINE_SIZE.z), 1.0)), ffu, fmu);
            if (ffu.a > ff.a) { ff = ffu; fm = fmu; }
        }
        if (ff.a > 1e-5) {
            float inv_a = 1.0 / ff.a;
            sd_f = dot(dir.xzy, fm.xyz) * inv_a;
            float sky_l1 = (dir.y >= 0.0) ? 2.80 : 0.25;
            inc_f = vec2(max0(ff.y * inv_a), clamp01((ff.z + dir.y * fm.w * sky_l1) * inv_a));
            wf = smoothstep(0.0, 0.005, ff.a);
            bf = clamp01(ff.x * inv_a);
        }
    }
    if (f_edge <= 0.42) {
        lv_inc = inc_f;
        lv_sun_d = sd_f;
        lv_w = wf;
        lv_beam = bf;
        in_fine_lv = true;
    } else {
        vec2 cuv = (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
        float c_edge = max(abs(cuv.x - 0.5), abs(cuv.y - 0.5));
        vec2 inc_c = vec2(0.0);
        float sd_c = 0.0;
        float wc = 0.0;
        float bc = 1.0;
        if (c_edge < 0.48) {
            vec4 cf, cm;
            sample_coarse_ssbo_trilinear(vec3(cuv, uz), cf, cm);
            if (cf.a < 0.0025) {
                vec4 cfu, cmu;
                sample_coarse_ssbo_bilinear(vec3(cuv, min(uz + 1.5 / 16.0, 1.0)), cfu, cmu);
                if (cfu.a > cf.a) { cf = cfu; cm = cmu; }
            }
            if (cf.a > 1e-5) {
                float inv_a = 1.0 / cf.a;
                sd_c = dot(dir.xzy, cm.xyz) * inv_a;
                float sky_l1 = (dir.y >= 0.0) ? 2.80 : 0.25;
                inc_c = vec2(max0(cf.y * inv_a), clamp01((cf.z + dir.y * cm.w * sky_l1) * inv_a));
                wc = smoothstep(0.0, 0.005, cf.a) * (1.0 - smoothstep(0.42, 0.48, c_edge));
                bc = clamp01(cf.x * inv_a);
            }
        }
        if (f_edge < 0.48) {
            float t_fc = smoothstep(0.42, 0.48, f_edge);
            lv_inc = mix(inc_f, inc_c, t_fc);
            lv_sun_d = mix(sd_f, sd_c, t_fc);
            lv_w = mix(wf, wc, t_fc);
            lv_beam = mix(bf, bc, t_fc);
        } else {
            lv_inc = inc_c;
            lv_sun_d = sd_c;
            lv_w = wc;
            lv_beam = bc;
        }
    }
#endif

    // Reuse precomputed fine solar beam ONLY inside the high-res fine cascade when upper clouds
    // are inactive (when upper layers are active, lv_beam includes upper_t so reusing -log(lv_beam)
    // would amplify upper optical depth by 1/0.27425 = 3.65x and double-shadow direct sun!).
    float sun_tau;
    bool allow_lv_beam = !upper_clouds_active();
#if defined PROGRAM_DEFERRED0
    if (allow_lv_beam && lv_w > 0.85) {
        sun_tau = -log(max(lv_beam, 1e-4)) * (1.0 / cloud_scatter_transport_scale);
    } else {
        sun_tau = cloud_sun_depth(lit_pos, light, jitter, cam_dist, view_trans, zone_hft, cb_cache);
    }
#else
    if (allow_lv_beam && in_fine_lv && lv_w > 0.98 && (lv_beam < 0.22 || view_trans < 0.32)) {
        sun_tau = -log(max(lv_beam, 1e-4)) * (1.0 / cloud_scatter_transport_scale);
    } else {
        sun_tau = cloud_sun_depth(lit_pos, light, jitter, cam_dist, view_trans, zone_hft, cb_cache);
    }
#endif

    float far_soft = smoothstep(22000.0, 56000.0, cam_dist);
    // On coarse 4-tap distant sun marches (>22 km), the first tap starts ~220 m away and skips
    // local skin self-occlusion; include local optical thickness so distant clouds stay calm.
    float sun_tau_dir = sun_tau + far_soft * sigma_t_local * 125.0;

    float cos_vl = dot(dir, light);
    float overcast = clouds_overcast_factor();
    // On broken backlit clouds, preserve crisp forward L1 anisotropy on rims & medium clouds
    // (sun_tau <= 2.5) and isotropize smoothly inside deeply occluded cores (sun_tau -> 8.5)
    // to stop coarse-voxel forward bleed without touching overcast/storm downward slab flux.
    float backlit_iso = (1.0 - overcast) * smoothstep(0.15, 0.70, cos_vl);
    float core_occ = smoothstep(2.5, 8.5, sun_tau);
    float sun_l1_fwd = mix(1.15, mix(1.22, 0.25, core_occ), backlit_iso);
    float sun_l1 = (lv_sun_d >= 0.0) ? sun_l1_fwd : 0.35;
    lv_inc.x = max0(lv_inc.x + lv_sun_d * sun_l1);

    vec2 fb_raw = cloud_horizon_incident_fallback(lh, h, scatter_depth_m, light, dir, sun_tau);
    // Gate fallback multiple scattering ONLY on truly tenuous translucent wisps (sigma_t < 0.002),
    // never cutting opaque distant clouds or coarse-LV shell edges.
    float thin_gate = mix(0.35, 1.0, 1.0 - exp(-sigma_t_local * 450.0));
    vec2 fb = vec2(fb_raw.x * thin_gate, fb_raw.y);
    float lv_use = (lv_w > 0.995) ? 1.0 : lv_w;
    float sky = mix(fb.y, lv_inc.y, lv_use);

    float direct = phase * exp(-sun_tau_dir) * mix(1.0, 0.74, far_soft);
    // Physical 3-order local scattering around the sunlit skin:
    //   - Back/side sunlit walls (cos_vl < 0): density-gated sub-surface reflection (bounces 2..8)
    //   - Forward backlit aureole (10..30 deg around sun, sun_tau ~ 0.5..4): Order-2 HG(0.76) lobe
    //     that restores crisp backlit volume while decaying cleanly inside shadowed cloud cores.
    float wall_mass = 1.0 - exp(-sigma_t_local * 26.0);
    float back_w = smoothstep(0.35, -0.85, cos_vl);
    float skin_k = mix(0.95, 0.55, far_soft);
    float local_ms = mix(2.35, 0.80, far_soft) * back_w * wall_mass * exp(-skin_k * sun_tau_dir);
    float oct2_tau = exp(-0.50 * sun_tau_dir) * (1.0 - exp(-1.25 * sun_tau_dir));
    float oct2_ph = henyey_greenstein_phase_safe(cos_vl, 0.76);
    float oct2_fwd = mix(0.85, 0.55, far_soft) * oct2_ph * oct2_tau * smoothstep(0.30, 0.80, cos_vl);

    // Split LV multi-scatter (already attenuated 1x by upper clouds in cloud_scatter.csh)
    // from local direct/skin/fallback solar scatter (attenuated 1x at hit in draw_troposphere_clouds)
    // so upper-layer shadows are applied strictly 1x with zero double-darkening.
    out_lv_sun = (0.90 * lv_inc.x * lv_use) * isotropic_phase;
    float local_sun = direct + (0.90 * fb.x * (1.0 - lv_use) + local_ms) * isotropic_phase + oct2_fwd;

    // Partition upper-sky ambient across (zenith, solar-horizon, anti-solar-horizon)
    // with exact conservation (w_zen + w_fwd + w_back == 1):
    //   - Occluded/overcast interiors funnel escaping paths upward to the zenith cap
    //   - Forward-looking view rays toward the solar azimuth escape into solar-side horizon sky,
    //     attenuated in occluded backlit cores so shadowed bellies stay naturally cool.
    float light_above = smoothstep(-0.02, 0.08, light.y);
    float sun_open = mix(1.0, exp(-0.28 * sun_tau_dir), light_above);
    float confined = max(overcast, (1.0 - sun_open) * 0.65);
    float w_zen = mix(0.54, 0.90, confined);
    float f_fwd = clamp01(mix(0.18, 0.92, view_solar_side) * mix(0.55, 1.0, sun_open));
    float w_horiz = 1.0 - w_zen;
    float w_fwd = w_horiz * f_fwd;
    float w_back = w_horiz - w_fwd;

    return vec4(local_sun, sky * w_zen, sky * w_fwd, sky * w_back);
}

struct CloudIntegral {
    float transmission;
    float moment;
    float lv_sun;
    vec4 weights; // x = local direct+multi, y = sky_zen, z = sky_fwd, w = sky_back
};

void integrate_cloud_step(
    inout CloudIntegral integral,
    float density,
    float extinction,
    float t,
    float ds,
    vec4 weights,
    float lv_sun
) {
    float sigma_t = extinction * density;
    float step_t = exp(-sigma_t * ds);
    float factor = cloud_albedo * (1.0 - step_t);
    integral.weights += integral.transmission * factor * weights;
    integral.lv_sun += integral.transmission * factor * lv_sun;
    integral.moment += integral.transmission * (1.0 - step_t) * t;
    integral.transmission *= step_t;
}

#if defined CLOUDS_PT_EXPERIMENTAL && !defined PROGRAM_DEFERRED0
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

// Evaluate exact 3-lobe upper-hemisphere sky radiance for a directional escaping bounce ray (dir_out.y >= 0)
vec3 cloud_pt_eval_sky_dir(vec3 dir_out, vec2 light_h, float curve_sky_scale) {
#ifdef CLOUD_HAS_SKY_RADIANCE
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

// Evaluate diffusive upper-hemisphere sky radiance for bounce >= 2 cache closure
vec3 cloud_pt_eval_sky_diffuse(float view_solar_side, float overcast, float sun_open, float curve_sky_scale) {
#ifdef CLOUD_HAS_SKY_RADIANCE
    float confined = max(overcast, (1.0 - sun_open) * 0.65);
    float w_zen = mix(0.50, 0.86, confined);
    float f_fwd = clamp01(mix(0.18, 0.92, view_solar_side) * mix(0.55, 1.0, sun_open));
    float w_h = 1.0 - w_zen;
    return (w_zen * cloud_sky_zenith + (w_h * f_fwd) * cloud_sky_fwd + (w_h * (1.0 - f_fwd)) * cloud_sky_back)
        * curve_sky_scale;
#else
    return (sky_color * (1.40 / tau)) * curve_sky_scale;
#endif
}

// Sample our existing two-cascade 3D light volume as a World-Space Cloud Radiance Cache
// for bounce >= 2 closure at position pos along bounce direction dir_b.
void cloud_pt_sample_cache(
    vec3 pos,
    vec3 dir_b,
    float overcast,
    vec2 fine_origin,
    vec2 coarse_origin,
    float scatter_depth_m,
    float z_pow,
    out vec2 lv_inc,
    out float lv_w
) {
    lv_inc = vec2(0.0);
    lv_w = 0.0;
#ifdef CLOUD_HAS_LIGHT_VOLUME
    float h = troposphere_height(pos);
    vec2 world_xz = troposphere_world_xz(pos);
    float uz = cloud_height_to_u(h, scatter_depth_m, z_pow);
    float sun_l1_pos = mix(0.45, 1.15, overcast);
    float sky_l1_pos = mix(2.00, 2.80, overcast);

    vec2 fuv = (world_xz - fine_origin) / CLOUD_FINE_EXTENT + 0.5;
    float f_edge = max(abs(fuv.x - 0.5), abs(fuv.y - 0.5));
    if (f_edge <= 0.46) {
        vec4 ff, fm;
        sample_fine_light_volume(vec3(fuv, uz), ff, fm);
        if (ff.a > 1e-5) {
            float inv_a = 1.0 / ff.a;
            float sun_d = dot(dir_b.xzy, fm.xyz) * inv_a;
            float sl1 = (sun_d >= 0.0) ? sun_l1_pos : 0.30;
            float kl1 = (dir_b.y >= 0.0) ? sky_l1_pos : 0.25;
            lv_inc = vec2(max0(ff.y * inv_a + sun_d * sl1), clamp01((ff.z + dir_b.y * fm.w * kl1) * inv_a));
            lv_w = smoothstep(0.0, 0.005, ff.a) * (1.0 - smoothstep(0.42, 0.46, f_edge));
            return;
        }
    }
    vec2 cuv = (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
    float c_edge = max(abs(cuv.x - 0.5), abs(cuv.y - 0.5));
    if (c_edge < 0.48) {
        vec4 cf, cm;
        sample_coarse_ssbo_trilinear(vec3(cuv, uz), cf, cm);
        if (cf.a > 1e-5) {
            float inv_a = 1.0 / cf.a;
            float sun_d = dot(dir_b.xzy, cm.xyz) * inv_a;
            float sl1 = (sun_d >= 0.0) ? sun_l1_pos : 0.30;
            float kl1 = (dir_b.y >= 0.0) ? sky_l1_pos : 0.25;
            lv_inc = vec2(max0(cf.y * inv_a + sun_d * sl1), clamp01((cf.z + dir_b.y * cm.w * kl1) * inv_a));
            lv_w = smoothstep(0.0, 0.005, cf.a) * (1.0 - smoothstep(0.42, 0.48, c_edge));
        }
    }
#endif
}

// Experimental Real-Time 2-Bounce Cached Volumetric Path Tracer (v2):
//   - Low-VGPR primary march (stores ONLY 4 scalars p0a_t/lh, p0b_t/lh across loop -> <=128 VGPR / MaxWaves 4!)
//   - Antithetic stratified 2-vertex Bounce 0 NEE (cuts backlit Mie variance ~4x!)
//   - Dual-lobe Delta-M1 (74% forward HG(0.84) + 26% wide HG(0.12)) stratified R2 Bounce 1
//   - Exact directional 3-lobe sky / ground escape + bounce >= 2 World-Space Radiance Cache closure
CloudsResult draw_troposphere_clouds_pt(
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

    // 1. Primary raymarch: exact noiseless transmittance + antithetic R1 reservoir sampling (0 sun rays!)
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
        // Antithetic golden-ratio reservoir pair (u_a and fract(u_a + 0.5)) -> 0 PCG in primary loop!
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

    // Reconstruct p0a / p0b & single-point zone/Cb caches AFTER primary loop (saves 10 VGPRs in hot loop!)
    vec3 p0a = origin + dir * p0a_t;
    vec3 lit_p0a = (p0a_lh < 0.0) ? (p0a + vec3(0.0, 180.0, 0.0)) : p0a;
    vec3 p0b = origin + dir * p0b_t;
    vec3 lit_p0b = (p0b_lh < 0.0) ? (p0b + vec3(0.0, 180.0, 0.0)) : p0b;
    vec3 p0_zone = sample_cloud_zone_hft(lit_p0a);
    vec4 p0_cb = has_cb_global ? cloud_cb_cache_nearby(lit_p0a, 5600.0) : vec4(0.0);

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
    vec3 ground_col = cloud_ground_radiance(hit.xz, light, terrain_irrad) * curve_sky_scale;

    // 2. Antithetic 2-vertex Bounce 0 NEE (Order 1 Mie, cuts backlit Mie firefly variance ~4x!)
    float p0a_dist = interval.x + p0a_t;
    float p0b_dist = interval.x + p0b_t;
    float j0a = fract(light_dither.y + 0.23);
    float j0b = fract(light_dither.y + 0.73);
    float sun_tau0a = cloud_sun_depth(lit_p0a, light, j0a, p0a_dist, 1.0, p0_zone, p0_cb);
    float sun_tau0b = (abs(p0b_t - p0a_t) > 12.0)
        ? cloud_sun_depth(lit_p0b, light, j0b, p0b_dist, 1.0, p0_zone, p0_cb)
        : sun_tau0a;
    float phase0 = mie_hg_draine_phase(dot(dir, light), mie_hg_draine_params(12.0), 14.0);
    float local_sun = 0.5 * phase0 * (exp(-sun_tau0a) + exp(-sun_tau0b));
    float lv_sun = 0.0;

    // 3. Stratified Dual-Lobe Delta-M1 Bounce 1 (74% forward HG(0.84) + 26% wide HG(0.12))
    //    Uses blue-noise-shifted R2 quasi-random coordinates (zero white-noise clumping!)
    float u_lobe = fract(dither + light_dither.x * 0.75487766);
    float u_cos  = fract(light_dither.y + dither * 0.56984029);
    float u_phi  = fract(light_dither.x * 0.61803399 + light_dither.y * 0.38196601);
    float g_b1 = (u_lobe < 0.74) ? 0.84 : 0.12;
    vec3 w1 = cloud_pt_sample_hg_u(dir, g_b1, u_cos, u_phi);

    // Pick bounce origin from antithetic pair (alternates cleanly across frames)
    vec3 b_orig = (u_lobe < 0.5) ? lit_p0a : lit_p0b;
    float b_dist = (u_lobe < 0.5) ? p0a_dist : p0b_dist;

    float t1 = 0.0;
    float ds1 = 55.0;
    float T1 = 1.0;
    float w1_sum = 0.0;
    float p1_st = 0.0;
    float max_depth_m = troposphere_max_depth();
    for (int k = 0; k < 6 && T1 > 0.02; ++k) {
        float uk = fract(u_phi + float(k) * 0.61803399);
        float st = t1 + ds1 * uk;
        vec3 q = b_orig + w1 * st;
        float qh = troposphere_height(q);
        if (qh <= 0.0 || qh >= max_depth_m) break;
        float d1 = sample_cloud_sun_density_cached(q, -(b_dist + st), p0_zone, p0_cb);
        if (d1 > 0.0) {
            float st_t = exp(-extinction * d1 * ds1);
            float ws = T1 * (1.0 - st_t);
            T1 *= st_t;
            w1_sum += ws;
            if (fract(u_cos + float(k) * 0.75487766) * w1_sum < ws) p1_st = st;
        }
        t1 += ds1;
        ds1 *= 1.68;
    }

    // 3a. Escaping fraction T1 -> exact directional 3-lobe sky or ground bounce
    vec3 env_rad = (w1.y >= 0.0)
        ? cloud_pt_eval_sky_dir(w1, light_h, curve_sky_scale)
        : ground_col;
    vec3 ambient_rad = T1 * env_rad;

    // 3b. Scattering fraction (1 - T1) at p1 -> exact 2nd-order NEE + bounce >= 2 cache closure
    float scat1 = cloud_albedo * (1.0 - T1);
    if (scat1 > 1e-4) {
        vec3 p1 = b_orig + w1 * p1_st;
        float sun_tau1 = cloud_sun_depth(p1, light, fract(u_lobe + 0.37), b_dist + p1_st, 0.25, p0_zone, p0_cb);
        float cos_1l = dot(w1, light);
        float phase1 = 0.74 * henyey_greenstein_phase_safe(cos_1l, 0.76)
            + 0.26 * henyey_greenstein_phase_safe(cos_1l, 0.12);
        local_sun += scat1 * phase1 * exp(-sun_tau1);

        vec2 lv_inc;
        float lv_w;
        cloud_pt_sample_cache(p1, w1, overcast, fine_origin, coarse_origin, scatter_depth_m, z_pow, lv_inc, lv_w);
        float h1 = troposphere_height(p1);
        vec2 fb = cloud_horizon_incident_fallback(clamp01(h1 / max(scatter_depth_m, 1.0)), h1, scatter_depth_m, light, w1, sun_tau1);
        float lv_use = (lv_w > 0.995) ? 1.0 : lv_w;
        lv_sun += scat1 * (lv_inc.x * lv_use) * isotropic_phase;
        local_sun += scat1 * (fb.x * (1.0 - lv_use)) * isotropic_phase;

        float sky_p = mix(fb.y, lv_inc.y, lv_use);
        float light_above = smoothstep(-0.02, 0.08, light.y);
        float sun_open = mix(1.0, exp(-0.28 * sun_tau1), light_above);
        vec3 sky_diff = cloud_pt_eval_sky_diffuse(view_solar_side, overcast, sun_open, curve_sky_scale);
        ambient_rad += scat1 * (sky_p * sky_diff + (1.0 - sky_p) * ground_col);
    }

    vec3 scattering = cloud_albedo * opacity * ((lv_sun + local_sun * upper_trans) * direct_col + ambient_rad);
    vec3 radiance = clouds_aerial_perspective(scattering, transmission, eye, hit, dir, clear_sky);
    float ambient_w = opacity * opacity;
    return CloudsResult(vec4(radiance, ambient_w), transmission, apparent_distance, true);
}
#endif

CloudsResult draw_troposphere_clouds(
    vec3 eye,
    vec3 dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
#if defined CLOUDS_PT_EXPERIMENTAL && !defined PROGRAM_DEFERRED0
    return draw_troposphere_clouds_pt(eye, dir, clear_sky, distance_to_terrain, dither, light_dither);
#endif
    // Instant 0-cost early-out on completely clear / upper-layers-only days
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
    float depth_m = troposphere_max_depth();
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

    bool moonlit = sun_dir.y < -0.04;
    vec3 light = moonlit ? moon_dir : sun_dir;
    vec3 active_light_color = moonlit ? moon_color : sun_color;
    float phase = mie_hg_draine_phase(dot(dir, light), mie_hg_draine_params(12.0), 24.0);
    float light_hl = length(light.xz);
    vec2 light_h = (light_hl > 1e-4) ? (light.xz / light_hl) : vec2(1.0, 0.0);
    float dir_hl = length(dir.xz);
    vec2 dir_h = (dir_hl > 1e-4) ? (dir.xz / dir_hl) : light_h;
    float view_solar_side = 0.5 + 0.5 * dot(dir_h, light_h);
    CloudIntegral integral = CloudIntegral(1.0, 0.0, 0.0, vec4(0.0));

#if defined PROGRAM_DEFERRED0
    // 192x108 omnidirectional sky map for reflections & hemisphere SH: fast macro march (-0.7 ms/frame)
    float steps = 16.0;
    float scale = clamp(450.0 + 0.22 * interval.x, 450.0, 6000.0);
    float growth = exp2(log2(1.0 + span / scale) / steps) - 1.0;
    float t = 0.0;
    int empty = 0;
    bool fine = false;
    const float skin_init = 72.0;
    float skin = skin_init;
    int budget = 48;
#else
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
    // Generous iteration cap (never cuts cloud edges at discrete ceil(steps) zenith rings)
    int budget = max(int(ceil(steps)) * 6, 192);
#endif

    bool has_cb_global = (clouds_params.convection.y > 0.02);
    float cache_check_t = -1e9;
    vec4 cb_cache = vec4(0.0);
    vec3 zone_hft = sample_cloud_zone_hft(origin);

    for (int i = 0; i < budget && t < span && integral.transmission > 0.02; ++i) {
        // Prevent thin shallow decks (e.g. 600 m overcast) from shrinking coarse below ~32 m
        float coarse = max((scale + t) * growth, skin_init * 1.8);
        float cam_dist = interval.x + t;
        if ((t - cache_check_t) > 2000.0) {
            vec3 cache_pos = origin + dir * t;
            // 5.6 km pad conservatively covers both the 2.0 km view stride and 5.2 km sun ray!
            if (has_cb_global) {
                cb_cache = cloud_cb_cache_nearby(cache_pos, 5600.0);
            }
            zone_hft = sample_cloud_zone_hft(cache_pos);
            cache_check_t = t;
        }
        if (!fine) {
            // Fast 1-fetch 3D envelope skip (tests footprint + conservative LUT ceiling)
            float step_c = min(min(coarse, 160.0 + 0.026 * cam_dist), span - t);
            if (cloud_column_is_empty_cb(origin + dir * (t + 0.5 * step_c), cb_cache)
                && cloud_column_is_empty_cb(origin + dir * (t + step_c), cb_cache)) {
                t += step_c;
                continue;
            }
        }
        // Coarse-to-fine search inside occupied columns: march empty Worley pockets / sub-base air
        // at 2.5x skin step with cheap trilinear + 1-tap LUT, then refine surface from exact t at skin_init!
        bool probe = !fine;
        float ds = probe
            ? min(min(coarse, 2.2 * skin_init + 0.018 * cam_dist), span - t)
            : min(min(coarse, skin + 0.006 * cam_dist), span - t);
        float sample_t = t + dither * ds;
        vec3 pos = origin + dir * sample_t;
        float local_h;
        int view_mode = probe ? -1 : ((integral.transmission < 0.35) ? 1 : 2);
        float density = cloud_view_density_mode_cached(pos, sample_t, interval.x + sample_t, view_mode, zone_hft, cb_cache, local_h);
        if (probe) {
            if (density <= 0.0) {
                t += ds;
                continue;
            }
            // Surface detected inside [t, t + ds]: rewind to t and refine with crisp fine steps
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
        float jitter = fract(light_dither.x + float(i) * 0.75487766);
        float lv_sun_w;
        vec4 weights = cloud_source_weights(
            density * extinction,
            pos, light, phase, dir, jitter, interval.x + sample_t, local_h, integral.transmission,
            zone_hft, cb_cache, fine_origin, coarse_origin, scatter_depth_m, z_pow,
            view_solar_side, lv_sun_w
        );
        integrate_cloud_step(integral, density, extinction, sample_t, ds, weights, lv_sun_w);
        // Keep crisp 28 m skin at entry, then smoothly relax step size even on translucent edges
        // so tall overhead cloud rims always finish cleanly without hitting the step budget.
        if (integral.transmission <= 0.25) {
            skin *= cloud_deep_growth;
        } else {
            skin = min(skin * 1.18, coarse);
        }
    }

    if (integral.transmission >= 1.0) return clouds_not_hit;
    if (integral.transmission < 0.025) {
        float opacity = 1.0 - integral.transmission;
        integral.weights /= opacity;
        integral.lv_sun /= opacity;
        integral.moment /= opacity;
        integral.transmission = 0.0;
    }

    float apparent_distance = interval.x + integral.moment / (1.0 - integral.transmission);
    vec3 hit = eye + dir * apparent_distance;
    float hit_r = length(hit);
    float hit_mu = dot(hit, light) / max(hit_r, 1.0);
    vec3 incident = sunlight_color * active_light_color;
    vec3 direct = incident * atmosphere_transmittance(hit, light);
    // Top-down shadow cast onto lower clouds by ~5 km altocumulus/altostratus & ~8.5 km cirrus/cirrostratus
    // (applied 1x to local direct/skin/fallback; integral.lv_sun already includes 1x upper shadow from cloud_scatter.csh)
    float upper_trans = upper_cloud_sun_transmittance(hit, light);
    vec3 terrain_irrad = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    // Curved-Earth twilight terminator over +/-100 km: near sunrise/sunset, clouds on the
    // anti-solar horizon sit at lower local sun elevation (entering Earth's shadow earlier)
    // while clouds on the solar horizon still receive higher-sun sky & terrain bounce.
    float twilight_w = 1.0 - smoothstep(0.03, 0.20, abs(light.y));
    float d_mu = hit_mu - light.y;
    float curve_sky_scale = clamp(exp(14.0 * d_mu * twilight_w), 0.32, 1.65);
    vec3 ground = cloud_ground_radiance(hit.xz, light, terrain_irrad) * curve_sky_scale;

    float sky_total = integral.weights.y + integral.weights.z + integral.weights.w;
    // Exact telescoping identity: sky_total + ground_acc == cloud_albedo * (1 - transmission)
    float ground_acc = max0(cloud_albedo * (1.0 - integral.transmission) - sky_total);
#ifdef CLOUD_HAS_SKY_RADIANCE
    vec3 sky_sc = (integral.weights.y * cloud_sky_zenith
        + integral.weights.z * cloud_sky_fwd
        + integral.weights.w * cloud_sky_back) * curve_sky_scale;
#else
    vec3 sky_sc = sky_total * (sky_color * (1.40 / tau)) * curve_sky_scale;
#endif

    vec3 scattering = (integral.lv_sun + integral.weights.x * upper_trans) * direct
        + sky_sc + ground_acc * ground;
    vec3 radiance = clouds_aerial_perspective(
        scattering, integral.transmission, eye, hit, dir, clear_sky
    );
    float ambient_w = (sky_total + ground_acc) * (1.0 - integral.transmission);
    return CloudsResult(vec4(radiance, ambient_w), integral.transmission, apparent_distance, true);
}

#endif // INCLUDE_SKY_CLOUDS_TROPOSPHERE
