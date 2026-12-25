#if !defined INCLUDE_SKY_CLOUDS_TROPOSPHERE
#define INCLUDE_SKY_CLOUDS_TROPOSPHERE

// Physically based volumetric cloud renderer:
//   - Transport & multiple scattering: calibrated Phase 1 two-cascade solver
//     (8 km fine 128x128x28 + 28 km coarse 64x64x16 SSBO + analytic horizon)
//   - Shape & up-rez: exact Nubis, Cubed (pmndrs/clouds + VoxelCloudSampler.cg)
//     with conservative analytical empty-space skipping and crisp near-surface sun taps.

#include "/include/lighting/cloud_shadow_projection.glsl"
#include "/include/sky/clouds/common.glsl"
#include "/include/sky/clouds/density.glsl"
#include "/include/sky/clouds/parameters.glsl"
#include "/include/sky/clouds/scatter_clipmap.glsl"

const float cloud_albedo = 0.9999;
const vec3 cloud_ground_albedo = vec3(0.19, 0.20, 0.17);
const float cloud_skin_step = 18.0;
const float cloud_deep_growth = 1.65;

// Exact hardware-independent 8-tap clamped trilinear fetch from packed 128x128x56
// fine light volume (Iris creates custom image.* samplers with GL_NEAREST).
//   z in [0..27]  -> diffuse_field (x: beam, y: multi_sun, z: sky_prob, a: water)
//   z in [28..55] -> angular moments (xyz: solar_flux, w: sky_flux_y)
void sample_fine_light_volume(vec3 uv, out vec4 field, out vec4 flux) {
#ifdef CLOUD_HAS_LIGHT_VOLUME
    vec3 p = vec3(
        clamp(uv.xy, 0.0, 1.0) * 128.0 - 0.5,
        clamp(uv.z, 0.0, 1.0) * 28.0 - 0.5
    );
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = clamp(ivec2(i0.x, i0.x + 1), ivec2(0), ivec2(127));
    ivec2 y01 = clamp(ivec2(i0.y, i0.y + 1), ivec2(0), ivec2(127));
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(27));

    vec4 f000 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, z01.x), 0);
    vec4 f100 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, z01.x), 0);
    vec4 f010 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, z01.x), 0);
    vec4 f110 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, z01.x), 0);
    vec4 f001 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, z01.y), 0);
    vec4 f101 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, z01.y), 0);
    vec4 f011 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, z01.y), 0);
    vec4 f111 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, z01.y), 0);
    field = mix(
        mix(mix(f000, f100, f.x), mix(f010, f110, f.x), f.y),
        mix(mix(f001, f101, f.x), mix(f011, f111, f.x), f.y),
        f.z
    );

    ivec2 mz01 = z01 + 28;
    vec4 m000 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, mz01.x), 0);
    vec4 m100 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, mz01.x), 0);
    vec4 m010 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, mz01.x), 0);
    vec4 m110 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, mz01.x), 0);
    vec4 m001 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, mz01.y), 0);
    vec4 m101 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, mz01.y), 0);
    vec4 m011 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, mz01.y), 0);
    vec4 m111 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, mz01.y), 0);
    flux = mix(
        mix(mix(m000, m100, f.x), mix(m010, m110, f.x), f.y),
        mix(mix(m001, m101, f.x), mix(m011, m111, f.x), f.y),
        f.z
    );
#else
    field = vec4(0.5, 0.0, 0.5, 1.0);
    flux = vec4(0.0);
#endif
}

// Smooth physical two-stream fallback beyond the 48 km coarse clipmap or on billow protrusions.
// Uses actual local cloud-column height fraction `local_h` (so shallow clouds at 25+ km are never
// treated as bases of a 3.5 km tower) plus a conservative top-down vertical diffusion floor so
// shadowed distant clouds (large grazing sun_tau) never collapse into black shadows.
vec2 cloud_horizon_incident_fallback(float local_h, float h_m, float scatter_depth_m, vec3 light, float sun_tau) {
    float lh = clamp01(local_h);
    float hf = clamp(h_m / max(scatter_depth_m, 1.0), 0.0, 1.0);
    // Blend actual local column height with global height for smooth vertical stratification
    float h_eff = mix(lh, max(lh, hf), 0.25);
    float sky_fb = mix(0.38, 0.92, pow(h_eff, 0.62));

    float tau_sim = sun_tau * 0.1567;
    float ms_direct = 0.52 * exp(-tau_sim) + 0.48 * exp(-0.18 * tau_sim);
    // Conservative top-down vertical diffusion (albedo = 0.9999): sunlight entering the cloud top
    // illuminates shadowed flanks and bases even when the grazing direct sun ray hits upwind clouds.
    float vert_diff = mix(0.42, 0.88, pow(h_eff, 0.70));
    float ms_eff = mix(0.54 * vert_diff, 1.0, ms_direct);
    float sun_elev = mix(0.48, 0.84, pow(max0(light.y), 0.68));
    float multi_fb = mix(0.42, 0.84, h_eff) * ms_eff * sun_elev;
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

float cloud_sun_depth(vec3 pos, vec3 dir, float jitter, float cam_dist) {
    const int count = clamp(CLOUDS_VOLUMETRIC_LIGHTING_STEPS + 6, 8, 14);
    const float growth = 1.54;
    const float init_k = (growth - 1.0) / (pow(growth, float(count)) - 1.0);
    float depth_max = troposphere_max_depth();
    float extinction = troposphere_extinction();
    float height = troposphere_height(pos);
    float vertical = dir.y >= 0.0 ? depth_max - height : height;
    // Extend grazing low-sun shadow march smoothly out to 20 km so storm towers & anvils
    // cast smooth continuous shadows without coarse-voxel threshold blotches.
    float low_sun = 1.0 - smoothstep(0.04, 0.32, abs(dir.y));
    float max_range = mix(5200.0, 20000.0, low_sun);
    float distance_limit = min(vertical / max(abs(dir.y), 0.01), max_range);
    float ds = distance_limit * init_k;
    float t = 0.0;
    float depth = 0.0;
    float j_w = 1.0;
    float max_depth = 10.0 / max(extinction, 1e-4);

    for (int i = 0; i < count && depth < max_depth; ++i) {
        float dist = t + ds * mix(0.5, jitter, j_w);
        vec3 p = pos + dir * dist;
        // First near-surface tap uses full up-rez density for crisp dome relief
        // (Nubis^3 s113); deeper taps use optically matched Cascade 1 density.
        float tap_dist = (i == 0 && cam_dist < 9000.0) ? (cam_dist + dist) : 0.0;
        depth += ds * sample_cloud_density(p, tap_dist);
        t += ds;
        ds *= growth;
        j_w *= 0.64;
    }
    return depth * extinction;
}

vec3 cloud_ground_radiance(vec2 xz, vec3 light, vec3 irradiance) {
    float visibility = 0.65;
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
        float local_vis = wsum > 1e-4 ? (sum / wsum) : 0.65;
        visibility = mix(0.65, local_vis, clamp01(wsum * 0.25));
    }
#endif
    float overcast = clouds_overcast_factor();
    vec3 direct_ground = irradiance * max0(light.y) * visibility;
    vec3 sky_ground = 0.5 * sky_color * mix(1.0, 0.42, overcast);
    return (cloud_ground_albedo / pi) * (sky_ground + direct_ground);
}

vec3 cloud_source_weights(
    vec3 pos,
    vec3 light,
    float phase,
    vec3 dir,
    float jitter,
    float cam_dist,
    float local_h,
    vec2 fine_origin,
    vec2 coarse_origin,
    float scatter_depth_m,
    float z_pow
) {
    bool is_fractus = local_h < 0.0;
    float lh = abs(local_h);
    // Fractus wisps hanging under cloud bellies inherit solar optical depth and multiple-scattered
    // radiance directly from the overhead main cloud base across both fine and coarse cascades.
    vec3 lit_pos = is_fractus ? (pos + vec3(0.0, 180.0, 0.0)) : pos;
    float sun_tau = cloud_sun_depth(lit_pos, light, jitter, cam_dist);
    float h = troposphere_height(lit_pos);
    vec2 inc_fb = cloud_horizon_incident_fallback(lh, h, scatter_depth_m, light, sun_tau);

    vec2 incident = inc_fb;
#ifdef CLOUD_HAS_LIGHT_VOLUME
    vec2 world_xz = troposphere_world_xz(lit_pos);
    float uz = cloud_height_to_u(h, scatter_depth_m, z_pow);
    vec2 fuv = (world_xz - fine_origin) / CLOUD_FINE_EXTENT + 0.5;
    float f_edge = max(abs(fuv.x - 0.5), abs(fuv.y - 0.5));

    if (f_edge <= 0.42) {
        vec4 ff, fm;
        sample_fine_light_volume(vec3(fuv, uz), ff, fm);
        if (ff.a < 0.004) {
            vec4 ffu, fmu;
            sample_fine_light_volume(vec3(fuv, min(uz + 2.0 / 28.0, 1.0)), ffu, fmu);
            if (ffu.a > ff.a) {
                ff = ffu;
                fm = fmu;
            }
        }
        incident = cloud_extract_incident(ff, fm, dir, inc_fb);
    } else if (f_edge < 0.48) {
        vec4 ff, fm, cf, cm;
        sample_fine_light_volume(vec3(fuv, uz), ff, fm);
        if (ff.a < 0.004) {
            vec4 ffu, fmu;
            sample_fine_light_volume(vec3(fuv, min(uz + 2.0 / 28.0, 1.0)), ffu, fmu);
            if (ffu.a > ff.a) { ff = ffu; fm = fmu; }
        }
        vec2 cuv = (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
        sample_coarse_ssbo_trilinear(vec3(cuv, uz), cf, cm);
        if (cf.a < 0.004) {
            vec4 cfu, cmu;
            sample_coarse_ssbo_trilinear(vec3(cuv, min(uz + 1.5 / 16.0, 1.0)), cfu, cmu);
            if (cfu.a > cf.a) { cf = cfu; cm = cmu; }
        }
        vec2 inc_f = cloud_extract_incident(ff, fm, dir, inc_fb);
        vec2 inc_c = cloud_extract_incident(cf, cm, dir, inc_fb);
        incident = mix(inc_f, inc_c, smoothstep(0.42, 0.48, f_edge));
    } else {
        vec2 cuv = (world_xz - coarse_origin) / CLOUD_COARSE_EXTENT + 0.5;
        float c_edge = max(abs(cuv.x - 0.5), abs(cuv.y - 0.5));
        if (c_edge < 0.48) {
            vec4 cf, cm;
            sample_coarse_ssbo_trilinear(vec3(cuv, uz), cf, cm);
            if (cf.a < 0.004) {
                vec4 cfu, cmu;
                sample_coarse_ssbo_trilinear(vec3(cuv, min(uz + 1.5 / 16.0, 1.0)), cfu, cmu);
                if (cfu.a > cf.a) { cf = cfu; cm = cmu; }
            }
            vec2 inc_c = cloud_extract_incident(cf, cm, dir, inc_fb);
            incident = mix(inc_c, inc_fb, smoothstep(0.42, 0.48, c_edge));
        }
    }
#endif

    float direct = phase * exp(-sun_tau);
    float multi = incident.x * isotropic_phase;
    float sky = incident.y;
    return vec3(direct + multi, sky, 1.0 - sky);
}

struct CloudIntegral {
    float transmission;
    float moment;
    vec3 weights;
};

void integrate_cloud_step(
    inout CloudIntegral integral,
    float density,
    float extinction,
    float t,
    float ds,
    vec3 weights
) {
    float sigma_t = extinction * density;
    float step_t = exp(-sigma_t * ds);
    vec3 source = weights * (cloud_albedo * sigma_t);
    vec3 scattering = (source - source * step_t) / max(sigma_t, 1e-6);
    integral.weights += integral.transmission * scattering;
    integral.moment += integral.transmission * (1.0 - step_t) * t;
    integral.transmission *= step_t;
}

CloudsResult draw_troposphere_clouds(
    vec3 eye,
    vec3 dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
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
    float phase = mie_hg_draine_phase(dot(dir, light), mie_hg_draine_params(12.0), 14.0);
    CloudIntegral integral = CloudIntegral(1.0, 0.0, vec3(0.0));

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
    float skin = cloud_skin_step;
    // Generous iteration cap (never cuts cloud edges at discrete ceil(steps) zenith rings)
    int budget = max(int(ceil(steps)) * 6, 192);

    for (int i = 0; i < budget && t < span && integral.transmission > 0.02; ++i) {
        float coarse = (scale + t) * growth;
        float cam_dist = interval.x + t;
#ifndef CLOUDS_PHASE1_LES
        if (!fine) {
            // Fast 1-fetch 3D envelope skip (tests footprint + local tower ceiling)
            float step_c = min(min(coarse, 84.0 + 0.014 * cam_dist), span - t);
            if (cloud_column_is_empty(origin + dir * (t + 0.5 * step_c))
                && cloud_column_is_empty(origin + dir * (t + step_c))) {
                t += step_c;
                continue;
            }
            fine = true;
            empty = 0;
            skin = cloud_skin_step;
        }
#endif
        float ds = min(min(coarse, skin + 0.006 * cam_dist), span - t);
        float sample_t = t + dither * ds;
        vec3 pos = origin + dir * sample_t;
        float local_h;
        float density = cloud_view_density_h(pos, sample_t, interval.x + sample_t, local_h);
        t += ds;
        if (density <= 0.0) {
            if (++empty >= 2) fine = false;
            continue;
        }
        empty = 0;
        float jitter = fract(light_dither.x + float(i) * 0.75487766);
        vec3 weights = cloud_source_weights(
            pos, light, phase, dir, jitter, interval.x + sample_t, local_h,
            fine_origin, coarse_origin, scatter_depth_m, z_pow
        );
        integrate_cloud_step(integral, density, extinction, sample_t, ds, weights);
        // Keep crisp 18 m skin at entry, then smoothly relax step size even on translucent edges
        // so tall overhead cloud rims always finish cleanly without hitting the step budget.
        if (integral.transmission <= 0.25) {
            skin *= cloud_deep_growth;
        } else {
            skin = min(skin * 1.04, coarse);
        }
    }

    if (integral.transmission >= 1.0) return clouds_not_hit;
    if (integral.transmission < 0.025) {
        float opacity = 1.0 - integral.transmission;
        integral.weights /= opacity;
        integral.moment /= opacity;
        integral.transmission = 0.0;
    }

    float apparent_distance = interval.x + integral.moment / (1.0 - integral.transmission);
    vec3 hit = eye + dir * apparent_distance;
    vec3 incident = sunlight_color * active_light_color;
    vec3 direct = incident * atmosphere_transmittance(hit, light);
    vec3 terrain_irrad = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    vec3 ground = cloud_ground_radiance(hit.xz, light, terrain_irrad);

#ifdef CLOUD_HAS_SKY_RADIANCE
    vec3 sky_rad = cloud_sky_radiance;
#else
    vec3 sky_rad = sky_color * (1.40 / tau);
#endif

    vec3 scattering = integral.weights.x * direct
        + integral.weights.y * sky_rad + integral.weights.z * ground;
    vec3 radiance = clouds_aerial_perspective(
        scattering, integral.transmission, eye, hit, dir, clear_sky
    );
    float ambient_w = (integral.weights.y + integral.weights.z) * (1.0 - integral.transmission);
    return CloudsResult(vec4(radiance, ambient_w), integral.transmission, apparent_distance, true);
}

#endif // INCLUDE_SKY_CLOUDS_TROPOSPHERE
